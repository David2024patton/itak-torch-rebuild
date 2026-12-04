# q6k_gemv_r2.mojo - the Q6_K GEMV 2-row variant (Beat-It
# follow-on, critic panel cycle 1 group L172, 2026-12-03).
#
# The standing Q6_K VDR kernel (kernels/q6k_gemv.mojo's
# q6k_gemv_kernel_vdr) is the decode down projection's
# kernel: the wave-9 pricing put it at 699-722 GB/s,
# 73-75 percent of this card's ~960 GB/s wire, the
# largest single stage of the decode step (151-156 us
# per layer, 109 MB per token across the stack), and
# the wave-11 filing left it as the named open follow-on
# after the Q5_K fix. Two convicted costs, both in the
# load route, not the math:
#
#   1. In the inner block loop every thread re-fetches
#      its four sub-block scales per half as individual
#      global byte loads with sign fix-up (signed_scale
#      calls inside the accumulation expression). ggml's
#      Vulkan Q6_K mat-vec shader stages the block's
#      scales in shared memory once per super-block
#      (txt-archive: ggml-txt/src/ggml-vulkan/
#      vulkan-shaders/mul_mat_vec_q6_k.comp.txt,
#      sccache[2][BLOCK_SIZE/16][16]).
#   2. One row per workgroup, where this tree's two
#      proven mapping fixes (K1's r2sg shape and Q5_K's
#      wave-11 r2 tile, +18.1 percent) both put two rows
#      in a workgroup so the activation loads serve two
#      rows.
#
# This module is the Q6_K composition of the two: one
# workgroup computes rows 2r and 2r+1; per super-block
# the workgroup cooperatively stages BOTH rows' 16 int8
# scales (converted to f32 once) and f16 super-scales
# into shared memory, and the threads read their scales
# from the staging; the activation quads for a block are
# loaded once and serve both rows.
#
# BIT-IDENTITY: per row the arithmetic is the VDR
# kernel's exactly - same assignment (q6k_vdr_assignment),
# same block order per group, same per-half expression
# d * (s0*(q0.xa) + s2*(q1.xb) + s4*(q2.xc) + s6*(q3.xd))
# accumulated in the same order, same butterfly and
# shared finish. The staged scales and super-scales are
# the identical f32 values the VDR kernel computes per
# use (the int8 -> f32 conversion and the f16 bit-trick
# decode are exact), so each row's result is
# bit-identical to q6k_gemv_kernel_vdr's. The price
# instrument (tests/server_proof_q6k_price.mojo) proves
# it on the card with HEAD_CMP 0 mismatches at the real
# down shape.
#
# The r2 kernel guards its second row in-kernel
# (cycle-2 critic fix G090, S3-R01-F4): at an odd row
# count the last workgroup computes only its first
# row and never reads or writes past the buffers.
# Launch sites may still fall back to the per-row VDR
# kernel at odd counts (the wave-11 pattern);
# Glimmer's Q6_K row counts (19,968 down, 1,024 V)
# are both even.
#
# Route: behind MOJO_ENGINE_GEMV_Q6K_R2 (default off),
# resolved through the dispatch table's q6k_vdr_r2
# variant at the decode.gemv site; the knob at 0 is the
# named opt-out and reads the standing VDR kernel back
# exactly. See config/kernels.mojo and
# bench/mojo-engine-q6k-r2-2026-12-03.md.
#
# Diag seam: phase `q6k_gemv_r2`, via src/diag.mojo.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from diag import log_debug
from kernels.k1_gemv.k1_gemv import vdr_grid
from kernels.q6k_gemv.q6k_gemv import (
    SB_BYTES,
    SB_ELEMS,
    VDR_GROUPS,
    VDR_GROUP_THREADS,
    VDR_THREADS,
    f16_to_f32_gpu,
    load_word,
    q6k_stream_quads,
    q6k_vdr_assignment,
    signed_scale,
)

comptime Q6K_R2_ROWS = 2
# Shared staging geometry: one 16-scale set plus one
# super-scale per (row of the pair, group).
comptime R2_SCALES = Q6K_R2_ROWS * VDR_GROUPS * 16


def q6k_r2_stage_lane(t: Int) -> Tuple[Int, Int]:
    """The cooperative staging map: thread t of an
    8-thread VDR group stages scales 2t and 2t+1 of the
    super-block's 16, so the group's eight threads stage
    the whole set exactly once. Pure host arithmetic,
    pinned by the helper tests."""
    return (2 * t, 2 * t + 1)


def q6k_r2_scale_slot(h: Int, s: Int, t: Int) -> Int:
    """The scale index thread t reads for half h, stream
    s of a super-block: 8h + t//4 + 2s, the VDR kernel's
    own s_off + 2s (its per-thread scale base is
    8h + t//4 and stream s sits 2 further on). Element
    check: the thread's elements for (h, s) are
    128h + 32s + 4t + j (j in 0..3), and a Q6_K scale
    covers 16 elements, so the scale index is
    (128h + 32s + 4t) // 16 = 8h + 2s + t//4. Pure host
    arithmetic, pinned by the helper tests against the
    per-element route."""
    return 8 * h + t // 4 + 2 * s

def q6k_r2_grid(rows: Int) raises -> Int:
    """The module's named launch geometry: the r2 grid
    for `rows` rows, refusing a non-positive row count
    by name (q6k_r2_bad_shape) instead of handing the
    launcher a silent empty or negative grid."""
    if rows <= 0:
        raise Error(
            "q6k_r2_bad_shape: rows must be positive, got " + String(rows)
        )
    return vdr_grid(rows, Q6K_R2_ROWS)

def q6k_r2_note_loaded(rows: Int, cols: Int) -> String:
    """The module's load note, mirroring dequant.mojo's
    note_loaded: one diag line naming the shape this
    route was loaded for, returned so the caller (the
    dispatch wrapper that selects the r2 route) can pin
    it in its own record."""
    return log_debug(
        "q6k_gemv_r2",
        "shape "
        + String(rows)
        + " rows x "
        + String(cols)
        + " cols via=vdr_r2",
    )


def q6k_gemv_kernel_vdr_r2(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR kernel's shape widened to a row pair (see
    # the file header): grid vdr_grid(rows, Q6K_R2_ROWS),
    # block VDR_THREADS. Every group runs the same
    # number of block-loop iterations (the loop is over
    # group-strided block slots with the loads guarded),
    # because the staging barriers are workgroup-wide:
    # a group with no block in a slot still reaches the
    # barrier. Skipped slots contribute nothing, so each
    # group's accumulation order per row is the VDR
    # kernel's ascending block order exactly.
    var row0 = Int(block_idx.x) * Q6K_R2_ROWS
    if row0 >= Int(rows):
        return
    var has_row1 = row0 + 1 < Int(rows)
    var lane = Int(thread_idx.x)
    var group = lane // VDR_GROUP_THREADS
    var t = lane % VDR_GROUP_THREADS
    var assign = q6k_vdr_assignment(t)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var base0 = row0 * blocks_per_row * SB_BYTES
    var base1 = (
        (row0 + 1) * blocks_per_row * SB_BYTES if has_row1 else base0
    )
    var w16 = w.unsafe_bitcast[UInt16]()
    var scales = stack_allocation[
        R2_SCALES, Float32, address_space=AddressSpace.SHARED
    ]()
    var dsh = stack_allocation[
        Q6K_R2_ROWS * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var shared = stack_allocation[
        Q6K_R2_ROWS * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var stage = q6k_r2_stage_lane(t)
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var slots = (blocks_per_row + VDR_GROUPS - 1) // VDR_GROUPS
    for slot in range(slots):
        var blk = group + slot * VDR_GROUPS
        if blk < blocks_per_row:
            var sb0 = base0 + blk * SB_BYTES
            var sb1 = base1 + blk * SB_BYTES
            # Cooperative staging: this group's threads
            # place both rows' 16 scales and (lane t == 0)
            # both super-scales for THIS block.
            var g16 = group * 16
            scales[unsafe_offset=g16 + stage[0]] = signed_scale(
                w, sb0 + 192 + stage[0]
            )
            scales[unsafe_offset=g16 + stage[1]] = signed_scale(
                w, sb0 + 192 + stage[1]
            )
            if has_row1:
                scales[unsafe_offset=VDR_GROUPS * 16 + g16 + stage[0]] = (
                    signed_scale(w, sb1 + 192 + stage[0])
                )
                scales[unsafe_offset=VDR_GROUPS * 16 + g16 + stage[1]] = (
                    signed_scale(w, sb1 + 192 + stage[1])
                )
            if t == 0:
                dsh[unsafe_offset=group] = f16_to_f32_gpu(
                    UInt32(w16.unsafe_load[width=1]((sb0 + 208) // 2))
                )
                if has_row1:
                    dsh[unsafe_offset=VDR_GROUPS + group] = f16_to_f32_gpu(
                        UInt32(w16.unsafe_load[width=1]((sb1 + 208) // 2))
                    )
        barrier()
        if blk < blocks_per_row:
            var sb0 = base0 + blk * SB_BYTES
            var sb1 = base1 + blk * SB_BYTES
            var d0 = dsh[unsafe_offset=group]
            var d1 = dsh[unsafe_offset=VDR_GROUPS + group]
            var sc0 = group * 16
            var sc1 = VDR_GROUPS * 16 + group * 16
            for h in range(2):
                var ql0_off = assign[0] if h == 0 else assign[1]
                var qh_off = assign[2] if h == 0 else assign[3]
                var yv = assign[4] if h == 0 else assign[5]
                # Activation quads loaded once per block
                # half, serving both rows.
                var xb = blk * SB_ELEMS + yv * 4
                var xa = x.unsafe_load[width=4](xb)
                var xbq = x.unsafe_load[width=4](xb + 32)
                var xc = x.unsafe_load[width=4](xb + 64)
                var xd = x.unsafe_load[width=4](xb + 96)
                var quads0 = q6k_stream_quads(
                    load_word(w16, sb0 + ql0_off),
                    load_word(w16, sb0 + ql0_off + 32),
                    load_word(w16, sb0 + qh_off),
                )
                var quads1 = q6k_stream_quads(
                    load_word(w16, sb1 + ql0_off),
                    load_word(w16, sb1 + ql0_off + 32),
                    load_word(w16, sb1 + qh_off),
                )
                var s0 = q6k_r2_scale_slot(h, 0, t)
                var s1 = q6k_r2_scale_slot(h, 1, t)
                var s2 = q6k_r2_scale_slot(h, 2, t)
                var s3 = q6k_r2_scale_slot(h, 3, t)
                acc0 += d0 * (
                    scales[unsafe_offset=sc0 + s0]
                    * (quads0[0] * xa).reduce_add()
                    + scales[unsafe_offset=sc0 + s1]
                    * (quads0[1] * xbq).reduce_add()
                    + scales[unsafe_offset=sc0 + s2]
                    * (quads0[2] * xc).reduce_add()
                    + scales[unsafe_offset=sc0 + s3]
                    * (quads0[3] * xd).reduce_add()
                )
                if has_row1:
                    acc1 += d1 * (
                        scales[unsafe_offset=sc1 + s0]
                        * (quads1[0] * xa).reduce_add()
                        + scales[unsafe_offset=sc1 + s1]
                        * (quads1[1] * xbq).reduce_add()
                        + scales[unsafe_offset=sc1 + s2]
                        * (quads1[2] * xc).reduce_add()
                        + scales[unsafe_offset=sc1 + s3]
                        * (quads1[3] * xd).reduce_add()
                    )
        barrier()
    # The VDR finish, per row: butterfly xor 1/2/4
    # inside the aligned 8, then the shared finish
    # across groups in ascending group order.
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=VDR_GROUPS + group] = acc1
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        for g in range(VDR_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=VDR_GROUPS + g]
        y[unsafe_offset=row0] = s0
        if has_row1:
            y[unsafe_offset=row0 + 1] = s1
