# qkv_gemv.mojo - the fused attention QKV GEMV (Wave F1-B)
# for the Mojo/MAX engine (mojo-engine/src/kernels/).
#
# A decode layer step opens with three projections of the
# same normed row: Q (Q4_K, hidden x hidden), K (Q4_K,
# hidden x kv-width), V (Q6_K, hidden x kv-width). Launched
# separately that is three launches and three reads of the
# activation row before attention can start. This module
# computes all three in ONE launch with a segmented grid:
# the first q_wgs workgroups run the Q rows, the next
# k_wgs run the K rows, the rest run the V rows. The Q and
# K segments share the Q4_K math - literally the factored
# block dot from the gate/up fusion (gate_up_block_dot) -
# with four rows per workgroup (16 groups of 16 threads,
# four groups striding the blocks of each row); the V
# segment is the tuned Q6_K kernel's thread pattern
# verbatim (one row per workgroup, 16 groups of 16). The
# segment arithmetic lives in one pure helper
# (qkv_segment) so the host tests can pin its boundaries
# exactly; a segment mixup would write K rows into the Q
# buffer, the worst silent failure this fusion could have.
#
# Registered behind MOJO_ENGINE_FUSE_QKV (off by default);
# the separate launches stay the default until card proof
# promotes the fusion. The launch refuses by name, through
# the layer's check helper, when the three slots are not a
# fusable triple (Q and K Q4_K with rows a multiple of the
# 4-row tile, V Q6_K, one shared input width): no silent
# fallback, per the repo rule.
#
# Standalone usage mirrors k1_gemv:
#   qkv_gemv <fixture_dir> [--q-rows N] [--k-rows N]
#            [--v-rows N] [--cols N] [--iters N]
#            [--warmup N]
# Fixture files: weights_q_q4k.bin, weights_k_q4k.bin,
# weights_v_q6k.bin, input_f32.bin. Defaults: the Glimmer
# attention shape (4096 / 1024 / 1024 rows, 6656 cols).
# With --iters the timed loop counts all three tensors'
# streamed bytes.

from std.time import perf_counter_ns
from std.sys import argv, exit
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from diag import log_debug
from kernels.standalone_cli.standalone_cli import (arg_int, arg_present, read_file_exact, refuse_with)
from kernels.gate_up_gemv.gate_up_gemv import gate_up_block_dot
from kernels.dequant.dequant import DT_Q4_K, DT_Q6_K
from kernels.k1_gemv.k1_gemv import SB_ELEMS, SB_WORDS, f16_to_f32_gpu, k1_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import (
    SB_BYTES as Q6_SB_BYTES,
    VDR_GROUPS,
    VDR_GROUP_THREADS,
    load_word,
    q6k_gemv_cpu,
    q6k_stream_quads,
    q6k_vdr_assignment,
    signed_scale,
)
from kernels.q6k_gemv.q6k_gemv_r2 import q6k_r2_scale_slot, q6k_r2_stage_lane

comptime THREADS = 256
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS
comptime QK_ROWS_PER_WG = 4
comptime Q4_SB_BYTES = 144


def qkv_segment(bid: Int, q_wgs: Int, k_wgs: Int) -> Tuple[Int, Int]:
    """Which projection a workgroup belongs to and its
    index inside that segment: (0, local) for Q, (1, local)
    for K, (2, local) for V. Pure host arithmetic, pinned
    by the helper tests at every boundary."""
    if bid < q_wgs:
        return (0, bid)
    if bid < q_wgs + k_wgs:
        return (1, bid - q_wgs)
    return (2, bid - q_wgs - k_wgs)


# Tuning wave C1 (2026-11-29): the mixed-V variant. The
# F1-B card window refused every fused-QKV configuration
# on the real Glimmer file by name: blk.6.attn_v.weight is
# Q4_K (ggml type 12), not Q6_K, and the file's V tensors
# are not uniform (the Wave A census lists attn_v among
# the Q6_K tensors, so both types occur). The variant
# below dispatches the V segment per tensor type: Q6_K V
# keeps the kernel above verbatim; Q4_K V runs through
# qkv_gemv_kernel_vq4k, whose V segment is the Q4_K
# block-dot route the Q/K segments already use. The layer
# validator (gpu_layer_check_fuse_qkv) refuses by name
# only types with no implemented path, and only when the
# operator enabled MOJO_ENGINE_FUSE_QKV_MIXED_V.



comptime QKV_V_WGS = QK_ROWS_PER_WG


def qkv_v_wgs(v_rows: Int, v_type: Int) -> Int:
    """Workgroups the V segment needs for `v_rows` rows of
    a V tensor of ggml type `v_type`: one per row for the
    Q6_K pattern (one row per workgroup), one per
    QKV_V_WGS rows for the Q4_K block-dot route, and
    -1 for a type with no implemented V path or a Q4_K
    row count the tile cannot serve whole (the layer
    validator refuses those by name before any launch;
    cycle-2 critic fix G420: the floor division used to
    drop a partial tile's rows silently). Pure host
    arithmetic, pinned by the helper tests."""
    if v_type == DT_Q6_K:
        return v_rows
    if v_type == DT_Q4_K:
        if v_rows % QKV_V_WGS != 0:
            return -1
        return v_rows // QKV_V_WGS
    return -1


def qkv_gemv_kernel(
    w_q: Pointer[UInt8, MutAnyOrigin],
    w_k: Pointer[UInt8, MutAnyOrigin],
    w_v: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y_q: Pointer[Float32, MutAnyOrigin],
    y_k: Pointer[Float32, MutAnyOrigin],
    y_v: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    q_wgs: Int32,
    k_wgs: Int32,
):
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var seg = qkv_segment(bid, Int(q_wgs), Int(k_wgs))
    var shared = stack_allocation[
        GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var blocks_per_row = Int(cols) // SB_ELEMS
    if seg[0] == 2:
        # V segment: the tuned Q6_K kernel's thread pattern
        # verbatim (one row per workgroup; thread t of a
        # group owns the four streams' quads at byte column
        # 4*(t % 8) of its half).
        var row = seg[1]
        var half = t // 8
        var v_in = t % 8
        var ql0_off = 64 * half + 4 * v_in
        var qh_off = 128 + 32 * half + 4 * v_in
        var yv = 32 * half + v_in
        var s_off = 8 * half + v_in // 4
        var base = row * blocks_per_row * Q6_SB_BYTES
        var w16 = w_v.unsafe_bitcast[UInt16]()
        var acc = Float32(0.0)
        for blk in range(group, blocks_per_row, GROUPS):
            var xb = blk * SB_ELEMS + yv * 4
            var xa = x.unsafe_load[width=4](xb)
            var xbq = x.unsafe_load[width=4](xb + 32)
            var xc = x.unsafe_load[width=4](xb + 64)
            var xd = x.unsafe_load[width=4](xb + 96)
            var sb_off = base + blk * Q6_SB_BYTES
            var quads = q6k_stream_quads(
                load_word(w16, sb_off + ql0_off),
                load_word(w16, sb_off + ql0_off + 32),
                load_word(w16, sb_off + qh_off),
            )
            var d = f16_to_f32_gpu(
                UInt32(w16.unsafe_load[width=1]((sb_off + 208) // 2))
            )
            var sc_base = sb_off + 192 + s_off
            acc += d * (
                signed_scale(w_v, sc_base) * (quads[0] * xa).reduce_add()
                + signed_scale(w_v, sc_base + 2) * (quads[1] * xbq).reduce_add()
                + signed_scale(w_v, sc_base + 4) * (quads[2] * xc).reduce_add()
                + signed_scale(w_v, sc_base + 6) * (quads[3] * xd).reduce_add()
            )
        acc += shuffle_xor(acc, UInt32(1))
        acc += shuffle_xor(acc, UInt32(2))
        acc += shuffle_xor(acc, UInt32(4))
        acc += shuffle_xor(acc, UInt32(8))
        if t == 0:
            shared[unsafe_offset=group] = acc
        barrier()
        if lane == 0:
            var s = Float32(0.0)
            for g in range(GROUPS):
                s += shared[unsafe_offset=g]
            y_v[unsafe_offset=row] = s
    else:
        # Q / K segment: Q4_K math through the factored
        # block dot. Four rows per workgroup: row r of the
        # tile is served by groups 4r..4r+3 striding its
        # blocks; the shared finish sums each row's four
        # subgroup slots (group index = 4 * row + subgroup,
        # so the slots land in order).
        var w = w_k if seg[0] == 1 else w_q
        var y = y_k if seg[0] == 1 else y_q
        var row_in_tile = group // QK_ROWS_PER_WG
        var subgroup = group % QK_ROWS_PER_WG
        var row = seg[1] * QK_ROWS_PER_WG + row_in_tile
        var half = t // 8
        var w0_off = 4 + 8 * half + (t % 8)
        var yv = 16 * half + (t % 8)
        var w32 = w.unsafe_bitcast[UInt32]()
        var acc = Float32(0.0)
        for blk in range(subgroup, blocks_per_row, QK_ROWS_PER_WG):
            var xb = blk * SB_ELEMS + yv * 4
            var xa = x.unsafe_load[width=4](xb)
            var xbq = x.unsafe_load[width=4](xb + 32)
            var xc = x.unsafe_load[width=4](xb + 128)
            var xd = x.unsafe_load[width=4](xb + 160)
            var sa = xa.reduce_add()
            var sb = xbq.reduce_add()
            var sc_ = xc.reduce_add()
            var sd = xd.reduce_add()
            var bw = (row * blocks_per_row + blk) * SB_WORDS
            acc += gate_up_block_dot(
                w32, bw, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
            )
        acc += shuffle_xor(acc, UInt32(1))
        acc += shuffle_xor(acc, UInt32(2))
        acc += shuffle_xor(acc, UInt32(4))
        acc += shuffle_xor(acc, UInt32(8))
        if t == 0:
            shared[unsafe_offset=group] = acc
        barrier()
        if lane == 0:
            for r in range(QK_ROWS_PER_WG):
                var s = Float32(0.0)
                for g in range(QK_ROWS_PER_WG):
                    s += shared[unsafe_offset=QK_ROWS_PER_WG * r + g]
                y[unsafe_offset=seg[1] * QK_ROWS_PER_WG + r] = s


def qkv_gemv_kernel_vdr(
    w_q: Pointer[UInt8, MutAnyOrigin],
    w_k: Pointer[UInt8, MutAnyOrigin],
    w_v: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y_q: Pointer[Float32, MutAnyOrigin],
    y_k: Pointer[Float32, MutAnyOrigin],
    y_v: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    q_wgs: Int32,
    k_wgs: Int32,
):
    """The fused QKV projection with the V segment on the
    staged VDR route (cycle-2 critic fix G196, S5 S01-F3),
    behind MOJO_ENGINE_FUSE_QKV_VDR (default off; 0 reads
    back qkv_gemv_kernel exactly; the knob refuses by
    name without MOJO_ENGINE_FUSE_QKV). The Q and K
    segments are qkv_gemv_kernel's verbatim. The V
    segment keeps the fused grid (one workgroup per V
    row) but runs the Q6_K VDR accumulation with the r2
    cooperative staging: lanes 0..127 form VDR_GROUPS
    groups of VDR_GROUP_THREADS (8); the block loop runs
    over uniform slots (blk = group + slot * VDR_GROUPS,
    the r2 slot structure, so the staging barriers stay
    workgroup-wide and lanes 128..255 reach every
    barrier while staging and accumulating nothing); per
    slot, each group stages its block's 16 scales into
    LDS (thread t stages scales 2t and 2t+1, the
    q6k_r2_stage_lane map) and thread t == 0 stages the
    super-scale d; after one barrier each thread
    accumulates both halves through q6k_stream_quads
    reading scales from LDS at the q6k_r2_scale_slot
    indices, in the VDR kernel's exact expression and
    ascending per-group block order, so V rows are
    bit-identical to q6k_gemv_kernel_vdr. The finish is
    the VDR finish: butterfly xor 1/2/4 inside the
    aligned 8, then the shared sum over the 16 groups.
    """
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var seg = qkv_segment(bid, Int(q_wgs), Int(k_wgs))
    var shared = stack_allocation[
        GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var blocks_per_row = Int(cols) // SB_ELEMS
    if seg[0] == 2:
        var row = seg[1]
        var group8 = lane // VDR_GROUP_THREADS
        var t8 = lane % VDR_GROUP_THREADS
        var in_vdr = lane < VDR_GROUPS * VDR_GROUP_THREADS
        var assign = q6k_vdr_assignment(t8)
        var base = row * blocks_per_row * Q6_SB_BYTES
        var w16 = w_v.unsafe_bitcast[UInt16]()
        var scales = stack_allocation[
            VDR_GROUPS * 16, Float32, address_space=AddressSpace.SHARED
        ]()
        var dsh = stack_allocation[
            VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
        ]()
        var stage = q6k_r2_stage_lane(t8)
        var acc = Float32(0.0)
        var slots = (blocks_per_row + VDR_GROUPS - 1) // VDR_GROUPS
        for slot in range(slots):
            var blk = group8 + slot * VDR_GROUPS
            var active = in_vdr and blk < blocks_per_row
            if active:
                var sb_off = base + blk * Q6_SB_BYTES
                var g16 = group8 * 16
                scales[unsafe_offset=g16 + stage[0]] = signed_scale(
                    w_v, sb_off + 192 + stage[0]
                )
                scales[unsafe_offset=g16 + stage[1]] = signed_scale(
                    w_v, sb_off + 192 + stage[1]
                )
                if t8 == 0:
                    dsh[unsafe_offset=group8] = f16_to_f32_gpu(
                        UInt32(w16.unsafe_load[width=1]((sb_off + 208) // 2))
                    )
            barrier()
            if active:
                var sb_off = base + blk * Q6_SB_BYTES
                var d = dsh[unsafe_offset=group8]
                var sc0 = group8 * 16
                for h in range(2):
                    var ql0_off = assign[0] if h == 0 else assign[1]
                    var qh_off = assign[2] if h == 0 else assign[3]
                    var yv = assign[4] if h == 0 else assign[5]
                    var xb = blk * SB_ELEMS + yv * 4
                    var xa = x.unsafe_load[width=4](xb)
                    var xbq = x.unsafe_load[width=4](xb + 32)
                    var xc = x.unsafe_load[width=4](xb + 64)
                    var xd = x.unsafe_load[width=4](xb + 96)
                    var quads = q6k_stream_quads(
                        load_word(w16, sb_off + ql0_off),
                        load_word(w16, sb_off + ql0_off + 32),
                        load_word(w16, sb_off + qh_off),
                    )
                    acc += d * (
                        scales[
                            unsafe_offset=sc0 + q6k_r2_scale_slot(h, 0, t8)
                        ]
                        * (quads[0] * xa).reduce_add()
                        + scales[
                            unsafe_offset=sc0 + q6k_r2_scale_slot(h, 1, t8)
                        ]
                        * (quads[1] * xbq).reduce_add()
                        + scales[
                            unsafe_offset=sc0 + q6k_r2_scale_slot(h, 2, t8)
                        ]
                        * (quads[2] * xc).reduce_add()
                        + scales[
                            unsafe_offset=sc0 + q6k_r2_scale_slot(h, 3, t8)
                        ]
                        * (quads[3] * xd).reduce_add()
                    )
            barrier()
        if in_vdr:
            acc += shuffle_xor(acc, UInt32(1))
            acc += shuffle_xor(acc, UInt32(2))
            acc += shuffle_xor(acc, UInt32(4))
            if t8 == 0:
                shared[unsafe_offset=group8] = acc
        barrier()
        if lane == 0:
            var s = Float32(0.0)
            for g in range(VDR_GROUPS):
                s += shared[unsafe_offset=g]
            y_v[unsafe_offset=row] = s
    else:
        # Q / K segment: verbatim from qkv_gemv_kernel.
        var w = w_k if seg[0] == 1 else w_q
        var y = y_k if seg[0] == 1 else y_q
        var row_in_tile = group // QK_ROWS_PER_WG
        var subgroup = group % QK_ROWS_PER_WG
        var row = seg[1] * QK_ROWS_PER_WG + row_in_tile
        var half = t // 8
        var w0_off = 4 + 8 * half + (t % 8)
        var yv = 16 * half + (t % 8)
        var w32 = w.unsafe_bitcast[UInt32]()
        var acc = Float32(0.0)
        for blk in range(subgroup, blocks_per_row, QK_ROWS_PER_WG):
            var xb = blk * SB_ELEMS + yv * 4
            var xa = x.unsafe_load[width=4](xb)
            var xbq = x.unsafe_load[width=4](xb + 32)
            var xc = x.unsafe_load[width=4](xb + 128)
            var xd = x.unsafe_load[width=4](xb + 160)
            var sa = xa.reduce_add()
            var sbv = xbq.reduce_add()
            var sc_ = xc.reduce_add()
            var sd = xd.reduce_add()
            var bw = (row * blocks_per_row + blk) * SB_WORDS
            acc += gate_up_block_dot(
                w32, bw, half, w0_off, xa, xbq, xc, xd, sa, sbv, sc_, sd
            )
        acc += shuffle_xor(acc, UInt32(1))
        acc += shuffle_xor(acc, UInt32(2))
        acc += shuffle_xor(acc, UInt32(4))
        acc += shuffle_xor(acc, UInt32(8))
        if t == 0:
            shared[unsafe_offset=group] = acc
        barrier()
        if lane == 0:
            for r in range(QK_ROWS_PER_WG):
                var s = Float32(0.0)
                for g in range(QK_ROWS_PER_WG):
                    s += shared[unsafe_offset=QK_ROWS_PER_WG * r + g]
                y[unsafe_offset=seg[1] * QK_ROWS_PER_WG + r] = s


def qkv_gemv_kernel_vq4k(
    w_q: Pointer[UInt8, MutAnyOrigin],
    w_k: Pointer[UInt8, MutAnyOrigin],
    w_v: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y_q: Pointer[Float32, MutAnyOrigin],
    y_k: Pointer[Float32, MutAnyOrigin],
    y_v: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    q_wgs: Int32,
    k_wgs: Int32,
):
    # The mixed-V fused launch for a Q4_K V tensor (Tuning
    # wave C1): the grid is segmented exactly like
    # qkv_gemv_kernel (qkv_segment decides), but ALL three
    # segments run the Q4_K block-dot pattern - the V
    # segment is the Q/K segment's body with the V pointers,
    # four rows per workgroup, so its workgroup count is
    # v_rows // QK_ROWS_PER_WG (qkv_v_wgs). Launched only
    # when the layer validator accepted a Q4_K V under
    # MOJO_ENGINE_FUSE_QKV_MIXED_V; a Q6_K V never reaches
    # this kernel (it keeps the tuned pattern above).
    var bid = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var seg = qkv_segment(bid, Int(q_wgs), Int(k_wgs))
    var shared = stack_allocation[
        GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var blocks_per_row = Int(cols) // SB_ELEMS
    var w = w_q
    var y = y_q
    if seg[0] == 1:
        w = w_k
        y = y_k
    elif seg[0] == 2:
        w = w_v
        y = y_v
    var row_in_tile = group // QK_ROWS_PER_WG
    var subgroup = group % QK_ROWS_PER_WG
    var row = seg[1] * QK_ROWS_PER_WG + row_in_tile
    var half = t // 8
    var w0_off = 4 + 8 * half + (t % 8)
    var yv = 16 * half + (t % 8)
    var w32 = w.unsafe_bitcast[UInt32]()
    var acc = Float32(0.0)
    for blk in range(subgroup, blocks_per_row, QK_ROWS_PER_WG):
        var xb = blk * SB_ELEMS + yv * 4
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var xc = x.unsafe_load[width=4](xb + 128)
        var xd = x.unsafe_load[width=4](xb + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        var bw = (row * blocks_per_row + blk) * SB_WORDS
        acc += gate_up_block_dot(
            w32, bw, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
        )
    acc += shuffle_xor(acc, UInt32(1))
    acc += shuffle_xor(acc, UInt32(2))
    acc += shuffle_xor(acc, UInt32(4))
    acc += shuffle_xor(acc, UInt32(8))
    if t == 0:
        shared[unsafe_offset=group] = acc
    barrier()
    if lane == 0:
        for r in range(QK_ROWS_PER_WG):
            var s = Float32(0.0)
            for g in range(QK_ROWS_PER_WG):
                s += shared[unsafe_offset=QK_ROWS_PER_WG * r + g]
            y[unsafe_offset=seg[1] * QK_ROWS_PER_WG + r] = s


def qkv_gemv_cpu(
    w_q: List[UInt8],
    w_k: List[UInt8],
    w_v: List[UInt8],
    x: List[Float32],
    q_rows: Int,
    k_rows: Int,
    v_rows: Int,
    cols: Int,
) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """The fused triple on the host: exactly the three CPU
    GEMVs the separate launches use (K1 for Q and K, Q6_K
    for V), so the twin's outputs are bit-identical to the
    separate projections by construction."""
    var q = k1_gemv_cpu(w_q, x, q_rows, cols)
    var k = k1_gemv_cpu(w_k, x, k_rows, cols)
    var v = q6k_gemv_cpu(w_v, x, v_rows, cols)
    _ = log_debug(
        "qkv_gemv.cpu",
        "ran q "
        + String(q_rows)
        + " k "
        + String(k_rows)
        + " v "
        + String(v_rows)
        + " rows x "
        + String(cols),
    )
    return (q^, k^, v^)


def qkv_gemv_cpu_vq4k(
    w_q: List[UInt8],
    w_k: List[UInt8],
    w_v: List[UInt8],
    x: List[Float32],
    q_rows: Int,
    k_rows: Int,
    v_rows: Int,
    cols: Int,
) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """The mixed-V fused triple on the host for a Q4_K V
    tensor (Tuning wave C1): exactly the three CPU GEMVs
    the separate launches use for this type mix (K1 for Q,
    K, and V), so the twin's outputs are bit-identical to
    the separate projections by construction, the F1-B
    fusion standard."""
    var q = k1_gemv_cpu(w_q, x, q_rows, cols)
    var k = k1_gemv_cpu(w_k, x, k_rows, cols)
    var v = k1_gemv_cpu(w_v, x, v_rows, cols)
    _ = log_debug(
        "qkv_gemv.cpu_vq4k",
        "ran q "
        + String(q_rows)
        + " k "
        + String(k_rows)
        + " v(q4k) "
        + String(v_rows)
        + " rows x "
        + String(cols),
    )
    return (q^, k^, v^)


def bytes_of(rows_list: List[Float32]) -> List[UInt8]:
    var out = List[UInt8](capacity=len(rows_list) * 4)
    out.resize(len(rows_list) * 4, UInt8(0))
    var p = out.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(len(rows_list)):
        p[unsafe_offset=i] = rows_list[i]
    return out^


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        refuse_with("qkv_gemv", 
            "usage",
            (
                "qkv_gemv <fixture_dir> [--q-rows N] [--k-rows N]"
                " [--v-rows N] [--cols N] [--iters N] [--warmup N]"
            ),
        )
    var fixture_dir = args[1]
    var q_rows = arg_int("qkv_gemv", args, "--q-rows", "4096")
    var k_rows = arg_int("qkv_gemv", args, "--k-rows", "1024")
    var v_rows = arg_int("qkv_gemv", args, "--v-rows", "1024")
    var cols = arg_int("qkv_gemv", args, "--cols", "6656")
    var iters = arg_int("qkv_gemv", args, "--iters", "0")
    var warmup = arg_int("qkv_gemv", args, "--warmup", "3")
    if q_rows <= 0 or k_rows <= 0 or v_rows <= 0 or cols <= 0:
        raise Error(
            "gemv_zero_extent: qkv_gemv got q_rows="
            + String(q_rows)
            + " k_rows="
            + String(k_rows)
            + " v_rows="
            + String(v_rows)
            + " cols="
            + String(cols)
        )
    if cols % SB_ELEMS != 0:
        refuse_with("qkv_gemv", 
            "bad shape",
            "cols must be a multiple of 256 (super-block), got " + String(cols),
        )
    if q_rows % QK_ROWS_PER_WG != 0 or k_rows % QK_ROWS_PER_WG != 0:
        refuse_with("qkv_gemv", 
            "bad shape",
            "q/k rows must be multiples of the 4-row tile, got "
            + String(q_rows)
            + " / "
            + String(k_rows),
        )
    var v_q4k = arg_present(args, "--v-q4k")
    if v_q4k and v_rows % QK_ROWS_PER_WG != 0:
        refuse_with("qkv_gemv", 
            "bad shape",
            "v rows must be a multiple of the 4-row tile for a Q4_K V,"
            " got "
            + String(v_rows),
        )
    var blocks = cols // SB_ELEMS
    var q_bytes = q_rows * blocks * Q4_SB_BYTES
    var k_bytes = k_rows * blocks * Q4_SB_BYTES
    var v_bytes = v_rows * blocks * (Q4_SB_BYTES if v_q4k else Q6_SB_BYTES)
    var q_host = read_file_exact("qkv_gemv", fixture_dir + "/weights_q_q4k.bin", q_bytes)
    var k_host = read_file_exact("qkv_gemv", fixture_dir + "/weights_k_q4k.bin", k_bytes)
    var v_host = read_file_exact("qkv_gemv", 
        fixture_dir
        + ("/weights_v_q4k.bin" if v_q4k else "/weights_v_q6k.bin"),
        v_bytes,
    )
    var x_host = read_file_exact("qkv_gemv", fixture_dir + "/input_f32.bin", cols * 4)
    _ = log_debug(
        "qkv_gemv.load",
        "fixture dir "
        + fixture_dir
        + " weights "
        + String(q_bytes + k_bytes + v_bytes)
        + " bytes total",
    )

    var ctx = DeviceContext()
    var wq_dev = ctx.enqueue_create_buffer[DType.uint8](q_bytes)
    var wk_dev = ctx.enqueue_create_buffer[DType.uint8](k_bytes)
    var wv_dev = ctx.enqueue_create_buffer[DType.uint8](v_bytes)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](cols)
    var oq_dev = ctx.enqueue_create_buffer[DType.float32](q_rows)
    var ok_dev = ctx.enqueue_create_buffer[DType.float32](k_rows)
    var ov_dev = ctx.enqueue_create_buffer[DType.float32](v_rows)
    var q_wgs = q_rows // QK_ROWS_PER_WG
    var k_wgs = k_rows // QK_ROWS_PER_WG
    var grid = q_wgs + k_wgs + qkv_v_wgs(
        v_rows, DT_Q4_K if v_q4k else DT_Q6_K
    )

    var q_src = ctx.enqueue_create_host_buffer[DType.uint8](q_bytes)
    var k_src = ctx.enqueue_create_host_buffer[DType.uint8](k_bytes)
    var v_src = ctx.enqueue_create_host_buffer[DType.uint8](v_bytes)
    for i in range(q_bytes):
        q_src[i] = q_host[i]
    for i in range(k_bytes):
        k_src[i] = k_host[i]
    for i in range(v_bytes):
        v_src[i] = v_host[i]
    ctx.enqueue_copy(src_buf=q_src, dst_buf=wq_dev)
    ctx.enqueue_copy(src_buf=k_src, dst_buf=wk_dev)
    ctx.enqueue_copy(src_buf=v_src, dst_buf=wv_dev)
    var x_src = ctx.enqueue_create_host_buffer[DType.float32](cols)
    for i in range(cols):
        var p = x_host.unsafe_ptr().unsafe_bitcast[Float32]()
        x_src[i] = p[unsafe_offset=i]
    ctx.enqueue_copy(src_buf=x_src, dst_buf=x_dev)

    if v_q4k:
        ctx.enqueue_function[qkv_gemv_kernel_vq4k](
        wq_dev,
        wk_dev,
        wv_dev,
        x_dev,
        oq_dev,
        ok_dev,
        ov_dev,
        Int32(cols),
        Int32(q_wgs),
        Int32(k_wgs),
            grid_dim=grid,
            block_dim=THREADS,
        )
    else:
        ctx.enqueue_function[qkv_gemv_kernel](
        wq_dev,
        wk_dev,
        wv_dev,
        x_dev,
        oq_dev,
        ok_dev,
        ov_dev,
        Int32(cols),
        Int32(q_wgs),
        Int32(k_wgs),
            grid_dim=grid,
            block_dim=THREADS,
        )
    ctx.synchronize()
    _ = log_debug("qkv_gemv.run", "correctness launch done")

    var oq_host = ctx.enqueue_create_host_buffer[DType.float32](q_rows)
    var ok_host = ctx.enqueue_create_host_buffer[DType.float32](k_rows)
    var ov_host = ctx.enqueue_create_host_buffer[DType.float32](v_rows)
    ctx.enqueue_copy(src_buf=oq_dev, dst_buf=oq_host)
    ctx.enqueue_copy(src_buf=ok_dev, dst_buf=ok_host)
    ctx.enqueue_copy(src_buf=ov_dev, dst_buf=ov_host)
    ctx.synchronize()
    var q_vals = List[Float32](capacity=q_rows)
    q_vals.resize(q_rows, Float32(0.0))
    var k_vals = List[Float32](capacity=k_rows)
    k_vals.resize(k_rows, Float32(0.0))
    var v_vals = List[Float32](capacity=v_rows)
    v_vals.resize(v_rows, Float32(0.0))
    for i in range(q_rows):
        q_vals[i] = oq_host[i]
    for i in range(k_rows):
        k_vals[i] = ok_host[i]
    for i in range(v_rows):
        v_vals[i] = ov_host[i]
    with open(fixture_dir + "/mojo_q_f32.bin", "w") as f:
        f.write_bytes(bytes_of(q_vals))
    with open(fixture_dir + "/mojo_k_f32.bin", "w") as f:
        f.write_bytes(bytes_of(k_vals))
    with open(fixture_dir + "/mojo_v_f32.bin", "w") as f:
        f.write_bytes(bytes_of(v_vals))
    print("MOJO_OUT wrote q/k/v", q_rows, k_rows, v_rows, "f32")

    if iters > 0:
        for _ in range(warmup):
            if v_q4k:
                ctx.enqueue_function[qkv_gemv_kernel_vq4k](
                wq_dev,
                wk_dev,
                wv_dev,
                x_dev,
                oq_dev,
                ok_dev,
                ov_dev,
                Int32(cols),
                Int32(q_wgs),
                Int32(k_wgs),
                    grid_dim=grid,
                    block_dim=THREADS,
                )
            else:
                ctx.enqueue_function[qkv_gemv_kernel](
                wq_dev,
                wk_dev,
                wv_dev,
                x_dev,
                oq_dev,
                ok_dev,
                ov_dev,
                Int32(cols),
                Int32(q_wgs),
                Int32(k_wgs),
                    grid_dim=grid,
                    block_dim=THREADS,
                )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            if v_q4k:
                ctx.enqueue_function[qkv_gemv_kernel_vq4k](
                wq_dev,
                wk_dev,
                wv_dev,
                x_dev,
                oq_dev,
                ok_dev,
                ov_dev,
                Int32(cols),
                Int32(q_wgs),
                Int32(k_wgs),
                    grid_dim=grid,
                    block_dim=THREADS,
                )
            else:
                ctx.enqueue_function[qkv_gemv_kernel](
                wq_dev,
                wk_dev,
                wv_dev,
                x_dev,
                oq_dev,
                ok_dev,
                ov_dev,
                Int32(cols),
                Int32(q_wgs),
                Int32(k_wgs),
                    grid_dim=grid,
                    block_dim=THREADS,
                )
        ctx.synchronize()
        var elapsed = Float64(perf_counter_ns() - t0) / 1.0e9
        var streamed = Float64(q_bytes + k_bytes + v_bytes) * Float64(iters)
        var gbs = streamed / elapsed / 1.0e9
        print(
            "MOJO_TIMING iters",
            iters,
            "(+" + String(warmup) + " warmup):",
            Int(streamed),
            "bytes in",
            elapsed,
            "s =",
            gbs,
            "GB/s",
        )
