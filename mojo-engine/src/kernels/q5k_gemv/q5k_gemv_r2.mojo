# q5k_gemv_r2.mojo - the Q5_K GEMV VDR 2-row variant
# family (q5k_gemv_kernel_vdr_r2 and
# q5k_gemv_kernel_vdr_hoist_r2), split out of
# q5k_gemv.mojo by the cycle-2 critic fix G060
# (S3-R01-F3): one variant family per file, function
# bodies byte-identical to the pre-split file. Shared
# helpers stay in kernels.q5k_gemv; the VDR comptimes
# live in kernels.q5k_gemv_vdr.
#
# The hoist_r2 kernel is the promoted Q5_K head route
# (786.74 GB/s, HEAD_CMP 0 mismatches, bit-identical);
# see the q5k_gemv.mojo header for the wave-11 verdicts.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from kernels.q5k_gemv.q5k_gemv import (
    SB_ELEMS,
    SB_WORDS,
    q5k_block_dot,
    q5k_block_dot2,
    q5k_vdr_assignment,
)
from kernels.q5k_gemv.q5k_gemv_vdr import VDR_GROUPS, VDR_GROUP_THREADS, VDR_THREADS

comptime VDR_R2_ROWS = 2


def q5k_gemv_kernel_vdr_r2(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR shape on a 2-row tile (Beat-It Wave 11
    # exploration arm): the K1 family's tile width, which
    # the Q4_K VDR GEMVs pair with their 850-946 GB/s.
    # Per row the math is the VDR kernel's exactly (same
    # assignment, block order, butterfly, and shared
    # finish over the same 8 groups), so each row's value
    # is bit-identical to the 4-row kernel's; only the
    # workgroup's row count changes. Launch with
    # vdr_grid(rows, VDR_R2_ROWS) and VDR_THREADS.
    var row0 = Int(block_idx.x) * VDR_R2_ROWS
    if row0 >= Int(rows):
        return
    # Cycle-1 fix L2: tile rows past the tensor
    # end clamp to row0 for the loads (in bounds;
    # the value is discarded) and each tail write
    # below is guarded by its row predicate.
    var r1 = row0 + 1 if row0 + 1 < Int(rows) else row0
    var lane = Int(thread_idx.x)
    var group = lane // VDR_GROUP_THREADS
    var t = lane % VDR_GROUP_THREADS
    var assign = q5k_vdr_assignment(t)
    var qh_off = 4 + t
    var blocks_per_row = Int(cols) // SB_ELEMS
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        VDR_R2_ROWS * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    for blk in range(group, blocks_per_row, VDR_GROUPS):
        var xb0 = blk * SB_ELEMS + assign[2] * 4
        var xa = x.unsafe_load[width=4](xb0)
        var xbq = x.unsafe_load[width=4](xb0 + 32)
        var xc = x.unsafe_load[width=4](xb0 + 128)
        var xd = x.unsafe_load[width=4](xb0 + 160)
        var xb1 = blk * SB_ELEMS + assign[3] * 4
        var xe = x.unsafe_load[width=4](xb1)
        var xf = x.unsafe_load[width=4](xb1 + 32)
        var xg = x.unsafe_load[width=4](xb1 + 128)
        var xh = x.unsafe_load[width=4](xb1 + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        var se = xe.reduce_add()
        var sf = xf.reduce_add()
        var sg = xg.reduce_add()
        var sh = xh.reduce_add()
        var bw0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var bw1 = (r1 * blocks_per_row + blk) * SB_WORDS
        acc0 += q5k_block_dot(
            w32, bw0, 0, qh_off, assign[0], xa, xbq, xc, xd, sa, sb, sc_, sd
        ) + q5k_block_dot(
            w32, bw0, 1, qh_off, assign[1], xe, xf, xg, xh, se, sf, sg, sh
        )
        acc1 += q5k_block_dot(
            w32, bw1, 0, qh_off, assign[0], xa, xbq, xc, xd, sa, sb, sc_, sd
        ) + q5k_block_dot(
            w32, bw1, 1, qh_off, assign[1], xe, xf, xg, xh, se, sf, sg, sh
        )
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
        if row0 + 1 < Int(rows):
            y[unsafe_offset=row0 + 1] = s1


def q5k_gemv_kernel_vdr_hoist_r2(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The two bit-identical wave-11 levers composed
    # (exploration arm): the hoisted header on the 2-row
    # tile. Per row the arithmetic is the VDR kernel's
    # exactly, through q5k_block_dot2, so each row's value
    # is bit-identical to the 4-row VDR kernel's. Launch
    # with vdr_grid(rows, VDR_R2_ROWS) and VDR_THREADS.
    var row0 = Int(block_idx.x) * VDR_R2_ROWS
    if row0 >= Int(rows):
        return
    # Cycle-1 fix L2: tile rows past the tensor
    # end clamp to row0 for the loads (in bounds;
    # the value is discarded) and each tail write
    # below is guarded by its row predicate.
    var r1 = row0 + 1 if row0 + 1 < Int(rows) else row0
    var lane = Int(thread_idx.x)
    var group = lane // VDR_GROUP_THREADS
    var t = lane % VDR_GROUP_THREADS
    var assign = q5k_vdr_assignment(t)
    var qh_off = 4 + t
    var blocks_per_row = Int(cols) // SB_ELEMS
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        VDR_R2_ROWS * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    for blk in range(group, blocks_per_row, VDR_GROUPS):
        var xb0 = blk * SB_ELEMS + assign[2] * 4
        var xa = x.unsafe_load[width=4](xb0)
        var xbq = x.unsafe_load[width=4](xb0 + 32)
        var xc = x.unsafe_load[width=4](xb0 + 128)
        var xd = x.unsafe_load[width=4](xb0 + 160)
        var xb1 = blk * SB_ELEMS + assign[3] * 4
        var xe = x.unsafe_load[width=4](xb1)
        var xf = x.unsafe_load[width=4](xb1 + 32)
        var xg = x.unsafe_load[width=4](xb1 + 128)
        var xh = x.unsafe_load[width=4](xb1 + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        var se = xe.reduce_add()
        var sf = xf.reduce_add()
        var sg = xg.reduce_add()
        var sh = xh.reduce_add()
        var bw0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var bw1 = (r1 * blocks_per_row + blk) * SB_WORDS
        acc0 += q5k_block_dot2(
            w32,
            bw0,
            qh_off,
            assign[0],
            assign[1],
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
            xe,
            xf,
            xg,
            xh,
            se,
            sf,
            sg,
            sh,
        )
        acc1 += q5k_block_dot2(
            w32,
            bw1,
            qh_off,
            assign[0],
            assign[1],
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
            xe,
            xf,
            xg,
            xh,
            se,
            sf,
            sg,
            sh,
        )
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
        if row0 + 1 < Int(rows):
            y[unsafe_offset=row0 + 1] = s1
