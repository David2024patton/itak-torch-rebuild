# q5k_gemv_g16.mojo - the Q5_K GEMV VDR 16-group
# variant (q5k_gemv_kernel_vdr_g16), split out of
# q5k_gemv.mojo by the cycle-2 critic fix G060
# (S3-R01-F3): one variant family per file, function
# body byte-identical to the pre-split file. Shared
# helpers stay in kernels.q5k_gemv; the VDR group
# geometry lives in kernels.q5k_gemv_vdr.
#
# The g16 shape's per-row partial structure differs
# from the VDR kernel's, so it is NOT bit-identical
# to it; see the q5k_gemv.mojo header.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG,
    SB_ELEMS,
    SB_WORDS,
    q5k_block_dot,
    q5k_vdr_assignment,
)
from kernels.q5k_gemv.q5k_gemv_vdr import VDR_GROUP_THREADS

comptime VDR_G16_THREADS = 128
comptime VDR_G16_GROUPS = VDR_G16_THREADS // VDR_GROUP_THREADS


def q5k_gemv_kernel_vdr_g16(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR shape widened to 16 groups of 8 (Beat-It
    # Wave 11 exploration arm): 128 threads per workgroup,
    # the 26 blocks of a row spread over 16 groups instead
    # of 8. Each thread's per-block math is the VDR
    # kernel's, but the row's partial structure differs
    # (16 group partials, a different block-to-thread
    # assignment), so this kernel's results are NOT
    # bit-identical to the VDR kernel's; it is an
    # exploration arm whose promotion would be a numerics
    # question, exactly as the wave-11 brief's bar states.
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    if row0 >= Int(rows):
        return
    # Cycle-1 fix L2: tile rows past the tensor
    # end clamp to row0 for the loads (in bounds;
    # the value is discarded) and each tail write
    # below is guarded by its row predicate.
    var r1 = row0 + 1 if row0 + 1 < Int(rows) else row0
    var r2 = row0 + 2 if row0 + 2 < Int(rows) else row0
    var r3 = row0 + 3 if row0 + 3 < Int(rows) else row0
    var lane = Int(thread_idx.x)
    var group = lane // VDR_GROUP_THREADS
    var t = lane % VDR_GROUP_THREADS
    var assign = q5k_vdr_assignment(t)
    var qh_off = 4 + t
    var blocks_per_row = Int(cols) // SB_ELEMS
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * VDR_G16_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    var acc3 = Float32(0.0)
    for blk in range(group, blocks_per_row, VDR_G16_GROUPS):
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
        var bw2 = (r2 * blocks_per_row + blk) * SB_WORDS
        var bw3 = (r3 * blocks_per_row + blk) * SB_WORDS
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
        acc2 += q5k_block_dot(
            w32, bw2, 0, qh_off, assign[0], xa, xbq, xc, xd, sa, sb, sc_, sd
        ) + q5k_block_dot(
            w32, bw2, 1, qh_off, assign[1], xe, xf, xg, xh, se, sf, sg, sh
        )
        acc3 += q5k_block_dot(
            w32, bw3, 0, qh_off, assign[0], xa, xbq, xc, xd, sa, sb, sc_, sd
        ) + q5k_block_dot(
            w32, bw3, 1, qh_off, assign[1], xe, xf, xg, xh, se, sf, sg, sh
        )
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    acc2 += shuffle_xor(acc2, UInt32(1))
    acc2 += shuffle_xor(acc2, UInt32(2))
    acc2 += shuffle_xor(acc2, UInt32(4))
    acc3 += shuffle_xor(acc3, UInt32(1))
    acc3 += shuffle_xor(acc3, UInt32(2))
    acc3 += shuffle_xor(acc3, UInt32(4))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=VDR_G16_GROUPS + group] = acc1
        shared[unsafe_offset=2 * VDR_G16_GROUPS + group] = acc2
        shared[unsafe_offset=3 * VDR_G16_GROUPS + group] = acc3
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        var s2 = Float32(0.0)
        var s3 = Float32(0.0)
        for g in range(VDR_G16_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=VDR_G16_GROUPS + g]
            s2 += shared[unsafe_offset=2 * VDR_G16_GROUPS + g]
            s3 += shared[unsafe_offset=3 * VDR_G16_GROUPS + g]
        y[unsafe_offset=row0] = s0
        if row0 + 1 < Int(rows):
            y[unsafe_offset=row0 + 1] = s1
        if row0 + 2 < Int(rows):
            y[unsafe_offset=row0 + 2] = s2
        if row0 + 3 < Int(rows):
            y[unsafe_offset=row0 + 3] = s3
