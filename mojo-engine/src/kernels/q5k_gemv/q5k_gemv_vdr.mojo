# q5k_gemv_vdr.mojo - the Q5_K GEMV VDR variant family
# (q5k_gemv_kernel_vdr and q5k_gemv_kernel_vdr_hoist),
# split out of q5k_gemv.mojo by the cycle-2 critic fix
# G060 (S3-R01-F3): one variant family per file, function
# bodies byte-identical to the pre-split file. Shared
# helpers and comptimes stay in kernels.q5k_gemv.
#
# The VDR shape and its pricing are recorded in the
# q5k_gemv.mojo header (Beat-It Wave 11, 2026-12-01).

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG,
    SB_ELEMS,
    SB_WORDS,
    q5k_block_dot,
    q5k_block_dot2,
    q5k_vdr_assignment,
)

comptime VDR_THREADS = 64
comptime VDR_GROUP_THREADS = 8
comptime VDR_GROUPS = VDR_THREADS // VDR_GROUP_THREADS


def q5k_gemv_kernel_vdr(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR shape (Tuning wave C2): the tuned kernel's
    # 4-row tile and per-element math (through the factored
    # q5k_block_dot, called once per half), but groups are
    # 8 threads wide and each thread serves both halves of
    # its block (32 elements). NOT the wave32 striping
    # assignment (measured slower on gfx1100 and rejected):
    # the group stays narrow, the per-thread load widens.
    # The grid carries the recipe's stall pad (vdr_grid,
    # in k1_gemv); padded workgroups return before any
    # load. Reduction: butterfly xor 1/2/4 inside the
    # aligned 8, then the shared finish across groups.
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
        ROWS_PER_WG * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    var acc3 = Float32(0.0)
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
        shared[unsafe_offset=VDR_GROUPS + group] = acc1
        shared[unsafe_offset=2 * VDR_GROUPS + group] = acc2
        shared[unsafe_offset=3 * VDR_GROUPS + group] = acc3
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        var s2 = Float32(0.0)
        var s3 = Float32(0.0)
        for g in range(VDR_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=VDR_GROUPS + g]
            s2 += shared[unsafe_offset=2 * VDR_GROUPS + g]
            s3 += shared[unsafe_offset=3 * VDR_GROUPS + g]
        y[unsafe_offset=row0] = s0
        if row0 + 1 < Int(rows):
            y[unsafe_offset=row0 + 1] = s1
        if row0 + 2 < Int(rows):
            y[unsafe_offset=row0 + 2] = s2
        if row0 + 3 < Int(rows):
            y[unsafe_offset=row0 + 3] = s3


def q5k_gemv_kernel_vdr_hoist(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR shape with the hoisted header (Beat-It
    # Wave 11): identical tile, assignment, block order,
    # butterfly, and shared finish to q5k_gemv_kernel_vdr;
    # the only change is inside the block loop, where
    # q5k_block_dot2 loads each super-block's header and
    # qh word once per row instead of once per half. The
    # per-row arithmetic is the VDR kernel's, term for
    # term, so the route is bit-identical to it.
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
        ROWS_PER_WG * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    var acc3 = Float32(0.0)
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
        var bw2 = (r2 * blocks_per_row + blk) * SB_WORDS
        var bw3 = (r3 * blocks_per_row + blk) * SB_WORDS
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
        acc2 += q5k_block_dot2(
            w32,
            bw2,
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
        acc3 += q5k_block_dot2(
            w32,
            bw3,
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
    acc2 += shuffle_xor(acc2, UInt32(1))
    acc2 += shuffle_xor(acc2, UInt32(2))
    acc2 += shuffle_xor(acc2, UInt32(4))
    acc3 += shuffle_xor(acc3, UInt32(1))
    acc3 += shuffle_xor(acc3, UInt32(2))
    acc3 += shuffle_xor(acc3, UInt32(4))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=VDR_GROUPS + group] = acc1
        shared[unsafe_offset=2 * VDR_GROUPS + group] = acc2
        shared[unsafe_offset=3 * VDR_GROUPS + group] = acc3
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        var s2 = Float32(0.0)
        var s3 = Float32(0.0)
        for g in range(VDR_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=VDR_GROUPS + g]
            s2 += shared[unsafe_offset=2 * VDR_GROUPS + g]
            s3 += shared[unsafe_offset=3 * VDR_GROUPS + g]
        y[unsafe_offset=row0] = s0
        if row0 + 1 < Int(rows):
            y[unsafe_offset=row0 + 1] = s1
        if row0 + 2 < Int(rows):
            y[unsafe_offset=row0 + 2] = s2
        if row0 + 3 < Int(rows):
            y[unsafe_offset=row0 + 3] = s3
