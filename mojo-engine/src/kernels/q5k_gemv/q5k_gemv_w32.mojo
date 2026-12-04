# q5k_gemv_w32.mojo - the Q5_K GEMV wave32 variant
# family (q5k_gemv_kernel_w32 and its assignment /
# scale / bit helpers), split out of q5k_gemv.mojo by
# the cycle-2 critic fix G060 (S3-R01-F3): one variant
# family per file, function bodies byte-identical to
# the pre-split file. Shared helpers stay in
# kernels.q5k_gemv.
#
# Wave F1-B (2026-11-29): the w32 shape restripes the
# Q5_K math over a full wave32 behind
# MOJO_ENGINE_GEMV_WAVE32; see the q5k_gemv.mojo
# header.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG,
    SB_ELEMS,
    SB_WORDS,
    f16_to_f32_gpu,
    q5k_packed_scales,
    q5k_qh_bit_quads,
    unpack4_f32,
)

comptime W32_THREADS = 128
comptime W32_GROUP_THREADS = 32
comptime W32_GROUPS = W32_THREADS // W32_GROUP_THREADS


def q5k_w32_assignment(t: Int) -> Tuple[Int, Int, Int, Int]:
    """The wave32 striping assignment (Wave F1-B): thread t
    of a 32-thread group owns ONE qs word of the super-block
    and the 8 elements it encodes. Returns (word_off,
    qh_off, chunk, elem_lo): word_off is the word's offset
    within the block in u32 units (12 + t: the 4 header words
    and 8 qh words precede the 32 qs words), qh_off is the
    thread's qh word offset (4 + t % 8, the same word the
    16-thread shape reads), chunk c = t // 8 selects the
    block quarter the word serves, and elem_lo is the first
    element of the word's low-nibble quad (64c + 4*(t % 8);
    the high-nibble quad sits 32 elements later, in
    sub-block 2c + 1). The 32 assignments tile the block's
    256 elements exactly once (the VM helper test proves
    the tiling)."""
    var c = t // 8
    var o = t % 8
    return (12 + t, 4 + o, c, 64 * c + 4 * o)


def q5k_w32_scale_pair(
    w1: UInt32, w2: UInt32, w3: UInt32, c: Int
) -> SIMD[DType.float32, 4]:
    """The (scale, scale, min, min) quad of sub-blocks 2c and
    2c + 1, selected from q5k_packed_scales' two quads:
    chunks 0/1 are the low pairs of halves 0/1, chunks 2/3
    the high pairs. Equal to dequant.scale_min_k4 on those
    indices (the VM helper test proves it)."""
    var half = c if c < 2 else c - 2
    var scales = q5k_packed_scales(w1, w2, w3, half)
    if c < 2:
        return scales[0]
    return scales[1]


def q5k_w32_bit_pair(
    qhw: UInt32, c: Int
) -> Tuple[SIMD[DType.float32, 4], SIMD[DType.float32, 4]]:
    """The fifth-bit quads of sub-blocks 2c and 2c + 1,
    selected from q5k_qh_bit_quads' four quads by the same
    low/high-pair rule as q5k_w32_scale_pair."""
    var half = c if c < 2 else c - 2
    var bits = q5k_qh_bit_quads(qhw, half)
    if c < 2:
        return (bits[0], bits[1])
    return (bits[2], bits[3])


def q5k_block_dot_w32(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    c: Int,
    qh_off: Int,
    w0_off: Int,
    xa: SIMD[DType.float32, 4],
    xbq: SIMD[DType.float32, 4],
    sa: Float32,
    sb: Float32,
) -> Float32:
    # One row's contribution from one super-block under the
    # striped assignment: q5k_block_dot narrowed to the two
    # sub-blocks a striped thread serves (its word's low and
    # high nibble quads), in the same d*sc*dot - dmin*m*sum
    # form.
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var scales = q5k_w32_scale_pair(hdr[1], hdr[2], hdr[3], c)
    var bits = q5k_w32_bit_pair(w32.unsafe_load[width=1](bw + qh_off), c)
    var w0 = w32.unsafe_load[width=1](bw + w0_off)
    var qa = unpack4_f32(w0 & 0x0F0F0F0F) + Float32(16.0) * bits[0]
    var qb = unpack4_f32((w0 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[1]
    return d * (
        scales[0] * (qa * xa).reduce_add() + scales[1] * (qb * xbq).reduce_add()
    ) - dmin * (scales[2] * sa + scales[3] * sb)


def q5k_gemv_kernel_w32(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    # The wave32-striped shape (Wave F1-B): the same 4-row
    # tile and the same per-element math as q5k_gemv_kernel,
    # but the reduction unit is one full wave32: W32_GROUPS
    # groups of 32 threads, one group per super-block in
    # flight, each thread owning one qs word (8 elements).
    # Butterfly xor 1/2/4/8/16 inside the aligned 32, then
    # the shared finish across groups. Behind
    # MOJO_ENGINE_GEMV_WAVE32; the tuned kernel above stays
    # the default until card proof promotes this one.
    var lane = Int(thread_idx.x)
    var group = lane // W32_GROUP_THREADS
    var t = lane % W32_GROUP_THREADS
    var assign = q5k_w32_assignment(t)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * W32_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    var acc3 = Float32(0.0)
    for blk in range(group, blocks_per_row, W32_GROUPS):
        var xb = blk * SB_ELEMS + assign[3]
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        acc0 += q5k_block_dot_w32(
            w32,
            (row0 * blocks_per_row + blk) * SB_WORDS,
            assign[2],
            assign[1],
            assign[0],
            xa,
            xbq,
            sa,
            sb,
        )
        acc1 += q5k_block_dot_w32(
            w32,
            ((row0 + 1) * blocks_per_row + blk) * SB_WORDS,
            assign[2],
            assign[1],
            assign[0],
            xa,
            xbq,
            sa,
            sb,
        )
        acc2 += q5k_block_dot_w32(
            w32,
            ((row0 + 2) * blocks_per_row + blk) * SB_WORDS,
            assign[2],
            assign[1],
            assign[0],
            xa,
            xbq,
            sa,
            sb,
        )
        acc3 += q5k_block_dot_w32(
            w32,
            ((row0 + 3) * blocks_per_row + blk) * SB_WORDS,
            assign[2],
            assign[1],
            assign[0],
            xa,
            xbq,
            sa,
            sb,
        )
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc0 += shuffle_xor(acc0, UInt32(8))
    acc0 += shuffle_xor(acc0, UInt32(16))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(8))
    acc1 += shuffle_xor(acc1, UInt32(16))
    acc2 += shuffle_xor(acc2, UInt32(1))
    acc2 += shuffle_xor(acc2, UInt32(2))
    acc2 += shuffle_xor(acc2, UInt32(4))
    acc2 += shuffle_xor(acc2, UInt32(8))
    acc2 += shuffle_xor(acc2, UInt32(16))
    acc3 += shuffle_xor(acc3, UInt32(1))
    acc3 += shuffle_xor(acc3, UInt32(2))
    acc3 += shuffle_xor(acc3, UInt32(4))
    acc3 += shuffle_xor(acc3, UInt32(8))
    acc3 += shuffle_xor(acc3, UInt32(16))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=W32_GROUPS + group] = acc1
        shared[unsafe_offset=2 * W32_GROUPS + group] = acc2
        shared[unsafe_offset=3 * W32_GROUPS + group] = acc3
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        var s2 = Float32(0.0)
        var s3 = Float32(0.0)
        for g in range(W32_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=W32_GROUPS + g]
            s2 += shared[unsafe_offset=2 * W32_GROUPS + g]
            s3 += shared[unsafe_offset=3 * W32_GROUPS + g]
        y[unsafe_offset=row0] = s0
        y[unsafe_offset=row0 + 1] = s1
        y[unsafe_offset=row0 + 2] = s2
        y[unsafe_offset=row0 + 3] = s3
