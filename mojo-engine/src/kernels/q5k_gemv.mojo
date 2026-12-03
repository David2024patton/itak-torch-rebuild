# q5k_gemv.mojo - the Q5_K GEMV kernel (K3 family) for the
# Mojo/MAX engine. Lane A3 (straight port), tuned in lane
# mojo-d3-gemv (Wave D, 2026-11-07).
#
# Real Glimmer shape served (census 2026-10-29, see
# crates/muse-glimmer/src/weights.rs: "output.weight: the
# untied output head (Q5_K in the real file)", and
# crates/wgpu-compute/examples/k3_check.rs):
#   output.weight  [6656 in, 202048 out] Q5_K
# The math mirrors crates/gguf/src/dequant.rs dequant_q5_k term
# for term via kernels/dequant.mojo (176-byte super-block:
# d, dmin, 12 scale bytes, qh[16..48], ql[48..176]). The CPU
# twin below is byte-behaved and unchanged by the tuning.
#
# TUNED SHAPE (Wave D): the shipped wgpu K3 structure
# (crates/wgpu-compute/src/kernels/k3_q5k_gemv.rs, its
# shipped_shape r2sg - K1's own tuned shape, confirmed best
# for the head's 26-blocks-per-row geometry by K3's bench
# matrix), with the tile widened on this engine's own
# evidence: 4 rows per 128-thread workgroup as 8 groups of
# 16, one 16-thread group per Q5_K super-block, packed scale
# extraction from the header words loaded as one vec4,
# activation quads loaded once per super-block and shared by
# every row of the tile, per-sub-block dots in the
# d*sc*dot(q,x) - dmin*m*sum(x) form (factored as
# q5k_block_dot), and a segmented shuffle_xor butterfly plus
# a short shared-memory finish. The ladder: the 2-row form
# measured 337.38 GB/s median in window 1; the 4-row form
# beat it in every window-2 rep (median 361.92 against the
# 2-row's 341.30 in the same window) and was promoted; the
# port it replaced measured 35.40. The one addition over K1
# is the fifth-bit assembly: one qh word per thread (its
# four bytes are the high bits of its four positions in
# every sub-block) and, per sub-block, the bit plane
# (qh >> s) & 0x01010101 unpacked to the vec4 of bits the
# quant quads need. A Q5_K block is 176 bytes, a whole
# number of words, so unlike Q6_K every load is a direct
# aligned u32 load, exactly as in K1.
#
# Wave F1-B (2026-11-29): q5k_gemv_kernel_w32 below restripes
# the same math over a full wave32 (one qs word, 8 elements,
# per thread; butterfly across the aligned 32) behind
# MOJO_ENGINE_GEMV_WAVE32. The tuned kernel above stays the
# default; the standalone entry takes --w32 to time the
# variant on the fixture.
#
# Beat-It Wave 11 (2026-12-01): the wave-9 decode pricing
# put this kernel family's VDR shape at 673 GB/s on the
# head slot (202,048 x 6,656, 924.6 MB, once per token)
# against 850-946 GB/s for the Q4_K VDR GEMVs. Three
# exploration variants join the file below the VDR kernel:
# q5k_gemv_kernel_vdr_hoist (the super-block header loaded
# and decoded ONCE per row-block instead of once per half;
# each half's dot expression is evaluated exactly as
# q5k_block_dot evaluates it, so the route is bit-identical
# to the VDR kernel by construction), q5k_gemv_kernel_vdr_r2
# (the VDR shape on the K1 family's 2-row tile), and
# q5k_gemv_kernel_vdr_g16 (the VDR shape widened to 16
# groups of 8; its per-row partial structure differs from
# the VDR kernel's, so it is NOT bit-identical to it). The
# wave's microbench (tests/server_proof_head_price11.mojo)
# prices all of them at the real head shape; the bench
# note bench/mojo-engine-beat-it-head11-2026-12-01.md
# carries the verdicts. Verdict, same day: the header
# reload was never the cost (loads stub 869.53 against
# loads_hoist 870.84 GB/s; hoist 666.50 against the VDR
# kernel's 666.21); the 2-row tile carries the win
# (r2 779.11) and the composed hoist_r2 kernel is the
# promoted route (786.74 GB/s, HEAD_CMP 0 mismatches,
# bit-identical), selected at even row counts with the
# per-row hoist kernel as the odd-row fallback.
#
# Every bad input shape gets a named REFUSAL line and exit 2.
# Standalone usage mirrors k1_gemv:
#   q5k_gemv <fixture_dir> [--rows N] [--cols N] [--iters N]
#            [--warmup N] [--out PATH] [--w32]
# Defaults: rows 202048, cols 6656 (output.weight), fixture
# files weights_q5k.bin / input_f32.bin in the fixture dir.

from std.time import perf_counter_ns
from std.sys import argv, exit
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation, bitcast

from diag import log_debug
from kernels.k1_gemv import vdr_grid
from kernels.dequant import q5k_element_list, note_loaded

comptime THREADS = 128
comptime ROWS_PER_WG = 4
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS
comptime SB_ELEMS = 256
comptime SB_BYTES = 176
comptime SB_WORDS = SB_BYTES // 4


def refuse(what: String, detail: String) -> None:
    print("REFUSAL q5k_gemv_mojo: ", what, ": ", detail, sep="")
    exit(2)


def f16_to_f32_gpu(bits: UInt32) -> Float32:
    # Bit-trick f16 -> f32 for the GPU path, the same
    # construction k1_gemv.mojo carries (and the shipped wgpu
    # kernels use): normals rebias the exponent into f32 bits
    # directly, subnormals go through frac * 2^-24 (exact),
    # inf/NaN keep their class.
    var sign = (bits >> 15) & 1
    var exp = (bits >> 10) & 31
    var frac = bits & 1023
    if exp == 31:
        return bitcast[DType.float32, 1](
            SIMD[DType.uint32, 1]((sign << 31) | 0x7F800000 | (frac << 13))
        )
    if exp == 0:
        var v = Float32(frac) * Float32(5.9604644775390625e-08)
        if sign == 1:
            return -v
        return v
    return bitcast[DType.float32, 1](
        SIMD[DType.uint32, 1]((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    )


def unpack4_f32(word: UInt32) -> SIMD[DType.float32, 4]:
    # WGSL unpack4xU8: the word's 4 bytes, low byte first, as
    # f32. Identical to k1_gemv.mojo's helper.
    var wv = SIMD[DType.uint32, 4](word)
    var sh = SIMD[DType.uint32, 4](0, 8, 16, 24)
    return ((wv >> sh) & UInt32(0xFF)).cast[DType.float32]()


def q5k_packed_scales(
    w1: UInt32, w2: UInt32, w3: UInt32, half: Int
) -> Tuple[SIMD[DType.float32, 4], SIMD[DType.float32, 4]]:
    # The packed scale extraction, identical to K1's (the 12
    # scale bytes are packed the same way in Q4_K and Q5_K):
    # header words 1..3 yield, for block half `half`, the
    # (scale, scale, min, min) quads of sub-blocks 2h, 2h+1
    # and 2h+4, 2h+5, equal to dequant.scale_min_k4 on those
    # indices (the VM helper test proves the equality).
    var s16 = (w1 >> UInt32(16 * half)) & 0xFFFF
    var m16 = (w2 >> UInt32(16 * half)) & 0xFFFF
    var h16 = (w3 >> UInt32(16 * half)) & 0xFFFF
    var lo = (m16 << 16) | s16
    var sc_lo = unpack4_f32(lo & 0x3F3F3F3F)
    var hi = (((h16 << 12) | h16) & 0x0F0F0F0F) | ((lo & 0xC0C0C0C0) >> 2)
    var sc_hi = unpack4_f32(hi)
    return (sc_lo, sc_hi)


def q5k_qh_bit_quads(
    qhw: UInt32, half: Int
) -> Tuple[
    SIMD[DType.float32, 4],
    SIMD[DType.float32, 4],
    SIMD[DType.float32, 4],
    SIMD[DType.float32, 4],
]:
    # The fifth-bit quads for one thread's four positions:
    # bit s of byte j of the qh word is the fifth bit of the
    # thread's j-th element in sub-block s. Returns the bit
    # quads (each element 0.0 or 1.0) for the four sub-blocks
    # this thread serves, 2h, 2h+1, 2h+4, 2h+5, in that
    # order; the quant quads add 16 * bits to their nibbles.
    # The shifts and mask are the wgpu K3 shader's.
    var bits_a = unpack4_f32((qhw >> UInt32(2 * half)) & 0x01010101)
    var bits_b = unpack4_f32((qhw >> UInt32(2 * half + 1)) & 0x01010101)
    var bits_c = unpack4_f32((qhw >> UInt32(2 * half + 4)) & 0x01010101)
    var bits_d = unpack4_f32((qhw >> UInt32(2 * half + 5)) & 0x01010101)
    return (bits_a, bits_b, bits_c, bits_d)


def q5k_block_dot(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    half: Int,
    qh_off: Int,
    w0_off: Int,
    xa: SIMD[DType.float32, 4],
    xbq: SIMD[DType.float32, 4],
    xc: SIMD[DType.float32, 4],
    xd: SIMD[DType.float32, 4],
    sa: Float32,
    sb: Float32,
    sc_: Float32,
    sd: Float32,
) -> Float32:
    # One row's contribution from one super-block (the tuned
    # kernel's per-row body, factored for the rows=4 tile).
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var scales = q5k_packed_scales(hdr[1], hdr[2], hdr[3], half)
    var bits = q5k_qh_bit_quads(w32.unsafe_load[width=1](bw + qh_off), half)
    var w0 = w32.unsafe_load[width=1](bw + w0_off)
    var w1 = w32.unsafe_load[width=1](bw + w0_off + 16)
    var qa = unpack4_f32(w0 & 0x0F0F0F0F) + Float32(16.0) * bits[0]
    var qb = unpack4_f32((w0 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[1]
    var qc = unpack4_f32(w1 & 0x0F0F0F0F) + Float32(16.0) * bits[2]
    var qd = unpack4_f32((w1 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[3]
    return d * (
        scales[0][0] * (qa * xa).reduce_add()
        + scales[0][1] * (qb * xbq).reduce_add()
        + scales[1][0] * (qc * xc).reduce_add()
        + scales[1][1] * (qd * xd).reduce_add()
    ) - dmin * (
        scales[0][2] * sa
        + scales[0][3] * sb
        + scales[1][2] * sc_
        + scales[1][3] * sd
    )


def q5k_gemv_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    # The r4sg shape (see the file header): ROWS_PER_WG rows
    # per workgroup, activation quads loaded once per
    # super-block and shared by every row of the tile, each
    # row's block contribution computed by q5k_block_dot.
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var half = t // 8
    var v = t % 8
    var w0_off = 12 + 8 * half + v
    var qh_off = 4 + v
    var yv = 16 * half + v
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    var acc2 = Float32(0.0)
    var acc3 = Float32(0.0)
    for blk in range(group, blocks_per_row, GROUPS):
        var xb = blk * SB_ELEMS + yv * 4
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var xc = x.unsafe_load[width=4](xb + 128)
        var xd = x.unsafe_load[width=4](xb + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        acc0 += q5k_block_dot(
            w32,
            (row0 * blocks_per_row + blk) * SB_WORDS,
            half,
            qh_off,
            w0_off,
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
        )
        acc1 += q5k_block_dot(
            w32,
            ((row0 + 1) * blocks_per_row + blk) * SB_WORDS,
            half,
            qh_off,
            w0_off,
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
        )
        acc2 += q5k_block_dot(
            w32,
            ((row0 + 2) * blocks_per_row + blk) * SB_WORDS,
            half,
            qh_off,
            w0_off,
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
        )
        acc3 += q5k_block_dot(
            w32,
            ((row0 + 3) * blocks_per_row + blk) * SB_WORDS,
            half,
            qh_off,
            w0_off,
            xa,
            xbq,
            xc,
            xd,
            sa,
            sb,
            sc_,
            sd,
        )
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc0 += shuffle_xor(acc0, UInt32(8))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(8))
    acc2 += shuffle_xor(acc2, UInt32(1))
    acc2 += shuffle_xor(acc2, UInt32(2))
    acc2 += shuffle_xor(acc2, UInt32(4))
    acc2 += shuffle_xor(acc2, UInt32(8))
    acc3 += shuffle_xor(acc3, UInt32(1))
    acc3 += shuffle_xor(acc3, UInt32(2))
    acc3 += shuffle_xor(acc3, UInt32(4))
    acc3 += shuffle_xor(acc3, UInt32(8))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=GROUPS + group] = acc1
        shared[unsafe_offset=2 * GROUPS + group] = acc2
        shared[unsafe_offset=3 * GROUPS + group] = acc3
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        var s2 = Float32(0.0)
        var s3 = Float32(0.0)
        for g in range(GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=GROUPS + g]
            s2 += shared[unsafe_offset=2 * GROUPS + g]
            s3 += shared[unsafe_offset=3 * GROUPS + g]
        y[unsafe_offset=row0] = s0
        y[unsafe_offset=row0 + 1] = s1
        y[unsafe_offset=row0 + 2] = s2
        y[unsafe_offset=row0 + 3] = s3


comptime VDR_THREADS = 64
comptime VDR_GROUP_THREADS = 8
comptime VDR_GROUPS = VDR_THREADS // VDR_GROUP_THREADS


def q5k_vdr_assignment(t: Int) -> Tuple[Int, Int, Int, Int]:
    """The VDR assignment for Q5_K (Tuning wave C2, block
    0007's recipe): thread t of an 8-thread group owns BOTH
    halves of the super-block at column v = t, 32 elements
    per block, double the tuned kernel's 16. Returns
    (w0_off_h0, w0_off_h1, yv_h0, yv_h1): the qs word
    offsets (u32 units, header included) and quad-column
    bases of halves 0 and 1, exactly the tuned kernel's
    formulas at h = 0 and h = 1 with v = t. The qh word
    offset (4 + t) is half-independent and not returned.
    The 8 threads' assignments tile the block's 256
    elements exactly once (the VM helper test proves the
    tiling)."""
    return (12 + t, 12 + 8 + t, t, 16 + t)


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


def q5k_half_dot_decoded(
    d: Float32,
    dmin: Float32,
    scales: Tuple[SIMD[DType.float32, 4], SIMD[DType.float32, 4]],
    bits: Tuple[
        SIMD[DType.float32, 4],
        SIMD[DType.float32, 4],
        SIMD[DType.float32, 4],
        SIMD[DType.float32, 4],
    ],
    w0: UInt32,
    w1: UInt32,
    xa: SIMD[DType.float32, 4],
    xbq: SIMD[DType.float32, 4],
    xc: SIMD[DType.float32, 4],
    xd: SIMD[DType.float32, 4],
    sa: Float32,
    sb: Float32,
    sc_: Float32,
    sd: Float32,
) -> Float32:
    # q5k_block_dot's return expression over an already
    # decoded header: the same terms in the same order, so
    # a caller that decodes the header once and calls this
    # per half produces exactly the values q5k_block_dot
    # produces per half. The loads and the header decode
    # are the caller's; the arithmetic is shared by
    # construction (this IS the expression, factored).
    var qa = unpack4_f32(w0 & 0x0F0F0F0F) + Float32(16.0) * bits[0]
    var qb = unpack4_f32((w0 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[1]
    var qc = unpack4_f32(w1 & 0x0F0F0F0F) + Float32(16.0) * bits[2]
    var qd = unpack4_f32((w1 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[3]
    return d * (
        scales[0][0] * (qa * xa).reduce_add()
        + scales[0][1] * (qb * xbq).reduce_add()
        + scales[1][0] * (qc * xc).reduce_add()
        + scales[1][1] * (qd * xd).reduce_add()
    ) - dmin * (
        scales[0][2] * sa
        + scales[0][3] * sb
        + scales[1][2] * sc_
        + scales[1][3] * sd
    )


def q5k_block_dot2(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    qh_off: Int,
    w0_off_h0: Int,
    w0_off_h1: Int,
    xa: SIMD[DType.float32, 4],
    xbq: SIMD[DType.float32, 4],
    xc: SIMD[DType.float32, 4],
    xd: SIMD[DType.float32, 4],
    sa: Float32,
    sb: Float32,
    sc_: Float32,
    sd: Float32,
    xe: SIMD[DType.float32, 4],
    xf: SIMD[DType.float32, 4],
    xg: SIMD[DType.float32, 4],
    xh: SIMD[DType.float32, 4],
    se: Float32,
    sf: Float32,
    sg: Float32,
    sh: Float32,
) -> Float32:
    # One row's contribution from one super-block, BOTH
    # halves, from one header load (Beat-It Wave 11): the
    # VDR kernel's per-block work with the header vec4 and
    # the qh word loaded once instead of once per half
    # (the halves share them: the header carries both
    # halves' scales, the qh word carries both halves'
    # bit planes). Returns dot(half 0) + dot(half 1) with
    # each half evaluated by q5k_half_dot_decoded, the
    # factored q5k_block_dot expression, in the VDR
    # kernel's own order: the sum is bit-identical to the
    # two q5k_block_dot calls it replaces.
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var qhw = w32.unsafe_load[width=1](bw + qh_off)
    var dot0 = q5k_half_dot_decoded(
        d,
        dmin,
        q5k_packed_scales(hdr[1], hdr[2], hdr[3], 0),
        q5k_qh_bit_quads(qhw, 0),
        w32.unsafe_load[width=1](bw + w0_off_h0),
        w32.unsafe_load[width=1](bw + w0_off_h0 + 16),
        xa,
        xbq,
        xc,
        xd,
        sa,
        sb,
        sc_,
        sd,
    )
    var dot1 = q5k_half_dot_decoded(
        d,
        dmin,
        q5k_packed_scales(hdr[1], hdr[2], hdr[3], 1),
        q5k_qh_bit_quads(qhw, 1),
        w32.unsafe_load[width=1](bw + w0_off_h1),
        w32.unsafe_load[width=1](bw + w0_off_h1 + 16),
        xe,
        xf,
        xg,
        xh,
        se,
        sf,
        sg,
        sh,
    )
    return dot0 + dot1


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


def q5k_gemv_cpu(
    w: List[UInt8], x: List[Float32], rows: Int, cols: Int
) raises -> List[Float32]:
    """The Q5_K math on the host: dequant + dot per row.

    Identical math to q5k_gemv_kernel, sequential accumulation.
    Raises a named error on a bad shape.
    """
    # Cycle-1 fix L16: zero extent refuses by name (see
    # k1_gemv_cpu).
    if rows == 0 or cols == 0:
        raise Error(
            "gemv_zero_extent: q5k_gemv_cpu got rows "
            + String(rows)
            + " cols "
            + String(cols)
            + "; a zero extent is a malformed shape, not an"
            + " empty result"
        )
    if cols % SB_ELEMS != 0:
        raise Error(
            "q5k_gemv_cpu_bad_shape: cols must be a multiple of 256"
            " (Q5_K super-block), got "
            + String(cols)
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    if len(w) != rows * row_bytes:
        raise Error(
            "q5k_gemv_cpu_bad_shape: weights have "
            + String(len(w))
            + " bytes, expected "
            + String(rows * row_bytes)
        )
    if len(x) != cols:
        raise Error(
            "q5k_gemv_cpu_bad_shape: input has "
            + String(len(x))
            + " f32, expected "
            + String(cols)
        )
    var y = List[Float32](capacity=rows)
    y.resize(rows, Float32(0.0))
    for row in range(rows):
        var base = row * row_bytes
        var acc = Float32(0.0)
        for col in range(cols):
            var sb_off = base + (col >> 8) * SB_BYTES
            acc += q5k_element_list(w, sb_off, col & 255) * x[col]
        y[row] = acc
    _ = note_loaded("q5k_gemv.cpu", rows, cols)
    return y^


def read_file_exact(path: String, expected: Int) raises -> List[UInt8]:
    with open(path, "r") as f:
        var data = f.read_bytes(expected + 1)
        if len(data) != expected:
            print(
                "REFUSAL q5k_gemv_mojo: fixture size mismatch: ",
                path,
                " has ",
                len(data),
                " readable bytes, expected ",
                expected,
                sep="",
            )
            exit(2)
        return data^


def arg_value(args: List[String], flag: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default

def arg_int(args: List[String], flag: String, default: String) -> Int:
    """arg_value with the numeric validation routed through
    refuse(): a non-integer value is a named refusal with
    exit 2, never an unhandled Int() crash."""
    var raw = arg_value(args, flag, default)
    try:
        return Int(raw)
    except:
        refuse("bad value", flag + " must be an integer, got " + raw)
        return 0



def arg_present(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        refuse(
            "usage",
            (
                "q5k_gemv <fixture_dir> [--rows N] [--cols N] [--iters N]"
                " [--warmup N] [--out PATH]"
            ),
        )
    var fixture_dir = args[1]
    var rows = arg_int(args, "--rows", "202048")
    var cols = arg_int(args, "--cols", "6656")
    var iters = arg_int(args, "--iters", "0")
    var warmup = arg_int(args, "--warmup", "3")
    var out_path = arg_value(args, "--out", fixture_dir + "/mojo_out_f32.bin")
    var w32 = arg_present(args, "--w32")
    var vdr = arg_present(args, "--vdr")
    if cols % SB_ELEMS != 0:
        refuse(
            "bad shape",
            "cols must be a multiple of 256 (Q5_K super-block), got "
            + String(cols),
        )
    if rows % ROWS_PER_WG != 0:
        refuse(
            "bad shape",
            "rows must be a multiple of the 4-row workgroup tile, got "
            + String(rows),
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    var weights_bytes = rows * row_bytes
    _ = log_debug("q5k_gemv.load", "fixture dir " + fixture_dir)
    var w_host = read_file_exact(
        fixture_dir + "/weights_q5k.bin", weights_bytes
    )
    var x_host = read_file_exact(fixture_dir + "/input_f32.bin", cols * 4)
    _ = log_debug(
        "q5k_gemv.load",
        "weights "
        + String(weights_bytes)
        + " bytes, input "
        + String(cols)
        + " f32",
    )

    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](weights_bytes)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](cols)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](rows)
    var w_src = ctx.enqueue_create_host_buffer[DType.uint8](weights_bytes)
    var x_src = ctx.enqueue_create_host_buffer[DType.float32](cols)
    for i in range(weights_bytes):
        w_src[i] = w_host[i]
    for i in range(cols):
        var p = x_host.unsafe_ptr().unsafe_bitcast[Float32]()
        x_src[i] = p[unsafe_offset=i]
    ctx.enqueue_copy(src_buf=w_src, dst_buf=w_dev)
    ctx.enqueue_copy(src_buf=x_src, dst_buf=x_dev)
    _ = log_debug("q5k_gemv.device", "fixture uploaded")

    if vdr:
        ctx.enqueue_function[q5k_gemv_kernel_vdr](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            Int32(rows),
            grid_dim=vdr_grid(rows, ROWS_PER_WG),
            block_dim=VDR_THREADS,
        )
    elif w32:
        ctx.enqueue_function[q5k_gemv_kernel_w32](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            grid_dim=rows // ROWS_PER_WG,
            block_dim=W32_THREADS,
        )
    else:
        ctx.enqueue_function[q5k_gemv_kernel](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            grid_dim=rows // ROWS_PER_WG,
            block_dim=THREADS,
        )
    ctx.synchronize()
    _ = log_debug("q5k_gemv.run", "correctness launch done")

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](rows)
    ctx.enqueue_copy(src_buf=o_dev, dst_buf=o_host)
    ctx.synchronize()
    var out_bytes = List[UInt8](capacity=rows * 4)
    out_bytes.resize(rows * 4, UInt8(0))
    var op = out_bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(rows):
        op[unsafe_offset=i] = o_host[i]
    with open(out_path, "w") as f:
        f.write_bytes(out_bytes)
    print("MOJO_OUT wrote", out_path, rows, "f32")

    if iters > 0:
        for _ in range(warmup):
            if vdr:
                ctx.enqueue_function[q5k_gemv_kernel_vdr](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    Int32(rows),
                    grid_dim=vdr_grid(rows, ROWS_PER_WG),
                    block_dim=VDR_THREADS,
                )
            elif w32:
                ctx.enqueue_function[q5k_gemv_kernel_w32](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=W32_THREADS,
                )
            else:
                ctx.enqueue_function[q5k_gemv_kernel](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=THREADS,
                )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            if vdr:
                ctx.enqueue_function[q5k_gemv_kernel_vdr](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    Int32(rows),
                    grid_dim=vdr_grid(rows, ROWS_PER_WG),
                    block_dim=VDR_THREADS,
                )
            elif w32:
                ctx.enqueue_function[q5k_gemv_kernel_w32](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=W32_THREADS,
                )
            else:
                ctx.enqueue_function[q5k_gemv_kernel](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=THREADS,
                )
        ctx.synchronize()
        var elapsed = Float64(perf_counter_ns() - t0) / 1.0e9
        var streamed = Float64(weights_bytes) * Float64(iters)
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
