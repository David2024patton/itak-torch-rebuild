# k1_gemv.mojo - the K1 Q4_K GEMV kernel, founding kernel citizen
# of the Mojo/MAX engine (mojo-engine/src/kernels/).
#
# Carried over from the kernel test lane's bench port
# (bench/mojo/k1_gemv.mojo, bench/mojo-kernel-test-2026-11-07.md)
# and adapted to this engine's seams: debug lines flow through
# src/diag.mojo (MOJO_ENGINE_DEBUG), not an ad hoc per-kernel
# flag. TUNED in lane mojo-a2-k1 (2026-11-07): the straight port
# recorded 39.8 GB/s median against the tuned wgpu K1's 838.4
# (see DESIGN.md, the speed law); the GPU kernel below now
# mirrors the shipped wgpu r2sg shape (see
# crates/wgpu-compute/src/kernels/k1_q4k_gemv.rs, llama family):
# 2 rows per workgroup, 128 threads as 8 groups of 16, one
# 16-thread group per Q4_K super-block, packed scale extraction
# from the 3 header words, activation quads loaded once per
# super-block and shared by both rows, per-sub-block dot
# products in the d*sc*dot(q,x) - dmin*m*sum(x) form, and a
# segmented shuffle butterfly (xor 1/2/4/8, never crossing the
# aligned 16) plus a short shared-memory finish. The ladder of
# measured iterations is recorded in the lane's bench note.
#
# The math is the same Q4_K GEMV as crates/wgpu-compute's K1
# kernel (ggml Q4_K super-block dequant plus a dot product per
# output row). k1_gemv_cpu below runs the identical math on the
# host for fixture tests on machines without a GPU.
#
# Wave F1-B (2026-11-29): k1_gemv_kernel_w32 below restripes
# the same math over a full wave32 (one qs word, 8 elements,
# per thread; butterfly across the aligned 32) behind
# MOJO_ENGINE_GEMV_WAVE32. The tuned kernel above stays the
# default; the standalone entry takes --w32 to time the
# variant on the fixture.
#
# Every bad input shape gets a named REFUSAL line and exit 2.
#
# Standalone usage (bench/fixture entry, unchanged from the
# kernel test):
#   k1_gemv <fixture_dir> [--rows N] [--cols N] [--iters N]
#           [--warmup N] [--out PATH] [--w32]
# Defaults: rows 19968, cols 6656 (the fixture tensor's shape),
# iters 0 (correctness only), warmup 3, out
# <fixture_dir>/mojo_out_f32.bin. With --iters N > 0 the process
# additionally runs a timed loop of N launches after warmup and
# prints a MOJO_TIMING line whose GB/s counts the same streamed
# weight bytes the wgpu k1_bench counts.

from std.time import perf_counter_ns
from std.sys import argv, exit
from max.gpu import thread_idx, block_idx, block_dim, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation, bitcast

from diag import log_debug

comptime THREADS = 128
comptime ROWS_PER_WG = 2
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS
comptime SB_ELEMS = 256
comptime SB_BYTES = 144
comptime SB_WORDS = SB_BYTES // 4


def refuse(what: String, detail: String) -> None:
    _ = log_debug("k1_gemv.refusal", what + ": " + detail)
    print("REFUSAL k1_gemv_mojo: ", what, ": ", detail, sep="")
    exit(2)


def f16_to_f32(bits: UInt16) -> Float32:
    # Exact f16 -> f32: normals via (1 + frac/1024) * 2^(exp-15)
    # (both factors exact in f32, power-of-two scaling exact);
    # subnormals via frac * 2^-24 (exact); zero signed. The
    # exp == 31 class follows the GPU bit-trick semantics
    # (f16_to_f32_gpu below): Inf stays Inf (signed), NaN
    # stays NaN - one decode semantics in every copy, so
    # host and device agree on all 65,536 patterns
    # (cycle-1 fix T17).
    var sign: Float32 = -1.0 if (bits >> 15) & 1 == 1 else 1.0
    var exp = Int((bits >> 10) & 0x1F)
    var frac = Int(bits & 0x3FF)
    if exp == 0:
        return sign * Float32(frac) * 5.9604644775390625e-08
    if exp == 31:
        var sign_bit = UInt32((bits >> 15) & 1)
        return bitcast[DType.float32, 1](
            SIMD[DType.uint32, 1](
                (sign_bit << 31) | 0x7F800000 | (UInt32(frac) << 13)
            )
        )
    var v = Float32(1.0) + Float32(frac) / Float32(1024.0)
    var e = exp - 15
    var scale = Float32(1.0)
    if e >= 0:
        for _ in range(e):
            scale *= Float32(2.0)
    else:
        for _ in range(-e):
            scale /= Float32(2.0)
    return sign * v * scale


def f16_to_f32_gpu(bits: UInt32) -> Float32:
    # Bit-trick f16 -> f32 for the GPU path, the same construction
    # the shipped wgpu K1 uses: normals rebias the exponent into
    # f32 bits directly, subnormals go through frac * 2^-24 (exact),
    # inf/NaN keep their class so a bad weight still fails the
    # comparison instead of silently changing the math.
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
    # WGSL unpack4xU8: the word's 4 bytes, low byte first, as f32.
    var wv = SIMD[DType.uint32, 4](word)
    var sh = SIMD[DType.uint32, 4](0, 8, 16, 24)
    return ((wv >> sh) & UInt32(0xFF)).cast[DType.float32]()


def unpack_q_f32(
    word: UInt32,
) -> Tuple[SIMD[DType.float32, 4], SIMD[DType.float32, 4]]:
    # One u32 of Q4_K nibbles: (low nibbles, high nibbles), each
    # byte of the word giving one element of each quad, in the
    # ggml order the wgpu kernel's unpack4xU8 form produces.
    var wv = SIMD[DType.uint32, 4](word)
    var sh = SIMD[DType.uint32, 4](0, 8, 16, 24)
    var bytes_ = (wv >> sh) & UInt32(0xFF)
    var lo = (bytes_ & UInt32(0xF)).cast[DType.float32]()
    var hi = ((bytes_ >> 4) & UInt32(0xF)).cast[DType.float32]()
    return (lo, hi)


def scale_min_k4(
    j: Int, w: Pointer[UInt8, MutAnyOrigin], sb_off: Int
) -> Tuple[Float32, Float32]:
    # Mirrors gguf::dequant::scale_min_k4 over the 12 scale bytes
    # at sb_off + 4: returns (scale, min) as plain counts.
    if j < 4:
        var sc = Int(w[unsafe_offset=sb_off + 4 + j]) & 63
        var m = Int(w[unsafe_offset=sb_off + 8 + j]) & 63
        return (Float32(sc), Float32(m))
    else:
        var hi = Int(w[unsafe_offset=sb_off + 4 + (j + 4)])
        var sc = (hi & 0xF) | (
            (Int(w[unsafe_offset=sb_off + 4 + (j - 4)]) >> 6) << 4
        )
        var m = (hi >> 4) | ((Int(w[unsafe_offset=sb_off + 4 + j]) >> 6) << 4)
        return (Float32(sc), Float32(m))


def k1_gemv_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    # The r2sg shape (see the file header): one workgroup covers
    # ROWS_PER_WG rows; inside it, GROUPS groups of GROUP_THREADS
    # threads each own one super-block at a time. Thread t of a
    # group owns 16 elements of that block: 4-element quads from
    # sub-blocks 2h, 2h+1, 2h+4, 2h+5, where h = t // 8 is the
    # block half and the quad's word sits at qs word
    # 4 + 8h + (t % 8), exactly the wgpu kernel's assignment.
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var half = t // 8
    var w0_off = 4 + 8 * half + (t % 8)
    var yv = 16 * half + (t % 8)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    for blk in range(group, blocks_per_row, GROUPS):
        # Activation quads and their sums are per super-block and
        # shared by both rows of the tile: loaded once, used twice.
        var xb = blk * SB_ELEMS + yv * 4
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var xc = x.unsafe_load[width=4](xb + 128)
        var xd = x.unsafe_load[width=4](xb + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        # Row 0 of the tile.
        var bw0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var hdr0 = w32.unsafe_load[width=4](bw0)
        var hw0 = hdr0[0]
        var d0 = f16_to_f32_gpu(hw0 & 0xFFFF)
        var dmin0 = f16_to_f32_gpu(hw0 >> 16)
        var s16_0 = (hdr0[1] >> UInt32(16 * half)) & 0xFFFF
        var m16_0 = (hdr0[2] >> UInt32(16 * half)) & 0xFFFF
        var h16_0 = (hdr0[3] >> UInt32(16 * half)) & 0xFFFF
        var lo0 = (m16_0 << 16) | s16_0
        var sc_lo0 = unpack4_f32(lo0 & 0x3F3F3F3F)
        var hi0 = (((h16_0 << 12) | h16_0) & 0x0F0F0F0F) | (
            (lo0 & 0xC0C0C0C0) >> 2
        )
        var sc_hi0 = unpack4_f32(hi0)
        var q0 = unpack_q_f32(w32.unsafe_load[width=1](bw0 + w0_off))
        var q1 = unpack_q_f32(w32.unsafe_load[width=1](bw0 + w0_off + 16))
        acc0 += d0 * (
            sc_lo0[0] * (q0[0] * xa).reduce_add()
            + sc_lo0[1] * (q0[1] * xbq).reduce_add()
            + sc_hi0[0] * (q1[0] * xc).reduce_add()
            + sc_hi0[1] * (q1[1] * xd).reduce_add()
        ) - dmin0 * (
            sc_lo0[2] * sa + sc_lo0[3] * sb + sc_hi0[2] * sc_ + sc_hi0[3] * sd
        )
        # Row 1 of the tile: the next row of the same tensor,
        # reusing the activation quads above. The host refuses an
        # odd row count by name (see main), so row0 + 1 is always
        # a real row here.
        var bw1 = ((row0 + 1) * blocks_per_row + blk) * SB_WORDS
        var hdr1 = w32.unsafe_load[width=4](bw1)
        var hw1 = hdr1[0]
        var d1 = f16_to_f32_gpu(hw1 & 0xFFFF)
        var dmin1 = f16_to_f32_gpu(hw1 >> 16)
        var s16_1 = (hdr1[1] >> UInt32(16 * half)) & 0xFFFF
        var m16_1 = (hdr1[2] >> UInt32(16 * half)) & 0xFFFF
        var h16_1 = (hdr1[3] >> UInt32(16 * half)) & 0xFFFF
        var lo1 = (m16_1 << 16) | s16_1
        var sc_lo1 = unpack4_f32(lo1 & 0x3F3F3F3F)
        var hi1 = (((h16_1 << 12) | h16_1) & 0x0F0F0F0F) | (
            (lo1 & 0xC0C0C0C0) >> 2
        )
        var sc_hi1 = unpack4_f32(hi1)
        var q2 = unpack_q_f32(w32.unsafe_load[width=1](bw1 + w0_off))
        var q3 = unpack_q_f32(w32.unsafe_load[width=1](bw1 + w0_off + 16))
        acc1 += d1 * (
            sc_lo1[0] * (q2[0] * xa).reduce_add()
            + sc_lo1[1] * (q2[1] * xbq).reduce_add()
            + sc_hi1[0] * (q3[0] * xc).reduce_add()
            + sc_hi1[1] * (q3[1] * xd).reduce_add()
        ) - dmin1 * (
            sc_lo1[2] * sa + sc_lo1[3] * sb + sc_hi1[2] * sc_ + sc_hi1[3] * sd
        )
    # Segmented butterfly inside each 16-thread group: the xor
    # masks stay inside the aligned sixteen, so each group sums
    # its own partials in registers, whatever the hardware warp
    # width is. Then one shared-memory finish across groups.
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc0 += shuffle_xor(acc0, UInt32(8))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(8))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=GROUPS + group] = acc1
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        for g in range(GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=GROUPS + g]
        y[unsafe_offset=row0] = s0
        y[unsafe_offset=row0 + 1] = s1


comptime W32_THREADS = 128
comptime W32_GROUP_THREADS = 32
comptime W32_GROUPS = W32_THREADS // W32_GROUP_THREADS


def k1_w32_assignment(
    t: Int,
) -> Tuple[Int, Int, Int, Int, Int]:
    """The wave32 striping assignment (Wave F1-B): thread t of
    a 32-thread group owns ONE qs word of the super-block and
    the 8 elements it encodes. Returns (word_off, sub_lo,
    sub_hi, elem_lo, elem_hi): word_off is the word's offset
    within the block in u32 units (header included), sub_lo /
    sub_hi are the ggml sub-block indices of the low / high
    nibble quads, and elem_lo / elem_hi are those quads' first
    element indices within the block. With c = t // 8 and
    o = t % 8: the word is qs word 8c + o, its bytes are
    elements 64c + 4o .. +3 (low nibbles, sub-block 2c) and
    64c + 32 + 4o .. +3 (high nibbles, sub-block 2c + 1). The
    32 threads' assignments tile the block's 256 elements
    exactly once (the VM helper test proves the tiling)."""
    var c = t // 8
    var o = t % 8
    return (
        4 + 8 * c + o,
        2 * c,
        2 * c + 1,
        64 * c + 4 * o,
        64 * c + 32 + 4 * o,
    )


def k1_w32_scales(
    w1: UInt32, w2: UInt32, w3: UInt32, c: Int
) -> Tuple[Float32, Float32, Float32, Float32]:
    """(scale, scale, min, min) for sub-blocks 2c and 2c + 1,
    from header words 1..3 - the packed extraction the tuned
    kernel inlines, narrowed to the two sub-blocks a striped
    thread serves: chunks 0/1 are the low pairs of halves 0/1,
    chunks 2/3 the high pairs. Equal to scale_min_k4 on those
    indices (the VM helper test proves it over randomized
    headers)."""
    var half = c if c < 2 else c - 2
    var s16 = (w1 >> UInt32(16 * half)) & 0xFFFF
    var m16 = (w2 >> UInt32(16 * half)) & 0xFFFF
    var h16 = (w3 >> UInt32(16 * half)) & 0xFFFF
    var lo = (m16 << 16) | s16
    if c < 2:
        var sc_lo = unpack4_f32(lo & 0x3F3F3F3F)
        return (sc_lo[0], sc_lo[1], sc_lo[2], sc_lo[3])
    var hi = (((h16 << 12) | h16) & 0x0F0F0F0F) | ((lo & 0xC0C0C0C0) >> 2)
    var sc_hi = unpack4_f32(hi)
    return (sc_hi[0], sc_hi[1], sc_hi[2], sc_hi[3])


def k1_gemv_kernel_w32(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    # The wave32-striped shape (Wave F1-B): the same 2-row
    # tile and the same per-element math as k1_gemv_kernel,
    # but the reduction unit is one full wave32: W32_GROUPS
    # groups of 32 threads, one group per super-block in
    # flight, each thread owning one qs word (8 elements) of
    # the block instead of the 16-thread shape's two words
    # (16 elements). The butterfly now runs xor 1/2/4/8/16
    # inside the aligned 32 (the native RDNA reduction unit;
    # on a wave64 compile the group is the wave's aligned low
    # or high half and the masks still never cross it), then
    # the same shared-memory finish across groups. Registered
    # as an experiment behind MOJO_ENGINE_GEMV_WAVE32; the
    # 16-thread kernel above stays the shipped default until
    # card proof promotes this one (DECISIONS.md records any
    # promotion).
    var lane = Int(thread_idx.x)
    var group = lane // W32_GROUP_THREADS
    var t = lane % W32_GROUP_THREADS
    var assign = k1_w32_assignment(t)
    var word_off = assign[0]
    var c = t // 8
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * W32_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = Float32(0.0)
    var acc1 = Float32(0.0)
    for blk in range(group, blocks_per_row, W32_GROUPS):
        # Activation quads for this thread's 8 elements,
        # loaded once per super-block and shared by both rows.
        var xb = blk * SB_ELEMS + assign[3]
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var bw0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var hdr0 = w32.unsafe_load[width=4](bw0)
        var d0 = f16_to_f32_gpu(hdr0[0] & 0xFFFF)
        var dmin0 = f16_to_f32_gpu(hdr0[0] >> 16)
        var sc0 = k1_w32_scales(hdr0[1], hdr0[2], hdr0[3], c)
        var q0 = unpack_q_f32(w32.unsafe_load[width=1](bw0 + word_off))
        acc0 += d0 * (
            sc0[0] * (q0[0] * xa).reduce_add()
            + sc0[1] * (q0[1] * xbq).reduce_add()
        ) - dmin0 * (sc0[2] * sa + sc0[3] * sb)
        var bw1 = ((row0 + 1) * blocks_per_row + blk) * SB_WORDS
        var hdr1 = w32.unsafe_load[width=4](bw1)
        var d1 = f16_to_f32_gpu(hdr1[0] & 0xFFFF)
        var dmin1 = f16_to_f32_gpu(hdr1[0] >> 16)
        var sc1 = k1_w32_scales(hdr1[1], hdr1[2], hdr1[3], c)
        var q1 = unpack_q_f32(w32.unsafe_load[width=1](bw1 + word_off))
        acc1 += d1 * (
            sc1[0] * (q1[0] * xa).reduce_add()
            + sc1[1] * (q1[1] * xbq).reduce_add()
        ) - dmin1 * (sc1[2] * sa + sc1[3] * sb)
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
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=W32_GROUPS + group] = acc1
    barrier()
    if lane == 0:
        var s0 = Float32(0.0)
        var s1 = Float32(0.0)
        for g in range(W32_GROUPS):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=W32_GROUPS + g]
        y[unsafe_offset=row0] = s0
        y[unsafe_offset=row0 + 1] = s1


comptime VDR_THREADS = 64
comptime VDR_GROUP_THREADS = 8
comptime VDR_GROUPS = VDR_THREADS // VDR_GROUP_THREADS
comptime VDR_GRID_PAD = 8


def k1_vdr_assignment(t: Int) -> Tuple[Int, Int, Int, Int]:
    """The VDR assignment (Tuning wave C2, block 0007's
    recipe): thread t of an 8-thread group owns BOTH halves
    of the super-block at column v = t, that is 4 qs words
    and 32 elements per block, double the tuned kernel's 2
    words / 16 elements per thread. Returns (w0_off_h0,
    w0_off_h1, yv_h0, yv_h1): the qs word offsets (u32
    units, header included) and the quad-column bases of
    halves 0 and 1, exactly the tuned kernel's w0_off / yv
    formulas at h = 0 and h = 1 with t % 8 = t. The 8
    threads' assignments tile the block's 256 elements
    exactly once (the VM helper test proves the tiling)."""
    return (4 + t, 4 + 8 + t, t, 16 + t)


def vdr_grid(rows: Int, rows_per_wg: Int) -> Int:
    """The VDR launch grid (Tuning wave C2): the row
    workgroups rounded UP to a multiple of VDR_GRID_PAD,
    block 0007's grid-stall pad: the padded tail workgroups
    guard out on their row index and exit, absorbing the
    launch tail instead of stalling a partial wave on real
    rows. Pure host arithmetic, pinned by the helper tests.
    """
    var wgs = rows // rows_per_wg
    return ((wgs + VDR_GRID_PAD - 1) // VDR_GRID_PAD) * VDR_GRID_PAD



def k1_vdr_block_dot(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    half: Int,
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
    # One row's contribution from one half-serving call:
    # the factored block-dot expression the gate/up fusion
    # also uses (gate_up_block_dot), restated here over
    # this module's own helpers because gate_up_gemv
    # imports k1_gemv, not the reverse. Same helpers
    # (k1_w32_scales, unpack_q_f32), same expression; the
    # VM helper mirror proves the assembly against the CPU
    # twin inside the family bar.
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var pair_lo = k1_w32_scales(hdr[1], hdr[2], hdr[3], half)
    var pair_hi = k1_w32_scales(hdr[1], hdr[2], hdr[3], half + 2)
    var q0 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off))
    var q1 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off + 16))
    return d * (
        pair_lo[0] * (q0[0] * xa).reduce_add()
        + pair_lo[1] * (q0[1] * xbq).reduce_add()
        + pair_hi[0] * (q1[0] * xc).reduce_add()
        + pair_hi[1] * (q1[1] * xd).reduce_add()
    ) - dmin * (
        pair_lo[2] * sa + pair_lo[3] * sb + pair_hi[2] * sc_ + pair_hi[3] * sd
    )

def k1_gemv_kernel_vdr(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
):
    # The VDR shape (Tuning wave C2, block 0007's recipe):
    # the same 2-row tile and the same per-element math as
    # k1_gemv_kernel (through the factored gate/up block
    # dot, the same expression), but each thread loads 4 qs
    # words and serves 32 elements of the block (both
    # halves at its column), in groups of 8 threads. This
    # is NOT the wave32 striping assignment (one qs word
    # per thread across a 32-thread group; measured 18.5%
    # slower on gfx1100 and rejected, bench F1-B card
    # window): the group stays narrow, the per-thread load
    # widens. The grid carries the recipe's stall pad
    # (vdr_grid); padded workgroups return before any load.
    # Reduction: butterfly xor 1/2/4 inside the aligned 8,
    # then the shared finish across groups, per row.
    var row0 = Int(block_idx.x) * ROWS_PER_WG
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
    var assign = k1_vdr_assignment(t)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        ROWS_PER_WG * VDR_GROUPS, Float32, address_space=AddressSpace.SHARED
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
        var bw0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var bw1 = (r1 * blocks_per_row + blk) * SB_WORDS
        acc0 += k1_vdr_block_dot(
            w32, bw0, 0, assign[0], xa, xbq, xc, xd,
            xa.reduce_add(), xbq.reduce_add(), xc.reduce_add(),
            xd.reduce_add(),
        ) + k1_vdr_block_dot(
            w32, bw0, 1, assign[1], xe, xf, xg, xh,
            xe.reduce_add(), xf.reduce_add(), xg.reduce_add(),
            xh.reduce_add(),
        )
        acc1 += k1_vdr_block_dot(
            w32, bw1, 0, assign[0], xa, xbq, xc, xd,
            xa.reduce_add(), xbq.reduce_add(), xc.reduce_add(),
            xd.reduce_add(),
        ) + k1_vdr_block_dot(
            w32, bw1, 1, assign[1], xe, xf, xg, xh,
            xe.reduce_add(), xf.reduce_add(), xg.reduce_add(),
            xh.reduce_add(),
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


def scale_min_k4_list(
    j: Int, w: List[UInt8], sb_off: Int
) -> Tuple[Float32, Float32]:
    # scale_min_k4 over a host List instead of a device pointer;
    # identical byte math (see gguf::dequant::scale_min_k4).
    if j < 4:
        var sc = Int(w[sb_off + 4 + j]) & 63
        var m = Int(w[sb_off + 8 + j]) & 63
        return (Float32(sc), Float32(m))
    else:
        var hi = Int(w[sb_off + 4 + (j + 4)])
        var sc = (hi & 0xF) | ((Int(w[sb_off + 4 + (j - 4)]) >> 6) << 4)
        var m = (hi >> 4) | ((Int(w[sb_off + 4 + j]) >> 6) << 4)
        return (Float32(sc), Float32(m))


def k1_gemv_cpu(
    w: List[UInt8], x: List[Float32], rows: Int, cols: Int
) raises -> List[Float32]:
    """The K1 math on the host: Q4_K dequant + dot per row.

    Identical math to k1_gemv_kernel, sequential accumulation.
    Exists for fixture tests on GPU-less machines; the GPU kernel
    is the engine path. Raises a named error on a bad shape.
    """
    # Cycle-1 fix L16: a zero extent is not a bad multiple -
    # 0 % 256 == 0 passed the check below and the twin
    # returned a plausible zero vector for a malformed shape.
    if rows == 0 or cols == 0:
        raise Error(
            "gemv_zero_extent: k1_gemv_cpu got rows "
            + String(rows)
            + " cols "
            + String(cols)
            + "; a zero extent is a malformed shape, not an"
            + " empty result"
        )
    if cols % SB_ELEMS != 0:
        raise Error(
            "k1_gemv_cpu_bad_shape: cols must be a multiple of 256"
            " (Q4_K super-block), got "
            + String(cols)
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    if len(w) != rows * row_bytes:
        raise Error(
            "k1_gemv_cpu_bad_shape: weights have "
            + String(len(w))
            + " bytes, expected "
            + String(rows * row_bytes)
        )
    if len(x) != cols:
        raise Error(
            "k1_gemv_cpu_bad_shape: input has "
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
            var sb = col >> 8
            var within = col & 255
            var sb_off = base + sb * SB_BYTES
            var d_bits = UInt16(w[sb_off]) | (UInt16(w[sb_off + 1]) << 8)
            var dm_bits = UInt16(w[sb_off + 2]) | (UInt16(w[sb_off + 3]) << 8)
            var d = f16_to_f32(d_bits)
            var dmin = f16_to_f32(dm_bits)
            var g = within >> 6
            var p = within & 63
            var sc: Float32
            var m: Float32
            var q: Float32
            if p < 32:
                var sm = scale_min_k4_list(2 * g, w, sb_off)
                sc = sm[0]
                m = sm[1]
                q = Float32(Int(w[sb_off + 16 + g * 32 + p]) & 0xF)
            else:
                var sm = scale_min_k4_list(2 * g + 1, w, sb_off)
                sc = sm[0]
                m = sm[1]
                q = Float32(Int(w[sb_off + 16 + g * 32 + (p - 32)]) >> 4)
            var val = d * sc * q - dmin * m
            acc += val * x[col]
        y[row] = acc
    _ = log_debug(
        "k1_gemv.cpu", "ran " + String(rows) + " rows x " + String(cols)
    )
    return y^


def read_file_exact(path: String, expected: Int) raises -> List[UInt8]:
    with open(path, "r") as f:
        var data = f.read_bytes(expected + 1)
        if len(data) != expected:
            print(
                "REFUSAL k1_gemv_mojo: fixture size mismatch: ",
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
                "k1_gemv <fixture_dir> [--rows N] [--cols N] [--iters N]"
                " [--warmup N] [--out PATH]"
            ),
        )
    var fixture_dir = args[1]
    var rows = arg_int(args, "--rows", "19968")
    var cols = arg_int(args, "--cols", "6656")
    var iters = arg_int(args, "--iters", "0")
    var warmup = arg_int(args, "--warmup", "3")
    var out_path = arg_value(args, "--out", fixture_dir + "/mojo_out_f32.bin")
    var w32 = arg_present(args, "--w32")
    var vdr = arg_present(args, "--vdr")
    if cols % SB_ELEMS != 0:
        refuse(
            "bad shape",
            "cols must be a multiple of 256 (Q4_K super-block), got "
            + String(cols),
        )
    if rows % ROWS_PER_WG != 0:
        refuse(
            "bad shape",
            "rows must be a multiple of the 2-row workgroup tile, got "
            + String(rows),
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    var weights_bytes = rows * row_bytes
    _ = log_debug("k1_gemv.load", "fixture dir " + fixture_dir)
    var w_host = read_file_exact(
        fixture_dir + "/weights_q4k.bin", weights_bytes
    )
    var x_host = read_file_exact(fixture_dir + "/input_f32.bin", cols * 4)
    _ = log_debug(
        "k1_gemv.load",
        "weights "
        + String(weights_bytes)
        + " bytes, input "
        + String(cols)
        + " f32",
    )

    var ctx = DeviceContext()
    _ = log_debug("k1_gemv.device", "DeviceContext created")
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
    _ = log_debug("k1_gemv.device", "fixture uploaded")

    if vdr:
        ctx.enqueue_function[k1_gemv_kernel_vdr](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            Int32(rows),
            grid_dim=vdr_grid(rows, ROWS_PER_WG),
            block_dim=VDR_THREADS,
        )
    elif w32:
        ctx.enqueue_function[k1_gemv_kernel_w32](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            grid_dim=rows // ROWS_PER_WG,
            block_dim=W32_THREADS,
        )
    else:
        ctx.enqueue_function[k1_gemv_kernel](
            w_dev,
            x_dev,
            o_dev,
            Int32(cols),
            grid_dim=rows // ROWS_PER_WG,
            block_dim=THREADS,
        )
    ctx.synchronize()
    _ = log_debug("k1_gemv.run", "correctness launch done")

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
                ctx.enqueue_function[k1_gemv_kernel_vdr](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    Int32(rows),
                    grid_dim=vdr_grid(rows, ROWS_PER_WG),
                    block_dim=VDR_THREADS,
                )
            elif w32:
                ctx.enqueue_function[k1_gemv_kernel_w32](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=W32_THREADS,
                )
            else:
                ctx.enqueue_function[k1_gemv_kernel](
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
                ctx.enqueue_function[k1_gemv_kernel_vdr](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    Int32(rows),
                    grid_dim=vdr_grid(rows, ROWS_PER_WG),
                    block_dim=VDR_THREADS,
                )
            elif w32:
                ctx.enqueue_function[k1_gemv_kernel_w32](
                    w_dev,
                    x_dev,
                    o_dev,
                    Int32(cols),
                    grid_dim=rows // ROWS_PER_WG,
                    block_dim=W32_THREADS,
                )
            else:
                ctx.enqueue_function[k1_gemv_kernel](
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
        _ = log_debug("k1_gemv.timing", "loop done")
