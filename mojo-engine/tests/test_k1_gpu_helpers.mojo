# test_k1_gpu_helpers.mojo - host tests for the tuned K1 GPU
# kernel's pure helpers (lane mojo-a2-k1).
#
# The tuned kernel (src/kernels/k1_gemv.mojo) replaces the
# straight port's per-element work with three pure tricks, each
# proven here on the host against the original, already-proven
# routes before any card run is believed:
#
# 1. f16_to_f32_gpu (bit-trick decode) must equal f16_to_f32
#    (the exact arithmetic decode the CPU twin uses) on every
#    one of the 65,536 f16 patterns, bit for bit, including
#    the inf/NaN class: cycle-1 fix T17 aligned the host
#    decode to the GPU bit-trick semantics there (Inf stays
#    Inf, NaN stays NaN), where the two previously diverged
#    by design.
# 2. The packed scale extraction (3 header words -> the two
#    (scale, scale, min, min) quads per block half, llama.cpp's
#    construction as shipped in the wgpu r2sg kernel) must equal
#    scale_min_k4_list (ggml's byte route) for all 8 sub-blocks
#    of randomized super-block headers.
# 3. unpack_q_f32 / unpack4_f32 byte and nibble order: low byte
#    first, low nibble first, matching ggml's layout order.

from std.memory import bitcast
from std.testing import TestSuite, assert_true, assert_equal

from kernels.k1_gemv.k1_gemv import (
    f16_to_f32,
    f16_to_f32_gpu,
    k1_gemv_cpu,
    k1_vdr_assignment,
    k1_w32_assignment,
    k1_w32_scales,
    vdr_grid,
    scale_min_k4_list,
    unpack4_f32,
    unpack_q_f32,
)


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def test_f16_gpu_matches_exact_decode() raises:
    # All 65,536 patterns, compared as BITS (NaN != NaN
    # as a value): host and GPU decodes bit-identical
    # everywhere after the T17 alignment.
    var checked = 0
    for bits in range(65536):
        var b = UInt16(bits)
        var exact = f16_to_f32(b)
        var fast = f16_to_f32_gpu(UInt32(bits))
        assert_equal(
            bitcast[DType.uint32, 1](fast)[0],
            bitcast[DType.uint32, 1](exact)[0],
            "f16 bit-trick disagrees with the exact decode",
        )
        checked += 1
    assert_equal(checked, 65536)


def sb_word(sb: List[UInt8], sb_off: Int, off: Int) -> UInt32:
    # Little-endian u32 over the super-block's bytes.
    return (
        UInt32(sb[sb_off + off])
        | (UInt32(sb[sb_off + off + 1]) << 8)
        | (UInt32(sb[sb_off + off + 2]) << 16)
        | (UInt32(sb[sb_off + off + 3]) << 24)
    )


def packed_scales(
    sb: List[UInt8], sb_off: Int, half: Int
) -> Tuple[SIMD[DType.float32, 4], SIMD[DType.float32, 4]]:
    # The kernel's packed extraction, replicated over host bytes.
    var s16 = (sb_word(sb, sb_off, 4) >> UInt32(16 * half)) & 0xFFFF
    var m16 = (sb_word(sb, sb_off, 8) >> UInt32(16 * half)) & 0xFFFF
    var h16 = (sb_word(sb, sb_off, 12) >> UInt32(16 * half)) & 0xFFFF
    var lo = (m16 << 16) | s16
    var sc_lo = unpack4_f32(lo & 0x3F3F3F3F)
    var hi = (((h16 << 12) | h16) & 0x0F0F0F0F) | ((lo & 0xC0C0C0C0) >> 2)
    var sc_hi = unpack4_f32(hi)
    return (sc_lo, sc_hi)


def test_packed_scales_match_byte_route() raises:
    var state: UInt32 = 12345
    for _trial in range(64):
        var sb = List[UInt8](capacity=144)
        sb.resize(144, UInt8(0))
        for i in range(144):
            state = lcg_next(state)
            sb[i] = UInt8((state >> 16) & 0xFF)
        for half in range(2):
            var packed = packed_scales(sb, 0, half)
            var lo = packed[0]
            var hi = packed[1]
            var j0 = scale_min_k4_list(2 * half, sb, 0)
            var j1 = scale_min_k4_list(2 * half + 1, sb, 0)
            var j4 = scale_min_k4_list(2 * half + 4, sb, 0)
            var j5 = scale_min_k4_list(2 * half + 5, sb, 0)
            assert_equal(lo[0], j0[0], "packed scale A")
            assert_equal(lo[1], j1[0], "packed scale B")
            assert_equal(lo[2], j0[1], "packed min A")
            assert_equal(lo[3], j1[1], "packed min B")
            assert_equal(hi[0], j4[0], "packed scale C")
            assert_equal(hi[1], j5[0], "packed scale D")
            assert_equal(hi[2], j4[1], "packed min C")
            assert_equal(hi[3], j5[1], "packed min D")


def test_unpack_order() raises:
    var bytes_ = unpack4_f32(UInt32(0x03020100))
    assert_equal(bytes_[0], Float32(0.0))
    assert_equal(bytes_[1], Float32(1.0))
    assert_equal(bytes_[2], Float32(2.0))
    assert_equal(bytes_[3], Float32(3.0))
    # Byte j of the word holds element j's low nibble in its low
    # half and element j+32's in its high half (ggml order).
    var q = unpack_q_f32(UInt32(0xA1B2C3D4))
    assert_equal(q[0][0], Float32(0x4))
    assert_equal(q[0][1], Float32(0x3))
    assert_equal(q[0][2], Float32(0x2))
    assert_equal(q[0][3], Float32(0x1))
    assert_equal(q[1][0], Float32(0xD))
    assert_equal(q[1][1], Float32(0xC))
    assert_equal(q[1][2], Float32(0xB))
    assert_equal(q[1][3], Float32(0xA))


def test_w32_assignment_tiles_the_block() raises:
    # The 32 striped threads must cover the super-block's
    # 256 elements exactly once (8 per thread) and read 32
    # distinct qs words.
    var seen = List[Int](capacity=256)
    seen.resize(256, 0)
    var words = List[Int](capacity=36)
    words.resize(36, 0)
    for t in range(32):
        var a = k1_w32_assignment(t)
        assert_true(a[0] >= 4 and a[0] < 36, "word offset in qs range")
        words[a[0]] += 1
        assert_equal(a[2], a[1] + 1, "sub-blocks are consecutive")
        assert_equal(a[4], a[3] + 32, "hi quad sits 32 past the lo quad")
        for k in range(4):
            seen[a[3] + k] += 1
            seen[a[4] + k] += 1
    for i in range(256):
        assert_equal(seen[i], 1, "every element covered exactly once")
    for w in range(4, 36):
        assert_equal(words[w], 1, "every qs word read exactly once")


def test_w32_scales_match_byte_route() raises:
    var state: UInt32 = 67890
    for _trial in range(64):
        var sb = List[UInt8](capacity=144)
        sb.resize(144, UInt8(0))
        for i in range(144):
            state = lcg_next(state)
            sb[i] = UInt8((state >> 16) & 0xFF)
        var w1 = sb_word(sb, 0, 4)
        var w2 = sb_word(sb, 0, 8)
        var w3 = sb_word(sb, 0, 12)
        for c in range(4):
            var got = k1_w32_scales(w1, w2, w3, c)
            var lo = scale_min_k4_list(2 * c, sb, 0)
            var hi = scale_min_k4_list(2 * c + 1, sb, 0)
            assert_equal(got[0], lo[0], "w32 scale of sub-block 2c")
            assert_equal(got[1], hi[0], "w32 scale of sub-block 2c+1")
            assert_equal(got[2], lo[1], "w32 min of sub-block 2c")
            assert_equal(got[3], hi[1], "w32 min of sub-block 2c+1")


def test_w32_thread_partials_match_cpu_twin() raises:
    # Host mirror of the striped kernel over one synthetic
    # row of one super-block: each thread's partial from the
    # assignment + scales + unpack helpers, summed in thread
    # order, must land on the CPU twin's row value inside the
    # kernel family's own bar (rel <= 1e-4, the compare.py
    # metric). The accumulation order differs from the twin's
    # sequential order, so the check is the bar, not identity.
    var state: UInt32 = 424242
    var w = List[UInt8](capacity=144)
    w.resize(144, UInt8(0))
    for i in range(144):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    # Sane f16 super-scale / min (1.0 / 0.5): random bits
    # could land in the inf/NaN class, which is a weights
    # file impossibility, not a kernel case.
    w[0] = UInt8(0x00)
    w[1] = UInt8(0x3C)
    w[2] = UInt8(0x00)
    w[3] = UInt8(0x38)
    var x = List[Float32](capacity=256)
    x.resize(256, Float32(0.0))
    for i in range(256):
        state = lcg_next(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(128.0)
    var cpu_row = k1_gemv_cpu(w, x, 1, 256)
    var d = f16_to_f32(UInt16(w[0]) | (UInt16(w[1]) << 8))
    var dmin = f16_to_f32(UInt16(w[2]) | (UInt16(w[3]) << 8))
    var w1 = sb_word(w, 0, 4)
    var w2 = sb_word(w, 0, 8)
    var w3 = sb_word(w, 0, 12)
    var total = Float32(0.0)
    for t in range(32):
        var a = k1_w32_assignment(t)
        var q = unpack_q_f32(sb_word(w, 0, a[0] * 4))
        var sc = k1_w32_scales(w1, w2, w3, t // 8)
        var xa = SIMD[DType.float32, 4](
            x[a[3]], x[a[3] + 1], x[a[3] + 2], x[a[3] + 3]
        )
        var xb = SIMD[DType.float32, 4](
            x[a[4]], x[a[4] + 1], x[a[4] + 2], x[a[4] + 3]
        )
        total += d * (
            sc[0] * (q[0] * xa).reduce_add() + sc[1] * (q[1] * xb).reduce_add()
        ) - dmin * (sc[2] * xa.reduce_add() + sc[3] * xb.reduce_add())
    var diff = total - cpu_row[0]
    if diff < Float32(0.0):
        diff = -diff
    var scale = cpu_row[0]
    if scale < Float32(0.0):
        scale = -scale
    if scale < Float32(1.0):
        scale = Float32(1.0)
    assert_true(
        diff / scale <= Float32(1.0e-4),
        "striped partials must meet the GEMV bar against the CPU twin",
    )


def test_vdr_assignment_tiles_the_block() raises:
    # Tuning wave C2: the 8 VDR threads must cover the
    # super-block's 256 elements exactly once (32 per
    # thread) and read 32 distinct qs words.
    var seen = List[Int](capacity=256)
    seen.resize(256, 0)
    var words = List[Int](capacity=36)
    words.resize(36, 0)
    for t in range(8):
        var a = k1_vdr_assignment(t)
        for h in range(2):
            var w0 = a[0] if h == 0 else a[1]
            var yv = a[2] if h == 0 else a[3]
            words[w0] += 1
            words[w0 + 16] += 1
            for k in range(4):
                seen[yv * 4 + k] += 1
                seen[yv * 4 + 32 + k] += 1
                seen[yv * 4 + 128 + k] += 1
                seen[yv * 4 + 160 + k] += 1
    for i in range(256):
        assert_equal(seen[i], 1, "vdr: every element covered exactly once")
    for w in range(4, 36):
        assert_equal(words[w], 1, "vdr: every qs word read exactly once")


def test_vdr_grid_pad() raises:
    # The grid-stall pad rounds workgroups up to the pad
    # multiple; exact multiples stay, zero stays zero.
    assert_equal(vdr_grid(0, 2), 0, "vdr grid of no rows")
    assert_equal(vdr_grid(16, 2), 8, "vdr grid exact multiple")
    assert_equal(vdr_grid(18, 2), 16, "vdr grid rounds up")
    assert_equal(vdr_grid(1024, 1), 1024, "vdr grid q6k shape")
    assert_equal(vdr_grid(1025, 1), 1032, "vdr grid q6k rounds up")


def vdr_half_partial(
    w: List[UInt8], x: List[Float32], t: Int, half: Int
) -> Float32:
    # One VDR thread's contribution from one block half,
    # restated over host bytes from the same helpers the
    # kernel's k1_vdr_block_dot uses.
    var a = k1_vdr_assignment(t)
    var w0_off = a[0] if half == 0 else a[1]
    var yv = a[2] if half == 0 else a[3]
    var xa = SIMD[DType.float32, 4](
        x[yv * 4], x[yv * 4 + 1], x[yv * 4 + 2], x[yv * 4 + 3]
    )
    var xbq = SIMD[DType.float32, 4](
        x[yv * 4 + 32], x[yv * 4 + 33], x[yv * 4 + 34], x[yv * 4 + 35]
    )
    var xc = SIMD[DType.float32, 4](
        x[yv * 4 + 128], x[yv * 4 + 129], x[yv * 4 + 130], x[yv * 4 + 131]
    )
    var xd = SIMD[DType.float32, 4](
        x[yv * 4 + 160], x[yv * 4 + 161], x[yv * 4 + 162], x[yv * 4 + 163]
    )
    var d = f16_to_f32(UInt16(w[0]) | (UInt16(w[1]) << 8))
    var dmin = f16_to_f32(UInt16(w[2]) | (UInt16(w[3]) << 8))
    var w1 = sb_word(w, 0, 4)
    var w2 = sb_word(w, 0, 8)
    var w3 = sb_word(w, 0, 12)
    var pair_lo = k1_w32_scales(w1, w2, w3, half)
    var pair_hi = k1_w32_scales(w1, w2, w3, half + 2)
    var q0 = unpack_q_f32(sb_word(w, 0, w0_off * 4))
    var q1 = unpack_q_f32(sb_word(w, 0, (w0_off + 16) * 4))
    return d * (
        pair_lo[0] * (q0[0] * xa).reduce_add()
        + pair_lo[1] * (q0[1] * xbq).reduce_add()
        + pair_hi[0] * (q1[0] * xc).reduce_add()
        + pair_hi[1] * (q1[1] * xd).reduce_add()
    ) - dmin * (
        pair_lo[2] * xa.reduce_add()
        + pair_lo[3] * xbq.reduce_add()
        + pair_hi[2] * xc.reduce_add()
        + pair_hi[3] * xd.reduce_add()
    )


def test_vdr_thread_partials_match_cpu_twin() raises:
    var state: UInt32 = 515151
    var w = List[UInt8](capacity=144)
    w.resize(144, UInt8(0))
    for i in range(144):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    w[0] = UInt8(0x00)
    w[1] = UInt8(0x3C)
    w[2] = UInt8(0x00)
    w[3] = UInt8(0x38)
    var x = List[Float32](capacity=256)
    x.resize(256, Float32(0.0))
    for i in range(256):
        state = lcg_next(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(128.0)
    var total = Float32(0.0)
    for t in range(8):
        total += vdr_half_partial(w, x, t, 0)
        total += vdr_half_partial(w, x, t, 1)
    var cpu_row = k1_gemv_cpu(w, x, 1, 256)
    var diff = total - cpu_row[0]
    if diff < Float32(0.0):
        diff = -diff
    var scale = cpu_row[0]
    if scale < Float32(0.0):
        scale = -scale
    if scale < Float32(1.0):
        scale = Float32(1.0)
    assert_true(
        diff / scale <= Float32(1.0e-4),
        "vdr partials must meet the GEMV bar against the CPU twin",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
