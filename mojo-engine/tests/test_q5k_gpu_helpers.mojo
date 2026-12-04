# test_q5k_gpu_helpers.mojo - host tests for the tuned Q5_K
# GPU kernel's pure helpers (lane mojo-d3-gemv, Wave D).
#
# The tuned kernel (src/kernels/q5k_gemv.mojo) replaces the
# straight port's per-element dequant with three pure tricks,
# each proven here on the host against the original,
# already-proven routes before any card run is believed (the
# test_k1_gpu_helpers.mojo pattern):
#
# 1. f16_to_f32_gpu (bit-trick decode) must equal
#    kernels.dequant.f16_to_f32 on every f16 pattern except
#    the inf/NaN class (see test_q6k_gpu_helpers for the
#    standing note).
# 2. q5k_packed_scales (header words 1..3 -> the two
#    (scale, scale, min, min) quads per block half) must
#    equal dequant.scale_min_k4_list for all 8 sub-blocks of
#    randomized super-block headers.
# 3. q5k_qh_bit_quads (the fifth-bit planes) must reproduce,
#    for both block halves, the per-element bit route:
#    element j of quad k is bit s of qh byte j, where s runs
#    over the thread's sub-blocks 2h, 2h+1, 2h+4, 2h+5.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.dequant import dequant
from kernels.q5k_gemv.q5k_gemv import (
    f16_to_f32_gpu,
    q5k_block_dot,
    q5k_block_dot2,
    q5k_gemv_cpu,
    q5k_packed_scales,
    q5k_qh_bit_quads,
    q5k_vdr_assignment,
    unpack4_f32,
)
from kernels.q5k_gemv.q5k_gemv_w32 import (
    q5k_w32_assignment,
    q5k_w32_bit_pair,
    q5k_w32_scale_pair,
)


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def test_f16_gpu_matches_exact_decode() raises:
    var checked = 0
    for bits in range(65536):
        var exp = (bits >> 10) & 0x1F
        if exp == 31:
            continue  # inf/NaN class: see the header note
        var exact = dequant.f16_to_f32(UInt16(bits))
        var fast = f16_to_f32_gpu(UInt32(bits))
        assert_equal(
            fast,
            exact,
            "f16 bit-trick disagrees with the exact decode",
        )
        checked += 1
    assert_true(checked > 60000, "f16 sweep must cover the space")


def sb_word(sb: List[UInt8], sb_off: Int, off: Int) -> UInt32:
    # Little-endian u32 over the super-block's bytes.
    return (
        UInt32(sb[sb_off + off])
        | (UInt32(sb[sb_off + off + 1]) << 8)
        | (UInt32(sb[sb_off + off + 2]) << 16)
        | (UInt32(sb[sb_off + off + 3]) << 24)
    )


def test_packed_scales_match_byte_route() raises:
    var state: UInt32 = 54321
    for _trial in range(64):
        var sb = List[UInt8](capacity=176)
        sb.resize(176, UInt8(0))
        for i in range(176):
            state = lcg_next(state)
            sb[i] = UInt8((state >> 16) & 0xFF)
        for half in range(2):
            var packed = q5k_packed_scales(
                sb_word(sb, 0, 4), sb_word(sb, 0, 8), sb_word(sb, 0, 12), half
            )
            var lo = packed[0]
            var hi = packed[1]
            var j0 = dequant.scale_min_k4_list(2 * half, sb, 0)
            var j1 = dequant.scale_min_k4_list(2 * half + 1, sb, 0)
            var j4 = dequant.scale_min_k4_list(2 * half + 4, sb, 0)
            var j5 = dequant.scale_min_k4_list(2 * half + 5, sb, 0)
            assert_equal(lo[0], j0[0], "packed scale A")
            assert_equal(lo[1], j1[0], "packed scale B")
            assert_equal(lo[2], j0[1], "packed min A")
            assert_equal(lo[3], j1[1], "packed min B")
            assert_equal(hi[0], j4[0], "packed scale C")
            assert_equal(hi[1], j5[0], "packed scale D")
            assert_equal(hi[2], j4[1], "packed min C")
            assert_equal(hi[3], j5[1], "packed min D")


def test_qh_bit_quads_match_element_route() raises:
    var state: UInt32 = 777
    for _trial in range(64):
        state = lcg_next(state)
        var qhw = state
        # The word's four bytes, low byte first (position j).
        var b0 = Int(qhw & 0xFF)
        var b1 = Int((qhw >> 8) & 0xFF)
        var b2 = Int((qhw >> 16) & 0xFF)
        var b3 = Int((qhw >> 24) & 0xFF)
        var bytes_ = List[Int](capacity=4)
        bytes_.append(b0)
        bytes_.append(b1)
        bytes_.append(b2)
        bytes_.append(b3)
        for half in range(2):
            var quads = q5k_qh_bit_quads(qhw, half)
            var subs = List[Int](capacity=4)
            subs.append(2 * half)
            subs.append(2 * half + 1)
            subs.append(2 * half + 4)
            subs.append(2 * half + 5)
            for k in range(4):
                var s = subs[k]
                for j in range(4):
                    var expected = Float32((bytes_[j] >> s) & 1)
                    var got = quads[0][j] if k == 0 else (
                        quads[1][j] if k
                        == 1 else (quads[2][j] if k == 2 else quads[3][j])
                    )
                    assert_equal(
                        got,
                        expected,
                        "qh bit quad disagrees with the element route",
                    )


def test_w32_assignment_tiles_the_block() raises:
    var seen = List[Int](capacity=256)
    seen.resize(256, 0)
    var words = List[Int](capacity=44)
    words.resize(44, 0)
    for t in range(32):
        var a = q5k_w32_assignment(t)
        words[a[0]] += 1
        for k in range(4):
            seen[a[3] + k] += 1
            seen[a[3] + 32 + k] += 1
    for i in range(256):
        assert_equal(seen[i], 1, "every element covered exactly once")
    for w in range(12, 44):
        assert_equal(words[w], 1, "every qs word read exactly once")


def test_w32_pairs_match_full_helpers() raises:
    # The striped scale/bit pair selections must equal the
    # corresponding entries of the full packed helpers (and,
    # through them, the byte route the packed test proves).
    var state: UInt32 = 987654
    for _trial in range(64):
        var sb = List[UInt8](capacity=176)
        sb.resize(176, UInt8(0))
        for i in range(176):
            state = lcg_next(state)
            sb[i] = UInt8((state >> 16) & 0xFF)
        var w1 = sb_word(sb, 0, 4)
        var w2 = sb_word(sb, 0, 8)
        var w3 = sb_word(sb, 0, 12)
        for c in range(4):
            var half = c if c < 2 else c - 2
            var full = q5k_packed_scales(w1, w2, w3, half)
            var pair = q5k_w32_scale_pair(w1, w2, w3, c)
            var expect = full[0] if c < 2 else full[1]
            for j in range(4):
                assert_equal(pair[j], expect[j], "w32 scale pair entry")
            var lo = dequant.scale_min_k4_list(2 * c, sb, 0)
            var hi = dequant.scale_min_k4_list(2 * c + 1, sb, 0)
            assert_equal(pair[0], lo[0], "w32 scale of sub-block 2c")
            assert_equal(pair[1], hi[0], "w32 scale of sub-block 2c+1")
            assert_equal(pair[2], lo[1], "w32 min of sub-block 2c")
            assert_equal(pair[3], hi[1], "w32 min of sub-block 2c+1")
            var full_bits = q5k_qh_bit_quads(sb_word(sb, 0, 16), half)
            var bit_pair = q5k_w32_bit_pair(sb_word(sb, 0, 16), c)
            var e0 = full_bits[0] if c < 2 else full_bits[2]
            var e1 = full_bits[1] if c < 2 else full_bits[3]
            for j in range(4):
                assert_equal(bit_pair[0][j], e0[j], "w32 bit quad lo")
                assert_equal(bit_pair[1][j], e1[j], "w32 bit quad hi")


def test_w32_thread_partials_match_cpu_twin() raises:
    # Host mirror of the striped kernel over one synthetic
    # row of one super-block, the test_k1_gpu_helpers pattern:
    # per-thread partials from the assignment + pair helpers,
    # summed in thread order, inside the family bar
    # (rel <= 1e-4) against q5k_gemv_cpu.
    var state: UInt32 = 13579
    var w = List[UInt8](capacity=176)
    w.resize(176, UInt8(0))
    for i in range(176):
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
    var cpu_row = q5k_gemv_cpu(w, x, 1, 256)
    var d = dequant.f16_to_f32(UInt16(w[0]) | (UInt16(w[1]) << 8))
    var dmin = dequant.f16_to_f32(UInt16(w[2]) | (UInt16(w[3]) << 8))
    var total = Float32(0.0)
    for t in range(32):
        var a = q5k_w32_assignment(t)
        var scales = q5k_w32_scale_pair(
            sb_word(w, 0, 4), sb_word(w, 0, 8), sb_word(w, 0, 12), a[2]
        )
        var bits = q5k_w32_bit_pair(sb_word(w, 0, a[1] * 4), a[2])
        var w0 = sb_word(w, 0, a[0] * 4)
        var qa = unpack4_f32(w0 & 0x0F0F0F0F) + Float32(16.0) * bits[0]
        var qb = unpack4_f32((w0 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[1]
        var xa = SIMD[DType.float32, 4](
            x[a[3]], x[a[3] + 1], x[a[3] + 2], x[a[3] + 3]
        )
        var xb = SIMD[DType.float32, 4](
            x[a[3] + 32], x[a[3] + 33], x[a[3] + 34], x[a[3] + 35]
        )
        total += d * (
            scales[0] * (qa * xa).reduce_add()
            + scales[1] * (qb * xb).reduce_add()
        ) - dmin * (scales[2] * xa.reduce_add() + scales[3] * xb.reduce_add())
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
    var words = List[Int](capacity=44)
    words.resize(44, 0)
    for t in range(8):
        var a = q5k_vdr_assignment(t)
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
    for w in range(12, 44):
        assert_equal(words[w], 1, "vdr: every qs word read exactly once")


def vdr_q5k_half_partial(
    w: List[UInt8], x: List[Float32], t: Int, half: Int
) -> Float32:
    # One VDR thread's contribution from one block half,
    # restated over host bytes from the same helpers the
    # kernel's q5k_block_dot uses.
    var a = q5k_vdr_assignment(t)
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
    var d = dequant.f16_to_f32(UInt16(w[0]) | (UInt16(w[1]) << 8))
    var dmin = dequant.f16_to_f32(UInt16(w[2]) | (UInt16(w[3]) << 8))
    var scales = q5k_packed_scales(
        sb_word(w, 0, 4), sb_word(w, 0, 8), sb_word(w, 0, 12), half
    )
    var bits = q5k_qh_bit_quads(sb_word(w, 0, (4 + t) * 4), half)
    var w0 = sb_word(w, 0, w0_off * 4)
    var w1 = sb_word(w, 0, (w0_off + 16) * 4)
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
        scales[0][2] * xa.reduce_add()
        + scales[0][3] * xbq.reduce_add()
        + scales[1][2] * xc.reduce_add()
        + scales[1][3] * xd.reduce_add()
    )


def test_vdr_thread_partials_match_cpu_twin() raises:
    var state: UInt32 = 24680
    var w = List[UInt8](capacity=176)
    w.resize(176, UInt8(0))
    for i in range(176):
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
        total += vdr_q5k_half_partial(w, x, t, 0)
        total += vdr_q5k_half_partial(w, x, t, 1)
    var cpu_row = q5k_gemv_cpu(w, x, 1, 256)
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


def quad_at(
    x: List[Float32], yv: Int, off: Int
) -> SIMD[DType.float32, 4]:
    return SIMD[DType.float32, 4](
        x[yv * 4 + off],
        x[yv * 4 + off + 1],
        x[yv * 4 + off + 2],
        x[yv * 4 + off + 3],
    )


def test_block_dot2_matches_block_dot_pair() raises:
    # Beat-It Wave 11: the hoisted-header block dot must
    # equal the two q5k_block_dot calls it replaces
    # EXACTLY (same expressions, same order), for every
    # VDR thread assignment, over randomized super-blocks
    # with sane headers. This is the host half of the
    # hoist kernel's bit-identity claim; the card half is
    # the wave-11 microbench's HEAD_CMP line.
    var state: UInt32 = 13579
    for trial in range(24):
        var w32 = List[UInt32](capacity=44)
        w32.resize(44, UInt32(0))
        for i in range(44):
            state = lcg_next(state)
            w32[i] = state
        # Sane header: d = 1.0, dmin = 0.875 as f16 bits
        # in word 0's low / high halves.
        w32[0] = UInt32(0x3C00) | (UInt32(0x3B00) << 16)
        var x = List[Float32](capacity=256)
        x.resize(256, Float32(0.0))
        for i in range(256):
            state = lcg_next(state)
            x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(128.0)
        var p = w32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for t in range(8):
            var a = q5k_vdr_assignment(t)
            var qh_off = 4 + t
            var xa = quad_at(x, a[2], 0)
            var xbq = quad_at(x, a[2], 32)
            var xc = quad_at(x, a[2], 128)
            var xd = quad_at(x, a[2], 160)
            var xe = quad_at(x, a[3], 0)
            var xf = quad_at(x, a[3], 32)
            var xg = quad_at(x, a[3], 128)
            var xh = quad_at(x, a[3], 160)
            var expected = q5k_block_dot(
                p,
                0,
                0,
                qh_off,
                a[0],
                xa,
                xbq,
                xc,
                xd,
                xa.reduce_add(),
                xbq.reduce_add(),
                xc.reduce_add(),
                xd.reduce_add(),
            ) + q5k_block_dot(
                p,
                0,
                1,
                qh_off,
                a[1],
                xe,
                xf,
                xg,
                xh,
                xe.reduce_add(),
                xf.reduce_add(),
                xg.reduce_add(),
                xh.reduce_add(),
            )
            var got = q5k_block_dot2(
                p,
                0,
                qh_off,
                a[0],
                a[1],
                xa,
                xbq,
                xc,
                xd,
                xa.reduce_add(),
                xbq.reduce_add(),
                xc.reduce_add(),
                xd.reduce_add(),
                xe,
                xf,
                xg,
                xh,
                xe.reduce_add(),
                xf.reduce_add(),
                xg.reduce_add(),
                xh.reduce_add(),
            )
            assert_equal(
                got,
                expected,
                "block_dot2 must equal the block_dot pair exactly",
            )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
