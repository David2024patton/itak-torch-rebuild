# test_verify_gemv_cpu.mojo - Wave PL-SPEC: the small-T
# verify GEMV class's host twin, T validator, and layout.
#
# The twin delegates per row to k1_gemv_cpu, so its outputs
# must be BIT-IDENTICAL to running the decode GEMV on each
# token row separately - asserted exactly here, at several T
# across the configured band, on a synthetic Q4_K fixture
# (LCG bytes, tamed d/dmin headers in the F1-B fixture style
# so the values stay in a sane range). The device kernel's
# own parity bar (rel <= 1e-4 against this twin) is card
# work; on host the kernel standalone-compiles for gfx1100
# (recorded in the wave note).

from std.testing import TestSuite, assert_true, assert_equal

from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.verify_gemv.verify_gemv import (
    VERIFY_T_CAP,
    verify_check_t,
    verify_gemv_cpu,
    verify_output_index,
)


def _lcg(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def _fixture(
    rows: Int, cols: Int, t_count: Int
) -> Tuple[List[UInt8], List[Float32]]:
    var row_bytes = (cols // 256) * 144
    var w = List[UInt8](capacity=rows * row_bytes)
    w.resize(rows * row_bytes, UInt8(0))
    var state = UInt32(987654321)
    for i in range(len(w)):
        state = _lcg(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    # Tame the f16 d / dmin headers (0.01 / 0.002 in f16 bits:
    # 0x2312 / 0x14B8 little-endian) so dots stay finite and
    # modest, the F1-B fixture discipline.
    for row in range(rows):
        for sb in range(cols // 256):
            var off = row * row_bytes + sb * 144
            w[off] = UInt8(0x12)
            w[off + 1] = UInt8(0x23)
            w[off + 2] = UInt8(0xB8)
            w[off + 3] = UInt8(0x14)
    var xs = List[Float32](capacity=t_count * cols)
    for i in range(t_count * cols):
        state = _lcg(state)
        xs.append(Float32(Int((state >> 16) % 2001) - 1000) / Float32(997.0))
    return (w^, xs^)


def test_verify_twin_bit_identical_to_decode_gemv() raises:
    var rows = 8
    var cols = 512
    for t_count in [2, 4, 8]:
        var fixture = _fixture(rows, cols, t_count)
        var w = fixture[0].copy()
        var xs = fixture[1].copy()
        var out = verify_gemv_cpu(w, xs, rows, cols, t_count, 2, 8)
        assert_equal(len(out), t_count * rows)
        for t in range(t_count):
            var x = List[Float32](capacity=cols)
            for i in range(cols):
                x.append(xs[t * cols + i])
            var want = k1_gemv_cpu(w, x, rows, cols)
            for r in range(rows):
                var got = out[verify_output_index(t, r, rows)]
                assert_true(
                    got == want[r],
                    "verify twin must be bit-identical per row",
                )


def test_verify_check_t_range_and_refusals() raises:
    assert_equal(verify_check_t(2, 2, 8), 2)
    assert_equal(verify_check_t(8, 2, 8), 8)
    assert_equal(VERIFY_T_CAP, 8)
    # Below the band, above the band, and above the compiled
    # capacity all refuse by name.
    var cases = List[Tuple[Int, Int, Int]]()
    cases.append((1, 2, 8))
    cases.append((9, 2, 8))
    cases.append((9, 2, 16))
    cases.append((4, 0, 8))
    var saw = 0
    for i in range(len(cases)):
        try:
            _ = verify_check_t(cases[i][0], cases[i][1], cases[i][2])
            assert_true(False, "out-of-band T must refuse")
        except e:
            assert_true(
                String(e).find("spec_verify_t_out_of_range") != -1,
                "refusal names spec_verify_t_out_of_range",
            )
            saw += 1
    assert_equal(saw, len(cases))
    # The twin refuses a bad input length by name too.
    var fixture = _fixture(8, 512, 4)
    var short = List[Float32]()
    short.append(Float32(0.0))
    try:
        _ = verify_gemv_cpu(fixture[0].copy(), short, 8, 512, 4, 2, 8)
        assert_true(False, "short inputs must refuse")
    except e:
        assert_true(
            String(e).find("spec_verify_bad_shape") != -1,
            "refusal names spec_verify_bad_shape",
        )


def test_verify_output_layout_is_token_major() raises:
    assert_equal(verify_output_index(0, 0, 8), 0)
    assert_equal(verify_output_index(1, 0, 8), 8)
    assert_equal(verify_output_index(3, 7, 8), 31)
    assert_equal(verify_output_index(2, 5, 19968), 2 * 19968 + 5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
