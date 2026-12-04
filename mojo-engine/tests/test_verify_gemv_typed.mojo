# test_verify_gemv_typed.mojo - Wave GPU-SPEC: the verify
# GEMV class's typed host twin (Q5_K / Q6_K / F32 / F16
# beside the Q4_K original).
#
# The typed twin delegates per row to each dtype's own CPU
# GEMV, so its output must be BIT-IDENTICAL to running that
# GEMV on each token row separately and laying the rows out
# token-major - asserted exactly here per dtype, on
# synthetic fixtures in the family style (LCG bytes, tamed
# scale headers so dots stay finite). What this proves is
# the dispatch and the layout; the new device kernels'
# parity against these twins is the family bar (rel <=
# 1e-4) and card work, compile-gated on host. The dtype and
# T refusal names are asserted too.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.f32_gemv.f32_gemv import f16_gemv_cpu, f32_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from kernels.verify_gemv.verify_gemv import (
    DT_F16,
    DT_F32,
    DT_Q5_K,
    DT_Q6_K,
    verify_gemv_cpu_typed,
    verify_output_index,
)


def _lcg(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def _xs(t_count: Int, cols: Int, seed: UInt32) -> List[Float32]:
    var out = List[Float32](capacity=t_count * cols)
    var state = seed
    for _ in range(t_count * cols):
        state = _lcg(state)
        out.append(Float32(Int((state >> 16) & 0xFF)) / Float32(255.0) - Float32(0.5))
    return out^


def _bytes(n: Int, seed: UInt32) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    out.resize(n, UInt8(0))
    var state = seed
    for i in range(n):
        state = _lcg(state)
        out[i] = UInt8((state >> 16) & 0xFF)
    return out^


def _check_rows(
    got: List[Float32],
    xs: List[Float32],
    rows: Int,
    cols: Int,
    t_count: Int,
    expected: List[List[Float32]],
) raises:
    assert_equal(len(got), t_count * rows)
    for t in range(t_count):
        for r in range(rows):
            assert_equal(
                got[verify_output_index(t, r, rows)],
                expected[t][r],
            )


def test_typed_q5k_bit_identical() raises:
    var rows = 4
    var cols = 512
    var t_count = 3
    var w = _bytes(rows * (cols // 256) * 176, UInt32(424242))
    # Tame each block's f16 d / dmin header (0.01 / 0.002).
    for b in range(rows * (cols // 256)):
        var off = b * 176
        w[off] = UInt8(0x12)
        w[off + 1] = UInt8(0x23)
        w[off + 2] = UInt8(0xB8)
        w[off + 3] = UInt8(0x14)
    var xs = _xs(t_count, cols, UInt32(777))
    var got = verify_gemv_cpu_typed(
        DT_Q5_K, w, List[Float32](), xs, rows, cols, t_count, 2, 8
    )
    var expected = List[List[Float32]]()
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        expected.append(q5k_gemv_cpu(w, x, rows, cols))
    _check_rows(got, xs, rows, cols, t_count, expected)


def test_typed_q6k_bit_identical() raises:
    var rows = 4
    var cols = 512
    var t_count = 4
    var w = _bytes(rows * (cols // 256) * 210, UInt32(131313))
    # Tame each block's f16 super-scale at bytes 208..209.
    for b in range(rows * (cols // 256)):
        var off = b * 210 + 208
        w[off] = UInt8(0x12)
        w[off + 1] = UInt8(0x23)
    var xs = _xs(t_count, cols, UInt32(888))
    var got = verify_gemv_cpu_typed(
        DT_Q6_K, w, List[Float32](), xs, rows, cols, t_count, 2, 8
    )
    var expected = List[List[Float32]]()
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        expected.append(q6k_gemv_cpu(w, x, rows, cols))
    _check_rows(got, xs, rows, cols, t_count, expected)


def test_typed_f32_bit_identical() raises:
    var rows = 3
    var cols = 64
    var t_count = 2
    var values = List[Float32](capacity=rows * cols)
    var state = UInt32(5150)
    for _ in range(rows * cols):
        state = _lcg(state)
        values.append(
            Float32(Int((state >> 16) & 0xFF)) / Float32(255.0) - Float32(0.5)
        )
    var xs = _xs(t_count, cols, UInt32(999))
    var got = verify_gemv_cpu_typed(
        DT_F32, List[UInt8](), values, xs, rows, cols, t_count, 2, 8
    )
    var expected = List[List[Float32]]()
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        expected.append(f32_gemv_cpu(values, x, rows, cols))
    _check_rows(got, xs, rows, cols, t_count, expected)


def test_typed_f16_bit_identical() raises:
    var rows = 3
    var cols = 64
    var t_count = 5
    # f16 bit patterns with the exponent masked down (finite,
    # small): sign 0, exponent field <= 15.
    var w = List[UInt8](capacity=rows * cols * 2)
    var state = UInt32(6161)
    for _ in range(rows * cols):
        state = _lcg(state)
        var bits = (state >> 16) & 0x3BFF
        w.append(UInt8(bits & 0xFF))
        w.append(UInt8((bits >> 8) & 0xFF))
    var xs = _xs(t_count, cols, UInt32(111))
    var got = verify_gemv_cpu_typed(
        DT_F16, w, List[Float32](), xs, rows, cols, t_count, 2, 8
    )
    var expected = List[List[Float32]]()
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        expected.append(f16_gemv_cpu(w, x, rows, cols))
    _check_rows(got, xs, rows, cols, t_count, expected)


def test_typed_refusals_are_named() raises:
    var xs = _xs(2, 256, UInt32(222))
    var names = List[String]()
    try:
        _ = verify_gemv_cpu_typed(
            99, List[UInt8](), List[Float32](), xs, 2, 256, 2, 2, 8
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = verify_gemv_cpu_typed(
            DT_Q5_K, List[UInt8](), List[Float32](), xs, 2, 256, 9, 2, 8
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = verify_gemv_cpu_typed(
            DT_Q5_K, List[UInt8](), List[Float32](), xs, 2, 128, 2, 2, 8
        )
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("spec_verify_dtype_unsupported") != -1,
        "dtype refusal misnamed: " + names[0],
    )
    assert_true(
        names[1].find("spec_verify_t_out_of_range") != -1,
        "T refusal misnamed: " + names[1],
    )
    assert_true(
        names[2].find("spec_verify_bad_shape") != -1,
        "shape refusal misnamed: " + names[2],
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
