# test_gemv_zero_extent.mojo - cycle-1 fix L16: the
# quantized GEMV CPU twins refuse a zero extent by name.
#
# k1_gemv_cpu, q5k_gemv_cpu, and q6k_gemv_cpu validated
# cols with `cols % 256 != 0`, which 0 passes, and their
# length checks agree with empty storage at rows == 0,
# so a malformed zero shape returned a plausible zero
# vector instead of refusing. Each twin now refuses
# gemv_zero_extent when rows or cols is 0, before any
# other shape check.

from std.testing import TestSuite, assert_true

from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu


def _refuses_gemv_zero_extent(msg: String) -> Bool:
    return msg.find("gemv_zero_extent") != -1


def test_k1_zero_extent_refuses() raises:
    var w = List[UInt8]()
    var x = List[Float32]()
    var msg = String("")
    try:
        _ = k1_gemv_cpu(w, x, 0, 256)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "k1 rows=0 must refuse gemv_zero_extent, got: " + msg,
    )
    msg = ""
    try:
        _ = k1_gemv_cpu(w, x, 4, 0)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "k1 cols=0 must refuse gemv_zero_extent, got: " + msg,
    )


def test_q5k_zero_extent_refuses() raises:
    var w = List[UInt8]()
    var x = List[Float32]()
    var msg = String("")
    try:
        _ = q5k_gemv_cpu(w, x, 0, 256)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "q5k rows=0 must refuse gemv_zero_extent, got: " + msg,
    )
    msg = ""
    try:
        _ = q5k_gemv_cpu(w, x, 4, 0)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "q5k cols=0 must refuse gemv_zero_extent, got: " + msg,
    )


def test_q6k_zero_extent_refuses() raises:
    var w = List[UInt8]()
    var x = List[Float32]()
    var msg = String("")
    try:
        _ = q6k_gemv_cpu(w, x, 0, 256)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "q6k rows=0 must refuse gemv_zero_extent, got: " + msg,
    )
    msg = ""
    try:
        _ = q6k_gemv_cpu(w, x, 4, 0)
    except e:
        msg = String(e)
    assert_true(
        _refuses_gemv_zero_extent(msg),
        "q6k cols=0 must refuse gemv_zero_extent, got: " + msg,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
