# test_gpu_argmax_vm.mojo - Wave P2: the device row
# argmax's host fold (src/spec/gpu_argmax.mojo).
#
# The kernel folds each row with argmax_better in a
# strided grouping and a shared-memory tree; the claim
# that grouping cannot change the winner rests on the
# combine being a total order with spec_argmax_row's
# exact tie and NaN rules. That claim is host-provable,
# and this file proves it: the grouped fold at strides 1,
# 3, 32, and ARGMAX_THREADS must equal spec_argmax_row on
# every row tried - LCG rows at awkward lengths, repeated
# maxima (ties to the lowest id), NaN at position 0 (the
# poison case: the answer stays 0), NaN mid-row (never
# wins), -inf heads, and single-element rows. The device
# kernel itself is compile-gated for gfx1100 (the GPU-SPEC
# gate's probe enqueues it) and card-proven in the wave's
# re-measure window.

from std.testing import TestSuite, assert_true, assert_equal

from spec.gpu_argmax import (
    ARGMAX_THREADS,
    row_argmax_fold,
    row_argmax_grouped,
)
from spec.sampler_walk import spec_argmax_row


def _lcg(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def _nan() -> Float32:
    return Float32(0.0) / Float32(0.0)


def _neg_inf() -> Float32:
    return Float32(-1.0) / Float32(0.0)


def _row(n: Int, seed: UInt32) -> List[Float32]:
    var out = List[Float32](capacity=n)
    var state = seed
    for _ in range(n):
        state = _lcg(state)
        out.append(
            Float32(Int((state >> 16) & 0xFF) - 128) / Float32(32.0)
        )
    return out^


def _check_row(x: List[Float32], label: String) raises:
    var want = spec_argmax_row(x, 0, len(x))
    for stride in [1, 3, 32, ARGMAX_THREADS]:
        var got = row_argmax_grouped(x, 0, len(x), stride)
        assert_equal(
            got,
            want,
            label
            + " stride "
            + String(stride)
            + ": grouped fold disagrees with spec_argmax_row",
        )


def test_grouped_matches_scan_random_rows() raises:
    for n in [1, 2, 17, 255, 256, 257, 1027, 4096]:
        _check_row(_row(n, UInt32(9000 + n)), "random n=" + String(n))


def test_grouped_matches_scan_ties() raises:
    var x = _row(300, UInt32(31))
    # Plant the same maximum at three positions; the
    # lowest id must win under every grouping.
    x[7] = Float32(99.0)
    x[150] = Float32(99.0)
    x[299] = Float32(99.0)
    assert_equal(spec_argmax_row(x, 0, len(x)), 7)
    _check_row(x, "ties")
    var flat = List[Float32](capacity=64)
    for _ in range(64):
        flat.append(Float32(1.5))
    assert_equal(spec_argmax_row(flat, 0, len(flat)), 0)
    _check_row(flat, "all equal")


def test_grouped_matches_scan_nan_edges() raises:
    var poisoned = _row(300, UInt32(32))
    poisoned[0] = _nan()
    poisoned[10] = Float32(99.0)
    assert_equal(spec_argmax_row(poisoned, 0, len(poisoned)), 0)
    _check_row(poisoned, "nan at 0")
    var mid = _row(300, UInt32(33))
    mid[5] = _nan()
    mid[6] = _nan()
    _check_row(mid, "nan mid-row")
    var all_nan = List[Float32](capacity=40)
    for _ in range(40):
        all_nan.append(_nan())
    assert_equal(spec_argmax_row(all_nan, 0, len(all_nan)), 0)
    _check_row(all_nan, "all nan")


def test_grouped_matches_scan_inf_edges() raises:
    var x = _row(300, UInt32(34))
    x[0] = _neg_inf()
    _check_row(x, "neg inf head")
    var all_inf = List[Float32](capacity=40)
    for _ in range(40):
        all_inf.append(_neg_inf())
    assert_equal(spec_argmax_row(all_inf, 0, len(all_inf)), 0)
    _check_row(all_inf, "all neg inf")
    var mixed = _row(300, UInt32(35))
    mixed[0] = _neg_inf()
    mixed[1] = _nan()
    mixed[2] = _neg_inf()
    _check_row(mixed, "neg inf head with nan")


def test_fold_matches_scan_per_row() raises:
    var rows = 5
    var row_len = 1027
    var x = List[Float32](capacity=rows * row_len)
    var state = UInt32(777)
    for _ in range(rows * row_len):
        state = _lcg(state)
        x.append(Float32(Int((state >> 16) & 0xFF) - 128) / Float32(32.0))
    x[2 * row_len + 3] = _nan()
    x[4 * row_len] = _nan()
    var got = row_argmax_fold(x, rows, row_len)
    assert_equal(len(got), rows)
    for r in range(rows):
        assert_equal(
            got[r],
            spec_argmax_row(x, r * row_len, row_len),
            "fold row " + String(r) + " disagrees with spec_argmax_row",
        )


def test_grouped_refusals_are_named() raises:
    var x = _row(16, UInt32(1))
    var names = List[String]()
    try:
        _ = row_argmax_grouped(x, 0, 0, 1)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = row_argmax_grouped(x, 8, 16, 1)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = row_argmax_fold(x, 2, 16)
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(len(names)):
        assert_true(
            names[i].find("spec_argmax_bad_shape") != -1,
            "argmax refusal misnamed: " + names[i],
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
