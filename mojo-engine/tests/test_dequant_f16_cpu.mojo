# test_dequant_f16_cpu.mojo - CPU fixture tests for the
# Beat-It Wave 1 dequantize-to-F16 kernels
# (src/kernels/dequant_f16.mojo).
#
# Fixtures: SYNTHETIC, named as such, in the Wave A CPU
# test pattern (deterministic LCG bytes, tamed f16
# super-scales), the same fixtures tests/test_gemm_wmma_
# cpu.mojo builds. What runs here, with no device:
#   - the grid arithmetic and its named refusals;
#   - each type's CPU mirror against the per-element
#     ground truth it must reproduce exactly: the proven
#     element helpers (kernels.gemm_wmma / kernels.
#     dequant, themselves held against the Rust semantic
#     reference) composed with the WMMA path's own f16
#     operand rounding (_round_f16). The mirror IS that
#     composition walked in row-major order, so the bar
#     is exact equality, not a tolerance;
#   - the named shape refusals (dequant_f16_bad_shape).
# The device kernels are proven on the card by tests/
# server_proof_wmma_f16.mojo.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.dequant.dequant import q6k_element_list, q5k_element_list
from kernels.gemm.gemm_wmma import q4k_element_list, _round_f16
from kernels.dequant.dequant_f16 import (
    q4k_dequant_f16_cpu,
    q6k_dequant_f16_cpu,
    q5k_dequant_f16_cpu,
    check_dequant_f16_dims,
    dequant_f16_grid,
    DEQUANT_F16_THREADS,
    DEQUANT_F16_FAST_THREADS,
    q4k_fast_within,
    q5k_fast_within,
    q6k_fast_within,
)


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def make_bytes(n: Int, seed: UInt32) -> List[UInt8]:
    var w = List[UInt8](capacity=n)
    w.resize(n, UInt8(0))
    var state = seed
    for i in range(n):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    return w^


def test_dequant_f16_grid_arithmetic() raises:
    assert_equal(DEQUANT_F16_THREADS, 256)
    assert_equal(dequant_f16_grid(1, 256), 1)
    assert_equal(dequant_f16_grid(32, 512), 64)
    assert_equal(dequant_f16_grid(26624, 6656), 26624 * 26)
    var refused = False
    try:
        _ = dequant_f16_grid(0, 256)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "zero rows must refuse by name")
    refused = False
    try:
        _ = dequant_f16_grid(4, 384)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "cols off the super-block must refuse by name")


def test_q4k_dequant_matches_elements() raises:
    comptime ROWS = 8
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 144
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(42))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 144
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    var got = q4k_dequant_f16_cpu(w, ROWS, COLS)
    assert_equal(len(got), ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            var sb_off = r * ROW_BYTES + (c >> 8) * 144
            var want = _round_f16(q4k_element_list(w, sb_off, c & 255))
            assert_true(
                got[r * COLS + c] == want,
                "q4k dequant differs from the element helper at "
                + String(r)
                + "/"
                + String(c),
            )


def test_q6k_dequant_matches_elements() raises:
    comptime ROWS = 8
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 210
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(43))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 210
            w[off + 208] = 0x00
            w[off + 209] = 0x1C
    var got = q6k_dequant_f16_cpu(w, ROWS, COLS)
    assert_equal(len(got), ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            var sb_off = r * ROW_BYTES + (c >> 8) * 210
            var want = _round_f16(q6k_element_list(w, sb_off, c & 255))
            assert_true(
                got[r * COLS + c] == want,
                "q6k dequant differs from the element helper at "
                + String(r)
                + "/"
                + String(c),
            )


def test_q5k_dequant_matches_elements() raises:
    comptime ROWS = 8
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 176
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(44))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 176
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    var got = q5k_dequant_f16_cpu(w, ROWS, COLS)
    assert_equal(len(got), ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            var sb_off = r * ROW_BYTES + (c >> 8) * 176
            var want = _round_f16(q5k_element_list(w, sb_off, c & 255))
            assert_true(
                got[r * COLS + c] == want,
                "q5k dequant differs from the element helper at "
                + String(r)
                + "/"
                + String(c),
            )


def test_dequant_refusals() raises:
    var w = make_bytes(8 * 288, UInt32(7))
    var refused = False
    try:
        _ = q4k_dequant_f16_cpu(w, 0, 512)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "zero rows must refuse by name")
    refused = False
    try:
        _ = q4k_dequant_f16_cpu(w, 8, 384)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "cols off the super-block must refuse by name")
    refused = False
    try:
        _ = q6k_dequant_f16_cpu(w, 8, 512)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "a short byte list must refuse by name")
    refused = False
    try:
        check_dequant_f16_dims("x", 8, 512, 144, 8 * 288 - 1)
    except e:
        refused = String(e).find("dequant_f16_bad_shape") != -1
    assert_true(refused, "an off-by-one byte list must refuse by name")


def _assert_fast_coverage(kind: String) raises:
    """Every element of the 256-element super-block is
    owned by exactly one (thread, group, lane) of the
    fast kernel's map for `kind`."""
    var seen = List[Int](capacity=256)
    seen.resize(256, 0)
    for t in range(DEQUANT_F16_FAST_THREADS):
        for grp in range(2):
            var first: Int
            if kind == "q6k":
                first = q6k_fast_within(t, grp)
            elif kind == "q5k":
                first = q5k_fast_within(t, grp)
            else:
                first = q4k_fast_within(t, grp)
            for j in range(4):
                var w = first + j
                assert_true(
                    0 <= w and w < 256,
                    kind + " fast map leaves the super-block",
                )
                seen[w] += 1
    for i in range(256):
        assert_equal(
            seen[i], 1, kind + " fast map must own each element once"
        )


def test_fast_map_coverage_q4k() raises:
    _assert_fast_coverage("q4k")


def test_fast_map_coverage_q6k() raises:
    _assert_fast_coverage("q6k")


def test_fast_map_coverage_q5k() raises:
    _assert_fast_coverage("q5k")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
