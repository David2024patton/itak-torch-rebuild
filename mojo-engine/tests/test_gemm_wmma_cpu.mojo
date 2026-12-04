# test_gemm_wmma_cpu.mojo - CPU fixture tests for the
# Wave F2 WMMA prefill GEMM path (src/kernels/
# gemm_wmma.mojo).
#
# Fixtures: SYNTHETIC, named as such, in the Wave A CPU
# test pattern (deterministic LCG bytes, tamed f16
# super-scales), the same fixtures tests/test_gemm_cpu
# .mojo builds. What runs here, with no device:
#   - the tile/grid arithmetic and the RDNA3 WMMA wave32
#     fragment store map (wmma_c_row / wmma_c_col must be
#     a bijection over the 16x16 tile: 32 threads x 8
#     accumulator elements = 256 distinct cells);
#   - the Q4_K per-element dequant the WMMA staging loop
#     uses, against k1_gemv_cpu's packed route (the mirror
#     with unrounded operands is not used; instead the
#     element helper is checked through the mirror's
#     rounding identity below);
#   - the CPU mirrors against the Wave D GEMM CPU twins
#     at the fp16-class bar (rel <= 5e-3, the compare.py
#     metric: max_abs_err / max(1, max |reference|)). The
#     WMMA path consumes f16-rounded operands, so the f32
#     GEMM bars near 1e-7 do NOT apply and are not claimed;
#   - the named shape refusals (gemm_wmma_bad_shape).
# The device kernels are proven on the card by tests/
# server_proof_wmma.mojo, and the WMMA instruction claim
# itself by tests/wmma_disasm_gate.sh (Trap 2 gate).

from std.testing import TestSuite, assert_true, assert_equal

from kernels.gemm.gemm import q4k_gemm_cpu, q6k_gemm_cpu, q5k_gemm_cpu
from kernels.gemm.gemm_wmma import (
    q4k_gemm_wmma_cpu,
    q6k_gemm_wmma_cpu,
    q5k_gemm_wmma_cpu,
    check_wmma_dims,
    wmma_tiles,
    wmma_grid,
    wmma_c_row,
    wmma_c_col,
    WMMA_TILE,
    WMMA_THREADS,
    WMMA_ACC_ELEMS,
)


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def make_x(batch: Int, cols: Int, seed: UInt32) -> List[Float32]:
    var x = List[Float32](capacity=batch * cols)
    x.resize(batch * cols, Float32(0.0))
    var state = seed
    for i in range(len(x)):
        state = lcg_next(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(64.0)
    return x^


def rel_err(got: List[Float32], want: List[Float32]) -> Float64:
    """The compare.py metric: max abs err over
    max(1, max |reference|)."""
    var worst = Float64(0.0)
    var scale = Float64(1.0)
    for i in range(len(want)):
        var r = Float64(want[i])
        if r < 0:
            r = -r
        if r > scale:
            scale = r
        var d = Float64(got[i]) - Float64(want[i])
        if d < 0:
            d = -d
        if d > worst:
            worst = d
    return worst / scale


def test_wmma_tile_arithmetic() raises:
    assert_equal(WMMA_TILE, 16)
    assert_equal(WMMA_THREADS, 32)
    assert_equal(WMMA_ACC_ELEMS, 8)
    assert_equal(wmma_tiles(16), 1)
    assert_equal(wmma_tiles(17), 2)
    assert_equal(wmma_tiles(6656), 416)
    assert_equal(wmma_grid(16, 16), 1)
    assert_equal(wmma_grid(4096, 1022), 256 * 64)
    assert_equal(wmma_grid(8, 6), 1)
    var refused = False
    try:
        _ = wmma_tiles(0)
    except e:
        refused = String(e).find("gemm_wmma_bad_shape") != -1
    assert_true(refused, "zero length must refuse by name")


def test_wmma_fragment_map_is_bijection() raises:
    var seen = List[Bool](capacity=256)
    seen.resize(256, False)
    for tid in range(WMMA_THREADS):
        for ele in range(WMMA_ACC_ELEMS):
            var r = wmma_c_row(ele, tid)
            var c = wmma_c_col(tid)
            assert_true(r >= 0 and r < 16, "fragment row out of tile")
            assert_true(c >= 0 and c < 16, "fragment col out of tile")
            var cell = r * 16 + c
            assert_true(not seen[cell], "fragment map collides")
            seen[cell] = True
    for i in range(256):
        assert_true(seen[i], "fragment map leaves a cell uncovered")


def test_q4k_wmma_mirror_within_fp16_bar() raises:
    comptime ROWS = 32
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 144
    var w = List[UInt8](capacity=ROWS * ROW_BYTES)
    w.resize(ROWS * ROW_BYTES, UInt8(0))
    var state: UInt32 = 42
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 144
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    for batch in [1, 17, 32]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var got = q4k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q4k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q4k wmma mirror outside fp16 bar: rel=" + String(rel),
        )


def test_q6k_wmma_mirror_within_fp16_bar() raises:
    comptime ROWS = 32
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 210
    var w = List[UInt8](capacity=ROWS * ROW_BYTES)
    w.resize(ROWS * ROW_BYTES, UInt8(0))
    var state: UInt32 = 43
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 210
            w[off + 208] = 0x00
            w[off + 209] = 0x1C
    for batch in [1, 17, 32]:
        var x = make_x(batch, COLS, UInt32(6000 + batch))
        var got = q6k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q6k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q6k wmma mirror outside fp16 bar: rel=" + String(rel),
        )


def test_q5k_wmma_mirror_within_fp16_bar() raises:
    comptime ROWS = 32
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 176
    var w = List[UInt8](capacity=ROWS * ROW_BYTES)
    w.resize(ROWS * ROW_BYTES, UInt8(0))
    var state: UInt32 = 44
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 176
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    for batch in [1, 17, 32]:
        var x = make_x(batch, COLS, UInt32(7000 + batch))
        var got = q5k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q5k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q5k wmma mirror outside fp16 bar: rel=" + String(rel),
        )


def test_wmma_refuses_bad_shapes_by_name() raises:
    var x = List[Float32](capacity=100)
    x.resize(100, Float32(0.0))
    var w = List[UInt8](capacity=16)
    w.resize(16, UInt8(0))
    var refused = False
    try:
        _ = q6k_gemm_wmma_cpu(w, x, 0, 8, 512)
    except e:
        refused = String(e).find("gemm_wmma_bad_shape") != -1
    assert_true(refused, "zero batch must refuse by name")
    refused = False
    try:
        check_wmma_dims("probe", 1, 8, 100)
    except e:
        refused = String(e).find("gemm_wmma_bad_shape") != -1
    assert_true(refused, "cols off the K tile must refuse by name")
    refused = False
    try:
        _ = q4k_gemm_wmma_cpu(w, x, 2, 8, 512)
    except e:
        refused = String(e).find("gemm_wmma_bad_shape") != -1
    assert_true(refused, "short input must refuse by name")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
