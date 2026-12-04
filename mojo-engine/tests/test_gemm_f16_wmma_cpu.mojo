# test_gemm_f16_wmma_cpu.mojo - CPU fixture tests for
# the Beat-It Wave 1 F16 WMMA prefill GEMM
# (src/kernels/gemm_f16_wmma.mojo, consuming
# src/kernels/dequant_f16.mojo).
#
# Fixtures: SYNTHETIC, named as such, in the Wave A CPU
# test pattern (deterministic LCG bytes, tamed f16
# super-scales), the same fixtures tests/test_gemm_wmma_
# cpu.mojo builds. What runs here, with no device:
#   - the composed path (dequant mirror -> F16 GEMM
#     mirror) against the F2 WMMA mirrors EXACTLY: the
#     dequant identity makes both sides the same
#     sequential f32 sum over identical f16 operands in
#     the same K order, so the bar is exact equality,
#     not a tolerance;
#   - the composed path against the Wave D GEMM CPU
#     twins at the fp16-class bar (rel <= 5e-3), the
#     standing bar for f16-operand paths;
#   - the named shape refusals (gemm_f16_wmma_bad_shape).
# Beat-It Wave 2 adds: the big-tile mirror
# (f16_gemm_wmma_big_cpu) held EXACTLY against the F2
# mirrors at shapes crossing its 128x64 tile, and the
# big grid / LDS shape rules.
# Beat-It Wave 4 adds: the double-buffered big-tile
# mirror (f16_gemm_wmma_big_dbuf_cpu) held EXACTLY
# against the F2 mirrors at the same shapes (the
# ping-pong schedule changes no arithmetic), and the
# dbuf LDS shape rule.
# The device kernel is proven on the card by tests/
# server_proof_wmma_f16.mojo, and the WMMA instruction
# claim itself by tests/wmma_disasm_gate.sh (Trap 2).

from std.testing import TestSuite, assert_true, assert_equal

from kernels.gemm.gemm import q4k_gemm_cpu
from kernels.gemm.gemm_wmma import q4k_gemm_wmma_cpu, q6k_gemm_wmma_cpu, q5k_gemm_wmma_cpu
from kernels.dequant.dequant_f16 import (
    q4k_dequant_f16_cpu,
    q6k_dequant_f16_cpu,
    q5k_dequant_f16_cpu,
)
from kernels.gemm.gemm_f16_wmma import (
    f16_gemm_wmma_cpu,
    check_gemm_f16_dims,
    f16_gemm_wmma_big_cpu,
    f16_gemm_wmma_big_dbuf_cpu,
    wmma_big_grid,
    wmma_big_lds_bytes,
    wmma_big_dbuf_lds_bytes,
    WMMA_BIG_TILE_M,
    WMMA_BIG_TILE_N,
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


def make_bytes(n: Int, seed: UInt32) -> List[UInt8]:
    var w = List[UInt8](capacity=n)
    w.resize(n, UInt8(0))
    var state = seed
    for i in range(n):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    return w^


def rel_err(got: List[Float32], want: List[Float32]) -> Float64:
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


def assert_exact(got: List[Float32], want: List[Float32], what: String) raises:
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_true(
            got[i] == want[i],
            what + " differs at element " + String(i),
        )


def test_q4k_composed_matches_f2_exactly() raises:
    comptime ROWS = 32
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
    var w16 = q4k_dequant_f16_cpu(w, ROWS, COLS)
    for batch in [1, 17, 32, 48]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var got = f16_gemm_wmma_cpu(w16, x, batch, ROWS, COLS)
        var want = q4k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        assert_exact(got, want, "q4k composed path vs F2 mirror")


def test_q6k_composed_matches_f2_exactly() raises:
    comptime ROWS = 32
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 210
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(43))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 210
            w[off + 208] = 0x00
            w[off + 209] = 0x1C
    var w16 = q6k_dequant_f16_cpu(w, ROWS, COLS)
    for batch in [1, 17, 32, 48]:
        var x = make_x(batch, COLS, UInt32(6000 + batch))
        var got = f16_gemm_wmma_cpu(w16, x, batch, ROWS, COLS)
        var want = q6k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        assert_exact(got, want, "q6k composed path vs F2 mirror")


def test_q5k_composed_matches_f2_exactly() raises:
    comptime ROWS = 32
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
    var w16 = q5k_dequant_f16_cpu(w, ROWS, COLS)
    for batch in [1, 17, 32, 48]:
        var x = make_x(batch, COLS, UInt32(7000 + batch))
        var got = f16_gemm_wmma_cpu(w16, x, batch, ROWS, COLS)
        var want = q5k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        assert_exact(got, want, "q5k composed path vs F2 mirror")


def test_composed_within_fp16_bar_of_wave_d() raises:
    comptime ROWS = 32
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
    var w16 = q4k_dequant_f16_cpu(w, ROWS, COLS)
    var x = make_x(32, COLS, UInt32(5032))
    var got = f16_gemm_wmma_cpu(w16, x, 32, ROWS, COLS)
    var want = q4k_gemm_cpu(w, x, 32, ROWS, COLS)
    var rel = rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "composed path outside fp16 bar vs Wave D twin: rel=" + String(rel),
    )


def test_gemm_f16_refusals() raises:
    var refused = False
    try:
        check_gemm_f16_dims("x", 0, 32, 512)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "zero batch must refuse by name")
    refused = False
    try:
        check_gemm_f16_dims("x", 32, 32, 520)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "cols off the K tile must refuse by name")
    var w16 = List[Float32](capacity=16)
    w16.resize(16, Float32(0.0))
    var x = make_x(2, 512, UInt32(1))
    refused = False
    try:
        _ = f16_gemm_wmma_cpu(w16, x, 2, 32, 512)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "a short weight buffer must refuse by name")


def test_big_mirror_matches_f2_exactly() raises:
    # Beat-It Wave 2: the big-tile mirror is the shared
    # mirror under the big shape rules (the tiling
    # changes no arithmetic), so the composed path
    # through it equals the F2 mirrors EXACTLY, at batch
    # counts crossing the 128-row batch tile and rows
    # crossing the 64-row output tile.
    comptime ROWS = 96
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 144
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(45))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 144
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    var w16 = q4k_dequant_f16_cpu(w, ROWS, COLS)
    for batch in [1, 64, 127, 128, 129]:
        var x = make_x(batch, COLS, UInt32(8000 + batch))
        var got = f16_gemm_wmma_big_cpu(w16, x, batch, ROWS, COLS)
        var want = q4k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        assert_exact(got, want, "q4k big composed path vs F2 mirror")


def test_big_grid_and_shape_rules() raises:
    assert_equal(WMMA_BIG_TILE_M, 128)
    assert_equal(WMMA_BIG_TILE_N, 64)
    assert_equal(wmma_big_grid(64, 128), 1)
    assert_equal(wmma_big_grid(96, 129), 2 * 2)
    assert_equal(wmma_big_grid(26624, 512), 416 * 4)
    assert_equal(wmma_big_lds_bytes(), 12 * 16 * 16 * 2)
    var refused = False
    try:
        _ = wmma_big_grid(0, 128)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "zero rows must refuse the grid by name")
    refused = False
    try:
        var w16 = List[Float32](capacity=16)
        w16.resize(16, Float32(0.0))
        var x = make_x(2, 512, UInt32(1))
        _ = f16_gemm_wmma_big_cpu(w16, x, 2, 32, 520)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "big mirror must refuse cols off the K tile")


def test_dbuf_mirror_matches_f2_exactly() raises:
    # Beat-It Wave 4: the double-buffered mirror is the
    # shared mirror under the big shape rules (the
    # ping-pong schedule changes no arithmetic), so the
    # composed path through it equals the F2 mirrors
    # EXACTLY, at the big test's shapes.
    comptime ROWS = 96
    comptime COLS = 512
    comptime ROW_BYTES = (COLS // 256) * 144
    var w = make_bytes(ROWS * ROW_BYTES, UInt32(45))
    for row in range(ROWS):
        for sb in range(COLS // 256):
            var off = row * ROW_BYTES + sb * 144
            w[off] = 0x00
            w[off + 1] = 0x1C
            w[off + 2] = 0x00
            w[off + 3] = 0x18
    var w16 = q4k_dequant_f16_cpu(w, ROWS, COLS)
    for batch in [1, 64, 127, 128, 129]:
        var x = make_x(batch, COLS, UInt32(8000 + batch))
        var got = f16_gemm_wmma_big_dbuf_cpu(w16, x, batch, ROWS, COLS)
        var want = q4k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        assert_exact(got, want, "q4k dbuf composed path vs F2 mirror")


def test_dbuf_shape_rules() raises:
    assert_equal(wmma_big_dbuf_lds_bytes(), 24 * 16 * 16 * 2)
    var refused = False
    try:
        var w16 = List[Float32](capacity=16)
        w16.resize(16, Float32(0.0))
        var x = make_x(2, 512, UInt32(1))
        _ = f16_gemm_wmma_big_dbuf_cpu(w16, x, 2, 32, 520)
    except e:
        refused = String(e).find("gemm_f16_wmma_bad_shape") != -1
    assert_true(refused, "dbuf mirror must refuse cols off the K tile")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
