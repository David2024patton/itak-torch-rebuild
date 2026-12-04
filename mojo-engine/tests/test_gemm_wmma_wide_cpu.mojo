# test_gemm_wmma_wide_cpu.mojo - CPU fixture tests for
# the Wave W1 wide-tile WMMA prefill GEMM variant
# (src/kernels/gemm_wmma_wide.mojo).
#
# Fixtures: SYNTHETIC, named as such, the same tamed
# fixtures tests/test_gemm_wmma_cpu.mojo builds (same
# LCG, same seeds, same super-scale bytes), so the two
# files' numbers are directly comparable. What runs
# here, with no device:
#   - the wide tile/grid arithmetic (32-wide pitch),
#     the wave-to-sub-tile map, and the LDS budget;
#   - the CPU mirrors against the F2 WMMA mirrors
#     EXACTLY (rel == 0): the wide tiling changes no
#     arithmetic, so any drift between the mirrors is a
#     defect by construction;
#   - the CPU mirrors against the Wave D GEMM CPU twins
#     at the fp16-class bar (rel <= 5e-3), at the tile
#     edge shapes 16 / 17 / 32 / 33 / 64 (below one wide
#     tile, a partial tile, one full tile, one tile plus
#     a partial, two full tiles);
#   - the named shape refusals (gemm_wmma_wide_bad_shape).
# The device kernels are proven on the card by tests/
# server_proof_wmma_wide.mojo, and the WMMA instruction
# claim itself by tests/wmma_disasm_gate.sh (Trap 2
# gate, which enqueues the wide kernels beside F2's).

from std.testing import TestSuite, assert_true, assert_equal

from kernels.gemm.gemm import q4k_gemm_cpu, q6k_gemm_cpu, q5k_gemm_cpu
from kernels.gemm.gemm_wmma import (
    q4k_gemm_wmma_cpu,
    q6k_gemm_wmma_cpu,
    q5k_gemm_wmma_cpu,
)
from kernels.gemm.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_cpu,
    q6k_gemm_wmma_wide_cpu,
    q5k_gemm_wmma_wide_cpu,
    check_wmma_wide_dims,
    wmma_wide_tiles,
    wmma_wide_grid,
    wmma_wide_lds_bytes,
    wmma_wide_wave_m,
    wmma_wide_wave_n,
    WMMA_WIDE_TILE_M,
    WMMA_WIDE_TILE_N,
    WMMA_WIDE_WAVES,
    WMMA_WIDE_THREADS,
    WMMA_WIDE_MIN_BATCH,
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


def test_wide_tile_arithmetic() raises:
    assert_equal(WMMA_WIDE_TILE_M, 32)
    assert_equal(WMMA_WIDE_TILE_N, 32)
    assert_equal(WMMA_WIDE_WAVES, 4)
    assert_equal(WMMA_WIDE_THREADS, 128)
    assert_equal(WMMA_WIDE_MIN_BATCH, 32)
    assert_equal(wmma_wide_tiles(1), 1)
    assert_equal(wmma_wide_tiles(16), 1)
    assert_equal(wmma_wide_tiles(17), 1)
    assert_equal(wmma_wide_tiles(32), 1)
    assert_equal(wmma_wide_tiles(33), 2)
    assert_equal(wmma_wide_tiles(6656), 208)
    assert_equal(wmma_wide_grid(32, 32), 1)
    assert_equal(wmma_wide_grid(4096, 1022), 128 * 32)
    assert_equal(wmma_wide_grid(8, 6), 1)
    var refused = False
    try:
        _ = wmma_wide_tiles(0)
    except e:
        refused = String(e).find("gemm_wmma_wide_bad_shape") != -1
    assert_true(refused, "zero length must refuse by name")


def test_wide_wave_map_and_lds_budget() raises:
    # Wave w owns sub-tile (w // 2, w % 2): the four
    # wavefronts cover the four 16x16 quadrants exactly.
    assert_equal(wmma_wide_wave_m(0), 0)
    assert_equal(wmma_wide_wave_n(0), 0)
    assert_equal(wmma_wide_wave_m(1), 0)
    assert_equal(wmma_wide_wave_n(1), 1)
    assert_equal(wmma_wide_wave_m(2), 1)
    assert_equal(wmma_wide_wave_n(2), 0)
    assert_equal(wmma_wide_wave_m(3), 1)
    assert_equal(wmma_wide_wave_n(3), 1)
    # LDS: four 16x16 f16 tiles = 2,048 bytes, far under
    # the 64 KiB RDNA3 per-CU LDS.
    assert_equal(wmma_wide_lds_bytes(), 2048)
    assert_true(wmma_wide_lds_bytes() <= 65536, "LDS budget exceeds the CU")


def test_q4k_wide_mirror_matches_f2_and_twins() raises:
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
    for batch in [16, 17, 32, 33, 64]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var got = q4k_gemm_wmma_wide_cpu(w, x, batch, ROWS, COLS)
        var f2 = q4k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q4k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel_f2 = rel_err(got, f2)
        assert_true(
            rel_f2 == 0.0,
            "q4k wide mirror drifted from the F2 mirror: rel=" + String(rel_f2),
        )
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q4k wide mirror outside fp16 bar: rel=" + String(rel),
        )


def test_q6k_wide_mirror_matches_f2_and_twins() raises:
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
    for batch in [16, 17, 32, 33, 64]:
        var x = make_x(batch, COLS, UInt32(6000 + batch))
        var got = q6k_gemm_wmma_wide_cpu(w, x, batch, ROWS, COLS)
        var f2 = q6k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q6k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel_f2 = rel_err(got, f2)
        assert_true(
            rel_f2 == 0.0,
            "q6k wide mirror drifted from the F2 mirror: rel=" + String(rel_f2),
        )
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q6k wide mirror outside fp16 bar: rel=" + String(rel),
        )


def test_q5k_wide_mirror_matches_f2_and_twins() raises:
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
    for batch in [16, 17, 32, 33, 64]:
        var x = make_x(batch, COLS, UInt32(7000 + batch))
        var got = q5k_gemm_wmma_wide_cpu(w, x, batch, ROWS, COLS)
        var f2 = q5k_gemm_wmma_cpu(w, x, batch, ROWS, COLS)
        var want = q5k_gemm_cpu(w, x, batch, ROWS, COLS)
        assert_equal(len(got), batch * ROWS)
        var rel_f2 = rel_err(got, f2)
        assert_true(
            rel_f2 == 0.0,
            "q5k wide mirror drifted from the F2 mirror: rel=" + String(rel_f2),
        )
        var rel = rel_err(got, want)
        assert_true(
            rel <= 5.0e-3,
            "q5k wide mirror outside fp16 bar: rel=" + String(rel),
        )


def test_wide_refuses_bad_shapes_by_name() raises:
    var x = List[Float32](capacity=100)
    x.resize(100, Float32(0.0))
    var w = List[UInt8](capacity=16)
    w.resize(16, UInt8(0))
    var refused = False
    try:
        _ = q6k_gemm_wmma_wide_cpu(w, x, 0, 8, 512)
    except e:
        refused = String(e).find("gemm_wmma_wide_bad_shape") != -1
    assert_true(refused, "zero batch must refuse by name")
    refused = False
    try:
        check_wmma_wide_dims("probe", 1, 8, 100)
    except e:
        refused = String(e).find("gemm_wmma_wide_bad_shape") != -1
    assert_true(refused, "cols off the K tile must refuse by name")
    refused = False
    try:
        _ = q4k_gemm_wmma_wide_cpu(w, x, 2, 8, 512)
    except e:
        # The input-length refusal is the F2 mirror's own
        # named refusal, inherited by delegation.
        refused = String(e).find("gemm_wmma_bad_shape") != -1
    assert_true(refused, "short input must refuse by name")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
