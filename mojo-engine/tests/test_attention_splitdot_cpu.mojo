# test_attention_splitdot_cpu.mojo - Beat-It Wave 12
# proofs for the split-dot restructure's CPU mirror in
# model/gpu_layer_batch.mojo.
#
# The restructure's claim is the opposite of Wave 5's:
# the grouped kernel was a pure reorganization and had
# to be bit-identical; the split-dot kernel REGROUPS
# floating-point summation on purpose (that regrouping
# is the whole mechanism), so its partials are NOT
# bit-identical to the grouped mirror's, and this file
# MEASURES the regrouping instead of denying it:
#
# - the partial MAX is fold-order-free and must stay
#   EXACTLY equal to the grouped mirror's, element for
#   element (a max that moved would be a bug, not a
#   regrouping);
# - the partial OUT and SUM drift must be nonzero on
#   the production geometry (the regrouping is real)
#   and stay inside the named rounding ceilings below
#   (the regrouping is only rounding);
# - the merged split-dot rows must sit within the
#   merged ceiling of attention_batch_causal_cpu, the
#   standing batch twin.
#
# The ceilings are measurement ceilings, not the
# batch-invariance gate: they exist to catch a
# runaway (a wrong index, a dropped term), never to
# certify bit-identity. Measured on these fixtures
# when the wave was built (diag seam, phase
# attention_splitdot): worst partial OUT drift 0.0
# (the coarse fixture values keep the products
# exact; the SUM fold is where the regrouping shows),
# worst partial SUM drift 9.54e-07, worst merged
# drift 3.58e-07, about one Float32 ulp at the merged
# scale and the same size as the standing split-KV
# exception class (worst 2.38e-07, bound 1e-6). The
# ceilings below are set at roughly 5x those measured
# worsts (cycle-3 fix G304): PARTIAL_CEILING 5.0e-6
# over the 9.54e-07 partial worst, MERGED_CEILING
# 2.0e-6 over the 3.58e-07 merged worst; the wave-era
# ceilings (1.0e-4 / 1.0e-5) sat 100x / 28x above the
# measurements and would not have caught a 10x
# regrouping regression. The
# gate question was David's, priced by
# bench/mojo-engine-beat-it-attn12-2026-12-01.md;
# he granted the exception on 2026-12-02, and this
# route's regrouping is the gate's second named
# exception (see tests/test_batch_invariance.mojo).
#
# The team and LDS helpers get the Wave 5 treatment:
# the team shape is pinned per tile, the shared-memory
# accounting must keep every compiled tile inside the
# device limit, and the coverage validator must refuse
# an over-budget tile by name.

from std.testing import TestSuite, assert_true, assert_equal

from attention.attention import attention_merge_partials_cpu
from diag import log_debug
from model.gpu_layer_batch import (
    ATTN_SPLITDOT_FOLD,
    attention_batch_causal_cpu,
    attention_batch_gqa_partials_cpu,
    attention_batch_gqa_splitdot_causal_cpu,
    attention_batch_gqa_splitdot_partials_cpu,
    attention_gqa_lds_bytes,
    attention_gqa_splitdot_lds_bytes,
    attn_splitdot_team,
    gpu_layer_check_attention_gqa_splitdot,
)

# Measurement ceilings on these fixtures (see header):
# partial OUT/SUM entries are unnormalized sums over up
# to a few hundred terms of O(1) factors; the merged
# rows are normalized attention outputs.
comptime PARTIAL_CEILING = Float64(5.0e-6)
comptime MERGED_CEILING = Float64(2.0e-6)


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _make(n: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101)
    return x^


def _abs(x: Float32) -> Float64:
    var v = Float64(x)
    return -v if v < 0 else v


def _measure_drift(
    batch: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    first_stored: Int,
    splits: Int,
    tile: Int,
) raises -> Tuple[Float64, Float64, Float64]:
    """One geometry: (worst partial OUT drift, worst
    partial SUM drift, worst merged drift) of the
    split-dot mirror against the grouped mirror and
    the standing causal twin. The partial MAX equality
    is asserted exactly inside."""
    var q_width = q_heads * head_dim
    var kv_width = kv_heads * head_dim
    var total_stored = first_stored + batch - 1
    var q_rows = _make(batch * q_width, 3)
    var keys = _make(total_stored * kv_width, 5)
    var values = _make(total_stored * kv_width, 7)
    var grouped = attention_batch_gqa_partials_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        q_heads,
        kv_heads,
        head_dim,
        splits,
        tile,
    )
    var splitdot = attention_batch_gqa_splitdot_partials_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        q_heads,
        kv_heads,
        head_dim,
        splits,
        tile,
    )
    var worst_out = Float64(0.0)
    var worst_sum = Float64(0.0)
    for i in range(len(grouped[0])):
        var d = _abs(grouped[0][i] - splitdot[0][i])
        if d > worst_out:
            worst_out = d
    for i in range(len(grouped[1])):
        # The max is a fold of comparisons: regrouping
        # cannot move it. Exact, by name.
        assert_equal(grouped[1][i], splitdot[1][i])
    for i in range(len(grouped[2])):
        var d = _abs(grouped[2][i] - splitdot[2][i])
        if d > worst_sum:
            worst_sum = d
    var merged_sd = attention_batch_gqa_splitdot_causal_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        q_heads,
        kv_heads,
        head_dim,
        splits,
        tile,
    )
    var causal = attention_batch_causal_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        q_heads,
        kv_heads,
        head_dim,
        splits,
        tile,
    )
    var worst_merged = Float64(0.0)
    for i in range(len(causal)):
        var d = _abs(causal[i] - merged_sd[i])
        if d > worst_merged:
            worst_merged = d
    # The grouped mirror's own merge must reproduce the
    # causal twin exactly (the Wave 5 claim, rechecked
    # here so the drift above is attributable to the
    # split-dot regrouping alone).
    for b in range(batch):
        var g_out = List[Float32](capacity=splits * q_heads * head_dim)
        g_out.resize(splits * q_heads * head_dim, Float32(0.0))
        var g_max = List[Float32](capacity=splits * q_heads)
        g_max.resize(splits * q_heads, Float32(0.0))
        var g_sum = List[Float32](capacity=splits * q_heads)
        g_sum.resize(splits * q_heads, Float32(0.0))
        for i in range(splits * q_heads * head_dim):
            g_out[i] = grouped[0][b * splits * q_heads * head_dim + i]
        for i in range(splits * q_heads):
            g_max[i] = grouped[1][b * splits * q_heads + i]
            g_sum[i] = grouped[2][b * splits * q_heads + i]
        var merged_g = attention_merge_partials_cpu(
            g_out, g_max, g_sum, splits, q_heads, head_dim
        )
        for i in range(q_width):
            assert_equal(merged_g[i], causal[b * q_width + i])
    return (worst_out, worst_sum, worst_merged)


def test_splitdot_team_and_lds() raises:
    assert_equal(ATTN_SPLITDOT_FOLD, 8)
    assert_equal(attn_splitdot_team(8), 4)
    assert_equal(attn_splitdot_team(16), 4)
    assert_equal(attn_splitdot_team(32), 4)
    assert_equal(attn_splitdot_team(64), 2)
    # Hand-computed at tile 32: the grouped 8,784
    # floats plus 16*32*4 dot partials plus 16*8 fold
    # partials = 10,960 floats = 43,840 B.
    assert_equal(attention_gqa_splitdot_lds_bytes(32), 43840)
    # Tile 64: grouped 16,432 floats plus 16*64*2 plus
    # 16*8 = 18,624 floats... priced exactly: the
    # helper's own arithmetic, cross-checked against
    # the grouped base plus the two scratch terms.
    assert_equal(
        attention_gqa_splitdot_lds_bytes(64),
        attention_gqa_lds_bytes(64) + (16 * 64 * 2 + 16 * 8) * 4,
    )
    assert_equal(attention_gqa_splitdot_lds_bytes(64), 62272)
    # Every compiled tile stays inside the device's
    # 64 KiB shared-memory limit per block, and the
    # restructure always costs more LDS than the
    # grouped kernel it restructures.
    for tile in [8, 16, 32, 64]:
        assert_true(attention_gqa_splitdot_lds_bytes(tile) <= 65536)
        assert_true(
            attention_gqa_splitdot_lds_bytes(tile)
            > attention_gqa_lds_bytes(tile)
        )


def test_splitdot_check_refusals() raises:
    # Every compiled tile passes.
    for tile in [8, 16, 32, 64]:
        gpu_layer_check_attention_gqa_splitdot(tile)
    # An uncompiled tile refuses by name before any
    # launch (the tile validator inside the check; the
    # check's own LDS branch guards any future tile
    # whose scratch would overflow the limit, a branch
    # no compiled tile can reach today because the
    # team shape is sized to fit all four).
    var refused = False
    try:
        gpu_layer_check_attention_gqa_splitdot(128)
    except e:
        refused = String(e).find("attention_tiled_bad_tile") != -1
    assert_true(refused, "tile 128 must refuse by name")


def test_splitdot_cpu_twin_refuses_bad_geometry() raises:
    # Cycle-1 fix T27: the split-dot CPU twin runs the
    # device route's geometry gate too - a non-dividing
    # head count refuses by name.
    var q = _make(4 * 64, 1)
    var keys = _make(3 * 64, 2)
    var values = _make(3 * 64, 3)
    var refused = String("")
    try:
        _ = attention_batch_gqa_splitdot_partials_cpu(
            q.copy(), keys.copy(), values.copy(), 1, 4, 3, 64, 1, 32
        )
    except e:
        refused = String(e)
    assert_true(
        refused.find("gpu_layer_attention_gqa_unsupported") != -1,
        "splitdot twin must refuse non-dividing kv_heads by name, got: "
        + refused,
    )


def test_splitdot_drift_measured() raises:
    # Geometries mirror the Wave 5 proof set, plus the
    # production shape at the two bench depths' split
    # counts (span 512: 1 split at 512 stored, 2 at
    # 1,022) on a reduced batch.
    var cases = List[Tuple[Int, Int, Int, Int, Int, Int, Int]]()
    cases.append((3, 4, 2, 8, 5, 2, 8))
    cases.append((3, 4, 1, 4, 1, 4, 8))
    cases.append((2, 2, 2, 8, 9, 3, 16))
    cases.append((2, 8, 2, 16, 40, 2, 32))
    cases.append((2, 32, 2, 128, 37, 2, 32))
    # Production geometry at depth, kept shallow
    # enough for a host suite: the deep-depth drift is
    # the device proof's and the card window's measure
    # (the fingerprint), not this file's.
    cases.append((1, 32, 2, 128, 128, 1, 32))
    cases.append((1, 32, 2, 128, 200, 2, 32))
    var worst_out_all = Float64(0.0)
    var worst_sum_all = Float64(0.0)
    var worst_merged_all = Float64(0.0)
    for ci in range(len(cases)):
        var c = cases[ci]
        var d = _measure_drift(c[0], c[1], c[2], c[3], c[4], c[5], c[6])
        if d[0] > worst_out_all:
            worst_out_all = d[0]
        if d[1] > worst_sum_all:
            worst_sum_all = d[1]
        if d[2] > worst_merged_all:
            worst_merged_all = d[2]
        assert_true(
            d[0] <= PARTIAL_CEILING,
            "splitdot partial OUT drift over ceiling: case="
            + String(ci)
            + " drift="
            + String(d[0]),
        )
        assert_true(
            d[1] <= PARTIAL_CEILING,
            "splitdot partial SUM drift over ceiling: case="
            + String(ci)
            + " drift="
            + String(d[1]),
        )
        assert_true(
            d[2] <= MERGED_CEILING,
            "splitdot merged drift over ceiling: case="
            + String(ci)
            + " drift="
            + String(d[2]),
        )
    _ = log_debug(
        "attention_splitdot",
        "drift sweep worst out="
        + String(worst_out_all)
        + " sum="
        + String(worst_sum_all)
        + " merged="
        + String(worst_merged_all),
    )


def test_splitdot_drift_is_real_on_production_geometry() raises:
    # The regrouping must actually move bits on the
    # production geometry: a split-dot mirror that
    # reproduced the grouped partials exactly would
    # prove the team combine never engaged.
    var d = _measure_drift(2, 32, 2, 128, 37, 2, 32)
    assert_true(
        d[0] > 0.0 or d[1] > 0.0,
        "splitdot regrouping moved no partial on the"
        " production geometry: out="
        + String(d[0])
        + " sum="
        + String(d[1]),
    )
    _ = log_debug(
        "attention_splitdot",
        "production geometry drift out="
        + String(d[0])
        + " sum="
        + String(d[1])
        + " merged="
        + String(d[2]),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
