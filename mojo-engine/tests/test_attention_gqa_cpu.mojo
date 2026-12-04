# test_attention_gqa_cpu.mojo - Beat-It Wave 5 proofs for
# the GQA-grouped batched attention mirror in
# model/gpu_layer_batch.mojo.
#
# The grouped kernel's claim is a pure reorganization:
# one block per (batch element, KV head, split) stages
# each K/V tile once and runs every Q head of the group
# against it, where the Wave E kernel's block per
# (element, Q head, split) re-reads the span per head.
# The claim stands or falls on the partials being
# BIT-IDENTICAL, so the bar here is exact equality, not
# a tolerance: the grouped mirror's partials must equal
# attention_split_partials_cpu's per element, element
# for element, across group sizes (1, 2, 4, 16), split
# counts that leave trailing splits empty for the early
# elements, and both compiled tile classes the layer
# launches. The merged rows must then equal
# attention_batch_causal_cpu's exactly.
#
# The launch geometry helpers get the same treatment:
# gqa_block_parts must tile the grid exactly (every
# (element, KV head, split) exactly once, indices
# recomposing), the shared-memory accounting must keep
# the largest compiled tile inside the device limit,
# and the coverage validator must refuse out-of-family
# geometry by name.

from std.testing import TestSuite, assert_true, assert_equal

from attention.attention import (
    attention_merge_partials_cpu,
    attention_split_partials_cpu,
)
from model.gpu_layer_batch import (
    ATTN_GQA_MAX_GROUP,
    attention_batch_causal_cpu,
    attention_batch_gqa_partials_cpu,
    attention_gqa_lds_bytes,
    gqa_block_parts,
    gpu_layer_check_attention_gqa,
)


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _make(n: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101)
    return x^


def _check_partials_exact(
    batch: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    first_stored: Int,
    splits: Int,
    tile: Int,
) raises:
    """One geometry: grouped partials vs the per-head
    partials twin, exact on all three buffers."""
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
    for b in range(batch):
        var stored = first_stored + b
        var q_row = List[Float32](capacity=q_width)
        q_row.resize(q_width, Float32(0.0))
        for i in range(q_width):
            q_row[i] = q_rows[b * q_width + i]
        var k_sub = List[Float32](capacity=stored * kv_width)
        k_sub.resize(stored * kv_width, Float32(0.0))
        var v_sub = List[Float32](capacity=stored * kv_width)
        v_sub.resize(stored * kv_width, Float32(0.0))
        for i in range(stored * kv_width):
            k_sub[i] = keys[i]
            v_sub[i] = values[i]
        var parts = attention_split_partials_cpu(
            q_row,
            k_sub,
            v_sub,
            stored,
            q_heads,
            kv_heads,
            head_dim,
            splits,
            tile,
        )
        for s in range(splits):
            for h in range(q_heads):
                var g_slot = (b * splits + s) * q_heads + h
                var e_slot = s * q_heads + h
                assert_equal(grouped[1][g_slot], parts[1][e_slot])
                assert_equal(grouped[2][g_slot], parts[2][e_slot])
                for d in range(head_dim):
                    assert_equal(
                        grouped[0][g_slot * head_dim + d],
                        parts[0][e_slot * head_dim + d],
                    )
        # The merged grouped partials equal the causal
        # twin's merged rows exactly.
        var g_out = List[Float32](
            capacity=splits * q_heads * head_dim
        )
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
        var merged = attention_merge_partials_cpu(
            g_out, g_max, g_sum, splits, q_heads, head_dim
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
        for i in range(q_width):
            assert_equal(merged[i], causal[b * q_width + i])


def test_gqa_partials_bad_splits_refuse_by_name() raises:
    # Cycle-2 fix G343: splits <= 0 refuses
    # attention_split_bad_splits instead of silently
    # yielding empty partial buffers.
    var q_rows = _make(1 * 4 * 4, 3)
    var keys = _make(2 * 2 * 4, 5)
    var values = _make(2 * 2 * 4, 7)
    for bad in [0, -3]:
        var refused = False
        try:
            _ = attention_batch_gqa_partials_cpu(
                q_rows, keys, values, 2, 4, 2, 4, bad, 4
            )
        except e:
            refused = String(e).find("attention_split_bad_splits") != -1
        assert_true(refused, "splits <= 0 must refuse by name")


def test_gqa_partials_bit_identical() raises:
    # Group 2, two splits, small tile.
    _check_partials_exact(3, 4, 2, 8, 5, 2, 8)
    # Group 4 over a single KV head, splits outrunning
    # the early elements' stored counts (empty splits).
    _check_partials_exact(3, 4, 1, 4, 1, 4, 8)
    # Group 1 (no grouping redundancy to remove; the
    # reorganization must still be exact).
    _check_partials_exact(2, 2, 2, 8, 9, 3, 16)
    # The production tile at a mid stored count.
    _check_partials_exact(2, 8, 2, 16, 40, 2, 32)
    # Glimmer's own geometry: 32 Q heads, 2 KV heads,
    # head_dim 128, the default tile.
    _check_partials_exact(2, 32, 2, 128, 37, 2, 32)


def test_gqa_block_parts_grid() raises:
    for cfg in [(1, 2), (2, 2), (8, 2), (3, 1), (4, 4)]:
        var splits = cfg[0]
        var kv_heads = cfg[1]
        var batch = 5
        var grid = batch * kv_heads * splits
        var seen = List[Int](capacity=grid)
        seen.resize(grid, 0)
        for idx in range(grid):
            var parts = gqa_block_parts(idx, splits, kv_heads)
            var b = parts[0]
            var kvh = parts[1]
            var split = parts[2]
            assert_true(0 <= b and b < batch)
            assert_true(0 <= kvh and kvh < kv_heads)
            assert_true(0 <= split and split < splits)
            var back = (b * kv_heads + kvh) * splits + split
            assert_equal(back, idx)
            seen[idx] += 1
        for i in range(grid):
            assert_equal(seen[i], 1)


def test_gqa_lds_budget() raises:
    assert_equal(ATTN_GQA_MAX_GROUP, 16)
    # Hand-computed at tile 32: (32*128 + 2*16*128 +
    # 16*32 + 5*16) floats = 8,784 floats = 35,136 B.
    assert_equal(attention_gqa_lds_bytes(32), 35136)
    assert_true(attention_gqa_lds_bytes(8) < attention_gqa_lds_bytes(16))
    assert_true(attention_gqa_lds_bytes(16) < attention_gqa_lds_bytes(32))
    assert_true(attention_gqa_lds_bytes(32) < attention_gqa_lds_bytes(64))
    # The largest compiled tile stays inside the
    # device's 64 KiB shared-memory limit per block.
    assert_true(attention_gqa_lds_bytes(64) <= 65536)


def test_gqa_check_refusals() raises:
    # In-family geometry passes.
    gpu_layer_check_attention_gqa(32, 2, 128)
    gpu_layer_check_attention_gqa(4, 4, 128)
    gpu_layer_check_attention_gqa(16, 1, 64)
    for bad in [(512, 2, 128), (32, 2, 256), (30, 4, 128), (32, 0, 128)]:
        var refused = False
        try:
            gpu_layer_check_attention_gqa(bad[0], bad[1], bad[2])
        except e:
            refused = String(e).find("gpu_layer_attention_gqa_unsupported") != -1
        assert_true(
            refused,
            "geometry must refuse by name: "
            + String(bad[0])
            + "/"
            + String(bad[1])
            + "/"
            + String(bad[2]),
        )


def test_gqa_cpu_twin_refuses_bad_geometry() raises:
    # Cycle-1 fix T27: the CPU twin runs the device
    # route's geometry gate - a non-dividing head count
    # refuses gpu_layer_attention_gqa_unsupported instead
    # of silently flooring the group, and kv_heads = 0
    # refuses by name (the width check) instead of
    # trapping in the group division.
    var q = _make(4 * 64, 1)
    var keys3 = _make(3 * 64, 2)
    var values3 = _make(3 * 64, 3)
    var refused = String("")
    try:
        _ = attention_batch_gqa_partials_cpu(
            q.copy(), keys3.copy(), values3.copy(), 1, 4, 3, 64, 1, 32
        )
    except e:
        refused = String(e)
    assert_true(
        refused.find("gpu_layer_attention_gqa_unsupported") != -1,
        "twin must refuse non-dividing kv_heads by name, got: " + refused,
    )
    refused = ""
    var keys0 = List[Float32]()
    var values0 = List[Float32]()
    try:
        _ = attention_batch_gqa_partials_cpu(
            q.copy(), keys0.copy(), values0.copy(), 1, 4, 0, 64, 1, 32
        )
    except e:
        refused = String(e)
    assert_true(
        refused.find("gpu_layer_bad_shape") != -1
        or refused.find("gpu_layer_attention_gqa_unsupported") != -1,
        "twin must refuse kv_heads 0 by name, got: " + refused,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
