# server_proof_attention_splitdot.mojo - server-card
# proof driver for Beat-It Wave 12's split-dot batched
# attention kernel (the wave's device proof; the
# route landed 2026-12-02 under the gate's second
# named exception).
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_attention_splitdot.mojo
#
# What it proves, in one run (all numbers printed, exits
# nonzero on any miss): the split-dot launch
# (_launch_batch_tiled_gqa_splitdot) against the grouped
# launch (_launch_batch_tiled_gqa) over the same device
# buffers, on four fixtures: Glimmer's own geometry
# (32 Q heads, 2 KV heads, head_dim 128, tile 32), a
# splits-engaged shape (stored past the split span), a
# small-tile shape, and a tile-64 shape (the (64, 2)
# team instantiation).
#
# The claim is MEASURED DRIFT, not bit-identity (the
# opposite of Wave 5's proof, by design): the split-dot
# kernel regroups summation inside the partials, so
# - leg A: the partial MAX buffers must be BIT-EXACT
#   against the grouped launch (a max is fold-order-
#   free; a moved max is a bug), while the partial OUT
#   and SUM buffers drift by rounding only (reported,
#   asserted under the partial ceiling, and asserted
#   NONZERO on the Glimmer fixture so the regrouping
#   is proven engaged on device);
# - leg B: the merged outputs drift by rounding only
#   (reported, asserted under the merged ceiling);
# - leg C: the split-dot merged output meets the
#   attention family's bar against the CPU causal twin
#   (cosine >= 0.999999999, rel <= 1e-5), pinning the
#   new kernel to the proven reference; the grouped
#   arm is checked at the same bar to re-pin the
#   fixture itself.
#
# The device buffers carry PRE-ROTATED Q/K (the
# kernels' contract), here simply the deterministic
# fixture values: both kernels consume the same
# buffers, so the comparison needs no rotation story.
# On a GPU-less host GpuRuntime creation fails loudly;
# that is a host fact, not a pass.

from std.math import sqrt
from std.sys import exit

from attention.attention import ATTN_THREADS, attn_split_count
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from model.gpu_layer_batch import (
    attention_batch_causal_cpu,
    attention_batch_merge_kernel,
)
from model.gpu_layer_batch.attn_gqa import _launch_batch_tiled_gqa
from model.gpu_layer_batch.attn_splitdot import _launch_batch_tiled_gqa_splitdot

# Measurement ceilings (see header): the partial
# buffers are unnormalized sums over up to a tile of
# O(1) terms per stage; the merged rows are normalized
# outputs. Both carry wide headroom over the host
# mirror's measured drift (partial SUM 9.54e-07,
# merged 3.58e-07) and exist to catch a runaway.
comptime PARTIAL_CEILING = Float64(1.0e-3)
comptime MERGED_CEILING = Float64(1.0e-5)


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _make(n: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101)
    return x^


def _abs(x: Float64) -> Float64:
    return -x if x < 0 else x


def _fixture(
    mut rt: GpuRuntime,
    name: String,
    batch: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    first_stored: Int,
    tile: Int,
    split_span: Int,
    expect_drift: Bool,
) raises -> Bool:
    var q_width = q_heads * head_dim
    var kv_width = kv_heads * head_dim
    var total_stored = first_stored + batch - 1
    var splits = attn_split_count(total_stored, split_span, 8)
    var q_rows = _make(batch * q_width, 11)
    var keys = _make(total_stored * kv_width, 13)
    var values = _make(total_stored * kv_width, 17)
    var scale = Float32(1.0) / sqrt(Float32(head_dim))

    var q_dev = upload_f32(rt, q_rows)
    var k_dev = upload_f32(rt, keys)
    var v_dev = upload_f32(rt, values)

    var partials = List[List[Float32]]()
    var outs = List[List[Float32]]()
    for arm in range(2):
        var p_out = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * batch * q_heads * head_dim
        )
        var p_max = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * batch * q_heads
        )
        var p_sum = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * batch * q_heads
        )
        var y_dev = create_zero_f32(rt, batch * q_width)
        if arm == 0:
            _launch_batch_tiled_gqa(
                rt,
                tile,
                q_dev,
                k_dev,
                v_dev,
                p_out,
                p_max,
                p_sum,
                first_stored,
                kv_heads,
                q_heads,
                head_dim,
                scale,
                splits,
                batch,
            )
        else:
            _launch_batch_tiled_gqa_splitdot(
                rt,
                tile,
                q_dev,
                k_dev,
                v_dev,
                p_out,
                p_max,
                p_sum,
                first_stored,
                kv_heads,
                q_heads,
                head_dim,
                scale,
                splits,
                batch,
            )
        rt.ctx.enqueue_function[attention_batch_merge_kernel](
            p_out,
            p_max,
            p_sum,
            y_dev,
            Int32(q_heads),
            Int32(head_dim),
            Int32(splits),
            grid_dim=batch * q_heads,
            block_dim=ATTN_THREADS,
        )
        partials.append(
            download_f32(rt, p_out, splits * batch * q_heads * head_dim)
        )
        partials.append(download_f32(rt, p_max, splits * batch * q_heads))
        partials.append(download_f32(rt, p_sum, splits * batch * q_heads))
        outs.append(download_f32(rt, y_dev, batch * q_width))

    # Leg A: partials drift. partials[] layout per arm:
    # [out, max, sum] at arm*3 + {0,1,2}.
    var max_exact = True
    for i in range(splits * batch * q_heads):
        if partials[1][i] != partials[4][i]:
            max_exact = False
    var worst_p_out = Float64(0.0)
    for i in range(splits * batch * q_heads * head_dim):
        var d = _abs(Float64(partials[0][i]) - Float64(partials[3][i]))
        if d > worst_p_out:
            worst_p_out = d
    var worst_p_sum = Float64(0.0)
    for i in range(splits * batch * q_heads):
        var d = _abs(Float64(partials[2][i]) - Float64(partials[5][i]))
        if d > worst_p_sum:
            worst_p_sum = d

    # Leg B: merged drift.
    var worst_merged = Float64(0.0)
    for i in range(batch * q_width):
        var d = _abs(Float64(outs[0][i]) - Float64(outs[1][i]))
        if d > worst_merged:
            worst_merged = d

    # Leg C: both arms against the CPU causal twin at
    # the family bar.
    var expected = attention_batch_causal_cpu(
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
    var bars = List[Bool]()
    for arm in range(2):
        var dot = Float64(0.0)
        var na = Float64(0.0)
        var nb = Float64(0.0)
        var max_diff = Float64(0.0)
        var max_ref = Float64(0.0)
        for i in range(batch * q_width):
            var a = Float64(outs[arm][i])
            var b = Float64(expected[i])
            dot += a * b
            na += a * a
            nb += b * b
            var d = _abs(a - b)
            if d > max_diff:
                max_diff = d
            var ab = _abs(b)
            if ab > max_ref:
                max_ref = ab
        var cosine = dot / (sqrt(na) * sqrt(nb))
        var rel = max_diff / max_ref
        bars.append(cosine >= 0.999999999 and rel <= 1e-5)
        print(
            "ATTN_SPLITDOT_PROOF fixture="
            + name
            + " arm="
            + String(arm)
            + " cosine="
            + String(cosine)
            + " rel="
            + String(rel)
            + " at_bar="
            + String(1 if bars[arm] else 0)
        )
    var drift_ok = worst_p_out <= PARTIAL_CEILING and (
        worst_p_sum <= PARTIAL_CEILING
    )
    var engaged = (worst_p_out > 0.0 or worst_p_sum > 0.0) if expect_drift else True
    print(
        "ATTN_SPLITDOT_PROOF fixture="
        + name
        + " splits="
        + String(splits)
        + " max_exact="
        + String(1 if max_exact else 0)
        + " p_out_drift="
        + String(worst_p_out)
        + " p_sum_drift="
        + String(worst_p_sum)
        + " merged_drift="
        + String(worst_merged)
        + " drift_ok="
        + String(1 if drift_ok else 0)
        + " engaged="
        + String(1 if engaged else 0)
    )
    return (
        max_exact
        and drift_ok
        and engaged
        and worst_merged <= MERGED_CEILING
        and bars[0]
        and bars[1]
    )


def main() raises:
    var rt = GpuRuntime.create(1 << 30)
    var ok = True
    # Glimmer's own geometry at the production tile.
    if not _fixture(rt, "glimmer", 4, 32, 2, 128, 61, 32, 512, True):
        ok = False
    # Splits engaged: stored past the 512 split span.
    if not _fixture(rt, "splits", 3, 8, 2, 32, 1021, 32, 512, True):
        ok = False
    # Small tile, three splits, group 2.
    if not _fixture(rt, "small", 5, 4, 2, 16, 37, 8, 16, True):
        ok = False
    # Tile 64: the (64, 2) team instantiation.
    if not _fixture(rt, "tile64", 2, 8, 2, 32, 100, 64, 512, True):
        ok = False
    if not ok:
        print("ATTN_SPLITDOT_PROOF FAIL")
        exit(1)
    print("ATTN_SPLITDOT_PROOF PASS")
