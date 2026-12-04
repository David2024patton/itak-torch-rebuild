# server_proof_attention_gqa.mojo - server-card proof
# driver for Beat-It Wave 5's GQA-grouped batched tiled
# attention kernel.
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_attention_gqa.mojo
#
# What it proves, in one run (all numbers printed, exits
# nonzero on any miss): the grouped launch
# (_launch_batch_tiled_gqa: one block per (batch
# element, KV head, split), each K/V tile staged once
# for the whole Q-head group) produces merged outputs
# BIT-IDENTICAL to the Wave E per-head launch
# (_launch_batch_tiled: one block per (element, Q head,
# split)) over the same device buffers, on three
# fixtures: Glimmer's own geometry (32 Q heads, 2 KV
# heads, head_dim 128, tile 32), a splits-engaged shape
# (stored past the split span), and a small-tile shape.
# Bit-identity is the wave's correctness claim: the
# grouped kernel preserves the per-head float path
# operation for operation, so any divergence is a bug,
# not rounding. As a second leg, the per-head launch's
# merged output is checked against the CPU causal twin
# (attention_batch_causal_cpu) at the attention family's
# bar (cosine >= 0.999999999, rel <= 1e-5), pinning the
# fixture itself to the proven reference.
#
# The device buffers carry PRE-ROTATED Q/K (the kernels'
# contract), here simply the deterministic fixture
# values: both kernels consume the same buffers, so the
# comparison needs no rotation story. On a GPU-less
# host GpuRuntime creation fails loudly; that is a host
# fact, not a pass.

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
from model.gpu_layer_batch.attn_wave_e import _launch_batch_tiled


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _make(n: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101)
    return x^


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
            _launch_batch_tiled(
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
        outs.append(download_f32(rt, y_dev, batch * q_width))

    # Leg 1: bit-identity between the two launches.
    var exact = True
    for i in range(batch * q_width):
        if outs[0][i] != outs[1][i]:
            exact = False

    # Leg 2: the per-head launch against the CPU twin.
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
    var dot = Float64(0.0)
    var na = Float64(0.0)
    var nb = Float64(0.0)
    var max_diff = Float64(0.0)
    var max_ref = Float64(0.0)
    for i in range(batch * q_width):
        var a = Float64(outs[0][i])
        var b = Float64(expected[i])
        dot += a * b
        na += a * a
        nb += b * b
        var d = a - b
        if d < 0:
            d = -d
        if d > max_diff:
            max_diff = d
        var ab = b
        if ab < 0:
            ab = -ab
        if ab > max_ref:
            max_ref = ab
    var cosine = dot / (sqrt(na) * sqrt(nb))
    var rel = max_diff / max_ref
    var at_bar = cosine >= 0.999999999 and rel <= 1e-5
    print(
        "ATTN_GQA_PROOF fixture="
        + name
        + " splits="
        + String(splits)
        + " exact="
        + String(1 if exact else 0)
        + " cosine="
        + String(cosine)
        + " rel="
        + String(rel)
        + " at_bar="
        + String(1 if at_bar else 0)
    )
    return exact and at_bar


def main() raises:
    var rt = GpuRuntime.create(1 << 30)
    var ok = True
    # Glimmer's own geometry at the production tile.
    if not _fixture(rt, "glimmer", 4, 32, 2, 128, 61, 32, 512):
        ok = False
    # Splits engaged: stored past the 512 split span.
    if not _fixture(rt, "splits", 3, 8, 2, 32, 1021, 32, 512):
        ok = False
    # Small tile, three splits, group 2.
    if not _fixture(rt, "small", 5, 4, 2, 16, 37, 8, 16):
        ok = False
    if not ok:
        print("ATTN_GQA_PROOF FAIL")
        exit(1)
    print("ATTN_GQA_PROOF PASS")
