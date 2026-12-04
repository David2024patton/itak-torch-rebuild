# server_proof_attention_splitdot_stage.mojo -
# server-card stage-price driver for Beat-It Wave 12:
# the batched attention stage (partials launch + merge
# launch) at batch 1, priced per arm at three stored
# depths.
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_attention_splitdot_stage.mojo
#
# The honest kernel-level A/B for the restructure: the
# two partials launches (_launch_batch_tiled_gqa vs
# _launch_batch_tiled_gqa_splitdot) plus the shared
# merge launch, over identical device buffers at
# Glimmer geometry (32 Q heads, 2 KV heads, head_dim
# 128, tile 32, split span 512), batch 1, stored 18 /
# 512 / 2,048. This is exactly the stage
# _attention_batch_tiled_buf launches for a one-row
# batch; the wrapper's cache gather is route
# independent and not priced here (named, not hidden).
# Each rep is enqueue + synchronize, timed singly;
# the printed price is the median of 15 reps after 3
# warmups. The merged outputs are also compared per
# depth (drift under the merged ceiling, partial max
# exact), so a fast-but-wrong arm cannot price itself.
#
# The decode whole-step effect is NOT claimed from
# this driver: the route is prefill-only, and the
# filing states the at-depth decode effect as 52x
# this stage delta, named as arithmetic.

from std.math import sqrt
from std.sys import exit
from std.time import perf_counter_ns

from attention.attention import ATTN_THREADS, attn_split_count
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from model.gpu_layer_batch import attention_batch_merge_kernel
from model.gpu_layer_batch.attn_gqa import _launch_batch_tiled_gqa
from model.gpu_layer_batch.attn_splitdot import _launch_batch_tiled_gqa_splitdot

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


def _median(mut xs: List[Int]) -> Int:
    # Insertion sort, then the middle element.
    for i in range(1, len(xs)):
        var j = i
        while j > 0 and xs[j - 1] > xs[j]:
            var t = xs[j - 1]
            xs[j - 1] = xs[j]
            xs[j] = t
            j -= 1
    return xs[len(xs) // 2]


def _depth(mut rt: GpuRuntime, stored: Int) raises -> Bool:
    comptime Q_HEADS = 32
    comptime KV_HEADS = 2
    comptime HEAD_DIM = 128
    comptime TILE = 32
    comptime SPAN = 512
    var q_width = Q_HEADS * HEAD_DIM
    var kv_width = KV_HEADS * HEAD_DIM
    var splits = attn_split_count(stored, SPAN, 8)
    var scale = Float32(1.0) / sqrt(Float32(HEAD_DIM))
    var q_dev = upload_f32(rt, _make(q_width, 11))
    var k_dev = upload_f32(rt, _make(stored * kv_width, 13))
    var v_dev = upload_f32(rt, _make(stored * kv_width, 17))

    var medians = List[Int]()
    var outs = List[List[Float32]]()
    var p_maxes = List[List[Float32]]()
    for arm in range(2):
        var p_out = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * Q_HEADS * HEAD_DIM
        )
        var p_max = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * Q_HEADS
        )
        var p_sum = rt.ctx.enqueue_create_buffer[DType.float32](
            splits * Q_HEADS
        )
        var y_dev = create_zero_f32(rt, q_width)
        var times = List[Int]()
        for rep in range(18):
            var t0 = perf_counter_ns()
            if arm == 0:
                _launch_batch_tiled_gqa(
                    rt,
                    TILE,
                    q_dev,
                    k_dev,
                    v_dev,
                    p_out,
                    p_max,
                    p_sum,
                    stored,
                    KV_HEADS,
                    Q_HEADS,
                    HEAD_DIM,
                    scale,
                    splits,
                    1,
                )
            else:
                _launch_batch_tiled_gqa_splitdot(
                    rt,
                    TILE,
                    q_dev,
                    k_dev,
                    v_dev,
                    p_out,
                    p_max,
                    p_sum,
                    stored,
                    KV_HEADS,
                    Q_HEADS,
                    HEAD_DIM,
                    scale,
                    splits,
                    1,
                )
            rt.ctx.enqueue_function[attention_batch_merge_kernel](
                p_out,
                p_max,
                p_sum,
                y_dev,
                Int32(Q_HEADS),
                Int32(HEAD_DIM),
                Int32(splits),
                grid_dim=Q_HEADS,
                block_dim=ATTN_THREADS,
            )
            rt.ctx.synchronize()
            if rep >= 3:
                times.append(Int(perf_counter_ns() - t0))
        medians.append(_median(times))
        outs.append(download_f32(rt, y_dev, q_width))
        p_maxes.append(download_f32(rt, p_max, splits * Q_HEADS))

    var max_exact = True
    for i in range(splits * Q_HEADS):
        if p_maxes[0][i] != p_maxes[1][i]:
            max_exact = False
    var worst_merged = Float64(0.0)
    for i in range(q_width):
        var d = _abs(Float64(outs[0][i]) - Float64(outs[1][i]))
        if d > worst_merged:
            worst_merged = d
    print(
        "ATTN_SPLITDOT_STAGE stored="
        + String(stored)
        + " splits="
        + String(splits)
        + " gqa_us="
        + String(Float64(medians[0]) / 1000.0)
        + " splitdot_us="
        + String(Float64(medians[1]) / 1000.0)
        + " merged_drift="
        + String(worst_merged)
        + " max_exact="
        + String(1 if max_exact else 0)
    )
    return max_exact and worst_merged <= MERGED_CEILING


def main() raises:
    var rt = GpuRuntime.create(1 << 30)
    var ok = True
    for stored in [18, 512, 2048]:
        if not _depth(rt, stored):
            ok = False
    if not ok:
        print("ATTN_SPLITDOT_STAGE FAIL")
        exit(1)
    print("ATTN_SPLITDOT_STAGE PASS")
