# server_proof_decode_price9.mojo - Beat-It Wave 9 decode
# pricing harness. NOT a TestSuite file: run explicitly on
# a GPU host with
#   mojo run -I src tests/server_proof_decode_price9.mojo
#
# Prices ONE full plain decode step at the promoted
# defaults (the resolved EffectiveFlags, exactly the
# runner's construction, timing13's _build verbatim in
# shape):
#
# Phase WALL: the production resident loop (step_device,
# logits_device, host greedy_argmax timed apart) after
# warmup steps; medians over the measured steps and the
# implied tok/s. This is the total the stage table must
# reconcile against.
#
# Phase OPS: per-stage costs on the production entry
# points the step itself calls (gpu_layer's own helpers,
# at the model's resolved flags). Two timing shapes:
#   amortized: R back-to-back enqueues between two
#     syncs, divided by R (the GPU-side stage cost, the
#     number the reconciliation sum uses);
#   single: enqueue + synchronize per rep (what a lone
#     launch costs the queue; the gap to the amortized
#     figure is launch/sync overhead).
# Stages, per layer kind (layer 0 sliding, layer 3
# global): input norm, Q/K/V projections (and the fused
# QKV launch priced alongside), Q/K norms, rope
# (sliding only; global layers are NoPE), KV append,
# resident attention (priced at stored 18 / 512 /
# 2,048 on a scratch cache), attention gate, out
# projection, post norm, residual adds, FFN norm,
# gate/up projections (separate and fused), SwiGLU,
# down projection, whole-layer step as the cross-check.
# Plus the step's frame: embedding dequant + embedding
# norm, the head chain whole and in parts (final norm,
# head GEMV, final logit), the two downloads (hidden
# row, logits row), an upload, a bare synchronize, and
# the host argmax over the logits row.
#
# Every GEMV stage also prints its weight bytes and the
# achieved bandwidth at the amortized cost, against the
# card's ~960 GB/s wire.
#
# Prints DECODE_PRICE lines only. Correctness of the ops
# timed here is gated by the existing proofs (golden
# gate, layer proofs), not re-proven in this harness.

from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from config import EngineConfig
from dispatch.table import EffectiveFlags, dispatched_flags
from generate.sampler import greedy_argmax
from gpu.context import download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from model.gpu_layer import (
    GATE_THREADS,
    attention_device_resident_cfg,
    gpu_layer_step_buf,
    gpu_logits_buf,
)
from model.gpu_layer.fusions import (
    _proj_gate_up_buf,
    _proj_qkv_buf,
)
from model.gpu_layer.hostchain import _norm_buffer
from model.gpu_layer.resident import (
    _attn_gate_buf,
    _proj_layer_buf,
    _proj_output_buf,
    _residual_add_buf,
    _rms_norm_buf,
    _rope_buf,
    _swiglu_buf,
)
from model.gpu_layer.step import _ffn_width
from model.gpu_model import GpuGlimmerModel
from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    LAYER_SUFFIX_COUNT,
    GlimmerModel,
)
from ops.final_logit import final_logit_kernel
from ops.gpu_embedding import gpu_embed_token_device
from ops.rms_norm import RMS_THREADS, rms_norm_kernel

comptime PROOF_CONTEXT_LEN = 4096


def _build(
    config: EngineConfig, eff: EffectiveFlags, path: String
) raises -> GpuGlimmerModel:
    """timing13's _build verbatim in shape: the runner's
    construction with the resolved EffectiveFlags."""
    return GpuGlimmerModel(
        GlimmerModel.open(path)^,
        PROOF_CONTEXT_LEN,
        config.model.gpu_budget_bytes,
        config.attention.tile_positions,
        config.attention.max_splits,
        config.attention.split_span_positions,
        config.prefill.gemm_min_batch,
        config.prefill.gemm_tiled_min_batch,
        config.prefill.batch_min_tokens,
        eff.gemv_wave32,
        eff.fuse_gate_up,
        eff.fuse_qkv,
        eff.fuse_qkv_mixed_v,
        eff.gemv_vdr,
        eff.prefill_wmma,
        eff.prefill_wmma_wide,
        eff.prefill_dequant_f16,
        eff.prefill_dequant_f16_big,
        eff.prefill_dequant_f16_fast,
        eff.prefill_dequant_f16_dbuf,
        eff.prefill_attn_gqa,
        eff.prefill_resident,
        eff.prefill_kv_append_batch,
        eff.prefill_dequant_f16_arena,
        eff.verify_resident,
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
        eff.cache_dtype,
        eff.prefill_attn_upstream_bf16,
    )


def _median(mut values: List[Int]) -> Int:
    for i in range(1, len(values)):
        var j = i
        while j > 0 and values[j - 1] > values[j]:
            var tmp = values[j - 1]
            values[j - 1] = values[j]
            values[j] = tmp
            j -= 1
    return values[len(values) // 2]


def _pattern(n: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    for i in range(n):
        out[i] = Float32(((i * 7 + seed * 13) % 13) - 6) * Float32(0.01)
    return out^


def _slot_bytes(rows: Int, cols: Int, type_id: Int) -> Int:
    """The GGUF byte size of one slot at its type (the
    loader's own block accounting: Q4_K 144 B, Q5_K
    176 B, Q6_K 210 B per 256 elements)."""
    if type_id == DT_Q4_K:
        return (cols // 256) * 144 * rows
    if type_id == DT_Q5_K:
        return (cols // 256) * 176 * rows
    if type_id == DT_Q6_K:
        return (cols // 256) * 210 * rows
    if type_id == DT_F16:
        return rows * cols * 2
    return rows * cols * 4


def _gbps(bytes: Int, us: Int) -> Float64:
    if us <= 0:
        return Float64(0.0)
    return Float64(bytes) / (Float64(us) / 1000.0) / 1000000.0


def _report(name: String, us: Int):
    print("DECODE_PRICE " + name + " us=" + String(us))


def _report_gemv(name: String, us: Int, bytes: Int):
    print(
        "DECODE_PRICE "
        + name
        + " us="
        + String(us)
        + " bytes="
        + String(bytes)
        + " gbps="
        + String(_gbps(bytes, us))
    )


# ---------- per-stage pricers. Each owns its timing loop
# (amortized: R enqueues between two syncs, divided by R;
# warmup reps discarded).


def _price_embed_token(mut model: GpuGlimmerModel, hidden: Int) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var e = gpu_embed_token_device(model.rt, model.weights, 1000)
            model.rt.release_f32(e^, hidden)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_embed_norm(
    mut model: GpuGlimmerModel,
    x_h: DeviceBuffer[DType.float32],
    hidden: Int,
    eps: Float32,
) raises -> Tuple[Int, Int]:
    var ones = upload_f32(model.rt, _pattern(hidden, 0))
    # step_device norms against the resident ones row; a
    # ones row of the same values is the same launch.
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = model.rt.acquire_f32(hidden)
            model.rt.ctx.enqueue_function[rms_norm_kernel](
                x_h,
                ones,
                y,
                Int32(hidden),
                eps,
                grid_dim=1,
                block_dim=RMS_THREADS,
            )
            model.rt.release_f32(y^, hidden)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    var amortized = _median(times)
    var times1 = List[Int]()
    for rep in range(12):
        var t0 = perf_counter_ns()
        var y = model.rt.acquire_f32(hidden)
        model.rt.ctx.enqueue_function[rms_norm_kernel](
            x_h,
            ones,
            y,
            Int32(hidden),
            eps,
            grid_dim=1,
            block_dim=RMS_THREADS,
        )
        model.rt.ctx.synchronize()
        model.rt.release_f32(y^, hidden)
        if rep >= 3:
            times1.append(Int(perf_counter_ns() - t0) // 1000)
    var single = _median(times1)
    model.rt.release_f32(ones^, hidden)
    return (amortized, single)


def _price_norm_slot(
    mut model: GpuGlimmerModel,
    layer: Int,
    suffix: Int,
    x: DeviceBuffer[DType.float32],
    n: Int,
    row_len: Int,
    eps: Float32,
) raises -> Int:
    var w = _norm_buffer(model.weights, model.cpu, layer, suffix, row_len)
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _rms_norm_buf(model.rt, x, n, w, row_len, eps)
            model.rt.release_f32(y^, n)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_proj(
    mut model: GpuGlimmerModel,
    layer: Int,
    suffix: Int,
    x: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool,
    vdr: Bool,
) raises -> Tuple[Int, Int]:
    var idx = layer * LAYER_SUFFIX_COUNT + suffix
    var srows = model.cpu.layer_weights[idx].rows
    var bytes = _slot_bytes(
        srows,
        model.cpu.layer_weights[idx].cols,
        model.cpu.layer_weights[idx].type_id,
    )
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _proj_layer_buf(
                model.rt,
                model.weights,
                model.cpu,
                layer,
                suffix,
                x,
                x_len,
                wave32,
                vdr,
            )
            model.rt.release_f32(y^, srows)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return (_median(times), bytes)


def _price_qkv_fused(
    mut model: GpuGlimmerModel,
    layer: Int,
    x_h: DeviceBuffer[DType.float32],
    hidden: Int,
    q_w: Int,
    kv_w: Int,
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(5):
            var triple = _proj_qkv_buf(
                model.rt,
                model.weights,
                model.cpu,
                layer,
                x_h,
                hidden,
                model.gemv_wave32,
                model.fuse_qkv_mixed_v,
            )
            var tq = triple.q
            var tk = triple.k
            var tv = triple.v
            model.rt.release_f32(tq^, q_w)
            model.rt.release_f32(tk^, kv_w)
            model.rt.release_f32(tv^, kv_w)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 5000)
    return _median(times)


def _price_rope(
    mut model: GpuGlimmerModel,
    x: DeviceBuffer[DType.float32],
    n: Int,
    vectors: Int,
    head_dim: Int,
    position: Int,
    base: Float32,
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _rope_buf(model.rt, x, n, vectors, head_dim, position, base)
            model.rt.release_f32(y^, n)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_attn_gate(
    mut model: GpuGlimmerModel, x_q: DeviceBuffer[DType.float32], q_w: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _attn_gate_buf(model.rt, x_q, x_q, q_w)
            model.rt.release_f32(y^, q_w)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_swiglu(
    mut model: GpuGlimmerModel, x_ffn: DeviceBuffer[DType.float32], ffn_w: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _swiglu_buf(model.rt, x_ffn, x_ffn, ffn_w)
            model.rt.release_f32(y^, ffn_w)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_residual(
    mut model: GpuGlimmerModel, x_h: DeviceBuffer[DType.float32], hidden: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _residual_add_buf(model.rt, x_h, x_h, hidden)
            model.rt.release_f32(y^, hidden)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_gate_up_fused(
    mut model: GpuGlimmerModel,
    layer: Int,
    x_h: DeviceBuffer[DType.float32],
    hidden: Int,
    ffn_w: Int,
) raises -> Int:
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(5):
            var pair = _proj_gate_up_buf(
                model.rt,
                model.weights,
                model.cpu,
                layer,
                x_h,
                hidden,
                model.gemv_wave32,
            )
            var pg = pair.gate
            var pu = pair.up
            model.rt.release_f32(pg^, ffn_w)
            model.rt.release_f32(pu^, ffn_w)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 5000)
    return _median(times)


def _price_whole_layer(
    mut model: GpuGlimmerModel, layer: Int, hidden: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(12):
        var resid = upload_f32(model.rt, _pattern(hidden, 9))
        var t0 = perf_counter_ns()
        var y = gpu_layer_step_buf(
            model.rt,
            model.weights,
            model.kv,
            model.cpu,
            resid^,
            layer,
            # the model's cache holds 18 stored from the
            # WALL phase; appends must advance in order
            18 + rep,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            model.gemv_wave32,
            model.fuse_gate_up,
            model.fuse_qkv,
            model.fuse_qkv_mixed_v,
            model.gemv_vdr,
        )
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 1000)
        model.rt.release_f32(y^, hidden)
    return _median(times)


def _price_attention(
    mut model: GpuGlimmerModel,
    mut kv: DeviceKvCache,
    x_q: DeviceBuffer[DType.float32],
    layer: Int,
    q_w: Int,
) raises -> Int:
    var cfg = model.cpu.cfg.copy()
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = attention_device_resident_cfg(
                model.rt,
                kv,
                x_q,
                layer,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
            )
            model.rt.release_f32(y^, q_w)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_head_whole(
    mut model: GpuGlimmerModel, hidden: Int, out_rows: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(12):
        var hb = upload_f32(model.rt, _pattern(hidden, 11))
        var t0 = perf_counter_ns()
        var y = gpu_logits_buf(
            model.rt,
            model.weights,
            model.cpu,
            hb^,
            model.gemv_wave32,
            model.gemv_vdr,
        )
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 1000)
        model.rt.release_f32(y^, out_rows)
    return _median(times)


def _price_head_gemv(
    mut model: GpuGlimmerModel,
    x_h: DeviceBuffer[DType.float32],
    hidden: Int,
    wave32: Bool,
    vdr: Bool,
) raises -> Tuple[Int, Int]:
    var orows = model.cpu.output.rows
    var bytes = _slot_bytes(
        orows, model.cpu.output.cols, model.cpu.output.type_id
    )
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _proj_output_buf(
                model.rt, model.weights, model.cpu, x_h, hidden, wave32, vdr
            )
            model.rt.release_f32(y^, orows)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return (_median(times), bytes)


def _price_final_logit(
    mut model: GpuGlimmerModel,
    raw: DeviceBuffer[DType.float32],
    out_rows: Int,
) raises -> Int:
    var cfg = model.cpu.cfg.copy()
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = model.rt.acquire_f32(out_rows)
            var grid = (out_rows + GATE_THREADS - 1) // GATE_THREADS
            model.rt.ctx.enqueue_function[final_logit_kernel](
                raw,
                y,
                Int32(out_rows),
                cfg.logit_scale,
                cfg.logit_softcap,
                grid_dim=grid,
                block_dim=GATE_THREADS,
            )
            model.rt.release_f32(y^, out_rows)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_append_single(
    mut model: GpuGlimmerModel,
    mut kv: DeviceKvCache,
    x_kv: DeviceBuffer[DType.float32],
) raises -> Int:
    var times = List[Int]()
    for rep in range(12):
        var t0 = perf_counter_ns()
        kv.append_device(model.rt, 0, x_kv, x_kv, 2048 + rep)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 1000)
    return _median(times)


def _price_head_norm(
    mut model: GpuGlimmerModel,
    x_h: DeviceBuffer[DType.float32],
    hidden: Int,
    eps: Float32,
) raises -> Int:
    var w = model.weights.output_norm()
    var times = List[Int]()
    for rep in range(13):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _rms_norm_buf(model.rt, x_h, hidden, w.buffer, hidden, eps)
            model.rt.release_f32(y^, hidden)
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_download(
    mut model: GpuGlimmerModel, buf: DeviceBuffer[DType.float32], n: Int
) raises -> Int:
    var times = List[Int]()
    for rep in range(12):
        var t0 = perf_counter_ns()
        var row = download_f32(model.rt, buf, n)
        _ = row
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 1000)
    return _median(times)


def _price_upload(mut model: GpuGlimmerModel, hidden: Int) raises -> Int:
    var times = List[Int]()
    for rep in range(12):
        var t0 = perf_counter_ns()
        var b = upload_f32(model.rt, _pattern(hidden, 13))
        model.rt.ctx.synchronize()
        if rep >= 3:
            times.append(Int(perf_counter_ns() - t0) // 1000)
        model.rt.release_f32(b^, hidden)
    return _median(times)


def _price_bare_sync(mut model: GpuGlimmerModel) raises -> Int:
    model.rt.ctx.synchronize()
    var times = List[Int]()
    for _ in range(21):
        var t0 = perf_counter_ns()
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 1000)
    return _median(times)


def _price_argmax(row: List[Float32]) raises -> Int:
    var times = List[Int]()
    for _ in range(21):
        var t0 = perf_counter_ns()
        _ = greedy_argmax(row)
        times.append(Int(perf_counter_ns() - t0) // 1000)
    return _median(times)


def run() raises:
    var config = EngineConfig.load()
    var path = config.model.model_path
    var eff = dispatched_flags(config)
    print("DECODE_PRICE model_path", path)
    print(
        "DECODE_PRICE flags gemv_vdr="
        + String(1 if eff.gemv_vdr else 0)
        + " fuse_gate_up="
        + String(1 if eff.fuse_gate_up else 0)
        + " fuse_qkv="
        + String(1 if eff.fuse_qkv else 0)
        + " fuse_qkv_mixed_v="
        + String(1 if eff.fuse_qkv_mixed_v else 0)
        + " gemv_wave32="
        + String(1 if eff.gemv_wave32 else 0)
    )
    var model = _build(config, eff, path)
    var cfg = model.cpu.cfg.copy()
    var hidden = cfg.hidden
    var q_w = cfg.q_heads * cfg.head_dim
    var kv_w = cfg.kv_heads * cfg.head_dim
    var out_rows = model.cpu.output.rows
    print(
        "DECODE_PRICE cfg hidden="
        + String(hidden)
        + " q_w="
        + String(q_w)
        + " kv_w="
        + String(kv_w)
        + " layers="
        + String(cfg.layers)
        + " out_rows="
        + String(out_rows)
    )

    # ---------- Phase WALL: the production resident loop
    var pos = 0
    var next_id = 1000
    for _ in range(8):
        var hb = model.step_device(next_id, pos)
        var row0 = model.logits_device(hb^)
        next_id = greedy_argmax(row0)
        pos += 1
    var step_times = List[Int]()
    var logits_times = List[Int]()
    var argmax_times = List[Int]()
    var last_row = List[Float32]()
    for _ in range(10):
        var t0 = perf_counter_ns()
        var hb = model.step_device(next_id, pos)
        var t1 = perf_counter_ns()
        var row = model.logits_device(hb^)
        var t2 = perf_counter_ns()
        next_id = greedy_argmax(row)
        var t3 = perf_counter_ns()
        step_times.append(Int(t1 - t0))
        logits_times.append(Int(t2 - t1))
        argmax_times.append(Int(t3 - t2))
        last_row = row.copy()
        pos += 1
    var wall_step = _median(step_times) // 1000
    var wall_logits = _median(logits_times) // 1000
    var wall_argmax = _median(argmax_times) // 1000
    # step_device is asynchronous: its wall is the host
    # enqueue cost of one step; the queue's completion
    # lands in logits_device's download, whose wall
    # therefore carries the step's GPU time. The honest
    # per-token total is wall_total.
    _report("wall_step_enqueue_host", wall_step)
    _report("wall_logits_device", wall_logits)
    _report("wall_argmax_host", wall_argmax)
    var wall_total = wall_step + wall_logits + wall_argmax
    _report("wall_total", wall_total)
    print(
        "DECODE_PRICE wall_tok_s="
        + String(Float64(1000000.0) / Float64(wall_total))
    )
    print("DECODE_PRICE wall_stored=" + String(pos))

    # ---------- Phase OPS
    var wave32 = model.gemv_wave32
    var vdr = model.gemv_vdr

    # Shared input rows (pattern data; the kernels timed
    # here are value-independent in cost).
    var x_h = upload_f32(model.rt, _pattern(hidden, 3))
    var x_q = upload_f32(model.rt, _pattern(q_w, 4))
    var x_kv = upload_f32(model.rt, _pattern(kv_w, 5))

    _report("embed_token", _price_embed_token(model, hidden))
    var enorm = _price_embed_norm(model, x_h, hidden, cfg.rms_eps)
    _report("embed_norm", enorm[0])
    _report("embed_norm_single", enorm[1])

    # ---- per-layer stages, layer 0 (sliding) and
    # layer 3 (global).
    for layer in [0, 3]:
        var tag = String("L") + String(layer)
        var ffn_w = _ffn_width(model.cpu, layer)
        var x_ffn = upload_f32(model.rt, _pattern(ffn_w, 6))
        _report(
            tag + "_norm_in",
            _price_norm_slot(model, layer, 0, x_h, hidden, hidden, cfg.rms_eps),
        )
        for suffix in [1, 2, 3]:
            var r = _price_proj(
                model, layer, suffix, x_h, hidden, wave32, vdr
            )
            _report_gemv(tag + "_proj_s" + String(suffix), r[0], r[1])
        _report(
            tag + "_proj_qkv_fused",
            _price_qkv_fused(model, layer, x_h, hidden, q_w, kv_w),
        )
        _report(
            tag + "_norm_q",
            _price_norm_slot(
                model, layer, 4, x_q, q_w, cfg.head_dim, cfg.rms_eps
            ),
        )
        _report(
            tag + "_norm_k",
            _price_norm_slot(
                model, layer, 5, x_kv, kv_w, cfg.head_dim, cfg.rms_eps
            ),
        )
        if layer == 0:
            _report(
                tag + "_rope_q",
                _price_rope(
                    model,
                    x_q,
                    q_w,
                    cfg.q_heads,
                    cfg.head_dim,
                    18,
                    cfg.rope_base_swa,
                ),
            )
            _report(
                tag + "_rope_k",
                _price_rope(
                    model,
                    x_kv,
                    kv_w,
                    cfg.kv_heads,
                    cfg.head_dim,
                    18,
                    cfg.rope_base_swa,
                ),
            )
        _report(tag + "_attn_gate", _price_attn_gate(model, x_q, q_w))
        var r6 = _price_proj(model, layer, 6, x_q, q_w, wave32, vdr)
        _report_gemv(tag + "_proj_s6", r6[0], r6[1])
        _report(
            tag + "_norm_post",
            _price_norm_slot(model, layer, 8, x_h, hidden, hidden, cfg.rms_eps),
        )
        _report(tag + "_residual_add", _price_residual(model, x_h, hidden))
        _report(
            tag + "_norm_ffn",
            _price_norm_slot(model, layer, 9, x_h, hidden, hidden, cfg.rms_eps),
        )
        for suffix in [10, 11]:
            var r = _price_proj(
                model, layer, suffix, x_h, hidden, wave32, vdr
            )
            _report_gemv(tag + "_proj_s" + String(suffix), r[0], r[1])
        _report(
            tag + "_proj_gate_up_fused",
            _price_gate_up_fused(model, layer, x_h, hidden, ffn_w),
        )
        _report(tag + "_swiglu", _price_swiglu(model, x_ffn, ffn_w))
        var r12 = _price_proj(model, layer, 12, x_ffn, ffn_w, wave32, vdr)
        _report_gemv(tag + "_proj_s12", r12[0], r12[1])
        for suffix in [1, 10]:
            var rb = _price_proj(
                model, layer, suffix, x_h, hidden, False, False
            )
            _report_gemv(
                tag + "_proj_s" + String(suffix) + "_base", rb[0], rb[1]
            )
        _report(
            tag + "_whole_layer", _price_whole_layer(model, layer, hidden)
        )
        model.rt.release_f32(x_ffn^, ffn_w)

    # ---- KV append + resident attention on a scratch
    # cache, filled progressively (18 / 512 / 2,048).
    var kv = DeviceKvCache.build(
        model.rt, cfg.kinds.copy(), cfg.kv_heads, cfg.head_dim, 4096
    )
    var filled = 0
    for target in [18, 512, 2048]:
        var t0 = perf_counter_ns()
        var n_app = 0
        for p in range(filled, target):
            kv.append_device(model.rt, 0, x_kv, x_kv, p)
            kv.append_device(model.rt, 3, x_kv, x_kv, p)
            n_app += 1
        var enq = Int(perf_counter_ns() - t0)
        model.rt.ctx.synchronize()
        if target == 512:
            _report("kv_append_enqueue_each", enq // 1000 // (2 * n_app))
        filled = target
        for layer in [0, 3]:
            _report(
                "attention_L"
                + String(layer)
                + "_stored"
                + String(target),
                _price_attention(model, kv, x_q, layer, q_w),
            )
    _report("kv_append_single_sync", _price_append_single(model, kv, x_kv))

    # ---- head chain: whole, then parts
    _report("head_whole", _price_head_whole(model, hidden, out_rows))
    _report("head_norm", _price_head_norm(model, x_h, hidden, cfg.rms_eps))
    var hg = _price_head_gemv(model, x_h, hidden, wave32, vdr)
    _report_gemv("head_gemv", hg[0], hg[1])
    var hgb = _price_head_gemv(model, x_h, hidden, False, False)
    _report_gemv("head_gemv_base", hgb[0], hgb[1])
    var raw = upload_f32(model.rt, _pattern(out_rows, 12))
    _report("head_final_logit", _price_final_logit(model, raw, out_rows))
    model.rt.release_f32(raw^, out_rows)

    # ---- crossings and host pieces
    _report("download_hidden", _price_download(model, x_h, hidden))
    var big = model.rt.acquire_f32(out_rows)
    _report("download_logits", _price_download(model, big, out_rows))
    model.rt.release_f32(big^, out_rows)
    _report("upload_hidden", _price_upload(model, hidden))
    _report("bare_sync", _price_bare_sync(model))
    _report("argmax_host_standalone", _price_argmax(last_row))

    # ---- reconciliation inputs
    var n_sliding = 0
    var n_global = 0
    for i in range(cfg.layers):
        if cfg.kinds[i].is_global:
            n_global += 1
        else:
            n_sliding += 1
    print(
        "DECODE_PRICE kinds sliding="
        + String(n_sliding)
        + " global="
        + String(n_global)
    )
    var total_bytes = 0
    for i in range(len(model.cpu.layer_weights)):
        total_bytes += _slot_bytes(
            model.cpu.layer_weights[i].rows,
            model.cpu.layer_weights[i].cols,
            model.cpu.layer_weights[i].type_id,
        )
    total_bytes += _slot_bytes(
        model.cpu.output.rows,
        model.cpu.output.cols,
        model.cpu.output.type_id,
    )
    print("DECODE_PRICE weight_bytes_total=" + String(total_bytes))
    print(
        "DECODE_PRICE wall_weight_gbps="
        + String(_gbps(total_bytes, wall_step + wall_logits))
    )
    print("DECODE_PRICE DONE")


def main():
    try:
        run()
    except e:
        print("REFUSAL", e)
        exit(2)
