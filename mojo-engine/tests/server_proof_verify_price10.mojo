# server_proof_verify_price10.mojo - Beat-It Wave 10
# verify-round pricing harness. NOT a TestSuite file: run
# explicitly on a GPU host with
#   mojo run -I src tests/server_proof_verify_price10.mojo
#
# Prices ONE speculative verify round at the promoted
# defaults on the HOST-CHAINED route (the pre-wave-10
# shape, and the wave-10 opt-out): a T-row block through
# forward_block_capturing_argmax_device at a prefilled
# base of 1,024 positions, plus the per-stage costs on
# the production entry points the host core and the host
# layer step themselves call. The harness only calls
# entry points that exist on the base tree, so the same
# file prices the base tree and the lane tree; the lane
# tree's resident route is priced by the runner A/B in
# the wave-10 window (its forward is the same public
# entry with the resident flag resolved on).
#
# Phases:
#   WALL: the whole host-chained forward (embed loop,
#     host norm, 52 host steps, host finish), medians
#     over measured reps after warmup. The total the
#     stage table must reconcile against.
#   STAGES: embedding (host loop vs device gather),
#     embedding norm (host vs device), one upload, one
#     download, one upload+download pair (the per-layer
#     crossing the host step pays 52 times), a bare
#     synchronize, the whole host layer step at a
#     sliding (0) and a global (3) layer, the KV append
#     per-row vs batched at T rows, tiled attention at
#     the same layers on a warmed scratch cache, two
#     verify GEMV projections (Q at layer 0, gate at
#     layer 3), the host logits finish whole, and the
#     CPU twins of the two GEMV stages (the CPU-then-GPU
#     law: every priced stage with a twin gets its twin
#     figure; stages without twins are named unpaired in
#     the bench filing).
#
# Two timing shapes, as in the wave-9 harness:
#   amortized: R back-to-back enqueues between two
#     syncs, divided by R (the GPU-side stage cost);
#   single: enqueue + synchronize per rep (what a lone
#     launch costs the queue).
# Appends are strictly in-order per layer, so append and
# step reps advance their start positions rep by rep.
#
# Prints VERIFY_PRICE lines only. Correctness of the ops
# timed here is gated by the existing proofs (golden
# gate, verify proofs), not re-proven in this harness.

from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from config import EngineConfig
from dispatch.table import EffectiveFlags, dispatched_flags
from gpu.context import download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from kernels.verify_gemv.verify_gemv import verify_gemv_cpu_typed
from model.gpu_layer_batch.resident import (
    _attention_batch_tiled_buf,
    _kv_append_batch_device,
    _norm_buffer_batch,
    _rms_norm_buf_batch,
)
from model.gpu_model import GpuGlimmerModel
from model.model import LAYER_SUFFIX_COUNT, GlimmerModel
from ops.gpu_embedding import (
    gpu_embed_batch_device,
    gpu_embed_token,
)
from spec.gpu_verify import (
    _proj_verify,
    _rope_verify,
    gpu_layer_step_verify,
    verify_logits_argmax_device,
)

comptime PROOF_CONTEXT_LEN = 4096
comptime PROOF_T = 5
comptime PROOF_BASE = 1024


def _build(
    config: EngineConfig, eff: EffectiveFlags, path: String
) raises -> GpuGlimmerModel:
    """The runner's construction with the resolved
    EffectiveFlags (timing13's _build shape, extended
    with the wave-10 verify residency flag)."""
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


def _report(name: String, us: Int):
    print("VERIFY_PRICE " + name + "_us=" + String(us))


def _drop_warmup(values: List[Int], warm: Int) -> List[Int]:
    var kept = List[Int]()
    for i in range(warm, len(values)):
        kept.append(values[i])
    return kept^


def _price_wall(
    mut model: GpuGlimmerModel, tokens: List[Int], vmin: Int, vmax: Int
) raises -> Int:
    var empty = List[Int]()
    for _ in range(3):
        _ = model.forward_block_capturing_argmax_device(
            tokens, empty, vmin, vmax
        )
    var times = List[Int]()
    for _ in range(12):
        var t0 = perf_counter_ns()
        var out = model.forward_block_capturing_argmax_device(
            tokens, empty, vmin, vmax
        )
        times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = out
    return _median(times)


def _price_embed_host(
    mut model: GpuGlimmerModel, tokens: List[Int], hidden: Int
) raises -> Int:
    var times = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var xs = List[Float32](capacity=len(tokens) * hidden)
        for i in range(len(tokens)):
            var row = gpu_embed_token(model.rt, model.weights, tokens[i])
            for j in range(hidden):
                xs.append(row[j])
        times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = xs
    var kept = _drop_warmup(times, 3)
    return _median(kept)


def _price_embed_gather(
    mut model: GpuGlimmerModel, tokens: List[Int]
) raises -> Tuple[Int, Int]:
    for _ in range(3):
        var b = gpu_embed_batch_device(model.rt, model.weights, tokens)
        model.rt.ctx.synchronize()
        _ = b
    var times = List[Int]()
    for _ in range(10):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var b = gpu_embed_batch_device(
                model.rt, model.weights, tokens
            )
            _ = b
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 10000)
    var amortized = _median(times)
    var singles = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var b = gpu_embed_batch_device(model.rt, model.weights, tokens)
        model.rt.ctx.synchronize()
        singles.append(Int(perf_counter_ns() - t0) // 1000)
        _ = b
    var kept = _drop_warmup(singles, 3)
    return (amortized, _median(kept))


def _price_norm_device(
    mut model: GpuGlimmerModel,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    eps: Float32,
) raises -> Tuple[Int, Int]:
    for _ in range(3):
        var b = model._plain_rms_norm_batch_device(x_buf, batch, eps)
        model.rt.ctx.synchronize()
        _ = b
    var times = List[Int]()
    for _ in range(10):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var b = model._plain_rms_norm_batch_device(x_buf, batch, eps)
            _ = b
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 10000)
    var amortized = _median(times)
    var singles = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var b = model._plain_rms_norm_batch_device(x_buf, batch, eps)
        model.rt.ctx.synchronize()
        singles.append(Int(perf_counter_ns() - t0) // 1000)
        _ = b
    var kept = _drop_warmup(singles, 3)
    return (amortized, _median(kept))


def _scratch_cache(
    mut model: GpuGlimmerModel, warm_to: Int
) raises -> DeviceKvCache:
    """A fresh cache with layers 0 and 3 warmed to
    warm_to stored rows by in-order one-row device
    appends of a zero row (the wave-9 harness's warming
    shape)."""
    var cfg = model.cpu.cfg.copy()
    var kv = DeviceKvCache.build(
        model.rt,
        cfg.kinds.copy(),
        cfg.kv_heads,
        cfg.head_dim,
        PROOF_CONTEXT_LEN,
    )
    var row = cfg.kv_heads * cfg.head_dim
    var zeros = List[Float32](capacity=row)
    zeros.resize(row, Float32(0.0))
    var zbuf = upload_f32(model.rt, zeros)
    for p in range(warm_to):
        kv.append_device(model.rt, 0, zbuf, zbuf, p)
        kv.append_device(model.rt, 3, zbuf, zbuf, p)
    model.rt.ctx.synchronize()
    model.rt.release_f32(zbuf^, row)
    return kv^


def _price_step_host(
    mut model: GpuGlimmerModel,
    mut kv: DeviceKvCache,
    layer: Int,
    x: List[Float32],
    start0: Int,
    vmin: Int,
    vmax: Int,
) raises -> Int:
    var times = List[Int]()
    var pos = start0
    for _ in range(15):
        var t0 = perf_counter_ns()
        var out = gpu_layer_step_verify(
            model.rt,
            model.weights,
            kv,
            model.cpu,
            x,
            PROOF_T,
            layer,
            pos,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            vmin,
            vmax,
        )
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = out
        pos += PROOF_T
    var kept = _drop_warmup(times, 3)
    return _median(kept)


def _price_append(
    mut model: GpuGlimmerModel,
    mut kv: DeviceKvCache,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    start0: Int,
    batched: Bool,
) raises -> Int:
    var pos = start0
    for _ in range(2):
        _kv_append_batch_device(
            model.rt, kv, 0, k_buf, v_buf, PROOF_T, pos, batched
        )
        pos += PROOF_T
    model.rt.ctx.synchronize()
    var times = List[Int]()
    for _ in range(6):
        var t0 = perf_counter_ns()
        for _ in range(10):
            _kv_append_batch_device(
                model.rt, kv, 0, k_buf, v_buf, PROOF_T, pos, batched
            )
            pos += PROOF_T
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_attention(
    mut model: GpuGlimmerModel,
    mut kv: DeviceKvCache,
    layer: Int,
    start: Int,
    vmin: Int,
    vmax: Int,
) raises -> Tuple[Int, Int]:
    """Prepare the layer's q/k/v exactly as the verify
    step does (norm, projections, q/k norms, rope on
    sliding layers, one append), then price the tiled
    attention launch over the stored rows."""
    var cfg = model.cpu.cfg.copy()
    var hidden = cfg.hidden
    var q_w = cfg.q_heads * cfg.head_dim
    var kv_w = cfg.kv_heads * cfg.head_dim
    var sliding = layer % 4 != 3
    var h_buf = upload_f32(model.rt, _pattern(PROOF_T * hidden, 21))
    var hn = _rms_norm_buf_batch(
        model.rt,
        h_buf,
        PROOF_T * hidden,
        _norm_buffer_batch(model.weights, model.cpu, layer, 0, hidden),
        hidden,
        cfg.rms_eps,
    )
    var q = _proj_verify(
        model.rt, model.weights, model.cpu, layer, 2, hn, PROOF_T, vmin, vmax
    )
    var k = _proj_verify(
        model.rt, model.weights, model.cpu, layer, 1, hn, PROOF_T, vmin, vmax
    )
    var v = _proj_verify(
        model.rt, model.weights, model.cpu, layer, 3, hn, PROOF_T, vmin, vmax
    )
    q = _rms_norm_buf_batch(
        model.rt,
        q,
        PROOF_T * q_w,
        _norm_buffer_batch(
            model.weights, model.cpu, layer, 4, cfg.head_dim
        ),
        cfg.head_dim,
        cfg.rms_eps,
    )
    k = _rms_norm_buf_batch(
        model.rt,
        k,
        PROOF_T * kv_w,
        _norm_buffer_batch(
            model.weights, model.cpu, layer, 5, cfg.head_dim
        ),
        cfg.head_dim,
        cfg.rms_eps,
    )
    if sliding:
        k = _rope_verify(
            model.rt,
            k,
            PROOF_T * kv_w,
            PROOF_T,
            cfg.kv_heads,
            cfg.head_dim,
            start,
            cfg.rope_base_swa,
        )
        q = _rope_verify(
            model.rt,
            q,
            PROOF_T * q_w,
            PROOF_T,
            cfg.q_heads,
            cfg.head_dim,
            start,
            cfg.rope_base_swa,
        )
    _kv_append_batch_device(model.rt, kv, layer, k, v, PROOF_T, start, False)
    model.rt.ctx.synchronize()
    for _ in range(3):
        var o = _attention_batch_tiled_buf(
            model.rt,
            kv,
            layer,
            q,
            PROOF_T,
            start,
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
        )
        model.rt.ctx.synchronize()
        _ = o
    var times = List[Int]()
    for _ in range(10):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var o = _attention_batch_tiled_buf(
                model.rt,
                kv,
                layer,
                q,
                PROOF_T,
                start,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
            )
            _ = o
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 10000)
    var amortized = _median(times)
    var singles = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var o = _attention_batch_tiled_buf(
            model.rt,
            kv,
            layer,
            q,
            PROOF_T,
            start,
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
        )
        model.rt.ctx.synchronize()
        singles.append(Int(perf_counter_ns() - t0) // 1000)
        _ = o
    var kept = _drop_warmup(singles, 3)
    return (amortized, _median(kept))


def _price_proj(
    mut model: GpuGlimmerModel,
    layer: Int,
    suffix: Int,
    h_buf: DeviceBuffer[DType.float32],
    vmin: Int,
    vmax: Int,
) raises -> Int:
    for _ in range(3):
        var y = _proj_verify(
            model.rt,
            model.weights,
            model.cpu,
            layer,
            suffix,
            h_buf,
            PROOF_T,
            vmin,
            vmax,
        )
        model.rt.ctx.synchronize()
        _ = y
    var times = List[Int]()
    for _ in range(10):
        var t0 = perf_counter_ns()
        for _ in range(10):
            var y = _proj_verify(
                model.rt,
                model.weights,
                model.cpu,
                layer,
                suffix,
                h_buf,
                PROOF_T,
                vmin,
                vmax,
            )
            _ = y
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 10000)
    return _median(times)


def _price_cpu_gemv(
    mut model: GpuGlimmerModel,
    layer: Int,
    suffix: Int,
    xs: List[Float32],
    vmin: Int,
    vmax: Int,
) raises -> Int:
    var slot = model.cpu.layer_weights[
        layer * LAYER_SUFFIX_COUNT + suffix
    ].copy()
    var times = List[Int]()
    for _ in range(3):
        var t0 = perf_counter_ns()
        var y = verify_gemv_cpu_typed(
            slot.type_id,
            slot.bytes,
            slot.values,
            xs,
            slot.rows,
            slot.cols,
            PROOF_T,
            vmin,
            vmax,
        )
        times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = y
    return _median(times)


def _price_logits(
    mut model: GpuGlimmerModel,
    hidden_list: List[Float32],
    vmin: Int,
    vmax: Int,
) raises -> Int:
    var times = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var out = verify_logits_argmax_device(
            model.rt,
            model.weights,
            model.cpu,
            hidden_list,
            PROOF_T,
            vmin,
            vmax,
        )
        times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = out
    var kept = _drop_warmup(times, 3)
    return _median(kept)


def _price_cross(
    mut model: GpuGlimmerModel, x: List[Float32]
) raises -> Tuple[Int, Int, Int]:
    var n = len(x)
    var up_buf = upload_f32(model.rt, x)
    model.rt.ctx.synchronize()
    var ups = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var b = upload_f32(model.rt, x)
        model.rt.ctx.synchronize()
        ups.append(Int(perf_counter_ns() - t0) // 1000)
        model.rt.release_f32(b^, n)
    var downs = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var row = download_f32(model.rt, up_buf, n)
        downs.append(Int(perf_counter_ns() - t0) // 1000)
        _ = row
    var pairs = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var b = upload_f32(model.rt, x)
        var row = download_f32(model.rt, b, n)
        pairs.append(Int(perf_counter_ns() - t0) // 1000)
        model.rt.release_f32(b^, n)
        _ = row
    model.rt.release_f32(up_buf^, n)
    var ku = _drop_warmup(ups, 3)
    var kd = _drop_warmup(downs, 3)
    var kp = _drop_warmup(pairs, 3)
    return (_median(ku), _median(kd), _median(kp))


def _price_bare_sync(mut model: GpuGlimmerModel) raises -> Int:
    model.rt.ctx.synchronize()
    var times = List[Int]()
    for _ in range(21):
        var t0 = perf_counter_ns()
        model.rt.ctx.synchronize()
        times.append(Int(perf_counter_ns() - t0) // 1000)
    return _median(times)


def run() raises:
    var config = EngineConfig.load()
    var path = config.model.model_path
    var eff = dispatched_flags(config)
    print("VERIFY_PRICE model_path", path)
    print(
        "VERIFY_PRICE flags verify_resident="
        + String(1 if eff.verify_resident else 0)
        + " prefill_resident="
        + String(1 if eff.prefill_resident else 0)
    )
    var model = _build(config, eff, path)
    var cfg = model.cpu.cfg.copy()
    var hidden = cfg.hidden
    var kv_w = cfg.kv_heads * cfg.head_dim
    var vmin = config.spec.verify_min_t
    var vmax = config.spec.verify_max_t
    print(
        "VERIFY_PRICE cfg hidden="
        + String(hidden)
        + " kv_w="
        + String(kv_w)
        + " layers="
        + String(cfg.layers)
        + " T="
        + String(PROOF_T)
        + " base="
        + String(PROOF_BASE)
    )

    # Prefill the base so every phase runs at the
    # session's working frontier (1,024 stored).
    var prompt = List[Int](capacity=PROOF_BASE)
    for i in range(PROOF_BASE):
        prompt.append(1000 + (i % 500))
    _ = model.prefill_batch(prompt, 0)
    model.rt.ctx.synchronize()
    print(
        "VERIFY_PRICE frontier="
        + String(model.kv.next_position(0))
    )

    # ---------- WALL: the whole host-chained forward.
    var block = List[Int]()
    for t in [13796, 26, 1573, 373, 290]:
        block.append(t)
    _report("wall_forward", _price_wall(model, block, vmin, vmax))

    # ---------- embedding + embedding norm.
    var x_list = List[Float32](capacity=PROOF_T * hidden)
    for i in range(len(block)):
        var row = gpu_embed_token(model.rt, model.weights, block[i])
        for j in range(hidden):
            x_list.append(row[j])
    _report("embed_host", _price_embed_host(model, block, hidden))
    var gather = _price_embed_gather(model, block)
    _report("embed_gather", gather[0])
    _report("embed_gather_single", gather[1])
    var x_buf = gpu_embed_batch_device(model.rt, model.weights, block)
    model.rt.ctx.synchronize()
    var norm_host_times = List[Int]()
    for _ in range(13):
        var t0 = perf_counter_ns()
        var nl = model._plain_rms_norm_batch(x_list, PROOF_T, cfg.rms_eps)
        norm_host_times.append(Int(perf_counter_ns() - t0) // 1000)
        _ = nl
    var nkh = _drop_warmup(norm_host_times, 3)
    _report("embed_norm_host", _median(nkh))
    var norm_dev = _price_norm_device(model, x_buf, PROOF_T, cfg.rms_eps)
    _report("embed_norm_device", norm_dev[0])
    _report("embed_norm_device_single", norm_dev[1])

    # ---------- crossings.
    var cross = _price_cross(model, x_list)
    _report("cross_upload", cross[0])
    _report("cross_download", cross[1])
    _report("cross_pair", cross[2])
    _report("bare_sync", _price_bare_sync(model))

    # ---------- whole host steps + appends + attention
    # on a warmed scratch cache.
    var kv = _scratch_cache(model, PROOF_BASE)
    _report(
        "step_host_L0",
        _price_step_host(
            model, kv, 0, x_list, PROOF_BASE, vmin, vmax
        ),
    )
    _report(
        "step_host_L3",
        _price_step_host(
            model, kv, 3, x_list, PROOF_BASE, vmin, vmax
        ),
    )
    var k_pat = upload_f32(model.rt, _pattern(PROOF_T * kv_w, 31))
    var v_pat = upload_f32(model.rt, _pattern(PROOF_T * kv_w, 32))
    # Frontier bookkeeping (appends are in-order per
    # layer): the two step phases leave layers 0 and 3 at
    # PROOF_BASE + 15 * PROOF_T = 1099; each append phase
    # advances layer 0 by 62 calls * PROOF_T = 310.
    _report(
        "append_rows",
        _price_append(model, kv, k_pat, v_pat, 1099, False),
    )
    _report(
        "append_batched",
        _price_append(model, kv, k_pat, v_pat, 1409, True),
    )
    var attn0 = _price_attention(model, kv, 0, 1719, vmin, vmax)
    _report("attn_L0", attn0[0])
    _report("attn_L0_single", attn0[1])
    var attn3 = _price_attention(model, kv, 3, 1099, vmin, vmax)
    _report("attn_L3", attn3[0])
    _report("attn_L3_single", attn3[1])
    model.rt.release_f32(k_pat^, PROOF_T * kv_w)
    model.rt.release_f32(v_pat^, PROOF_T * kv_w)

    # ---------- projections, finish, CPU twins.
    var h_buf = upload_f32(model.rt, _pattern(PROOF_T * hidden, 41))
    _report(
        "proj_q_L0", _price_proj(model, 0, 2, h_buf, vmin, vmax)
    )
    var hn_buf = _rms_norm_buf_batch(
        model.rt,
        h_buf,
        PROOF_T * hidden,
        _norm_buffer_batch(model.weights, model.cpu, 3, 9, hidden),
        hidden,
        cfg.rms_eps,
    )
    _report(
        "proj_gate_L3", _price_proj(model, 3, 10, hn_buf, vmin, vmax)
    )
    _report("logits_argmax", _price_logits(model, x_list, vmin, vmax))
    _report(
        "cpu_gemv_q_L0",
        _price_cpu_gemv(model, 0, 2, x_list, vmin, vmax),
    )
    var ffn_xs = _pattern(PROOF_T * hidden, 42)
    _report(
        "cpu_gemv_gate_L3",
        _price_cpu_gemv(model, 3, 10, ffn_xs, vmin, vmax),
    )
    print("VERIFY_PRICE DONE")


def main():
    try:
        run()
    except e:
        print("VERIFY_PRICE FAILED:", e)
        exit(1)
