# gpu_layer/step.mojo - the public surface: the layer steps and the logits head.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Names and signatures frozen; the steps delegate to the slices above.
#

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
)
from diag import (
    debug_enabled,
    log_debug,
)
from gpu.context import (
    GpuRuntime,
    download_f32,
)
from gpu.kv_store import DeviceKvStore
from gpu.weights import DeviceWeights
from max.gpu import block_dim
from max.gpu.host import DeviceBuffer
from model.gpu_layer.fusions import (
    _proj_gate_up_buf,
    _proj_qkv_buf,
)
from model.gpu_layer.helpers import GATE_THREADS
from model.gpu_layer.hostchain import (
    _attention_device,
    _attn_gate_device,
    _norm_buffer,
    _proj_layer,
    _rms_norm_device,
    _rope_device,
    _swiglu_device,
)
from model.gpu_layer.resident import (
    _alloc_f32,
    _attn_gate_buf,
    _proj_layer_buf,
    _proj_output_buf,
    _qknorm_rope_buf,
    _residual_add_buf,
    _residual_add_norm_buf,
    _rms_norm_buf,
    _rope_buf,
    _swiglu_buf,
    attention_device_resident_cfg,
)
from model.model import (
    GlimmerModel,
    LAYER_SUFFIX_COUNT,
    POST_NORM_EPS,
)
from ops.final_logit import final_logit_kernel
from ops.residual import residual_add_cpu
from std.time import perf_counter_ns




# ---- public surface ------------------------------------------


def gpu_logits_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    var hidden_dev: DeviceBuffer[DType.float32],
    wave32: Bool = False,
    vdr: Bool = False,
    q5k_hoist: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """The head chain over a RESIDENT hidden row (Wave F,
    Lane F1-A item 1): final rms_norm (grid 1) + head GEMV +
    final_logit_kernel, all on buffers, returning the
    finished logits as a device buffer. Takes ownership of
    hidden_dev (it is dead at the norm launch and returns to
    the scratch pool there); the returned buffer is the
    caller's, under the same release-or-destroy law. The
    arithmetic is gpu_logits', launch for launch."""
    var cfg = cpu_model.cfg.copy()
    var norm_view = weights.output_norm()
    if norm_view.cols != cfg.hidden:
        raise Error(
            "gpu_layer_shape_mismatch: output_norm device width "
            + String(norm_view.cols)
            + " is not hidden "
            + String(cfg.hidden)
        )
    var normed = _rms_norm_buf(
        rt, hidden_dev, cfg.hidden, norm_view.buffer, cfg.hidden, cfg.rms_eps
    )
    rt.release_f32(hidden_dev^, cfg.hidden)
    var raw = _proj_output_buf(
        rt, weights, cpu_model, normed, cfg.hidden, wave32, vdr, q5k_hoist
    )
    rt.release_f32(normed^, cfg.hidden)
    var raw_len = cpu_model.output.rows
    var y_dev = _alloc_f32(rt, raw_len)
    var grid = (raw_len + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[final_logit_kernel](
        raw,
        y_dev,
        Int32(raw_len),
        cfg.logit_scale,
        cfg.logit_softcap,
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    rt.release_f32(raw^, raw_len)
    _ = log_debug("gpu.layer", "logits rows=" + String(raw_len))
    return y_dev^


def gpu_logits(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    hidden: List[Float32],
    wave32: Bool = False,
    vdr: Bool = False,
    q5k_hoist: Bool = False,
) raises -> List[Float32]:
    """finish_last on device: final rms_norm (grid 1) + head
    GEMV by the output slot's dtype + final_logit_kernel
    (scale then softcap, both from the CPU model's config).
    Same math as GlimmerModel.logits. The chain itself is
    gpu_logits_buf's; this wrapper keeps the Wave C host-row
    surface: upload the hidden row once, download the logits
    row once. The route flags pass through to the chain
    (Beat-It Wave 11 C5: this wrapper previously dropped
    them, so the host-row surface silently ran the head
    GEMV on the unflagged route whatever the dispatch
    resolved; the resident surface in gpu_model.logits_
    device already passed them)."""
    var prof = debug_enabled()
    var prof_t0 = perf_counter_ns()
    var cfg = cpu_model.cfg.copy()
    if len(hidden) != cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: logits got hidden row of "
            + String(len(hidden))
            + ", hidden is "
            + String(cfg.hidden)
        )
    var hidden_dev = rt.acquire_f32(cfg.hidden)
    var host = rt.ctx.enqueue_create_host_buffer[DType.float32](cfg.hidden)
    for i in range(cfg.hidden):
        host[i] = hidden[i]
    rt.ctx.enqueue_copy(src_buf=host, dst_buf=hidden_dev)
    var y_dev = gpu_logits_buf(
        rt, weights, cpu_model, hidden_dev^, wave32, vdr, q5k_hoist
    )
    var raw_len = cpu_model.output.rows
    var logits_out = download_f32(rt, y_dev, raw_len)
    rt.release_f32(y_dev^, raw_len)
    if prof:
        # PROFILE_LOGITS (Wave E lane E2, MOJO_ENGINE_DEBUG
        # gated): wall time of one gpu_logits call. The
        # download above synchronizes the queue, so the
        # interval covers every launch of the head chain.
        print(
            "PROFILE_LOGITS wall_us="
            + String(Int(perf_counter_ns() - prof_t0) // 1000)
        )
    return logits_out^


def gpu_layer_step_hostchain[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    layer: Int,
    position: Int,
    fuse_addnorm: Bool = False,
) raises -> List[Float32]:
    """The Wave C step, kept as the residency A/B baseline:
    one token's hidden row through one layer, every op
    uploading its input row and downloading its output row,
    residual adds on the host. Still refuses past the KV
    window (its attention launches on the raw KV buffers).
    Statement for statement the CPU layer_step."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if len(x) != cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: layer input has "
            + String(len(x))
            + " elements, hidden is "
            + String(cfg.hidden)
        )
    if position < 0:
        raise Error(
            "gpu_layer_bad_shape: position must be >= 0, got "
            + String(position)
        )
    if fuse_addnorm and kv.cache_dtype() != "f32":
        raise Error(
            "gpu_layer_fuse_addnorm_store_unsupported: the fused"
            " norm+add / qknorm+rope kernels are f32-store only,"
            " this layer's store is "
            + kv.cache_dtype()
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    if sliding and position >= kind.window:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " position "
            + String(position)
            + " would wrap its window "
            + String(kind.window)
            + "; the CPU path is the fallback beyond the window (Wave C limit)"
        )
    _ = log_debug(
        "gpu.layer",
        "step layer="
        + String(layer)
        + " position="
        + String(position)
        + " sliding="
        + String(sliding),
    )
    var residual = x.copy()
    var h = _rms_norm_device(
        rt,
        residual,
        _norm_buffer(weights, cpu_model, layer, 0, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var q = _proj_layer(rt, weights, cpu_model, layer, 1, h)
    var k = _proj_layer(rt, weights, cpu_model, layer, 2, h)
    var v = _proj_layer(rt, weights, cpu_model, layer, 3, h)
    q = _rms_norm_device(
        rt,
        q,
        _norm_buffer(weights, cpu_model, layer, 4, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    k = _rms_norm_device(
        rt,
        k,
        _norm_buffer(weights, cpu_model, layer, 5, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    var q_for_attn = q.copy()
    if sliding:
        # K rotates HERE (write time; the cache holds rotated
        # K, Rust-exact); Q rotates before the attention
        # launch because the kernel takes pre-rotated Q.
        k = _rope_device(
            rt, k, cfg.kv_heads, cfg.head_dim, position, cfg.rope_base_swa
        )
        q_for_attn = _rope_device(
            rt, q, cfg.q_heads, cfg.head_dim, position, cfg.rope_base_swa
        )
    kv.append(rt, layer, k, v, position)
    var attn = _attention_device(
        rt, kv, q_for_attn, layer, cfg.q_heads, cfg.kv_heads, cfg.head_dim
    )
    var gate = _proj_layer(rt, weights, cpu_model, layer, 7, h)
    var gated = _attn_gate_device(rt, attn, gate)
    var out = _proj_layer(rt, weights, cpu_model, layer, 6, gated)
    out = _rms_norm_device(
        rt,
        out,
        _norm_buffer(weights, cpu_model, layer, 8, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    var after_attn = residual_add_cpu(residual, out)
    var residual2 = after_attn.copy()
    var h2 = _rms_norm_device(
        rt,
        residual2,
        _norm_buffer(weights, cpu_model, layer, 9, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var gate_ffn = _proj_layer(rt, weights, cpu_model, layer, 10, h2)
    var up_ffn = _proj_layer(rt, weights, cpu_model, layer, 11, h2)
    var act = _swiglu_device(rt, gate_ffn, up_ffn)
    var ffn = _proj_layer(rt, weights, cpu_model, layer, 12, act)
    ffn = _rms_norm_device(
        rt,
        ffn,
        _norm_buffer(weights, cpu_model, layer, 13, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    return residual_add_cpu(residual2, ffn)


def gpu_layer_step_buf[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    var residual: DeviceBuffer[DType.float32],
    layer: Int,
    position: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    wave32: Bool = False,
    fuse_gate_up: Bool = False,
    fuse_qkv: Bool = False,
    fuse_qkv_mixed_v: Bool = False,
    gemv_vdr: Bool = False,
    gemv_q6k_r2: Bool = False,
    fuse_qkv_vdr: Bool = False,
    attn_reduce_tree: Bool = False,
    fuse_addnorm: Bool = False,
    attn_ring_direct: Bool = False,
    attn_widen: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """One token's hidden row through one layer, BUFFER in,
    BUFFER out (Wave F, Lane F1-A item 1): the Wave D resident
    chain with the layer boundary itself removed - the input
    arrives as a device buffer and the output leaves as one,
    so a whole decode step (embedding, all cfg.layers layers, the
    head) crosses the host exactly once, at the final logits
    download. Takes ownership of the input buffer (the
    residual stream's first buffer: dead at the first residual
    add, returned to the scratch pool there); every
    intermediate returns to the pool at its last use (the
    release map is in the body's comments); the returned
    buffer is the caller's under the same law. Same kernels,
    same launch order, same arithmetic as gpu_layer_step_cfg,
    which is now this function's host wrapper. Wave F1-B:
    the trailing wave32 knob (default off) routes every
    quantized GEMV of the layer through the wave32-striped
    kernel variants; the launch order and the arithmetic per
    element are unchanged, only the reduction striping. The
    trailing fuse_gate_up knob (default off) replaces the
    two FFN projection launches (suffixes 10 and 11) with
    the one fused gate+up launch; SwiGLU and everything
    downstream are untouched either way. The trailing
    fuse_qkv knob (default off) replaces the three
    attention projection launches (suffixes 1, 2, 3) with
    the one fused segmented launch; the Q/K norms, rope,
    and attention are untouched either way."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if position < 0:
        raise Error(
            "gpu_layer_bad_shape: position must be >= 0, got "
            + String(position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    _ = log_debug(
        "gpu.layer",
        "step resident layer="
        + String(layer)
        + " position="
        + String(position)
        + " sliding="
        + String(sliding),
    )
    var qkv_w = cfg.kv_heads * cfg.head_dim
    var q_w = cfg.q_heads * cfg.head_dim
    var ffn_w = _ffn_width(cpu_model, layer)
    # Release map for the chain (each buffer returns to the
    # pool at its LAST use; the single in-order queue makes a
    # release safe the moment the consuming launch is
    # enqueued): h dies at the gate projection (its last
    # reader); q_proj/k_proj die at their norms; k_norm dies
    # at the rope or the append; v dies at the append; q_norm
    # (or its rope output) dies at the attention launch; attn
    # and gate die at the gate assembly; gated dies at the
    # out projection; out dies at its post norm; the residual
    # input dies at the first residual add; residual2 dies at
    # the second; h2 dies at the up projection; gate_ffn and
    # up_ffn die at swiglu; act dies at the down projection;
    # the normed ffn dies at the second residual add.
    var h = _rms_norm_buf(
        rt,
        residual,
        cfg.hidden,
        _norm_buffer(weights, cpu_model, layer, 0, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var q_proj: DeviceBuffer[DType.float32]
    var k_proj: DeviceBuffer[DType.float32]
    var v: DeviceBuffer[DType.float32]
    if fuse_qkv:
        var triple = _proj_qkv_buf(
            rt, weights, cpu_model, layer, h, cfg.hidden, wave32,
            fuse_qkv_mixed_v, fuse_qkv_vdr,
        )
        q_proj = triple.q
        k_proj = triple.k
        v = triple.v
    else:
        q_proj = _proj_layer_buf(
            rt, weights, cpu_model, layer, 1, h, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
        )
        k_proj = _proj_layer_buf(
            rt, weights, cpu_model, layer, 2, h, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
        )
        v = _proj_layer_buf(
            rt, weights, cpu_model, layer, 3, h, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
        )
    var q: DeviceBuffer[DType.float32]
    var k: DeviceBuffer[DType.float32]
    if fuse_addnorm:
        # G052: one launch for both norms and, on sliding
        # layers, both ropes (the kernel skips the
        # rotation on global layers, as the standing
        # chain does).
        var qk = _qknorm_rope_buf(
            rt,
            q_proj,
            k_proj,
            _norm_buffer(weights, cpu_model, layer, 4, cfg.head_dim),
            _norm_buffer(weights, cpu_model, layer, 5, cfg.head_dim),
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.rms_eps,
            position,
            cfg.rope_base_swa,
            sliding,
        )
        q = qk[0].copy()
        k = qk[1].copy()
        rt.release_f32(q_proj^, q_w)
        rt.release_f32(k_proj^, qkv_w)
    else:
        q = _rms_norm_buf(
            rt,
            q_proj,
            q_w,
            _norm_buffer(weights, cpu_model, layer, 4, cfg.head_dim),
            cfg.head_dim,
            cfg.rms_eps,
        )
        rt.release_f32(q_proj^, q_w)
        k = _rms_norm_buf(
            rt,
            k_proj,
            qkv_w,
            _norm_buffer(weights, cpu_model, layer, 5, cfg.head_dim),
            cfg.head_dim,
            cfg.rms_eps,
        )
        rt.release_f32(k_proj^, qkv_w)
    if sliding and not fuse_addnorm:
        # K rotates at write time (the cache holds rotated K);
        # Q rotates before the attention launch (pre-rotated
        # contract), exactly as the hostchain step.
        var k_rot = _rope_buf(
            rt,
            k,
            qkv_w,
            cfg.kv_heads,
            cfg.head_dim,
            position,
            cfg.rope_base_swa,
        )
        rt.release_f32(k^, qkv_w)
        k = k_rot^
        var q_rot = _rope_buf(
            rt, q, q_w, cfg.q_heads, cfg.head_dim, position, cfg.rope_base_swa
        )
        rt.release_f32(q^, q_w)
        q = q_rot^
    kv.append_device(rt, layer, k, v, position)
    rt.release_f32(k^, qkv_w)
    rt.release_f32(v^, qkv_w)
    var attn = attention_device_resident_cfg(
        rt,
        kv,
        q,
        layer,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        attn_reduce_tree,
        attn_ring_direct,
        attn_widen,
    )
    rt.release_f32(q^, q_w)
    var gate = _proj_layer_buf(
        rt, weights, cpu_model, layer, 7, h, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
    )
    rt.release_f32(h^, cfg.hidden)
    var gated = _attn_gate_buf(rt, attn, gate, q_w)
    rt.release_f32(attn^, q_w)
    rt.release_f32(gate^, q_w)
    var out_proj = _proj_layer_buf(
        rt, weights, cpu_model, layer, 6, gated, q_w, wave32, gemv_vdr, gemv_q6k_r2
    )
    rt.release_f32(gated^, q_w)
    var residual2: DeviceBuffer[DType.float32]
    if fuse_addnorm:
        # G052: the suffix-8 norm and the first residual
        # add as one launch.
        residual2 = _residual_add_norm_buf(
            rt,
            out_proj,
            residual,
            cfg.hidden,
            _norm_buffer(weights, cpu_model, layer, 8, cfg.hidden),
            cfg.hidden,
            POST_NORM_EPS,
        )
        rt.release_f32(out_proj^, cfg.hidden)
        rt.release_f32(residual^, cfg.hidden)
    else:
        var out = _rms_norm_buf(
            rt,
            out_proj,
            cfg.hidden,
            _norm_buffer(weights, cpu_model, layer, 8, cfg.hidden),
            cfg.hidden,
            POST_NORM_EPS,
        )
        rt.release_f32(out_proj^, cfg.hidden)
        residual2 = _residual_add_buf(rt, residual, out, cfg.hidden)
        rt.release_f32(residual^, cfg.hidden)
        rt.release_f32(out^, cfg.hidden)
    var h2 = _rms_norm_buf(
        rt,
        residual2,
        cfg.hidden,
        _norm_buffer(weights, cpu_model, layer, 9, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var gate_ffn: DeviceBuffer[DType.float32]
    var up_ffn: DeviceBuffer[DType.float32]
    if fuse_gate_up:
        var pair = _proj_gate_up_buf(
            rt, weights, cpu_model, layer, h2, cfg.hidden, wave32
        )
        gate_ffn = pair.gate
        up_ffn = pair.up
    else:
        gate_ffn = _proj_layer_buf(
            rt, weights, cpu_model, layer, 10, h2, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
        )
        up_ffn = _proj_layer_buf(
            rt, weights, cpu_model, layer, 11, h2, cfg.hidden, wave32, gemv_vdr, gemv_q6k_r2
        )
    rt.release_f32(h2^, cfg.hidden)
    var act = _swiglu_buf(rt, gate_ffn, up_ffn, ffn_w)
    rt.release_f32(gate_ffn^, ffn_w)
    rt.release_f32(up_ffn^, ffn_w)
    var ffn_proj = _proj_layer_buf(
        rt, weights, cpu_model, layer, 12, act, ffn_w, wave32, gemv_vdr, gemv_q6k_r2
    )
    rt.release_f32(act^, ffn_w)
    var result: DeviceBuffer[DType.float32]
    if fuse_addnorm:
        # G052: the suffix-13 norm and the second
        # residual add as one launch.
        result = _residual_add_norm_buf(
            rt,
            ffn_proj,
            residual2,
            cfg.hidden,
            _norm_buffer(weights, cpu_model, layer, 13, cfg.hidden),
            cfg.hidden,
            POST_NORM_EPS,
        )
        rt.release_f32(ffn_proj^, cfg.hidden)
        rt.release_f32(residual2^, cfg.hidden)
    else:
        var ffn = _rms_norm_buf(
            rt,
            ffn_proj,
            cfg.hidden,
            _norm_buffer(weights, cpu_model, layer, 13, cfg.hidden),
            cfg.hidden,
            POST_NORM_EPS,
        )
        rt.release_f32(ffn_proj^, cfg.hidden)
        result = _residual_add_buf(rt, residual2, ffn, cfg.hidden)
        rt.release_f32(residual2^, cfg.hidden)
        rt.release_f32(ffn^, cfg.hidden)
    return result^


def gpu_layer_step_cfg[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    layer: Int,
    position: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    wave32: Bool = False,
    fuse_gate_up: Bool = False,
    fuse_qkv: Bool = False,
    fuse_qkv_mixed_v: Bool = False,
    gemv_vdr: Bool = False,
    gemv_q6k_r2: Bool = False,
    fuse_qkv_vdr: Bool = False,
    attn_reduce_tree: Bool = False,
    fuse_addnorm: Bool = False,
    attn_ring_direct: Bool = False,
    attn_widen: Bool = False,
) raises -> List[Float32]:
    """One token's hidden row through one layer, activations
    RESIDENT on device across the whole layer (Wave D): the
    input row uploads once, every intermediate (residual
    stream, norm outputs, Q/K/V, gated attention, MLP rows)
    stays a device buffer, the KV append is device-to-device,
    and the output row downloads once. Statement for
    statement the CPU layer_step, same kernels in the same
    order as the hostchain step. Windowed layers run PAST
    the window here: the KV ring wraps (B1 semantics) and
    attention reads through the visible-order gather.
    Wave F: the body is gpu_layer_step_buf's; this wrapper
    keeps the host-row surface (upload, chain, download) the
    Wave D proofs and the trait step are written against."""
    var prof = debug_enabled()
    var prof_t0 = perf_counter_ns()
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if len(x) != cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: layer input has "
            + String(len(x))
            + " elements, hidden is "
            + String(cfg.hidden)
        )
    if position < 0:
        raise Error(
            "gpu_layer_bad_shape: position must be >= 0, got "
            + String(position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    var x_dev = rt.acquire_f32(cfg.hidden)
    var host = rt.ctx.enqueue_create_host_buffer[DType.float32](cfg.hidden)
    for i in range(cfg.hidden):
        host[i] = x[i]
    rt.ctx.enqueue_copy(src_buf=host, dst_buf=x_dev)
    var result = gpu_layer_step_buf(
        rt,
        weights,
        kv,
        cpu_model,
        x_dev^,
        layer,
        position,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        wave32,
        fuse_gate_up,
        fuse_qkv,
        fuse_qkv_mixed_v,
        gemv_vdr,
        gemv_q6k_r2,
        fuse_qkv_vdr,
        attn_reduce_tree,
        fuse_addnorm,
        attn_ring_direct,
        attn_widen,
    )
    var layer_out = download_f32(rt, result, cfg.hidden)
    rt.release_f32(result^, cfg.hidden)
    if prof:
        # PROFILE_LAYER (Wave E lane E2, MOJO_ENGINE_DEBUG
        # gated): wall time of one resident layer step. The
        # download above synchronizes the queue, so the
        # interval covers every launch of the layer; the one
        # print per layer lands between layers (inside the
        # NEXT layer's interval, a sub-1% bias at ~1 ms
        # layers, stated in the lane note). When the seam is
        # off this is two getenv-class checks and no other
        # behavior change.
        print(
            "PROFILE_LAYER layer="
            + String(layer)
            + " position="
            + String(position)
            + " sliding="
            + String(1 if sliding else 0)
            + " wall_us="
            + String(Int(perf_counter_ns() - prof_t0) // 1000)
        )
    return layer_out^


def gpu_layer_step_resident[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    layer: Int,
    position: Int,
) raises -> List[Float32]:
    """The resident chain with the config-default attention
    knobs (Lane D4's entry point; the body lives in
    gpu_layer_step_cfg)."""
    return gpu_layer_step_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        x,
        layer,
        position,
        DEFAULT_ATTN_TILE_POSITIONS,
        DEFAULT_ATTN_MAX_SPLITS,
        DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    )


def _ffn_width(cpu_model: GlimmerModel, layer: Int) -> Int:
    """The FFN intermediate width: the ffn_gate slot's rows
    (suffix 10), the width gate/up produce and down consumes.
    """
    var idx = layer * LAYER_SUFFIX_COUNT + 10
    return cpu_model.layer_weights[idx].rows


def gpu_layer_step[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    layer: Int,
    position: Int,
) raises -> List[Float32]:
    """One token's hidden row through one layer on device.
    Wave D: the resident chain (gpu_layer_step_cfg's body,
    with the config-default attention knobs here); the
    Wave C hostchain survives above as the A/B baseline.
    """
    return gpu_layer_step_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        x,
        layer,
        position,
        DEFAULT_ATTN_TILE_POSITIONS,
        DEFAULT_ATTN_MAX_SPLITS,
        DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    )
