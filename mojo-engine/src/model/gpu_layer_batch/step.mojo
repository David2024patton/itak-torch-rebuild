# gpu_layer_batch/step.mojo - the public surface: the batched layer steps.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Names and signatures frozen; the steps delegate to the slices above.
#

from attention.attention import (
    attn_split_count,
    attn_validate_tile,
)
from attention.upstream_bf16 import (
    attention_upstream_check_store,
    attention_upstream_check_window,
    gpu_layer_check_attention_upstream,
)
from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
)
from diag import log_debug
from gpu.context import (
    GpuRuntime,
    download_f32,
    upload_f32,
)
from gpu.kv_store import DeviceKvStore
from gpu.weights import DeviceWeights
from max.gpu.host import DeviceBuffer
from model.gpu_layer_batch.attn_gqa import (
    gpu_layer_check_attention_gqa,
)
from model.gpu_layer_batch.attn_splitdot import (
    gpu_layer_check_attention_gqa_splitdot,
)
from model.gpu_layer_batch.helpers import batch_attention_stored
from model.gpu_layer_batch.resident import (
    _attention_batch_tiled_buf,
    _attn_gate_buf_batch,
    _batch_ffn_width,
    _kv_append_batch_device,
    _norm_buffer_batch,
    _proj_layer_buf_batch,
    _residual_add_buf_batch,
    _rms_norm_buf_batch,
    _rope_buf_batch,
    _swiglu_buf_batch,
)
from model.model import (
    GlimmerModel,
    POST_NORM_EPS,
)




# ---- public surface ------------------------------------------


def gpu_layer_step_batch_buf_cfg[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    var x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    prefill_wmma: Bool = False,
    prefill_wmma_wide: Bool = False,
    prefill_dequant_f16: Bool = False,
    prefill_dequant_f16_big: Bool = False,
    prefill_dequant_f16_fast: Bool = False,
    prefill_dequant_f16_dbuf: Bool = False,
    prefill_attn_gqa: Bool = False,
    prefill_kv_append_batch: Bool = False,
    prefill_dequant_f16_arena: Bool = False,
    prefill_attn_gqa_splitdot: Bool = False,
    prefill_attn_upstream_bf16: Bool = False,
    upstream_scratch_pooled: Bool = False,
    prefill_blockdecode: Bool = False,
    prefill_wmma_hdrcache: Bool = False,
    attn_ring_direct: Bool = False,
    prefill_dequant_f16_cache: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """A batch of prompt rows through one layer, RESIDENT
    at both boundaries (Beat-It Wave 6): the input batch
    arrives as a device buffer and the output batch
    leaves as one, where gpu_layer_step_batch_cfg
    uploads a host list in and downloads a host list out
    at every layer. This function is the one body both
    forms share, statement for statement - the same launches in the
    same order over the same values (an upload/download
    round trip copies Float32 exactly), so the two
    forms' outputs are bit-identical; the wave-6 device
    proof holds them to exactly that. The caller owns
    the returned buffer and guarantees x_buf holds
    batch*hidden elements (the cfg form's host-length
    check has no device twin; every other validation
    below is the cfg form's own). Positions are
    start_position .. start_position + batch - 1."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if batch <= 0:
        raise Error(
            "gpu_layer_bad_shape: layer batch must be"
            " positive, got "
            + String(batch)
        )
    if start_position < 0:
        raise Error(
            "gpu_layer_bad_shape: start position must be >= 0, got "
            + String(start_position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    if sliding and start_position + batch - 1 >= kind.window:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " batch positions "
            + String(start_position)
            + ".."
            + String(start_position + batch - 1)
            + " would wrap its window "
            + String(kind.window)
            + "; the CPU path is the fallback beyond the window (Wave C limit)"
        )
    # The attention knobs gate BEFORE any KV append, so a
    # bad knob refuses without mutating the cache (the
    # resident step validates inside its attention launch,
    # after its single append; a batch appends batch rows,
    # so the batch step checks up front instead).
    attn_validate_tile(attn_tile)
    _ = attn_split_count(
        batch_attention_stored(start_position, batch - 1),
        attn_split_span,
        attn_max_splits,
    )
    if prefill_attn_upstream_bf16:
        # Pathways Stage 1 Half B: the upstream route's
        # gates join the pre-append gate - its geometry
        # and its store law refuse here, before the
        # batch's rows land, like every knob above.
        gpu_layer_check_attention_upstream(
            cfg.q_heads, cfg.kv_heads, cfg.head_dim
        )
        attention_upstream_check_store(kv.cache_dtype())
        # Cycle-1 fix L3: the route's window gate joins
        # them (it fired inside the route, after the
        # append, until now).
        attention_upstream_check_window(kind)
    if prefill_attn_gqa or prefill_attn_gqa_splitdot:
        # Cycle-1 fix L3: the grouped routes' geometry
        # gates join the pre-append gate - they fired
        # inside _attention_batch_tiled_buf, after the
        # batch's rows had already landed in the cache,
        # so a refusing configuration still committed
        # its prompt's KV rows.
        gpu_layer_check_attention_gqa(
            cfg.q_heads, cfg.kv_heads, cfg.head_dim
        )
    if prefill_attn_gqa_splitdot:
        gpu_layer_check_attention_gqa_splitdot(attn_tile)
    _ = log_debug(
        "gpu.layer",
        "step_batch resident layer="
        + String(layer)
        + " start="
        + String(start_position)
        + " batch="
        + String(batch),
    )
    var qkv_w = cfg.kv_heads * cfg.head_dim
    var q_w = cfg.q_heads * cfg.head_dim
    var ffn_w = _batch_ffn_width(cpu_model, layer)
    var residual = x_buf^
    var h = _rms_norm_buf_batch(
        rt,
        residual,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 0, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var q = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 1, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    var k = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 2, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    var v = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 3, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    q = _rms_norm_buf_batch(
        rt,
        q,
        batch * q_w,
        _norm_buffer_batch(weights, cpu_model, layer, 4, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    k = _rms_norm_buf_batch(
        rt,
        k,
        batch * qkv_w,
        _norm_buffer_batch(weights, cpu_model, layer, 5, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    var q_for_attn = q.copy()
    if sliding:
        k = _rope_buf_batch(
            rt,
            k,
            batch * qkv_w,
            batch,
            cfg.kv_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
        )
        q_for_attn = _rope_buf_batch(
            rt,
            q,
            batch * q_w,
            batch,
            cfg.q_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
        )
    _kv_append_batch_device(
        rt, kv, layer, k, v, batch, start_position, prefill_kv_append_batch
    )
    var attn = _attention_batch_tiled_buf(
        rt,
        kv,
        layer,
        q_for_attn,
        batch,
        start_position,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        prefill_attn_gqa,
        prefill_attn_gqa_splitdot,
        prefill_attn_upstream_bf16,
        upstream_scratch_pooled,
        attn_ring_direct,
    )
    var gate = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 7, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    var gated = _attn_gate_buf_batch(rt, attn, gate, batch * q_w)
    var out = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 6, gated, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    out = _rms_norm_buf_batch(
        rt,
        out,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 8, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    var residual2 = _residual_add_buf_batch(
        rt, residual, out, batch * cfg.hidden
    )
    var h2 = _rms_norm_buf_batch(
        rt,
        residual2,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 9, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var gate_ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 10, h2, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    var up_ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 11, h2, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    var act = _swiglu_buf_batch(rt, gate_ffn, up_ffn, batch * ffn_w)
    var ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 12, act, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena, prefill_blockdecode, prefill_wmma_hdrcache, prefill_dequant_f16_cache
    )
    ffn = _rms_norm_buf_batch(
        rt,
        ffn,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 13, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    var result = _residual_add_buf_batch(rt, residual2, ffn, batch * cfg.hidden)
    return result^


def gpu_layer_step_batch_cfg[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    prefill_wmma: Bool = False,
    prefill_wmma_wide: Bool = False,
    prefill_dequant_f16: Bool = False,
    prefill_dequant_f16_big: Bool = False,
    prefill_dequant_f16_fast: Bool = False,
    prefill_dequant_f16_dbuf: Bool = False,
    prefill_attn_gqa: Bool = False,
    prefill_kv_append_batch: Bool = False,
    prefill_dequant_f16_arena: Bool = False,
    prefill_attn_gqa_splitdot: Bool = False,
    prefill_attn_upstream_bf16: Bool = False,
    upstream_scratch_pooled: Bool = False,
    prefill_blockdecode: Bool = False,
    prefill_wmma_hdrcache: Bool = False,
    attn_ring_direct: Bool = False,
    prefill_dequant_f16_cache: Bool = False,
) raises -> List[Float32]:
    """A batch of prompt rows through one layer on device,
    activations RESIDENT across the layer's ops and the
    batched tiled split-KV attention (see the module
    header). Positions are start_position ..
    start_position + batch - 1. Statement for statement
    gpu_layer_step_cfg per element. Beat-It Wave 6: the
    body lives in gpu_layer_step_batch_buf_cfg; this form
    is its host wrapper (upload, resident step, download),
    exactly as gpu_embed_token wraps
    gpu_embed_token_device."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if batch <= 0 or len(x) != batch * cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: layer batch input has "
            + String(len(x))
            + " elements, expected batch*hidden "
            + String(batch * cfg.hidden)
        )
    if start_position < 0:
        raise Error(
            "gpu_layer_bad_shape: start position must be >= 0, got "
            + String(start_position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    if sliding and start_position + batch - 1 >= kind.window:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " batch positions "
            + String(start_position)
            + ".."
            + String(start_position + batch - 1)
            + " would wrap its window "
            + String(kind.window)
            + "; the CPU path is the fallback beyond the window (Wave C limit)"
        )
    # The attention knobs gate BEFORE any KV append, so a
    # bad knob refuses without mutating the cache (the
    # resident step validates inside its attention launch,
    # after its single append; a batch appends batch rows,
    # so the batch step checks up front instead).
    attn_validate_tile(attn_tile)
    _ = attn_split_count(
        batch_attention_stored(start_position, batch - 1),
        attn_split_span,
        attn_max_splits,
    )
    if prefill_attn_upstream_bf16:
        # Pathways Stage 1 Half B: the upstream route's
        # gates join the pre-append gate - its geometry
        # and its store law refuse here, before the
        # batch's rows land, like every knob above.
        gpu_layer_check_attention_upstream(
            cfg.q_heads, cfg.kv_heads, cfg.head_dim
        )
        attention_upstream_check_store(kv.cache_dtype())
    var result = gpu_layer_step_batch_buf_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        upload_f32(rt, x),
        batch,
        layer,
        start_position,
        tiled_min_batch,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        prefill_wmma,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        prefill_attn_gqa_splitdot,
        prefill_attn_upstream_bf16,
        upstream_scratch_pooled,
        prefill_blockdecode,
        prefill_wmma_hdrcache,
        attn_ring_direct,
        prefill_dequant_f16_cache,
    )
    return download_f32(rt, result, batch * cfg.hidden)


def gpu_layer_step_batch[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
) raises -> List[Float32]:
    """The batch step with the config-default attention
    knobs (the Wave D signature, kept for its existing
    callers); the body lives in gpu_layer_step_batch_cfg."""
    return gpu_layer_step_batch_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        x,
        batch,
        layer,
        start_position,
        tiled_min_batch,
        DEFAULT_ATTN_TILE_POSITIONS,
        DEFAULT_ATTN_MAX_SPLITS,
        DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    )
