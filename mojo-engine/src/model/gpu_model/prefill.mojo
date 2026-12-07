# gpu_model/prefill.mojo - the prefill method bodies
# of GpuGlimmerModel as free functions over the model
# state (cycle-2 fix G063 split; the struct's one-line
# methods in open.mojo delegate here).

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    DEFAULT_GEMM_TILED_MIN_BATCH,
    DEFAULT_GPU_BUDGET_BYTES,
    DEFAULT_PREFILL_BATCH_MIN_TOKENS,
    DEFAULT_PREFILL_GEMM_MIN_BATCH,
    prefill_uses_batch,
)
from max.gpu.host import DeviceBuffer

from diag import log_debug
from generate.generate import ForwardModel, ResidentForwardModel
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from gpu.device_kv import DeviceKvCache, kv_row_copy_kernel
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from gpu.kv_checkpoint_route import DeviceKvCheckpointRoute
from gpu.kv_store import cache_store_route_refusal
from attention.upstream_bf16 import attention_upstream_check_store
from gpu.weights import DeviceWeights
from model.gpu_layer import (
    gpu_layer_step_buf,
    gpu_layer_step_cfg,
    gpu_logits,
    gpu_logits_buf,
)
from kernels.verify_gemv.verify_gemv import verify_check_t
from model.gpu_layer_batch import (
    gpu_layer_step_batch_cfg,
    gpu_layer_step_batch_buf_cfg,
    batch_row_slice,
)
from model.model import GlimmerModel
from ops.gpu_embedding import (
    gpu_embed_token,
    gpu_embed_token_device,
    gpu_embed_batch_device,
)
from ops.rms_norm import RMS_THREADS, rms_norm_kernel
from spec.gpu_verify import (
    gpu_layer_step_verify,
    gpu_layer_step_verify_buf,
    spec_capture_layer_index,
    verify_logits_argmax_buf_device,
    verify_logits_argmax_device,
    verify_logits_buf_device,
    verify_logits_device,
)

# The capture staging copies' block width (Beat-It
# Wave 10): kv_row_copy_kernel strides the row from one
# block; 256 is the device KV module's own _KV_BLOCK
# width, the same choice spec/gpu_verify.mojo makes for
# its row copies.
from model.gpu_model.open import GpuGlimmerModel

comptime _PREFILL_ROW_THREADS = 256

def _plain_rms_norm_batch_impl(
    mut model: GpuGlimmerModel, x: List[Float32], batch: Int, eps: Float32
) raises -> List[Float32]:
    """The embedding norm over a flat batch: rms_norm_kernel
    with a ones weight row, grid = batch rows. The batched
    twin of _plain_rms_norm (same arithmetic per row)."""
    var cfg = model.cpu.cfg.copy()
    var n = cfg.hidden
    if len(x) != batch * n or batch <= 0:
        raise Error(
            "gpu_model_bad_shape: embedding norm batch has "
            + String(len(x))
            + " elements, expected "
            + String(batch * n)
        )
    var ones = List[Float32](capacity=n)
    ones.resize(n, Float32(1.0))
    var x_dev = upload_f32(model.rt, x)
    var w_dev = upload_f32(model.rt, ones)
    var y_dev = model.rt.ctx.enqueue_create_buffer[DType.float32](len(x))
    model.rt.ctx.enqueue_function[rms_norm_kernel](
        x_dev,
        w_dev,
        y_dev,
        Int32(n),
        eps,
        grid_dim=batch,
        block_dim=RMS_THREADS,
    )
    model.rt.ctx.synchronize()
    return download_f32(model.rt, y_dev, len(x))


def _plain_rms_norm_batch_device_impl(
    mut model: GpuGlimmerModel,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    """The embedding norm over a RESIDENT flat batch
    (Beat-It Wave 6): _plain_rms_norm_batch's own
    launch - rms_norm_kernel, grid = batch rows, the
    ones weight row - over a device buffer, with the
    resident ones row (_embed_ones) standing in for
    the host version's per-call upload of the same
    ones. Same kernel, same grid, same values: the
    outputs are bit-identical. No synchronize: the
    queue orders the launch against the chain that
    consumes the result."""
    var cfg = model.cpu.cfg.copy()
    var n = cfg.hidden
    if batch <= 0:
        raise Error(
            "gpu_model_bad_shape: embedding norm batch must be"
            " positive, got "
            + String(batch)
        )
    var y_dev = model.rt.ctx.enqueue_create_buffer[DType.float32](
        batch * n
    )
    model.rt.ctx.enqueue_function[rms_norm_kernel](
        x_buf,
        model._embed_ones(),
        y_dev,
        Int32(n),
        eps,
        grid_dim=batch,
        block_dim=RMS_THREADS,
    )
    return y_dev^


def prefill_batch_resident_impl(
    mut model: GpuGlimmerModel, tokens: List[Int], start_position: Int
) raises -> List[Float32]:
    """Batched prefill, FULLY DEVICE-RESIDENT
    (Beat-It Wave 6): prefill_batch's stages with the
    batch living on device end to end - one embedding
    gather launch (gpu_embed_batch_device) instead of
    the per-token loop, the plain embedding norm on
    device, one gpu_layer_step_batch_buf_cfg per
    layer instead of the host-chained step, and ONE
    download of the finished batch's last row (copied
    device-side into a hidden-sized buffer first),
    where prefill_batch's chain crosses to the host at
    every stage boundary (52 synchronizing downloads
    in the layer loop alone). Every stage is the
    host route's own kernel over the same values, and
    Float32 copies are exact, so the returned last
    row is bit-identical to prefill_batch's; the
    wave-6 device proof holds the two routes to
    exactly that. Validation matches prefill_batch's
    refusals, checked for the whole batch before any
    device work. With captures enabled the post-norm
    batch downloads once for the capture point, as in
    prefill_batch; the capture is the only extra
    crossing, and only in capture mode."""
    var cfg = model.cpu.cfg.copy()
    var batch = len(tokens)
    if batch == 0:
        raise Error("gpu_model_bad_shape: prefill batch is empty")
    if start_position < 0:
        raise Error(
            "gpu_model_bad_shape: negative start position "
            + String(start_position)
        )
    for i in range(batch):
        if tokens[i] < 0 or tokens[i] >= cfg.vocab:
            raise Error(
                "gpu_model_bad_token: token id "
                + String(tokens[i])
                + " outside vocab "
                + String(cfg.vocab)
            )
    var x = gpu_embed_batch_device(model.rt, model.weights, tokens)
    x = model._plain_rms_norm_batch_device(x, batch, cfg.rms_eps)
    if model.cpu.capture_enabled:
        var host_batch = download_f32(
            model.rt, x, batch * cfg.hidden
        )
        model.cpu.capture_embed = batch_row_slice(
            host_batch, batch - 1, cfg.hidden
        )
    for layer in range(cfg.layers):
        if model.cache_dtype == "bf16":
            x = gpu_layer_step_batch_buf_cfg(
                model.rt,
                model.weights,
                model.kv_bf16,
                model.cpu,
                x^,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                model.prefill_attn_upstream_bf16,
                model.upstream_scratch_pooled,
                model.gemm_blockdecode,
                model.prefill_wmma_hdrcache,
                model.attn_ring_direct,
                model.prefill_dequant_f16_cache,
            )
        elif model.cache_dtype == "f16":
            x = gpu_layer_step_batch_buf_cfg(
                model.rt,
                model.weights,
                model.kv_f16,
                model.cpu,
                x^,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                prefill_attn_upstream_bf16=model.prefill_attn_upstream_bf16,
                upstream_scratch_pooled=model.upstream_scratch_pooled,
                prefill_blockdecode=model.gemm_blockdecode,
                prefill_wmma_hdrcache=model.prefill_wmma_hdrcache,
                attn_ring_direct=model.attn_ring_direct,
                prefill_dequant_f16_cache=model.prefill_dequant_f16_cache,
            )
        elif model.cache_dtype == "fp8":
            x = gpu_layer_step_batch_buf_cfg(
                model.rt,
                model.weights,
                model.kv_fp8,
                model.cpu,
                x^,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                prefill_attn_upstream_bf16=model.prefill_attn_upstream_bf16,
                upstream_scratch_pooled=model.upstream_scratch_pooled,
                prefill_blockdecode=model.gemm_blockdecode,
                prefill_wmma_hdrcache=model.prefill_wmma_hdrcache,
                attn_ring_direct=model.attn_ring_direct,
                prefill_dequant_f16_cache=model.prefill_dequant_f16_cache,
            )
        else:
            x = gpu_layer_step_batch_buf_cfg(
                model.rt,
                model.weights,
                model.kv,
                model.cpu,
                x^,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                model.prefill_attn_upstream_bf16,
                model.upstream_scratch_pooled,
                model.gemm_blockdecode,
                model.prefill_wmma_hdrcache,
                model.attn_ring_direct,
                model.prefill_dequant_f16_cache,
            )
    # Cycle-3 fix G316: only the last row is returned,
    # so copy it device-side into a hidden-sized pooled
    # buffer and download only that row, instead of
    # moving the whole [batch][hidden] block over the
    # bus and discarding all but one row of it.
    var last = model.rt.acquire_f32(cfg.hidden)
    model.rt.ctx.enqueue_function[kv_row_copy_kernel](
        last,
        x,
        Int32(cfg.hidden),
        Int32(0),
        Int32((batch - 1) * cfg.hidden),
        grid_dim=1,
        block_dim=_PREFILL_ROW_THREADS,
    )
    var out = download_f32(model.rt, last, cfg.hidden)
    model.rt.release_f32(last^, cfg.hidden)
    _ = log_debug(
        "model",
        "gpu prefill_batch resident tokens="
        + String(batch)
        + " start="
        + String(start_position),
    )
    return out^


def prefill_batch_impl(
    mut model: GpuGlimmerModel, tokens: List[Int], start_position: Int
) raises -> List[Float32]:
    """Batched prefill (Wave D, Lane D1): the whole prompt
    through the stack with GEMM projections, returning the
    LAST hidden row. Per-position semantics are
    gpu_layer_step's, batched by gpu_layer_step_batch:
    embeddings gathered per token (the gather has no
    projection to batch), the plain embedding norm as one
    launch over the flat batch, then one batched layer
    step per layer. Token/position validation matches
    step()'s refusals, checked for the whole batch before
    any device work."""
    var cfg = model.cpu.cfg.copy()
    var batch = len(tokens)
    if batch == 0:
        raise Error("gpu_model_bad_shape: prefill batch is empty")
    if start_position < 0:
        raise Error(
            "gpu_model_bad_shape: negative start position "
            + String(start_position)
        )
    for i in range(batch):
        if tokens[i] < 0 or tokens[i] >= cfg.vocab:
            raise Error(
                "gpu_model_bad_token: token id "
                + String(tokens[i])
                + " outside vocab "
                + String(cfg.vocab)
            )
    if model.prefill_resident:
        # Beat-It Wave 6: the device-resident route -
        # same stages, same values, the batch never
        # leaves the device between them.
        return model.prefill_batch_resident(tokens, start_position)
    var x = List[Float32](capacity=batch * cfg.hidden)
    x.resize(batch * cfg.hidden, Float32(0.0))
    for i in range(batch):
        var row = gpu_embed_token(model.rt, model.weights, tokens[i])
        for j in range(cfg.hidden):
            x[i * cfg.hidden + j] = row[j]
    x = model._plain_rms_norm_batch(x, batch, cfg.rms_eps)
    if model.cpu.capture_enabled:
        model.cpu.capture_embed = batch_row_slice(x, batch - 1, cfg.hidden)
    for layer in range(cfg.layers):
        if model.cache_dtype == "bf16":
            x = gpu_layer_step_batch_cfg(
                model.rt,
                model.weights,
                model.kv_bf16,
                model.cpu,
                x,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                model.prefill_attn_upstream_bf16,
                model.upstream_scratch_pooled,
                model.gemm_blockdecode,
                model.prefill_wmma_hdrcache,
                model.attn_ring_direct,
                model.prefill_dequant_f16_cache,
            )
        elif model.cache_dtype == "f16":
            x = gpu_layer_step_batch_cfg(
                model.rt,
                model.weights,
                model.kv_f16,
                model.cpu,
                x,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                prefill_attn_upstream_bf16=model.prefill_attn_upstream_bf16,
                upstream_scratch_pooled=model.upstream_scratch_pooled,
                prefill_blockdecode=model.gemm_blockdecode,
                prefill_wmma_hdrcache=model.prefill_wmma_hdrcache,
                attn_ring_direct=model.attn_ring_direct,
                prefill_dequant_f16_cache=model.prefill_dequant_f16_cache,
            )
        elif model.cache_dtype == "fp8":
            x = gpu_layer_step_batch_cfg(
                model.rt,
                model.weights,
                model.kv_fp8,
                model.cpu,
                x,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                prefill_attn_upstream_bf16=model.prefill_attn_upstream_bf16,
                upstream_scratch_pooled=model.upstream_scratch_pooled,
                prefill_blockdecode=model.gemm_blockdecode,
                prefill_wmma_hdrcache=model.prefill_wmma_hdrcache,
                attn_ring_direct=model.attn_ring_direct,
                prefill_dequant_f16_cache=model.prefill_dequant_f16_cache,
            )
        else:
            x = gpu_layer_step_batch_cfg(
                model.rt,
                model.weights,
                model.kv,
                model.cpu,
                x,
                batch,
                layer,
                start_position,
                model.gemm_tiled_min_batch,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.prefill_wmma,
                model.prefill_wmma_wide,
                model.prefill_dequant_f16,
                model.prefill_dequant_f16_big,
                model.prefill_dequant_f16_fast,
                model.prefill_dequant_f16_dbuf,
                model.prefill_attn_gqa,
                model.prefill_kv_append_batch,
                model.prefill_dequant_f16_arena,
                model.prefill_attn_gqa_splitdot,
                model.prefill_attn_upstream_bf16,
                model.upstream_scratch_pooled,
                model.gemm_blockdecode,
                model.prefill_wmma_hdrcache,
                model.attn_ring_direct,
                model.prefill_dequant_f16_cache,
            )
    _ = log_debug(
        "model",
        "gpu prefill_batch tokens="
        + String(batch)
        + " start="
        + String(start_position),
    )
    return batch_row_slice(x, batch - 1, cfg.hidden)


def prefill_impl(mut model: GpuGlimmerModel, prompt_ids: List[Int]) raises -> List[Float32]:
    """The ForwardModel prefill seam (Wave D, routing
    rule Wave E): the batched route serves the prompt
    only when its length reaches BOTH the configured
    GEMM minimum batch and the configured batch-route
    minimum token count (config.prefill_uses_batch -
    the measured crossover knob,
    MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS); below either,
    the per-row resident step loop. Both arms start at
    the cache's next position (kv_next_position), so a
    prefill on a non-empty cache continues where the
    cache stands; an empty prompt refuses by name.
    Returns the last hidden row either way."""
    if len(prompt_ids) == 0:
        raise Error("gpu_model_bad_shape: prefill prompt is empty")
    var pos = model.kv_next_position()
    if prefill_uses_batch(
        len(prompt_ids),
        model.prefill_gemm_min_batch,
        model.prefill_batch_min_tokens,
    ):
        return model.prefill_batch(prompt_ids, pos)
    var hidden = model.step(prompt_ids[0], pos)
    for i in range(1, len(prompt_ids)):
        hidden = model.step(prompt_ids[i], pos + i)
    return hidden^


def forward_rows_impl(mut model: GpuGlimmerModel, tokens: List[Int]) raises -> List[Float32]:
    """The token list from layer 0's next device-cache
    position; returns the LAST hidden row. The GPU twin of
    GlimmerModel.forward_rows, present so the runner's
    prefill-measurement construction keeps the identical
    shape on both paths. Wave D: this IS the prefill seam
    (prefill() above) - the measurement now times the
    batched path, and the Wave C per-row path remains
    reachable by raising MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH
    above the prompt length."""
    return model.prefill(tokens)

