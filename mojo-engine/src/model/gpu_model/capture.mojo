# gpu_model/capture.mojo - the block-capture method
# bodies of GpuGlimmerModel as free functions over the
# model state (cycle-2 fix G063 split; the struct's
# one-line methods in open.mojo delegate here).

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

comptime _CAPTURE_ROW_THREADS = 256

def _forward_block_capturing_device_core_impl(
    mut model: GpuGlimmerModel,
    tokens: List[Int],
    capture_layers: List[Int],
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> Tuple[List[Float32], List[Float32]]:
    """The shared body of the two device capturing
    forwards: validate, embed, run the verify layer
    stack, and return (final hidden rows [T][hidden],
    captures [layers][T][hidden]). The finishes differ
    only in how the logits leave the device (Wave P2):
    forward_block_capturing_device downloads the full
    [T][vocab] logits; forward_block_capturing_argmax_
    device reduces them on device."""
    var cfg = model.cpu.cfg.copy()
    if len(tokens) == 0:
        raise Error(
            "model_empty_block: forward_block_capturing_device got"
            " no tokens"
        )
    for ci in range(len(capture_layers)):
        if capture_layers[ci] < 0 or capture_layers[ci] >= cfg.layers:
            raise Error(
                "model_capture_layer_out_of_range: layer "
                + String(capture_layers[ci])
                + " outside the stack of "
                + String(cfg.layers)
            )
    _ = verify_check_t(len(tokens), verify_min_t, verify_max_t)
    var batch = len(tokens)
    var start = model.kv_next_position()
    for i in range(batch):
        if tokens[i] < 0 or tokens[i] >= cfg.vocab:
            raise Error(
                "gpu_model_bad_token: token id "
                + String(tokens[i])
                + " outside vocab "
                + String(cfg.vocab)
            )
    var x = List[Float32](capacity=batch * cfg.hidden)
    x.resize(batch * cfg.hidden, Float32(0.0))
    for i in range(batch):
        var row = gpu_embed_token(model.rt, model.weights, tokens[i])
        for j in range(cfg.hidden):
            x[i * cfg.hidden + j] = row[j]
    x = model._plain_rms_norm_batch(x, batch, cfg.rms_eps)
    var captures = List[Float32](
        capacity=len(capture_layers) * batch * cfg.hidden
    )
    captures.resize(
        len(capture_layers) * batch * cfg.hidden, Float32(0.0)
    )
    for layer in range(cfg.layers):
        var ci = spec_capture_layer_index(capture_layers, layer)
        if ci >= 0:
            var dst = ci * batch * cfg.hidden
            for i in range(batch * cfg.hidden):
                captures[dst + i] = x[i]
        if model.cache_dtype == "bf16":
            x = gpu_layer_step_verify(
                model.rt,
                model.weights,
                model.kv_bf16,
                model.cpu,
                x,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
            )
        elif model.cache_dtype == "f16":
            x = gpu_layer_step_verify(
                model.rt,
                model.weights,
                model.kv_f16,
                model.cpu,
                x,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
            )
        elif model.cache_dtype == "fp8":
            x = gpu_layer_step_verify(
                model.rt,
                model.weights,
                model.kv_fp8,
                model.cpu,
                x,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
            )
        else:
            x = gpu_layer_step_verify(
                model.rt,
                model.weights,
                model.kv,
                model.cpu,
                x,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
            )
    _ = log_debug(
        "model.verify.device",
        "block tokens="
        + String(batch)
        + " base="
        + String(start)
        + " capture_layers="
        + String(len(capture_layers)),
    )
    return (x^, captures^)


def _forward_block_capturing_device_core_resident_impl(
    mut model: GpuGlimmerModel,
    tokens: List[Int],
    capture_layers: List[Int],
    verify_min_t: Int,
    verify_max_t: Int,
    mut captures_out: List[Float32],
) raises -> DeviceBuffer[DType.float32]:
    """The RESIDENT shared body of the two capturing
    forwards (Beat-It Wave 10): the host core's stages
    with the block living on device end to end - one
    embedding gather launch (gpu_embed_batch_device)
    instead of the per-token host loop, the plain
    embedding norm on device, one
    gpu_layer_step_verify_buf per layer instead of
    the host-chained step (one upload/download pair
    per layer),
    the captures staged into a device buffer with row
    copies at each captured layer's input point and
    downloaded ONCE at the end, and the final hidden
    block returned still on device for the caller's
    finish. Every stage is the host core's own kernel
    over the same values, and Float32 copies are
    exact, so the returned block and captures are
    bit-identical to the host core's; the wave-10
    device proof holds the two routes to exactly
    that. Validation matches the host core's
    refusals, checked for the whole block before any
    device work."""
    var cfg = model.cpu.cfg.copy()
    if len(tokens) == 0:
        raise Error(
            "model_empty_block: forward_block_capturing_device got"
            " no tokens"
        )
    for ci in range(len(capture_layers)):
        if capture_layers[ci] < 0 or capture_layers[ci] >= cfg.layers:
            raise Error(
                "model_capture_layer_out_of_range: layer "
                + String(capture_layers[ci])
                + " outside the stack of "
                + String(cfg.layers)
            )
    _ = verify_check_t(len(tokens), verify_min_t, verify_max_t)
    var batch = len(tokens)
    var start = model.kv_next_position()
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
    var cap_len = len(capture_layers) * batch * cfg.hidden
    var cap_buf = create_zero_f32(
        model.rt, cap_len if cap_len > 0 else 1
    )
    for layer in range(cfg.layers):
        var ci = spec_capture_layer_index(capture_layers, layer)
        if ci >= 0:
            for i in range(batch):
                model.rt.ctx.enqueue_function[kv_row_copy_kernel](
                    cap_buf,
                    x,
                    Int32(cfg.hidden),
                    Int32((ci * batch + i) * cfg.hidden),
                    Int32(i * cfg.hidden),
                    grid_dim=1,
                    block_dim=_CAPTURE_ROW_THREADS,
                )
        if model.cache_dtype == "bf16":
            x = gpu_layer_step_verify_buf(
                model.rt,
                model.weights,
                model.kv_bf16,
                model.cpu,
                x^,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
                True,
                model.verify_rope_scalar_pos,
            )
        elif model.cache_dtype == "f16":
            x = gpu_layer_step_verify_buf(
                model.rt,
                model.weights,
                model.kv_f16,
                model.cpu,
                x^,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
                True,
                model.verify_rope_scalar_pos,
            )
        elif model.cache_dtype == "fp8":
            x = gpu_layer_step_verify_buf(
                model.rt,
                model.weights,
                model.kv_fp8,
                model.cpu,
                x^,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
                True,
                model.verify_rope_scalar_pos,
            )
        else:
            x = gpu_layer_step_verify_buf(
                model.rt,
                model.weights,
                model.kv,
                model.cpu,
                x^,
                batch,
                layer,
                start,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                verify_min_t,
                verify_max_t,
                True,
                model.verify_rope_scalar_pos,
            )
    if cap_len > 0:
        captures_out = download_f32(model.rt, cap_buf, cap_len)
    _ = log_debug(
        "model.verify.device",
        "block resident tokens="
        + String(batch)
        + " base="
        + String(start)
        + " capture_layers="
        + String(len(capture_layers)),
    )
    return x^


def forward_block_capturing_device_impl(
    mut model: GpuGlimmerModel,
    tokens: List[Int],
    capture_layers: List[Int],
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> Tuple[List[Float32], List[Float32]]:
    """The speculative verify/prefill forward ON DEVICE
    (Wave GPU-SPEC): forward `tokens` as one block from
    the device cache's next position, returning (logits,
    captures) in GlimmerModel.forward_block_capturing's
    exact layouts (see spec/gpu_verify.mojo for the
    construction, including its route past a sliding
    layer's window wrap). The block width is gated by the
    verify class's T validator (spec_verify_t_out_of_
    range) before any device work; the embedding stage
    is prefill_batch's (per-token rows + the plain batch
    norm), the layer stack is the verify layer step, the
    finish is the verify logits chain. Capture rows are
    the layer INPUT rows, read off the host-side batch
    exactly where the batch path holds them, so the
    captures are the same values the CPU forward
    captures, up to device arithmetic.

    Beat-It Wave 10: with the resident route on
    (verify_resident), the core is the resident one
    and the finish is verify_logits_buf_device over
    its device block; the outputs are bit-identical
    to the host-chained route's."""
    if model.verify_resident:
        var captures = List[Float32]()
        var hidden = model._forward_block_capturing_device_core_resident(
            tokens, capture_layers, verify_min_t, verify_max_t, captures
        )
        var rlogits = verify_logits_buf_device(
            model.rt,
            model.weights,
            model.cpu,
            hidden^,
            len(tokens),
            verify_min_t,
            verify_max_t,
        )
        return (rlogits^, captures^)
    var core = model._forward_block_capturing_device_core(
        tokens, capture_layers, verify_min_t, verify_max_t
    )
    var logits = verify_logits_device(
        model.rt,
        model.weights,
        model.cpu,
        core[0],
        len(tokens),
        verify_min_t,
        verify_max_t,
    )
    return (logits^, core[1].copy())


def forward_block_capturing_argmax_device_impl(
    mut model: GpuGlimmerModel,
    tokens: List[Int],
    capture_layers: List[Int],
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> Tuple[List[Int], List[Float32]]:
    """Wave P2: the capturing forward with the greedy
    finish - (per-row target argmax, captures) instead
    of (full logits, captures). The device argmax
    equals spec_argmax_row exactly (see
    spec/gpu_argmax.mojo), so the greedy correction
    walk sees the same targets while the [T][vocab]
    logits block never leaves the device. The sampled
    walk keeps forward_block_capturing_device: it
    consumes the full distributions.

    Beat-It Wave 10: with the resident route on
    (verify_resident), the core is the resident one
    and the finish is verify_logits_argmax_buf_
    device over its device block; the argmaxes are
    the host-chained route's exactly."""
    if model.verify_resident:
        var captures = List[Float32]()
        var hidden = model._forward_block_capturing_device_core_resident(
            tokens, capture_layers, verify_min_t, verify_max_t, captures
        )
        var rargmaxes = verify_logits_argmax_buf_device(
            model.rt,
            model.weights,
            model.cpu,
            hidden^,
            len(tokens),
            verify_min_t,
            verify_max_t,
        )
        return (rargmaxes^, captures^)
    var core = model._forward_block_capturing_device_core(
        tokens, capture_layers, verify_min_t, verify_max_t
    )
    var argmaxes = verify_logits_argmax_device(
        model.rt,
        model.weights,
        model.cpu,
        core[0],
        len(tokens),
        verify_min_t,
        verify_max_t,
    )
    return (argmaxes^, core[1].copy())

