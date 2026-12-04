# gpu_model/decode.mojo - the decode method bodies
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

def _plain_rms_norm_impl(
    mut model: GpuGlimmerModel, x: List[Float32], eps: Float32
) raises -> List[Float32]:
    """The CPU step's weightless embedding norm, on device:
    rms_norm_kernel with a ones weight row, grid = 1 row.
    """
    var n = len(x)
    if n == 0:
        raise Error("gpu_model_bad_shape: embedding norm got an empty row")
    var ones = List[Float32](capacity=n)
    ones.resize(n, Float32(1.0))
    var x_dev = upload_f32(model.rt, x)
    var w_dev = upload_f32(model.rt, ones)
    var y_dev = model.rt.ctx.enqueue_create_buffer[DType.float32](n)
    model.rt.ctx.enqueue_function[rms_norm_kernel](
        x_dev,
        w_dev,
        y_dev,
        Int32(n),
        eps,
        grid_dim=1,
        block_dim=RMS_THREADS,
    )
    model.rt.ctx.synchronize()
    return download_f32(model.rt, y_dev, n)


def _embed_ones_impl(mut model: GpuGlimmerModel) raises -> DeviceBuffer[DType.float32]:
    """The resident ones row (hidden floats of 1.0) that
    the plain embedding norm uses as its weight, built and
    uploaded ONCE per model (Wave F; step() used to build
    and upload it on every call). Returns a view; the
    model owns the buffer for its whole life - callers
    must never release it."""
    if len(model.embed_ones) == 0:
        var n = model.cpu.cfg.hidden
        var ones = List[Float32](capacity=n)
        ones.resize(n, Float32(1.0))
        model.embed_ones.append(upload_f32(model.rt, ones))
        _ = log_debug("model", "embed ones row built hidden=" + String(n))
    return model.embed_ones[0].copy()


def step_device_impl(
    mut model: GpuGlimmerModel, token_id: Int, position: Int
) raises -> DeviceBuffer[DType.float32]:
    """One token at one absolute position through the whole
    stack, the hidden row RESIDENT on device end to end
    (Wave F, Lane F1-A item 1): embedding dequant on
    device, the plain embedding norm on device over the
    resident ones row, then gpu_layer_step_buf for all
    layers in order, buffer to buffer, appending to the
    device KV cache as it goes. Returns the final hidden
    row as a device buffer (the caller owns it: feed it
    to logits_device, or release it with
    rt.release_f32(buf, hidden)). Mirrors step()
    statement for statement, including the capture point:
    with captures enabled the post-norm embedding row is
    downloaded into the CPU model, the step's only extra
    crossing, and only in capture mode."""
    var cfg = model.cpu.cfg.copy()
    if token_id < 0 or token_id >= cfg.vocab:
        raise Error(
            "gpu_model_bad_token: token "
            + String(token_id)
            + " outside vocab "
            + String(cfg.vocab)
        )
    if position < 0:
        raise Error(
            "gpu_model_bad_shape: negative position " + String(position)
        )
    var x = gpu_embed_token_device(model.rt, model.weights, token_id)
    var normed = model.rt.acquire_f32(cfg.hidden)
    model.rt.ctx.enqueue_function[rms_norm_kernel](
        x,
        model._embed_ones(),
        normed,
        Int32(cfg.hidden),
        cfg.rms_eps,
        grid_dim=1,
        block_dim=RMS_THREADS,
    )
    model.rt.release_f32(x^, cfg.hidden)
    x = normed^
    if model.cpu.capture_enabled:
        model.cpu.capture_embed = download_f32(model.rt, x, cfg.hidden)
    for layer in range(cfg.layers):
        if model.cache_dtype == "bf16":
            x = gpu_layer_step_buf(
                model.rt,
                model.weights,
                model.kv_bf16,
                model.cpu,
                x^,
                layer,
                position,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.gemv_wave32,
                model.fuse_gate_up,
                model.fuse_qkv,
                model.fuse_qkv_mixed_v,
                model.gemv_vdr,
                model.gemv_q6k_r2,
                model.fuse_qkv_vdr,
                model.attn_reduce_tree,
                model.fuse_addnorm,
                model.attn_ring_direct,
                model.attn_widen,
            )
        elif model.cache_dtype == "f16":
            x = gpu_layer_step_buf(
                model.rt,
                model.weights,
                model.kv_f16,
                model.cpu,
                x^,
                layer,
                position,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.gemv_wave32,
                model.fuse_gate_up,
                model.fuse_qkv,
                model.fuse_qkv_mixed_v,
                model.gemv_vdr,
                model.gemv_q6k_r2,
                model.fuse_qkv_vdr,
                model.attn_reduce_tree,
                model.fuse_addnorm,
                model.attn_ring_direct,
                model.attn_widen,
            )
        elif model.cache_dtype == "fp8":
            x = gpu_layer_step_buf(
                model.rt,
                model.weights,
                model.kv_fp8,
                model.cpu,
                x^,
                layer,
                position,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.gemv_wave32,
                model.fuse_gate_up,
                model.fuse_qkv,
                model.fuse_qkv_mixed_v,
                model.gemv_vdr,
                model.gemv_q6k_r2,
                model.fuse_qkv_vdr,
                model.attn_reduce_tree,
                model.fuse_addnorm,
                model.attn_ring_direct,
                model.attn_widen,
            )
        else:
            x = gpu_layer_step_buf(
                model.rt,
                model.weights,
                model.kv,
                model.cpu,
                x^,
                layer,
                position,
                model.attn_tile_positions,
                model.attn_max_splits,
                model.attn_split_span_positions,
                model.gemv_wave32,
                model.fuse_gate_up,
                model.fuse_qkv,
                model.fuse_qkv_mixed_v,
                model.gemv_vdr,
                model.gemv_q6k_r2,
                model.fuse_qkv_vdr,
                model.attn_reduce_tree,
                model.fuse_addnorm,
                model.attn_ring_direct,
                model.attn_widen,
            )
    _ = log_debug(
        "model",
        "gpu step resident token="
        + String(token_id)
        + " position="
        + String(position),
    )
    return x^


def logits_device_impl(
    mut model: GpuGlimmerModel, var hidden_dev: DeviceBuffer[DType.float32]
) raises -> List[Float32]:
    """Finished logits for a RESIDENT hidden row (the
    output of step_device): gpu_logits_buf's head chain
    on buffers, one download of the logits row - the
    decode step's only host crossing, and the one the
    host-side argmax genuinely needs. Consumes the
    hidden buffer (the head chain releases it)."""
    var y_dev = gpu_logits_buf(
        model.rt,
        model.weights,
        model.cpu,
        hidden_dev^,
        model.gemv_wave32,
        model.gemv_vdr,
        model.gemv_q5k_hoist,
    )
    var raw_len = model.cpu.output.rows
    var out = download_f32(model.rt, y_dev, raw_len)
    model.rt.release_f32(y_dev^, raw_len)
    return out^


def hidden_device_impl(
    mut model: GpuGlimmerModel, hidden: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    """Upload a host hidden row into a pooled device
    buffer (the resident decode loop's entry point for a
    prefill's last row, which the trait prefill returns
    on the host). The caller owns the buffer."""
    var cfg = model.cpu.cfg.copy()
    if len(hidden) != cfg.hidden:
        raise Error(
            "gpu_model_bad_shape: hidden row of "
            + String(len(hidden))
            + ", hidden is "
            + String(cfg.hidden)
        )
    var buf = model.rt.acquire_f32(cfg.hidden)
    var host = model.rt.ctx.enqueue_create_host_buffer[DType.float32](
        cfg.hidden
    )
    for i in range(cfg.hidden):
        host[i] = hidden[i]
    model.rt.ctx.enqueue_copy(src_buf=host, dst_buf=buf)
    return buf^


def step_impl(mut model: GpuGlimmerModel, token_id: Int, position: Int) raises -> List[Float32]:
    """One token at one absolute position through the whole
    stack on device; appends to the device KV cache (inside
    gpu_layer_step_buf); returns the final hidden row.
    Mirrors GlimmerModel.step statement for statement.
    Wave F: the body is step_device's; this method is its
    host surface (resident step + the one download), so
    the trait's callers get the resident path too."""
    var x = model.step_device(token_id, position)
    var out = download_f32(model.rt, x, model.cpu.cfg.hidden)
    model.rt.release_f32(x^, model.cpu.cfg.hidden)
    _ = log_debug(
        "model",
        "gpu step token="
        + String(token_id)
        + " position="
        + String(position),
    )
    return out^


def logits_impl(mut model: GpuGlimmerModel, hidden: List[Float32]) raises -> List[Float32]:
    """Finished logits for one hidden row: C2's gpu_logits
    (final norm, head GEMV, scale-then-softcap on device).
    """
    var cfg = model.cpu.cfg.copy()
    if len(hidden) != cfg.hidden:
        raise Error(
            "gpu_model_bad_shape: logits got hidden row of "
            + String(len(hidden))
            + ", hidden is "
            + String(cfg.hidden)
        )
    return gpu_logits(
        model.rt,
        model.weights,
        model.cpu,
        hidden,
        model.gemv_wave32,
        model.gemv_vdr,
        model.gemv_q5k_hoist,
    )

