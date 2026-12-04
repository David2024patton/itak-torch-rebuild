# gpu_verify.mojo - Wave GPU-SPEC: the target's block
# verify forward ON DEVICE.
#
# The device twin of GlimmerModel.forward_block_capturing
# (model/model.mojo): forward a block of T tokens (the
# pending token plus the draft block) from the device KV
# cache's next position, returning (logits, captures) in
# the CPU forward's exact layouts - logits flat [T][vocab],
# row i the finished distribution for the token following
# the prefix extended by tokens[..=i]; captures flat
# [layers][T][hidden] holding each named layer's INPUT row
# per position, in capture_layers order. Per-position
# semantics are the CPU step loop's: each position is
# appended before its attention runs, so every position
# attends causally to the committed prefix plus the block's
# earlier positions (the batch attention's causal prefix
# rule, proven by the Wave D batch proofs).
#
# HOW IT IS BUILT (the wave's wiring law): every PROJECTION
# in the block - the layer stack's Q/K/V, gate, output,
# FFN gate/up/down, and the head - goes through the small-T
# verify GEMV class (kernels/verify_gemv.mojo, extended in
# this wave to every slot dtype), never the prefill GEMM:
# at T = 2..8 the prefill kernels are the wrong shape (the
# Astral note Lane B harvested). Everything else - the
# norms, RoPE, the KV append, the batched tiled attention,
# the gate, SwiGLU, the residual adds - is the existing
# batch layer machinery (model/gpu_layer_batch.mojo),
# launch for launch what prefill_batch runs, because the
# block IS a small batch with causal attention. The final
# norm + scale/softcap finish is gpu_logits' chain with the
# head swapped to the verify class.
#
# WINDOW WRAPS (Wave VERIFY-WRAP): the batch attention
# appends the whole block before its single launch, so
# past a sliding layer's window every element but the
# last would attend to rows the block's own appends
# evicted - the Wave C limit this forward used to refuse
# by gpu_kv_window_wrapped. A verify block that wraps
# now takes the step loop's own interleave at the
# append/attention pair instead (verify_block_wraps
# chooses): per row, append that row, run the resident
# step's single-row attention over the visible-order
# gather, place the row. Everything else stays batched.
# The diagnosis, the worked counterexample to the
# relative-count patch, and why a two-way split cannot
# compose exactly are filed in
# bench/mojo-engine-wave-verify-wrap-2026-11-30.md.
# The batch / prefill step keeps its own wrap refusal;
# this module raises gpu_kv_window_wrapped nowhere.
#
# RESIDENT FORM (Beat-It Wave 10): the layer step and
# the logits chain each have a buffer-to-buffer form
# (gpu_layer_step_verify_buf, _verify_logits_chain_buf)
# whose bodies are the host forms' own, statement for
# statement, minus the per-layer upload/download pair.
# GpuGlimmerModel's resident verify forward chains the
# buffer forms end to end behind
# MOJO_ENGINE_SPEC_VERIFY_RESIDENT (the dispatch
# variant verify_resident at spec.verify_residency):
# one embedding gather, the embedding norm on device,
# the captures staged on device and downloaded once,
# and the finish as the only other crossing. The
# resident step's no-wrap append runs the wave-7
# batched plan (append_batched); the host form keeps
# the per-row append and is the route's named
# fallback, launch for launch the pre-wave-10 step.
#
# Refusals: the verify class's (spec_verify_t_out_of_range,
# spec_verify_dtype_unsupported, spec_verify_bad_shape),
# the batch machinery's own (gpu_layer_bad_shape,
# gpu_layer_shape_mismatch, gpu_kv_*), propagated
# untouched. Diag: spec.gpu_verify events.

from max.gpu.host import DeviceBuffer

from attention.attention import attn_split_count, attn_validate_tile
from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import GpuRuntime, create_zero_f32, download_f32, upload_f32
from gpu.device_kv import DeviceKvCache, kv_row_copy_kernel
from gpu.kv_store import DeviceKvStore
from gpu.weights import DeviceWeights
from kernels.verify_gemv.verify_gemv import (
    verify_gemv_device_f32,
    verify_gemv_device_u8,
)
from model.gpu_layer_batch import batch_attention_stored
from model.gpu_layer_batch.resident import (
    _attention_batch_tiled_buf,
    _attn_gate_buf_batch,
    _batch_ffn_width,
    _check_view_batch,
    _kv_append_batch_device,
    _kv_append_one_device,
    _norm_buffer_batch,
    _residual_add_buf_batch,
    _rms_norm_buf_batch,
    _rope_buf_batch,
    _swiglu_buf_batch,
)
from model.model import (
    DT_F32,
    LAYER_SUFFIX_COUNT,
    POST_NORM_EPS,
    GlimmerModel,
)
from model.gpu_layer import attention_device_resident_cfg, rope_launch_shape
from ops.final_logit import final_logit_kernel
from ops.rope import rope_kernel, rope_kernel_scalar_pos
from spec.gpu_argmax import row_argmax_device

comptime _LOGIT_THREADS = 256
# The row-copy launches' block width: kv_row_copy_kernel
# strides the row from one block, the device KV module's
# own _KV_BLOCK width (gpu_dflash_model's _ROW_THREADS is
# the same choice).
comptime _VERIFY_ROW_THREADS = 256


def spec_capture_layer_index(capture_layers: List[Int], layer: Int) -> Int:
    """The index of `layer` in the capture list, or -1: the
    pure placement rule the device block forward uses to
    route a layer's input rows into the captures layout
    ([layers][T][hidden] in capture-list order)."""
    for i in range(len(capture_layers)):
        if capture_layers[i] == layer:
            return i
    return -1


def verify_block_wraps(
    sliding: Bool, start_position: Int, batch: Int, window: Int
) -> Bool:
    """True when a verify block on a sliding layer must
    take the rows route: its appends pass the window, so
    at least one element's attended rows would be
    evicted by the block's own later appends under the
    append-all-then-attend batch shape (see the module
    header). The boundary is exact: start + batch ==
    window evicts nothing and stays on the batch route;
    start + batch == window + 1 is the first wrapping
    block. Global layers never wrap. Pure, so the route
    table is VM-testable without a device."""
    return sliding and start_position + batch > window


def _attention_verify_rows[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    q_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    tile: Int,
    max_splits: Int,
    split_span: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The wrapping block's attention: the step loop's
    append/attend interleave over the block's resident
    buffers. Per row: append that row alone
    (_kv_append_one_device, the batch append's own
    per-element body), slice the row's rotated Q into a
    one-row buffer, run the resident step's single-row
    attention (attention_device_resident_cfg - the exact
    launch gpu_layer_step_buf runs, over the cache's
    visible-order gather, so the row attends precisely
    [max(0, position + 1 - window), position] as the
    step loop computes it), and place the output row
    into the block's [batch][q_heads * head_dim] result.
    The single-row attention returns a pooled buffer;
    it is released back after its row is copied out,
    the resident step's own discipline."""
    var q_w = q_heads * head_dim
    var out = create_zero_f32(rt, batch * q_w)
    for i in range(batch):
        var position = start_position + i
        _kv_append_one_device(rt, kv, layer, k_buf, v_buf, i, position)
        var q_row = create_zero_f32(rt, q_w)
        rt.ctx.enqueue_function[kv_row_copy_kernel](
            q_row,
            q_buf,
            Int32(q_w),
            Int32(0),
            Int32(i * q_w),
            grid_dim=1,
            block_dim=_VERIFY_ROW_THREADS,
        )
        var a_row = attention_device_resident_cfg(
            rt,
            kv,
            q_row,
            layer,
            q_heads,
            kv_heads,
            head_dim,
            tile,
            max_splits,
            split_span,
        )
        rt.ctx.enqueue_function[kv_row_copy_kernel](
            out,
            a_row,
            Int32(q_w),
            Int32(i * q_w),
            Int32(0),
            grid_dim=1,
            block_dim=_VERIFY_ROW_THREADS,
        )
        rt.release_f32(a_row^, q_w)
    return out^


def _proj_verify(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    xs_buf: DeviceBuffer[DType.float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> DeviceBuffer[DType.float32]:
    """One per-layer projection over the resident block
    through the verify GEMV class, cross-checked against
    the CPU slot exactly as the batch path checks its GEMM
    projections (_check_view_batch)."""
    var idx = layer * LAYER_SUFFIX_COUNT + suffix_index
    if layer < 0 or idx < 0 or idx >= len(cpu_model.layer_weights):
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " outside the CPU model's slots"
        )
    var cpu_type = cpu_model.layer_weights[idx].type_id
    var cpu_rows = cpu_model.layer_weights[idx].rows
    var cpu_cols = cpu_model.layer_weights[idx].cols
    var name = cpu_model.layer_weights[idx].name.copy()
    if cpu_type == DT_F32:
        var fview = weights.slot_f32(layer, suffix_index)
        _check_view_batch(
            name,
            fview.type_id,
            fview.rows,
            fview.cols,
            cpu_type,
            cpu_rows,
            cpu_cols,
        )
        return verify_gemv_device_f32(
            rt, fview, xs_buf, batch, verify_min_t, verify_max_t
        )
    var view = weights.slot_u8(layer, suffix_index)
    _check_view_batch(
        name, view.type_id, view.rows, view.cols, cpu_type, cpu_rows, cpu_cols
    )
    return verify_gemv_device_u8(
        rt, view, xs_buf, batch, verify_min_t, verify_max_t
    )


def _rope_verify(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    batch: Int,
    vectors_per_batch: Int,
    head_dim: Int,
    start_position: Int,
    base: Float32,
    scalar_pos: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """_rope_buf_batch with a PRIVATE positions buffer per
    call instead of the runtime's shared span.

    Why: the shared span (GpuRuntime.rope_positions_span)
    is one host buffer + one device buffer refilled on
    every key change. The first card window's diagnostics
    proved a refill race in that sharing: a rope kernel
    can execute against the PREVIOUS fill's positions
    when its own refill copy has not landed yet (the
    batch step's K rope, run second in the diagnostic
    probes, read the stale span and left row 1 unrotated;
    a queue synchronize between the calls made both
    paths exact). The batch path's cadence has never
    lost that race in production; the verify path's
    cadence can. A private buffer per call is written
    once and never refilled, so no ordering assumption
    remains. The launch geometry and math are
    _rope_buf_batch's exactly.

    scalar_pos (cycle-2 fix G324, MOJO_ENGINE_VERIFY_
    ROPE_SCALAR_POS): launch rope_kernel_scalar_pos
    instead - the position is computed in-kernel from
    start_position and vectors_per_batch, so no
    positions buffer is created, filled, or uploaded at
    all, and the refill race above cannot occur (there
    is nothing shared and nothing refilled). False is
    the standing private-buffer route, launch-for-launch.
    """
    var vectors = batch * vectors_per_batch
    if n != vectors * head_dim:
        raise Error(
            "gpu_layer_bad_shape: rope verify input has "
            + String(n)
            + " elements, expected "
            + String(vectors * head_dim)
        )
    var shape = rope_launch_shape(vectors * (head_dim // 2))
    var y_dev = create_zero_f32(rt, n)
    if scalar_pos:
        rt.ctx.enqueue_function[rope_kernel_scalar_pos](
            x_buf,
            y_dev,
            Int32(head_dim),
            base,
            Int32(vectors * (head_dim // 2)),
            Int32(start_position),
            Int32(vectors_per_batch),
            grid_dim=shape[0],
            block_dim=shape[1],
        )
        return y_dev^
    var pos_dev = rt.ctx.enqueue_create_buffer[DType.int32](vectors)
    var pos_host = rt.ctx.enqueue_create_host_buffer[DType.int32](vectors)
    for v in range(vectors):
        pos_host[v] = Int32(start_position + v // vectors_per_batch)
    rt.ctx.enqueue_copy(src_buf=pos_host, dst_buf=pos_dev)
    rt.ctx.enqueue_function[rope_kernel](
        x_buf,
        y_dev,
        pos_dev,
        Int32(head_dim),
        base,
        Int32(vectors * (head_dim // 2)),
        grid_dim=shape[0],
        block_dim=shape[1],
    )
    return y_dev^


def gpu_layer_step_verify_buf[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    var x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    verify_min_t: Int,
    verify_max_t: Int,
    append_batched: Bool = False,
    rope_scalar_pos: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """A verify block of `batch` rows through one layer,
    RESIDENT at both boundaries (Beat-It Wave 10): the
    input block arrives as a device buffer and the
    output block leaves as one, where
    gpu_layer_step_verify uploads a host list in and
    downloads a host list out at every layer. The body
    is gpu_layer_step_verify's own, statement for
    statement - the same launches in the same order
    over the same values (an upload/download round trip
    copies Float32 exactly), so the two forms' outputs
    are bit-identical; the wave-10 device proof holds
    them to exactly that. The caller owns the returned
    buffer and guarantees x_buf holds batch*hidden
    elements (the host form's length check has no
    device twin; every other validation below is the
    host form's own). Positions are start_position ..
    start_position + batch - 1; the block's K/V rows
    append to the device KV cache as the layer runs.
    The one deliberate divergence from the batch step
    is the append/attention pair on a wrapping block
    (verify_block_wraps): the batch step refuses there,
    this step takes the rows route (see the module
    header), because a verify block at a deep position
    has no other device shape - the session's rounds
    must run past the window.

    append_batched (Beat-It Wave 10): the resident
    route's no-wrap append runs the wave-7 batched
    plan (one launch per K/V when the planned slots
    are consecutive, which the no-wrap case guarantees;
    any other plan shape falls back to the per-row
    launches from the same plan). The host form passes
    False and keeps the per-row append launch for
    launch, so the named opt-out reads the pre-wave-10
    route back exactly. The plan's host state
    transitions and refusals are the per-row route's
    own (the wave-7 filing's mid-batch refusal caveat
    applies here unchanged: on a refusal the batched
    route has launched nothing where the per-row route
    has scattered the valid prefix; both abort, and
    the batch step's construction makes the case
    unreachable in the verify forward).

    rope_scalar_pos (cycle-2 fix G324): forwarded to
    _rope_verify's scalar route; False keeps the
    private positions buffer per call, launch-for-launch.
    """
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
    var wraps = verify_block_wraps(
        sliding, start_position, batch, kind.window
    )
    # The attention knobs gate BEFORE any KV append, exactly
    # as the batch step gates them; both attention routes
    # re-validate per launch below, this call is the
    # no-mutation gate.
    attn_validate_tile(attn_tile)
    _ = attn_split_count(
        batch_attention_stored(start_position, batch - 1),
        attn_split_span,
        attn_max_splits,
    )
    _ = emit_span_oneshot("spec verify")
    _ = log_debug(
        "spec.gpu_verify",
        "layer="
        + String(layer)
        + " start="
        + String(start_position)
        + " batch="
        + String(batch),
    )
    var qkv_w = cfg.kv_heads * cfg.head_dim
    var q_w = cfg.q_heads * cfg.head_dim
    var ffn_w = _batch_ffn_width(cpu_model, layer)
    var residual = x_buf
    var h = _rms_norm_buf_batch(
        rt,
        residual,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 0, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var q = _proj_verify(
        rt, weights, cpu_model, layer, 1, h, batch, verify_min_t, verify_max_t
    )
    var k = _proj_verify(
        rt, weights, cpu_model, layer, 2, h, batch, verify_min_t, verify_max_t
    )
    var v = _proj_verify(
        rt, weights, cpu_model, layer, 3, h, batch, verify_min_t, verify_max_t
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
        k = _rope_verify(
            rt,
            k,
            batch * qkv_w,
            batch,
            cfg.kv_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
            rope_scalar_pos,
        )
        q_for_attn = _rope_verify(
            rt,
            q,
            batch * q_w,
            batch,
            cfg.q_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
            rope_scalar_pos,
        )
    var attn: DeviceBuffer[DType.float32]
    if wraps:
        _ = emit_span_oneshot("spec verify")
        _ = log_debug(
            "spec.gpu_verify",
            "route=rows layer="
            + String(layer)
            + " start="
            + String(start_position)
            + " batch="
            + String(batch)
            + " window="
            + String(kind.window),
        )
        attn = _attention_verify_rows(
            rt,
            kv,
            layer,
            k,
            v,
            q_for_attn,
            batch,
            start_position,
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            attn_tile,
            attn_max_splits,
            attn_split_span,
        )
    else:
        _kv_append_batch_device(
            rt, kv, layer, k, v, batch, start_position, append_batched
        )
        attn = _attention_batch_tiled_buf(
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
        )
    var gate = _proj_verify(
        rt, weights, cpu_model, layer, 7, h, batch, verify_min_t, verify_max_t
    )
    var gated = _attn_gate_buf_batch(rt, attn, gate, batch * q_w)
    var out = _proj_verify(
        rt,
        weights,
        cpu_model,
        layer,
        6,
        gated,
        batch,
        verify_min_t,
        verify_max_t,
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
    var gate_ffn = _proj_verify(
        rt, weights, cpu_model, layer, 10, h2, batch, verify_min_t, verify_max_t
    )
    var up_ffn = _proj_verify(
        rt, weights, cpu_model, layer, 11, h2, batch, verify_min_t, verify_max_t
    )
    var act = _swiglu_buf_batch(rt, gate_ffn, up_ffn, batch * ffn_w)
    var ffn = _proj_verify(
        rt,
        weights,
        cpu_model,
        layer,
        12,
        act,
        batch,
        verify_min_t,
        verify_max_t,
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


def gpu_layer_step_verify[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: Store,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> List[Float32]:
    """A verify block of `batch` rows through one layer on
    device: gpu_layer_step_batch_cfg statement for
    statement, with every projection routed through the
    verify GEMV class instead of the prefill GEMM (and no
    WMMA route). Positions are start_position ..
    start_position + batch - 1; the block's K/V rows append
    to the device KV cache as the layer runs. The one
    deliberate divergence from the batch step is the
    append/attention pair on a wrapping block
    (verify_block_wraps): the batch step refuses there,
    this step takes the rows route (see the module
    header), because a verify block at a deep position
    has no other device shape - the session's rounds
    must run past the window.

    Beat-It Wave 10: this host form is the resident
    form (gpu_layer_step_verify_buf) with its crossings
    restored - the validations below are the step's own
    in their original order (the length check is the
    host form's alone), then one upload, the resident
    body with the per-row append, and one download. The
    launches are the pre-wave-10 launches exactly: this
    form is the resident route's named fallback."""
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
            "gpu_layer_bad_shape: verify layer input has "
            + String(len(x))
            + " elements, expected batch*hidden "
            + String(batch * cfg.hidden)
        )
    if start_position < 0:
        raise Error(
            "gpu_layer_bad_shape: start position must be >= 0, got "
            + String(start_position)
        )
    var out = gpu_layer_step_verify_buf(
        rt,
        weights,
        kv,
        cpu_model,
        upload_f32(rt, x),
        batch,
        layer,
        start_position,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        verify_min_t,
        verify_max_t,
    )
    return download_f32(rt, out, batch * cfg.hidden)


def _verify_logits_chain_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    var x_dev: DeviceBuffer[DType.float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The finished logits for a whole verify block,
    STILL ON DEVICE as [batch][vocab], from a RESIDENT
    hidden block (Beat-It Wave 10): gpu_logits' chain
    (final RMSNorm, head, scale-then-softcap) with the
    head projection routed through the verify GEMV class
    over all rows at once. The norm and the finish launch
    over the flat batch exactly as the single-row forms
    do per row. This is _verify_logits_buf_device's body
    with the upload removed; the caller guarantees
    x_dev holds batch*hidden elements (the host form's
    length check has no device twin; the output-norm
    width check below is the chain's own). Callers
    choose the finish: verify_logits_buf_device
    downloads the block; verify_logits_argmax_buf_
    device reduces it on device."""
    var cfg = cpu_model.cfg.copy()
    if batch <= 0:
        raise Error(
            "gpu_layer_bad_shape: layer batch must be"
            " positive, got "
            + String(batch)
        )
    var norm_view = weights.output_norm()
    if norm_view.cols != cfg.hidden:
        raise Error(
            "gpu_layer_shape_mismatch: output_norm device width "
            + String(norm_view.cols)
            + " is not hidden "
            + String(cfg.hidden)
        )
    var normed = _rms_norm_buf_batch(
        rt, x_dev, batch * cfg.hidden, norm_view.buffer, cfg.hidden, cfg.rms_eps
    )
    var raw: DeviceBuffer[DType.float32]
    if cpu_model.output.type_id == DT_F32:
        var fview = weights.output_f32()
        _check_view_batch(
            fview.name,
            fview.type_id,
            fview.rows,
            fview.cols,
            cpu_model.output.type_id,
            cpu_model.output.rows,
            cpu_model.output.cols,
        )
        raw = verify_gemv_device_f32(
            rt, fview, normed, batch, verify_min_t, verify_max_t
        )
    else:
        var view = weights.output_u8()
        _check_view_batch(
            view.name,
            view.type_id,
            view.rows,
            view.cols,
            cpu_model.output.type_id,
            cpu_model.output.rows,
            cpu_model.output.cols,
        )
        raw = verify_gemv_device_u8(
            rt, view, normed, batch, verify_min_t, verify_max_t
        )
    var raw_len = cpu_model.output.rows
    var total = batch * raw_len
    var y_dev = create_zero_f32(rt, total)
    var grid = (total + _LOGIT_THREADS - 1) // _LOGIT_THREADS
    rt.ctx.enqueue_function[final_logit_kernel](
        raw,
        y_dev,
        Int32(total),
        cfg.logit_scale,
        cfg.logit_softcap,
        grid_dim=grid,
        block_dim=_LOGIT_THREADS,
    )
    rt.release_f32(raw^, total)
    _ = emit_span_oneshot("spec verify")
    _ = log_debug(
        "spec.gpu_verify",
        "logits batch=" + String(batch) + " vocab=" + String(raw_len),
    )
    return y_dev^


def _verify_logits_buf_device(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The finished logits for a whole verify block,
    STILL ON DEVICE as [batch][vocab], from a HOST
    hidden block: the length check and the upload, then
    the resident chain (_verify_logits_chain_buf).
    Callers choose the finish: verify_logits_device
    downloads the block; verify_logits_argmax_device
    reduces it on device (Wave P2)."""
    var cfg = cpu_model.cfg.copy()
    if batch <= 0 or len(x) != batch * cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: verify logits input has "
            + String(len(x))
            + " elements, expected batch*hidden "
            + String(batch * cfg.hidden)
        )
    return _verify_logits_chain_buf(
        rt,
        weights,
        cpu_model,
        upload_f32(rt, x),
        batch,
        verify_min_t,
        verify_max_t,
    )


def verify_logits_device(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> List[Float32]:
    """Finished logits for a whole verify block, flat
    [batch][vocab] on host: the resident chain plus the
    full download. The sampled walk needs the whole
    distribution; the greedy walk uses
    verify_logits_argmax_device."""
    var y_dev = _verify_logits_buf_device(
        rt, weights, cpu_model, x, batch, verify_min_t, verify_max_t
    )
    return download_f32(rt, y_dev, batch * cpu_model.output.rows)


def verify_logits_argmax_device(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> List[Int]:
    """Wave P2 finish: the resident chain plus the
    on-device per-row argmax (spec/gpu_argmax.mojo).
    Downloads one Int32 per row instead of the whole
    [batch][vocab] logits block - the greedy correction
    walk consumes only the per-row target argmax, and
    the device argmax equals spec_argmax_row exactly."""
    var y_dev = _verify_logits_buf_device(
        rt, weights, cpu_model, x, batch, verify_min_t, verify_max_t
    )
    return row_argmax_device(rt, y_dev, batch, cpu_model.output.rows)


def verify_logits_buf_device(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    var x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> List[Float32]:
    """Beat-It Wave 10: verify_logits_device from a
    RESIDENT hidden block - the resident chain plus the
    full download, for the sampled walk, which needs
    the whole distribution. The launches are the host
    form's own over the same values, so the downloaded
    logits are bit-identical to verify_logits_device's
    on the same block."""
    var y_dev = _verify_logits_chain_buf(
        rt, weights, cpu_model, x_buf^, batch, verify_min_t, verify_max_t
    )
    return download_f32(rt, y_dev, batch * cpu_model.output.rows)


def verify_logits_argmax_buf_device(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    var x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    verify_min_t: Int,
    verify_max_t: Int,
) raises -> List[Int]:
    """Beat-It Wave 10: verify_logits_argmax_device
    from a RESIDENT hidden block - the resident chain
    plus the on-device per-row argmax, for the greedy
    correction walk. Downloads one Int32 per row; the
    argmaxes equal the host form's exactly (the device
    argmax equals spec_argmax_row, and the chain is
    the host form's own launches over the same
    values)."""
    var y_dev = _verify_logits_chain_buf(
        rt, weights, cpu_model, x_buf^, batch, verify_min_t, verify_max_t
    )
    return row_argmax_device(rt, y_dev, batch, cpu_model.output.rows)
