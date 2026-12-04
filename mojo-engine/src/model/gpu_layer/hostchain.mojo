# gpu_layer/hostchain.mojo - the Wave C host-chained device launch helpers.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# The per-op upload/launch/download wrappers the hostchain step chains.
#

from attention.attention import (
    ATTN_THREADS,
    attention_kernel,
)
from diag import log_debug
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from gpu.kv_store import DeviceKvStore
from gpu.weights import (
    DeviceSlotF32,
    DeviceSlotU8,
    DeviceWeights,
)
from kernels.f32_gemv.f32_gemv import (
    F32_THREADS,
    ROWS_PER_WG as F_ROWS_PER_WG,
    THREADS as F_THREADS,
    f16_gemv_kernel,
    f32_gemv_kernel,
)
from kernels.k1_gemv.k1_gemv import (
    ROWS_PER_WG as K1_ROWS_PER_WG,
    THREADS as K1_THREADS,
    k1_gemv_kernel,
)
from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG as Q5_ROWS_PER_WG,
    THREADS as Q5_THREADS,
    q5k_gemv_kernel,
)
from kernels.q6k_gemv.q6k_gemv import (
    THREADS as Q6_THREADS,
    q6k_gemv_kernel,
)
from max.gpu import block_dim
from max.gpu.host import DeviceBuffer
from model.gpu_layer.gate import attn_gate_kernel
from model.gpu_layer_batch.attn_gqa import gpu_layer_check_attention_gqa
from model.gpu_layer.helpers import (
    GATE_THREADS,
    gpu_layer_check_norm,
    gpu_layer_check_proj,
    rope_launch_shape,
)
from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    GlimmerModel,
    LAYER_SUFFIX_COUNT,
)
from ops.rms_norm import (
    RMS_THREADS,
    rms_norm_kernel,
)
from ops.rope import rope_kernel
from ops.swiglu import swiglu_kernel
from std.math import sqrt




# ---- device launch helpers -----------------------------------


def _rms_norm_device(
    mut rt: GpuRuntime,
    x: List[Float32],
    w_buf: DeviceBuffer[DType.float32],
    row_len: Int,
    eps: Float32,
) raises -> List[Float32]:
    """rms_norm_kernel over x as rows of row_len (grid = row
    count); the norm weight is a RESIDENT device buffer."""
    gpu_layer_check_norm(len(x), row_len, row_len)
    var rows = len(x) // row_len
    var x_dev = upload_f32(rt, x)
    var y_dev = create_zero_f32(rt, len(x))
    rt.ctx.enqueue_function[rms_norm_kernel](
        x_dev,
        w_buf,
        y_dev,
        Int32(row_len),
        eps,
        grid_dim=rows,
        block_dim=RMS_THREADS,
    )
    rt.ctx.synchronize()
    return download_f32(rt, y_dev, len(x))


def _check_view(
    name: String,
    type_id: Int,
    rows: Int,
    cols: Int,
    cpu_type: Int,
    cpu_rows: Int,
    cpu_cols: Int,
) raises:
    if type_id != cpu_type or rows != cpu_rows or cols != cpu_cols:
        raise Error(
            "gpu_layer_shape_mismatch: "
            + name
            + " device slot (type "
            + String(type_id)
            + ", "
            + String(rows)
            + "x"
            + String(cols)
            + ") disagrees with the CPU slot (type "
            + String(cpu_type)
            + ", "
            + String(cpu_rows)
            + "x"
            + String(cpu_cols)
            + ")"
        )


def _gemv_u8_device(
    mut rt: GpuRuntime, view: DeviceSlotU8, x: List[Float32]
) raises -> List[Float32]:
    """One GEMV launch for a byte-stored slot (Q4_K / Q6_K /
    Q5_K / F16), dispatched by the view's dtype."""
    gpu_layer_check_proj(view.name, view.type_id, view.rows, view.cols, len(x))
    var x_dev = upload_f32(rt, x)
    var y_dev = create_zero_f32(rt, view.rows)
    if view.type_id == DT_Q4_K:
        rt.ctx.enqueue_function[k1_gemv_kernel](
            view.buffer,
            x_dev,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // K1_ROWS_PER_WG,
            block_dim=K1_THREADS,
        )
    elif view.type_id == DT_Q6_K:
        rt.ctx.enqueue_function[q6k_gemv_kernel](
            view.buffer,
            x_dev,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows,
            block_dim=Q6_THREADS,
        )
    elif view.type_id == DT_Q5_K:
        rt.ctx.enqueue_function[q5k_gemv_kernel](
            view.buffer,
            x_dev,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // Q5_ROWS_PER_WG,
            block_dim=Q5_THREADS,
        )
    elif view.type_id == DT_F16:
        rt.ctx.enqueue_function[f16_gemv_kernel](
            view.buffer,
            x_dev,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // F_ROWS_PER_WG,
            block_dim=F_THREADS,
        )
    else:
        raise Error(
            "gpu_layer_unsupported_dtype: "
            + view.name
            + " reached the byte GEMV path with ggml type id "
            + String(view.type_id)
        )
    rt.ctx.synchronize()
    _ = log_debug(
        "gpu.layer", "gemv " + view.name + " rows=" + String(view.rows)
    )
    return download_f32(rt, y_dev, view.rows)


def _gemv_f32_device(
    mut rt: GpuRuntime, view: DeviceSlotF32, x: List[Float32]
) raises -> List[Float32]:
    """One GEMV launch for an F32 slot's resident buffer."""
    gpu_layer_check_proj(view.name, view.type_id, view.rows, view.cols, len(x))
    var x_dev = upload_f32(rt, x)
    var y_dev = create_zero_f32(rt, view.rows)
    rt.ctx.enqueue_function[f32_gemv_kernel](
        view.buffer,
        x_dev,
        y_dev,
        Int32(view.cols),
        grid_dim=view.rows,
        block_dim=F32_THREADS,
    )
    rt.ctx.synchronize()
    _ = log_debug("gpu.layer", "gemv f32 " + view.name)
    return download_f32(rt, y_dev, view.rows)


def _proj_layer(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    x: List[Float32],
) raises -> List[Float32]:
    """One per-layer projection against the resident buffer,
    cross-checked against the CPU slot's shape and dtype."""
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
        _check_view(
            name,
            fview.type_id,
            fview.rows,
            fview.cols,
            cpu_type,
            cpu_rows,
            cpu_cols,
        )
        return _gemv_f32_device(rt, fview, x)
    var view = weights.slot_u8(layer, suffix_index)
    _check_view(
        name, view.type_id, view.rows, view.cols, cpu_type, cpu_rows, cpu_cols
    )
    return _gemv_u8_device(rt, view, x)


def _proj_output(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    x: List[Float32],
) raises -> List[Float32]:
    """The head (output) projection, same dispatch."""
    var cpu_type = cpu_model.output.type_id
    var cpu_rows = cpu_model.output.rows
    var cpu_cols = cpu_model.output.cols
    if cpu_type == DT_F32:
        var fview = weights.output_f32()
        _check_view(
            "output.weight",
            fview.type_id,
            fview.rows,
            fview.cols,
            cpu_type,
            cpu_rows,
            cpu_cols,
        )
        return _gemv_f32_device(rt, fview, x)
    var view = weights.output_u8()
    _check_view(
        "output.weight",
        view.type_id,
        view.rows,
        view.cols,
        cpu_type,
        cpu_rows,
        cpu_cols,
    )
    return _gemv_u8_device(rt, view, x)


def _norm_buffer(
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    row_len: Int,
) raises -> DeviceBuffer[DType.float32]:
    """A per-layer norm's RESIDENT float32 buffer, validated
    against the CPU slot (an F32 slot of exactly row_len
    values)."""
    var idx = layer * LAYER_SUFFIX_COUNT + suffix_index
    if layer < 0 or idx < 0 or idx >= len(cpu_model.layer_weights):
        raise Error(
            "gpu_layer_bad_shape: norm slot layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " outside the CPU model's slots"
        )
    if cpu_model.layer_weights[idx].type_id != DT_F32:
        raise Error(
            "gpu_layer_unsupported_dtype: norm slot "
            + cpu_model.layer_weights[idx].name
            + " has ggml type id "
            + String(cpu_model.layer_weights[idx].type_id)
            + ", expected F32 values"
        )
    var view = weights.slot_f32(layer, suffix_index)
    if view.cols != row_len or view.rows != 1:
        raise Error(
            "gpu_layer_shape_mismatch: norm slot "
            + view.name
            + " device shape "
            + String(view.rows)
            + "x"
            + String(view.cols)
            + " is not a row of "
            + String(row_len)
        )
    return view.buffer.copy()


def _rope_device(
    mut rt: GpuRuntime,
    x: List[Float32],
    vectors: Int,
    head_dim: Int,
    position: Int,
    base: Float32,
) raises -> List[Float32]:
    """rope_kernel over a flat [vectors][head_dim] row; the
    positions come from the runtime's SHARED position buffer
    (GpuRuntime.rope_positions, Wave F item 4): every entry is
    this step's one absolute position, the CPU step's
    construction, now built once per position change instead
    of per call."""
    if len(x) != vectors * head_dim:
        raise Error(
            "gpu_layer_bad_shape: rope input has "
            + String(len(x))
            + " elements, expected "
            + String(vectors * head_dim)
        )
    var shape = rope_launch_shape(vectors * (head_dim // 2))
    var x_dev = upload_f32(rt, x)
    var y_dev = create_zero_f32(rt, len(x))
    var pos_dev = rt.rope_positions(position, vectors)
    rt.ctx.enqueue_function[rope_kernel](
        x_dev,
        y_dev,
        pos_dev,
        Int32(head_dim),
        base,
        Int32(vectors * (head_dim // 2)),
        grid_dim=shape[0],
        block_dim=shape[1],
    )
    rt.ctx.synchronize()
    return download_f32(rt, y_dev, len(x))


def _attention_device[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    q: List[Float32],
    layer: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
) raises -> List[Float32]:
    """attention_kernel launched directly on the DeviceKv
    buffers with the PRE-ROTATED Q row (the kernel's
    contract). Direct-buffer launch is exact only while the
    visible rows start at buffer offset 0 (pre-wrap); any
    other first visible position refuses by the contract's
    window name."""
    var stored = kv.stored_len(layer)
    if stored <= 0:
        raise Error(
            "gpu_layer_bad_shape: attention on layer "
            + String(layer)
            + " with no stored positions"
        )
    # Cycle-1 fix L20: kv_heads refuses by name before
    # the launch divides by it (see
    # attention_device_resident_cfg).
    if kv_heads <= 0:
        raise Error(
            "attn_kv_heads_zero: attention on layer "
            + String(layer)
            + " got kv_heads "
            + String(kv_heads)
        )
    gpu_layer_check_attention_gqa(q_heads, kv_heads, head_dim)
    var first_vis = kv.first_visible_position(layer)
    if first_vis != 0:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " first visible position is "
            + String(first_vis)
            + "; the direct-buffer attention launch covers the"
            " pre-wrap layout only (Wave C limit)"
        )
    if len(q) != q_heads * head_dim:
        raise Error(
            "gpu_layer_bad_shape: attention Q row has "
            + String(len(q))
            + " elements, expected "
            + String(q_heads * head_dim)
        )
    var q_dev = upload_f32(rt, q)
    var y_dev = create_zero_f32(rt, q_heads * head_dim)
    # The K/V source is the store's visible-order gather
    # (the gpu.kv_store seam): at first_vis == 0, checked
    # above, the visible order IS the raw slot order, so
    # on the f32 route the gather returns the raw buffers
    # themselves and this launch is the standing one,
    # buffer for buffer. On the BF16 route the gather
    # materializes the widened f32 copy into the store's
    # own widening pair, which is never caller-owned, so
    # the release below is skipped on that route.
    var gather_owned = kv.gather_is_owned(layer)
    var k_buf = kv.gather_visible(rt, layer, False)
    var v_buf = kv.gather_visible(rt, layer, True)
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    rt.ctx.enqueue_function[attention_kernel](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )
    rt.ctx.synchronize()
    if gather_owned:
        rt.release_f32(k_buf^, stored * kv_heads * head_dim)
        rt.release_f32(v_buf^, stored * kv_heads * head_dim)
    return download_f32(rt, y_dev, q_heads * head_dim)


def _attn_gate_device(
    mut rt: GpuRuntime, attn: List[Float32], gate: List[Float32]
) raises -> List[Float32]:
    """attn_gate_kernel over the downloaded rows."""
    if len(attn) != len(gate):
        raise Error(
            "gpu_layer_bad_shape: gate assembly rows differ: attn "
            + String(len(attn))
            + " gate "
            + String(len(gate))
        )
    var a_dev = upload_f32(rt, attn)
    var g_dev = upload_f32(rt, gate)
    var y_dev = create_zero_f32(rt, len(attn))
    var grid = (len(attn) + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[attn_gate_kernel](
        a_dev,
        g_dev,
        y_dev,
        Int32(len(attn)),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    rt.ctx.synchronize()
    return download_f32(rt, y_dev, len(attn))


def _swiglu_device(
    mut rt: GpuRuntime, gate: List[Float32], up: List[Float32]
) raises -> List[Float32]:
    """swiglu_kernel over the downloaded rows."""
    if len(gate) != len(up):
        raise Error(
            "gpu_layer_bad_shape: swiglu rows differ: gate "
            + String(len(gate))
            + " up "
            + String(len(up))
        )
    var g_dev = upload_f32(rt, gate)
    var u_dev = upload_f32(rt, up)
    var y_dev = create_zero_f32(rt, len(gate))
    var grid = (len(gate) + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[swiglu_kernel](
        g_dev,
        u_dev,
        y_dev,
        Int32(len(gate)),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    rt.ctx.synchronize()
    return download_f32(rt, y_dev, len(gate))
