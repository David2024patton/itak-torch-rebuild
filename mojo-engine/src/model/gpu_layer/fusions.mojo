# gpu_layer/fusions.mojo - the F1-B / tuning fused projection pairs.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# _GateUpPair and _QkvTriple with their fused launches.
#

from diag import log_debug
from gpu.context import GpuRuntime
from gpu.weights import DeviceWeights
from kernels.gate_up_gemv.gate_up_gemv import (
    ROWS_PER_WG as GU_ROWS_PER_WG,
    THREADS as GU_THREADS,
    gate_up_gemv_kernel,
)
from kernels.qkv_gemv.qkv_gemv import (
    THREADS as QKV_THREADS,
    QK_ROWS_PER_WG,
    qkv_gemv_kernel,
    qkv_gemv_kernel_vdr,
    qkv_gemv_kernel_vq4k,
    qkv_v_wgs,
)
from max.gpu import block_dim
from max.gpu.host import DeviceBuffer
from model.gpu_layer.helpers import (
    gpu_layer_check_fuse_gate_up,
    gpu_layer_check_fuse_qkv,
)
from model.gpu_layer.hostchain import _check_view
from model.gpu_layer.resident import _alloc_f32
from model.model import (
    DT_Q4_K,
    GlimmerModel,
    LAYER_SUFFIX_COUNT,
)




struct _GateUpPair(Movable):
    """The fused gate/up launch's two output buffers (the
    caller's, under the step's release law)."""

    var gate: DeviceBuffer[DType.float32]
    var up: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var gate: DeviceBuffer[DType.float32],
        var up: DeviceBuffer[DType.float32],
    ):
        self.gate = gate^
        self.up = up^


def _proj_gate_up_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool,
) raises -> _GateUpPair:
    """The FFN gate (suffix 10) and up (suffix 11)
    projections of one layer in ONE fused launch (Wave
    F1-B, MOJO_ENGINE_FUSE_GATE_UP): both slots are
    cross-checked against the CPU model and validated as a
    fusable pair by name before anything launches. The
    fused kernel runs its tuned 16-thread shape; wave32
    striping does not restripe the fused launch (the diag
    line says so when both flags are on - the fusion is the
    bigger structural win and the two compose only when
    card data asks for a striped fused variant)."""
    var gate_idx = layer * LAYER_SUFFIX_COUNT + 10
    var up_idx = layer * LAYER_SUFFIX_COUNT + 11
    if layer < 0 or up_idx >= len(cpu_model.layer_weights):
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " gate/up slots outside the CPU model's slots"
        )
    gpu_layer_check_fuse_gate_up(
        cpu_model.layer_weights[gate_idx].name,
        cpu_model.layer_weights[gate_idx].type_id,
        cpu_model.layer_weights[gate_idx].rows,
        cpu_model.layer_weights[gate_idx].cols,
        cpu_model.layer_weights[up_idx].name,
        cpu_model.layer_weights[up_idx].type_id,
        cpu_model.layer_weights[up_idx].rows,
        cpu_model.layer_weights[up_idx].cols,
        x_len,
    )
    var gate_view = weights.slot_u8(layer, 10)
    _check_view(
        cpu_model.layer_weights[gate_idx].name,
        gate_view.type_id,
        gate_view.rows,
        gate_view.cols,
        cpu_model.layer_weights[gate_idx].type_id,
        cpu_model.layer_weights[gate_idx].rows,
        cpu_model.layer_weights[gate_idx].cols,
    )
    var up_view = weights.slot_u8(layer, 11)
    _check_view(
        cpu_model.layer_weights[up_idx].name,
        up_view.type_id,
        up_view.rows,
        up_view.cols,
        cpu_model.layer_weights[up_idx].type_id,
        cpu_model.layer_weights[up_idx].rows,
        cpu_model.layer_weights[up_idx].cols,
    )
    var y_gate = _alloc_f32(rt, gate_view.rows)
    var y_up = _alloc_f32(rt, up_view.rows)
    rt.ctx.enqueue_function[gate_up_gemv_kernel](
        gate_view.buffer,
        up_view.buffer,
        x_buf,
        y_gate,
        y_up,
        Int32(gate_view.cols),
        grid_dim=gate_view.rows // GU_ROWS_PER_WG,
        block_dim=GU_THREADS,
    )
    _ = log_debug(
        "gpu.layer",
        "gemv fused gate+up layer="
        + String(layer)
        + (
            " (wave32 on: fused launch keeps its tuned shape)" if wave32 else ""
        ),
    )
    return _GateUpPair(y_gate^, y_up^)


struct _QkvTriple(Movable):
    """The fused QKV launch's three output buffers (the
    caller's, under the step's release law)."""

    var q: DeviceBuffer[DType.float32]
    var k: DeviceBuffer[DType.float32]
    var v: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var q: DeviceBuffer[DType.float32],
        var k: DeviceBuffer[DType.float32],
        var v: DeviceBuffer[DType.float32],
    ):
        self.q = q^
        self.k = k^
        self.v = v^


def _proj_qkv_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool,
    mixed_v: Bool = False,
    vdr: Bool = False,
) raises -> _QkvTriple:
    """The attention Q (suffix 1), K (suffix 2), and V
    (suffix 3) projections of one layer in ONE fused
    segmented launch (Wave F1-B, MOJO_ENGINE_FUSE_QKV):
    all three slots are cross-checked against the CPU
    model and validated as a fusable triple by name before
    anything launches. The fused kernel runs its tuned
    shapes; wave32 striping does not restripe the fused
    launch (the diag line says so when both flags are on).
    """
    if layer < 0 or layer * LAYER_SUFFIX_COUNT + 3 >= len(
        cpu_model.layer_weights
    ):
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " qkv slots outside the CPU model's slots"
        )
    var base = layer * LAYER_SUFFIX_COUNT
    gpu_layer_check_fuse_qkv(
        cpu_model.layer_weights[base + 1].name,
        cpu_model.layer_weights[base + 1].type_id,
        cpu_model.layer_weights[base + 1].rows,
        cpu_model.layer_weights[base + 1].cols,
        cpu_model.layer_weights[base + 2].name,
        cpu_model.layer_weights[base + 2].type_id,
        cpu_model.layer_weights[base + 2].rows,
        cpu_model.layer_weights[base + 2].cols,
        cpu_model.layer_weights[base + 3].name,
        cpu_model.layer_weights[base + 3].type_id,
        cpu_model.layer_weights[base + 3].rows,
        cpu_model.layer_weights[base + 3].cols,
        x_len,
        mixed_v,
    )
    var q_view = weights.slot_u8(layer, 1)
    _check_view(
        cpu_model.layer_weights[base + 1].name,
        q_view.type_id,
        q_view.rows,
        q_view.cols,
        cpu_model.layer_weights[base + 1].type_id,
        cpu_model.layer_weights[base + 1].rows,
        cpu_model.layer_weights[base + 1].cols,
    )
    var k_view = weights.slot_u8(layer, 2)
    _check_view(
        cpu_model.layer_weights[base + 2].name,
        k_view.type_id,
        k_view.rows,
        k_view.cols,
        cpu_model.layer_weights[base + 2].type_id,
        cpu_model.layer_weights[base + 2].rows,
        cpu_model.layer_weights[base + 2].cols,
    )
    var v_view = weights.slot_u8(layer, 3)
    _check_view(
        cpu_model.layer_weights[base + 3].name,
        v_view.type_id,
        v_view.rows,
        v_view.cols,
        cpu_model.layer_weights[base + 3].type_id,
        cpu_model.layer_weights[base + 3].rows,
        cpu_model.layer_weights[base + 3].cols,
    )
    var y_q = _alloc_f32(rt, q_view.rows)
    var y_k = _alloc_f32(rt, k_view.rows)
    var y_v = _alloc_f32(rt, v_view.rows)
    # The V segment dispatches per tensor type (Tuning
    # wave C1): Q6_K keeps the F1-B kernel and its one-row
    # workgroups; Q4_K (accepted only under mixed_v) takes
    # the block-dot variant at qkv_v_wgs workgroups.
    var v_wgs = qkv_v_wgs(v_view.rows, v_view.type_id)
    if v_view.type_id == DT_Q4_K:
        rt.ctx.enqueue_function[qkv_gemv_kernel_vq4k](
            q_view.buffer,
            k_view.buffer,
            v_view.buffer,
            x_buf,
            y_q,
            y_k,
            y_v,
            Int32(q_view.cols),
            Int32(q_view.rows // QK_ROWS_PER_WG),
            Int32(k_view.rows // QK_ROWS_PER_WG),
            grid_dim=q_view.rows // QK_ROWS_PER_WG
            + k_view.rows // QK_ROWS_PER_WG
            + v_wgs,
            block_dim=QKV_THREADS,
        )
    elif vdr:
        # Critic cycle-2 fix round (G196): the VDR V
        # segment (kernels/qkv_gemv's qkv_gemv_kernel_vdr,
        # MOJO_ENGINE_FUSE_QKV_VDR) - identical launch
        # shape, the value-decomposition-resident V read.
        rt.ctx.enqueue_function[qkv_gemv_kernel_vdr](
            q_view.buffer,
            k_view.buffer,
            v_view.buffer,
            x_buf,
            y_q,
            y_k,
            y_v,
            Int32(q_view.cols),
            Int32(q_view.rows // QK_ROWS_PER_WG),
            Int32(k_view.rows // QK_ROWS_PER_WG),
            grid_dim=q_view.rows // QK_ROWS_PER_WG
            + k_view.rows // QK_ROWS_PER_WG
            + v_wgs,
            block_dim=QKV_THREADS,
        )
    else:
        rt.ctx.enqueue_function[qkv_gemv_kernel](
            q_view.buffer,
            k_view.buffer,
            v_view.buffer,
            x_buf,
            y_q,
            y_k,
            y_v,
            Int32(q_view.cols),
            Int32(q_view.rows // QK_ROWS_PER_WG),
            Int32(k_view.rows // QK_ROWS_PER_WG),
            grid_dim=q_view.rows // QK_ROWS_PER_WG
            + k_view.rows // QK_ROWS_PER_WG
            + v_wgs,
            block_dim=QKV_THREADS,
        )
    _ = log_debug(
        "gpu.layer",
        "gemv fused qkv layer="
        + String(layer)
        + (" v=q4k-mixed" if v_view.type_id == DT_Q4_K else " v=q6k")
        + (
            " (wave32 on: fused launch keeps its tuned shapes)" if wave32 else ""
        ),
    )
    return _QkvTriple(y_q^, y_k^, y_v^)
