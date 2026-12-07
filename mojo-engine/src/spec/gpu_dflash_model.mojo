# gpu_dflash_model.mojo - Wave GPU-SPEC: the DFlash draft
# model ON DEVICE - residency, inject, block forward.
# Wave P2: every projection is a BLOCK projection (one
# launch over the whole resident block) instead of the
# per-row GEMV chain; see _block_proj_u8 / _block_proj_f32
# and spec/dflash_block_proj.mojo for the route contract.
#
# The device twin of DflashModel (spec/dflash_model.mojo),
# built to the wave's wiring law: the draft's weights are
# uploaded ONCE through the engine's own upload path
# (gpu/context's upload_u8 / upload_f32, the same calls
# DeviceWeights._add_slot makes, wrapped in launcher views
# by the local _upload_slot_* helpers), and the forward runs the
# target's proven kernel machinery - the batched GEMM
# family (or the small-T verify class, per the block
# route) for every projection,
# rms_norm_kernel for every norm, attn_gate / swiglu /
# residual_add for the elementwise steps, the target's
# device embedding for the block tokens, and the TARGET's
# output head for the logits (no logit scale or softcap:
# the CPU draft applies none). The three operations that
# machinery cannot express - NEOX RoPE, the two-source
# block attention, the inject mapping - are the named
# exception module spec/gpu_dflash_kernels.mojo, and the
# cache is spec/gpu_dflash_cache.mojo.
#
# SEMANTICS ARE THE CPU MODEL'S, statement for statement:
# inject fuses conditioning features (fc + encoder norm),
# projects them through every layer's K/V, per-head-norms
# and NEOX-ropes the keys, and inserts per position;
# forward_block embeds the block, runs the layer stack
# (pre-norm, Q/K/V, per-head norms, NEOX RoPE, block
# attention over cache + block rows under the file's mask,
# gate, output, optional post norms, residuals, SwiGLU
# FFN), and finishes with the draft output norm + the
# resolved head. The forward does NOT insert the block's
# rows into the cache (they were drafted from mask tokens;
# only inject()ed conditioning rows are cached - the CPU
# model's rule).
#
# CONTEXT OWNERSHIP: the model is SELF-CONTAINED in one
# runtime's context - the resolved embedding and output
# slots (the CPU loader already settled borrowed-vs-own)
# upload as the draft's own beside its layer weights, so
# the speculator owns a runtime and the draft model, and
# the session passes only host data (logits, captures)
# between the draft context and the target context,
# exactly the CPU architecture's shape. Callers pass that
# runtime per call; the model stores none.
#
# Refusals: the CPU model's names where the check is the
# same (spec_dflash_empty_input, spec_dflash_position_
# conflict, spec_dflash_sequence_too_long, spec_dflash_
# conditioning_width, spec_dflash_bad_shape), plus
# spec_dflash_device_norm_dtype (a norm slot that is not
# F32 values at upload) and spec_dflash_device_slot_
# mismatch (a device view disagreeing with the CPU slot),
# plus device_dflash_slot_missing (a slot lookup naming
# a (layer, suffix) the build never recorded).
# Diag: spec.gpu_dflash.model events.

from std.math import sqrt

from max.gpu.host import DeviceBuffer

from config import DEFAULT_GEMM_TILED_MIN_BATCH
from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
    upload_u8,
)
from gpu.device_kv import kv_row_copy_kernel
from gpu.weights import DeviceSlotF32, DeviceSlotU8
from kernels.verify_gemv.verify_gemv import (
    VERIFY_T_CAP,
    verify_gemv_device_f32,
    verify_gemv_device_u8,
)
from model.gpu_layer import GATE_THREADS
from model.gpu_layer_batch.resident import (
    _gemm_f32_buf_batch,
    _gemm_u8_buf_batch,
)
from model.model import DT_F32, TensorSlot
from ops.gpu_embedding import EMB_THREADS, embedding_dequant_kernel
from ops.residual import residual_add_kernel
from ops.rms_norm import RMS_THREADS, rms_norm_kernel
from ops.swiglu import swiglu_kernel
from spec.dflash_block_proj import (
    DFLASH_BLOCK_ROUTE_GEMM,
    dflash_block_chunks,
    dflash_block_route,
)
from spec.dflash_config import DflashConfig
from spec.dflash_model import DFLASH_SUFFIX_COUNT, DflashModel
from spec.gpu_argmax import row_argmax_device
from spec.gpu_dflash_cache import DeviceDflashCache, dflash_cache_layout
from spec.gpu_dflash_kernels import (
    DFLASH_LAYOUT_LEN,
    dflash_block_attend_kernel,
    dflash_block_scores_kernel,
    dflash_rope_neox_kernel,
)

comptime _ROW_THREADS = 256
comptime _ROPE_THREADS = 256


def _upload_slot_u8(
    mut rt: GpuRuntime, slot: TensorSlot
) raises -> DeviceSlotU8:
    """One byte-stored slot onto the device: DeviceWeights.
    _add_slot's upload (upload_u8 over the loader's cached
    bytes) wrapped in the launcher's view."""
    var buf = upload_u8(rt, slot.bytes)
    return DeviceSlotU8(buf^, slot.name, slot.type_id, slot.rows, slot.cols)


def _upload_slot_f32(
    mut rt: GpuRuntime, slot: TensorSlot
) raises -> DeviceSlotF32:
    """One F32 slot onto the device: upload_f32 over the
    slot's values, wrapped in the launcher's view."""
    var buf = upload_f32(rt, slot.values)
    return DeviceSlotF32(buf^, slot.name, slot.type_id, slot.rows, slot.cols)


def _upload_values(
    mut rt: GpuRuntime, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    """A norm's values onto the device (upload_f32)."""
    return upload_f32(rt, values)


def _norm_ordinal(suffix_index: Int) -> Int:
    """Norm suffixes map to ordinals 0..3 for the flat
    norm-buffer list; -1 for projection suffixes. The
    draft's 11 suffixes, in the CPU model's own order
    (spec/dflash_model.mojo): 0 input norm, 4 Q norm,
    5 K norm, 7 FFN norm. The draft has NO attention
    gate: 8/9/10 are ffn gate/up/down. (The first card
    window caught a target-layout assumption here by
    name: spec_dflash_device_norm_dtype fired on
    blk.0.ffn_up.weight, suffix 9.)"""
    if suffix_index == 0:
        return 0
    if suffix_index == 4:
        return 1
    if suffix_index == 5:
        return 2
    if suffix_index == 7:
        return 3
    return -1


def _check_slot(
    name: String, type_id: Int, rows: Int, cols: Int, cpu: TensorSlot
) raises:
    if type_id != cpu.type_id or rows != cpu.rows or cols != cpu.cols:
        raise Error(
            "spec_dflash_device_slot_mismatch: "
            + name
            + " device view is type "
            + String(type_id)
            + " "
            + String(rows)
            + "x"
            + String(cols)
            + ", CPU slot "
            + cpu.name
            + " is type "
            + String(cpu.type_id)
            + " "
            + String(cpu.rows)
            + "x"
            + String(cpu.cols)
        )


def _range_copy(
    mut rt: GpuRuntime,
    dst: DeviceBuffer[DType.float32],
    src: DeviceBuffer[DType.float32],
    count: Int,
    dst_off: Int,
    src_off: Int,
) raises:
    """Copy a flat element range between two resident
    buffers (kv_row_copy_kernel at explicit offsets; the
    verify route's chunk in/out copies)."""
    rt.ctx.enqueue_function[kv_row_copy_kernel](
        dst,
        src,
        Int32(count),
        Int32(dst_off),
        Int32(src_off),
        grid_dim=1,
        block_dim=_ROW_THREADS,
    )


def _block_proj_u8(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    cpu_slot: TensorSlot,
    x_block: DeviceBuffer[DType.float32],
    rows: Int,
    wmma: Bool,
) raises -> DeviceBuffer[DType.float32]:
    """One byte-stored draft slot projected over the whole
    resident block [rows][cols] -> [rows][view.rows], by
    the block route (spec/dflash_block_proj.mojo): the
    GEMM route is the batch layer's own GEMM launcher
    (plain or register-tiled at the engine's configured
    threshold, WMMA under the existing prefill flag); the
    verify route runs the small-T verify class in chunks
    of at most VERIFY_T_CAP rows, staged through range
    copies (the class takes whole buffers)."""
    var route = dflash_block_route(
        cpu_slot.name, cpu_slot.type_id, cpu_slot.rows, cpu_slot.cols
    )
    if route == DFLASH_BLOCK_ROUTE_GEMM:
        return _gemm_u8_buf_batch(
            rt, view, x_block, rows, DEFAULT_GEMM_TILED_MIN_BATCH, wmma
        )
    var out_block = create_zero_f32(rt, rows * view.rows)
    var chunks = dflash_block_chunks(rows)
    var c0 = 0
    for ci in range(len(chunks)):
        var cn = chunks[ci]
        var chunk_in = create_zero_f32(rt, cn * view.cols)
        _range_copy(rt, chunk_in, x_block, cn * view.cols, 0, c0 * view.cols)
        var chunk_out = verify_gemv_device_u8(
            rt, view, chunk_in, cn, 1, VERIFY_T_CAP
        )
        _range_copy(
            rt, out_block, chunk_out, cn * view.rows, c0 * view.rows, 0
        )
        rt.release_f32(chunk_out^, cn * view.rows)
        c0 += cn
    _ = log_debug(
        "spec.gpu_dflash.model",
        "block proj verify route "
        + view.name
        + " rows="
        + String(rows)
        + " chunks="
        + String(len(chunks)),
    )
    return out_block^


def _block_proj_f32(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    cpu_slot: TensorSlot,
    x_block: DeviceBuffer[DType.float32],
    rows: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The F32 form of _block_proj_u8: GEMM route through
    the batch layer's F32 GEMM launcher, verify route
    through the F32 verify launcher in chunks."""
    var route = dflash_block_route(
        cpu_slot.name, cpu_slot.type_id, cpu_slot.rows, cpu_slot.cols
    )
    if route == DFLASH_BLOCK_ROUTE_GEMM:
        return _gemm_f32_buf_batch(
            rt, view, x_block, rows, DEFAULT_GEMM_TILED_MIN_BATCH
        )
    var out_block = create_zero_f32(rt, rows * view.rows)
    var chunks = dflash_block_chunks(rows)
    var c0 = 0
    for ci in range(len(chunks)):
        var cn = chunks[ci]
        var chunk_in = create_zero_f32(rt, cn * view.cols)
        _range_copy(rt, chunk_in, x_block, cn * view.cols, 0, c0 * view.cols)
        var chunk_out = verify_gemv_device_f32(
            rt, view, chunk_in, cn, 1, VERIFY_T_CAP
        )
        _range_copy(
            rt, out_block, chunk_out, cn * view.rows, c0 * view.rows, 0
        )
        rt.release_f32(chunk_out^, cn * view.rows)
        c0 += cn
    _ = log_debug(
        "spec.gpu_dflash.model",
        "block proj verify route "
        + view.name
        + " rows="
        + String(rows)
        + " chunks="
        + String(len(chunks)),
    )
    return out_block^


def _row_slice(
    mut rt: GpuRuntime,
    buf: DeviceBuffer[DType.float32],
    row: Int,
    row_len: Int,
) raises -> DeviceBuffer[DType.float32]:
    """Copy one row out of a resident block buffer into
    its own buffer (the per-row GEMV chain's input)."""
    var out = create_zero_f32(rt, row_len)
    rt.ctx.enqueue_function[kv_row_copy_kernel](
        out,
        buf,
        Int32(row_len),
        Int32(0),
        Int32(row * row_len),
        grid_dim=1,
        block_dim=_ROW_THREADS,
    )
    return out^


def _row_place(
    mut rt: GpuRuntime,
    dst: DeviceBuffer[DType.float32],
    src: DeviceBuffer[DType.float32],
    row: Int,
    row_len: Int,
) raises:
    """Copy a single-row buffer into a resident block
    buffer at `row`."""
    rt.ctx.enqueue_function[kv_row_copy_kernel](
        dst,
        src,
        Int32(row_len),
        Int32(row * row_len),
        Int32(0),
        grid_dim=1,
        block_dim=_ROW_THREADS,
    )


def _norm_block(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    gamma: DeviceBuffer[DType.float32],
    rows: Int,
    row_len: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    """rms_norm_kernel over a whole resident block: one
    workgroup per row (rows counts row_len-wide rows, so
    per-head norms pass rows * heads)."""
    var y_dev = create_zero_f32(rt, rows * row_len)
    rt.ctx.enqueue_function[rms_norm_kernel](
        x_buf,
        gamma,
        y_dev,
        Int32(row_len),
        eps,
        grid_dim=rows,
        block_dim=RMS_THREADS,
    )
    return y_dev^


struct DeviceDflashWeights(Movable):
    var fc_u8: List[DeviceSlotU8]
    var fc_f32: List[DeviceSlotF32]
    var embd_u8: List[DeviceSlotU8]
    var embd_f32: List[DeviceSlotF32]
    var out_u8: List[DeviceSlotU8]
    var out_f32: List[DeviceSlotF32]
    var layer_u8: List[DeviceSlotU8]
    var layer_f32: List[DeviceSlotF32]
    var layer_u8_count: List[Int]
    var layer_f32_count: List[Int]
    # Cycle-1 fix L5: the build's own (layer, suffix) ->
    # slot maps, flat at layer * DFLASH_SUFFIX_COUNT +
    # suffix: the slot's index in layer_u8 / layer_f32,
    # or -1 when the suffix has no slot in that list
    # (norm suffixes and the other dtype's slots). The
    # lookups resolve through these maps, never through
    # a positional recount over suffixes.
    var layer_u8_index: List[Int]
    var layer_f32_index: List[Int]
    var norm_bufs: List[DeviceBuffer[DType.float32]]
    var post_attn_bufs: List[DeviceBuffer[DType.float32]]
    var post_ffw_bufs: List[DeviceBuffer[DType.float32]]
    var has_post_attn: List[Bool]
    var has_post_ffw: List[Bool]
    var enc_output_norm_buf: DeviceBuffer[DType.float32]
    var output_norm_buf: DeviceBuffer[DType.float32]

    @staticmethod
    def build(
        mut rt: GpuRuntime, cpu: DflashModel
    ) raises -> DeviceDflashWeights:
        """Upload the draft's slots through the engine's
        upload path. Norm slots must carry F32 values (the
        CPU model reads them as values); anything else
        refuses spec_dflash_device_norm_dtype by name
        before the forward could read garbage."""
        var fc_u8 = List[DeviceSlotU8]()
        var fc_f32 = List[DeviceSlotF32]()
        if cpu.fc.type_id == DT_F32:
            fc_f32.append(_upload_slot_f32(rt, cpu.fc.copy()))
        else:
            fc_u8.append(_upload_slot_u8(rt, cpu.fc.copy()))
        # The resolved embedding and output slots (the CPU
        # loader already settled borrowed-vs-own) upload as
        # the draft's own: the device draft model is
        # self-contained in its runtime's context, and the
        # session passes only host data between the draft
        # and target contexts.
        var embd_u8 = List[DeviceSlotU8]()
        var embd_f32 = List[DeviceSlotF32]()
        if cpu.embd.type_id == DT_F32:
            embd_f32.append(_upload_slot_f32(rt, cpu.embd.copy()))
        else:
            embd_u8.append(_upload_slot_u8(rt, cpu.embd.copy()))
        var out_u8 = List[DeviceSlotU8]()
        var out_f32 = List[DeviceSlotF32]()
        if cpu.output.type_id == DT_F32:
            out_f32.append(_upload_slot_f32(rt, cpu.output.copy()))
        else:
            out_u8.append(_upload_slot_u8(rt, cpu.output.copy()))
        var layer_u8 = List[DeviceSlotU8]()
        var layer_f32 = List[DeviceSlotF32]()
        var layer_u8_count = List[Int]()
        var layer_f32_count = List[Int]()
        var layer_u8_index = List[Int]()
        var layer_f32_index = List[Int]()
        var norm_bufs = List[DeviceBuffer[DType.float32]]()
        for layer in range(cpu.cfg.block_count):
            var u8_before = len(layer_u8)
            var f32_before = len(layer_f32)
            for suffix in range(DFLASH_SUFFIX_COUNT):
                var slot = cpu.slot(layer, suffix)
                if _norm_ordinal(suffix) >= 0:
                    if len(slot.values) == 0:
                        raise Error(
                            "spec_dflash_device_norm_dtype: "
                            + slot.name
                            + " carries no F32 values; the device"
                            + " draft forward reads norm slots as"
                            + " value buffers"
                        )
                    norm_bufs.append(_upload_values(rt, slot.values))
                    layer_u8_index.append(-1)
                    layer_f32_index.append(-1)
                    continue
                if slot.type_id == DT_F32:
                    layer_f32_index.append(len(layer_f32))
                    layer_u8_index.append(-1)
                    layer_f32.append(_upload_slot_f32(rt, slot^))
                else:
                    layer_u8_index.append(len(layer_u8))
                    layer_f32_index.append(-1)
                    layer_u8.append(_upload_slot_u8(rt, slot^))
            layer_u8_count.append(len(layer_u8) - u8_before)
            layer_f32_count.append(len(layer_f32) - f32_before)
        var post_attn_bufs = List[DeviceBuffer[DType.float32]]()
        var post_ffw_bufs = List[DeviceBuffer[DType.float32]]()
        for layer in range(cpu.cfg.block_count):
            if cpu.has_post_attn[layer]:
                post_attn_bufs.append(
                    _upload_values(rt, cpu.post_attn_norms[layer])
                )
            else:
                post_attn_bufs.append(create_zero_f32(rt, 1))
            if cpu.has_post_ffw[layer]:
                post_ffw_bufs.append(
                    _upload_values(rt, cpu.post_ffw_norms[layer])
                )
            else:
                post_ffw_bufs.append(create_zero_f32(rt, 1))
        return DeviceDflashWeights(
            fc_u8^,
            fc_f32^,
            embd_u8^,
            embd_f32^,
            out_u8^,
            out_f32^,
            layer_u8^,
            layer_f32^,
            layer_u8_count^,
            layer_f32_count^,
            layer_u8_index^,
            layer_f32_index^,
            norm_bufs^,
            post_attn_bufs^,
            post_ffw_bufs^,
            cpu.has_post_attn.copy(),
            cpu.has_post_ffw.copy(),
            _upload_values(rt, cpu.enc_output_norm),
            _upload_values(rt, cpu.output_norm),
        )

    def __init__(
        out self,
        var fc_u8: List[DeviceSlotU8],
        var fc_f32: List[DeviceSlotF32],
        var embd_u8: List[DeviceSlotU8],
        var embd_f32: List[DeviceSlotF32],
        var out_u8: List[DeviceSlotU8],
        var out_f32: List[DeviceSlotF32],
        var layer_u8: List[DeviceSlotU8],
        var layer_f32: List[DeviceSlotF32],
        var layer_u8_count: List[Int],
        var layer_f32_count: List[Int],
        var layer_u8_index: List[Int],
        var layer_f32_index: List[Int],
        var norm_bufs: List[DeviceBuffer[DType.float32]],
        var post_attn_bufs: List[DeviceBuffer[DType.float32]],
        var post_ffw_bufs: List[DeviceBuffer[DType.float32]],
        var has_post_attn: List[Bool],
        var has_post_ffw: List[Bool],
        var enc_output_norm_buf: DeviceBuffer[DType.float32],
        var output_norm_buf: DeviceBuffer[DType.float32],
    ):
        self.fc_u8 = fc_u8^
        self.fc_f32 = fc_f32^
        self.embd_u8 = embd_u8^
        self.embd_f32 = embd_f32^
        self.out_u8 = out_u8^
        self.out_f32 = out_f32^
        self.layer_u8 = layer_u8^
        self.layer_f32 = layer_f32^
        self.layer_u8_count = layer_u8_count^
        self.layer_f32_count = layer_f32_count^
        self.layer_u8_index = layer_u8_index^
        self.layer_f32_index = layer_f32_index^
        self.norm_bufs = norm_bufs^
        self.post_attn_bufs = post_attn_bufs^
        self.post_ffw_bufs = post_ffw_bufs^
        self.has_post_attn = has_post_attn^
        self.has_post_ffw = has_post_ffw^
        self.enc_output_norm_buf = enc_output_norm_buf^
        self.output_norm_buf = output_norm_buf^

    def slot_u8(self, layer: Int, suffix_index: Int) raises -> DeviceSlotU8:
        # Cycle-1 fix L5: resolve through the build's own
        # (layer, suffix) map. The positional recount this
        # replaces counted every non-norm suffix in this
        # list, so a mixed-dtype layer landed on a
        # neighboring slot (or off the end).
        if (
            layer < 0
            or layer >= len(self.layer_u8_count)
            or suffix_index < 0
            or suffix_index >= DFLASH_SUFFIX_COUNT
        ):
            raise Error(
                "device_dflash_slot_missing: layer "
                + String(layer)
                + " suffix "
                + String(suffix_index)
                + " is outside the built slot table"
            )
        var at = layer * DFLASH_SUFFIX_COUNT + suffix_index
        var idx = self.layer_u8_index[at]
        if idx < 0:
            if self.layer_f32_index[at] >= 0:
                raise Error(
                    "spec_dflash_device_slot_mismatch: layer "
                    + String(layer)
                    + " suffix "
                    + String(suffix_index)
                    + " is not a byte-stored draft slot"
                )
            raise Error(
                "device_dflash_slot_missing: layer "
                + String(layer)
                + " suffix "
                + String(suffix_index)
                + " has no slot in the built table"
            )
        return self.layer_u8[idx].copy()

    def slot_f32(self, layer: Int, suffix_index: Int) raises -> DeviceSlotF32:
        # Cycle-1 fix L5: the build's (layer, suffix) map,
        # as in slot_u8.
        if (
            layer < 0
            or layer >= len(self.layer_f32_count)
            or suffix_index < 0
            or suffix_index >= DFLASH_SUFFIX_COUNT
        ):
            raise Error(
                "device_dflash_slot_missing: layer "
                + String(layer)
                + " suffix "
                + String(suffix_index)
                + " is outside the built slot table"
            )
        var at = layer * DFLASH_SUFFIX_COUNT + suffix_index
        var idx = self.layer_f32_index[at]
        if idx < 0:
            if self.layer_u8_index[at] >= 0:
                raise Error(
                    "spec_dflash_device_slot_mismatch: layer "
                    + String(layer)
                    + " suffix "
                    + String(suffix_index)
                    + " is not an F32 draft slot"
                )
            raise Error(
                "device_dflash_slot_missing: layer "
                + String(layer)
                + " suffix "
                + String(suffix_index)
                + " has no slot in the built table"
            )
        return self.layer_f32[idx].copy()

    def norm_buffer(
        self, layer: Int, suffix_index: Int
    ) raises -> DeviceBuffer[DType.float32]:
        var ordinal = _norm_ordinal(suffix_index)
        if ordinal < 0:
            raise Error(
                "spec_dflash_device_slot_mismatch: suffix "
                + String(suffix_index)
                + " is not a norm slot"
            )
        return self.norm_bufs[layer * 4 + ordinal].copy()


struct DeviceDflashModel(Movable):
    var weights: DeviceDflashWeights
    var cpu: DflashModel
    var cache: DeviceDflashCache
    var wmma: Bool
    var scratch_pool: Bool
    var inject_batched: Bool

    @staticmethod
    def build(
        mut rt: GpuRuntime,
        var cpu: DflashModel,
        cache_capacity: Int,
        wmma: Bool = False,
        scratch_pool: Bool = False,
        inject_batched: Bool = False,
    ) raises -> DeviceDflashModel:
        """wmma is the engine's existing prefill WMMA flag
        (MOJO_ENGINE_PREFILL_WMMA, off by default), threaded
        from the runner: on the block route's GEMM arm it
        selects the WMMA GEMM kernels for byte slots,
        exactly the batch layer's own choice. scratch_pool
        is MOJO_ENGINE_DFLASH_SCRATCH_POOL (cycle-2 fix
        G178), threaded the same way. inject_batched is
        MOJO_ENGINE_DFLASH_INJECT_BATCHED (cycle-2 fix
        G180), threaded identically."""
        var weights = DeviceDflashWeights.build(rt, cpu)
        var cache = DeviceDflashCache.build(rt, cpu.cfg.copy(), cache_capacity)
        _ = emit_span_oneshot("built")
        _ = log_debug(
            "spec.gpu_dflash.model",
            "built layers="
            + String(cpu.cfg.block_count)
            + " capacity="
            + String(cache_capacity),
        )
        return DeviceDflashModel(
            weights^, cpu^, cache^, wmma, scratch_pool, inject_batched
        )

    def __init__(
        out self,
        var weights: DeviceDflashWeights,
        var cpu: DflashModel,
        var cache: DeviceDflashCache,
        wmma: Bool = False,
        scratch_pool: Bool = False,
        inject_batched: Bool = False,
    ):
        self.weights = weights^
        self.cpu = cpu^
        self.cache = cache^
        self.wmma = wmma
        self.scratch_pool = scratch_pool
        self.inject_batched = inject_batched

    def _scratch_f32(
        self, mut rt: GpuRuntime, n: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """One scratch buffer of n floats for a full-write
        consumer (cycle-2 fix G178): the runtime scratch
        pool when the knob is on (contents undefined -
        every routed consumer writes every element before
        any read: the rope kernels cover all pairs, the
        scores kernel writes every (row, head, position)
        element including masked sentinels, the attend
        kernel writes every output element, the residual
        and SwiGLU kernels are elementwise-full, and the
        row placements fill every row - so no zero-fill
        exception exists), the standing zero-filled
        allocation when off."""
        if self.scratch_pool:
            return rt.acquire_f32(n)
        return create_zero_f32(rt, n)

    def _release_scratch(
        self,
        mut rt: GpuRuntime,
        var buf: DeviceBuffer[DType.float32],
        n: Int,
    ) raises:
        """Return a routed buffer to the pool once its
        last launch is enqueued (G178). With the knob off
        the buffer is simply consumed - the standing
        code's scope-end destruction, unchanged."""
        if self.scratch_pool:
            rt.release_f32(buf^, n)

    def cfg(self) -> DflashConfig:
        return self.cpu.cfg.copy()

    def _proj_block(
        self,
        mut rt: GpuRuntime,
        layer: Int,
        suffix_index: Int,
        x_block: DeviceBuffer[DType.float32],
        rows: Int,
    ) raises -> DeviceBuffer[DType.float32]:
        """One draft projection over a whole resident
        block, cross-checked against the CPU slot: the
        block route's launcher for the slot's storage
        (spec/dflash_block_proj.mojo). Replaces the
        GPU-SPEC per-row GEMV chain (one slice + GEMV +
        place per row) with one launch per projection on
        the GEMM route."""
        var cpu_slot = self.cpu.slot(layer, suffix_index)
        if cpu_slot.type_id == DT_F32:
            var fview = self.weights.slot_f32(layer, suffix_index)
            _check_slot(
                fview.name, fview.type_id, fview.rows, fview.cols, cpu_slot
            )
            return _block_proj_f32(rt, fview, cpu_slot, x_block, rows)
        var view = self.weights.slot_u8(layer, suffix_index)
        _check_slot(view.name, view.type_id, view.rows, view.cols, cpu_slot)
        return _block_proj_u8(rt, view, cpu_slot, x_block, rows, self.wmma)

    def _fuse_device(
        self,
        mut rt: GpuRuntime,
        features: List[Float32],
        rows: Int,
    ) raises -> DeviceBuffer[DType.float32]:
        """DflashModel.fuse on device: fc over the whole
        block (one block projection), then the encoder
        output norm over the block."""
        var cond = upload_f32(rt, features)
        var fused: DeviceBuffer[DType.float32]
        if self.cpu.fc.type_id == DT_F32:
            if len(self.weights.fc_f32) != 1:
                raise Error(
                    "spec_dflash_device_slot_mismatch: fc has no"
                    " F32 device view"
                )
            var fview = self.weights.fc_f32[0].copy()
            _check_slot(
                fview.name,
                fview.type_id,
                fview.rows,
                fview.cols,
                self.cpu.fc,
            )
            fused = _block_proj_f32(rt, fview, self.cpu.fc, cond, rows)
        else:
            if len(self.weights.fc_u8) != 1:
                raise Error(
                    "spec_dflash_device_slot_mismatch: fc has no"
                    " byte device view"
                )
            var view = self.weights.fc_u8[0].copy()
            _check_slot(
                view.name, view.type_id, view.rows, view.cols, self.cpu.fc
            )
            fused = _block_proj_u8(
                rt, view, self.cpu.fc, cond, rows, self.wmma
            )
        return _norm_block(
            rt,
            fused,
            self.weights.enc_output_norm_buf,
            rows,
            self.cpu.cfg.hidden,
            self.cpu.cfg.rms_eps,
        )

    def inject_device(
        mut self,
        mut rt: GpuRuntime,
        features: List[Float32],
        positions: List[Int],
    ) raises:
        """DflashModel.inject on device, check for check:
        fuse the conditioning features, project through
        every layer's K/V, per-head-norm and NEOX-rope the
        keys, insert per position into the device cache."""
        if len(positions) == 0:
            raise Error("spec_dflash_empty_input: inject with no positions")
        for i in range(1, len(positions)):
            if positions[i] <= positions[i - 1]:
                raise Error(
                    "spec_dflash_position_conflict: injection"
                    " positions must be strictly increasing within"
                    " one call"
                )
        var total = positions[len(positions) - 1] + 1
        if total > self.cpu.cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: injection reaches "
                + String(total)
                + ", context_length is "
                + String(self.cpu.cfg.context_length)
            )
        if len(features) != len(positions) * self.cpu.conditioning_width:
            raise Error(
                "spec_dflash_conditioning_width: inject got "
                + String(len(features))
                + " floats for "
                + String(len(positions))
                + " positions, width is "
                + String(self.cpu.conditioning_width)
            )
        var rows = len(positions)
        var cfg = self.cpu.cfg.copy()
        var fused = self._fuse_device(rt, features, rows)
        var pos_buf = rt.ctx.enqueue_create_buffer[DType.int32](rows)
        var pos_i32 = List[Int32](capacity=rows)
        for i in range(rows):
            pos_i32.append(Int32(positions[i]))
        pos_buf.enqueue_copy_from(pos_i32.unsafe_ptr())
        var k_w = cfg.k_width()
        var v_w = cfg.v_width()
        var all_k = List[DeviceBuffer[DType.float32]]()
        var all_v = List[DeviceBuffer[DType.float32]]()
        for layer in range(cfg.block_count):
            var k_all = self._proj_block(rt, layer, 2, fused, rows)
            k_all = _norm_block(
                rt,
                k_all,
                self.weights.norm_buffer(layer, 5),
                rows * cfg.kv_heads,
                cfg.key_length,
                cfg.rms_eps,
            )
            var k_roped = self._scratch_f32(rt, rows * k_w)
            var pairs = rows * cfg.kv_heads * (cfg.key_length // 2)
            var grid = (pairs + _ROPE_THREADS - 1) // _ROPE_THREADS
            rt.ctx.enqueue_function[dflash_rope_neox_kernel](
                k_all,
                k_roped,
                pos_buf,
                Int32(cfg.kv_heads),
                Int32(cfg.key_length),
                cfg.rope_freq_base,
                grid_dim=grid,
                block_dim=_ROPE_THREADS,
            )
            all_k.append(k_roped^)
            all_v.append(self._proj_block(rt, layer, 3, fused, rows))
        if self.inject_batched:
            # Cycle-2 fix G180: no per-row assembly - the
            # cache scatters each layer's rows directly
            # from the stacked buffers.
            self.cache.insert_blocks_device(rt, all_k, all_v, positions, rows)
        else:
            # Cycle-2 fix G165 (site 2 twin): validate the
            # whole run before the first insert -
            # insert_block_device's own position rules under
            # its own names, simulated over the run (the
            # batched route's insert_blocks_device does the
            # same internally), so a refusing round inserts
            # nothing instead of leaving the earlier rows
            # committed.
            var appended_sim = self.cache.appended
            for r in range(rows):
                var position = positions[r]
                if position < 0 or position >= self.cache.capacity:
                    raise Error(
                        "spec_dflash_sequence_too_long: insert at"
                        " position "
                        + String(position)
                        + " with device cache capacity "
                        + String(self.cache.capacity)
                    )
                if position > appended_sim:
                    raise Error(
                        "spec_dflash_cache_gap: insert at position "
                        + String(position)
                        + " with device cache length "
                        + String(appended_sim)
                        + "; positions arrive contiguously or"
                        + " overwrite a held position"
                    )
                if position == appended_sim:
                    appended_sim += 1
            for r in range(rows):
                var k_block = self._scratch_f32(rt, cfg.block_count * k_w)
                var v_block = self._scratch_f32(rt, cfg.block_count * v_w)
                for layer in range(cfg.block_count):
                    var k_row = _row_slice(rt, all_k[layer], r, k_w)
                    _row_place(rt, k_block, k_row, layer, k_w)
                    var v_row = _row_slice(rt, all_v[layer], r, v_w)
                    _row_place(rt, v_block, v_row, layer, v_w)
                self.cache.insert_block_device(
                    rt, positions[r], k_block, v_block
                )
                self._release_scratch(rt, k_block^, cfg.block_count * k_w)
                self._release_scratch(rt, v_block^, cfg.block_count * v_w)
        while len(all_k) > 0:
            var dead_k = all_k.pop()
            self._release_scratch(rt, dead_k^, rows * k_w)
        _ = emit_span_oneshot("inject")
        _ = log_debug(
            "spec.gpu_dflash.model",
            "inject rows="
            + String(rows)
            + " cache_len="
            + String(self.cache.len()),
        )

    def _embed_row_device(
        self, mut rt: GpuRuntime, token: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """One embedding row from the draft's own resolved
        embd slot: gpu_embed_token_device's launch over the
        local view (byte tables dequantize; an F32 table is
        a row copy)."""
        var hidden = self.cpu.cfg.hidden
        if token < 0 or token >= self.cpu.embd.rows:
            raise Error(
                "gpu_embedding_bad_token: token "
                + String(token)
                + " outside vocab 0.."
                + String(self.cpu.embd.rows)
            )
        if self.cpu.embd.type_id == DT_F32:
            if len(self.weights.embd_f32) != 1:
                raise Error(
                    "spec_dflash_device_slot_mismatch: embd has no"
                    " F32 device view"
                )
            var fview = self.weights.embd_f32[0].copy()
            _check_slot(
                fview.name, fview.type_id, fview.rows, fview.cols, self.cpu.embd
            )
            return _row_slice(rt, fview.buffer, token, hidden)
        if len(self.weights.embd_u8) != 1:
            raise Error(
                "spec_dflash_device_slot_mismatch: embd has no byte"
                " device view"
            )
        var view = self.weights.embd_u8[0].copy()
        _check_slot(view.name, view.type_id, view.rows, view.cols, self.cpu.embd)
        var out_dev = create_zero_f32(rt, hidden)
        var grid = (hidden + EMB_THREADS - 1) // EMB_THREADS
        rt.ctx.enqueue_function[embedding_dequant_kernel](
            view.buffer,
            out_dev,
            Int32(token),
            Int32(hidden),
            Int32(view.type_id),
            grid_dim=grid,
            block_dim=EMB_THREADS,
        )
        return out_dev^

    def _forward_block_logits_buf(
        mut self,
        mut rt: GpuRuntime,
        tokens: List[Int],
        start_position: Int,
    ) raises -> DeviceBuffer[DType.float32]:
        """DflashModel.forward_block on device, resident
        form: embed the block through the draft's resolved
        embedding slot, run the layer stack, finish with
        the draft output norm + the resolved head (no
        scale/softcap), and return the logits STILL ON
        DEVICE as [rows][vocab]. Callers choose the finish:
        forward_block_device downloads the full logits;
        forward_block_argmax_device reduces them on device
        (Wave P2). The block's rows are NOT inserted into
        the cache (the CPU model's rule)."""
        var cfg = self.cpu.cfg.copy()
        if len(tokens) == 0:
            raise Error("spec_dflash_empty_input: forward_block with no tokens")
        if len(tokens) > cfg.block_size:
            raise Error(
                "spec_dflash_block_too_long: block has "
                + String(len(tokens))
                + " tokens, block_size is "
                + String(cfg.block_size)
            )
        for i in range(len(tokens)):
            if tokens[i] < 0 or tokens[i] >= cfg.vocab_size:
                raise Error(
                    "spec_dflash_token_out_of_range: token "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(cfg.vocab_size)
                )
        if self.cpu.embd.rows != cfg.vocab_size or self.cpu.embd.cols != cfg.hidden:
            raise Error(
                "spec_dflash_missing_target_tensors: embedding"
                " table shape ["
                + String(self.cpu.embd.cols)
                + ", "
                + String(self.cpu.embd.rows)
                + "] cannot serve draft hidden "
                + String(cfg.hidden)
                + " / vocab "
                + String(cfg.vocab_size)
                + " (borrowed target tensors missing or mismatched)"
            )
        if self.cpu.output.rows != cfg.vocab_size or self.cpu.output.cols != cfg.hidden:
            raise Error(
                "spec_dflash_missing_target_tensors: output head"
                " shape cannot serve the draft (see embedding check)"
            )
        if start_position < 0 or start_position + len(tokens) > cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: block at "
                + String(start_position)
                + " with "
                + String(len(tokens))
                + " tokens exceeds context_length "
                + String(cfg.context_length)
            )
        var rows = len(tokens)
        var hidden = cfg.hidden
        var pooled_floats = 0
        var x = self._scratch_f32(rt, rows * hidden)
        pooled_floats += rows * hidden
        for r in range(rows):
            var row_buf = self._embed_row_device(rt, tokens[r])
            _row_place(rt, x, row_buf, r, hidden)
        var pos_buf = rt.ctx.enqueue_create_buffer[DType.int32](rows)
        var pos_list = List[Int32](capacity=rows)
        for r in range(rows):
            pos_list.append(Int32(start_position + r))
        pos_buf.enqueue_copy_from(pos_list.unsafe_ptr())
        var committed = self.cache.len()
        var total = committed + rows
        var q_w = cfg.q_width()
        var k_w = cfg.k_width()
        for layer in range(cfg.block_count):
            var h = _norm_block(
                rt, x, self.weights.norm_buffer(layer, 0), rows, hidden, cfg.rms_eps
            )
            var q = self._proj_block(rt, layer, 1, h, rows)
            var k = self._proj_block(rt, layer, 2, h, rows)
            var v = self._proj_block(rt, layer, 3, h, rows)
            q = _norm_block(
                rt,
                q,
                self.weights.norm_buffer(layer, 4),
                rows * cfg.q_heads,
                cfg.key_length,
                cfg.rms_eps,
            )
            k = _norm_block(
                rt,
                k,
                self.weights.norm_buffer(layer, 5),
                rows * cfg.kv_heads,
                cfg.key_length,
                cfg.rms_eps,
            )
            var q_roped = self._scratch_f32(rt, rows * q_w)
            pooled_floats += rows * q_w
            var q_pairs = rows * cfg.q_heads * (cfg.key_length // 2)
            rt.ctx.enqueue_function[dflash_rope_neox_kernel](
                q,
                q_roped,
                pos_buf,
                Int32(cfg.q_heads),
                Int32(cfg.key_length),
                cfg.rope_freq_base,
                grid_dim=(q_pairs + _ROPE_THREADS - 1) // _ROPE_THREADS,
                block_dim=_ROPE_THREADS,
            )
            var k_roped = self._scratch_f32(rt, rows * k_w)
            pooled_floats += rows * k_w
            var k_pairs = rows * cfg.kv_heads * (cfg.key_length // 2)
            rt.ctx.enqueue_function[dflash_rope_neox_kernel](
                k,
                k_roped,
                pos_buf,
                Int32(cfg.kv_heads),
                Int32(cfg.key_length),
                cfg.rope_freq_base,
                grid_dim=(k_pairs + _ROPE_THREADS - 1) // _ROPE_THREADS,
                block_dim=_ROPE_THREADS,
            )
            var layout_host = dflash_cache_layout(cfg, layer)
            var layout_buf = rt.ctx.enqueue_create_buffer[DType.int32](
                DFLASH_LAYOUT_LEN
            )
            var layout_i32 = List[Int32](capacity=DFLASH_LAYOUT_LEN)
            for i in range(DFLASH_LAYOUT_LEN):
                layout_i32.append(Int32(layout_host[i]))
            layout_buf.enqueue_copy_from(layout_i32.unsafe_ptr())
            var scores = self._scratch_f32(rt, rows * cfg.q_heads * total)
            pooled_floats += rows * cfg.q_heads * total
            var span = rows * cfg.q_heads * total
            rt.ctx.enqueue_function[dflash_block_scores_kernel](
                q_roped,
                self.cache.keys,
                k_roped,
                scores,
                layout_buf,
                Int32(committed),
                Int32(total),
                Int32(rows),
                Int32(cfg.q_heads),
                Int32(cfg.gqa_group()),
                Int32(cfg.key_length),
                Float32(1.0) / sqrt(Float32(cfg.key_length)),
                Int32(1) if cfg.causal_attention else Int32(0),
                Int32(cfg.sliding_window) if cfg.is_sliding(layer) else Int32(0),
                Int32(start_position),
                grid_dim=(span + 255) // 256,
                block_dim=256,
            )
            self._release_scratch(rt, q_roped^, rows * q_w)
            self._release_scratch(rt, k_roped^, rows * k_w)
            var attn = self._scratch_f32(rt, rows * cfg.attn_out_width())
            pooled_floats += rows * cfg.attn_out_width()
            rt.ctx.enqueue_function[dflash_block_attend_kernel](
                scores,
                self.cache.values,
                v,
                attn,
                layout_buf,
                Int32(committed),
                Int32(total),
                Int32(cfg.q_heads),
                Int32(cfg.gqa_group()),
                Int32(cfg.value_length),
                grid_dim=rows * cfg.q_heads,
                block_dim=cfg.value_length,
            )
            self._release_scratch(rt, scores^, rows * cfg.q_heads * total)
            # No attention gate in the draft (the CPU chain
            # goes attention -> out projection directly).
            var out = self._proj_block(rt, layer, 6, attn, rows)
            self._release_scratch(rt, attn^, rows * cfg.attn_out_width())
            if self.weights.has_post_attn[layer]:
                out = _norm_block(
                    rt,
                    out,
                    self.weights.post_attn_bufs[layer],
                    rows,
                    hidden,
                    cfg.rms_eps,
                )
            var x2 = self._scratch_f32(rt, rows * hidden)
            pooled_floats += rows * hidden
            rt.ctx.enqueue_function[residual_add_kernel](
                x,
                out,
                x2,
                Int32(rows * hidden),
                grid_dim=(rows * hidden + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            self._release_scratch(rt, x^, rows * hidden)
            var h2 = _norm_block(
                rt, x2, self.weights.norm_buffer(layer, 7), rows, hidden, cfg.rms_eps
            )
            var ffn_w = self.cpu.slot(layer, 8).rows
            var g = self._proj_block(rt, layer, 8, h2, rows)
            var u = self._proj_block(rt, layer, 9, h2, rows)
            var act = self._scratch_f32(rt, rows * ffn_w)
            pooled_floats += rows * ffn_w
            rt.ctx.enqueue_function[swiglu_kernel](
                g,
                u,
                act,
                Int32(rows * ffn_w),
                grid_dim=(rows * ffn_w + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            var ffn = self._proj_block(rt, layer, 10, act, rows)
            self._release_scratch(rt, act^, rows * ffn_w)
            if self.weights.has_post_ffw[layer]:
                ffn = _norm_block(
                    rt,
                    ffn,
                    self.weights.post_ffw_bufs[layer],
                    rows,
                    hidden,
                    cfg.rms_eps,
                )
            var x_next = self._scratch_f32(rt, rows * hidden)
            pooled_floats += rows * hidden
            rt.ctx.enqueue_function[residual_add_kernel](
                x2,
                ffn,
                x_next,
                Int32(rows * hidden),
                grid_dim=(rows * hidden + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            self._release_scratch(rt, x2^, rows * hidden)
            x = x_next^
        var normed = _norm_block(
            rt, x, self.weights.output_norm_buf, rows, hidden, cfg.rms_eps
        )
        self._release_scratch(rt, x^, rows * hidden)
        var logits: DeviceBuffer[DType.float32]
        if self.cpu.output.type_id == DT_F32:
            if len(self.weights.out_f32) != 1:
                raise Error(
                    "spec_dflash_device_slot_mismatch: output has"
                    " no F32 device view"
                )
            var fview = self.weights.out_f32[0].copy()
            _check_slot(
                fview.name,
                fview.type_id,
                fview.rows,
                fview.cols,
                self.cpu.output,
            )
            logits = _block_proj_f32(rt, fview, self.cpu.output, normed, rows)
        else:
            if len(self.weights.out_u8) != 1:
                raise Error(
                    "spec_dflash_device_slot_mismatch: output has"
                    " no byte device view"
                )
            var view = self.weights.out_u8[0].copy()
            _check_slot(
                view.name,
                view.type_id,
                view.rows,
                view.cols,
                self.cpu.output,
            )
            logits = _block_proj_u8(
                rt, view, self.cpu.output, normed, rows, self.wmma
            )
        _ = log_debug(
            "spec.gpu_dflash.model",
            "forward rows="
            + String(rows)
            + " start="
            + String(start_position)
            + " committed="
            + String(committed),
        )
        if self.scratch_pool:
            _ = log_debug(
                "spec.gpu_dflash.model",
                "scratch_pool zero_fill_saved_bytes="
                + String(pooled_floats * 4)
                + " rows="
                + String(rows)
                + " total="
                + String(total),
            )
        return logits^

    def forward_block_device(
        mut self,
        mut rt: GpuRuntime,
        tokens: List[Int],
        start_position: Int,
    ) raises -> List[Float32]:
        """The GPU-SPEC finish: the resident forward plus
        the full [rows][vocab] logits download. The
        sampled path needs the whole distribution; the
        greedy path uses forward_block_argmax_device."""
        var logits = self._forward_block_logits_buf(rt, tokens, start_position)
        return download_f32(rt, logits, len(tokens) * self.cpu.output.rows)

    def forward_block_argmax_device(
        mut self,
        mut rt: GpuRuntime,
        tokens: List[Int],
        start_position: Int,
    ) raises -> List[Int]:
        """Wave P2 finish: the resident forward plus the
        on-device per-row argmax (spec/gpu_argmax.mojo).
        Downloads one Int32 per row instead of the whole
        [rows][vocab] logits block - the greedy propose
        consumes only the argmax, and the device argmax
        equals spec_argmax_row exactly (the combine is a
        total order with the scan's tie and NaN rules)."""
        var logits = self._forward_block_logits_buf(rt, tokens, start_position)
        return row_argmax_device(rt, logits, len(tokens), self.cpu.output.rows)
