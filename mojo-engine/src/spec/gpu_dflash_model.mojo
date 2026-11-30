# gpu_dflash_model.mojo - Wave GPU-SPEC: the DFlash draft
# model ON DEVICE - residency, inject, block forward.
#
# The device twin of DflashModel (spec/dflash_model.mojo),
# built to the wave's wiring law: the draft's weights are
# uploaded ONCE through the engine's own upload path
# (gpu/context's upload_u8 / upload_f32, the same calls
# DeviceWeights._add_slot makes, wrapped in launcher views
# by the local _upload_slot_* helpers), and the forward runs the
# target's proven kernel machinery - the tuned GEMV family
# for every projection (per block row; the draft block is
# 16 rows and the GEMV is the decode-shaped kernel),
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
# mismatch (a device view disagreeing with the CPU slot).
# Diag: spec.gpu_dflash.model events.

from std.math import sqrt

from max.gpu.host import DeviceBuffer

from diag import log_debug
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
    upload_u8,
)
from gpu.device_kv import kv_row_copy_kernel
from gpu.weights import DeviceSlotF32, DeviceSlotU8
from kernels.f32_gemv import (
    f16_gemv_kernel,
    f32_gemv_kernel,
    THREADS as DF_THREADS,
    ROWS_PER_WG as DF_ROWS_PER_WG,
)
from kernels.k1_gemv import (
    k1_gemv_kernel,
    THREADS as K1_THREADS,
    ROWS_PER_WG as K1_ROWS_PER_WG,
)
from kernels.q5k_gemv import (
    q5k_gemv_kernel,
    THREADS as Q5_THREADS,
    ROWS_PER_WG as Q5_ROWS_PER_WG,
)
from kernels.q6k_gemv import q6k_gemv_kernel, THREADS as Q6_THREADS
from model.gpu_layer import GATE_THREADS
from model.model import DT_F32, TensorSlot
from ops.gpu_embedding import EMB_THREADS, embedding_dequant_kernel
from ops.residual import residual_add_kernel
from ops.rms_norm import RMS_THREADS, rms_norm_kernel
from ops.swiglu import swiglu_kernel
from spec.dflash_config import DflashConfig
from spec.dflash_model import DFLASH_SUFFIX_COUNT, DflashModel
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


def _gemv_u8(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    x_buf: DeviceBuffer[DType.float32],
) raises -> DeviceBuffer[DType.float32]:
    """One tuned GEMV launch for a byte-stored draft slot:
    gpu_layer._gemv_u8_buf's plain variants and grids,
    verbatim geometry."""
    var y_dev = create_zero_f32(rt, view.rows)
    if view.type_id == 12:  # Q4_K
        rt.ctx.enqueue_function[k1_gemv_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // K1_ROWS_PER_WG,
            block_dim=K1_THREADS,
        )
    elif view.type_id == 14:  # Q6_K
        rt.ctx.enqueue_function[q6k_gemv_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows,
            block_dim=Q6_THREADS,
        )
    elif view.type_id == 13:  # Q5_K
        rt.ctx.enqueue_function[q5k_gemv_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // Q5_ROWS_PER_WG,
            block_dim=Q5_THREADS,
        )
    elif view.type_id == 1:  # F16
        rt.ctx.enqueue_function[f16_gemv_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            grid_dim=view.rows // DF_ROWS_PER_WG,
            block_dim=DF_THREADS,
        )
    else:
        raise Error(
            "spec_dflash_device_slot_mismatch: "
            + view.name
            + " reached the byte GEMV path with ggml type id "
            + String(view.type_id)
        )
    return y_dev^


def _gemv_f32(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    x_buf: DeviceBuffer[DType.float32],
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, view.rows)
    rt.ctx.enqueue_function[f32_gemv_kernel](
        view.buffer,
        x_buf,
        y_dev,
        Int32(view.cols),
        grid_dim=view.rows,
        block_dim=DF_THREADS,
    )
    return y_dev^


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
                    continue
                if slot.type_id == DT_F32:
                    layer_f32.append(_upload_slot_f32(rt, slot^))
                else:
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
        self.norm_bufs = norm_bufs^
        self.post_attn_bufs = post_attn_bufs^
        self.post_ffw_bufs = post_ffw_bufs^
        self.has_post_attn = has_post_attn^
        self.has_post_ffw = has_post_ffw^
        self.enc_output_norm_buf = enc_output_norm_buf^
        self.output_norm_buf = output_norm_buf^

    def slot_u8(self, layer: Int, suffix_index: Int) raises -> DeviceSlotU8:
        var base = 0
        for l in range(layer):
            base += self.layer_u8_count[l]
        var seen = -1
        for suffix in range(DFLASH_SUFFIX_COUNT):
            if _norm_ordinal(suffix) >= 0:
                continue
            seen += 1
            if suffix == suffix_index:
                return self.layer_u8[base + seen].copy()
        raise Error(
            "spec_dflash_device_slot_mismatch: layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " is not a byte-stored draft slot"
        )

    def slot_f32(self, layer: Int, suffix_index: Int) raises -> DeviceSlotF32:
        var base = 0
        for l in range(layer):
            base += self.layer_f32_count[l]
        var seen = -1
        for suffix in range(DFLASH_SUFFIX_COUNT):
            if _norm_ordinal(suffix) >= 0:
                continue
            seen += 1
            if suffix == suffix_index:
                return self.layer_f32[base + seen].copy()
        raise Error(
            "spec_dflash_device_slot_mismatch: layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " is not an F32 draft slot"
        )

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

    @staticmethod
    def build(
        mut rt: GpuRuntime,
        var cpu: DflashModel,
        cache_capacity: Int,
    ) raises -> DeviceDflashModel:
        var weights = DeviceDflashWeights.build(rt, cpu)
        var cache = DeviceDflashCache.build(rt, cpu.cfg.copy(), cache_capacity)
        _ = log_debug(
            "spec.gpu_dflash.model",
            "built layers="
            + String(cpu.cfg.block_count)
            + " capacity="
            + String(cache_capacity),
        )
        return DeviceDflashModel(weights^, cpu^, cache^)

    def __init__(
        out self,
        var weights: DeviceDflashWeights,
        var cpu: DflashModel,
        var cache: DeviceDflashCache,
    ):
        self.weights = weights^
        self.cpu = cpu^
        self.cache = cache^

    def cfg(self) -> DflashConfig:
        return self.cpu.cfg.copy()

    def _proj(
        self,
        mut rt: GpuRuntime,
        layer: Int,
        suffix_index: Int,
        x_buf: DeviceBuffer[DType.float32],
    ) raises -> DeviceBuffer[DType.float32]:
        """One draft projection for one row through the
        tuned GEMV family, cross-checked against the CPU
        slot."""
        var cpu_slot = self.cpu.slot(layer, suffix_index)
        if cpu_slot.type_id == DT_F32:
            var fview = self.weights.slot_f32(layer, suffix_index)
            _check_slot(
                fview.name, fview.type_id, fview.rows, fview.cols, cpu_slot
            )
            return _gemv_f32(rt, fview, x_buf)
        var view = self.weights.slot_u8(layer, suffix_index)
        _check_slot(view.name, view.type_id, view.rows, view.cols, cpu_slot)
        return _gemv_u8(rt, view, x_buf)

    def _proj_rows(
        self,
        mut rt: GpuRuntime,
        layer: Int,
        suffix_index: Int,
        x_block: DeviceBuffer[DType.float32],
        rows: Int,
        in_width: Int,
        out_width: Int,
    ) raises -> DeviceBuffer[DType.float32]:
        """A projection over a whole resident block, row by
        row through the GEMV chain (the draft block is
        small; the per-row form is the decode-shaped one).
        """
        var out_block = create_zero_f32(rt, rows * out_width)
        for r in range(rows):
            var x_row = _row_slice(rt, x_block, r, in_width)
            var y_row = self._proj(rt, layer, suffix_index, x_row)
            _row_place(rt, out_block, y_row, r, out_width)
        return out_block^

    def _fuse_device(
        self,
        mut rt: GpuRuntime,
        features: List[Float32],
        rows: Int,
    ) raises -> DeviceBuffer[DType.float32]:
        """DflashModel.fuse on device: fc per row, then the
        encoder output norm over the block."""
        var cond = upload_f32(rt, features)
        var fused = create_zero_f32(rt, rows * self.cpu.cfg.hidden)
        for r in range(rows):
            var x_row = _row_slice(rt, cond, r, self.cpu.conditioning_width)
            var y_row: DeviceBuffer[DType.float32]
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
                y_row = _gemv_f32(rt, fview, x_row)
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
                y_row = _gemv_u8(rt, view, x_row)
            _row_place(rt, fused, y_row, r, self.cpu.cfg.hidden)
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
            var k_all = self._proj_rows(
                rt, layer, 2, fused, rows, cfg.hidden, k_w
            )
            k_all = _norm_block(
                rt,
                k_all,
                self.weights.norm_buffer(layer, 5),
                rows * cfg.kv_heads,
                cfg.key_length,
                cfg.rms_eps,
            )
            var k_roped = create_zero_f32(rt, rows * k_w)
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
            all_v.append(self._proj_rows(rt, layer, 3, fused, rows, cfg.hidden, v_w))
        for r in range(rows):
            var k_block = create_zero_f32(rt, cfg.block_count * k_w)
            var v_block = create_zero_f32(rt, cfg.block_count * v_w)
            for layer in range(cfg.block_count):
                var k_row = _row_slice(rt, all_k[layer], r, k_w)
                _row_place(rt, k_block, k_row, layer, k_w)
                var v_row = _row_slice(rt, all_v[layer], r, v_w)
                _row_place(rt, v_block, v_row, layer, v_w)
            self.cache.insert_block_device(rt, positions[r], k_block, v_block)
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

    def forward_block_device(
        mut self,
        mut rt: GpuRuntime,
        tokens: List[Int],
        start_position: Int,
    ) raises -> List[Float32]:
        """DflashModel.forward_block on device: embed the
        block through the draft's resolved embedding slot,
        run the layer stack, finish with the draft output
        norm + the resolved head (no scale/softcap).
        Returns logits [rows][vocab]. The block's rows are
        NOT inserted into the cache (the CPU model's
        rule)."""
        var cfg = self.cpu.cfg.copy()
        if len(tokens) == 0:
            raise Error("spec_dflash_empty_input: forward_block with no tokens")
        if len(tokens) > cfg.block_size:
            raise Error(
                "spec_dflash_bad_shape: block has "
                + String(len(tokens))
                + " tokens, block_size is "
                + String(cfg.block_size)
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
        var x = create_zero_f32(rt, rows * hidden)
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
        var v_w = cfg.v_width()
        for layer in range(cfg.block_count):
            var h = _norm_block(
                rt, x, self.weights.norm_buffer(layer, 0), rows, hidden, cfg.rms_eps
            )
            var q = self._proj_rows(rt, layer, 1, h, rows, hidden, q_w)
            var k = self._proj_rows(rt, layer, 2, h, rows, hidden, k_w)
            var v = self._proj_rows(rt, layer, 3, h, rows, hidden, v_w)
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
            var q_roped = create_zero_f32(rt, rows * q_w)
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
            var k_roped = create_zero_f32(rt, rows * k_w)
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
            var scores = create_zero_f32(rt, rows * cfg.q_heads * total)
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
            var attn = create_zero_f32(rt, rows * cfg.attn_out_width())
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
            # No attention gate in the draft (the CPU chain
            # goes attention -> out projection directly).
            var out = self._proj_rows(
                rt, layer, 6, attn, rows, cfg.attn_out_width(), hidden
            )
            if self.weights.has_post_attn[layer]:
                out = _norm_block(
                    rt,
                    out,
                    self.weights.post_attn_bufs[layer],
                    rows,
                    hidden,
                    cfg.rms_eps,
                )
            var x2 = create_zero_f32(rt, rows * hidden)
            rt.ctx.enqueue_function[residual_add_kernel](
                x,
                out,
                x2,
                Int32(rows * hidden),
                grid_dim=(rows * hidden + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            var h2 = _norm_block(
                rt, x2, self.weights.norm_buffer(layer, 7), rows, hidden, cfg.rms_eps
            )
            var ffn_w = self.cpu.slot(layer, 8).rows
            var g = self._proj_rows(rt, layer, 8, h2, rows, hidden, ffn_w)
            var u = self._proj_rows(rt, layer, 9, h2, rows, hidden, ffn_w)
            var act = create_zero_f32(rt, rows * ffn_w)
            rt.ctx.enqueue_function[swiglu_kernel](
                g,
                u,
                act,
                Int32(rows * ffn_w),
                grid_dim=(rows * ffn_w + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            var ffn = self._proj_rows(rt, layer, 10, act, rows, ffn_w, hidden)
            if self.weights.has_post_ffw[layer]:
                ffn = _norm_block(
                    rt,
                    ffn,
                    self.weights.post_ffw_bufs[layer],
                    rows,
                    hidden,
                    cfg.rms_eps,
                )
            var x_next = create_zero_f32(rt, rows * hidden)
            rt.ctx.enqueue_function[residual_add_kernel](
                x2,
                ffn,
                x_next,
                Int32(rows * hidden),
                grid_dim=(rows * hidden + GATE_THREADS - 1) // GATE_THREADS,
                block_dim=GATE_THREADS,
            )
            x = x_next^
        var normed = _norm_block(
            rt, x, self.weights.output_norm_buf, rows, hidden, cfg.rms_eps
        )
        var vocab = self.cpu.output.rows
        var logits = create_zero_f32(rt, rows * vocab)
        for r in range(rows):
            var x_row = _row_slice(rt, normed, r, hidden)
            var y_row: DeviceBuffer[DType.float32]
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
                y_row = _gemv_f32(rt, fview, x_row)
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
                y_row = _gemv_u8(rt, view, x_row)
            _row_place(rt, logits, y_row, r, vocab)
        var out_list = download_f32(rt, logits, rows * vocab)
        _ = log_debug(
            "spec.gpu_dflash.model",
            "forward rows="
            + String(rows)
            + " start="
            + String(start_position)
            + " committed="
            + String(committed),
        )
        return out_list^
