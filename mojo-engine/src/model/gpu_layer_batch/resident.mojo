# gpu_layer_batch/resident.mojo - the device-resident launch helpers and the KV append chain.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Buffer-to-buffer launches, the store-seam scatter/append trio, the attention coordinator.
#

from attention.attention import (
    ATTN_THREADS,
    attn_split_count,
    attn_validate_tile,
)
from attention.upstream_bf16 import attention_upstream_bf16_buf
from diag import log_debug
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    create_zero_i32,
    download_i32,
)
from gpu.device_kv import kv_append_batch_plan
from gpu.kv_store import DeviceKvStore
from gpu.weights import (
    DeviceSlotF32,
    DeviceSlotU8,
    DeviceWeights,
)
from kernels.dequant.dequant_f16 import (
    DEQUANT_F16_FAST_THREADS,
    DEQUANT_F16_THREADS,
    dequant_f16_grid,
    q4k_dequant_f16_fast_kernel,
    q4k_dequant_f16_kernel,
    q5k_dequant_f16_fast_kernel,
    q5k_dequant_f16_kernel,
    q6k_dequant_f16_fast_kernel,
    q6k_dequant_f16_kernel,
)
from kernels.f32_gemv.f32_gemv import (
    THREADS as F_THREADS,
)
from kernels.gemm.gemm import (
    f32_gemm_kernel,
    f32_gemm_tiled_kernel,
    gemm_k1_grid,
    gemm_k1_tiled_grid,
    gemm_plain_grid,
    gemm_tiled_grid,
    k1_gemm_kernel,
    k1_gemm_tiled_kernel,
    q5k_gemm_kernel,
    q5k_gemm_tiled_bd_kernel,
    q5k_gemm_tiled_kernel,
    q6k_gemm_kernel,
    q6k_gemm_tiled_bd_kernel,
    q6k_gemm_tiled_kernel,
)
from kernels.gemm.gemm_f16_wmma import (
    WMMA_BIG_THREADS,
    f16_gemm_wmma_big_dbuf_kernel,
    f16_gemm_wmma_big_kernel,
    f16_gemm_wmma_wide_kernel,
    wmma_big_grid,
)
from kernels.gemm.gemm_wmma import (
    WMMA_THREADS,
    q4k_gemm_wmma_hdrcache_kernel,
    q4k_gemm_wmma_kernel,
    q5k_gemm_wmma_hdrcache_kernel,
    q5k_gemm_wmma_kernel,
    q6k_gemm_wmma_hdrcache_kernel,
    q6k_gemm_wmma_kernel,
    wmma_grid,
)
from kernels.gemm.gemm_wmma_wide import (
    WMMA_WIDE_THREADS,
    q4k_gemm_wmma_wide_kernel,
    q5k_gemm_wmma_wide_kernel,
    q6k_gemm_wmma_wide_kernel,
    wmma_wide_grid,
)
from kernels.k1_gemv.k1_gemv import (
    THREADS as K1_THREADS,
)
from kernels.q6k_gemv.q6k_gemv import (
    THREADS as Q6_THREADS,
)
from max.gpu import block_dim
from max.gpu.host import DeviceBuffer
from model.gpu_layer.gate import attn_gate_kernel
from model.gpu_layer.helpers import (
    GATE_THREADS,
    gpu_layer_check_norm,
    rope_launch_shape,
)
from model.gpu_layer_batch.attn_gqa import (
    _launch_batch_tiled_gqa,
    gpu_layer_check_attention_gqa,
)
from model.gpu_layer_batch.attn_splitdot import (
    _launch_batch_tiled_gqa_splitdot,
    gpu_layer_check_attention_gqa_splitdot,
)
from model.gpu_layer_batch.attn_wave_e import (
    _launch_batch_tiled,
    attention_batch_merge_kernel,
)
from model.gpu_layer_batch.helpers import (
    batch_attention_stored,
    gpu_layer_check_prefill_dequant_f16,
    gpu_layer_check_prefill_dequant_f16_big,
    gpu_layer_check_prefill_dequant_f16_dbuf,
    gpu_layer_check_prefill_dequant_f16_fast,
    gpu_layer_check_prefill_wmma,
    gpu_layer_check_prefill_wmma_wide,
    gpu_layer_check_proj_batch,
)
from model.model import (
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    GlimmerModel,
    LAYER_SUFFIX_COUNT,
)
from ops.residual import residual_add_kernel
from ops.rms_norm import (
    RMS_THREADS,
    rms_norm_kernel,
)
from ops.rope import rope_kernel
from ops.swiglu import swiglu_kernel
from std.math import sqrt




# ---- device-resident launch helpers --------------------------
#
# The Wave D batch step's launches, chained on DeviceBuffers:
# no upload, no download, no per-op sync (the context's single
# queue orders the launches; the one sync happens in
# download_f32 at the layer boundary). Launch geometry mirrors
# the Wave D host helpers of this file site for site (GEMM
# grids/block dims, rms_norm grid = row count, gate/SwiGLU
# grids from GATE_THREADS) - the kernels did not change.


def _rms_norm_buf_batch(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    w_buf: DeviceBuffer[DType.float32],
    row_len: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    gpu_layer_check_norm(n, row_len, row_len)
    var rows = n // row_len
    var y_dev = create_zero_f32(rt, n)
    rt.ctx.enqueue_function[rms_norm_kernel](
        x_buf,
        w_buf,
        y_dev,
        Int32(row_len),
        eps,
        grid_dim=rows,
        block_dim=RMS_THREADS,
    )
    return y_dev^


def _gemm_u8_buf_batch(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
    wmma: Bool = False,
    wmma_wide: Bool = False,
    dequant_f16: Bool = False,
    dequant_f16_big: Bool = False,
    dequant_f16_fast: Bool = False,
    dequant_f16_dbuf: Bool = False,
    dequant_f16_arena: Bool = False,
    blockdecode: Bool = False,
    wmma_hdrcache: Bool = False,
    dequant_f16_cache: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """One GEMM launch for a byte-stored slot over the whole
    resident batch; tiled structure at or above
    tiled_min_batch. Launch geometry as the Wave D
    _gemm_u8_batch site. With wmma=True (Wave F2, config
    MOJO_ENGINE_PREFILL_WMMA) the launch is the WMMA kernel
    for the slot's shape instead, validated by name first;
    with wmma_wide=True as well (Wave W1, config
    MOJO_ENGINE_PREFILL_WMMA_WIDE) it is the wide-tile
    WMMA kernel, validated by the wide validator (which
    includes the F2 checks plus the full-wide-tile batch
    rule). With dequant_f16=True (Beat-It Wave 1, config
    MOJO_ENGINE_PREFILL_DEQUANT_F16) the slot is first
    dequantized ONCE into an F16 scratch buffer (kernels/
    dequant_f16.mojo) and the wide-tile F16 WMMA kernel
    (kernels/gemm_f16_wmma.mojo) runs over it; the route
    supersedes the wmma flags for byte slots and is
    validated by gpu_layer_check_prefill_dequant_f16.
    With dequant_f16_big=True as well (Beat-It Wave 2,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG) the same
    dequantized scratch feeds the big-tile (128x64) F16
    WMMA kernel instead, validated by
    gpu_layer_check_prefill_dequant_f16_big.
    With dequant_f16_fast=True (Beat-It Wave 3, config
    MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST) the scratch
    itself is filled by the vectorized fast dequant
    kernels instead of the wave-1 per-element kernels
    (bit-identical operands), composing with either
    GEMM kernel of the route, validated by
    gpu_layer_check_prefill_dequant_f16_fast when the
    big check does not already cover the slot.
    With dequant_f16_dbuf=True as well (Beat-It Wave 4,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF) the
    same dequantized scratch feeds the double-buffered
    big-tile F16 WMMA kernel instead (two LDS buffer
    sets, the next K step's loads issued before the
    current step's WMMA block), validated by
    gpu_layer_check_prefill_dequant_f16_dbuf; it stands
    only with dequant_f16_big and is selected ahead of
    it here.
    The scratch buffer is per call: rows*cols F16,
    allocated on the context and released with the call.
    With dequant_f16_arena=True as well (Beat-It Wave 8,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA) the
    route's buffer provisioning changes and nothing
    else: the scratch is the runtime's one grow-only
    arena buffer (GpuRuntime.dequant_f16_scratch)
    instead of a per-call allocation, and the output
    buffer is created uninitialized instead of
    zero-filled. The output half is safe by the
    full-write audit of the three F16 WMMA kernels this
    route launches: their grids cover every (batch,
    output) tile and their epilogues store every
    in-range element, suppressing stores only outside
    the output's own extent, so no element of the
    output is ever read before the GEMM writes it (the
    ScratchPool full-write law, gpu/scratch.mojo, is
    the same contract on the decode side). The arena
    half is safe by queue order: the scratch is dead
    once its GEMM launch is enqueued, and the next
    call's dequant writes are enqueued after that GEMM
    on the context's single in-order queue. Operands,
    kernels, and launch order are unchanged, so the
    route's product is bit-identical with the arena on
    or off. The arena stands only inside the dequant
    route; outside it the flag has no effect.
    All defaults False are launch-for-launch the pre-F2
    tree.
    """
    gpu_layer_check_proj_batch(
        view.name, view.type_id, view.rows, view.cols, batch, batch * view.cols
    )
    var y_dev: DeviceBuffer[DType.float32]
    if dequant_f16 and (dequant_f16_arena or dequant_f16_cache):
        y_dev = rt.ctx.enqueue_create_buffer[DType.float32](
            batch * view.rows
        )
    else:
        y_dev = create_zero_f32(rt, batch * view.rows)
    if dequant_f16:
        if dequant_f16_dbuf:
            gpu_layer_check_prefill_dequant_f16_dbuf(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        elif dequant_f16_big:
            gpu_layer_check_prefill_dequant_f16_big(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        elif dequant_f16_fast:
            gpu_layer_check_prefill_dequant_f16_fast(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        else:
            gpu_layer_check_prefill_dequant_f16(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        var scratch: DeviceBuffer[DType.float16]
        var skip_dequant = False
        if dequant_f16_cache:
            # Cycle-2 fix G084: the per-slot cache takes
            # precedence over the arena. First prefill of
            # a slot fills its persistent buffer with the
            # dequant launches below; later prefills skip
            # them entirely (the buffer already holds the
            # slot's dequantized weights).
            var got = rt.dequant_f16_cached(
                view.name
                + ":"
                + String(view.rows)
                + "x"
                + String(view.cols)
                + ":"
                + String(view.type_id),
                view.rows,
                view.cols,
            )
            scratch = got[0].copy()
            skip_dequant = got[1]
        elif dequant_f16_arena:
            scratch = rt.dequant_f16_scratch(view.rows * view.cols)
        else:
            scratch = rt.ctx.enqueue_create_buffer[DType.float16](
                view.rows * view.cols
            )
        var dq_grid = dequant_f16_grid(view.rows, view.cols)
        if not skip_dequant:
            if dequant_f16_fast:
                if view.type_id == DT_Q4_K:
                    rt.ctx.enqueue_function[q4k_dequant_f16_fast_kernel](
                        view.buffer,
                        scratch,
                        Int32(view.cols),
                        grid_dim=dq_grid,
                        block_dim=DEQUANT_F16_FAST_THREADS,
                    )
                elif view.type_id == DT_Q6_K:
                    rt.ctx.enqueue_function[q6k_dequant_f16_fast_kernel](
                        view.buffer,
                        scratch,
                        Int32(view.cols),
                        grid_dim=dq_grid,
                        block_dim=DEQUANT_F16_FAST_THREADS,
                    )
                else:
                    rt.ctx.enqueue_function[q5k_dequant_f16_fast_kernel](
                        view.buffer,
                        scratch,
                        Int32(view.cols),
                        grid_dim=dq_grid,
                        block_dim=DEQUANT_F16_FAST_THREADS,
                    )
            elif view.type_id == DT_Q4_K:
                rt.ctx.enqueue_function[q4k_dequant_f16_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_THREADS,
                )
            elif view.type_id == DT_Q6_K:
                rt.ctx.enqueue_function[q6k_dequant_f16_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q5k_dequant_f16_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_THREADS,
                )
        if dequant_f16_dbuf:
            rt.ctx.enqueue_function[f16_gemm_wmma_big_dbuf_kernel](
                scratch,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_big_grid(view.rows, batch),
                block_dim=WMMA_BIG_THREADS,
            )
            _ = log_debug(
                "gpu.layer",
                "gemm resident dequant f16 wmma big dbuf "
                + view.name
                + " batch="
                + String(batch)
                + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
            )
            return y_dev^
        if dequant_f16_big:
            rt.ctx.enqueue_function[f16_gemm_wmma_big_kernel](
                scratch,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_big_grid(view.rows, batch),
                block_dim=WMMA_BIG_THREADS,
            )
            _ = log_debug(
                "gpu.layer",
                "gemm resident dequant f16 wmma big "
                + view.name
                + " batch="
                + String(batch)
                + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
            )
            return y_dev^
        rt.ctx.enqueue_function[f16_gemm_wmma_wide_kernel](
            scratch,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=wmma_wide_grid(view.rows, batch),
            block_dim=WMMA_WIDE_THREADS,
        )
        _ = log_debug(
            "gpu.layer",
            "gemm resident dequant f16 wmma "
            + view.name
            + " batch="
            + String(batch)
            + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
        )
        return y_dev^
    if wmma and wmma_wide:
        gpu_layer_check_prefill_wmma_wide(
            view.name, view.type_id, view.rows, view.cols, batch
        )
        if view.type_id == DT_Q4_K:
            rt.ctx.enqueue_function[q4k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        elif view.type_id == DT_Q6_K:
            rt.ctx.enqueue_function[q6k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        _ = log_debug(
            "gpu.layer",
            "gemm resident wmma wide "
            + view.name
            + " batch="
            + String(batch),
        )
        return y_dev^
    if wmma:
        gpu_layer_check_prefill_wmma(
            view.name, view.type_id, view.rows, view.cols, batch
        )
        if view.type_id == DT_Q4_K:
            if wmma_hdrcache:
                rt.ctx.enqueue_function[q4k_gemm_wmma_hdrcache_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q4k_gemm_wmma_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
        elif view.type_id == DT_Q6_K:
            if wmma_hdrcache:
                rt.ctx.enqueue_function[q6k_gemm_wmma_hdrcache_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q6k_gemm_wmma_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
        else:
            if wmma_hdrcache:
                rt.ctx.enqueue_function[q5k_gemm_wmma_hdrcache_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q5k_gemm_wmma_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=wmma_grid(view.rows, batch),
                    block_dim=WMMA_THREADS,
                )
        _ = log_debug(
            "gpu.layer",
            "gemm resident wmma "
            + view.name
            + " batch="
            + String(batch),
        )
        return y_dev^
    var tiled = batch >= tiled_min_batch
    if view.type_id == DT_Q4_K:
        if tiled:
            rt.ctx.enqueue_function[k1_gemm_tiled_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_k1_tiled_grid(view.rows, batch),
                block_dim=K1_THREADS,
            )
        else:
            rt.ctx.enqueue_function[k1_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_k1_grid(view.rows, batch),
                block_dim=K1_THREADS,
            )
    elif view.type_id == DT_Q6_K:
        if tiled:
            if blockdecode:
                rt.ctx.enqueue_function[q6k_gemm_tiled_bd_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=gemm_tiled_grid(view.rows, batch),
                    block_dim=Q6_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q6k_gemm_tiled_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=gemm_tiled_grid(view.rows, batch),
                    block_dim=Q6_THREADS,
                )
        else:
            rt.ctx.enqueue_function[q6k_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_plain_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
    elif view.type_id == DT_Q5_K:
        if tiled:
            if blockdecode:
                rt.ctx.enqueue_function[q5k_gemm_tiled_bd_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=gemm_tiled_grid(view.rows, batch),
                    block_dim=Q6_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q5k_gemm_tiled_kernel](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(batch),
                    Int32(view.rows),
                    grid_dim=gemm_tiled_grid(view.rows, batch),
                    block_dim=Q6_THREADS,
                )
        else:
            rt.ctx.enqueue_function[q5k_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_plain_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
    else:
        raise Error(
            "gpu_layer_unsupported_dtype: "
            + view.name
            + " reached the byte GEMM path with ggml type id "
            + String(view.type_id)
        )
    _ = log_debug(
        "gpu.layer",
        "gemm resident "
        + view.name
        + " batch="
        + String(batch)
        + " tiled="
        + String(tiled),
    )
    return y_dev^


def _gemm_f32_buf_batch(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
) raises -> DeviceBuffer[DType.float32]:
    """One GEMM launch for an F32 slot's resident buffer
    over the resident batch."""
    gpu_layer_check_proj_batch(
        view.name, view.type_id, view.rows, view.cols, batch, batch * view.cols
    )
    if view.cols % F_THREADS != 0:
        raise Error(
            "gemm_bad_shape: f32 cols must be a multiple of"
            " the 128-thread kernel stride, got "
            + String(view.cols)
        )
    var y_dev = create_zero_f32(rt, batch * view.rows)
    if batch >= tiled_min_batch:
        rt.ctx.enqueue_function[f32_gemm_tiled_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=gemm_tiled_grid(view.rows, batch),
            block_dim=F_THREADS,
        )
    else:
        rt.ctx.enqueue_function[f32_gemm_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=gemm_plain_grid(view.rows, batch),
            block_dim=F_THREADS,
        )
    _ = log_debug("gpu.layer", "gemm f32 resident " + view.name)
    return y_dev^


def _check_view_batch(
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


def _norm_buffer_batch(
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    row_len: Int,
) raises -> DeviceBuffer[DType.float32]:
    """A per-layer norm's RESIDENT float32 buffer, validated
    as in gpu_layer._norm_buffer."""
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


def _proj_layer_buf_batch(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
    wmma: Bool = False,
    wmma_wide: Bool = False,
    dequant_f16: Bool = False,
    dequant_f16_big: Bool = False,
    dequant_f16_fast: Bool = False,
    dequant_f16_dbuf: Bool = False,
    dequant_f16_arena: Bool = False,
    blockdecode: Bool = False,
    wmma_hdrcache: Bool = False,
    dequant_f16_cache: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """One per-layer projection over the whole resident
    batch against the resident weight buffer, cross-checked
    like _proj_layer_batch. wmma (Wave F2) routes byte
    slots to the WMMA GEMM; wmma_wide (Wave W1) selects
    its wide-tile variant; dequant_f16 (Beat-It Wave 1)
    routes byte slots to the dequantize-once F16 WMMA
    GEMM, with dequant_f16_big (Beat-It Wave 2) selecting
    its big-tile kernel and dequant_f16_dbuf (Beat-It
    Wave 4) selecting the big kernel's double-buffered
    staging variant; dequant_f16_arena (Beat-It Wave 8)
    changes only the dequant route's buffer provisioning
    (the runtime's shared F16 arena, no output
    zero-fill); an F32 slot under wmma or
    dequant_f16 refuses by name (gpu_layer_prefill_wmma_
    unsupported / gpu_layer_prefill_dequant_f16_
    unsupported)."""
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
        if wmma:
            gpu_layer_check_prefill_wmma(
                name, fview.type_id, fview.rows, fview.cols, batch
            )
        if dequant_f16:
            if dequant_f16_dbuf:
                gpu_layer_check_prefill_dequant_f16_dbuf(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            elif dequant_f16_big:
                gpu_layer_check_prefill_dequant_f16_big(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            elif dequant_f16_fast:
                gpu_layer_check_prefill_dequant_f16_fast(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            else:
                gpu_layer_check_prefill_dequant_f16(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
        return _gemm_f32_buf_batch(rt, fview, x_buf, batch, tiled_min_batch)
    var view = weights.slot_u8(layer, suffix_index)
    _check_view_batch(
        name, view.type_id, view.rows, view.cols, cpu_type, cpu_rows, cpu_cols
    )
    return _gemm_u8_buf_batch(
        rt,
        view,
        x_buf,
        batch,
        tiled_min_batch,
        wmma,
        wmma_wide,
        dequant_f16,
        dequant_f16_big,
        dequant_f16_fast,
        dequant_f16_dbuf,
        dequant_f16_arena,
        blockdecode,
        wmma_hdrcache,
        dequant_f16_cache,
    )


def _rope_buf_batch(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    batch: Int,
    vectors_per_batch: Int,
    head_dim: Int,
    start_position: Int,
    base: Float32,
) raises -> DeviceBuffer[DType.float32]:
    """rope_kernel over a resident flat [batch][vectors]
    [head_dim] batch; the positions buffer carries each
    element's own absolute position, served by a PRIVATE
    span buffer per call (GpuRuntime.
    rope_positions_span_private, Wave P1).

    This path read the runtime's SHARED span from Wave F
    item 4 until Wave P1. The sharing raced: this step's
    K and Q ropes carry different span keys (kv_heads vs
    q_heads per row), so the shared buffer refilled on
    every call, and the GPU-SPEC card windows proved on
    device that a rope kernel could read the previous
    fill when its refill copy had not landed (the verify
    path hit it first and went private in GPU-SPEC 9;
    bench/mojo-engine-wave-gpu-spec-2026-11-29.md,
    defect 3a). A private buffer is written once and
    never refilled, so no ordering assumption remains.
    The contents are the shared span's exactly
    (rope_span_position is the one definition both fills
    write) and the launch geometry is unchanged; only
    the buffer's ownership changed."""
    var vectors = batch * vectors_per_batch
    if n != vectors * head_dim:
        raise Error(
            "gpu_layer_bad_shape: rope batch input has "
            + String(n)
            + " elements, expected "
            + String(vectors * head_dim)
        )
    var shape = rope_launch_shape(vectors * (head_dim // 2))
    var y_dev = create_zero_f32(rt, n)
    var pos_dev = rt.rope_positions_span_private(
        start_position, vectors, vectors_per_batch
    )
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


def _kv_scatter_row_at_slot[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    src_row: Int,
    slot: Int,
) raises:
    """The two scatter launches of one append at a KNOWN
    slot (the caller has already validated the append
    with _append_slot and owns the commit): the launch
    body of _kv_append_one_device, factored out so the
    batched append's non-consecutive fallback issues
    the identical launches from its plan. The movement
    is the store's own (gpu.kv_store seam, Pathways
    Stage 1 card stage): exact copies on the f32 route,
    the narrowing cast on the BF16 route."""
    kv.scatter_row_at_slot(rt, layer, k_buf, v_buf, src_row, slot)


def _kv_append_one_device[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    src_row: Int,
    position: Int,
) raises:
    """Append ONE row (row `src_row` of the resident batch
    buffers) at `position`: the per-element body of
    _kv_append_batch_device, factored out so the verify
    forward's wrap interleave (spec/gpu_verify.mojo) can
    append a single row between two attention launches
    with the identical slot validation, scatter launches,
    and commit."""
    var row = kv.row_len()
    var slot = kv._append_slot(layer, position, row, row)
    _kv_scatter_row_at_slot(rt, kv, layer, k_buf, v_buf, src_row, slot)
    kv._append_commit(layer, slot, position)


def _kv_append_batch_device[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    batched: Bool = False,
) raises:
    """Append the whole batch's K/V rows from the RESIDENT
    batch buffers into the layer's KV buffers, device to
    device: per element, the cache's own slot validation
    and commit (DeviceKvCache._append_slot/_append_commit,
    the exact calls append_device makes for one row) with
    kv_batch_scatter_kernel carrying the batch row at its
    source offset. No host crossing, no per-row sync - the
    queue orders the scatters and the host-side commits
    mirror append order. The per-element body is
    _kv_append_one_device; this loop is launch for launch
    what it was before the factor-out.

    batched (Beat-It Wave 7): when set, the batch is
    planned first - kv_append_batch_plan validates every
    row against the projected appended counts and returns
    the slots, with _append_slot's exact refusals - the
    launches are issued from the plan, and the host-side
    commits (_append_commit, in append order) run only
    after every launch is built (cycle-1 fix L4: the
    wave-7 shape committed each row before any launch
    existed, so a mid-plan refusal left phantom stored
    rows). One consecutive slot run moves in ONE launch
    per K/V (kv_batch_scatter_rows_kernel); any other
    shape (a windowed batch crossing its ring wrap)
    issues the per-row launches from the same plan, in
    row order. The copies are exact under either shape,
    so the device result is bit-identical to the
    per-row route's. With batched unset the loop below
    is the original, launch for launch."""
    if not batched:
        # Cycle-2 fix G165 (site 5): plan every slot first
        # (kv_append_batch_plan, the batched path's own
        # validation, with _append_slot's exact refusals
        # against the projected counts), then scatter and
        # commit per row from the plan - the standing loop
        # validated, scattered, and committed one row at a
        # time, so a later row's refusal left the earlier
        # rows committed in the cache.
        var row = kv.row_len()
        var slots = kv_append_batch_plan(
            layer,
            kv.layer_kind(layer),
            kv.capacity_positions(layer),
            kv.next_position(layer),
            start_position,
            batch,
            row,
            row,
            row,
        )
        for i in range(batch):
            _kv_scatter_row_at_slot(
                rt, kv, layer, k_buf, v_buf, i, slots[i]
            )
            kv._append_commit(layer, slots[i], start_position + i)
        return
    var row = kv.row_len()
    var slots = kv_append_batch_plan(
        layer,
        kv.layer_kind(layer),
        kv.capacity_positions(layer),
        kv.next_position(layer),
        start_position,
        batch,
        row,
        row,
        row,
    )
    # The movement is the store's own (gpu.kv_store seam):
    # it picks the same launch shapes from the same plan
    # and emits the same diag lines.
    kv.scatter_batch_planned(rt, layer, k_buf, v_buf, slots)
    for i in range(batch):
        kv._append_commit(layer, slots[i], start_position + i)


def _attention_batch_tiled_buf[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    q_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    tile: Int,
    max_splits: Int,
    split_span: Int,
    attn_gqa: Bool = False,
    attn_splitdot: Bool = False,
    attn_upstream: Bool = False,
    upstream_scratch_pooled: Bool = False,
    attn_ring_direct: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """Batched tiled split-KV attention over the layer's
    visible rows, Q resident: one tiled launch and one
    merge launch for the whole batch. The K/V sources are
    DeviceKvCache.gather_visible buffers (the raw buffers
    when their order already is the visible order), and
    element i reads only its causal prefix of them.
    attn_gqa (Beat-It Wave 5) routes the partials
    launch through the GQA-grouped kernel, which
    stages each K/V tile once per KV head instead of
    once per Q head; the partials and the merge are
    unchanged. attn_splitdot (Beat-It Wave 12)
    routes the partials launch
    through the split-dot restructure of the grouped
    kernel instead: same partials layout and merge,
    regrouped summation inside the partials.
    attn_upstream (Pathways Stage 1 Half B) leaves this
    body entirely: after the shared guards below, the
    call delegates to attention.upstream_bf16, Modular's
    compiled RDNA flash attention over the BF16 store's
    rows in their stored form. The route takes
    precedence over the grouped routes when it stands
    (the flags are alternatives at one site; the
    upstream route is the explicit operator selection,
    and its combination law refuses it over any store
    but the BF16 store before a value moves)."""
    var stored_total = kv.stored_len(layer)
    if stored_total <= 0:
        raise Error(
            "gpu_layer_bad_shape: attention on layer "
            + String(layer)
            + " with no stored positions"
        )
    var first_vis = kv.first_visible_position(layer)
    if first_vis != 0:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " first visible position is "
            + String(first_vis)
            + "; the batch attention prefix layout covers the"
            " pre-wrap layout only"
        )
    var stored_max = batch_attention_stored(start_position, batch - 1)
    if stored_max > stored_total:
        raise Error(
            "gpu_layer_bad_shape: batch attention last element needs "
            + String(stored_max)
            + " stored rows on layer "
            + String(layer)
            + ", cache holds "
            + String(stored_total)
        )
    if attn_upstream:
        return attention_upstream_bf16_buf(
            rt, kv, layer, q_buf, batch, start_position, q_heads,
            kv_heads, head_dim, upstream_scratch_pooled,
        )
    gpu_layer_check_attention_gqa(q_heads, kv_heads, head_dim)
    attn_validate_tile(tile)
    if attn_splitdot:
        gpu_layer_check_attention_gqa_splitdot(tile)
    # Cycle-1 fix L20: the plain route's launcher
    # divides q_heads by kv_heads; refuse a zero count
    # by name (the grouped routes refuse it above
    # through their own check).
    if kv_heads <= 0:
        raise Error(
            "attn_kv_heads_zero: batch attention on layer "
            + String(layer)
            + " got kv_heads "
            + String(kv_heads)
        )
    var splits = attn_split_count(stored_max, split_span, max_splits)
    var y_dev = create_zero_f32(rt, batch * q_heads * head_dim)
    var k_vis: DeviceBuffer[DType.float32]
    var v_vis: DeviceBuffer[DType.float32]
    if attn_ring_direct:
        # Cycle-2 fix G128, the batch twin: this body
        # refuses wrapped layers above (pre-wrap layout
        # only), where slot order IS visible order, so
        # the ring route is the raw buffers themselves
        # through the trait seam - which is also where a
        # narrowing store refuses
        # attn_ring_direct_unavailable. No gather
        # launches; the batch kernels read the buffers
        # exactly as the gather route handed them over.
        k_vis = kv.ring_raw_buffer(layer, False)
        v_vis = kv.ring_raw_buffer(layer, True)
    else:
        k_vis = kv.gather_visible(rt, layer, False)
        v_vis = kv.gather_visible(rt, layer, True)
    var p_out = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads * head_dim
    )
    var p_max = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads
    )
    var p_sum = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads
    )
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    if attn_splitdot:
        _launch_batch_tiled_gqa_splitdot(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    elif attn_gqa:
        _launch_batch_tiled_gqa(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    else:
        _launch_batch_tiled(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    var merge_err = create_zero_i32(rt, 1)
    rt.ctx.enqueue_function[attention_batch_merge_kernel](
        p_out,
        p_max,
        p_sum,
        y_dev,
        Int32(q_heads),
        Int32(head_dim),
        Int32(splits),
        merge_err,
        grid_dim=batch * q_heads,
        block_dim=ATTN_THREADS,
    )
    if download_i32(rt, merge_err, 1)[0] != 0:
        raise Error(
            "attention_split_empty_partials: every split"
            " partial for head is empty (device merge)"
        )
    _ = log_debug(
        "gpu.layer",
        "attention batch tiled stored_max="
        + String(stored_max)
        + " batch="
        + String(batch)
        + " tile="
        + String(tile)
        + " splits="
        + String(splits)
        + (" gqa=1" if attn_gqa else "")
        + (" splitdot=1" if attn_splitdot else ""),
    )
    return y_dev^


def _attn_gate_buf_batch(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    g_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[attn_gate_kernel](
        a_buf,
        g_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _swiglu_buf_batch(
    mut rt: GpuRuntime,
    g_buf: DeviceBuffer[DType.float32],
    u_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[swiglu_kernel](
        g_buf,
        u_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _residual_add_buf_batch(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    b_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[residual_add_kernel](
        a_buf,
        b_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _batch_ffn_width(cpu_model: GlimmerModel, layer: Int) -> Int:
    """The FFN intermediate width: the ffn_gate slot's rows
    (suffix 10), as gpu_layer._ffn_width reads it."""
    var idx = layer * LAYER_SUFFIX_COUNT + 10
    return cpu_model.layer_weights[idx].rows
