# gpu_layer/resident.mojo - the Wave D device-resident launch helpers.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Buffer-to-buffer launches; activations stay on device across the layer.
#

from attention.attention import (
    ATTN_THREADS,
    attention_merge_kernel,
    attention_tiled_direct_kernel,
    attention_tiled_direct_kernel_ring,
    attention_tiled_direct_kernel_widen_bf16,
    attention_tiled_direct_kernel_widen_f16,
    attention_tiled_direct_kernel_widen_fp8,
    attention_tiled_kernel,
    attention_tiled_kernel_ring,
    attention_tiled_kernel_widen_bf16,
    attention_tiled_kernel_widen_f16,
    attention_tiled_kernel_widen_fp8,
    attn_split_count,
    attn_validate_tile,
)
from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
)
from diag import log_debug
from gpu.context import GpuRuntime, create_zero_i32, download_i32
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
    VDR_THREADS as K1_VDR_THREADS,
    W32_THREADS as K1_W32_THREADS,
    k1_gemv_kernel,
    k1_gemv_kernel_vdr,
    k1_gemv_kernel_w32,
    vdr_grid,
)
from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG as Q5_ROWS_PER_WG,
    THREADS as Q5_THREADS,
    q5k_gemv_kernel,
)
from kernels.q5k_gemv.q5k_gemv_r2 import (
    VDR_R2_ROWS as Q5_VDR_R2_ROWS,
    q5k_gemv_kernel_vdr_hoist_r2,
)
from kernels.q5k_gemv.q5k_gemv_vdr import (
    VDR_THREADS as Q5_VDR_THREADS,
    q5k_gemv_kernel_vdr,
    q5k_gemv_kernel_vdr_hoist,
)
from kernels.q5k_gemv.q5k_gemv_w32 import (
    W32_THREADS as Q5_W32_THREADS,
    q5k_gemv_kernel_w32,
)
from kernels.q6k_gemv.q6k_gemv import (
    THREADS as Q6_THREADS,
    VDR_THREADS as Q6_VDR_THREADS,
    W32_THREADS as Q6_W32_THREADS,
    q6k_gemv_kernel,
    q6k_gemv_kernel_vdr,
    q6k_gemv_kernel_w32,
)
from kernels.q6k_gemv.q6k_gemv_r2 import (
    Q6K_R2_ROWS,
    q6k_gemv_kernel_vdr_r2,
)
from max.gpu import barrier, block_dim, block_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceBuffer
from model.gpu_layer.gate import attn_gate_kernel
from model.gpu_layer.helpers import (
    GATE_THREADS,
    gpu_layer_check_norm,
    gpu_layer_check_proj,
    rope_launch_shape,
)
from model.gpu_layer.hostchain import _check_view
from model.gpu_layer_batch.attn_gqa import gpu_layer_check_attention_gqa
from model.model import (
    DT_F16,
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
from std.math import cos, pow, sin, sqrt
from std.memory import stack_allocation




# ---- device-resident launch helpers (Wave D) -----------------
#
# The same kernels as the host helpers above, chained on
# DeviceBuffers: no upload, no download, no per-op sync (the
# context's single queue orders the launches; the one sync
# happens in download_f32 at the layer boundary). Buffer
# lengths are carried host-side by the caller (n arguments),
# exactly as the host helpers carry List lengths.


def _alloc_f32(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """A float32 device buffer of n elements for a
    resident-chain output, drawn from the runtime's SCRATCH
    POOL (Wave F, Lane F1-A item 3; gpu/scratch.mojo): the
    first step creates the chain's working set, later steps
    reuse it - the per-op driver allocation this used to be
    (a raw enqueue_create_buffer per call, about 21 per
    layer) is gone after warmup. Contents are UNDEFINED,
    exactly as the raw create's were: every consumer kernel
    writes every element before any read. Full-write audit,
    kernel by kernel: rms_norm_kernel writes every row
    element; the GEMV family (k1/q6k/q5k/f32/f16) writes
    every output row its launch grid covers, and
    gpu_layer_check_proj refuses row counts the tile cannot
    cover exactly; rope_kernel's launch covers exactly the
    input's pairs (rope_launch_shape); attention_merge_kernel
    and the splits==1 direct kernel write every head/channel;
    attn_gate_kernel, swiglu_kernel, residual_add_kernel and
    final_logit_kernel write every element under their bounds
    guard. Any future kernel that ACCUMULATES into its output
    or writes partially must NOT take its output from here -
    it needs create_zero_f32. The caller owns the buffer
    until it is returned with rt.release_f32(buf, n) at its
    last use or destroyed at scope exit (destruction is the
    pre-pool behavior and stays correct; release is what
    makes the next acquire free)."""
    if n <= 0:
        raise Error(
            "gpu_layer_bad_shape: raw alloc length must be positive, got "
            + String(n)
        )
    return rt.acquire_f32(n)


def _rms_norm_buf(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    w_buf: DeviceBuffer[DType.float32],
    row_len: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    gpu_layer_check_norm(n, row_len, row_len)
    var rows = n // row_len
    var y_dev = _alloc_f32(rt, n)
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


def _gemv_u8_buf(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool = False,
    vdr: Bool = False,
    q5k_hoist: Bool = False,
    q6k_r2: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    gpu_layer_check_proj(view.name, view.type_id, view.rows, view.cols, x_len)
    var y_dev = _alloc_f32(rt, view.rows)
    if view.type_id == DT_Q4_K:
        if vdr:
            rt.ctx.enqueue_function[k1_gemv_kernel_vdr](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(view.rows),
                grid_dim=vdr_grid(view.rows, K1_ROWS_PER_WG),
                block_dim=K1_VDR_THREADS,
            )
        elif wave32:
            rt.ctx.enqueue_function[k1_gemv_kernel_w32](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows // K1_ROWS_PER_WG,
                block_dim=K1_W32_THREADS,
            )
        else:
            rt.ctx.enqueue_function[k1_gemv_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows // K1_ROWS_PER_WG,
                block_dim=K1_THREADS,
            )
    elif view.type_id == DT_Q6_K:
        if vdr and q6k_r2:
            # Critic cycle-1 lane (group L172): the r2
            # variant (kernels/q6k_gemv_r2.mojo): one
            # workgroup serves a row pair, each
            # super-block's scales staged in shared
            # memory once per row instead of re-fetched
            # per thread from global memory. Per-row
            # arithmetic is the VDR kernel's exactly, so
            # the route is bit-identical to it. The r2
            # kernel reads and writes row pairs
            # unconditionally, so an odd row count falls
            # back to the per-row VDR kernel (the wave-11
            # pattern); Glimmer's Q6_K row counts (19,968
            # down, 1,024 V) are both even.
            if view.rows % Q6K_R2_ROWS == 0:
                rt.ctx.enqueue_function[q6k_gemv_kernel_vdr_r2](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(view.rows),
                    grid_dim=vdr_grid(view.rows, Q6K_R2_ROWS),
                    block_dim=Q6_VDR_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q6k_gemv_kernel_vdr](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(view.rows),
                    grid_dim=vdr_grid(view.rows, 1),
                    block_dim=Q6_VDR_THREADS,
                )
        elif vdr:
            rt.ctx.enqueue_function[q6k_gemv_kernel_vdr](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(view.rows),
                grid_dim=vdr_grid(view.rows, 1),
                block_dim=Q6_VDR_THREADS,
            )
        elif wave32:
            rt.ctx.enqueue_function[q6k_gemv_kernel_w32](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows,
                block_dim=Q6_W32_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q6k_gemv_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows,
                block_dim=Q6_THREADS,
            )
    elif view.type_id == DT_Q5_K:
        if vdr and q5k_hoist:
            # Beat-It Wave 11, promoted 2026-12-01: the
            # seeded table's q5k_vdr_hoist variant. The
            # diagnosis window priced the head shape in
            # isolation (tests/server_proof_head_price11
            # .mojo): the plain hoist kernel matches the
            # VDR kernel (666.50 against 666.21 GB/s; the
            # per-half header reload was never the cost),
            # the 2-row tile carries the win (779.11
            # GB/s), and the composed hoist_r2 kernel is
            # the fastest arm (786.74 GB/s), HEAD_CMP 0
            # mismatches against the VDR reference:
            # bit-identical, like both parent kernels.
            # The r2 kernels read and write row pairs
            # unconditionally, so an odd row count falls
            # back to the per-row hoist kernel (also
            # bit-identical); the head's 202,048 rows are
            # even. Only the output projection passes
            # q5k_hoist (via _proj_output_buf); the layer
            # projection path keeps the plain routes.
            if view.rows % 2 == 0:
                rt.ctx.enqueue_function[
                    q5k_gemv_kernel_vdr_hoist_r2
                ](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(view.rows),
                    grid_dim=vdr_grid(view.rows, Q5_VDR_R2_ROWS),
                    block_dim=Q5_VDR_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q5k_gemv_kernel_vdr_hoist](
                    view.buffer,
                    x_buf,
                    y_dev,
                    Int32(view.cols),
                    Int32(view.rows),
                    grid_dim=vdr_grid(view.rows, Q5_ROWS_PER_WG),
                    block_dim=Q5_VDR_THREADS,
                )
        elif vdr:
            rt.ctx.enqueue_function[q5k_gemv_kernel_vdr](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(view.rows),
                grid_dim=vdr_grid(view.rows, Q5_ROWS_PER_WG),
                block_dim=Q5_VDR_THREADS,
            )
        elif wave32:
            rt.ctx.enqueue_function[q5k_gemv_kernel_w32](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows // Q5_ROWS_PER_WG,
                block_dim=Q5_W32_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_gemv_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                grid_dim=view.rows // Q5_ROWS_PER_WG,
                block_dim=Q5_THREADS,
            )
    elif view.type_id == DT_F16:
        rt.ctx.enqueue_function[f16_gemv_kernel](
            view.buffer,
            x_buf,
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
    _ = log_debug(
        "gpu.layer",
        "gemv resident "
        + view.name
        + (
            " variant=vdr_r2" if vdr
            and q6k_r2
            and view.type_id == DT_Q6_K else (
                " variant=vdr" if vdr
                and view.type_id != DT_F16 else (
                    " variant=wave32" if wave32
                    and view.type_id != DT_F16 else " variant=tuned"
                )
            )
        ),
    )
    return y_dev^


def _gemv_f32_buf(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
) raises -> DeviceBuffer[DType.float32]:
    gpu_layer_check_proj(view.name, view.type_id, view.rows, view.cols, x_len)
    var y_dev = _alloc_f32(rt, view.rows)
    rt.ctx.enqueue_function[f32_gemv_kernel](
        view.buffer,
        x_buf,
        y_dev,
        Int32(view.cols),
        grid_dim=view.rows,
        block_dim=F32_THREADS,
    )
    return y_dev^


def _proj_layer_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool = False,
    vdr: Bool = False,
    q6k_r2: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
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
        return _gemv_f32_buf(rt, fview, x_buf, x_len)
    var view = weights.slot_u8(layer, suffix_index)
    _check_view(
        name, view.type_id, view.rows, view.cols, cpu_type, cpu_rows, cpu_cols
    )
    return _gemv_u8_buf(rt, view, x_buf, x_len, wave32, vdr, False, q6k_r2)


def _proj_output_buf(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    x_buf: DeviceBuffer[DType.float32],
    x_len: Int,
    wave32: Bool = False,
    vdr: Bool = False,
    q5k_hoist: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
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
        return _gemv_f32_buf(rt, fview, x_buf, x_len)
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
    return _gemv_u8_buf(rt, view, x_buf, x_len, wave32, vdr, q5k_hoist)


def _rope_buf(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    vectors: Int,
    head_dim: Int,
    position: Int,
    base: Float32,
) raises -> DeviceBuffer[DType.float32]:
    if n != vectors * head_dim:
        raise Error(
            "gpu_layer_bad_shape: rope input has "
            + String(n)
            + " elements, expected "
            + String(vectors * head_dim)
        )
    var shape = rope_launch_shape(vectors * (head_dim // 2))
    var y_dev = _alloc_f32(rt, n)
    var pos_dev = rt.rope_positions(position, vectors)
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


def _enqueue_tiled[
    TILE: Int, TREE: Bool
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_kernel[TILE, TREE]](
        q_dev,
        k_buf,
        v_buf,
        p_out,
        p_max,
        p_sum,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(splits),
        grid_dim=q_heads * splits,
        block_dim=ATTN_THREADS,
    )


def _launch_tiled(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    reduce_tree: Bool = False,
) raises:
    """One attention_tiled_kernel launch at the compiled
    instantiation for `tile` (attn_validate_tile has already
    gated the value). Ported from Lane D2's gpu_layer launch
    helper, unchanged apart from taking resident buffers.
    Cycle-2 fix G309: reduce_tree selects the kernels'
    REDUCE_TREE instantiation (the shared-memory tree
    reduction) over the standing serial0 form."""
    if tile == 8:
        if reduce_tree:
            _enqueue_tiled[8, True](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
        else:
            _enqueue_tiled[8, False](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
    elif tile == 16:
        if reduce_tree:
            _enqueue_tiled[16, True](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
        else:
            _enqueue_tiled[16, False](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
    elif tile == 32:
        if reduce_tree:
            _enqueue_tiled[32, True](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
        else:
            _enqueue_tiled[32, False](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
    elif tile == 64:
        if reduce_tree:
            _enqueue_tiled[64, True](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
        else:
            _enqueue_tiled[64, False](
                rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
                kv_heads, q_heads, head_dim, scale, splits,
            )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )


def _enqueue_tiled_direct[
    TILE: Int, TREE: Bool
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
) raises:
    rt.ctx.enqueue_function[attention_tiled_direct_kernel[TILE, TREE]](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )


def _launch_tiled_direct(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    reduce_tree: Bool = False,
) raises:
    """One attention_tiled_direct_kernel launch at the
    compiled instantiation for `tile` (attn_validate_tile
    has already gated the value): the splits == 1 form -
    one block per Q head, direct normalized output, no
    partial buffers and no merge launch. Cycle-2 fix
    G309: reduce_tree selects the REDUCE_TREE
    instantiation, as in _launch_tiled."""
    if tile == 8:
        if reduce_tree:
            _enqueue_tiled_direct[8, True](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
        else:
            _enqueue_tiled_direct[8, False](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
    elif tile == 16:
        if reduce_tree:
            _enqueue_tiled_direct[16, True](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
        else:
            _enqueue_tiled_direct[16, False](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
    elif tile == 32:
        if reduce_tree:
            _enqueue_tiled_direct[32, True](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
        else:
            _enqueue_tiled_direct[32, False](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
    elif tile == 64:
        if reduce_tree:
            _enqueue_tiled_direct[64, True](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
        else:
            _enqueue_tiled_direct[64, False](
                rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
                q_heads, head_dim, scale,
            )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_ring[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_kernel_ring[TILE]](
        q_dev,
        k_buf,
        v_buf,
        p_out,
        p_max,
        p_sum,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(splits),
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads * splits,
        block_dim=ATTN_THREADS,
    )


def _launch_tiled_ring(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_kernel_ring launch at the
    compiled instantiation for `tile` (cycle-2 fix
    G128): the ring-direct twin of _launch_tiled."""
    if tile == 8:
        _enqueue_tiled_ring[8](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 16:
        _enqueue_tiled_ring[16](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 32:
        _enqueue_tiled_ring[32](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 64:
        _enqueue_tiled_ring[64](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )


def _enqueue_tiled_direct_ring[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_direct_kernel_ring[TILE]](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )


def _launch_tiled_direct_ring(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_direct_kernel_ring launch at
    the compiled instantiation for `tile` (cycle-2 fix
    G128): the ring-direct twin of _launch_tiled_direct."""
    if tile == 8:
        _enqueue_tiled_direct_ring[8](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 16:
        _enqueue_tiled_direct_ring[16](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 32:
        _enqueue_tiled_direct_ring[32](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 64:
        _enqueue_tiled_direct_ring[64](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )


def attention_device_resident[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    q_buf: DeviceBuffer[DType.float32],
    layer: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The resident attention launch with the config-default
    tile / split knobs; see attention_device_resident_cfg."""
    return attention_device_resident_cfg(
        rt,
        kv,
        q_buf,
        layer,
        q_heads,
        kv_heads,
        head_dim,
        DEFAULT_ATTN_TILE_POSITIONS,
        DEFAULT_ATTN_MAX_SPLITS,
        DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    )


def _enqueue_tiled_widen_bf16[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.bfloat16],
    v_buf: DeviceBuffer[DType.bfloat16],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_kernel_widen_bf16[TILE]](
        q_dev,
        k_buf,
        v_buf,
        p_out,
        p_max,
        p_sum,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(splits),
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads * splits,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_widen_bf16(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.bfloat16],
    v_buf: DeviceBuffer[DType.bfloat16],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_kernel_ring launch at the
    compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled."""
    if tile == 8:
        _enqueue_tiled_widen_bf16[8](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 16:
        _enqueue_tiled_widen_bf16[16](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 32:
        _enqueue_tiled_widen_bf16[32](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 64:
        _enqueue_tiled_widen_bf16[64](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_direct_widen_bf16[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.bfloat16],
    v_buf: DeviceBuffer[DType.bfloat16],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_direct_kernel_widen_bf16[TILE]](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_direct_widen_bf16(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.bfloat16],
    v_buf: DeviceBuffer[DType.bfloat16],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_direct_kernel_ring launch at
    the compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled_direct."""
    if tile == 8:
        _enqueue_tiled_direct_widen_bf16[8](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 16:
        _enqueue_tiled_direct_widen_bf16[16](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 32:
        _enqueue_tiled_direct_widen_bf16[32](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 64:
        _enqueue_tiled_direct_widen_bf16[64](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_widen_f16[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float16],
    v_buf: DeviceBuffer[DType.float16],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_kernel_widen_f16[TILE]](
        q_dev,
        k_buf,
        v_buf,
        p_out,
        p_max,
        p_sum,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(splits),
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads * splits,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_widen_f16(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float16],
    v_buf: DeviceBuffer[DType.float16],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_kernel_ring launch at the
    compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled."""
    if tile == 8:
        _enqueue_tiled_widen_f16[8](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 16:
        _enqueue_tiled_widen_f16[16](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 32:
        _enqueue_tiled_widen_f16[32](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    elif tile == 64:
        _enqueue_tiled_widen_f16[64](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_direct_widen_f16[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float16],
    v_buf: DeviceBuffer[DType.float16],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_direct_kernel_widen_f16[TILE]](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(first_slot),
        Int32(capacity),
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_direct_widen_f16(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float16],
    v_buf: DeviceBuffer[DType.float16],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
) raises:
    """One attention_tiled_direct_kernel_ring launch at
    the compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled_direct."""
    if tile == 8:
        _enqueue_tiled_direct_widen_f16[8](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 16:
        _enqueue_tiled_direct_widen_f16[16](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 32:
        _enqueue_tiled_direct_widen_f16[32](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    elif tile == 64:
        _enqueue_tiled_direct_widen_f16[64](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_widen_fp8[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.uint8],
    v_buf: DeviceBuffer[DType.uint8],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
    k_scales: DeviceBuffer[DType.float32],
    v_scales: DeviceBuffer[DType.float32],
    scales_per_row: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_kernel_widen_fp8[TILE]](
        q_dev,
        k_buf,
        v_buf,
        p_out,
        p_max,
        p_sum,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(splits),
        Int32(first_slot),
        Int32(capacity),
        k_scales,
        v_scales,
        Int32(scales_per_row),
        grid_dim=q_heads * splits,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_widen_fp8(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.uint8],
    v_buf: DeviceBuffer[DType.uint8],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    first_slot: Int,
    capacity: Int,
    k_scales: DeviceBuffer[DType.float32],
    v_scales: DeviceBuffer[DType.float32],
    scales_per_row: Int,
) raises:
    """One attention_tiled_kernel_ring launch at the
    compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled."""
    if tile == 8:
        _enqueue_tiled_widen_fp8[8](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity, k_scales, v_scales, scales_per_row,
        )
    elif tile == 16:
        _enqueue_tiled_widen_fp8[16](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity, k_scales, v_scales, scales_per_row,
        )
    elif tile == 32:
        _enqueue_tiled_widen_fp8[32](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity, k_scales, v_scales, scales_per_row,
        )
    elif tile == 64:
        _enqueue_tiled_widen_fp8[64](
            rt, q_dev, k_buf, v_buf, p_out, p_max, p_sum, stored,
            kv_heads, q_heads, head_dim, scale, splits, first_slot,
            capacity, k_scales, v_scales, scales_per_row,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )

def _enqueue_tiled_direct_widen_fp8[
    TILE: Int
](
    mut rt: GpuRuntime,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.uint8],
    v_buf: DeviceBuffer[DType.uint8],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
    k_scales: DeviceBuffer[DType.float32],
    v_scales: DeviceBuffer[DType.float32],
    scales_per_row: Int,
) raises:
    rt.ctx.enqueue_function[attention_tiled_direct_kernel_widen_fp8[TILE]](
        q_dev,
        k_buf,
        v_buf,
        y_dev,
        Int32(stored),
        Int32(kv_heads),
        Int32(q_heads),
        Int32(head_dim),
        Int32(q_heads // kv_heads),
        scale,
        Int32(first_slot),
        Int32(capacity),
        k_scales,
        v_scales,
        Int32(scales_per_row),
        grid_dim=q_heads,
        block_dim=ATTN_THREADS,
    )

def _launch_tiled_direct_widen_fp8(
    mut rt: GpuRuntime,
    tile: Int,
    q_dev: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.uint8],
    v_buf: DeviceBuffer[DType.uint8],
    y_dev: DeviceBuffer[DType.float32],
    stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    first_slot: Int,
    capacity: Int,
    k_scales: DeviceBuffer[DType.float32],
    v_scales: DeviceBuffer[DType.float32],
    scales_per_row: Int,
) raises:
    """One attention_tiled_direct_kernel_ring launch at
    the compiled instantiation for `tile` (cycle-2 fix
    G064): the ring-direct twin of _launch_tiled_direct."""
    if tile == 8:
        _enqueue_tiled_direct_widen_fp8[8](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
            k_scales, v_scales, scales_per_row,
        )
    elif tile == 16:
        _enqueue_tiled_direct_widen_fp8[16](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
            k_scales, v_scales, scales_per_row,
        )
    elif tile == 32:
        _enqueue_tiled_direct_widen_fp8[32](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
            k_scales, v_scales, scales_per_row,
        )
    elif tile == 64:
        _enqueue_tiled_direct_widen_fp8[64](
            rt, q_dev, k_buf, v_buf, y_dev, stored, kv_heads,
            q_heads, head_dim, scale, first_slot, capacity,
            k_scales, v_scales, scales_per_row,
        )
    else:
        raise Error(
            "gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )


def attention_device_resident_cfg[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    q_buf: DeviceBuffer[DType.float32],
    layer: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    tile: Int,
    max_splits: Int,
    split_span: Int,
    attn_reduce_tree: Bool = False,
    attn_ring_direct: Bool = False,
    attn_widen: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """Tiled split-KV attention over the layer's VISIBLE rows
    in absolute-position order, Q resident (Wave D D2+D4
    reconciliation). The K/V sources are
    DeviceKvCache.gather_visible buffers: the raw buffers
    themselves when their slot order already is the visible
    order, a device-side visible-order gather past a wrap.
    LAYOUT AGREEMENT (checked against both lanes): the
    gather output is flat [stored][kv_heads][head_dim] with
    row i the visible row at absolute position
    first_visible + i - exactly the visible-order layout
    attention_tiled_kernel / attention_merge_kernel consume
    (and the layout D2's gpu_proof_attention_tiled proof fed
    them), so the launch needs no adaptation; the kernels'
    PRE-ROTATED Q/K contract is unchanged (rotation stays
    the caller's rope step, at write time for K). Each
    (head, split) block writes an unnormalized partial;
    the merge kernel combines them with exact logsumexp
    rescaling. No per-op sync: the context's single queue
    orders the tiled launch before the merge."""
    var stored = kv.stored_len(layer)
    if stored <= 0:
        raise Error(
            "gpu_layer_bad_shape: attention on layer "
            + String(layer)
            + " with no stored positions"
        )
    # Cycle-1 fix L20: the launchers divide q_heads by
    # kv_heads; a zero KV head count refuses by name here
    # instead of trapping in the division.
    if kv_heads <= 0:
        raise Error(
            "attn_kv_heads_zero: attention on layer "
            + String(layer)
            + " got kv_heads "
            + String(kv_heads)
        )
    gpu_layer_check_attention_gqa(q_heads, kv_heads, head_dim)
    if q_heads * head_dim <= 0:
        raise Error("gpu_layer_bad_shape: attention Q row shape is empty")
    attn_validate_tile(tile)
    var splits = attn_split_count(stored, split_span, max_splits)
    var y_dev = _alloc_f32(rt, q_heads * head_dim)
    if attn_widen and kv.cache_dtype() != "f32":
        # Cycle-2 fix G064, the fused-widen route: no
        # widened f32 copy is materialized; the widen
        # kernels stage each K/V tile element from the
        # store's raw ring buffer, widening as they
        # stage (bf16/f16 casts are exact; fp8 applies
        # the gather's own per-head scales), so the
        # result is bit-identical to the gather route.
        # An f32 store falls through to the standing
        # gather route below (widening f32 is the
        # identity). The raw buffers are the store's own
        # (never released); the partials follow the
        # standing release law.
        var capacity_w = kv.capacity_positions(layer)
        var first_slot_w = kv.first_visible_position(layer) % capacity_w
        var scale_w = Float32(1.0) / sqrt(Float32(head_dim))
        var dtype_w = kv.cache_dtype()
        if splits == 1:
            if dtype_w == "bf16":
                _launch_tiled_direct_widen_bf16(
                    rt, tile, q_buf,
                    kv.widen_raw_bf16(layer, False),
                    kv.widen_raw_bf16(layer, True),
                    y_dev, stored, kv_heads, q_heads, head_dim,
                    scale_w, first_slot_w, capacity_w,
                )
            elif dtype_w == "f16":
                _launch_tiled_direct_widen_f16(
                    rt, tile, q_buf,
                    kv.widen_raw_f16(layer, False),
                    kv.widen_raw_f16(layer, True),
                    y_dev, stored, kv_heads, q_heads, head_dim,
                    scale_w, first_slot_w, capacity_w,
                )
            else:
                _launch_tiled_direct_widen_fp8(
                    rt, tile, q_buf,
                    kv.widen_codes_fp8(layer, False),
                    kv.widen_codes_fp8(layer, True),
                    y_dev, stored, kv_heads, q_heads, head_dim,
                    scale_w, first_slot_w, capacity_w,
                    kv.widen_scales_fp8(layer, False),
                    kv.widen_scales_fp8(layer, True),
                    kv_heads,
                )
        else:
            var p_out_w = _alloc_f32(rt, splits * q_heads * head_dim)
            var p_max_w = _alloc_f32(rt, splits * q_heads)
            var p_sum_w = _alloc_f32(rt, splits * q_heads)
            if dtype_w == "bf16":
                _launch_tiled_widen_bf16(
                    rt, tile, q_buf,
                    kv.widen_raw_bf16(layer, False),
                    kv.widen_raw_bf16(layer, True),
                    p_out_w, p_max_w, p_sum_w, stored, kv_heads,
                    q_heads, head_dim, scale_w, splits,
                    first_slot_w, capacity_w,
                )
            elif dtype_w == "f16":
                _launch_tiled_widen_f16(
                    rt, tile, q_buf,
                    kv.widen_raw_f16(layer, False),
                    kv.widen_raw_f16(layer, True),
                    p_out_w, p_max_w, p_sum_w, stored, kv_heads,
                    q_heads, head_dim, scale_w, splits,
                    first_slot_w, capacity_w,
                )
            else:
                _launch_tiled_widen_fp8(
                    rt, tile, q_buf,
                    kv.widen_codes_fp8(layer, False),
                    kv.widen_codes_fp8(layer, True),
                    p_out_w, p_max_w, p_sum_w, stored, kv_heads,
                    q_heads, head_dim, scale_w, splits,
                    first_slot_w, capacity_w,
                    kv.widen_scales_fp8(layer, False),
                    kv.widen_scales_fp8(layer, True),
                    kv_heads,
                )
            var merge_err = create_zero_i32(rt, 1)
            rt.ctx.enqueue_function[attention_merge_kernel](
                p_out_w,
                p_max_w,
                p_sum_w,
                y_dev,
                Int32(q_heads),
                Int32(head_dim),
                Int32(splits),
                merge_err,
                grid_dim=q_heads,
                block_dim=ATTN_THREADS,
            )
            if download_i32(rt, merge_err, 1)[0] != 0:
                raise Error(
                    "attention_split_empty_partials: every split"
                    " partial for head is empty (device merge)"
                )
            rt.release_f32(p_out_w^, splits * q_heads * head_dim)
            rt.release_f32(p_max_w^, splits * q_heads)
            rt.release_f32(p_sum_w^, splits * q_heads)
        return y_dev^
    if attn_ring_direct:
        # Cycle-2 fix G128, the ring-direct route: no
        # gather launches at all; the ring kernels index
        # the store's raw ring buffers by slot. A store
        # that cannot expose f32 raw buffers refuses
        # attn_ring_direct_unavailable here, at the first
        # layer that tries (the gpu.kv_store seam). The
        # raw buffers are the store's own (never
        # released); the partials follow the standing
        # release law.
        var capacity = kv.capacity_positions(layer)
        var first_slot = kv.first_visible_position(layer) % capacity
        var k_raw = kv.ring_raw_buffer(layer, False)
        var v_raw = kv.ring_raw_buffer(layer, True)
        var scale_r = Float32(1.0) / sqrt(Float32(head_dim))
        if splits == 1:
            _launch_tiled_direct_ring(
                rt,
                tile,
                q_buf,
                k_raw,
                v_raw,
                y_dev,
                stored,
                kv_heads,
                q_heads,
                head_dim,
                scale_r,
                first_slot,
                capacity,
            )
        else:
            var p_out = _alloc_f32(rt, splits * q_heads * head_dim)
            var p_max = _alloc_f32(rt, splits * q_heads)
            var p_sum = _alloc_f32(rt, splits * q_heads)
            _launch_tiled_ring(
                rt,
                tile,
                q_buf,
                k_raw,
                v_raw,
                p_out,
                p_max,
                p_sum,
                stored,
                kv_heads,
                q_heads,
                head_dim,
                scale_r,
                splits,
                first_slot,
                capacity,
            )
            var merge_err = create_zero_i32(rt, 1)
            rt.ctx.enqueue_function[attention_merge_kernel](
                p_out,
                p_max,
                p_sum,
                y_dev,
                Int32(q_heads),
                Int32(head_dim),
                Int32(splits),
                merge_err,
                grid_dim=q_heads,
                block_dim=ATTN_THREADS,
            )
            if download_i32(rt, merge_err, 1)[0] != 0:
                raise Error(
                    "attention_split_empty_partials: every split"
                    " partial for head is empty (device merge)"
                )
            rt.release_f32(p_out^, splits * q_heads * head_dim)
            rt.release_f32(p_max^, splits * q_heads)
            rt.release_f32(p_sum^, splits * q_heads)
        return y_dev^
    # Whether the gather materialized scratch buffers (they
    # are pool buffers, released below once the launches that
    # read them are enqueued) or returned the cache's own raw
    # buffers (NEVER released - the cache owns them). The
    # predicate is the store's own (gpu.kv_store seam): on
    # the f32 route it is gather_needed over the layer's kind
    # and first visible position; on the BF16 route the
    # widened copy materializes into the store's own
    # widening pair, so it is never owned.
    var gather_owned = kv.gather_is_owned(layer)
    var k_vis = kv.gather_visible(rt, layer, False)
    var v_vis = kv.gather_visible(rt, layer, True)
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    if splits == 1:
        # Short regime (Wave E, Lane E2): the direct-output
        # form - one launch, no partial buffers, no merge.
        # Its float path is the splits==1 partials path plus
        # the merge's final divide (see attention.mojo).
        _launch_tiled_direct(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            y_dev,
            stored,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            attn_reduce_tree,
        )
    else:
        var p_out = _alloc_f32(rt, splits * q_heads * head_dim)
        var p_max = _alloc_f32(rt, splits * q_heads)
        var p_sum = _alloc_f32(rt, splits * q_heads)
        _launch_tiled(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            stored,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            attn_reduce_tree,
        )
        var merge_err = create_zero_i32(rt, 1)
        rt.ctx.enqueue_function[attention_merge_kernel](
            p_out,
            p_max,
            p_sum,
            y_dev,
            Int32(q_heads),
            Int32(head_dim),
            Int32(splits),
            merge_err,
            grid_dim=q_heads,
            block_dim=ATTN_THREADS,
        )
        if download_i32(rt, merge_err, 1)[0] != 0:
            raise Error(
                "attention_split_empty_partials: every split"
                " partial for head is empty (device merge)"
            )
        # The partials are dead once the merge is enqueued
        # (single in-order queue: the merge reads them before
        # any later launch can rewrite them). Return them to
        # the pool; before Wave F they were fresh driver
        # allocations on every long-context layer call.
        rt.release_f32(p_out^, splits * q_heads * head_dim)
        rt.release_f32(p_max^, splits * q_heads)
        rt.release_f32(p_sum^, splits * q_heads)
    if gather_owned:
        # The materialized visible-order buffers are dead
        # once the attention launches above are enqueued.
        rt.release_f32(k_vis^, stored * kv_heads * head_dim)
        rt.release_f32(v_vis^, stored * kv_heads * head_dim)
    _ = log_debug(
        "gpu.layer",
        "attention resident tiled stored="
        + String(stored)
        + " tile="
        + String(tile)
        + " splits="
        + String(splits),
    )
    return y_dev^


def _attn_gate_buf(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    g_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = _alloc_f32(rt, n)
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


def _swiglu_buf(
    mut rt: GpuRuntime,
    g_buf: DeviceBuffer[DType.float32],
    u_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = _alloc_f32(rt, n)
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


def _residual_add_buf(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    b_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    """residual_add_kernel on resident buffers: the same
    plain f32 per-element add residual_add_cpu does on host
    rows, so the resident chain's arithmetic matches the
    hostchain's exactly."""
    var y_dev = _alloc_f32(rt, n)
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


# -- G052 fused decode kernels (MOJO_ENGINE_DECODE_FUSE_ADDNORM) ----
#
# The two fusions the knob selects, beside their launchers
# (the gpu_layer gate.mojo precedent: a kernel lives with
# its launcher in this package). Both replicate the standing
# kernels' arithmetic statement for statement - the shared
# reduction is rms_norm_kernel's, the rotation is
# rope_kernel's f32 angle form - so the fused chain's rows
# are bit-identical to the unfused chain's; only the launch
# count changes (norm+add: 2 launches become 1, twice per
# layer; Q/K norm+rope: 4 launches become 1 on sliding
# layers, 2 become 1 on global layers).


def residual_add_rms_norm_kernel(
    x: Pointer[Float32, MutAnyOrigin],
    residual: Pointer[Float32, MutAnyOrigin],
    w: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    width: Int32,
    eps: Float32,
):
    """y = residual + rms_norm(x) * w, one block per row:
    rms_norm_kernel's reduction and write arithmetic with
    the residual add folded into the write pass, replacing
    the standing _rms_norm_buf + _residual_add_buf pair
    (in that order: norm first, then add)."""
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var n = Int(width)
    var base = row * n
    var shared = stack_allocation[
        RMS_THREADS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = Float32(0.0)
    var i = tid
    while i < n:
        var v = x[unsafe_offset=base + i]
        acc += v * v
        i += RMS_THREADS
    shared[unsafe_offset=tid] = acc
    barrier()
    var stride = RMS_THREADS // 2
    while stride > 0:
        if tid < stride:
            shared[unsafe_offset=tid] = (
                shared[unsafe_offset=tid] + shared[unsafe_offset=tid + stride]
            )
        barrier()
        stride //= 2
    if tid == 0:
        shared[unsafe_offset=0] = Float32(1.0) / sqrt(
            shared[unsafe_offset=0] / Float32(n) + eps
        )
    barrier()
    var inv = shared[unsafe_offset=0]
    i = tid
    while i < n:
        y[unsafe_offset=base + i] = (
            residual[unsafe_offset=base + i]
            + x[unsafe_offset=base + i] * inv * w[unsafe_offset=i]
        )
        i += RMS_THREADS


def _residual_add_norm_buf(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    residual_buf: DeviceBuffer[DType.float32],
    n: Int,
    w_buf: DeviceBuffer[DType.float32],
    row_len: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    """The fused norm+add launcher (G052): one launch for
    the standing _rms_norm_buf + _residual_add_buf pair."""
    gpu_layer_check_norm(n, row_len, row_len)
    var rows = n // row_len
    var y_dev = _alloc_f32(rt, n)
    rt.ctx.enqueue_function[residual_add_rms_norm_kernel](
        x_buf,
        residual_buf,
        w_buf,
        y_dev,
        Int32(row_len),
        eps,
        grid_dim=rows,
        block_dim=RMS_THREADS,
    )
    return y_dev^


def qknorm_rope_kernel(
    q_in: Pointer[Float32, MutAnyOrigin],
    k_in: Pointer[Float32, MutAnyOrigin],
    q_w: Pointer[Float32, MutAnyOrigin],
    k_w: Pointer[Float32, MutAnyOrigin],
    q_out: Pointer[Float32, MutAnyOrigin],
    k_out: Pointer[Float32, MutAnyOrigin],
    head_dim: Int32,
    eps: Float32,
    position: Int32,
    base: Float32,
    rotate: Int32,
    q_heads: Int32,
):
    """Per-head RMSNorm of Q and K plus RoPE of both in
    one launch (G052): grid is q_heads + kv_heads blocks;
    block b < q_heads owns Q head b, the rest own K
    heads. The norm phase is rms_norm_kernel's reduction;
    the rotation is rope_kernel's f32 angle arithmetic at
    the one decode position, applied to the normed pairs
    when `rotate` is 1 (sliding layers), skipped
    otherwise (global layers: norm only, as the standing
    chain does). An Int32 flag, not a Bool: Bool is not
    DevicePassable in this MAX version."""
    var block = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var is_q = block < Int(q_heads)
    var head = block if is_q else block - Int(q_heads)
    var src_base = head * hd
    var shared = stack_allocation[
        RMS_THREADS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = Float32(0.0)
    var i = tid
    while i < hd:
        var v = (
            q_in[unsafe_offset=src_base + i]
            if is_q
            else k_in[unsafe_offset=src_base + i]
        )
        acc += v * v
        i += RMS_THREADS
    shared[unsafe_offset=tid] = acc
    barrier()
    var stride = RMS_THREADS // 2
    while stride > 0:
        if tid < stride:
            shared[unsafe_offset=tid] = (
                shared[unsafe_offset=tid] + shared[unsafe_offset=tid + stride]
            )
        barrier()
        stride //= 2
    if tid == 0:
        shared[unsafe_offset=0] = Float32(1.0) / sqrt(
            shared[unsafe_offset=0] / Float32(hd) + eps
        )
    barrier()
    var inv = shared[unsafe_offset=0]
    if rotate != 0:
        var half = hd // 2
        var p = tid
        while p < half:
            var exponent = -(Float32(2 * p) / Float32(hd))
            var angle = Float32(position) * pow(base, exponent)
            var c = cos(angle)
            var s = sin(angle)
            var g0 = (
                q_w[unsafe_offset=2 * p]
                if is_q
                else k_w[unsafe_offset=2 * p]
            )
            var g1 = (
                q_w[unsafe_offset=2 * p + 1]
                if is_q
                else k_w[unsafe_offset=2 * p + 1]
            )
            var a = (
                q_in[unsafe_offset=src_base + 2 * p] * inv * g0
                if is_q
                else k_in[unsafe_offset=src_base + 2 * p] * inv * g0
            )
            var b = (
                q_in[unsafe_offset=src_base + 2 * p + 1] * inv * g1
                if is_q
                else k_in[unsafe_offset=src_base + 2 * p + 1] * inv * g1
            )
            if is_q:
                q_out[unsafe_offset=src_base + 2 * p] = a * c - b * s
                q_out[unsafe_offset=src_base + 2 * p + 1] = a * s + b * c
            else:
                k_out[unsafe_offset=src_base + 2 * p] = a * c - b * s
                k_out[unsafe_offset=src_base + 2 * p + 1] = a * s + b * c
            p += RMS_THREADS
    else:
        i = tid
        while i < hd:
            var g = (
                q_w[unsafe_offset=i] if is_q else k_w[unsafe_offset=i]
            )
            var v = (
                q_in[unsafe_offset=src_base + i] * inv * g
                if is_q
                else k_in[unsafe_offset=src_base + i] * inv * g
            )
            if is_q:
                q_out[unsafe_offset=src_base + i] = v
            else:
                k_out[unsafe_offset=src_base + i] = v
            i += RMS_THREADS


def _qknorm_rope_buf(
    mut rt: GpuRuntime,
    q_buf: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    q_w_buf: DeviceBuffer[DType.float32],
    k_w_buf: DeviceBuffer[DType.float32],
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    eps: Float32,
    position: Int,
    base: Float32,
    rotate: Bool,
) raises -> Tuple[
    DeviceBuffer[DType.float32], DeviceBuffer[DType.float32]
]:
    """The fused Q/K norm(+rope) launcher (G052): one
    launch for the standing two _rms_norm_buf calls plus,
    on sliding layers, the two _rope_buf calls."""
    var q_out = _alloc_f32(rt, q_heads * head_dim)
    var k_out = _alloc_f32(rt, kv_heads * head_dim)
    rt.ctx.enqueue_function[qknorm_rope_kernel](
        q_buf,
        k_buf,
        q_w_buf,
        k_w_buf,
        q_out,
        k_out,
        Int32(head_dim),
        eps,
        Int32(position),
        base,
        Int32(1) if rotate else Int32(0),
        Int32(q_heads),
        grid_dim=q_heads + kv_heads,
        block_dim=RMS_THREADS,
    )
    return (q_out^, k_out^)
