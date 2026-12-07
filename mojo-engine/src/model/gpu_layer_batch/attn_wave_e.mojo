# gpu_layer_batch/attn_wave_e.mojo - the Wave E batched tiled attention pair and its launcher.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# attention_batch_tiled_kernel + attention_batch_merge_kernel, unchanged.
#

from diag import log_debug
from attention.attention import (
    ATTN_MAX_HEAD_DIM,
    ATTN_NEG_INF,
    ATTN_THREADS,
)
from gpu.context import GpuRuntime
from max.gpu import (
    barrier,
    block_dim,
    block_idx,
    thread_idx,
)
from max.gpu.host import DeviceBuffer
from max.gpu.memory import AddressSpace
from std.math import exp
from std.memory import stack_allocation




# ---- batched attention kernels (Wave E) ----------------------
#
# attention_batch_tiled_kernel is attention_tiled_kernel
# (attention/attention.mojo, Lane D2) with one added
# dimension: the block index decomposes as
# ((batch element) * q_heads + head) * splits + split, the
# Q row and the partial slot are offset by the batch
# element, and each element's split ranges partition its
# OWN causal stored count (first_stored + element). The
# tile staging, online softmax, and partial layout per
# element are D2's, statement for statement; the merge
# kernel is attention_merge_kernel with the same batch
# offset on its input partials and output row.


def attention_batch_tiled_kernel[
    TILE: Int
](
    q: Pointer[Float32, MutAnyOrigin],
    keys: Pointer[Float32, MutAnyOrigin],
    values: Pointer[Float32, MutAnyOrigin],
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    first_stored: Int32,
    num_kv_heads: Int32,
    num_q_heads: Int32,
    head_dim: Int32,
    group: Int32,
    scale: Float32,
    splits: Int32,
):
    var n_splits = Int(splits)
    var qh = Int(num_q_heads)
    var idx = Int(block_idx.x)
    var split = idx % n_splits
    var head = (idx // n_splits) % qh
    var b = idx // (n_splits * qh)
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var kv_head = head // Int(group)
    var row = Int(num_kv_heads) * hd
    var nstored = Int(first_stored) + b
    var base_chunk = nstored // n_splits
    var rem = nstored % n_splits
    var start: Int
    var length: Int
    if split < rem:
        start = split * (base_chunk + 1)
        length = base_chunk + 1
    else:
        start = rem * (base_chunk + 1) + (split - rem) * base_chunk
        length = base_chunk
    var end = start + length
    var tile_buf = stack_allocation[
        TILE * ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var scores = stack_allocation[
        TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var q_sh = stack_allocation[
        ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var red = stack_allocation[
        ATTN_THREADS, Float32, address_space=AddressSpace.SHARED
    ]()
    if tid < hd:
        q_sh[unsafe_offset=tid] = q[unsafe_offset=b * qh * hd + head * hd + tid]
    barrier()
    var d = tid
    var acc = Float32(0.0)
    var run_max = ATTN_NEG_INF
    var run_sum = Float32(0.0)
    var tile_start = start
    while tile_start < end:
        var tcount = TILE
        if end - tile_start < tcount:
            tcount = end - tile_start
        var e = tid
        while e < tcount * hd:
            var t = e // hd
            var dd = e % hd
            tile_buf[unsafe_offset=e] = keys[
                unsafe_offset=(tile_start + t) * row + kv_head * hd + dd
            ]
            e += ATTN_THREADS
        barrier()
        if tid < tcount:
            var s = Float32(0.0)
            for dd2 in range(hd):
                s += (
                    q_sh[unsafe_offset=dd2]
                    * tile_buf[unsafe_offset=tid * hd + dd2]
                )
            scores[unsafe_offset=tid] = s * scale
        barrier()
        if tid == 0:
            var m = run_max
            for t2 in range(tcount):
                if scores[unsafe_offset=t2] > m:
                    m = scores[unsafe_offset=t2]
            red[unsafe_offset=0] = m
        barrier()
        var new_max = red[unsafe_offset=0]
        var alpha = Float32(0.0)
        if run_sum != Float32(0.0):
            alpha = exp(run_max - new_max)
        if tid < tcount:
            scores[unsafe_offset=tid] = exp(scores[unsafe_offset=tid] - new_max)
        barrier()
        e = tid
        while e < tcount * hd:
            var t3 = e // hd
            var dd3 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t3) * row + kv_head * hd + dd3
            ]
            e += ATTN_THREADS
        barrier()
        if tid == 0:
            var psum = Float32(0.0)
            for t4 in range(tcount):
                psum += scores[unsafe_offset=t4]
            red[unsafe_offset=1] = psum
        if d < hd:
            var a = acc * alpha
            for t5 in range(tcount):
                a += (
                    scores[unsafe_offset=t5]
                    * tile_buf[unsafe_offset=t5 * hd + d]
                )
            acc = a
        barrier()
        run_sum = run_sum * alpha + red[unsafe_offset=1]
        run_max = new_max
        tile_start += TILE
    var p_base = ((b * n_splits + split) * qh + head) * hd
    if d < hd:
        p_out[unsafe_offset=p_base + d] = acc
    if tid == 0:
        p_max[unsafe_offset=(b * n_splits + split) * qh + head] = run_max
        p_sum[unsafe_offset=(b * n_splits + split) * qh + head] = run_sum


def attention_batch_merge_kernel(
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    num_q_heads: Int32,
    head_dim: Int32,
    splits: Int32,
    err: Pointer[Int32, MutAnyOrigin],
):
    """Batched split-KV merge: one block per (batch
    element, Q head); splits combined in order with the
    exact logsumexp rescaling of attention_merge_kernel,
    including the empty-partial skip and the first-non-
    empty adoption. The all-empty case is reported
    through the error flag exactly as in
    attention_merge_kernel (cycle-3 fix G013)."""
    var qh = Int(num_q_heads)
    var idx = Int(block_idx.x)
    var head = idx % qh
    var b = idx // qh
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var d = tid
    var acc = Float32(0.0)
    var run_max = ATTN_NEG_INF
    var run_sum = Float32(0.0)
    for s in range(Int(splits)):
        var slot = (b * Int(splits) + s) * qh + head
        var ps = p_sum[unsafe_offset=slot]
        if ps != Float32(0.0):
            var pm = p_max[unsafe_offset=slot]
            var base = slot * hd
            if run_sum == Float32(0.0):
                run_max = pm
                run_sum = ps
                if d < hd:
                    acc = p_out[unsafe_offset=base + d]
            else:
                var new_max = run_max if run_max > pm else pm
                var a1 = exp(run_max - new_max)
                var a2 = exp(pm - new_max)
                if d < hd:
                    acc = acc * a1 + p_out[unsafe_offset=base + d] * a2
                run_sum = run_sum * a1 + ps * a2
                run_max = new_max
    if tid == 0 and run_sum == Float32(0.0):
        err[unsafe_offset=0] = 1
    if d < hd:
        y[unsafe_offset=b * qh * hd + head * hd + d] = acc / run_sum


def _launch_batch_tiled(
    mut rt: GpuRuntime,
    tile: Int,
    q_buf: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    first_stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    batch: Int,
) raises:
    """One attention_batch_tiled_kernel launch at the
    compiled instantiation for `tile` (attn_validate_tile
    has already gated the value): grid = batch * q_heads *
    splits blocks, block = ATTN_THREADS, mirroring
    gpu_layer._launch_tiled's geometry for the pair."""
    var grid = batch * q_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[8]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 16:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[16]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 32:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[32]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 64:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[64]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    else:
        var _diag_msg_1 = (
"gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)

