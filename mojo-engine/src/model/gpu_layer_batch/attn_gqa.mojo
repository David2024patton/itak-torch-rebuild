# gpu_layer_batch/attn_gqa.mojo - the Beat-It Wave 5 GQA-grouped batched attention.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# One block per (element, KV head, split); partials bit-identical to Wave E per head.
#

from diag import log_debug
from attention.attention import (
    ATTN_MAX_HEAD_DIM,
    ATTN_NEG_INF,
    ATTN_THREADS,
    attn_split_range,
    attn_validate_tile,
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
from std.math import (
    exp,
    sqrt,
)
from std.memory import stack_allocation




# ---- Beat-It Wave 5: GQA-grouped batched attention --------
#
# attention_batch_tiled_gqa_kernel is the Wave E tiled
# kernel reorganized around the GQA group: one block owns
# (batch element, KV head, split) instead of (batch
# element, Q head, split), stages each K/V tile ONCE, and
# runs every Q head of the group against the staged tile.
# The Wave 5 diagnosis (bench/mojo-engine-beat-it-
# prefill5-2026-12-01.md) priced the per-head shape: the
# attention stage is 9.14 ms of the 33.44 ms layer at 512
# tokens (27 percent) and 39.23 of 85.78 ms at 1,022 (46
# percent), because each element's causal K/V span is
# re-read from device memory once per Q head - group
# times redundantly. The grouped block reads it once per
# KV head.
#
# The per-head float path is the Wave E kernel's,
# operation for operation: same tile order, same
# ascending-dim score dots, same tile-max fold, same
# rescale points, same ascending-t partial sums, so each
# head's partial (acc, max, sum) is bit-identical to the
# per-head kernel's, and the merge kernel and the
# partial layout are untouched. Only the block's
# assignment of work changed: which block computes a
# head, and how many heads share a staged tile.

comptime ATTN_GQA_MAX_GROUP = 16


def gqa_block_parts(
    idx: Int, splits: Int, kv_heads: Int
) -> Tuple[Int, Int, Int]:
    """(batch element, KV head, split) of one grouped
    attention block index: idx decomposes as
    ((b * kv_heads) + kv_head) * splits + split, the
    launch geometry of attention_batch_tiled_gqa_kernel.
    Pure; the kernel recomputes the same arithmetic
    inline and the tests walk the full grid through
    this one definition."""
    var split = idx % splits
    var kv_head = (idx // splits) % kv_heads
    var b = idx // (splits * kv_heads)
    return (b, kv_head, split)


def attention_gqa_lds_bytes(tile: Int) -> Int:
    """Shared-memory bytes one grouped attention block
    allocates at the staged-head cap: the K/V tile
    (tile x ATTN_MAX_HEAD_DIM), the staged Q rows and
    the accumulators (ATTN_GQA_MAX_GROUP x
    ATTN_MAX_HEAD_DIM each), the per-tile scores
    (ATTN_GQA_MAX_GROUP x tile), and five per-head
    control arrays (ATTN_GQA_MAX_GROUP each). Pure
    accounting over the grouped kernel's
    stack_allocation sizes; the tests hold the largest
    compiled tile inside the device limit."""
    var floats = (
        tile * ATTN_MAX_HEAD_DIM
        + 2 * ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM
        + ATTN_GQA_MAX_GROUP * tile
        + 5 * ATTN_GQA_MAX_GROUP
    )
    return floats * 4


def gpu_layer_check_attention_gqa(
    q_heads: Int, kv_heads: Int, head_dim: Int
) raises:
    """The grouped attention kernel's coverage, refused
    by name: the Q heads must divide into KV heads, the
    group must fit the staged-head cap (the block stages
    every Q row of the group in shared memory), and the
    head dim must fit the shared tile width the whole
    attention family stages."""
    if kv_heads <= 0 or q_heads <= 0 or q_heads % kv_heads != 0:
        var _diag_msg_1 = (
"gpu_layer_attention_gqa_unsupported: q heads "
            + String(q_heads)
            + " do not divide into kv heads "
            + String(kv_heads)
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)
    var group = q_heads // kv_heads
    if group > ATTN_GQA_MAX_GROUP:
        var _diag_msg_2 = (
"gpu_layer_attention_gqa_unsupported: GQA group "
            + String(group)
            + " exceeds the grouped kernel's staged-head cap "
            + String(ATTN_GQA_MAX_GROUP)
        )
        _ = log_debug("gpu.layer", _diag_msg_2)
        raise Error(_diag_msg_2)
    if head_dim > ATTN_MAX_HEAD_DIM:
        var _diag_msg_3 = (
"gpu_layer_attention_gqa_unsupported: head_dim "
            + String(head_dim)
            + " exceeds the staged tile width "
            + String(ATTN_MAX_HEAD_DIM)
        )
        _ = log_debug("gpu.layer", _diag_msg_3)
        raise Error(_diag_msg_3)


def attention_batch_gqa_partials_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """CPU mirror of attention_batch_tiled_gqa_kernel:
    the grouped partials over the whole batch.

    Same contract as attention_batch_causal_cpu (flat
    pre-rotated stores; element i reads the first
    first_stored + i rows), but instead of the merged
    rows it returns the partial buffers in the device
    layout, [batch][splits][num_q_heads][head_dim] and
    [batch][splits][num_q_heads], computed in the
    grouped kernel's own loop order: element, KV head,
    split, head-in-group, tile. The per-(head, split)
    arithmetic is attention_split_partials_cpu's tile
    body statement for statement, so on the same
    fixtures the grouped partials equal the per-head
    partials exactly - the reorganization the device
    kernel claims, proven on host before any card run.
    """
    var q_width = num_q_heads * head_dim
    var kv_width = num_kv_heads * head_dim
    if q_width <= 0 or kv_width <= 0 or len(q_rows) % q_width != 0:
        var _diag_msg_4 = (
"gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
        _ = log_debug("gpu.layer", _diag_msg_4)
        raise Error(_diag_msg_4)
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        var _diag_msg_5 = (
"gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
        _ = log_debug("gpu.layer", _diag_msg_5)
        raise Error(_diag_msg_5)
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        var _diag_msg_6 = (
"gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
        _ = log_debug("gpu.layer", _diag_msg_6)
        raise Error(_diag_msg_6)
    # Cycle-2 fix G343: splits <= 0 silently yielded
    # empty partial buffers; refuse by name, mirroring
    # the split twins' launcher check.
    if splits <= 0:
        raise Error(
            "attention_split_bad_splits: splits must be > 0, got "
            + String(splits)
        )
    attn_validate_tile(tile)
    # Cycle-1 fix T27: the device route's geometry gate
    # runs here too - the twin previously divided by a
    # zero or non-dividing kv_heads instead of refusing.
    gpu_layer_check_attention_gqa(num_q_heads, num_kv_heads, head_dim)
    var group = num_q_heads // num_kv_heads
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var p_out = List[Float32](
        capacity=batch * splits * num_q_heads * head_dim
    )
    p_out.resize(batch * splits * num_q_heads * head_dim, Float32(0.0))
    var p_max = List[Float32](capacity=batch * splits * num_q_heads)
    p_max.resize(batch * splits * num_q_heads, ATTN_NEG_INF)
    var p_sum = List[Float32](capacity=batch * splits * num_q_heads)
    p_sum.resize(batch * splits * num_q_heads, Float32(0.0))
    for b in range(batch):
        var stored = first_stored + b
        for kvh in range(num_kv_heads):
            for s in range(splits):
                var rng = attn_split_range(stored, splits, s)
                var start = rng[0]
                var end = start + rng[1]
                for h in range(group):
                    var head = kvh * group + h
                    var acc = List[Float32](capacity=head_dim)
                    acc.resize(head_dim, Float32(0.0))
                    var run_max = ATTN_NEG_INF
                    var run_sum = Float32(0.0)
                    var ts = start
                    while ts < end:
                        var tcount = tile
                        if end - ts < tcount:
                            tcount = end - ts
                        var scores = List[Float32](capacity=tcount)
                        scores.resize(tcount, Float32(0.0))
                        for t in range(tcount):
                            var k_off = (ts + t) * kv_width + kvh * head_dim
                            var dot = Float32(0.0)
                            for d in range(head_dim):
                                dot += (
                                    q_rows[
                                        b * q_width + head * head_dim + d
                                    ]
                                    * keys[k_off + d]
                                )
                            scores[t] = dot * scale
                        var new_max = run_max
                        for t in range(tcount):
                            if scores[t] > new_max:
                                new_max = scores[t]
                        var alpha = Float32(0.0)
                        if run_sum != Float32(0.0):
                            alpha = exp(run_max - new_max)
                        var probs = List[Float32](capacity=tcount)
                        probs.resize(tcount, Float32(0.0))
                        var psum = Float32(0.0)
                        for t in range(tcount):
                            probs[t] = exp(scores[t] - new_max)
                            psum += probs[t]
                        for d in range(head_dim):
                            var a = acc[d] * alpha
                            for t in range(tcount):
                                var v_off = (
                                    (ts + t) * kv_width + kvh * head_dim
                                )
                                a += probs[t] * values[v_off + d]
                            acc[d] = a
                        run_sum = run_sum * alpha + psum
                        run_max = new_max
                        ts += tile
                    var base = (
                        (b * splits + s) * num_q_heads + head
                    ) * head_dim
                    for d in range(head_dim):
                        p_out[base + d] = acc[d]
                    p_max[(b * splits + s) * num_q_heads + head] = run_max
                    p_sum[(b * splits + s) * num_q_heads + head] = run_sum
    return (p_out^, p_max^, p_sum^)


def attention_batch_tiled_gqa_kernel[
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
    """GQA-grouped batched tiled attention (Beat-It
    Wave 5): one block per (batch element, KV head,
    split); the block stages each K/V tile once and
    runs all `group` Q heads of the KV head against it.

    Buffers and partial layout are the Wave E kernel's
    exactly (the merge kernel consumes them unchanged).
    Per head, the float path is the Wave E kernel's:
    tiles ascend over the split's range, score dots
    ascend over the head dim, the tile max folds into
    the running max, one rescale by exp(old - new) (0
    on the first tile), probs exp(score - new max),
    the accumulator updates in ascending-t order, and
    the partial sum ascends over the tile. The grouped
    phases below compute those same values with the
    heads interleaved; no per-head operation order
    changes, so the partials are bit-identical to the
    per-head launch's. Host validates before launch
    (gpu_layer_check_attention_gqa): group <=
    ATTN_GQA_MAX_GROUP, head_dim <= ATTN_MAX_HEAD_DIM,
    TILE a compiled size."""
    var n_splits = Int(splits)
    var qh = Int(num_q_heads)
    var kvh = Int(num_kv_heads)
    var grp = Int(group)
    var idx = Int(block_idx.x)
    var parts = gqa_block_parts(idx, n_splits, kvh)
    var b = parts[0]
    var kv_head = parts[1]
    var split = parts[2]
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var row = kvh * hd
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
        ATTN_GQA_MAX_GROUP * TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var q_sh = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var acc = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var rmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var rsum = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var nmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var alpha_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var psum_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    # Stage every Q row of the group; zero the per-head
    # state (accumulators in shared, running max/sum in
    # their own arrays).
    var e = tid
    while e < grp * hd:
        var h = e // hd
        var d = e % hd
        q_sh[unsafe_offset=e] = q[
            unsafe_offset=b * qh * hd + (kv_head * grp + h) * hd + d
        ]
        acc[unsafe_offset=e] = Float32(0.0)
        e += ATTN_THREADS
    if tid < grp:
        rmax[unsafe_offset=tid] = ATTN_NEG_INF
        rsum[unsafe_offset=tid] = Float32(0.0)
    barrier()
    var tile_start = start
    while tile_start < end:
        var tcount = TILE
        if end - tile_start < tcount:
            tcount = end - tile_start
        e = tid
        while e < tcount * hd:
            var t = e // hd
            var dd = e % hd
            tile_buf[unsafe_offset=e] = keys[
                unsafe_offset=(tile_start + t) * row + kv_head * hd + dd
            ]
            e += ATTN_THREADS
        barrier()
        # Scores for every head of the group against the
        # staged K tile: one (head, position) task per
        # thread stride, each an ascending-dim dot - the
        # per-head kernel's own accumulation order.
        var task = tid
        while task < grp * tcount:
            var h2 = task // tcount
            var t2 = task % tcount
            var s = Float32(0.0)
            for dd2 in range(hd):
                s += (
                    q_sh[unsafe_offset=h2 * hd + dd2]
                    * tile_buf[unsafe_offset=t2 * hd + dd2]
                )
            scores[unsafe_offset=h2 * TILE + t2] = s * scale
            task += ATTN_THREADS
        barrier()
        # Per-head serial folds, one head per thread:
        # the tile max and the rescale, in the per-head
        # kernel's order (max folds run_max in, alpha is
        # exp(old - new) or 0 while the sum is still 0).
        if tid < grp:
            var m = rmax[unsafe_offset=tid]
            for t3 in range(tcount):
                var sc = scores[unsafe_offset=tid * TILE + t3]
                if sc > m:
                    m = sc
            nmax[unsafe_offset=tid] = m
            var al = Float32(0.0)
            if rsum[unsafe_offset=tid] != Float32(0.0):
                al = exp(rmax[unsafe_offset=tid] - m)
            alpha_a[unsafe_offset=tid] = al
        barrier()
        # Probs in place, then V replaces K in the tile
        # buffer (disjoint writes; one barrier covers
        # both before the accumulate phase reads either).
        task = tid
        while task < grp * tcount:
            var h3 = task // tcount
            var t4 = task % tcount
            scores[unsafe_offset=h3 * TILE + t4] = exp(
                scores[unsafe_offset=h3 * TILE + t4]
                - nmax[unsafe_offset=h3]
            )
            task += ATTN_THREADS
        e = tid
        while e < tcount * hd:
            var t5 = e // hd
            var dd5 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t5) * row + kv_head * hd + dd5
            ]
            e += ATTN_THREADS
        barrier()
        # Partial sums (one head per thread, ascending t)
        # and the accumulator updates (one (head, dim)
        # task per thread stride, ascending t) - the
        # per-head kernel's two phases, interleaved
        # across heads but never reordered within one.
        if tid < grp:
            var ps = Float32(0.0)
            for t6 in range(tcount):
                ps += scores[unsafe_offset=tid * TILE + t6]
            psum_a[unsafe_offset=tid] = ps
        task = tid
        while task < grp * hd:
            var h4 = task // hd
            var d4 = task % hd
            var a = acc[unsafe_offset=task] * alpha_a[unsafe_offset=h4]
            for t7 in range(tcount):
                a += (
                    scores[unsafe_offset=h4 * TILE + t7]
                    * tile_buf[unsafe_offset=t7 * hd + d4]
                )
            acc[unsafe_offset=task] = a
            task += ATTN_THREADS
        barrier()
        if tid < grp:
            rsum[unsafe_offset=tid] = (
                rsum[unsafe_offset=tid] * alpha_a[unsafe_offset=tid]
                + psum_a[unsafe_offset=tid]
            )
            rmax[unsafe_offset=tid] = nmax[unsafe_offset=tid]
        tile_start += TILE
    # Partials out, in the per-head kernel's layout and
    # slot arithmetic: the merge kernel cannot tell the
    # two launches apart.
    var wtask = tid
    while wtask < grp * hd:
        var h5 = wtask // hd
        var d5 = wtask % hd
        var head = kv_head * grp + h5
        var p_base = ((b * n_splits + split) * qh + head) * hd
        p_out[unsafe_offset=p_base + d5] = acc[unsafe_offset=wtask]
        wtask += ATTN_THREADS
    if tid < grp:
        var head2 = kv_head * grp + tid
        var slot = (b * n_splits + split) * qh + head2
        p_max[unsafe_offset=slot] = rmax[unsafe_offset=tid]
        p_sum[unsafe_offset=slot] = rsum[unsafe_offset=tid]


def _launch_batch_tiled_gqa(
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
    """One attention_batch_tiled_gqa_kernel launch at
    the compiled instantiation for `tile`
    (attn_validate_tile and gpu_layer_check_attention_
    gqa have already gated the geometry): grid = batch
    * kv_heads * splits blocks, block = ATTN_THREADS,
    the grouped twin of _launch_batch_tiled."""
    var grid = batch * kv_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[8]](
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
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[16]](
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
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[32]](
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
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[64]](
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
        var _diag_msg_7 = (
"gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )
        _ = log_debug("gpu.layer", _diag_msg_7)
        raise Error(_diag_msg_7)

