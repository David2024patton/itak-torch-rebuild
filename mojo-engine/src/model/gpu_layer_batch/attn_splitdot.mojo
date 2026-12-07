# gpu_layer_batch/attn_splitdot.mojo - the Beat-It Wave 12 split-dot grouped attention.
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# The team-dot restructure, intact and in the same call order as pre-split.
#

from diag import log_debug
from attention.attention import (
    ATTN_MAX_HEAD_DIM,
    ATTN_NEG_INF,
    ATTN_THREADS,
    attention_merge_partials_cpu,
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
from model.gpu_layer_batch.attn_gqa import (
    ATTN_GQA_MAX_GROUP,
    gqa_block_parts,
    gpu_layer_check_attention_gqa,
)
from std.math import (
    exp,
    sqrt,
)
from std.memory import stack_allocation




# ---- split-dot grouped attention (Beat-It Wave 12) --------
#
# attention_batch_tiled_gqa_splitdot_kernel is the Wave 5
# grouped kernel with its three serial folds restructured
# into collective reductions, mirroring the shape of
# Modular's RDNA attention family (max/kernels/src/nn/
# attention/gpu/amd_rdna at the 2026-12-01 ingest commit
# 0308bd25): there the QK product consumes the head dim
# in strips of BK=32 through a wave-wide 16x16x16 WMMA,
# so no lane ever walks the dim axis alone; the row max
# and row sum are lane-group shuffle reductions finished
# through shared memory; split-K partitions the span
# across blocks with a separate reduce; and the output
# accumulator lives in registers across the span tiles,
# rescaled per tile by the online-softmax correction.
# This engine is Float32 end to end and RDNA has no F32
# WMMA, so the mirror is structural, in the grouped
# kernel's own scalar idiom:
#
# - Scores: a team of SD threads per (head, position)
#   score; thread j sums the dims d = j, j+SD, ... in
#   ascending order, and the SD partials combine in
#   ascending j through shared memory. The dot is a
#   collective reduction, never one thread's serial
#   walk over head_dim.
# - Tile max and tile partial sum: strided partial
#   folds (ATTN_SPLITDOT_FOLD lanes per head, lane l
#   covers positions t = l, l+FOLD, ...) combined in
#   ascending lane order through shared memory - the
#   lane-group-plus-SMEM shape, with block threads
#   standing in for lanes.
# - Everything else is the grouped kernel's, statement
#   for statement: tile staging, tile order, the split
#   ranges, the rescale points, the probs, the
#   ascending-t accumulator update (the register-
#   fragment accumulation of the mirror), the partial
#   layout, and the merge kernel.
#
# The regrouping is the point and the cost: the score
# and partial-sum additions combine in a different
# order than the grouped kernel's serial folds, so the
# partials are NOT bit-identical to its, and the
# standing whole-prefill fingerprint moves with them.
# The route's drift is priced by tests/
# test_attention_splitdot_cpu.mojo, tests/
# test_batch_invariance_splitdot.mojo and tests/
# server_proof_attention_splitdot.mojo; the variant
# is seeded in the dispatch table since the
# 2026-12-02 landing, under the batch-invariance
# gate's second named exception.

comptime ATTN_SPLITDOT_FOLD = 8


def attn_splitdot_team(tile: Int) -> Int:
    """Threads cooperating on one score in the split-dot
    kernel at a compiled tile: 4 at tiles up to 32, 2 at
    tile 64, sized so the score-partials scratch (group
    x tile x team floats at the staged-head cap of 16)
    never exceeds 2,048 floats: 512 at tile 8, 1,024 at
    tile 16, and 2,048 at tiles 32 and 64. Pure; the launcher
    instantiates exactly the (tile, team) pairs this
    returns, and the CPU mirror sums in the same team
    shape."""
    if tile <= 32:
        return 4
    return 2


def attention_gqa_splitdot_lds_bytes(tile: Int) -> Int:
    """Shared-memory bytes one split-dot grouped block
    allocates: the grouped kernel's own budget
    (attention_gqa_lds_bytes) plus the score-partials
    scratch (ATTN_GQA_MAX_GROUP x tile x team) and the
    fold scratch (ATTN_GQA_MAX_GROUP x
    ATTN_SPLITDOT_FOLD). Pure accounting over the
    kernel's stack_allocation sizes."""
    var floats = (
        tile * ATTN_MAX_HEAD_DIM
        + 2 * ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM
        + ATTN_GQA_MAX_GROUP * tile
        + 5 * ATTN_GQA_MAX_GROUP
        + ATTN_GQA_MAX_GROUP * tile * attn_splitdot_team(tile)
        + ATTN_GQA_MAX_GROUP * ATTN_SPLITDOT_FOLD
    )
    return floats * 4


def gpu_layer_check_attention_gqa_splitdot(tile: Int) raises:
    """The split-dot kernel's own coverage, refused by
    name: its shared-memory budget (the grouped
    kernel's plus the two reduction scratches) must fit
    the device's 64 KiB per-block shared-memory limit
    at the staged-head cap. The geometry coverage is
    the grouped kernel's own
    (gpu_layer_check_attention_gqa)."""
    attn_validate_tile(tile)
    if attention_gqa_splitdot_lds_bytes(tile) > 65536:
        var _diag_msg_1 = (
"gpu_layer_attention_gqa_splitdot_unsupported: tile "
            + String(tile)
            + " needs "
            + String(attention_gqa_splitdot_lds_bytes(tile))
            + " shared bytes, over the 65536 device limit"
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)


def attention_batch_gqa_splitdot_partials_cpu(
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
    """CPU mirror of attention_batch_tiled_gqa_
    splitdot_kernel: the grouped partials over the
    whole batch, in the split-dot kernel's own loop
    order.

    Same contract and layout as
    attention_batch_gqa_partials_cpu; the arithmetic
    differs exactly where the device kernel's does:
    each score is the ascending-lane combine of the
    team's strided dim partials (team =
    attn_splitdot_team(tile)), the tile max folds
    ATTN_SPLITDOT_FOLD strided lane partials (max is
    exact under any fold order, so this leg matches
    the grouped mirror's), and the tile partial sum
    is the ascending-lane combine of strided partial
    sums. The probs, the rescale points, and the
    ascending-t accumulator update are the grouped
    mirror's statement for statement. On the same
    fixtures the split-dot partials therefore differ
    from the grouped partials only by the regrouped
    additions - the drift the wave exists to price,
    computable on host before any card run.
    """
    var q_width = num_q_heads * head_dim
    var kv_width = num_kv_heads * head_dim
    if q_width <= 0 or kv_width <= 0 or len(q_rows) % q_width != 0:
        var _diag_msg_2 = (
"gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
        _ = log_debug("gpu.layer", _diag_msg_2)
        raise Error(_diag_msg_2)
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        var _diag_msg_3 = (
"gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
        _ = log_debug("gpu.layer", _diag_msg_3)
        raise Error(_diag_msg_3)
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        var _diag_msg_4 = (
"gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
        _ = log_debug("gpu.layer", _diag_msg_4)
        raise Error(_diag_msg_4)
    # Cycle-2 fix G343: splits <= 0 refuses by name, the
    # same check as the grouped twin.
    if splits <= 0:
        raise Error(
            "attention_split_bad_splits: splits must be > 0, got "
            + String(splits)
        )
    attn_validate_tile(tile)
    # Cycle-1 fix T27: the device route's geometry gate
    # runs here too (see attention_batch_gqa_partials_cpu).
    gpu_layer_check_attention_gqa(num_q_heads, num_kv_heads, head_dim)
    var group = num_q_heads // num_kv_heads
    var team = attn_splitdot_team(tile)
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
                            for j in range(team):
                                var part = Float32(0.0)
                                var d = j
                                while d < head_dim:
                                    part += (
                                        q_rows[
                                            b * q_width
                                            + head * head_dim
                                            + d
                                        ]
                                        * keys[k_off + d]
                                    )
                                    d += team
                                dot += part
                            scores[t] = dot * scale
                        var new_max = run_max
                        for lane in range(ATTN_SPLITDOT_FOLD):
                            var m = ATTN_NEG_INF
                            var t = lane
                            while t < tcount:
                                if scores[t] > m:
                                    m = scores[t]
                                t += ATTN_SPLITDOT_FOLD
                            if m > new_max:
                                new_max = m
                        var alpha = Float32(0.0)
                        if run_sum != Float32(0.0):
                            alpha = exp(run_max - new_max)
                        var probs = List[Float32](capacity=tcount)
                        probs.resize(tcount, Float32(0.0))
                        for t in range(tcount):
                            probs[t] = exp(scores[t] - new_max)
                        var psum = Float32(0.0)
                        for lane in range(ATTN_SPLITDOT_FOLD):
                            var part = Float32(0.0)
                            var t = lane
                            while t < tcount:
                                part += probs[t]
                                t += ATTN_SPLITDOT_FOLD
                            psum += part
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


def attention_batch_gqa_splitdot_causal_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> List[Float32]:
    """The split-dot route's merged rows on host: the
    split-dot partials combined per element by the
    shared merge twin (attention_merge_partials_cpu),
    in the causal twin's contract (element i reads the
    first first_stored + i rows of the pre-rotated
    stores). The batch-invariance harness's attention
    for the wave-12 route."""
    var parts = attention_batch_gqa_splitdot_partials_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        num_q_heads,
        num_kv_heads,
        head_dim,
        splits,
        tile,
    )
    var q_width = num_q_heads * head_dim
    var batch = len(q_rows) // q_width
    var out = List[Float32](capacity=len(q_rows))
    out.resize(len(q_rows), Float32(0.0))
    for b in range(batch):
        var g_out = List[Float32](capacity=splits * q_width)
        g_out.resize(splits * q_width, Float32(0.0))
        var g_max = List[Float32](capacity=splits * num_q_heads)
        g_max.resize(splits * num_q_heads, Float32(0.0))
        var g_sum = List[Float32](capacity=splits * num_q_heads)
        g_sum.resize(splits * num_q_heads, Float32(0.0))
        for i in range(splits * q_width):
            g_out[i] = parts[0][b * splits * q_width + i]
        for i in range(splits * num_q_heads):
            g_max[i] = parts[1][b * splits * num_q_heads + i]
            g_sum[i] = parts[2][b * splits * num_q_heads + i]
        var merged = attention_merge_partials_cpu(
            g_out, g_max, g_sum, splits, num_q_heads, head_dim
        )
        for i in range(q_width):
            out[b * q_width + i] = merged[i]
    return out^


def attention_batch_tiled_gqa_splitdot_kernel[
    TILE: Int, SD: Int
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
    """Split-dot GQA-grouped batched tiled attention
    (Beat-It Wave 12): the Wave 5 grouped kernel's
    block assignment, staging, tile order, rescale
    points, partial layout, and ascending-t
    accumulator update, with its three serial folds
    restructured into collective reductions.

    The score for (head, position) is computed by a
    team of SD threads: thread j sums the dims
    d = j, j+SD, ... ascending into a shared partial,
    and one thread combines the SD partials in
    ascending j. The tile max and the tile partial
    sum fold ATTN_SPLITDOT_FOLD strided lane partials
    per head through shared memory, combined in
    ascending lane order. Both regroup the grouped
    kernel's serial additions - deliberately: the
    partials are not bit-identical to the grouped
    kernel's, and the route exists to price that
    difference. Host validates before launch
    (gpu_layer_check_attention_gqa and
    gpu_layer_check_attention_gqa_splitdot): group
    <= ATTN_GQA_MAX_GROUP, head_dim <=
    ATTN_MAX_HEAD_DIM, TILE a compiled size, SD the
    tile's attn_splitdot_team."""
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
    var dot_part = stack_allocation[
        ATTN_GQA_MAX_GROUP * TILE * SD,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var fold_part = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_SPLITDOT_FOLD,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    # Stage every Q row of the group; zero the per-head
    # state (the grouped kernel's preamble, unchanged).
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
        # Score partials: one (score, team lane) task
        # per thread stride; lane j sums the dims
        # j, j+SD, ... ascending.
        var slot = tid
        while slot < grp * tcount * SD:
            var sidx = slot // SD
            var j = slot % SD
            var h2 = sidx // tcount
            var t2 = sidx % tcount
            var part = Float32(0.0)
            var dd2 = j
            while dd2 < hd:
                part += (
                    q_sh[unsafe_offset=h2 * hd + dd2]
                    * tile_buf[unsafe_offset=t2 * hd + dd2]
                )
                dd2 += SD
            dot_part[unsafe_offset=(h2 * TILE + t2) * SD + j] = part
            slot += ATTN_THREADS
        barrier()
        # Combine the team partials in ascending lane
        # order into the scores array.
        var task = tid
        while task < grp * tcount:
            var h3 = task // tcount
            var t3 = task % tcount
            var s = Float32(0.0)
            for j2 in range(SD):
                s += dot_part[unsafe_offset=(h3 * TILE + t3) * SD + j2]
            scores[unsafe_offset=h3 * TILE + t3] = s * scale
            task += ATTN_THREADS
        barrier()
        # Tile max, fold stage 1: strided partial
        # maxes, ATTN_SPLITDOT_FOLD lanes per head.
        slot = tid
        while slot < grp * ATTN_SPLITDOT_FOLD:
            var h4 = slot // ATTN_SPLITDOT_FOLD
            var lane = slot % ATTN_SPLITDOT_FOLD
            var m = ATTN_NEG_INF
            var t4 = lane
            while t4 < tcount:
                var sc = scores[unsafe_offset=h4 * TILE + t4]
                if sc > m:
                    m = sc
                t4 += ATTN_SPLITDOT_FOLD
            fold_part[unsafe_offset=slot] = m
            slot += ATTN_THREADS
        barrier()
        # Fold stage 2: one head per thread folds its
        # lanes into the running max and the rescale
        # (the grouped kernel's fold, over the lane
        # partials instead of the raw tile).
        if tid < grp:
            var m2 = rmax[unsafe_offset=tid]
            for lane2 in range(ATTN_SPLITDOT_FOLD):
                var fm = fold_part[
                    unsafe_offset=tid * ATTN_SPLITDOT_FOLD + lane2
                ]
                if fm > m2:
                    m2 = fm
            nmax[unsafe_offset=tid] = m2
            var al = Float32(0.0)
            if rsum[unsafe_offset=tid] != Float32(0.0):
                al = exp(rmax[unsafe_offset=tid] - m2)
            alpha_a[unsafe_offset=tid] = al
        barrier()
        # Probs in place, then V replaces K in the tile
        # buffer (the grouped kernel's phase, unchanged).
        task = tid
        while task < grp * tcount:
            var h5 = task // tcount
            var t5 = task % tcount
            scores[unsafe_offset=h5 * TILE + t5] = exp(
                scores[unsafe_offset=h5 * TILE + t5]
                - nmax[unsafe_offset=h5]
            )
            task += ATTN_THREADS
        e = tid
        while e < tcount * hd:
            var t6 = e // hd
            var dd6 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t6) * row + kv_head * hd + dd6
            ]
            e += ATTN_THREADS
        barrier()
        # Partial-sum fold stage 1: strided partial
        # sums, ATTN_SPLITDOT_FOLD lanes per head.
        slot = tid
        while slot < grp * ATTN_SPLITDOT_FOLD:
            var h6 = slot // ATTN_SPLITDOT_FOLD
            var lane3 = slot % ATTN_SPLITDOT_FOLD
            var ps = Float32(0.0)
            var t7 = lane3
            while t7 < tcount:
                ps += scores[unsafe_offset=h6 * TILE + t7]
                t7 += ATTN_SPLITDOT_FOLD
            fold_part[unsafe_offset=slot] = ps
            slot += ATTN_THREADS
        barrier()
        # Fold stage 2 (one head per thread) and the
        # accumulator updates (one (head, dim) task per
        # thread stride, ascending t - the grouped
        # kernel's own order).
        if tid < grp:
            var ps2 = Float32(0.0)
            for lane4 in range(ATTN_SPLITDOT_FOLD):
                ps2 += fold_part[
                    unsafe_offset=tid * ATTN_SPLITDOT_FOLD + lane4
                ]
            psum_a[unsafe_offset=tid] = ps2
        task = tid
        while task < grp * hd:
            var h7 = task // hd
            var d7 = task % hd
            var a = acc[unsafe_offset=task] * alpha_a[unsafe_offset=h7]
            for t8 in range(tcount):
                a += (
                    scores[unsafe_offset=h7 * TILE + t8]
                    * tile_buf[unsafe_offset=t8 * hd + d7]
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
    # Partials out, in the grouped kernel's layout and
    # slot arithmetic: the merge kernel cannot tell the
    # two launches apart.
    var wtask = tid
    while wtask < grp * hd:
        var h8 = wtask // hd
        var d8 = wtask % hd
        var head = kv_head * grp + h8
        var p_base = ((b * n_splits + split) * qh + head) * hd
        p_out[unsafe_offset=p_base + d8] = acc[unsafe_offset=wtask]
        wtask += ATTN_THREADS
    if tid < grp:
        var head2 = kv_head * grp + tid
        var slot2 = (b * n_splits + split) * qh + head2
        p_max[unsafe_offset=slot2] = rmax[unsafe_offset=tid]
        p_sum[unsafe_offset=slot2] = rsum[unsafe_offset=tid]


def _launch_batch_tiled_gqa_splitdot(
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
    """One attention_batch_tiled_gqa_splitdot_kernel
    launch at the compiled (tile, team) instantiation
    for `tile` (attn_validate_tile,
    gpu_layer_check_attention_gqa and
    gpu_layer_check_attention_gqa_splitdot have already
    gated the geometry): grid = batch * kv_heads *
    splits blocks, block = ATTN_THREADS, the split-dot
    twin of _launch_batch_tiled_gqa."""
    var grid = batch * kv_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[8, 4]
        ](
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
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[16, 4]
        ](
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
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[32, 4]
        ](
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
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[64, 2]
        ](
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
        var _diag_msg_5 = (
"gpu_layer_bad_shape: attention tile "
            + String(tile)
            + " is not a compiled tile (8/16/32/64)"
        )
        _ = log_debug("gpu.layer", _diag_msg_5)
        raise Error(_diag_msg_5)
