# gpu_dflash_kernels.mojo - Wave GPU-SPEC: the DFlash
# draft's named exception kernels.
#
# WHY THIS MODULE EXISTS (the wave's exception rule): the
# draft device forward reuses the target's GPU layer
# machinery (the tuned GEMV family, rms_norm_kernel, the
# gate / SwiGLU / residual elementwise kernels) for
# everything those kernels can express. Three draft
# operations have NO expression in that machinery, and
# each lives here as a small named kernel instead of a
# forked layer path:
#
# 1. NEOX RoPE. The target's device rope_kernel is the
#    NORM (interleaved) pairing; the draft file's metadata
#    pins NEOX (half-split) pairing - the trap
#    spec/rope_neox.mojo records from the file's own
#    reference implementation. dflash_rope_neox_kernel is
#    rope_neox_cpu's math in rope_kernel's launch shape
#    (one thread per pair, f32 angles on device; the CPU
#    twin's f64 angles are the parity reference).
#
# 2. Block attention over two K/V sources. The target's
#    attention consumes its device KV cache in the cache's
#    own layout; the draft's attention reads CONDITIONING
#    rows from the draft cache (position-major blocks)
#    PLUS the current block's own rows, under the draft's
#    mask (the file's causal flag - false for this draft,
#    so block rows see each other - and the sliding window
#    over absolute positions). The two kernels are the two
#    halves of attention_row (scale 1/sqrt(key_length),
#    softmax over the visible set) split at a scores
#    buffer, reading both sources through a 6-int layout
#    buffer (key/value strides and layer offsets), so no
#    concatenation copies are ever made.
#
# 3. The inject mapping is host-side list building
#    (dflash_inject_src_rows below): which captured target
#    row feeds which conditioning row of the fc input. It
#    is pure and host-tested; the fusion itself is fc +
#    encoder norm through the reused machinery in
#    gpu_dflash_model.
#
# All kernels are correctness-first forms (the scores
# kernel is one thread per (row, head, position); the
# attend kernel's softmax statistics are computed by one
# thread per (row, head)). They compile for gfx1100 in
# this wave and are card-proven in the window the wave
# note scripts; faster shapes are later tuning work, not
# silent swaps.
#
# Refusals: none inside kernels (the host validates); the
# host helper raises spec_dflash_capture_missing by name.
# Diag: spec.gpu_dflash events at the call sites.

from std.math import cos, exp, pow, sin
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace

from max.gpu import barrier, block_dim, block_idx, thread_idx

from diag import log_debug
from telemetry import emit_span_oneshot

# The attention layout buffer: [k_a_stride, k_a_off,
# k_b_stride, v_a_stride, v_a_off, v_b_stride], element
# strides/offsets into the two sources for THIS layer.
comptime DFLASH_LAYOUT_LEN = 6
comptime DFLASH_LAYOUT_K_A_STRIDE = 0
comptime DFLASH_LAYOUT_K_A_OFF = 1
comptime DFLASH_LAYOUT_K_B_STRIDE = 2
comptime DFLASH_LAYOUT_V_A_STRIDE = 3
comptime DFLASH_LAYOUT_V_A_OFF = 4
comptime DFLASH_LAYOUT_V_B_STRIDE = 5

# The hidden-position sentinel for masked scores (the CPU
# attention's own -1.0e30).
comptime DFLASH_MASKED = Float32(-1.0e30)


def dflash_rope_neox_kernel(
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    positions: Pointer[Int32, MutAnyOrigin],
    heads: Int32,
    head_dim: Int32,
    base: Float32,
):
    """GPU NEOX RoPE: one thread per pair, pairs split
    across the head vector's two halves (element i pairs
    with i + head_dim/2). positions holds one position per
    ROW; the vector index decomposes as row * heads + head.
    Angles in f32 (rope_kernel's device convention);
    rope_neox_cpu (f64 angles) is the parity reference.
    The launcher sizes the grid to rows*heads*head_dim/2
    threads exactly, so no bounds check is needed."""
    var pair = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var half = Int(head_dim) // 2
    var vec = pair // half
    var i = pair % half
    var row = vec // Int(heads)
    var exponent = -(Float32(2 * i) / Float32(head_dim))
    var angle = Float32(positions[unsafe_offset=row]) * pow(base, exponent)
    var c = cos(angle)
    var s = sin(angle)
    var off = vec * Int(head_dim) + i
    var a = x[unsafe_offset=off]
    var b = x[unsafe_offset=off + half]
    y[unsafe_offset=off] = a * c - b * s
    y[unsafe_offset=off + half] = a * s + b * c


def dflash_block_scores_kernel(
    q: Pointer[Float32, MutAnyOrigin],
    keys_a: Pointer[Float32, MutAnyOrigin],
    keys_b: Pointer[Float32, MutAnyOrigin],
    scores: Pointer[Float32, MutAnyOrigin],
    layout: Pointer[Int32, MutAnyOrigin],
    committed: Int32,
    total: Int32,
    q_len: Int32,
    q_heads: Int32,
    group: Int32,
    head_dim: Int32,
    scale: Float32,
    causal: Int32,
    window: Int32,
    start_position: Int32,
):
    """One thread per (block row, q head, position): the
    scaled dot of the row's head query against the
    position's K row, or the masked sentinel when the
    draft's mask hides the position (causal flag, or the
    sliding window, both over ABSOLUTE positions: a
    position is hidden when abs_pos > row_pos, or when
    abs_pos <= row_pos - window). Positions
    0..committed-1 read source A (the draft cache) through
    the layout's key stride/offset; the rest read source
    B (the block's own K rows). The ordinal p selects the
    source; the mask tests use the absolute position
    (cycle-1 fix T8: the ordinal and the absolute
    position diverge whenever start_position != the
    committed cache length, e.g. after a rewind)."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var span = Int(q_heads) * Int(total)
    if idx >= Int(q_len) * span:
        return
    var r = idx // span
    var rem = idx % span
    var h = rem // Int(total)
    var p = rem % Int(total)
    var row_pos = Int(start_position) + r
    var abs_pos = p
    if p >= Int(committed):
        abs_pos = Int(start_position) + (p - Int(committed))
    var visible = True
    if causal != 0 and abs_pos > row_pos:
        visible = False
    if window > 0 and abs_pos <= row_pos - Int(window):
        visible = False
    var out_idx = (r * Int(q_heads) + h) * Int(total) + p
    if not visible:
        scores[unsafe_offset=out_idx] = DFLASH_MASKED
        return
    var kv_head = h // Int(group)
    var q_base = (r * Int(q_heads) + h) * Int(head_dim)
    var acc = Float32(0.0)
    if p < Int(committed):
        var k_base = (
            p * Int(layout[unsafe_offset=DFLASH_LAYOUT_K_A_STRIDE])
            + Int(layout[unsafe_offset=DFLASH_LAYOUT_K_A_OFF])
            + kv_head * Int(head_dim)
        )
        for d in range(Int(head_dim)):
            acc += q[unsafe_offset=q_base + d] * keys_a[unsafe_offset=k_base + d]
    else:
        var k_base = (p - Int(committed)) * Int(
            layout[unsafe_offset=DFLASH_LAYOUT_K_B_STRIDE]
        ) + kv_head * Int(head_dim)
        for d in range(Int(head_dim)):
            acc += q[unsafe_offset=q_base + d] * keys_b[unsafe_offset=k_base + d]
    scores[unsafe_offset=out_idx] = acc * scale


def dflash_block_attend_kernel(
    scores: Pointer[Float32, MutAnyOrigin],
    values_a: Pointer[Float32, MutAnyOrigin],
    values_b: Pointer[Float32, MutAnyOrigin],
    out_buf: Pointer[Float32, MutAnyOrigin],
    layout: Pointer[Int32, MutAnyOrigin],
    committed: Int32,
    total: Int32,
    q_heads: Int32,
    group: Int32,
    value_len: Int32,
):
    """One workgroup per (block row, q head): thread 0
    computes the row's softmax max and sum into shared
    memory; every thread then produces one output element
    (thread d owns value element d, block_dim ==
    value_len) as the probability-weighted sum over all
    positions, reading values from source A (cache) or B
    (block) through the layout's value stride/offset.
    Masked positions carry exp(sentinel - max) == 0 and
    contribute nothing, exactly the CPU softmax over the
    visible set."""
    var rh = Int(block_idx.x)
    var r = rh // Int(q_heads)
    var h = rh % Int(q_heads)
    var d = Int(thread_idx.x)
    var stats = stack_allocation[
        3, Float32, address_space=AddressSpace.SHARED
    ]()
    var srow = (r * Int(q_heads) + h) * Int(total)
    if d == 0:
        var maxv = DFLASH_MASKED
        for p in range(Int(total)):
            var s = scores[unsafe_offset=srow + p]
            if s > maxv:
                maxv = s
        var sumv = Float32(0.0)
        for p in range(Int(total)):
            sumv += exp(scores[unsafe_offset=srow + p] - maxv)
        stats[unsafe_offset=0] = maxv
        stats[unsafe_offset=1] = sumv
        # Cycle-2 fix G208: count the visible positions.
        # When every position is masked, maxv is the
        # sentinel itself and exp(sentinel - maxv) == 1
        # per position, so the row would attend uniformly
        # over the masked set; the CPU twin's result for
        # an empty visible set is no contribution (zeros).
        var nvis = Float32(0.0)
        for p in range(Int(total)):
            if scores[unsafe_offset=srow + p] != DFLASH_MASKED:
                nvis += Float32(1.0)
        stats[unsafe_offset=2] = nvis
    barrier()
    if stats[unsafe_offset=2] == Float32(0.0):
        out_buf[unsafe_offset=rh * Int(value_len) + d] = Float32(0.0)
        return
    var maxv = stats[unsafe_offset=0]
    var sumv = stats[unsafe_offset=1]
    var kv_head = h // Int(group)
    var acc = Float32(0.0)
    for p in range(Int(total)):
        var prob = exp(scores[unsafe_offset=srow + p] - maxv) / sumv
        if prob == Float32(0.0):
            continue
        if p < Int(committed):
            var v_base = (
                p * Int(layout[unsafe_offset=DFLASH_LAYOUT_V_A_STRIDE])
                + Int(layout[unsafe_offset=DFLASH_LAYOUT_V_A_OFF])
                + kv_head * Int(value_len)
            )
            acc += prob * values_a[unsafe_offset=v_base + d]
        else:
            var v_base = (p - Int(committed)) * Int(
                layout[unsafe_offset=DFLASH_LAYOUT_V_B_STRIDE]
            ) + kv_head * Int(value_len)
            acc += prob * values_b[unsafe_offset=v_base + d]
    out_buf[unsafe_offset=rh * Int(value_len) + d] = acc


def dflash_inject_src_rows(
    rows: Int,
    cond_layers: List[Int],
    capture_layers: List[Int],
    block_len: Int,
) raises -> List[Int]:
    """The inject conditioning assembly as pure data: for
    output row (position r, conditioning layer l) of the
    fused feature block, the source row index into the
    verify forward's captures layout ([layer][T][hidden],
    capture_layers order). Output rows are position-major,
    layer-minor - the concatenation order the fc projection
    consumes (per position, the target layers' rows in
    target_layers order). A conditioning layer with no
    matching capture refuses spec_dflash_capture_missing
    by name: the session's capture set must cover the
    draft's target layers."""
    var out = List[Int](capacity=rows * len(cond_layers))
    for r in range(rows):
        for l in range(len(cond_layers)):
            var ci = -1
            for i in range(len(capture_layers)):
                if capture_layers[i] == cond_layers[l]:
                    ci = i
                    break
            if ci < 0:
                raise Error(
                    "spec_dflash_capture_missing: conditioning layer "
                    + String(cond_layers[l])
                    + " is not in the verify capture set; the"
                    + " session must capture every target layer"
                )
            out.append(ci * block_len + r)
    _ = emit_span_oneshot("inject src")
    _ = log_debug(
        "spec.gpu_dflash",
        "inject src rows=" + String(len(out)),
    )
    return out^
