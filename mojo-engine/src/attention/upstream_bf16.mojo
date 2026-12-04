# attention/upstream_bf16.mojo - the upstream RDNA
# attention route (Pathways Stage 1, Half B, 2026-12-02):
# dispatch route attn_upstream_bf16 at site
# prefill.attention, selected by the knob
# MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16 over the
# cache_bf16 store only.
#
# The route (design Part 6, Stage 1 Half B): Modular's
# compiled RDNA flash attention (nn.attention.gpu.mha
# flash_attention over nn.attention.mha_mask masks)
# runs over this engine's own buffers. The BF16 cache
# store hands its visible rows over in their stored
# form (gpu.kv_store gather_visible_bf16); the batch's
# f32 queries are narrowed to BF16 by the small kernel
# below; upstream accumulates in f32 and writes BF16;
# the output is widened back to f32, the shape and
# dtype every consumer of the batch attention contract
# already reads. Upstream's operand layout
# [pos][kv_head][depth] is the store's flat layout
# exactly (the adoption filing,
# bench/mojo-engine-adopt-attention-2026-12-01.md), so
# no transposition exists on this route.
#
# The masks carry the layer's own semantics: CausalMask
# for global layers, SlidingWindowCausalMask[2048] for
# window layers - upstream's mask keeps keys in
# [q - window + 1, q], the engine's window rule exactly.
# The batch contract guarantees every stored key is
# inside every query's window (the step refuses a batch
# that would wrap), so under this contract the window
# mask never binds; it is passed anyway, because the
# mask is the layer's semantics, not an optimization.
# The query span is right-aligned by upstream's own
# convention (start_pos = num_keys - seq_len): query
# row i reads absolute position start_position + i,
# which is the batch contract's causal rule verbatim.
#
# NUMERICS, stated plainly: this route is NOT
# bit-identical to the standing route. Its operands
# are BF16 (queries narrowed on entry, keys and values
# read in their stored BF16 form), its softmax
# probabilities are BF16 for the value product, and its
# accumulation is f32 - a different math class from the
# reference combination's f32 operands with f32
# probabilities. The combination's proof tier is Tier 2
# (design Part 4.2): token identity is the card stage's
# golden gate to answer, and the drift between this
# route and the f32 reference is measured on host
# fixtures against this module's CPU twin
# (attention_upstream_bf16_cpu, which models the math
# class: BF16 operands, f32 scores and accumulation,
# BF16 probabilities, BF16 output), frozen as a named
# bound in the combination's test, and published in
# the stage filing - never hidden, never claimed as
# Tier 1 from host evidence.
#
# Refusals, by name:
# - path_combo_upstream_attn_needs_bf16_or_fp8_cache:
#   the route over any store but the BF16 store (the
#   combination law, config/paths.mojo owns the text;
#   resolution refuses the combination before
#   construction, and this module re-checks at the
#   step so a direct caller hears the same name).
# - attention_upstream_bad_shape: a geometry upstream
#   cannot serve (head_dim outside {64, 128, 256, 512}
#   on RDNA, a head count that does not divide, or a
#   non-positive count).
# - attention_upstream_window_unbuilt: a window layer
#   whose window is not 2048. The mask is a compile-
#   time parameter upstream; this route is compiled
#   for Glimmer's window. A second window size is a
#   second instantiation, named here rather than
#   silently served by the causal mask.
# - gpu_layer_bad_shape / gpu_kv_window_wrapped: the
#   batch contract's own refusals, mirrored verbatim
#   from model.gpu_layer_batch so the route refuses
#   exactly what the standing route refuses.
#
# Diag: this module emits on the attention.upstream
# phase through src/diag.mojo (the design's Part 5.1
# per-path block): one line per served call naming the
# route, the mask, the span, and the store; the CPU
# twin's callers emit the proof verdict lines. The
# combination's selection and refusal lines live in
# config/paths.mojo (paths.select / paths.slot /
# paths.combo), and the route rides the telemetry
# combination record as path.attn_route.
#
# The decode.attention site exists (dispatch) but this
# route does not serve it in this stage: upstream's
# decode call was compile-proven at batch 1 in the
# build probes, but its per-token operand cost at
# decode shapes is unmeasured (the design's open
# question upstream_attn_decode_shape), so decode
# keeps resolving to the standing route until the
# card stage prices it. The filing names this.

from std.math import exp, sqrt

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from layout import TileTensor, row_major
from nn.attention.gpu.mha import flash_attention
from nn.attention.mha_mask import CausalMask, SlidingWindowCausalMask

from config.paths import upstream_attn_combo_error
from diag import log_debug
from gpu.context import GpuRuntime, create_zero_f32
from gpu.kv_store import DeviceKvStore
from kv.cache import LayerKind
from kv.cache_bf16 import bf16_bits_to_f32, f32_to_bf16_bits

comptime UPSTREAM_ATTN_THREADS = 256
# The sliding window this route is compiled for:
# Glimmer's window, the only windowed geometry the
# engine serves today. A second size is a second
# mask instantiation (see the header's refusal list).
comptime UPSTREAM_ATTN_WINDOW = 2048


def attn_upstream_narrow_kernel(
    src: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[BFloat16, MutAnyOrigin],
    n: Int32,
):
    """GPU narrowing: dst[i] = bf16(src[i]), the
    hardware round-to-nearest-even cast - the same
    rounding the BF16 store's write path applies to
    K/V rows, so the route's Q operands are rounded
    exactly like its K/V operands. One thread per
    element, bounds-guarded."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.bfloat16]()


def attn_upstream_widen_kernel(
    src: Pointer[BFloat16, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    """GPU widening: dst[i] = f32(src[i]), exact (every
    BF16 value is an f32 value). One thread per
    element, bounds-guarded."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()


def bf16_round(x: Float32) -> Float32:
    """One value through the BF16 rounding and back:
    the host codec's round-to-nearest-even narrowing,
    widened exactly. The CPU twin's rounding primitive,
    shared with the cache codec so the twin and the
    store round identically by construction."""
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


def gpu_layer_check_attention_upstream(
    q_heads: Int, kv_heads: Int, head_dim: Int
) raises:
    """The route's geometry gate, named so the batch
    step can run it BEFORE any KV append mutates the
    cache (the house pre-append gate law): a config the
    route cannot serve refuses before the batch lands,
    never mid-prefill. Upstream's RDNA gate serves
    BF16 head depths {64, 128, 256, 512} (the adoption
    filing); the group must divide."""
    if head_dim != 64 and head_dim != 128 and head_dim != 256 and head_dim != 512:
        raise Error(
            "attention_upstream_bad_shape: upstream RDNA"
            " attention serves BF16 head_dim in {64, 128,"
            " 256, 512}, got "
            + String(head_dim)
        )
    if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads != 0:
        raise Error(
            "attention_upstream_bad_shape: upstream"
            " attention needs positive head counts with"
            " q_heads a multiple of kv_heads, got q_heads="
            + String(q_heads)
            + " kv_heads="
            + String(kv_heads)
        )


def attention_upstream_check_store(cache_dtype: String) raises:
    """The route's store gate, named for the same
    pre-append position: the operands must come from
    the BF16 store. The refusal text is the combination
    law's own (config.paths upstream_attn_combo_error),
    so resolution, construction, and the step all name
    the same facts."""
    if cache_dtype != "bf16":
        raise Error(upstream_attn_combo_error(cache_dtype))


def attention_upstream_check_window(kind: LayerKind) raises:
    """The route's window gate, named for the pre-append
    position like its siblings (cycle-1 fix L3): the
    upstream route is compiled for one sliding window
    (the mask is a compile-time parameter upstream), so
    a sliding layer with any other window refuses
    before the batch lands, never after its rows are
    already in the cache."""
    if not kind.is_global and kind.window != UPSTREAM_ATTN_WINDOW:
        raise Error(
            "attention_upstream_window_unbuilt: the upstream"
            " route is compiled for sliding window "
            + String(UPSTREAM_ATTN_WINDOW)
            + " (the mask is a compile-time parameter"
            " upstream); this layer's window is "
            + String(kind.window)
        )


def attention_upstream_bf16_buf[Store: DeviceKvStore](
    mut rt: GpuRuntime,
    mut kv: Store,
    layer: Int,
    q_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    scratch_pooled: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """The upstream route's batch attention: Modular's
    compiled RDNA flash attention over the BF16
    store's visible rows, for the batch contract the
    standing route serves (model.gpu_layer_batch's
    _attention_batch_tiled_buf): q_buf holds `batch`
    post-RoPE f32 query rows at absolute positions
    start_position .. start_position + batch - 1 over
    q_heads heads; the return is batch x q_heads x
    head_dim f32 rows in the contract's layout.

    Guards mirror the standing route's, in its order
    and its names: the store must hold rows, the
    layout must be pre-wrap (the upstream operand is
    the visible prefix from position 0), and the
    batch's last element must be inside the stored
    span. The route's own gates (geometry, store,
    window) run inside the same pre-append discipline:
    the step calls the checks before appending, and
    this entry re-checks before reading, so no caller
    order can serve an illegal combination."""
    gpu_layer_check_attention_upstream(q_heads, kv_heads, head_dim)
    attention_upstream_check_store(kv.cache_dtype())
    var stored_total = kv.stored_len(layer)
    if stored_total <= 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention needs stored rows,"
            " got stored "
            + String(stored_total)
        )
    if kv.first_visible_position(layer) != 0:
        raise Error(
            "gpu_kv_window_wrapped: batch attention covers the"
            " pre-wrap layout only (first visible position must be"
            " 0); the CPU attention path is the fallback past the"
            " window"
        )
    if batch <= 0 or start_position < 0:
        raise Error("gpu_layer_bad_shape: batch attention batch " + String(batch) + " start_position " + String(start_position) + " is not a real span")
    var span = start_position + batch
    if span > stored_total:
        raise Error(
            "gpu_layer_bad_shape: batch attention span "
            + String(span)
            + " passes the stored span "
            + String(stored_total)
        )
    var kind = kv.layer_kind(layer)
    attention_upstream_check_window(kind)
    var row_q = q_heads * head_dim
    var q_elems = batch * row_q
    # Cycle-2 fix G121: scratch_pooled draws Q and O
    # from the runtime's grow-only BF16 arenas and
    # creates the widened output uninitialized (the
    # widen kernel writes every element); per_call
    # (the default) is the standing route exactly.
    var q_bf16 = (
        rt.upstream_q_bf16_scratch(q_elems)
        if scratch_pooled
        else rt.ctx.enqueue_create_buffer[DType.bfloat16](q_elems)
    )
    rt.ctx.enqueue_function[attn_upstream_narrow_kernel](
        q_buf,
        q_bf16,
        Int32(q_elems),
        grid_dim=(q_elems + UPSTREAM_ATTN_THREADS - 1) // UPSTREAM_ATTN_THREADS,
        block_dim=UPSTREAM_ATTN_THREADS,
    )
    var k_bf16 = kv.gather_visible_bf16(rt, layer, False)
    var v_bf16 = kv.gather_visible_bf16(rt, layer, True)
    var o_bf16 = (
        rt.upstream_o_bf16_scratch(q_elems)
        if scratch_pooled
        else rt.ctx.enqueue_create_buffer[DType.bfloat16](q_elems)
    )
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    if kind.is_global:
        flash_attention(
            TileTensor(
                o_bf16, row_major(1, batch, q_heads, head_dim)
            ).as_unsafe_any_origin(),
            TileTensor(
                q_bf16, row_major(1, batch, q_heads, head_dim)
            ).as_imm(),
            TileTensor(
                k_bf16, row_major(1, span, kv_heads, head_dim)
            ).as_imm(),
            TileTensor(
                v_bf16, row_major(1, span, kv_heads, head_dim)
            ).as_imm(),
            CausalMask(),
            scale,
            rt.ctx,
        )
    else:
        flash_attention(
            TileTensor(
                o_bf16, row_major(1, batch, q_heads, head_dim)
            ).as_unsafe_any_origin(),
            TileTensor(
                q_bf16, row_major(1, batch, q_heads, head_dim)
            ).as_imm(),
            TileTensor(
                k_bf16, row_major(1, span, kv_heads, head_dim)
            ).as_imm(),
            TileTensor(
                v_bf16, row_major(1, span, kv_heads, head_dim)
            ).as_imm(),
            SlidingWindowCausalMask[UPSTREAM_ATTN_WINDOW](),
            scale,
            rt.ctx,
        )
    var y_dev = (
        rt.ctx.enqueue_create_buffer[DType.float32](q_elems)
        if scratch_pooled
        else create_zero_f32(rt, q_elems)
    )
    rt.ctx.enqueue_function[attn_upstream_widen_kernel](
        o_bf16,
        y_dev,
        Int32(q_elems),
        grid_dim=(q_elems + UPSTREAM_ATTN_THREADS - 1) // UPSTREAM_ATTN_THREADS,
        block_dim=UPSTREAM_ATTN_THREADS,
    )
    _ = log_debug(
        "attention.upstream",
        "attention upstream route=attn_upstream_bf16 layer="
        + String(layer)
        + " batch="
        + String(batch)
        + " span="
        + String(span)
        + " mask="
        + ("causal" if kind.is_global else "sliding_window_2048")
        + " store=cache_bf16 scratch="
        + ("pooled" if scratch_pooled else "per_call"),
    )
    return y_dev^


def attention_upstream_bf16_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
) raises -> List[Float32]:
    """CPU twin of the upstream route's MATH CLASS (not
    a bit-mirror of upstream's kernel): the fixtures'
    referee for what the route computes, in the batch
    contract's terms - the same inputs and causal rule
    as attention.attention_batch_causal_cpu (element i,
    0-based, reads the first first_stored + i stored
    rows; first_stored is element 0's stored count).

    The class, operation by operation: Q, K, and V are
    rounded to BF16 on entry (the route's narrowing and
    the store's stored form); each score is an f32 dot
    of BF16 operands (exact products, f32 accumulation
    - upstream accumulates in f32); the softmax runs in
    f32 and each probability is rounded to BF16 (the
    value product's operand precision upstream); the
    output accumulates in f32 over BF16 values and is
    rounded to BF16 on exit (upstream's output store),
    then widened exactly. Everything else - the causal
    rule, the 1/sqrt(head_dim) scale, the head grouping
    - is the reference's own. The drift between this
    twin and the f32 reference twin over the same
    fixture IS the route's expected drift class; the
    combination's test measures it and freezes the
    bound, and the card stage re-measures it against
    the real kernel."""
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise Error(
            "gpu_layer_bad_shape: upstream attention twin needs"
            " positive head counts and head_dim, got q_heads "
            + String(num_q_heads)
            + " kv_heads "
            + String(num_kv_heads)
            + " head_dim "
            + String(head_dim)
        )
    if num_q_heads % num_kv_heads != 0:
        raise Error(
            "gpu_layer_bad_shape: q_heads "
            + String(num_q_heads)
            + " is not a multiple of kv_heads "
            + String(num_kv_heads)
        )
    if first_stored < 1:
        raise Error(
            "gpu_layer_bad_shape: batch attention first_stored must"
            " be >= 1 (element 0 attends to its own row), got "
            + String(first_stored)
        )
    var row_q = num_q_heads * head_dim
    var row_kv = num_kv_heads * head_dim
    if len(q_rows) == 0 or len(q_rows) % row_q != 0:
        raise Error(
            "gpu_layer_bad_shape: q rows length "
            + String(len(q_rows))
            + " is not a positive multiple of q_heads*head_dim "
            + String(row_q)
        )
    var batch = len(q_rows) // row_q
    var total_stored = first_stored + batch - 1
    if len(keys) != total_stored * row_kv or len(values) != len(keys):
        raise Error(
            "gpu_layer_bad_shape: batch attention stores must hold"
            " first_stored + batch - 1 = "
            + String(total_stored)
            + " rows of "
            + String(row_kv)
            + ", got keys "
            + String(len(keys))
            + " values "
            + String(len(values))
        )
    var group = num_q_heads // num_kv_heads
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    # The operands, rounded once: rounding is a pure
    # function of the value, so rounding on entry (the
    # store's write, the route's narrowing) and rounding
    # at each use are the same numbers.
    var qr = List[Float32](capacity=len(q_rows))
    qr.resize(len(q_rows), Float32(0.0))
    for i in range(len(q_rows)):
        qr[i] = bf16_round(q_rows[i])
    var kr = List[Float32](capacity=len(keys))
    kr.resize(len(keys), Float32(0.0))
    for i in range(len(keys)):
        kr[i] = bf16_round(keys[i])
    var vr = List[Float32](capacity=len(values))
    vr.resize(len(values), Float32(0.0))
    for i in range(len(values)):
        vr[i] = bf16_round(values[i])
    var out = List[Float32](capacity=len(q_rows))
    out.resize(len(q_rows), Float32(0.0))
    for i in range(batch):
        var stored_i = first_stored + i
        for h in range(num_q_heads):
            var kvh = h // group
            var q_off = i * row_q + h * head_dim
            # Pass 1: the row max over f32 scores of
            # BF16 operands.
            var row_max = Float32(0.0)
            var have = False
            for j in range(stored_i):
                var k_off = j * row_kv + kvh * head_dim
                var dot = Float32(0.0)
                for d in range(head_dim):
                    dot += qr[q_off + d] * kr[k_off + d]
                var score = dot * scale
                if not have or score > row_max:
                    row_max = score
                    have = True
            # Pass 2: BF16 probabilities over BF16
            # values, f32 accumulation, BF16 output.
            var denom = Float32(0.0)
            var probs = List[Float32](capacity=stored_i)
            probs.resize(stored_i, Float32(0.0))
            for j in range(stored_i):
                var k_off = j * row_kv + kvh * head_dim
                var dot = Float32(0.0)
                for d in range(head_dim):
                    dot += qr[q_off + d] * kr[k_off + d]
                var p = bf16_round(exp(dot * scale - row_max))
                probs[j] = p
                denom += p
            var inv = Float32(1.0) / denom
            for d in range(head_dim):
                var acc = Float32(0.0)
                for j in range(stored_i):
                    var v_off = j * row_kv + kvh * head_dim
                    acc += probs[j] * vr[v_off + d]
                out[q_off + d] = bf16_round(acc * inv)
    return out^
