# test_batch_invariance.mojo - the batch-invariance proof
# harness (Astral Inference Server pattern, recorded as a
# test-bench requirement in bench/mojo-engine-wave-f1b-
# 2026-11-29.md item (d)): a teacher-forced solo-vs-batched
# comparison over the engine's BATCH (prefill) path, batch
# sizes n = 1..64, per-position logits.
#
# Construction: the batch forward is composed here from the
# batch path's own CPU twins, statement for statement with
# gpu_layer_step_batch_cfg / GpuGlimmerModel.prefill_batch
# (embed + plain norm, GEMM-twin projections, per-head
# norms, RoPE driven by gpu.context.rope_span_position -
# the Wave P1 private-span content definition - flat
# rotated-K stores appended in order, attention_batch_
# causal_cpu, gate, post norms, SwiGLU FFN), over a tiny
# synthetic two-layer Glimmer fixture (layer 0 sliding,
# layer 1 global) built through GlimmerModel's own load
# path. The solo arm is GlimmerModel.step + logits, the
# engine's single-sequence path. The device launches
# themselves are the card window's proof (the Wave E server
# proofs cover the resident batch step on device); what
# runs here is the host-side contract those launches are
# measured against.
#
# Verdict shape (measured, bench/mojo-engine-wave-batch-
# invariance-2026-11-30.md): with the batch path's own
# split-KV attention twin in place, the max logit diff is
# bounded by LOGIT_BOUND (measured worst 2.38e-07, one to
# two Float32 ulps at this logit scale). With ONLY the
# attention call swapped for the solo path's Float64 core
# (attention_cpu_rotated_cache, raw Q against the same
# rotated-K store), the diff is EXACTLY 0.0 at every batch
# size and in back-to-back batches - the isolation proof
# that the split-KV Float32 partial merge is the sole
# divergence source and every other batch component
# (projections, norms, RoPE span content, KV append order,
# gate, FFN, final logits) is bit-identical to solo.
#
# The gate's named exceptions - the only divergences a
# promoted route may carry, each measured on host and
# device, each granted by name, all under the one bound
# LOGIT_BOUND (1e-6):
#   1. The split-KV Float32 partial merge (this file's
#      split arm): measured worst 2.38e-07.
#   2. The Beat-It Wave 12 split-dot attention route's
#      summation regrouping (the team-dot split of the
#      score dot and the strided lane-partial folds in
#      the GQA-grouped partials): granted by David on
#      2026-12-02, after its measurement package priced
#      the drift and the speed (bench/mojo-engine-beat-
#      it-attn12-2026-12-01.md). Its gate arm is tests/
#      test_batch_invariance_splitdot.mojo, asserted
#      under this same bound: host logit worst 2.38e-07
#      at batch 13/27 on this fixture's mirror, merged
#      drift worst 3.58e-07 at production geometry on
#      host, device worst 5.96e-07 on the production-
#      geometry fixture, partial MAX exact at every
#      measured depth, argmax and generated tokens
#      unchanged on every measured arm.
# Any third divergence source fails this gate by name;
# the exception list is closed, not a general tolerance.
#
# Diag seam: phase `batch_invariance`; every test emits
# its measured worst diff through the seam, and every
# assertion failure names the batch size, the position,
# and the max diff.

from std.testing import TestSuite, assert_true

from attention.attention import (
    attention_cpu_rotated_cache,
    attention_split_cpu,
    attn_split_count,
    ROPE_NONE,
)
from diag import log_debug
from gpu.context import rope_span_position
from kernels.gemm.gemm import (
    f32_gemm_cpu,
    q4k_gemm_cpu,
    q5k_gemm_cpu,
    q6k_gemm_cpu,
)
from model.gpu_layer import DT_F32, DT_Q4_K, DT_Q5_K, DT_Q6_K, attn_gate_cpu
from model.gpu_layer_batch import (
    attention_batch_causal_cpu,
    batch_attention_stored,
    batch_row_place,
    batch_row_slice,
)
from model.model import GlimmerModel, POST_NORM_EPS
from ops.residual import residual_add_cpu
from ops.rms_norm import rms_norm_cpu, rms_norm_plain_cpu
from ops.rope import rope_cpu
from ops.swiglu import swiglu_cpu

comptime H = 32
comptime FF = 64
comptime QH = 4
comptime KVH = 2
comptime HD = 8
comptime VOCAB = 16
comptime LAYERS = 2
comptime WINDOW = 128
comptime CTX = 256
comptime EPS = Float32(1.0e-5)
comptime FIXTURE = "/tmp/batch_invariance_fixture.gguf"
comptime ATTN_TILE = 32
comptime ATTN_MAX_SPLITS = 8
comptime ATTN_SPAN = 512
# The asserted bound on the split-attention arm: measured
# worst 2.38e-07 over n = 1..64 and both back-to-back
# shapes on this fixture (see the wave note), so the bound
# carries about 4x headroom over measurement while staying
# ten times tighter than the card's D2 bar class.
comptime LOGIT_BOUND = Float64(1.0e-6)


# ---- fixture builder (pattern: tests/test_model_layer) ---


def _w(seed: Int, i: Int) -> Float32:
    var v = (seed * 7919 + i * 104729 + 13) % 997
    return Float32(v) / Float32(997.0) * Float32(0.7) - Float32(0.35)


def _norm_w(i: Int) -> Float32:
    return Float32(0.9) + Float32(i % 7) * Float32(0.03)


def _fill(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):
        out.append(_w(seed, i))
    return out^


def _norm_fill(n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(_norm_w(i))
    return out^


def _put_u32(mut b: List[UInt8], v: Int):
    for s in range(4):
        b.append(UInt8((v >> (8 * s)) & 0xFF))


def _put_u64(mut b: List[UInt8], v: Int):
    for s in range(8):
        b.append(UInt8((v >> (8 * s)) & 0xFF))


def _put_f32(mut b: List[UInt8], v: Float32):
    var bits = v.to_bits()
    for s in range(4):
        b.append(UInt8((Int(bits) >> (8 * s)) & 0xFF))


def _put_str(mut b: List[UInt8], s: String):
    _put_u64(b, s.byte_length())
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        b.append(bytes[i])


def _meta_u32(mut b: List[UInt8], key: String, v: Int):
    _put_str(b, key)
    _put_u32(b, 4)
    _put_u32(b, v)


def _meta_f32(mut b: List[UInt8], key: String, v: Float32):
    _put_str(b, key)
    _put_u32(b, 6)
    _put_f32(b, v)


def _meta_str(mut b: List[UInt8], key: String, v: String):
    _put_str(b, key)
    _put_u32(b, 8)
    _put_str(b, v)


def _meta_bool_array(mut b: List[UInt8], key: String, vals: List[Bool]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 7)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        b.append(UInt8(1) if vals[i] else UInt8(0))


def _meta_str_array(mut b: List[UInt8], key: String, vals: List[String]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 8)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        _put_str(b, vals[i])


struct _TensorSpec(Copyable, Movable):
    var name: String
    var dims: List[Int]
    var values: List[Float32]

    def __init__(
        out self, name: String, var dims: List[Int], var values: List[Float32]
    ):
        self.name = name
        self.dims = dims^
        self.values = values^


def _layer_tensors(layer: Int, seed0: Int) -> List[_TensorSpec]:
    var specs = List[_TensorSpec]()
    var p = "blk." + String(layer) + "."
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((H, 1))
    shapes.append((QH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((HD, 1))
    shapes.append((HD, 1))
    shapes.append((H, QH * HD))
    shapes.append((QH * HD, H))
    shapes.append((H, 1))
    shapes.append((H, 1))
    shapes.append((FF, H))
    shapes.append((FF, H))
    shapes.append((H, FF))
    shapes.append((H, 1))
    var suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "attn_gate.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "post_ffw_norm.weight",
    ]
    var norm_idx = [0, 4, 5, 8, 9, 13]
    for i in range(len(suffixes)):
        var rows = shapes[i][0]
        var cols = shapes[i][1]
        var vals: List[Float32]
        var is_norm = False
        for j in range(len(norm_idx)):
            if norm_idx[j] == i:
                is_norm = True
        if is_norm:
            vals = _norm_fill(rows * cols)
        else:
            vals = _fill(rows, cols, seed0 + i * 31)
        var dims = List[Int]()
        dims.append(cols)
        if rows != 1:
            dims.append(rows)
        specs.append(_TensorSpec(p + suffixes[i], dims^, vals^))
    return specs^


def build_fixture(path: String) raises:
    """Two-layer synthetic GGUF: layer 0 sliding (window
    128), layer 1 global, pattern array in the file."""
    var specs = List[_TensorSpec]()
    var embd_dims = List[Int]()
    embd_dims.append(H)
    embd_dims.append(VOCAB)
    specs.append(
        _TensorSpec("token_embd.weight", embd_dims^, _fill(VOCAB, H, 5))
    )
    var on_dims = List[Int]()
    on_dims.append(H)
    specs.append(_TensorSpec("output_norm.weight", on_dims^, _norm_fill(H)))
    var out_dims = List[Int]()
    out_dims.append(H)
    out_dims.append(VOCAB)
    specs.append(_TensorSpec("output.weight", out_dims^, _fill(VOCAB, H, 9)))
    for layer in range(LAYERS):
        var ls = _layer_tensors(layer, 100 + layer * 1000)
        for i in range(len(ls)):
            specs.append(ls[i].copy())

    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "muse-glimmer")
    count += 1
    _meta_str(meta, "general.name", "tiny-batch-invariance")
    count += 1
    _meta_u32(meta, "muse-glimmer.block_count", LAYERS)
    count += 1
    _meta_u32(meta, "muse-glimmer.context_length", CTX)
    count += 1
    _meta_u32(meta, "muse-glimmer.embedding_length", H)
    count += 1
    _meta_u32(meta, "muse-glimmer.feed_forward_length", FF)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.head_count", QH)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.head_count_kv", KVH)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.key_length", HD)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.value_length", HD)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.sliding_window", WINDOW)
    count += 1
    _meta_f32(meta, "muse-glimmer.attention.layer_norm_rms_epsilon", EPS)
    count += 1
    _meta_f32(meta, "muse-glimmer.rope.freq_base", Float32(500000.0))
    count += 1
    _meta_f32(meta, "muse-glimmer.final_logit_softcapping", Float32(20.0))
    count += 1
    _meta_f32(meta, "muse-glimmer.logit_scale", Float32(0.1961161345243454))
    count += 1
    var pat = List[Bool]()
    pat.append(True)
    pat.append(False)
    _meta_bool_array(
        meta, "muse-glimmer.attention.sliding_window_pattern", pat
    )
    count += 1
    var toks = List[String]()
    for i in range(VOCAB):
        toks.append("t" + String(i))
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.eos_token_id", 15)
    count += 1

    var offsets = List[Int]()
    var cur = 0
    for i in range(len(specs)):
        offsets.append(cur)
        cur += len(specs[i].values) * 4
        while cur % 32 != 0:
            cur += 1
    var hdr = List[UInt8]()
    _put_u32(hdr, 0x46554747)
    _put_u32(hdr, 3)
    _put_u64(hdr, len(specs))
    _put_u64(hdr, count)
    for i in range(len(meta)):
        hdr.append(meta[i])
    for i in range(len(specs)):
        _put_str(hdr, specs[i].name)
        _put_u32(hdr, len(specs[i].dims))
        for d in range(len(specs[i].dims)):
            _put_u64(hdr, specs[i].dims[d])
        _put_u32(hdr, 0)
        _put_u64(hdr, offsets[i])
    while len(hdr) % 32 != 0:
        hdr.append(UInt8(0))
    var data_start = len(hdr)
    var out = List[UInt8]()
    for i in range(len(hdr)):
        out.append(hdr[i])
    for i in range(len(specs)):
        while len(out) - data_start < offsets[i]:
            out.append(UInt8(0))
        for j in range(len(specs[i].values)):
            _put_f32(out, specs[i].values[j])
    var f = open(path, "w")
    f.write_bytes(out)
    f.close()


# ---- composed batch forward (twins of the batch path) ----


def _proj_batch(
    model: GlimmerModel, layer: Int, suffix: Int, x: List[Float32], batch: Int
) raises -> List[Float32]:
    """One batched projection through the GEMM CPU twins,
    the batch path's parity reference (each twin runs the
    GEMV twin per batch row by construction)."""
    var slot = model.slot(layer, suffix)
    if slot.type_id == DT_F32:
        return f32_gemm_cpu(slot.values, x, batch, slot.rows, slot.cols)
    if slot.type_id == DT_Q4_K:
        return q4k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
    if slot.type_id == DT_Q6_K:
        return q6k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
    if slot.type_id == DT_Q5_K:
        return q5k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
    raise Error(
        "batch_invariance_unsupported_dtype: slot "
        + slot.name
        + " type "
        + String(slot.type_id)
        + " has no GEMM twin in the harness"
    )


def _norm_rows(
    x: List[Float32], width: Int, weight: List[Float32], eps: Float32
) raises -> List[Float32]:
    var out = List[Float32](capacity=len(x))
    out.resize(len(x), Float32(0.0))
    var rows = len(x) // width
    for r in range(rows):
        var row = batch_row_slice(x, r, width)
        var n = rms_norm_cpu(row, weight, eps)
        batch_row_place(out, r, width, n)
    return out^


def _head_norm_rows(
    model: GlimmerModel,
    x: List[Float32],
    layer: Int,
    suffix: Int,
) raises -> List[Float32]:
    var cfg = model.cfg.copy()
    var w = model.slot(layer, suffix).values.copy()
    return _norm_rows(x, cfg.head_dim, w, cfg.rms_eps)


def _span_positions(start: Int, batch: Int, per: Int) -> List[Int]:
    """The positions a batch rope call carries, from the
    ONE content definition (gpu.context.rope_span_position,
    Wave P1): vector v of the flat [batch][per] block sits
    at start + v // per."""
    var out = List[Int](capacity=batch * per)
    for v in range(batch * per):
        out.append(rope_span_position(start, v, per))
    return out^


def batch_layer(
    model: GlimmerModel,
    mut keys_store: List[Float32],
    mut values_store: List[Float32],
    x: List[Float32],
    batch: Int,
    layer: Int,
    start: Int,
    use_core_attn: Bool,
) raises -> List[Float32]:
    """The batch layer step, gpu_layer_step_batch_cfg
    composed from its CPU twins, statement for statement
    per element.
    keys_store / values_store are this layer's flat
    rotated-K / V stores, appended in place. use_core_attn
    swaps ONLY the attention call for the solo path's
    Float64 core (the isolation arm)."""
    var cfg = model.cfg.copy()
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    var kv_w = cfg.kv_heads * cfg.head_dim
    var q_w = cfg.q_heads * cfg.head_dim
    var residual = x.copy()
    var h = _norm_rows(
        residual, cfg.hidden, model.slot(layer, 0).values, cfg.rms_eps
    )
    var q = _proj_batch(model, layer, 1, h, batch)
    var k = _proj_batch(model, layer, 2, h, batch)
    var v = _proj_batch(model, layer, 3, h, batch)
    q = _head_norm_rows(model, q, layer, 4)
    k = _head_norm_rows(model, k, layer, 5)
    var q_raw = q.copy()
    var k_rot = k.copy()
    var q_rot = q.copy()
    if sliding:
        k_rot = rope_cpu(
            k,
            _span_positions(start, batch, cfg.kv_heads),
            cfg.head_dim,
            cfg.rope_base_swa,
        )
        q_rot = rope_cpu(
            q,
            _span_positions(start, batch, cfg.q_heads),
            cfg.head_dim,
            cfg.rope_base_swa,
        )
    for j in range(len(k_rot)):
        keys_store.append(k_rot[j])
    for j in range(len(v)):
        values_store.append(v[j])
    var stored_total = len(keys_store) // kv_w
    var attn: List[Float32]
    if use_core_attn:
        var base = cfg.rope_base_swa if sliding else ROPE_NONE
        attn = List[Float32](capacity=batch * q_w)
        attn.resize(batch * q_w, Float32(0.0))
        for i in range(batch):
            var q_row = batch_row_slice(q_raw, i, q_w)
            var row = attention_cpu_rotated_cache(
                q_row,
                keys_store,
                values_store,
                0,
                stored_total,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                start + i,
                base,
            )
            batch_row_place(attn, i, q_w, row)
    else:
        var stored_max = batch_attention_stored(start, batch - 1)
        var splits = attn_split_count(stored_max, ATTN_SPAN, ATTN_MAX_SPLITS)
        attn = attention_batch_causal_cpu(
            q_rot,
            keys_store,
            values_store,
            start + 1,
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            splits,
            ATTN_TILE,
        )
    var gate = _proj_batch(model, layer, 7, h, batch)
    var gated = attn_gate_cpu(attn, gate)
    var out = _proj_batch(model, layer, 6, gated, batch)
    out = _norm_rows(out, cfg.hidden, model.slot(layer, 8).values, POST_NORM_EPS)
    var residual2 = residual_add_cpu(residual, out)
    var h2 = _norm_rows(
        residual2, cfg.hidden, model.slot(layer, 9).values, cfg.rms_eps
    )
    var gate_ffn = _proj_batch(model, layer, 10, h2, batch)
    var up_ffn = _proj_batch(model, layer, 11, h2, batch)
    var act = swiglu_cpu(gate_ffn, up_ffn)
    var ffn = _proj_batch(model, layer, 12, act, batch)
    ffn = _norm_rows(ffn, cfg.hidden, model.slot(layer, 13).values, POST_NORM_EPS)
    return residual_add_cpu(residual2, ffn)


def batch_forward(
    model: GlimmerModel,
    mut all_keys: List[List[Float32]],
    mut all_values: List[List[Float32]],
    tokens: List[Int],
    start: Int,
    use_core_attn: Bool,
) raises -> List[Float32]:
    """The prefill_batch shape composed from twins: embed
    + plain norm, one batch layer step per layer, logits
    per row.
    Returns flat [batch][vocab] logits. The stores carry
    across calls, so back-to-back batches continue one
    sequence."""
    var cfg = model.cfg.copy()
    var batch = len(tokens)
    var x = List[Float32](capacity=batch * cfg.hidden)
    x.resize(batch * cfg.hidden, Float32(0.0))
    for i in range(batch):
        var row = model.embed_token(tokens[i])
        row = rms_norm_plain_cpu(row, cfg.rms_eps)
        batch_row_place(x, i, cfg.hidden, row)
    for layer in range(cfg.layers):
        var ks = all_keys[layer].copy()
        var vs = all_values[layer].copy()
        x = batch_layer(model, ks, vs, x, batch, layer, start, use_core_attn)
        all_keys[layer] = ks^
        all_values[layer] = vs^
    var logits = List[Float32](capacity=batch * cfg.vocab)
    for i in range(batch):
        var row = batch_row_slice(x, i, cfg.hidden)
        var lg = model.logits(row)
        for j in range(len(lg)):
            logits.append(lg[j])
    return logits^


def make_stores() -> Tuple[List[List[Float32]], List[List[Float32]]]:
    var ks = List[List[Float32]]()
    var vs = List[List[Float32]]()
    for _ in range(LAYERS):
        ks.append(List[Float32]())
        vs.append(List[Float32]())
    return (ks^, vs^)


def make_tokens(n: Int, seed: UInt32) -> List[Int]:
    var out = List[Int](capacity=n)
    var state = seed
    for _ in range(n):
        state = state * 1664525 + 1013904223
        out.append(Int((state >> 16) & 0xFF) % VOCAB)
    return out^


def max_diff(
    a: List[Float32], b: List[Float32], width: Int
) -> Tuple[Float64, Int]:
    """(worst absolute diff, flat position of the worst)."""
    var worst = Float64(0.0)
    var worst_pos = -1
    for i in range(len(a)):
        var d = Float64(a[i]) - Float64(b[i])
        if d < 0:
            d = -d
        if d > worst:
            worst = d
            worst_pos = i // width
    return (worst, worst_pos)


def _lcg_list(n: Int, seed: UInt32, scale: Float32) -> List[Float32]:
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    var state = seed
    for i in range(n):
        state = state * 1664525 + 1013904223
        out[i] = (
            Float32(Int((state >> 16) & 0xFF) - 128) / Float32(128.0)
        ) * scale
    return out^


def _rotate_rows(
    x: List[Float32], width: Int, per: Int, start: Int, base: Float32
) raises -> List[Float32]:
    """Rotate every row of a flat store by its own absolute
    position (row r sits at start + r), per-row rope_cpu -
    the solo path's rotation applied row by row."""
    var rows = len(x) // width
    var out = List[Float32](capacity=len(x))
    out.resize(len(x), Float32(0.0))
    for r in range(rows):
        var row = batch_row_slice(x, r, width)
        var pos = List[Int]()
        for _ in range(per):
            pos.append(start + r)
        var rot = rope_cpu(row, pos, HD, base)
        batch_row_place(out, r, width, rot)
    return out^


def solo_logits(tokens: List[Int]) raises -> List[Float32]:
    """The reference arm: GlimmerModel.step + logits per
    position on a fresh model, positions 0..len-1."""
    var model = GlimmerModel.open(FIXTURE)
    var out = List[Float32](capacity=len(tokens) * VOCAB)
    for i in range(len(tokens)):
        var hidden = model.step(tokens[i], i)
        var lg = model.logits(hidden)
        for j in range(len(lg)):
            out.append(lg[j])
    return out^


def _batch_logits(
    tokens: List[Int], start: Int, use_core_attn: Bool
) raises -> List[Float32]:
    var model = GlimmerModel.open(FIXTURE)
    var stores = make_stores()
    var ks = stores[0].copy()
    var vs = stores[1].copy()
    return batch_forward(model, ks, vs, tokens, start, use_core_attn)


# ---- the proof set ---------------------------------------


def test_batch_invariance_core_arm_exact_sweep() raises:
    """Isolation arm: batch composition with the solo
    Float64 attention core must reproduce solo logits
    EXACTLY (max diff 0.0) at every batch size 1..64.
    Any nonzero here indicts a non-attention batch
    component by name."""
    build_fixture(FIXTURE)
    var worst_all = Float64(0.0)
    for n in range(1, 65):
        var tokens = make_tokens(n, UInt32(777))
        var solo = solo_logits(tokens)
        var got = _batch_logits(tokens, 0, True)
        var d = max_diff(got, solo, VOCAB)
        if d[0] > worst_all:
            worst_all = d[0]
        assert_true(
            d[0] == 0.0,
            "batch_invariance core arm diverged: batch="
            + String(n)
            + " position="
            + String(d[1])
            + " maxdiff="
            + String(d[0]),
        )
    _ = log_debug(
        "batch_invariance",
        "core arm sweep n=1..64 worst maxdiff=" + String(worst_all),
    )


def test_batch_invariance_split_arm_bounded_sweep() raises:
    """The batch path as built (split-KV attention twin):
    max logit diff against solo bounded by LOGIT_BOUND at
    every batch size 1..64, and exactly 0.0 at n = 1."""
    build_fixture(FIXTURE)
    var worst_all = Float64(0.0)
    var worst_n = -1
    for n in range(1, 65):
        var tokens = make_tokens(n, UInt32(777))
        var solo = solo_logits(tokens)
        var got = _batch_logits(tokens, 0, False)
        var d = max_diff(got, solo, VOCAB)
        if d[0] > worst_all:
            worst_all = d[0]
            worst_n = n
        if n == 1:
            assert_true(
                d[0] == 0.0,
                "batch_invariance split arm at n=1 must be exact: maxdiff="
                + String(d[0]),
            )
        assert_true(
            d[0] <= LOGIT_BOUND,
            "batch_invariance split arm over bound: batch="
            + String(n)
            + " position="
            + String(d[1])
            + " maxdiff="
            + String(d[0])
            + " bound="
            + String(LOGIT_BOUND),
        )
    _ = log_debug(
        "batch_invariance",
        "split arm sweep n=1..64 worst maxdiff="
        + String(worst_all)
        + " at batch="
        + String(worst_n),
    )


def test_batch_invariance_back_to_back_batches() raises:
    """The pre-fix failure shape, post-P1: two batches
    back to back on one store (20 then 44, and 63 then 1;
    total 64 positions), the second batch's K and Q rope
    calls carrying different span keys at a nonzero start.
    Core arm exact, split arm bounded, on the second
    batch's logits against the solo continuation."""
    build_fixture(FIXTURE)
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((20, 44))
    shapes.append((63, 1))
    for s in range(len(shapes)):
        var m = shapes[s][0]
        var n = shapes[s][1]
        var tokens = make_tokens(m + n, UInt32(31337))
        var solo = solo_logits(tokens)
        var solo_tail = List[Float32]()
        for i in range(m * VOCAB, len(solo)):
            solo_tail.append(solo[i])
        var first = List[Int]()
        var second = List[Int]()
        for i in range(m):
            first.append(tokens[i])
        for i in range(m, m + n):
            second.append(tokens[i])
        for arm in range(2):
            var use_core = arm == 0
            var model = GlimmerModel.open(FIXTURE)
            var stores = make_stores()
            var ks = stores[0].copy()
            var vs = stores[1].copy()
            _ = batch_forward(model, ks, vs, first, 0, use_core)
            var got2 = batch_forward(model, ks, vs, second, m, use_core)
            var d = max_diff(got2, solo_tail, VOCAB)
            var arm_name = String("split")
            if use_core:
                arm_name = String("core")
            _ = log_debug(
                "batch_invariance",
                "back-to-back "
                + String(m)
                + "+"
                + String(n)
                + " arm="
                + arm_name
                + " second-batch maxdiff="
                + String(d[0]),
            )
            if use_core:
                assert_true(
                    d[0] == 0.0,
                    "batch_invariance back-to-back core arm diverged: shape="
                    + String(m)
                    + "+"
                    + String(n)
                    + " position="
                    + String(d[1])
                    + " maxdiff="
                    + String(d[0]),
                )
            else:
                assert_true(
                    d[0] <= LOGIT_BOUND,
                    "batch_invariance back-to-back split arm over bound:"
                    " shape="
                    + String(m)
                    + "+"
                    + String(n)
                    + " position="
                    + String(d[1])
                    + " maxdiff="
                    + String(d[0]),
                )


def test_batch_invariance_rope_span_positions() raises:
    """The post-P1 span content drives rotations identical
    to per-row explicit positions: flat rope over the
    span positions (rope_span_position) vs rope per row
    with that row's own position, for the K span
    (per = kv_heads) and the Q span (per = q_heads), at
    starts 5 and 63. Exactly 0.0: the span names each
    vector's own position, so the batch rope rotates every
    row exactly as the solo path does."""
    var base = Float32(500000.0)
    var batch = 9
    var starts = List[Int]()
    starts.append(5)
    starts.append(63)
    var pers = List[Int]()
    pers.append(KVH)
    pers.append(QH)
    for si in range(len(starts)):
        var start = starts[si]
        for pi in range(len(pers)):
            var per = pers[pi]
            var width = per * HD
            var x = List[Float32](capacity=batch * width)
            var state = UInt32(99 + start + per)
            for _ in range(batch * width):
                state = state * 1664525 + 1013904223
                x.append(
                    Float32(Int((state >> 16) & 0xFF) - 128) / Float32(64.0)
                )
            var flat = rope_cpu(x, _span_positions(start, batch, per), HD, base)
            var rows = List[Float32](capacity=len(x))
            rows.resize(len(x), Float32(0.0))
            for i in range(batch):
                var row = batch_row_slice(x, i, width)
                var pos = List[Int]()
                for _ in range(per):
                    pos.append(start + i)
                var r = rope_cpu(row, pos, HD, base)
                batch_row_place(rows, i, width, r)
            var d = max_diff(flat, rows, width)
            assert_true(
                d[0] == 0.0,
                "batch_invariance rope span diverged: start="
                + String(start)
                + " per="
                + String(per)
                + " position="
                + String(d[1])
                + " maxdiff="
                + String(d[0]),
            )
    _ = log_debug(
        "batch_invariance", "rope span content exact at starts 5 and 63"
    )


def test_batch_invariance_attention_source_isolation() raises:
    """The named source, isolated at the attention seam:
    the batch attention twin equals the per-row split twin
    EXACTLY (the batch wrapper adds no error), and differs
    from the solo Float64 core only by the split-KV
    Float32 reduction (bounded, measured 2.98e-08 on this
    construction). Rotated stores, sliding-layer shape:
    two pre-existing rows, batch of 8."""
    comptime FIRST = 3
    comptime BATCH = 8
    comptime SPLITS = 2
    comptime TILE = 8
    var q_w = QH * HD
    var kv_w = KVH * HD
    var total = FIRST + BATCH - 1
    var base = Float32(500000.0)
    var q_raw = _lcg_list(BATCH * q_w, UInt32(11), Float32(0.5))
    var k_raw = _lcg_list(total * kv_w, UInt32(23), Float32(0.5))
    var vals = _lcg_list(total * kv_w, UInt32(37), Float32(0.5))
    var k_rot = _rotate_rows(k_raw, kv_w, KVH, 0, base)
    var q_rot = _rotate_rows(q_raw, q_w, QH, FIRST - 1, base)
    var got = attention_batch_causal_cpu(
        q_rot, k_rot, vals, FIRST, QH, KVH, HD, SPLITS, TILE
    )
    var worst_split = Float64(0.0)
    var worst_core = Float64(0.0)
    var worst_core_pos = -1
    for i in range(BATCH):
        var stored = batch_attention_stored(FIRST - 1, i)
        var k_sub = batch_row_slice(k_rot, 0, stored * kv_w)
        var v_sub = batch_row_slice(vals, 0, stored * kv_w)
        var got_row = batch_row_slice(got, i, q_w)
        var ref_split = attention_split_cpu(
            batch_row_slice(q_rot, i, q_w),
            k_sub,
            v_sub,
            stored,
            QH,
            KVH,
            HD,
            SPLITS,
            TILE,
        )
        var d1 = max_diff(got_row, ref_split, q_w)
        if d1[0] > worst_split:
            worst_split = d1[0]
        var ref_core = attention_cpu_rotated_cache(
            batch_row_slice(q_raw, i, q_w),
            k_sub,
            v_sub,
            0,
            stored,
            QH,
            KVH,
            HD,
            FIRST - 1 + i,
            base,
        )
        var d2 = max_diff(got_row, ref_core, q_w)
        if d2[0] > worst_core:
            worst_core = d2[0]
            worst_core_pos = i
    assert_true(
        worst_split == 0.0,
        "batch_invariance attention wrapper diverged from split twin:"
        " maxdiff=" + String(worst_split),
    )
    assert_true(
        worst_core <= LOGIT_BOUND,
        "batch_invariance attention reduction over bound: position="
        + String(worst_core_pos)
        + " maxdiff="
        + String(worst_core),
    )
    _ = log_debug(
        "batch_invariance",
        "attention isolation: twin vs split="
        + String(worst_split)
        + " twin vs core="
        + String(worst_core),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
