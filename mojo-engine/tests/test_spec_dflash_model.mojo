# test_spec_dflash_model.mojo - Wave PL-SPEC: the DFlash
# draft model CPU path vs an independent Float64 reference.
#
# The tiny draft is built through DflashModel's OWN path (a
# synthetic GGUF written by this file's builder, parsed by
# the engine loader, config from its metadata). The
# reference is computed here in Float64 with naive loops
# from the same raw weight values; it shares no code with
# src/spec. It implements BOTH passes (inject into a
# reference cache, then the noise-block forward reading it),
# so the parity claim covers the conditioning path, the
# NEOX rope, the non-causal block attention, and the
# sliding-window mask - not just a bare forward.
#
# Tiny shape: hidden 32, ffn 64, q_heads 4, kv_heads 2,
# key/value length 8, layers 2, block_size 4, target layers
# [0, 1] with target_hidden 16 (conditioning width 32),
# vocab 16, mask 15, window 4, pattern [true, false].
# Bar for this suite: max rel <= 2e-4 against the Float64
# reference, with the max printed in the failure message.
# (The kernel family bar is 1e-4; this suite asserts 2e-4.)

from std.testing import TestSuite, assert_true, assert_equal
from std.math import exp, sqrt, cos, sin, pow

from gguf.loader import parse_gguf
from model.model import TensorSlot, DT_Q4_K
from spec.dflash_config import load_dflash_config
from spec.dflash_model import DflashModel, load_draft_slot, _embed_row
from spec.dflash_cache import DflashCache

comptime H = 32
comptime FF = 64
comptime QH = 4
comptime KVH = 2
comptime HD = 8
comptime VOCAB = 16
comptime TH = 16
comptime EPS = Float32(1.0e-5)
comptime BASE = Float32(10000.0)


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


# ---------------------------------------------------------------
# Synthetic GGUF builder (little-endian, GGUF v3, align 32).
# ---------------------------------------------------------------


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


def _meta_u32_array(mut b: List[UInt8], key: String, vals: List[Int]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 4)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        _put_u32(b, vals[i])


def _meta_str_array(mut b: List[UInt8], key: String, vals: List[String]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 8)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        _put_str(b, vals[i])


struct _TSpec(Copyable, Movable):
    var name: String
    var dims: List[Int]
    var values: List[Float32]

    def __init__(
        out self, name: String, var dims: List[Int], var values: List[Float32]
    ):
        self.name = name
        self.dims = dims^
        self.values = values^


def _spec2(name: String, rows: Int, cols: Int, seed: Int) -> _TSpec:
    var dims = List[Int]()
    dims.append(cols)
    if rows != 1:
        dims.append(rows)
    return _TSpec(name, dims^, _fill(rows, cols, seed))


def _spec_norm(name: String, n: Int) -> _TSpec:
    var dims = List[Int]()
    dims.append(n)
    return _TSpec(name, dims^, _norm_fill(n))


def build_draft(path: String) raises -> List[_TSpec]:
    var specs = List[_TSpec]()
    specs.append(_spec2("fc.weight", H, 2 * TH, 41))
    specs.append(_spec_norm("enc.output_norm.weight", H))
    specs.append(_spec_norm("output_norm.weight", H))
    specs.append(_spec2("token_embd.weight", VOCAB, H, 5))
    specs.append(_spec2("output.weight", VOCAB, H, 9))
    var suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ]
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((H, 1))
    shapes.append((QH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((HD, 1))
    shapes.append((HD, 1))
    shapes.append((H, QH * HD))
    shapes.append((H, 1))
    shapes.append((FF, H))
    shapes.append((FF, H))
    shapes.append((H, FF))
    var norm_idx = [0, 4, 5, 7]
    for layer in range(2):
        for i in range(len(suffixes)):
            var name = "blk." + String(layer) + "." + suffixes[i]
            var is_norm = False
            for j in range(len(norm_idx)):
                if norm_idx[j] == i:
                    is_norm = True
            if is_norm:
                specs.append(_spec_norm(name, shapes[i][0] * shapes[i][1]))
            else:
                specs.append(
                    _spec2(name, shapes[i][0], shapes[i][1], 100 + layer * 61 + i * 31)
                )
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "dflash")
    count += 1
    _meta_str(meta, "general.name", "tiny-dflash-model")
    count += 1
    _meta_u32(meta, "dflash.block_count", 2)
    count += 1
    _meta_u32(meta, "dflash.context_length", 64)
    count += 1
    _meta_u32(meta, "dflash.embedding_length", H)
    count += 1
    _meta_u32(meta, "dflash.feed_forward_length", FF)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count", QH)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count_kv", KVH)
    count += 1
    _meta_u32(meta, "dflash.attention.key_length", HD)
    count += 1
    _meta_u32(meta, "dflash.attention.value_length", HD)
    count += 1
    _meta_u32(meta, "dflash.attention.sliding_window", 4)
    count += 1
    _meta_f32(meta, "dflash.attention.layer_norm_rms_epsilon", EPS)
    count += 1
    _meta_f32(meta, "dflash.rope.freq_base", BASE)
    count += 1
    _meta_u32(meta, "dflash.block_size", 4)
    count += 1
    var tl = List[Int]()
    tl.append(0)
    tl.append(1)
    _meta_u32_array(meta, "dflash.target_layers", tl)
    count += 1
    var pat = List[Bool]()
    pat.append(True)
    pat.append(False)
    _meta_bool_array(meta, "dflash.attention.sliding_window_pattern", pat)
    count += 1
    var toks = List[String]()
    for i in range(VOCAB):
        toks.append("t" + String(i))
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.mask_token_id", 15)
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
    return specs^


def _find(specs: List[_TSpec], name: String) -> List[Float32]:
    for i in range(len(specs)):
        if specs[i].name == name:
            return specs[i].values.copy()
    var empty = List[Float32]()
    return empty^


# ---------------------------------------------------------------
# Float64 reference (naive, independent).
# ---------------------------------------------------------------


def _to64(x: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(x))
    for i in range(len(x)):
        out.append(Float64(x[i]))
    return out^


def _rms64(
    x: List[Float64], off: Int, n: Int, w: List[Float64], eps: Float64
) -> List[Float64]:
    var ms = Float64(0.0)
    for i in range(n):
        ms += x[off + i] * x[off + i]
    ms /= Float64(n)
    var inv = 1.0 / sqrt(ms + eps)
    var out = List[Float64](capacity=n)
    for i in range(n):
        out.append(x[off + i] * inv * w[i])
    return out^


def _proj64(
    w: List[Float64], rows: Int, cols: Int, x: List[Float64], xoff: Int
) -> List[Float64]:
    var out = List[Float64](capacity=rows)
    for r in range(rows):
        var acc = Float64(0.0)
        for c in range(cols):
            acc += w[r * cols + c] * x[xoff + c]
        out.append(acc)
    return out^


def _rope64(
    x: List[Float64], pos: Int, heads: Int
) -> List[Float64]:
    # NEOX half-split, Float64 angles.
    var out = List[Float64](capacity=len(x))
    out.resize(len(x), Float64(0.0))
    var half = HD // 2
    for h in range(heads):
        var off = h * HD
        for i in range(half):
            var angle = Float64(pos) * pow(
                Float64(BASE), -(Float64(2 * i) / Float64(HD))
            )
            var c = cos(angle)
            var s = sin(angle)
            var a = x[off + i]
            var b = x[off + i + half]
            out[off + i] = a * c - b * s
            out[off + i + half] = a * s + b * c
    return out^


def _norm_heads64(
    x: List[Float64], heads: Int, w: List[Float64]
) -> List[Float64]:
    var out = List[Float64](capacity=len(x))
    for h in range(heads):
        var row = _rms64(x, h * HD, HD, w, Float64(EPS))
        for i in range(HD):
            out.append(row[i])
    return out^


def ref_logits(
    specs: List[_TSpec],
    features: List[Float32],
    feat_positions: List[Int],
    block: List[Int],
    start: Int,
) -> List[Float64]:
    """The two passes in Float64: inject features at
    feat_positions into a reference cache, then forward the
    block at start."""
    var eps = Float64(EPS)
    # Inject: fuse = rms(fc @ features) per position.
    var fc = _to64(_find(specs, "fc.weight"))
    var enc_norm = _to64(_find(specs, "enc.output_norm.weight"))
    var nfeat = len(feat_positions)
    var fused = List[List[Float64]]()
    for r in range(nfeat):
        var row32 = List[Float32]()
        var feats64 = List[Float64](capacity=2 * TH)
        for i in range(2 * TH):
            feats64.append(Float64(features[r * 2 * TH + i]))
        var proj = _proj64(fc, H, 2 * TH, feats64, 0)
        fused.append(_rms64(proj, 0, H, enc_norm, eps))
    # Per layer cache rows: [layer][position] -> (k, v).
    var cache_k = List[List[List[Float64]]]()
    var cache_v = List[List[List[Float64]]]()
    for layer in range(2):
        var kw = _to64(_find(specs, "blk." + String(layer) + ".attn_k.weight"))
        var vw = _to64(_find(specs, "blk." + String(layer) + ".attn_v.weight"))
        var kn = _to64(
            _find(specs, "blk." + String(layer) + ".attn_k_norm.weight")
        )
        var lk = List[List[Float64]]()
        var lv = List[List[Float64]]()
        for r in range(nfeat):
            var krow = _proj64(kw, KVH * HD, H, fused[r], 0)
            krow = _norm_heads64(krow, KVH, kn)
            krow = _rope64(krow, feat_positions[r], KVH)
            lk.append(krow^)
            lv.append(_proj64(vw, KVH * HD, H, fused[r], 0))
        cache_k.append(lk^)
        cache_v.append(lv^)
    # Forward block.
    var embd = _to64(_find(specs, "token_embd.weight"))
    var rows = len(block)
    var x = List[List[Float64]]()
    for r in range(rows):
        var row = List[Float64](capacity=H)
        for i in range(H):
            row.append(embd[block[r] * H + i])
        x.append(row^)
    var sliding = [True, False]
    for layer in range(2):
        var p = "blk." + String(layer) + "."
        var an = _to64(_find(specs, p + "attn_norm.weight"))
        var qw = _to64(_find(specs, p + "attn_q.weight"))
        var kw = _to64(_find(specs, p + "attn_k.weight"))
        var vw = _to64(_find(specs, p + "attn_v.weight"))
        var qn = _to64(_find(specs, p + "attn_q_norm.weight"))
        var kn = _to64(_find(specs, p + "attn_k_norm.weight"))
        var ow = _to64(_find(specs, p + "attn_output.weight"))
        var qrows = List[List[Float64]]()
        var krows = List[List[Float64]]()
        var vrows = List[List[Float64]]()
        for r in range(rows):
            var h = _rms64(x[r], 0, H, an, eps)
            var q = _rope64(_norm_heads64(_proj64(qw, QH * HD, H, h, 0), QH, qn), start + r, QH)
            var k = _rope64(_norm_heads64(_proj64(kw, KVH * HD, H, h, 0), KVH, kn), start + r, KVH)
            qrows.append(q^)
            krows.append(k^)
            vrows.append(_proj64(vw, KVH * HD, H, h, 0))
        var group = QH // KVH
        var scale = 1.0 / sqrt(Float64(HD))
        var after = List[List[Float64]]()
        for r in range(rows):
            var pos = start + r
            var attn = List[Float64](capacity=QH * HD)
            attn.resize(QH * HD, Float64(0.0))
            for head in range(QH):
                var kvh = head // group
                var scores = List[Float64]()
                var keys = List[List[Float64]]()
                var vals = List[List[Float64]]()
                for cp in range(nfeat):
                    if sliding[layer] and feat_positions[cp] <= pos - 4:
                        continue
                    keys.append(cache_k[layer][cp].copy())
                    vals.append(cache_v[layer][cp].copy())
                for m in range(rows):
                    var mp = start + m
                    if sliding[layer] and mp <= pos - 4:
                        continue
                    keys.append(krows[m].copy())
                    vals.append(vrows[m].copy())
                var maxv = Float64(-1.0e30)
                for vi in range(len(keys)):
                    var s = Float64(0.0)
                    for d in range(HD):
                        s += qrows[r][head * HD + d] * keys[vi][kvh * HD + d]
                    s *= scale
                    scores.append(s)
                    if s > maxv:
                        maxv = s
                var sum = Float64(0.0)
                for vi in range(len(scores)):
                    scores[vi] = exp(scores[vi] - maxv)
                    sum += scores[vi]
                for vi in range(len(keys)):
                    var wgt = scores[vi] / sum
                    for d in range(HD):
                        attn[head * HD + d] += wgt * vals[vi][kvh * HD + d]
            var h2 = _rms64(x[r], 0, H, an, eps)
            _ = h2
            var out = _proj64(ow, H, QH * HD, attn, 0)
            var res = List[Float64](capacity=H)
            for i in range(H):
                res.append(x[r][i] + out[i])
            after.append(res^)
        x = after^
        # FFN.
        var fn_ = _to64(_find(specs, p + "ffn_norm.weight"))
        var gw = _to64(_find(specs, p + "ffn_gate.weight"))
        var uw = _to64(_find(specs, p + "ffn_up.weight"))
        var dw = _to64(_find(specs, p + "ffn_down.weight"))
        var after2 = List[List[Float64]]()
        for r in range(rows):
            var h = _rms64(x[r], 0, H, fn_, eps)
            var gate = _proj64(gw, FF, H, h, 0)
            var up = _proj64(uw, FF, H, h, 0)
            var act = List[Float64](capacity=FF)
            for i in range(FF):
                var g = gate[i]
                var silu = g / (1.0 + exp(-g))
                act.append(silu * up[i])
            var ffn = _proj64(dw, H, FF, act, 0)
            var res = List[Float64](capacity=H)
            for i in range(H):
                res.append(x[r][i] + ffn[i])
            after2.append(res^)
        x = after2^
    var onorm = _to64(_find(specs, "output_norm.weight"))
    var head_w = _to64(_find(specs, "output.weight"))
    var logits = List[Float64]()
    for r in range(rows):
        var n = _rms64(x[r], 0, H, onorm, eps)
        var row = _proj64(head_w, VOCAB, H, n, 0)
        for i in range(VOCAB):
            logits.append(row[i])
    return logits^


def _max_rel(a: List[Float32], b: List[Float64]) -> Float64:
    var worst = Float64(0.0)
    for i in range(len(a)):
        var d = Float64(a[i]) - b[i]
        if d < 0.0:
            d = -d
        var denom = b[i] if b[i] >= 0.0 else -b[i]
        if denom < 0.05:
            denom = 0.05
        var rel = d / denom
        if rel > worst:
            worst = rel
    return worst


def test_draft_forward_matches_f64_reference() raises:
    var path = "/tmp/tiny_spec_dflash_model.gguf"
    var specs = build_draft(path)
    var gf = parse_gguf(path)
    var cfg = load_dflash_config(gf)
    assert_equal(cfg.block_count, 2)
    var embd = load_draft_slot(gf, "token_embd.weight")
    var output = load_draft_slot(gf, "output.weight")
    var model = DflashModel(cfg^, gf^, embd^, output^)
    assert_equal(model.conditioning_width, 2 * TH)
    assert_equal(model.target_hidden, TH)
    assert_true(model.has_own_embd and model.has_own_output)
    var cache = DflashCache(2, KVH * HD, KVH * HD)
    # Inject 3 positions of conditioning, then draft a block.
    var features = List[Float32]()
    for i in range(3 * 2 * TH):
        features.append(_w(77, i) * Float32(2.0))
    var positions = List[Int]()
    positions.append(0)
    positions.append(1)
    positions.append(2)
    model.inject(cache, features, positions)
    assert_equal(cache.len(), 3)
    var block = model.noise_block(7)
    assert_equal(len(block), 4)
    assert_equal(block[0], 7)
    assert_equal(block[1], 15)
    var logits = model.forward_block(cache, block, 3)
    assert_equal(len(logits), 4 * VOCAB)
    var want = ref_logits(specs, features, positions, block, 3)
    var worst = _max_rel(logits, want)
    assert_true(
        worst <= 2.0e-4,
        "draft forward parity: max rel " + String(worst),
    )
    # The drafting pass must not write the cache.
    assert_equal(cache.len(), 3)


def test_draft_forward_nonfinite_score_refuses_by_name() raises:
    # Cycle-2 fix G054: one NaN in the conditioning (hence
    # in a K/Q row) makes an attention score NaN; the
    # forward refuses spec_dflash_nonfinite_score instead
    # of silently emitting a NaN-poisoned head output.
    var path = "/tmp/tiny_spec_dflash_model.gguf"
    var specs = build_draft(path)
    _ = specs
    var gf = parse_gguf(path)
    var cfg = load_dflash_config(gf)
    var embd = load_draft_slot(gf, "token_embd.weight")
    var output = load_draft_slot(gf, "output.weight")
    var model = DflashModel(cfg^, gf^, embd^, output^)
    var cache = DflashCache(2, KVH * HD, KVH * HD)
    var inf = Float32(1.0) / Float32(0.0)
    var features = List[Float32]()
    for i in range(3 * 2 * TH):
        features.append(_w(77, i) * Float32(2.0))
    features[0] = Float32(0.0) * inf
    var positions = List[Int]()
    positions.append(0)
    positions.append(1)
    positions.append(2)
    model.inject(cache, features, positions)
    var block = model.noise_block(7)
    try:
        _ = model.forward_block(cache, block, 3)
        assert_true(False, "NaN score must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_nonfinite_score") != -1,
            "refusal names itself: " + String(e),
        )


def test_draft_refusals_are_named() raises:
    var path = "/tmp/tiny_spec_dflash_model.gguf"
    var specs = build_draft(path)
    _ = specs
    var gf = parse_gguf(path)
    var cfg = load_dflash_config(gf)
    var embd = load_draft_slot(gf, "token_embd.weight")
    var output = load_draft_slot(gf, "output.weight")
    var model = DflashModel(cfg^, gf^, embd^, output^)
    var cache = DflashCache(2, KVH * HD, KVH * HD)
    # Block too long.
    var block = List[Int]()
    for i in range(5):
        block.append(i)
    try:
        _ = model.forward_block(cache, block, 0)
        assert_true(False, "long block must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_block_too_long") != -1,
            "refusal names itself",
        )
    # Token out of range.
    var bad = List[Int]()
    bad.append(99)
    try:
        _ = model.forward_block(cache, bad, 0)
        assert_true(False, "bad token must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_token_out_of_range") != -1,
            "refusal names itself",
        )
    # Conditioning width mismatch at inject.
    var feats = List[Float32]()
    feats.append(Float32(0.0))
    var pos = List[Int]()
    pos.append(0)
    try:
        model.inject(cache, feats, pos)
        assert_true(False, "bad width must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_conditioning_width") != -1,
            "refusal names itself",
        )
    # Noise block shape: anchor then masks.
    var nb = model.noise_block(3)
    assert_equal(nb[0], 3)
    assert_equal(nb[3], 15)


def test_inject_gap_refusal_leaves_cache_unchanged() raises:
    # Cycle-2 fix G165 (site 2): inject validates every
    # row before inserting any - a run whose second row
    # gaps against the cache refuses spec_dflash_cache_gap
    # and leaves the cache byte-identical (the standing
    # loop committed the first row, then refused).
    var path = "/tmp/tiny_spec_dflash_model.gguf"
    var specs = build_draft(path)
    _ = specs
    var gf = parse_gguf(path)
    var cfg = load_dflash_config(gf)
    var embd = load_draft_slot(gf, "token_embd.weight")
    var output = load_draft_slot(gf, "output.weight")
    var model = DflashModel(cfg^, gf^, embd^, output^)
    var cache = DflashCache(2, KVH * HD, KVH * HD)
    var features = List[Float32]()
    for i in range(2 * 2 * TH):
        features.append(_w(77, i) * Float32(2.0))
    var positions = List[Int]()
    positions.append(0)
    positions.append(1)
    model.inject(cache, features, positions)
    assert_equal(cache.len(), 2)
    var keys_before = List[Float32]()
    for i in range(len(cache.keys)):
        keys_before.append(cache.keys[i])
    var values_before = List[Float32]()
    for i in range(len(cache.values)):
        values_before.append(cache.values[i])
    var bad_positions = List[Int]()
    bad_positions.append(2)
    bad_positions.append(4)
    var refused = False
    try:
        model.inject(cache, features, bad_positions)
    except e:
        refused = String(e).find("spec_dflash_cache_gap") != -1
    assert_true(refused, "gapping second row must refuse by name")
    assert_equal(cache.len(), 2)
    assert_equal(len(cache.keys), len(keys_before))
    for i in range(len(keys_before)):
        assert_true(
            cache.keys[i] == keys_before[i], "cache keys unchanged"
        )
    assert_equal(len(cache.values), len(values_before))
    for i in range(len(values_before)):
        assert_true(
            cache.values[i] == values_before[i], "cache values unchanged"
        )


def test_embed_row_quantized_hidden_not_superblock_multiple_refuses() raises:
    # Cycle-3 fix G045 (seat S2C-F1): a quantized borrowed
    # embedding with hidden not a whole number of
    # 256-element super-blocks refuses by name instead of
    # silently zero-tailing the row.
    var slot = TensorSlot(
        String("token_embd.weight"),
        DT_Q4_K,
        VOCAB,
        32,
        List[UInt8](capacity=144),
        List[Float32](),
    )
    var refused = String("")
    try:
        _ = _embed_row(slot.copy(), 0, 32)
    except e:
        refused = String(e)
    assert_true(refused.find("spec_dflash_bad_shape") != -1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
