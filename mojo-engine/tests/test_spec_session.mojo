# test_spec_session.mojo - Wave PL-SPEC: THE HOST PROOF.
#
# The speculative session over the engine's CPU target must
# produce the IDENTICAL token stream to plain greedy
# generation on the same fixtures - the itak-spec CPU proof
# pattern, and the wave's shipping law. The plain reference
# here is built from GlimmerModel primitives directly
# (forward_block_capturing for the prefill argmax, then
# step + logits + argmax), sharing no code with the session
# or the draft.
#
# Fixtures: a tiny 4-layer target (hidden 32, vocab 16,
# window 4, mixed sliding pattern) and a tiny 2-layer DFlash
# draft tapping target layers [1, 3], borrowing the target's
# embedding and head (the real file's shape). Depths 1..3
# plus the engine-default depth 4, several prompts, 24 new
# tokens each. Also proved: the draft really proposed
# (stats), the rewind accounting lands exactly (target
# cache position and draft committed length equal
# prompt + emitted - 1), the inclusive stop rule, sampled
# determinism per seed, the burst rule as a pure function,
# and the named creation/staging refusals.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import parse_gguf
from model.model import GlimmerModel
from spec.dflash_config import load_dflash_config
from spec.dflash_model import DflashModel, load_draft_slot
from spec.dflash_speculator import DflashSpeculator
from spec.sampler_walk import spec_argmax_row
from spec.session import SpecSession, burst_next

comptime H = 32
comptime FF = 64
comptime QH = 4
comptime KVH = 2
comptime HD = 8
comptime VOCAB = 16
comptime EPS = Float32(1.0e-5)

comptime TARGET_PATH = "/tmp/tiny_spec_target.gguf"
comptime DRAFT_PATH = "/tmp/tiny_spec_draft.gguf"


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


def _write_gguf(
    path: String, specs: List[_TSpec], meta: List[UInt8], count: Int
) raises:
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


def build_target(path: String) raises:
    var specs = List[_TSpec]()
    specs.append(_spec2("token_embd.weight", VOCAB, H, 5))
    specs.append(_spec_norm("output_norm.weight", H))
    specs.append(_spec2("output.weight", VOCAB, H, 9))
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
    var norm_idx = [0, 4, 5, 8, 9, 13]
    for layer in range(4):
        for i in range(len(suffixes)):
            var name = "blk." + String(layer) + "." + suffixes[i]
            var is_norm = False
            for j in range(len(norm_idx)):
                if norm_idx[j] == i:
                    is_norm = True
            if is_norm:
                specs.append(
                    _spec_norm(name, shapes[i][0] * shapes[i][1])
                )
            else:
                specs.append(
                    _spec2(
                        name,
                        shapes[i][0],
                        shapes[i][1],
                        300 + layer * 61 + i * 31,
                    )
                )
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "muse-glimmer")
    count += 1
    _meta_str(meta, "general.name", "tiny-spec-target")
    count += 1
    _meta_u32(meta, "muse-glimmer.block_count", 4)
    count += 1
    _meta_u32(meta, "muse-glimmer.context_length", 64)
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
    # Window 8: the depth-4 verify span (5 positions) must
    # fit the smallest windowed layer's ring - the KV
    # checkpoint refuses a wider span by name
    # (kv_checkpoint_bound_exceeds_window), and the
    # engine-default depth is part of the proof.
    _meta_u32(meta, "muse-glimmer.attention.sliding_window", 8)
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
    pat.append(True)
    pat.append(False)
    _meta_bool_array(meta, "muse-glimmer.attention.sliding_window_pattern", pat)
    count += 1
    var toks = List[String]()
    for i in range(VOCAB):
        toks.append("t" + String(i))
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.eos_token_id", 15)
    count += 1
    _write_gguf(path, specs, meta, count)


def build_draft(path: String) raises:
    # No token_embd / output tensors: the draft borrows the
    # target's, the real file's shape.
    var specs = List[_TSpec]()
    specs.append(_spec2("fc.weight", H, 2 * H, 41))
    specs.append(_spec_norm("enc.output_norm.weight", H))
    specs.append(_spec_norm("output_norm.weight", H))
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
                    _spec2(
                        name,
                        shapes[i][0],
                        shapes[i][1],
                        100 + layer * 61 + i * 31,
                    )
                )
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "dflash")
    count += 1
    _meta_str(meta, "general.name", "tiny-spec-draft")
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
    _meta_f32(meta, "dflash.rope.freq_base", Float32(10000.0))
    count += 1
    _meta_u32(meta, "dflash.block_size", 8)
    count += 1
    var tl = List[Int]()
    tl.append(1)
    tl.append(3)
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
    _write_gguf(path, specs, meta, count)


def plain_greedy(prompt: List[Int], count: Int) raises -> List[Int]:
    """The plain reference: prefill argmax, then step +
    logits + argmax, from model primitives only."""
    var model = GlimmerModel.open(TARGET_PATH)
    var empty_layers = List[Int]()
    var got = model.forward_block_capturing(prompt, empty_layers)
    var logits = got[0].copy()
    var stream = List[Int]()
    var pos = len(prompt)
    var next = spec_argmax_row(logits, (len(prompt) - 1) * VOCAB, VOCAB)
    stream.append(next)
    while len(stream) < count:
        var hidden = model.step(stream[len(stream) - 1], pos)
        pos += 1
        var row = model.logits(hidden)
        stream.append(spec_argmax_row(row, 0, VOCAB))
    return stream^


def spec_session(
    depth: Int,
    burst_min: Int,
    burst_max: Int,
    temperature: Float32 = 0.0,
    seed: UInt64 = 0,
) raises -> SpecSession[DflashSpeculator]:
    var target = GlimmerModel.open(TARGET_PATH)
    var speculator = DflashSpeculator.open(DRAFT_PATH, target)
    var layers = speculator.model.cfg.target_layers.copy()
    return SpecSession[DflashSpeculator](
        target^,
        speculator^,
        layers,
        depth,
        burst_min,
        burst_max,
        2,
        8,
        temperature,
        Float32(1.0),
        seed,
    )


def spec_session_tp(
    temperature: Float32, top_p: Float32
) raises -> SpecSession[DflashSpeculator]:
    var target = GlimmerModel.open(TARGET_PATH)
    var speculator = DflashSpeculator.open(DRAFT_PATH, target)
    var layers = speculator.model.cfg.target_layers.copy()
    return SpecSession[DflashSpeculator](
        target^,
        speculator^,
        layers,
        4,
        2,
        6,
        2,
        8,
        temperature,
        top_p,
        UInt64(0),
    )


def test_session_bad_temperature_and_top_p_refuse_by_name() raises:
    # Cycle-2 fix G104: NaN / +Inf / negative temperature
    # and NaN / 0.0 / 1.5 top_p refuse spec_sampler_contract
    # at construction; 0.0 / 1.0 and 0.7 / 0.9 construct.
    # Builds its own fixtures first (like every sibling in
    # this file) so it passes cold, first, in any order.
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var bad_temps = List[Float32]()
    bad_temps.append(nan_val)
    bad_temps.append(inf)
    bad_temps.append(Float32(-0.5))
    for i in range(len(bad_temps)):
        var refused = False
        try:
            _ = spec_session_tp(bad_temps[i], Float32(1.0))
        except e:
            refused = String(e).find("spec_sampler_contract") != -1
        assert_true(refused, "bad temperature must refuse by name")
    var bad_ps = List[Float32]()
    bad_ps.append(nan_val)
    bad_ps.append(Float32(0.0))
    bad_ps.append(Float32(1.5))
    for i in range(len(bad_ps)):
        var refused = False
        try:
            _ = spec_session_tp(Float32(0.7), bad_ps[i])
        except e:
            refused = String(e).find("spec_sampler_contract") != -1
        assert_true(refused, "bad top_p must refuse by name")
    _ = spec_session_tp(Float32(0.0), Float32(1.0))
    _ = spec_session_tp(Float32(0.7), Float32(0.9))


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def test_speculative_stream_is_token_identical() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var prompts = List[List[Int]]()
    var p1 = List[Int]()
    p1.append(1)
    p1.append(2)
    p1.append(3)
    prompts.append(p1^)
    var p2 = List[Int]()
    p2.append(5)
    prompts.append(p2^)
    var p3 = List[Int]()
    p3.append(0)
    p3.append(15)
    p3.append(7)
    p3.append(7)
    p3.append(2)
    prompts.append(p3^)
    var depths = [1, 2, 3]
    for pi in range(len(prompts)):
        var want = plain_greedy(prompts[pi], 24)
        for di in range(len(depths)):
            var session = spec_session(depths[di], 1, 3)
            session.begin(prompts[pi])
            var stops = List[Int]()
            var got_stream = session.generate(24, stops)
            assert_true(
                _same(got_stream, want),
                "spec stream != plain stream at depth "
                + String(depths[di])
                + " prompt "
                + String(pi),
            )
            assert_true(
                session.stats.proposed > 0, "the draft really proposed"
            )
            assert_equal(
                session.target.cache_position(),
                len(prompts[pi]) + 24 - 1,
            )
            assert_equal(
                session.source.committed_len(),
                len(prompts[pi]) + 24 - 1,
            )
    # The engine-default depth (4) inside its default burst
    # range [2, 6].
    var session = spec_session(4, 2, 6)
    session.begin(prompts[0])
    var stops = List[Int]()
    var got_stream = session.generate(24, stops)
    assert_true(
        _same(got_stream, plain_greedy(prompts[0], 24)),
        "spec stream != plain stream at default depth 4",
    )


def test_stop_rule_is_inclusive() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var prompt = List[Int]()
    prompt.append(1)
    prompt.append(2)
    prompt.append(3)
    var full = plain_greedy(prompt, 24)
    # Pick a token whose FIRST occurrence in the stream is
    # at index >= 3, so the stop lands mid-stream (a token
    # that already occurred would end the session at its
    # first appearance instead - also correct, but not what
    # this test measures).
    var stop_at = -1
    for i in range(3, len(full)):
        var seen = False
        for j in range(i):
            if full[j] == full[i]:
                seen = True
        if not seen:
            stop_at = i
            break
    assert_true(stop_at > 0, "fixture stream has a late first occurrence")
    var session = spec_session(2, 1, 3)
    session.begin(prompt)
    var stops = List[Int]()
    stops.append(full[stop_at])
    var got_stream = session.generate(24, stops)
    assert_equal(len(got_stream), stop_at + 1)
    for i in range(stop_at + 1):
        assert_equal(got_stream[i], full[i])
    assert_true(session.ended, "stop ends the session")


def test_sampled_session_is_seed_deterministic() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var prompt = List[Int]()
    prompt.append(4)
    prompt.append(9)
    var stops = List[Int]()
    var a = spec_session(2, 1, 3, Float32(0.7), UInt64(42))
    a.begin(prompt)
    var sa = a.generate(20, stops)
    var b = spec_session(2, 1, 3, Float32(0.7), UInt64(42))
    b.begin(prompt)
    var sb = b.generate(20, stops)
    assert_true(_same(sa, sb), "same seed, same sampled stream")
    assert_equal(len(sa), 20)
    assert_equal(a.target.cache_position(), len(prompt) + 20 - 1)
    assert_equal(a.source.committed_len(), len(prompt) + 20 - 1)


def test_burst_rule() raises:
    assert_equal(burst_next(3, True, -1, 2, 6), 4)
    assert_equal(burst_next(6, True, -1, 2, 6), 6)
    assert_equal(burst_next(3, False, 1, 2, 6), 2)
    assert_equal(burst_next(2, False, 1, 2, 6), 2)
    assert_equal(burst_next(3, False, 2, 2, 6), 3)
    assert_equal(burst_next(3, False, 0, 2, 6), 3)


def test_creation_and_staging_refusals() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    # Depth below the burst range.
    try:
        var s = spec_session(1, 2, 6)
        _ = s
        assert_true(False, "depth below burst_min must refuse")
    except e:
        assert_true(
            String(e).find("spec_depth_out_of_range") != -1,
            "refusal names itself",
        )
    # Verify block outside the kernel class range.
    var target = GlimmerModel.open(TARGET_PATH)
    var speculator = DflashSpeculator.open(DRAFT_PATH, target)
    var layers = speculator.model.cfg.target_layers.copy()
    try:
        var s = SpecSession[DflashSpeculator](
            target^,
            speculator^,
            layers,
            6,
            1,
            8,
            2,
            6,
            Float32(0.0),
            Float32(1.0),
            UInt64(0),
        )
        _ = s
        assert_true(False, "depth 6 + pending exceeds T range")
    except e:
        assert_true(
            String(e).find("spec_verify_t_out_of_range") != -1,
            "refusal names itself",
        )
    # Staging contract: commit with no staged captures.
    var target2 = GlimmerModel.open(TARGET_PATH)
    var spec2 = DflashSpeculator.open(DRAFT_PATH, target2)
    var toks = List[Int]()
    toks.append(1)
    try:
        spec2.commit(toks)
        assert_true(False, "commit without a stage must refuse")
    except e:
        assert_true(
            String(e).find("spec_session_state") != -1,
            "refusal names itself",
        )
    # Note + commit advances exactly.
    var caps = List[Float32]()
    for i in range(2 * 2 * H):
        caps.append(Float32(0.01) * Float32(i % 5))
    spec2.note_captures(0, caps, 2)
    var two = List[Int]()
    two.append(1)
    two.append(2)
    spec2.commit(two)
    assert_equal(spec2.committed_len(), 2)


def test_round_depth_refusal_leaves_state_unchanged() raises:
    # Cycle-2 fix G165 (site 1): the grown-depth verify
    # check runs before the round's rewind/commit, so
    # when it refuses, the cache position, the draft's
    # committed length, the depth, and the stats are
    # exactly as the round found them - and the live
    # checkpoint is released (proved below by taking a
    # fresh one). The band here is verify T in [2, 3]
    # with burst [1, 3]: creation admits depth 2
    # (2 + 1 <= 3); the round is called with cap 0, so
    # the proposal is empty and fully accepted by
    # construction, the burst rule grows the depth to
    # burst_max == verify_max_t == 3, and 3 + 1 > 3
    # refuses.
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var target = GlimmerModel.open(TARGET_PATH)
    var speculator = DflashSpeculator.open(DRAFT_PATH, target)
    var layers = speculator.model.cfg.target_layers.copy()
    var session = SpecSession[DflashSpeculator](
        target^,
        speculator^,
        layers,
        2,
        1,
        3,
        2,
        3,
        Float32(0.0),
        Float32(1.0),
        UInt64(0),
    )
    var prompt = List[Int]()
    prompt.append(1)
    prompt.append(2)
    prompt.append(3)
    session.begin(prompt)
    var stops = List[Int]()
    var pos_before = session.target.cache_position()
    var depth_before = session.depth
    var rounds_before = session.stats.rounds
    var emitted_before = session.stats.tokens_emitted
    var committed_before = session.source.committed_len()
    var refused = String("")
    try:
        _ = session.round(0, stops)
    except e:
        refused = String(e)
    assert_true(
        refused.find("spec_verify_t_out_of_range") != -1,
        "the refusal is the depth check, got: " + refused,
    )
    assert_equal(session.target.cache_position(), pos_before)
    assert_equal(session.depth, depth_before)
    assert_equal(session.stats.rounds, rounds_before)
    assert_equal(session.stats.tokens_emitted, emitted_before)
    assert_equal(session.source.committed_len(), committed_before)
    # The round's checkpoint was released on the refusal
    # path: a fresh checkpoint can be taken immediately
    # (a leaked one would refuse kv_checkpoint_busy).
    var cp = session.target.cache.checkpoint(1)
    session.target.cache.release_checkpoint(cp)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
