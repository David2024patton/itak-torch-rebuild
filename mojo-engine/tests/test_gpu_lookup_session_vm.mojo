# test_gpu_lookup_session_vm.mojo - Wave L1-GPU: the
# lookup source's DEVICE session, host surface.
#
# What this file proves, and what it cannot: the device
# session itself is card work (its execution proof is the
# card window scripted in the wave note). What host tests
# pin is everything about the new arm that is decidable
# without a card:
#
#   - the runner's arm choice (lookup_spec_route): the
#     GPU arm exists, the CPU arm is L1's, plain otherwise;
#   - the device session's creation surface fed the
#     lookup source's own facts (gpu_spec_check_creation
#     with mode "lookup", the source's max_depth, and the
#     empty capture list the runner builds it with):
#     every configuration the identity proofs below run
#     at is accepted, and a depth past the source's
#     proposal bound refuses by name, naming the lookup;
#   - token identity on the device twins. GpuSpecSession
#     is SpecSession with every target call swapped for
#     its device twin (its module header states the round
#     logic is statement for statement); the source, the
#     walk, and the burst rule are the same code on both
#     sessions. So the stream identity of the CPU session
#     over this fixture IS the identity the device
#     session reproduces, and the card window's golden
#     gate is its device-side confirmation, not a
#     different claim. The cases are L1's session proof
#     shapes: three prompt shapes token-identical to a
#     plain step-loop reference at depths 1 to 4, a
#     repeating-passage case where proposals engage and
#     are accepted, a guaranteed-silent case (exactly
#     zero proposals), and sampled seed determinism (the
#     composition the device session's sampled arm runs:
#     the source's one-hot proposals through the shared
#     rejection walk).
#
# The fixture is the spec wave's tiny 4-layer target,
# carried over from test_spec_lookup_session unchanged
# (each test file in this repo is self-contained).

from std.testing import TestSuite, assert_true, assert_equal

from model.model import GlimmerModel
from spec.gpu_session import gpu_spec_check_creation, lookup_spec_route
from spec.lookup_source import LookupConfig, LookupDraftSource
from spec.sampler_walk import spec_argmax_row
from spec.session import SpecSession

comptime H = 32
comptime FF = 64
comptime QH = 4
comptime KVH = 2
comptime HD = 8
comptime VOCAB = 16
comptime EPS = Float32(1.0e-5)

comptime TARGET_PATH = "/tmp/tiny_gpu_lookup_target.gguf"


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





def plain_greedy(prompt: List[Int], count: Int) raises -> List[Int]:
    """The plain reference: prefill argmax, then step +
    logits + argmax, from model primitives only (the same
    reference L1's session proof uses)."""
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


def lookup_session(
    depth: Int,
    burst_min: Int,
    burst_max: Int,
    cfg: LookupConfig,
    temperature: Float32 = 0.0,
    seed: UInt64 = 0,
) raises -> SpecSession[LookupDraftSource]:
    var target = GlimmerModel.open(TARGET_PATH)
    var source = LookupDraftSource.open(target, cfg)
    var layers = List[Int]()
    return SpecSession[LookupDraftSource](
        target^,
        source^,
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


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _prompts() -> List[List[Int]]:
    var prompts = List[List[Int]]()
    var p1 = List[Int]()
    for _ in range(3):
        for t in [10, 20, 30, 40]:
            p1.append(t % VOCAB)
    prompts.append(p1^)
    var p2 = List[Int]()
    for t in [3, 9, 1, 7, 12, 2, 15, 5]:
        p2.append(t)
    prompts.append(p2^)
    var p3 = List[Int]()
    p3.append(5)
    prompts.append(p3^)
    return prompts^


def test_route_arms() raises:
    assert_equal(lookup_spec_route(True, True), String("gpu_lookup"))
    assert_equal(lookup_spec_route(True, False), String("cpu_lookup"))
    assert_equal(lookup_spec_route(False, True), String("plain"))
    assert_equal(lookup_spec_route(False, False), String("plain"))


def test_device_creation_accepts_lookup_facts() raises:
    # The device session's creation validator, fed exactly
    # what the runner's GPU lookup arm builds: the lookup
    # source's mode and max_depth (the defaults' 16 and an
    # engine-config 8), an empty capture list, the fixture
    # stack's 4 layers, the engine's verify band. Every
    # depth the identity proofs run at must be accepted.
    var empty = List[Int]()
    var depths = [1, 2, 3, 4]
    for di in range(len(depths)):
        gpu_spec_check_creation(
            depths[di], 1, 6, 16, String("lookup"), 2, 8, empty, 4
        )
        gpu_spec_check_creation(
            depths[di], 1, 6, 8, String("lookup"), 2, 8, empty, 4
        )
    gpu_spec_check_creation(4, 2, 6, 16, String("lookup"), 2, 8, empty, 4)


def test_device_creation_refuses_past_lookup_bound() raises:
    # Depth beyond the source's max_proposals refuses at
    # creation on the device surface too, naming the
    # lookup source (the runner's construction facts with
    # a max_proposals of 2, the L1 config shape).
    var empty = List[Int]()
    try:
        gpu_spec_check_creation(
            4, 2, 6, 2, String("lookup"), 2, 8, empty, 4
        )
        assert_true(False, "depth beyond max_proposals must refuse")
    except e:
        assert_true(
            String(e).find("spec_depth_out_of_range") != -1,
            "refusal names itself",
        )
        assert_true(
            String(e).find("lookup") != -1,
            "refusal names the lookup source",
        )


def test_lookup_stream_is_token_identical() raises:
    build_target(TARGET_PATH)
    var cfg = LookupConfig.defaults()
    var prompts = _prompts()
    var depths = [1, 2, 3]
    for pi in range(len(prompts)):
        var want = plain_greedy(prompts[pi], 24)
        for di in range(len(depths)):
            var session = lookup_session(depths[di], 1, 3, cfg)
            session.begin(prompts[pi])
            var stops = List[Int]()
            var got_stream = session.generate(24, stops)
            assert_true(
                _same(got_stream, want),
                "lookup stream != plain stream at depth "
                + String(depths[di])
                + " prompt "
                + String(pi),
            )
            assert_equal(
                session.target.cache_position(),
                len(prompts[pi]) + 24 - 1,
            )
            assert_equal(
                session.source.committed_len(),
                len(prompts[pi]) + 24 - 1,
            )
    var session = lookup_session(4, 2, 6, cfg)
    session.begin(prompts[0])
    var stops = List[Int]()
    var got_stream = session.generate(24, stops)
    assert_true(
        _same(got_stream, plain_greedy(prompts[0], 24)),
        "lookup stream != plain stream at default depth 4",
    )


def test_lookup_engages_on_a_cycle_and_accepts() raises:
    build_target(TARGET_PATH)
    # The cycle search from L1's session proof: find a
    # seed whose plain stream falls into a greedy cycle,
    # then run the session on seed + two full cycles, the
    # ground where the lookup must speak and be accepted.
    var candidates = List[List[Int]]()
    var c1 = List[Int]()
    c1.append(1)
    c1.append(2)
    c1.append(3)
    candidates.append(c1^)
    candidates.append(_prompts()[0].copy())
    candidates.append(_prompts()[2].copy())
    candidates.append(_prompts()[1].copy())
    var prompt = List[Int]()
    var found = False
    for ci in range(len(candidates)):
        var stream = plain_greedy(candidates[ci], 48)
        var cyc_start = -1
        var cyc_period = -1
        for start in range(0, len(stream)):
            for period in range(1, 13):
                if start + 2 * period > len(stream):
                    continue
                var ok = True
                for j in range(0, period):
                    if stream[start + j] != stream[start + period + j]:
                        ok = False
                        break
                if ok and start + 2 * period < len(stream):
                    if stream[start + 2 * period] != stream[start]:
                        ok = False
                if ok:
                    cyc_start = start
                    cyc_period = period
                    break
            if cyc_start >= 0:
                break
        if cyc_start < 0:
            continue
        prompt = candidates[ci].copy()
        var take = cyc_start + 2 * cyc_period
        for i in range(take):
            prompt.append(stream[i])
        found = True
        break
    assert_true(
        found, "a fixture stream must fall into a greedy cycle"
    )
    var want = plain_greedy(prompt, 24)
    var session = lookup_session(4, 2, 6, LookupConfig.defaults())
    session.begin(prompt)
    var stops = List[Int]()
    var got_stream = session.generate(24, stops)
    assert_true(
        _same(got_stream, want),
        "lookup stream != plain stream on the cycle prompt",
    )
    assert_true(
        session.stats.proposed > 0,
        "the lookup must speak on a periodic continuation",
    )
    assert_true(
        session.stats.accepted > 0,
        "cycle proposals must be accepted at least in part",
    )


def test_lookup_stays_silent_without_a_match() raises:
    build_target(TARGET_PATH)
    # Twelve distinct prompt tokens, match length pinned
    # at 12: no repeated 12-gram can exist inside the run
    # (L1's session proof carries the argument), so the
    # source cannot speak and the stream stays plain.
    var prompt = List[Int]()
    for i in range(12):
        prompt.append(i)
    var cfg = LookupConfig(12, 12, 16, 65536, 1048576)
    var session = lookup_session(4, 2, 6, cfg)
    session.begin(prompt)
    var stops = List[Int]()
    var got_stream = session.generate(8, stops)
    assert_true(
        _same(got_stream, plain_greedy(prompt, 8)),
        "silent lookup stream != plain stream",
    )
    assert_equal(session.stats.proposed, 0)
    assert_equal(session.stats.accepted, 0)


def test_lookup_sampled_session_is_seed_deterministic() raises:
    build_target(TARGET_PATH)
    # The sampled composition the device session's sampled
    # arm runs: the same source, the same rejection walk,
    # the session's per-run temperature and seed. Two runs
    # at one seed must agree exactly.
    var prompts = _prompts()
    var stops = List[Int]()
    var a = lookup_session(
        2, 1, 3, LookupConfig.defaults(), Float32(0.7), UInt64(42)
    )
    a.begin(prompts[0])
    var sa = a.generate(20, stops)
    var b = lookup_session(
        2, 1, 3, LookupConfig.defaults(), Float32(0.7), UInt64(42)
    )
    b.begin(prompts[0])
    var sb = b.generate(20, stops)
    assert_true(_same(sa, sb), "same seed, same sampled stream")
    assert_equal(len(sa), 20)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
