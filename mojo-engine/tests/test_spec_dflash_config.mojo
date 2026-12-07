# test_spec_dflash_config.mojo - Wave PL-SPEC: the DFlash
# config parser and the DraftSource seam shape.
#
# The config test parses a synthetic metadata-only draft
# GGUF written by this file's builder and asserts the
# recorded real-file values' SHAPE (5 layers, block 16,
# target layers [2, 14, 26, 38, 50], mask 201818, non-causal
# default) at fixture scale, plus every named refusal. The
# seam test drives a token-only mock source (the Medusa /
# n-gram plug-in shape: captures ignored by default, no
# private cache) through trait-generic code, proving a
# second source plugs into the seam without surgery.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import parse_gguf
from spec.dflash_config import load_dflash_config
from spec.draft_source import DraftSource
from spec.sampler_walk import SpecRng


# ---------------------------------------------------------------
# Synthetic GGUF builder (little-endian, GGUF v3, align 32).
# Metadata only; zero tensors.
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


def build_draft_gguf(
    path: String,
    arch: String = "dflash",
    omit_target_layers: Bool = False,
    duplicate_target_layer: Bool = False,
    mask_token: Int = 201818,
    rope_base: Float32 = Float32(500000.0),
    rms_eps: Float32 = Float32(1.0e-5),
    context_length: Int = 131072,
    hidden: Int = 6656,
    ffn_hidden: Int = 19968,
) raises:
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", arch)
    count += 1
    _meta_str(meta, "general.name", "tiny-dflash")
    count += 1
    _meta_u32(meta, "dflash.block_count", 5)
    count += 1
    _meta_u32(meta, "dflash.context_length", context_length)
    count += 1
    _meta_u32(meta, "dflash.embedding_length", hidden)
    count += 1
    _meta_u32(meta, "dflash.feed_forward_length", ffn_hidden)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count", 32)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count_kv", 8)
    count += 1
    _meta_u32(meta, "dflash.attention.key_length", 128)
    count += 1
    _meta_u32(meta, "dflash.attention.value_length", 128)
    count += 1
    _meta_u32(meta, "dflash.attention.sliding_window", 2048)
    count += 1
    _meta_f32(meta, "dflash.attention.layer_norm_rms_epsilon", rms_eps)
    count += 1
    _meta_f32(meta, "dflash.rope.freq_base", rope_base)
    count += 1
    _meta_u32(meta, "dflash.block_size", 16)
    count += 1
    if not omit_target_layers:
        var layers = List[Int]()
        for v in [2, 14, 26, 38, 50]:
            layers.append(v)
        if duplicate_target_layer:
            layers.append(50)
        _meta_u32_array(meta, "dflash.target_layers", layers)
        count += 1
    var pat = List[Bool]()
    for _ in range(5):
        pat.append(True)
    _meta_bool_array(meta, "dflash.attention.sliding_window_pattern", pat)
    count += 1
    var toks = List[String]()
    for i in range(64):
        toks.append("t" + String(i))
    # Vocab size comes from the token array length in the
    # reference parser; the real file has 202048. A 64-token
    # array cannot hold mask 201818, so the fixture writes
    # the mask the builder is asked for only when it fits;
    # the parse test below uses a fitting mask.
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.mask_token_id", mask_token)
    count += 1

    var b = List[UInt8]()
    _put_u32(b, 0x46554747)
    _put_u32(b, 3)
    _put_u64(b, 0)
    _put_u64(b, count)
    for i in range(len(meta)):
        b.append(meta[i])
    while len(b) % 32 != 0:
        b.append(UInt8(0))
    var f = open(path, "w")
    f.write_bytes(b)
    f.close()


def test_real_file_shape_parses() raises:
    # Mask must fit the fixture vocab (64): use 63. Every
    # other value is the real file's recorded value.
    var path = "/tmp/tiny_spec_dflash.gguf"
    build_draft_gguf(path, mask_token=63)
    var gf = parse_gguf(path)
    var cfg = load_dflash_config(gf)
    assert_equal(cfg.block_count, 5)
    assert_equal(cfg.context_length, 131072)
    assert_equal(cfg.hidden, 6656)
    assert_equal(cfg.ffn_hidden, 19968)
    assert_equal(cfg.q_heads, 32)
    assert_equal(cfg.kv_heads, 8)
    assert_equal(cfg.gqa_group(), 4)
    assert_equal(cfg.key_length, 128)
    assert_equal(cfg.q_width(), 4096)
    assert_equal(cfg.k_width(), 1024)
    assert_equal(cfg.block_size, 16)
    assert_equal(cfg.max_drafts(), 15)
    assert_equal(len(cfg.target_layers), 5)
    assert_equal(cfg.target_layers[0], 2)
    assert_equal(cfg.target_layers[4], 50)
    assert_equal(cfg.sliding_window, 2048)
    assert_true(cfg.is_sliding(0))
    assert_true(not cfg.causal_attention, "absent causal key means non-causal")
    assert_equal(cfg.mask_token_id, 63)
    assert_equal(cfg.vocab_size, 64)
    # Conditioning width at the real shape: 5 layers x 6656.
    assert_equal(len(cfg.target_layers) * 6656, 33280)


def test_config_refusals_are_named() raises:
    # Wrong architecture.
    var path = "/tmp/tiny_spec_dflash_badarch.gguf"
    build_draft_gguf(path, arch="muse-glimmer", mask_token=63)
    try:
        _ = load_dflash_config(parse_gguf(path))
        assert_true(False, "wrong arch must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_arch_mismatch") != -1,
            "arch refusal names itself",
        )
    # Missing target layers (llama.cpp throws on this too).
    var path2 = "/tmp/tiny_spec_dflash_nolayers.gguf"
    build_draft_gguf(path2, omit_target_layers=True, mask_token=63)
    try:
        _ = load_dflash_config(parse_gguf(path2))
        assert_true(False, "missing target layers must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_missing_metadata") != -1,
            "missing-key refusal names itself",
        )
        assert_true(
            String(e).find("dflash.target_layers") != -1,
            "missing-key refusal names the key",
        )
    # Duplicate target layer.
    var path3 = "/tmp/tiny_spec_dflash_dupe.gguf"
    build_draft_gguf(path3, duplicate_target_layer=True, mask_token=63)
    try:
        _ = load_dflash_config(parse_gguf(path3))
        assert_true(False, "duplicate target layer must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_bad_metadata") != -1,
            "duplicate refusal names itself",
        )
    # Mask outside the vocabulary.
    var path4 = "/tmp/tiny_spec_dflash_badmask.gguf"
    build_draft_gguf(path4, mask_token=201818)
    try:
        _ = load_dflash_config(parse_gguf(path4))
        assert_true(False, "mask outside vocab must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_bad_metadata") != -1,
            "mask refusal names itself",
        )


def test_config_zero_geometry_refuses() raises:
    # Cycle-3 fix G150 (S1-32): a zero context_length,
    # embedding_length, or feed_forward_length refuses at
    # load with spec_dflash_bad_metadata naming the key,
    # instead of loading and panicking on a division.
    var cases = List[Tuple[String, String]]()
    cases.append(Tuple[String, String]("ctx", "dflash.context_length"))
    cases.append(Tuple[String, String]("hidden", "dflash.embedding_length"))
    cases.append(Tuple[String, String]("ffn", "dflash.feed_forward_length"))
    for i in range(len(cases)):
        var which = cases[i][0]
        var key = cases[i][1]
        var path = "/tmp/tiny_spec_dflash_zero_" + which + ".gguf"
        if which == "ctx":
            build_draft_gguf(path, mask_token=63, context_length=0)
        elif which == "hidden":
            build_draft_gguf(path, mask_token=63, hidden=0)
        else:
            build_draft_gguf(path, mask_token=63, ffn_hidden=0)
        var refused = False
        var named = False
        try:
            _ = load_dflash_config(parse_gguf(path))
        except e:
            refused = String(e).find("spec_dflash_bad_metadata") != -1
            named = String(e).find(key) != -1
        assert_true(refused, "zero " + key + " must refuse by name")
        assert_true(named, "zero refusal must name " + key)


def test_config_missing_arch_refuses_and_names_key() raises:
    # Cycle-2 fix G057: a GGUF with no metadata at all
    # refuses spec_dflash_missing_metadata naming
    # general.architecture; with MOJO_ENGINE_DEBUG=1 the
    # same refusal is emitted on the diag seam first as a
    # [mojo_engine][spec.dflash_config] line (verified from
    # the seam-on run output in the fix record).
    var b = List[UInt8]()
    _put_u32(b, 0x46554747)
    _put_u32(b, 3)
    _put_u64(b, 0)
    _put_u64(b, 0)
    while len(b) % 32 != 0:
        b.append(UInt8(0))
    var path = "/tmp/tiny_spec_dflash_noarch.gguf"
    var f = open(path, "w")
    f.write_bytes(b)
    f.close()
    try:
        _ = load_dflash_config(parse_gguf(path))
        assert_true(False, "missing architecture must refuse")
    except e:
        assert_true(
            String(e).find("spec_dflash_missing_metadata") != -1,
            "missing-arch refusal names itself",
        )
        assert_true(
            String(e).find("general.architecture") != -1,
            "missing-arch refusal names the key",
        )


def test_config_nonfinite_scalars_refuse() raises:
    # Cycle-1 fix T24: NaN and +Inf rope bases and RMS
    # epsilons refuse by name. The old comparisons
    # (base <= 1, eps <= 0) are false for NaN, so
    # non-finite values sailed through checks whose
    # messages claimed finiteness.
    var nan = Float32(0.0) / Float32(0.0)
    var inf = Float32(1.0) / Float32(0.0)
    var cases = List[Tuple[String, Float32, Float32, String]]()
    cases.append(("nanrope", nan, Float32(1.0e-5), "dflash.rope.freq_base"))
    cases.append(("infrope", inf, Float32(1.0e-5), "dflash.rope.freq_base"))
    cases.append(
        ("naneps", Float32(500000.0), nan, "layer_norm_rms_epsilon")
    )
    cases.append(
        ("infeps", Float32(500000.0), inf, "layer_norm_rms_epsilon")
    )
    for i in range(len(cases)):
        var path = "/tmp/tiny_spec_dflash_" + cases[i][0] + ".gguf"
        build_draft_gguf(
            path,
            mask_token=3,
            rope_base=cases[i][1],
            rms_eps=cases[i][2],
        )
        var refused = String("")
        try:
            _ = load_dflash_config(parse_gguf(path))
        except e:
            refused = String(e)
        assert_true(
            refused.find("spec_dflash_bad_metadata") != -1,
            cases[i][0] + " must refuse as bad metadata, got: " + refused,
        )
        assert_true(
            refused.find(cases[i][3]) != -1,
            cases[i][0] + " refusal must name its key, got: " + refused,
        )


# ---------------------------------------------------------------
# The seam: a token-only mock source (the Medusa plug shape).
# ---------------------------------------------------------------


struct MockHeadsSource(DraftSource, Movable):
    """A stateless heads-style source: proposes successors of
    the pending token from a fixed table, ignores captures
    (the trait default), and counts commits. It exists to
    prove the seam's shape, not to draft well."""

    var vocab: Int
    var committed: Int
    var commits_seen: Int

    def __init__(out self, vocab: Int):
        self.vocab = vocab
        self.committed = 0
        self.commits_seen = 0

    def mode_name(self) -> String:
        return String("mock-heads")

    def max_depth(self) -> Int:
        return 3

    def propose_block(
        mut self, pending: Int, n: Int
    ) raises -> List[Int]:
        var out = List[Int]()
        var want = n if n < self.max_depth() else self.max_depth()
        for i in range(want):
            out.append((pending + i + 1) % self.vocab)
        return out^

    def propose_sampled(
        mut self, pending: Int, n: Int, temperature: Float32, mut rng: SpecRng
    ) raises -> Tuple[List[Int], List[Float32]]:
        var tokens = self.propose_block(pending, n)
        var dists = List[Float32]()
        for i in range(len(tokens)):
            for v in range(self.vocab):
                dists.append(
                    Float32(1.0) if v == tokens[i] else Float32(0.0)
                )
        return (tokens^, dists^)

    def commit(mut self, tokens: List[Int]) raises:
        self.committed += len(tokens)
        self.commits_seen += 1

    def committed_len(self) -> Int:
        return self.committed


def _drive_source[S: DraftSource](mut source: S) raises -> List[Int]:
    """Trait-generic driver: the exact calls the session
    makes, in session order (captures, propose, commit)."""
    var captures = List[Float32]()
    captures.append(Float32(0.0))
    source.note_captures(0, captures, 1)
    var proposal = source.propose_block(10, 3)
    source.commit(proposal.copy())
    return proposal^


def test_seam_carries_a_second_source_shape() raises:
    var source = MockHeadsSource(64)
    var proposal = _drive_source(source)
    assert_equal(len(proposal), 3)
    assert_equal(proposal[0], 11)
    assert_equal(proposal[2], 13)
    assert_equal(source.mode_name(), String("mock-heads"))
    assert_equal(source.max_depth(), 3)
    assert_equal(source.committed_len(), 3)
    assert_equal(source.commits_seen, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
