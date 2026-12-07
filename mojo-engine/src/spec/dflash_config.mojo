# dflash_config.mojo - the DFlash draft architecture,
# parsed from GGUF metadata (Wave PL-SPEC).
#
# Mirror of crates/dflash/src/config.rs: every value comes
# from the file under its `dflash`-prefixed keys (plus the
# `general` and `tokenizer` blocks); nothing is defaulted
# silently. A missing required key refuses BY NAME
# (spec_dflash_missing_metadata + the key). The two optional
# keys keep the reference meanings: dflash.attention.causal
# absent means the draft's block attention is NON-causal
# (llama.cpp reads it with a false default), and
# dflash.hidden_act absent means silu; any other activation
# refuses as spec_dflash_unsupported_feature.
#
# Measured reference values (the real draft file,
# dflash-Muse-Glimmer-30B-Q4_K_M.gguf, census 2026-10-30 in
# the Rust crate): 5 layers, hidden 6656, FFN 19968, 32 Q
# heads over 8 KV heads, key/value length 128, RoPE base
# 500000, RMS eps 1e-5, block size 16, target layers
# [2, 14, 26, 38, 50], sliding window 2048 all-true pattern,
# mask token 201818, vocab 202048, context 131072. The
# conditioning width is therefore 5 * 6656 = 33280, derived
# at load from fc.weight's shape (dflash_model), never
# assumed here.

from std.math import isinf, isnan

from diag import log_debug
from telemetry import emit_span_oneshot
from gguf.loader import GgufFile

comptime DFLASH_ARCHITECTURE = "dflash"

comptime KEY_ARCHITECTURE = "general.architecture"
comptime KEY_NAME = "general.name"
comptime KEY_BLOCK_COUNT = "dflash.block_count"
comptime KEY_CONTEXT_LENGTH = "dflash.context_length"
comptime KEY_HIDDEN = "dflash.embedding_length"
comptime KEY_FFN_HIDDEN = "dflash.feed_forward_length"
comptime KEY_Q_HEADS = "dflash.attention.head_count"
comptime KEY_KV_HEADS = "dflash.attention.head_count_kv"
comptime KEY_KEY_LENGTH = "dflash.attention.key_length"
comptime KEY_VALUE_LENGTH = "dflash.attention.value_length"
comptime KEY_ROPE_FREQ_BASE = "dflash.rope.freq_base"
comptime KEY_RMS_EPS = "dflash.attention.layer_norm_rms_epsilon"
comptime KEY_BLOCK_SIZE = "dflash.block_size"
comptime KEY_TARGET_LAYERS = "dflash.target_layers"
comptime KEY_SLIDING_WINDOW = "dflash.attention.sliding_window"
comptime KEY_SLIDING_PATTERN = "dflash.attention.sliding_window_pattern"
comptime KEY_CAUSAL = "dflash.attention.causal"
comptime KEY_HIDDEN_ACT = "dflash.hidden_act"
comptime KEY_MASK_TOKEN = "tokenizer.ggml.mask_token_id"
comptime KEY_VOCAB_TOKENS = "tokenizer.ggml.tokens"


struct DflashConfig(Copyable, Movable):
    """Architecture parameters for one DFlash draft model,
    all read from its GGUF metadata."""

    var name: String
    var block_count: Int
    var context_length: Int
    var hidden: Int
    var ffn_hidden: Int
    var q_heads: Int
    var kv_heads: Int
    var key_length: Int
    var value_length: Int
    var rope_freq_base: Float32
    var rms_eps: Float32
    var block_size: Int
    var target_layers: List[Int]
    var sliding_window: Int
    var sliding_pattern: List[Bool]
    var causal_attention: Bool
    var mask_token_id: Int
    var vocab_size: Int

    def __init__(
        out self,
        name: String,
        block_count: Int,
        context_length: Int,
        hidden: Int,
        ffn_hidden: Int,
        q_heads: Int,
        kv_heads: Int,
        key_length: Int,
        value_length: Int,
        rope_freq_base: Float32,
        rms_eps: Float32,
        block_size: Int,
        var target_layers: List[Int],
        sliding_window: Int,
        var sliding_pattern: List[Bool],
        causal_attention: Bool,
        mask_token_id: Int,
        vocab_size: Int,
    ):
        self.name = name
        self.block_count = block_count
        self.context_length = context_length
        self.hidden = hidden
        self.ffn_hidden = ffn_hidden
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.key_length = key_length
        self.value_length = value_length
        self.rope_freq_base = rope_freq_base
        self.rms_eps = rms_eps
        self.block_size = block_size
        self.target_layers = target_layers^
        self.sliding_window = sliding_window
        self.sliding_pattern = sliding_pattern^
        self.causal_attention = causal_attention
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size

    def q_width(self) -> Int:
        return self.q_heads * self.key_length

    def k_width(self) -> Int:
        return self.kv_heads * self.key_length

    def v_width(self) -> Int:
        return self.kv_heads * self.value_length

    def attn_out_width(self) -> Int:
        return self.q_heads * self.value_length

    def gqa_group(self) -> Int:
        return self.q_heads // self.kv_heads

    def max_drafts(self) -> Int:
        """The block's first position is the anchor, which is
        not a draft."""
        return self.block_size - 1

    def is_sliding(self, layer: Int) -> Bool:
        if layer < 0 or layer >= len(self.sliding_pattern):
            return False
        return self.sliding_pattern[layer]


def _missing(key: String) -> Error:
    # Cycle-2 fix G057: every refusal in this module emits
    # on the diag seam (phase spec.dflash_config) with the
    # same name and text the Error carries, before the
    # raise at the call site.
    _ = log_debug(
        "spec.dflash_config",
        "spec_dflash_missing_metadata: draft file has no " + key,
    )
    return Error(
        "spec_dflash_missing_metadata: draft file has no " + key
    )


def _invalid(key: String, detail: String) -> Error:
    _ = log_debug(
        "spec.dflash_config",
        "spec_dflash_bad_metadata: " + key + ": " + detail,
    )
    return Error(
        "spec_dflash_bad_metadata: " + key + ": " + detail
    )


def _required_u32(gf: GgufFile, key: String) raises -> Int:
    if not gf.has_metadata(key):
        raise _missing(key)
    return Int(gf.get_u32(key))


def _required_f32(gf: GgufFile, key: String) raises -> Float32:
    if not gf.has_metadata(key):
        raise _missing(key)
    return gf.get_f32(key)


def load_dflash_config(gf: GgufFile) raises -> DflashConfig:
    """Parse a DflashConfig from GGUF metadata. Fails loud
    on the first missing or impossible value; see the module
    header."""
    if not gf.has_metadata(KEY_ARCHITECTURE):
        raise _missing(KEY_ARCHITECTURE)
    var arch = gf.get_string(KEY_ARCHITECTURE)
    if arch != DFLASH_ARCHITECTURE:
        _ = emit_span_oneshot("load_dflash_config")
        _ = log_debug(
            "spec.dflash_config",
            "spec_dflash_arch_mismatch: draft architecture is '"
            + arch
            + "', expected 'dflash'",
        )
        raise Error(
            "spec_dflash_arch_mismatch: draft architecture is '"
            + arch
            + "', expected 'dflash'"
        )
    if gf.has_metadata(KEY_HIDDEN_ACT):
        var act = gf.get_string(KEY_HIDDEN_ACT)
        if act != "silu":
            _ = log_debug(
                "spec.dflash_config",
                "spec_dflash_unsupported_feature: "
                + KEY_HIDDEN_ACT
                + " is '"
                + act
                + "'; this module implements silu (the"
                + " reference graph's SwiGLU path)",
            )
            raise Error(
                "spec_dflash_unsupported_feature: "
                + KEY_HIDDEN_ACT
                + " is '"
                + act
                + "'; this module implements silu (the"
                + " reference graph's SwiGLU path)"
            )
    var block_count = _required_u32(gf, KEY_BLOCK_COUNT)
    if block_count == 0:
        raise _invalid(KEY_BLOCK_COUNT, "block_count is zero")
    var q_heads = _required_u32(gf, KEY_Q_HEADS)
    var kv_heads = _required_u32(gf, KEY_KV_HEADS)
    if q_heads == 0 or kv_heads == 0:
        raise _invalid(KEY_KV_HEADS, "head counts must be at least 1")
    if q_heads % kv_heads != 0:
        raise _invalid(
            KEY_KV_HEADS,
            "query head count is not a whole multiple of the KV"
            " head count, so grouped-query grouping is impossible",
        )
    var key_length = _required_u32(gf, KEY_KEY_LENGTH)
    if key_length < 2 or key_length % 2 != 0:
        raise _invalid(
            KEY_KEY_LENGTH,
            "key length must be even and at least 2 for RoPE pairing",
        )
    var value_length = _required_u32(gf, KEY_VALUE_LENGTH)
    if value_length == 0:
        raise _invalid(KEY_VALUE_LENGTH, "value length is zero")
    var block_size = _required_u32(gf, KEY_BLOCK_SIZE)
    if block_size == 0:
        raise _invalid(KEY_BLOCK_SIZE, "block_size is zero")

    if not gf.has_metadata(KEY_TARGET_LAYERS):
        raise _missing(KEY_TARGET_LAYERS)
    var n_layers = gf.metadata_array_len(KEY_TARGET_LAYERS)
    if n_layers == 0:
        raise _invalid(
            KEY_TARGET_LAYERS,
            "target layer list is empty; the draft would have"
            " no conditioning input",
        )
    var target_layers = List[Int](capacity=n_layers)
    for i in range(n_layers):
        var layer = Int(gf.metadata_array_u64(KEY_TARGET_LAYERS, i))
        for j in range(len(target_layers)):
            if target_layers[j] == layer:
                raise _invalid(
                    KEY_TARGET_LAYERS,
                    "target layer list contains a duplicate; each"
                    " named layer is concatenated once",
                )
        target_layers.append(layer)

    if not gf.has_metadata(KEY_SLIDING_PATTERN):
        raise _missing(KEY_SLIDING_PATTERN)
    var n_pattern = gf.metadata_array_len(KEY_SLIDING_PATTERN)
    if n_pattern != block_count:
        raise _invalid(
            KEY_SLIDING_PATTERN,
            "sliding window pattern length "
            + String(n_pattern)
            + " does not equal the block count "
            + String(block_count),
        )
    var sliding_pattern = List[Bool](capacity=n_pattern)
    for i in range(n_pattern):
        sliding_pattern.append(
            gf.metadata_array_bool(KEY_SLIDING_PATTERN, i)
        )
    var sliding_window = _required_u32(gf, KEY_SLIDING_WINDOW)
    var any_sliding = False
    for i in range(len(sliding_pattern)):
        if sliding_pattern[i]:
            any_sliding = True
    if any_sliding and sliding_window == 0:
        raise _invalid(
            KEY_SLIDING_WINDOW,
            "pattern marks sliding layers but the sliding window is zero",
        )

    # Causal flag: the reference reads a string "true"/"false"
    # or a bool; absent means false (non-causal block
    # attention), the reference default.
    var causal = False
    if gf.has_metadata(KEY_CAUSAL):
        var is_string_form = True
        var text = String("")
        try:
            text = gf.get_string(KEY_CAUSAL)
        except:
            is_string_form = False
        if is_string_form:
            if text == "true":
                causal = True
            elif text == "false":
                causal = False
            else:
                raise _invalid(
                    KEY_CAUSAL,
                    "causal flag is the string '"
                    + text
                    + "', expected 'true' or 'false'",
                )
        else:
            try:
                causal = gf.get_bool(KEY_CAUSAL)
            except:
                raise _invalid(
                    KEY_CAUSAL,
                    "causal flag is neither a 'true'/'false' string"
                    " nor a bool",
                )

    var rope_freq_base = _required_f32(gf, KEY_ROPE_FREQ_BASE)
    if (
        isnan(rope_freq_base)
        or isinf(rope_freq_base)
        or rope_freq_base <= Float32(1.0)
    ):
        raise _invalid(
            KEY_ROPE_FREQ_BASE,
            "rope frequency base must be finite and greater than 1",
        )
    var rms_eps = _required_f32(gf, KEY_RMS_EPS)
    if isnan(rms_eps) or isinf(rms_eps) or rms_eps <= Float32(0.0):
        raise _invalid(
            KEY_RMS_EPS, "rms epsilon must be finite and greater than 0"
        )
    if not gf.has_metadata(KEY_VOCAB_TOKENS):
        raise _missing(KEY_VOCAB_TOKENS)
    var vocab_size = gf.metadata_array_len(KEY_VOCAB_TOKENS)
    if vocab_size == 0:
        raise _invalid(KEY_VOCAB_TOKENS, "vocabulary is empty")
    var mask_token_id = _required_u32(gf, KEY_MASK_TOKEN)
    if mask_token_id >= vocab_size:
        raise _invalid(
            KEY_MASK_TOKEN, "mask token id is outside the vocabulary"
        )
    var name = String("")
    if gf.has_metadata(KEY_NAME):
        name = gf.get_string(KEY_NAME)
    var context_length = _required_u32(gf, KEY_CONTEXT_LENGTH)
    if context_length == 0:
        raise _invalid(KEY_CONTEXT_LENGTH, "context_length is zero")
    var hidden_len = _required_u32(gf, KEY_HIDDEN)
    if hidden_len == 0:
        raise _invalid(KEY_HIDDEN, "embedding_length is zero")
    var ffn_len = _required_u32(gf, KEY_FFN_HIDDEN)
    if ffn_len == 0:
        raise _invalid(KEY_FFN_HIDDEN, "feed_forward_length is zero")
    return DflashConfig(
        name,
        block_count,
        context_length,
        hidden_len,
        ffn_len,
        q_heads,
        kv_heads,
        key_length,
        value_length,
        rope_freq_base,
        rms_eps,
        block_size,
        target_layers^,
        sliding_window,
        sliding_pattern^,
        causal,
        mask_token_id,
        vocab_size,
    )
