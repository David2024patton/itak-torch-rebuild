# model.mojo - the Glimmer transformer forward, Lane B3 (CPU path).
#
# Semantic reference (Rust, branch main), read before this file:
#   crates/muse-glimmer/src/model.rs forward_rows / finish_last
#   (the ONLY correct step order; mirrored statement by statement
#   below), crates/muse-glimmer/src/config.rs (metadata keys),
#   crates/muse-glimmer/src/layer.rs derive_layer_pattern (the
#   file's sliding_window_pattern bool array wins; the %4==3
#   pattern is the fallback), crates/muse-glimmer/src/weights.rs
#   (the 14 per-layer tensor suffixes), crates/cpu-compute (RoPE
#   at write time: the cache holds ROTATED K; attn_gate =
#   attn_out * sigmoid(gate); POST_NORM_EPS 1e-8).
#
# Shape of the computation: the Wave A GEMV CPU twins are
# single-vector GEMVs, so a forward over N positions is N
# per-position steps. step() runs ONE token at ONE absolute
# position through embedding, all layers, and returns the final
# hidden row; forward_rows() is the step loop. B4's generate()
# drives prefill through the ForwardModel adapter at the bottom
# of this file. There is no batched prefill in Wave B.
#
# Weight bytes are CACHED in the model at construction (every
# tensor read once through the Wave A loader's staged reads).
# The loader serves bytes per call; re-reading a 74 MB FFN
# tensor from disk for every token would dominate even this
# correctness wave's runtimes. Memory cost is the file's own
# size (~17 GB for Glimmer) held as host lists; stated plainly
# so the serving wave can revisit it.
#
# RoPE decision (coordinator, mirroring the Rust CPU path):
# sliding layers rotate Q and K at the position BEFORE the K
# row is appended; the cache holds rotated K; attention runs
# through attention_cpu_rotated_cache. Globals never rotate.
#
# RUNG-1 FINDING (2026-11-07, coordinator), RESOLVED same
# day: the sliding tiny fixture (window 4, positions 0..2,
# never wraps) diverged from the Float64 reference at
# max_rel 4.37 while the global fixture matched at 5.8e-05.
# Root cause: this file rotated q itself AND passed it to
# attention_cpu_rotated_cache, which rotates the raw q row
# internally (its docstring says so) -- a double rotation.
# Fix: q passes raw; only K rotates here, at write time.
#
# Named refusals: model_missing_metadata, model_bad_metadata,
# model_pattern_mismatch, model_missing_tensor,
# model_unsupported_dtype, model_bad_shape, model_bad_token.

from std.math import exp

from diag import log_debug
from gguf.loader import GgufFile, parse_gguf, f32_from_bits, ggml_type_name
from kv.cache import KvCache, LayerKind, glimmer_layer_pattern
from attention.attention import (
    attention_cpu_rotated_cache,
    attention_cpu_rotated_cache_tabled,
    ROPE_NONE,
)
from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.f32_gemv.f32_gemv import f32_gemv_cpu, f16_gemv_cpu
from config.kernels import DEFAULT_DEQUANT_IQ_GRID, DEFAULT_IQ_TABLES_DIR
from config.model import DEFAULT_ROPE_ANGLE_SOURCE
from kernels.dequant.dequant import (
    q4k_element_list,
    q6k_element_list,
    q5k_element_list,
    read_f16_list,
    dequantize_tensor_tabled,
    is_tabled_iq,
)
from kernels.iq.tables import IqTables, load_iq_tables
from ops.rms_norm import rms_norm_cpu, rms_norm_plain_cpu
from ops.rope import RopeAngleTable, rope_cpu, rope_cpu_tabled
from ops.swiglu import swiglu_cpu
from ops.final_logit import final_logit_cpu
from ops.residual import residual_add_cpu
from generate.generate import ForwardModel

comptime POST_NORM_EPS = Float32(1.0e-8)

# ggml type ids (see gguf/loader.mojo ggml_type_name).
comptime DT_F32 = 0
comptime DT_F16 = 1
comptime DT_Q4_K = 12
comptime DT_Q5_K = 13
comptime DT_Q6_K = 14


def _decodes_at_load(type_id: Int) -> Bool:
    """True for the DECODE arm of the coverage table (Wave H4,
    grid IQ added 2026-12-02): types with a whole-tensor
    dequantizer in kernels/dequant (dequantize_tensor /
    dequantize_tensor_tabled) but no native kernel here. A
    slot of one of these types is decoded to F32 values once
    at load and executed through the F32 path; its stored
    bytes are kept for residency accounting. The tabled IQ
    types (the seven grid types plus IQ4_XS) are in this
    set but gated by the MOJO_ENGINE_DEQUANT_IQ_GRID
    switch in _load_slot: with the switch off they load as
    bytes only and refuse BY NAME at compute
    (model_unsupported_dtype, naming the type), the exact
    pre-decoder behavior. Types in neither this set nor
    the native set (Q8_K, MXFP4) take that same bytes-only
    path unconditionally."""
    return (
        type_id == 30  # BF16
        or type_id == 8  # Q8_0
        or type_id == 10  # Q2_K
        or type_id == 11  # Q3_K
        or type_id == 2  # Q4_0
        or type_id == 3  # Q4_1
        or type_id == 6  # Q5_0
        or type_id == 7  # Q5_1
        or type_id == 9  # Q8_1
        or type_id == 20  # IQ4_NL
        or type_id == 24  # I8
        or type_id == 25  # I16
        or type_id == 26  # I32
        or type_id == 27  # I64
        or type_id == 28  # F64
        or type_id == 16  # IQ2_XXS (grid, switch-gated)
        or type_id == 17  # IQ2_XS (grid, switch-gated)
        or type_id == 18  # IQ3_XXS (grid, switch-gated)
        or type_id == 19  # IQ1_S (grid, switch-gated)
        or type_id == 21  # IQ3_S (grid, switch-gated)
        or type_id == 22  # IQ2_S (grid, switch-gated)
        or type_id == 29  # IQ1_M (grid, switch-gated)
        or type_id == 23  # IQ4_XS (tabled, switch-gated)
    )


def _empty_iq_tables() -> IqTables:
    """An unloaded IqTables: safe to pass to the tabled
    dispatcher for any non-tabled type (it is only read
    for tabled types, and tabled types only reach the
    dispatcher when the tables were actually loaded)."""
    return IqTables(
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
    )

comptime LAYER_SUFFIX_COUNT = 14


def layer_suffix(i: Int) raises -> String:
    """The 14 per-layer tensor suffixes, weights.rs order."""
    if i == 0:
        return "attn_norm.weight"
    if i == 1:
        return "attn_q.weight"
    if i == 2:
        return "attn_k.weight"
    if i == 3:
        return "attn_v.weight"
    if i == 4:
        return "attn_q_norm.weight"
    if i == 5:
        return "attn_k_norm.weight"
    if i == 6:
        return "attn_output.weight"
    if i == 7:
        return "attn_gate.weight"
    if i == 8:
        return "post_attention_norm.weight"
    if i == 9:
        return "ffn_norm.weight"
    if i == 10:
        return "ffn_gate.weight"
    if i == 11:
        return "ffn_up.weight"
    if i == 12:
        return "ffn_down.weight"
    if i == 13:
        return "post_ffw_norm.weight"
    raise Error("model_bad_shape: layer suffix index " + String(i))


def _sigmoid(v: Float32) -> Float32:
    """Branch-stable sigmoid, the cpu-compute shape."""
    if v >= Float32(0.0):
        return Float32(1.0) / (Float32(1.0) + exp(-v))
    var e = exp(v)
    return e / (Float32(1.0) + e)


def _bytes_to_f32(w: List[UInt8]) raises -> List[Float32]:
    if len(w) % 4 != 0:
        raise Error(
            "model_bad_shape: F32 tensor byte length "
            + String(len(w))
            + " is not a multiple of 4"
        )
    var out = List[Float32](capacity=len(w) // 4)
    out.resize(len(w) // 4, Float32(0.0))
    for i in range(len(out)):
        var bits = (
            UInt32(w[4 * i])
            | (UInt32(w[4 * i + 1]) << 8)
            | (UInt32(w[4 * i + 2]) << 16)
            | (UInt32(w[4 * i + 3]) << 24)
        )
        out[i] = f32_from_bits(bits)
    return out^


def _q4k_element(w: List[UInt8], sb_off: Int, within: Int) -> Float32:
    """One Q4_K element. Cycle-1 fix L161: this was a
    private copy of the shared decode; it now routes
    through kernels/dequant.mojo's q4k_element_list,
    the one home (kept as a thin local name for this
    module's existing call sites)."""
    return q4k_element_list(w, sb_off, within)


struct ModelConfig(Copyable, Movable):
    var hidden: Int
    var ffn: Int
    var layers: Int
    var q_heads: Int
    var kv_heads: Int
    var head_dim: Int
    var vocab: Int
    var context_len: Int
    var window: Int
    var rms_eps: Float32
    var rope_base: Float32
    var rope_base_swa: Float32
    var logit_scale: Float32
    var logit_softcap: Float32
    var kinds: List[LayerKind]

    def __init__(
        out self,
        hidden: Int,
        ffn: Int,
        layers: Int,
        q_heads: Int,
        kv_heads: Int,
        head_dim: Int,
        vocab: Int,
        context_len: Int,
        window: Int,
        rms_eps: Float32,
        rope_base: Float32,
        rope_base_swa: Float32,
        logit_scale: Float32,
        logit_softcap: Float32,
        var kinds: List[LayerKind],
    ):
        self.hidden = hidden
        self.ffn = ffn
        self.layers = layers
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.vocab = vocab
        self.context_len = context_len
        self.window = window
        self.rms_eps = rms_eps
        self.rope_base = rope_base
        self.rope_base_swa = rope_base_swa
        self.logit_scale = logit_scale
        self.logit_softcap = logit_softcap
        self.kinds = kinds^


def load_model_config(gf: GgufFile) raises -> ModelConfig:
    """Read the model config from GGUF metadata, GlimmerConfig's
    mirror. Refuses by name on missing or implausible values."""
    var arch = gf.architecture()
    if arch != "muse-glimmer":
        raise Error(
            "model_bad_metadata: general.architecture is '"
            + arch
            + "', this engine serves muse-glimmer"
        )
    var layers = Int(gf.get_u32("muse-glimmer.block_count"))
    var context_len = Int(gf.get_u32("muse-glimmer.context_length"))
    var hidden = Int(gf.get_u32("muse-glimmer.embedding_length"))
    var ffn = Int(gf.get_u32("muse-glimmer.feed_forward_length"))
    var q_heads = Int(gf.get_u32("muse-glimmer.attention.head_count"))
    var kv_heads = Int(gf.get_u32("muse-glimmer.attention.head_count_kv"))
    var key_len = Int(gf.get_u32("muse-glimmer.attention.key_length"))
    var val_len = Int(gf.get_u32("muse-glimmer.attention.value_length"))
    if key_len != val_len:
        raise Error(
            "model_bad_metadata: key_length "
            + String(key_len)
            + " != value_length "
            + String(val_len)
            + "; one head_dim cannot serve both"
        )
    if layers <= 0 or layers > 4096:
        raise Error(
            "model_bad_metadata: block_count " + String(layers) + " implausible"
        )
    if hidden <= 0 or ffn <= 0 or q_heads <= 0 or kv_heads <= 0 or key_len <= 0:
        raise Error("model_bad_metadata: a model dimension is not positive")
    if q_heads % kv_heads != 0:
        raise Error(
            "model_bad_metadata: head_count not divisible by head_count_kv"
        )
    var window = Int(gf.get_u32("muse-glimmer.attention.sliding_window"))
    if window <= 0 or window > context_len:
        raise Error(
            "model_bad_metadata: sliding_window "
            + String(window)
            + " outside 1..context_length"
        )
    var rms_eps = gf.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon")
    var rope_base = gf.get_f32("muse-glimmer.rope.freq_base")
    var rope_base_swa = rope_base
    if gf.has_metadata("muse-glimmer.rope.freq_base_swa"):
        rope_base_swa = gf.get_f32("muse-glimmer.rope.freq_base_swa")
    var logit_softcap = gf.get_f32("muse-glimmer.final_logit_softcapping")
    var logit_scale = gf.get_f32("muse-glimmer.logit_scale")
    var vocab = gf.metadata_array_len("tokenizer.ggml.tokens")

    # Layer pattern: the file's bool array wins (true = sliding),
    # exactly derive_layer_pattern; absent means the %4==3 rule.
    var kinds = List[LayerKind]()
    if gf.has_metadata("muse-glimmer.attention.sliding_window_pattern"):
        var n = gf.metadata_array_len(
            "muse-glimmer.attention.sliding_window_pattern"
        )
        if n != layers:
            raise Error(
                "model_pattern_mismatch: sliding_window_pattern has "
                + String(n)
                + " entries, block_count is "
                + String(layers)
            )
        for i in range(layers):
            var is_swa = gf.metadata_array_bool(
                "muse-glimmer.attention.sliding_window_pattern", i
            )
            if is_swa:
                kinds.append(LayerKind.make_windowed(window))
            else:
                kinds.append(LayerKind.make_global())
        # Cross-check against the derived Glimmer pattern: the
        # real file's array and the rule agree; a disagreement on
        # a 52-layer file names a file this engine has not
        # verified, so refuse rather than guess.
        if layers == 52:
            var derived = glimmer_layer_pattern()
            for i in range(layers):
                if kinds[i].is_global != derived[i].is_global:
                    raise Error(
                        "model_pattern_mismatch: file pattern layer "
                        + String(i)
                        + " disagrees with the derived Glimmer pattern"
                    )
    else:
        for i in range(layers):
            if i % 4 == 3:
                kinds.append(LayerKind.make_global())
            else:
                kinds.append(LayerKind.make_windowed(window))
    return ModelConfig(
        hidden,
        ffn,
        layers,
        q_heads,
        kv_heads,
        key_len,
        vocab,
        context_len,
        window,
        rms_eps,
        rope_base,
        rope_base_swa,
        logit_scale,
        logit_softcap,
        kinds^,
    )


struct TensorSlot(Copyable, Movable):
    var name: String
    var type_id: Int
    var rows: Int
    var cols: Int
    var bytes: List[UInt8]
    var values: List[Float32]

    def __init__(
        out self,
        name: String,
        type_id: Int,
        rows: Int,
        cols: Int,
        var bytes: List[UInt8],
        var values: List[Float32],
    ):
        self.name = name
        self.type_id = type_id
        self.rows = rows
        self.cols = cols
        self.bytes = bytes^
        self.values = values^


struct GlimmerModel(Movable):
    var cfg: ModelConfig
    var embd: TensorSlot
    var final_norm: List[Float32]
    var output: TensorSlot
    var layer_weights: List[TensorSlot]
    var cache: KvCache
    var capture_enabled: Bool
    var capture_layer: Int
    var capture_in: List[Float32]
    var capture_out: List[Float32]
    var capture_embed: List[Float32]
    # Wave PL-SPEC: multi-layer layer-INPUT capture for the
    # speculative verify/prefill forwards. Empty (the default
    # and the state outside forward_block_capturing) means
    # step() records nothing and the path is unchanged; the
    # block forward sets it for its own duration and clears
    # it before returning. Captures land row-major
    # [row][layer][hidden] in multi_captures and are
    # transposed to [layer][row][hidden] by the block
    # forward before they are handed out.
    var multi_capture_layers: List[Int]
    var multi_captures: List[Float32]
    # RoPE angle source (cycle-2 fix G359): the resolved
    # MOJO_ENGINE_ROPE_ANGLE_SOURCE and the caller-owned
    # angle table the `table` source reads. The table is
    # built for the SWA base (the only base layer_step
    # rotates with) and the model's head_dim; under the
    # standing `compute` source it is never touched.
    var rope_angle_source: String
    var rope_angle_table: RopeAngleTable

    def __init__(
        out self,
        var cfg: ModelConfig,
        var gf: GgufFile,
        iq_grid_decode: Bool = DEFAULT_DEQUANT_IQ_GRID,
        iq_tables_dir: String = DEFAULT_IQ_TABLES_DIR,
        rope_angle_source: String = DEFAULT_ROPE_ANGLE_SOURCE,
    ) raises:
        self.cfg = cfg^
        self.rope_angle_source = rope_angle_source
        self.rope_angle_table = RopeAngleTable(
            self.cfg.head_dim, self.cfg.rope_base_swa
        )
        self.layer_weights = List[TensorSlot]()
        # IQ codebook tables: loaded once, here, only when
        # the file actually holds a tabled IQ tensor (grid
        # or IQ4_XS) AND the decode switch is on. A tables
        # failure refuses the load BY NAME (iq_tables_*)
        # instead of decoding on partial data. With the
        # switch off no tables are touched and tabled slots
        # keep the old behavior.
        var iq_tables = _empty_iq_tables()
        if iq_grid_decode:
            var needs_tables = False
            for i in range(len(gf.tensors)):
                if is_tabled_iq(gf.tensors[i].type_id):
                    needs_tables = True
                    break
            if needs_tables:
                iq_tables = load_iq_tables(iq_tables_dir)
        # Embedding + head first (also validates their presence).
        self.embd = Self._load_slot(
            gf, "token_embd.weight", iq_grid_decode, iq_tables
        )
        var out_info = gf.tensor_info("output.weight")
        _ = out_info
        self.output = Self._load_slot(
            gf, "output.weight", iq_grid_decode, iq_tables
        )
        var norm_bytes = gf.tensor_bytes("output_norm.weight")
        self.final_norm = _bytes_to_f32(norm_bytes)
        if len(self.final_norm) != self.cfg.hidden:
            raise Error(
                "model_bad_shape: output_norm.weight has "
                + String(len(self.final_norm))
                + " elements, hidden is "
                + String(self.cfg.hidden)
            )
        for layer in range(self.cfg.layers):
            for s in range(LAYER_SUFFIX_COUNT):
                var name = "blk." + String(layer) + "." + layer_suffix(s)
                self.layer_weights.append(
                    Self._load_slot(gf, name, iq_grid_decode, iq_tables)
                )
        self.cache = KvCache.new(
            self.cfg.kinds.copy(),
            self.cfg.kv_heads,
            self.cfg.head_dim,
            self.cfg.context_len,
        )
        self.capture_enabled = False
        self.capture_layer = -1
        self.capture_in = List[Float32]()
        self.capture_out = List[Float32]()
        self.capture_embed = List[Float32]()
        self.multi_capture_layers = List[Int]()
        self.multi_captures = List[Float32]()
        _ = log_debug(
            "model",
            "loaded layers="
            + String(self.cfg.layers)
            + " hidden="
            + String(self.cfg.hidden),
        )

    @staticmethod
    def open(path: String) raises -> GlimmerModel:
        var gf = parse_gguf(path)
        var cfg = load_model_config(gf)
        return GlimmerModel(cfg^, gf^)

    @staticmethod
    def open_configured(
        path: String,
        iq_grid_decode: Bool,
        iq_tables_dir: String,
        rope_angle_source: String = DEFAULT_ROPE_ANGLE_SOURCE,
    ) raises -> GlimmerModel:
        """open() with the grid IQ decode switch and tables
        directory from EngineConfig (the runners' entry:
        MOJO_ENGINE_DEQUANT_IQ_GRID / MOJO_ENGINE_IQ_TABLES_DIR),
        plus the RoPE angle source (cycle-2 fix G359:
        MOJO_ENGINE_ROPE_ANGLE_SOURCE).
        """
        var gf = parse_gguf(path)
        var cfg = load_model_config(gf)
        return GlimmerModel(
            cfg^, gf^, iq_grid_decode, iq_tables_dir, rope_angle_source
        )

    @staticmethod
    def _load_slot(
        gf: GgufFile,
        name: String,
        iq_grid_decode: Bool,
        iq_tables: IqTables,
    ) raises -> TensorSlot:
        if gf.find_tensor(name) == -1:
            raise Error("model_missing_tensor: " + name + " not in file")
        var info = gf.tensor_info(name)
        var bytes = gf.tensor_bytes(name)
        var rows = 1
        var cols = info.elements
        if len(info.dims) == 2:
            # GGUF dims are [cols, rows] (innermost first).
            cols = info.dims[0]
            rows = info.dims[1]
        elif len(info.dims) != 1:
            raise Error(
                "model_bad_shape: tensor "
                + name
                + " has "
                + String(len(info.dims))
                + " dims"
            )
        # Cycle-2 fix G234: the slot's rows*cols must equal
        # the header's element count; a header whose dims
        # disagree with its own count refuses here instead
        # of loading a slot whose shape lies downstream.
        if rows * cols != info.elements:
            raise Error(
                "model_bad_shape: tensor "
                + name
                + " dims give "
                + String(rows * cols)
                + " elements, header declares "
                + String(info.elements)
            )
        var values = List[Float32]()
        if info.type_id == DT_F32:
            values = _bytes_to_f32(bytes.copy())
        elif _decodes_at_load(info.type_id) and (
            iq_grid_decode or not is_tabled_iq(info.type_id)
        ):
            # Tabled IQ types reach the decoder only with
            # the switch on; with it off they fall through
            # with empty values, load as bytes only, and
            # refuse at compute exactly as they did before
            # the IQ decoders existed.
            values = dequantize_tensor_tabled(
                info.type_id,
                info.type_name(),
                bytes.copy(),
                info.elements,
                iq_tables,
                iq_grid_decode,
            )
        return TensorSlot(name, info.type_id, rows, cols, bytes^, values^)

    def slot(self, layer: Int, suffix_index: Int) -> TensorSlot:
        return self.layer_weights[
            layer * LAYER_SUFFIX_COUNT + suffix_index
        ].copy()

    def proj(self, slot: TensorSlot, x: List[Float32]) raises -> List[Float32]:
        """One GEMV by the slot's dtype: y = W x, W is [rows][cols]."""
        if len(x) != slot.cols:
            raise Error(
                "model_bad_shape: projection input has "
                + String(len(x))
                + " elements, "
                + slot.name
                + " expects "
                + String(slot.cols)
            )
        if slot.type_id == DT_Q4_K:
            return k1_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
        if slot.type_id == DT_Q6_K:
            return q6k_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
        if slot.type_id == DT_Q5_K:
            return q5k_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
        if slot.type_id == DT_F32:
            return f32_gemv_cpu(slot.values, x, slot.rows, slot.cols)
        if slot.type_id == DT_F16:
            return f16_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
        if len(slot.values) == slot.rows * slot.cols and len(slot.values) > 0:
            # DECODE arm (Wave H4): the slot was dequantized to
            # F32 values at load, so the F32 GEMV serves it.
            return f32_gemv_cpu(slot.values, x, slot.rows, slot.cols)
        raise Error(
            "model_unsupported_dtype: "
            + slot.name
            + " is "
            + ggml_type_name(slot.type_id)
            + " (ggml type id "
            + String(slot.type_id)
            + "), which this engine neither executes natively"
            + " nor decodes at load"
        )

    def embed_token(self, token: Int) raises -> List[Float32]:
        """One embedding row for token, any storage dtype."""
        if token < 0 or token >= self.cfg.vocab:
            raise Error(
                "model_bad_token: token "
                + String(token)
                + " outside vocab "
                + String(self.cfg.vocab)
            )
        var h = self.cfg.hidden
        var out = List[Float32](capacity=h)
        out.resize(h, Float32(0.0))
        if self.embd.type_id == DT_F32:
            for j in range(h):
                out[j] = self.embd.values[token * h + j]
            return out^
        if len(self.embd.values) == self.cfg.vocab * h:
            # DECODE arm (Wave H4): the embedding was
            # dequantized to F32 values at load.
            for j in range(h):
                out[j] = self.embd.values[token * h + j]
            return out^
        if self.embd.type_id == DT_F16:
            for j in range(h):
                out[j] = read_f16_list(self.embd.bytes, (token * h + j) * 2)
            return out^
        if self.embd.type_id == DT_Q4_K:
            var sb_bytes = 144
            var row_blocks = h // 256
            var row_bytes = row_blocks * sb_bytes
            var base = token * row_bytes
            for b in range(row_blocks):
                var sb_off = base + b * sb_bytes
                for w in range(256):
                    out[b * 256 + w] = _q4k_element(self.embd.bytes, sb_off, w)
            # Cycle-1 fix L22: the tail past the last full
            # super-block gathers from the row's partial
            # block instead of staying zero-filled.
            if h % 256 != 0:
                var tail_off = base + row_blocks * sb_bytes
                for w in range(h % 256):
                    out[row_blocks * 256 + w] = _q4k_element(
                        self.embd.bytes, tail_off, w
                    )
            return out^
        if self.embd.type_id == DT_Q6_K:
            var row_blocks6 = h // 256
            var row_bytes6 = row_blocks6 * 210
            var base6 = token * row_bytes6
            for b in range(row_blocks6):
                var sb6 = base6 + b * 210
                for w in range(256):
                    out[b * 256 + w] = q6k_element_list(self.embd.bytes, sb6, w)
            # Cycle-1 fix L22: the Q6_K tail, same rule.
            if h % 256 != 0:
                var tail_off6 = base6 + row_blocks6 * 210
                for w in range(h % 256):
                    out[row_blocks6 * 256 + w] = q6k_element_list(
                        self.embd.bytes, tail_off6, w
                    )
            return out^
        if self.embd.type_id == DT_Q5_K:
            var row_blocks5 = h // 256
            var row_bytes5 = row_blocks5 * 176
            var base5 = token * row_bytes5
            for b in range(row_blocks5):
                var sb5 = base5 + b * 176
                for w in range(256):
                    out[b * 256 + w] = q5k_element_list(self.embd.bytes, sb5, w)
            # Cycle-1 fix L22: the Q5_K tail, same rule.
            if h % 256 != 0:
                var tail_off5 = base5 + row_blocks5 * 176
                for w in range(h % 256):
                    out[row_blocks5 * 256 + w] = q5k_element_list(
                        self.embd.bytes, tail_off5, w
                    )
            return out^
        raise Error(
            "model_unsupported_dtype: token_embd.weight is "
            + ggml_type_name(self.embd.type_id)
            + " (ggml type id "
            + String(self.embd.type_id)
            + "), which this engine neither executes natively"
            + " nor decodes at load"
        )

    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        """One token at one absolute position through the whole
        stack; appends to the KV cache; returns the final
        hidden row. Mirrors forward_rows for rows == 1."""
        var cfg = self.cfg.copy()
        var x = self.embed_token(token_id)
        x = rms_norm_plain_cpu(x, cfg.rms_eps)
        if self.capture_enabled:
            self.capture_embed = x.copy()
        for layer in range(cfg.layers):
            if self.capture_enabled and layer == self.capture_layer:
                self.capture_in = x.copy()
            if len(self.multi_capture_layers) > 0:
                # PL-SPEC: x here is the layer's INPUT row
                # (the residual stream entering the layer),
                # exactly what DFlash conditioning consumes.
                for ci in range(len(self.multi_capture_layers)):
                    if self.multi_capture_layers[ci] == layer:
                        for j in range(len(x)):
                            self.multi_captures.append(x[j])
            x = self.layer_step(x, layer, position)
            if self.capture_enabled and layer == self.capture_layer:
                self.capture_out = x.copy()
        return x^

    def layer_step(
        mut self, x_in: List[Float32], layer: Int, position: Int
    ) raises -> List[Float32]:
        var cfg = self.cfg.copy()
        var kind = cfg.kinds[layer].copy()
        var residual = x_in.copy()
        var h = rms_norm_cpu(residual, self.slot(layer, 0).values, cfg.rms_eps)
        var q = self.proj(self.slot(layer, 1), h)
        var k = self.proj(self.slot(layer, 2), h)
        var v = self.proj(self.slot(layer, 3), h)
        # Per-head Q/K norms: each head_dim row against the
        # norm weight (Rust applies rms_norm over rows*heads
        # rows of head_dim; the norm weights are [head_dim]).
        q = Self._norm_rows(
            q, self.slot(layer, 4).values, cfg.head_dim, cfg.rms_eps
        )
        k = Self._norm_rows(
            k, self.slot(layer, 5).values, cfg.head_dim, cfg.rms_eps
        )
        var sliding = not kind.is_global
        var base = cfg.rope_base_swa if sliding else ROPE_NONE
        if sliding:
            # K rotates HERE (write time; the cache holds
            # rotated K, Rust-exact). Q does NOT rotate here:
            # attention_cpu_rotated_cache takes the RAW q row
            # and rotates it internally, exactly as its
            # docstring states. (Rung 1 caught this: rotating
            # q here too double-rotated it and the sliding
            # fixture diverged at max_rel 4.37.)
            var kpos = List[Int]()
            for _ in range(cfg.kv_heads):
                kpos.append(position)
            if self.rope_angle_source == "table":
                k = rope_cpu_tabled(
                    k, kpos, cfg.head_dim, base, self.rope_angle_table
                )
            else:
                k = rope_cpu(k, kpos, cfg.head_dim, base)
        self.cache.append(layer, k, v, position)
        # Gather the visible rows in position order, flat
        # [stored][kv_heads][head_dim] per head-major layout of
        # the cache rows (row = [kv_head][head_dim]).
        var first_vis = self.cache.first_visible_position(layer)
        var stored = self.cache.stored_len(layer)
        var keys = List[Float32](capacity=stored * cfg.kv_heads * cfg.head_dim)
        var values = List[Float32](
            capacity=stored * cfg.kv_heads * cfg.head_dim
        )
        for i in range(stored):
            var row_k = self.cache.key_row(layer, first_vis + i)
            var row_v = self.cache.value_row(layer, first_vis + i)
            for j in range(len(row_k)):
                keys.append(row_k[j])
            for j in range(len(row_v)):
                values.append(row_v[j])
        var attn: List[Float32]
        if self.rope_angle_source == "table":
            attn = attention_cpu_rotated_cache_tabled(
                q,
                keys,
                values,
                first_vis,
                stored,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                position,
                base,
                self.rope_angle_table,
            )
        else:
            attn = attention_cpu_rotated_cache(
                q,
                keys,
                values,
                first_vis,
                stored,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                position,
                base,
            )
        var gate = self.proj(self.slot(layer, 7), h)
        if len(gate) != len(attn):
            raise Error(
                "model_bad_shape: attn_gate row has "
                + String(len(gate))
                + " elements, attention output has "
                + String(len(attn))
            )
        for i in range(len(attn)):
            attn[i] = attn[i] * _sigmoid(gate[i])
        var out = self.proj(self.slot(layer, 6), attn)
        out = rms_norm_cpu(out, self.slot(layer, 8).values, POST_NORM_EPS)
        var after_attn = residual_add_cpu(residual, out)
        var residual2 = after_attn.copy()
        var h2 = rms_norm_cpu(
            residual2, self.slot(layer, 9).values, cfg.rms_eps
        )
        var gate_ffn = self.proj(self.slot(layer, 10), h2)
        var up_ffn = self.proj(self.slot(layer, 11), h2)
        var act = swiglu_cpu(gate_ffn, up_ffn)
        var ffn = self.proj(self.slot(layer, 12), act)
        ffn = rms_norm_cpu(ffn, self.slot(layer, 13).values, POST_NORM_EPS)
        return residual_add_cpu(residual2, ffn)

    @staticmethod
    def _norm_rows(
        x: List[Float32], weight: List[Float32], row_len: Int, eps: Float32
    ) raises -> List[Float32]:
        if len(x) % row_len != 0 or len(weight) != row_len:
            raise Error(
                "model_bad_shape: per-head norm over "
                + String(len(x))
                + " elements with row "
                + String(row_len)
                + " and weight "
                + String(len(weight))
            )
        var out = List[Float32](capacity=len(x))
        out.resize(len(x), Float32(0.0))
        var rows = len(x) // row_len
        for r in range(rows):
            var row = List[Float32](capacity=row_len)
            for j in range(row_len):
                row.append(x[r * row_len + j])
            var normed = rms_norm_cpu(row, weight, eps)
            for j in range(row_len):
                out[r * row_len + j] = normed[j]
        return out^

    def logits(self, hidden: List[Float32]) raises -> List[Float32]:
        """finish_last: final norm, lm_head, scale-then-softcap."""
        var cfg = self.cfg.copy()
        if len(hidden) != cfg.hidden:
            raise Error(
                "model_bad_shape: logits got hidden row of "
                + String(len(hidden))
                + ", hidden is "
                + String(cfg.hidden)
            )
        var normed = rms_norm_cpu(hidden, self.final_norm, cfg.rms_eps)
        var raw = self.proj(self.output.copy(), normed)
        return final_logit_cpu(raw, cfg.logit_scale, cfg.logit_softcap)

    def forward_rows(mut self, tokens: List[Int]) raises -> List[Float32]:
        """The step loop over a token list starting at the
        cache's next position; returns the LAST hidden row."""
        if len(tokens) == 0:
            raise Error("gpu_model_bad_shape: forward_rows batch is empty")
        var pos = self.cache.next_position(0)
        var hidden = List[Float32]()
        for i in range(len(tokens)):
            hidden = self.step(tokens[i], pos + i)
        return hidden^

    def cache_position(self) raises -> Int:
        """The committed cache position (positions forwarded
        and not rewound), the speculative loop's base."""
        return self.cache.next_position(0)

    def forward_block_capturing(
        mut self, tokens: List[Int], capture_layers: List[Int]
    ) raises -> Tuple[List[Float32], List[Float32]]:
        """The speculative verify/prefill forward (Wave
        PL-SPEC): forward `tokens` as one block starting at
        the cache's next position, returning (logits,
        captures): logits flat [tokens][vocab], row i the
        finished distribution for the token following the
        prefix extended by tokens[..=i]; captures flat
        [layers][tokens][hidden] holding each named layer's
        INPUT row per position, in capture_layers order.

        On this CPU path the block forward IS the step loop:
        each position is appended before its attention runs,
        so every position attends causally to the committed
        prefix plus the block's earlier positions - the
        verify semantics the correction walk requires. (The
        NON-causal-inside-the-block rule belongs to the DRAFT
        block, spec/dflash_model; a device verify forward
        must reproduce this causal block result, which is
        the card window's parity obligation.) An empty token
        list refuses by name (model_empty_block); a capture
        layer outside the stack refuses by name
        (model_capture_layer_out_of_range)."""
        if len(tokens) == 0:
            raise Error("model_empty_block: forward_block_capturing got no tokens")
        for ci in range(len(capture_layers)):
            if capture_layers[ci] < 0 or capture_layers[ci] >= self.cfg.layers:
                raise Error(
                    "model_capture_layer_out_of_range: layer "
                    + String(capture_layers[ci])
                    + " outside the stack of "
                    + String(self.cfg.layers)
                )
        var pos = self.cache.next_position(0)
        self.multi_capture_layers = capture_layers.copy()
        self.multi_captures = List[Float32]()
        var logits = List[Float32]()
        # Cycle-1 fix L21: a raise inside the block used
        # to leave multi-capture armed, so the next plain
        # forward wrote into this block's capture buffers.
        # The disarm runs on the error path too
        # (defer-style cleanup), then the original error
        # propagates unchanged.
        try:
            for i in range(len(tokens)):
                var hidden = self.step(tokens[i], pos + i)
                var row = self.logits(hidden)
                for j in range(len(row)):
                    logits.append(row[j])
        except e:
            self.multi_capture_layers = List[Int]()
            self.multi_captures = List[Float32]()
            raise e
        self.multi_capture_layers = List[Int]()
        # Transpose captures from [row][layer][hidden] to
        # [layer][row][hidden].
        var rows = len(tokens)
        var n_layers = len(capture_layers)
        var hidden_w = self.cfg.hidden
        var captures = List[Float32](
            capacity=n_layers * rows * hidden_w
        )
        for layer in range(n_layers):
            for r in range(rows):
                var src = (r * n_layers + layer) * hidden_w
                for j in range(hidden_w):
                    captures.append(self.multi_captures[src + j])
        self.multi_captures = List[Float32]()
        _ = log_debug(
            "model.verify",
            "block tokens="
            + String(rows)
            + " base="
            + String(pos)
            + " capture_layers="
            + String(n_layers),
        )
        return (logits^, captures^)


struct GlimmerForwardAdapter(ForwardModel, Movable):
    """B4's ForwardModel over GlimmerModel. Holds the model by
    reference semantics through an explicit pointer-free
    design: the adapter OWNS the model (integration constructs
    one adapter and hands it to generate())."""

    var model: GlimmerModel

    def __init__(out self, var model: GlimmerModel):
        self.model = model^

    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        return self.model.step(token_id, position)

    def logits(
        mut self, hidden: List[Float32]
    ) raises -> List[Float32]:
        return self.model.logits(hidden)
