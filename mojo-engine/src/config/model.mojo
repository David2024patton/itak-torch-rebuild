# config/model.mojo - the model module's knobs: model
# identity (path, context length, GPU budget) and the
# Glimmer op defaults folded in from src/ops/ (Wave E).
#
# Owns: ModelKnobs, its defaults, its parse_* defs, and
# load_model. No cross-knob validation: every rule here is
# per-value. The load-plan floor-vs-context rule reads
# this module's context_len; it lives in load_plan.mojo,
# which owns the floors.

from config.core import (
    EnvView,
    _parse_float,
    _parse_positive,
    parse_flag,
    parse_nonempty_text,
)

comptime DEFAULT_MODEL_PATH = (
    "/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
)
comptime DEFAULT_CONTEXT_LEN = 131072

# GPU memory budget (Wave C): the RX 7900 XTX carries
# 25,769,803,776 B total; the engine keeps a 1 GiB reserve for
# the rest of the system, so the default budget cap is the
# card total minus the reserve = 24,696,061,952 B. Device
# construction refuses by name (gpu_budget_exceeded, in
# src/gpu/context.mojo) when the computed resident total
# (weights + KV + scratch envelope) exceeds this cap.
comptime GPU_CARD_TOTAL_BYTES = 25769803776
comptime GPU_RESERVE_BYTES = 1073741824
comptime DEFAULT_GPU_BUDGET_BYTES = GPU_CARD_TOTAL_BYTES - GPU_RESERVE_BYTES

# =====================================================================
# BEGIN Wave E Lane E3 block: Glimmer op defaults, folded in
# from src/ops/ (Wave A open item).
#
# Before this fold, the ops modules each carried their own
# recorded-Glimmer defaults as GLIMMER_* comptime constants
# (rms_norm.mojo GLIMMER_RMS_EPS, rope.mojo GLIMMER_ROPE_BASE /
# GLIMMER_HEAD_DIM, final_logit.mojo GLIMMER_LOGIT_SCALE /
# GLIMMER_LOGIT_SOFTCAP, embedding.mojo GLIMMER_HIDDEN /
# GLIMMER_VOCAB). The defaults now live ONLY here, as
# ModelKnobs fields with MOJO_ENGINE_* env overrides, and
# the ops take these values as parameters as they always did -
# callers that name the recorded model pass the config values.
#
# Precedence, stated plainly so nobody misreads this fold as
# a behavior change: for a LOADED model, the values in effect
# are the ones GlimmerModel reads from the GGUF file itself
# (ModelConfig in src/model/model.mojo: rms_eps, rope_base,
# logit_scale, logit_softcap, hidden, head_dim, vocab), and
# those are unchanged by this fold and do NOT read these
# fields. These ModelKnobs fields are the recorded defaults
# for callers/tests that name the Glimmer model without a
# file in hand - exactly what the GLIMMER_* constants served.
# The numeric values are byte-for-byte the old constants.
# =====================================================================
comptime DEFAULT_RMS_EPS = Float32(1.0e-5)
comptime DEFAULT_ROPE_BASE = Float32(500000.0)
# RoPE angle source (cycle-2 fix G359): compute evaluates
# pow/sin/cos per pair per call (the standing route);
# table reads (cos, sin) pairs from a caller-owned
# per-position table built with the identical formula.
comptime DEFAULT_ROPE_ANGLE_SOURCE = "compute"
comptime DEFAULT_LOGIT_SCALE = Float32(0.1961161345243454)
comptime DEFAULT_LOGIT_SOFTCAP = Float32(20.0)
comptime DEFAULT_HEAD_DIM = 128
comptime DEFAULT_HIDDEN = 6656
comptime DEFAULT_VOCAB = 202048
# ===== END Wave E Lane E3 block (defaults) =====


struct ModelKnobs(Copyable, Movable):
    """The model module's values: identity plus the
    recorded Glimmer op defaults."""

    var model_path: String
    var context_len: Int
    var gpu_budget_bytes: Int
    var use_gpu: Bool
    var rms_eps: Float32
    var rope_base: Float32
    var rope_angle_source: String
    var logit_scale: Float32
    var logit_softcap: Float32
    var head_dim: Int
    var hidden: Int
    var vocab: Int

    def __init__(
        out self,
        model_path: String = DEFAULT_MODEL_PATH,
        context_len: Int = DEFAULT_CONTEXT_LEN,
        gpu_budget_bytes: Int = DEFAULT_GPU_BUDGET_BYTES,
        use_gpu: Bool = False,
        rms_eps: Float32 = DEFAULT_RMS_EPS,
        rope_base: Float32 = DEFAULT_ROPE_BASE,
        rope_angle_source: String = DEFAULT_ROPE_ANGLE_SOURCE,
        logit_scale: Float32 = DEFAULT_LOGIT_SCALE,
        logit_softcap: Float32 = DEFAULT_LOGIT_SOFTCAP,
        head_dim: Int = DEFAULT_HEAD_DIM,
        hidden: Int = DEFAULT_HIDDEN,
        vocab: Int = DEFAULT_VOCAB,
    ):
        self.model_path = model_path
        self.context_len = context_len
        self.gpu_budget_bytes = gpu_budget_bytes
        self.use_gpu = use_gpu
        self.rms_eps = rms_eps
        self.rope_base = rope_base
        self.rope_angle_source = rope_angle_source
        self.logit_scale = logit_scale
        self.logit_softcap = logit_softcap
        self.head_dim = head_dim
        self.hidden = hidden
        self.vocab = vocab


def parse_context_len(raw: String) raises -> Int:
    """Parse and validate a context length value.

    Split out of load() so the refusal names are directly
    testable. Raises mojo_engine_config on anything that is not
    a positive whole number.
    """
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_CONTEXT_LEN is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_CONTEXT_LEN must be positive, got "
            + String(parsed)
        )
    return parsed


def parse_model_path(raw: String) raises -> String:
    """MOJO_ENGINE_MODEL_PATH: the model file path, parsed
    by the same named parser as every other text knob
    (cycle-2 critic fix G270: this knob and IQ_TABLES_DIR
    used to bypass the parse_* layer entirely)."""
    return parse_nonempty_text(raw, "MOJO_ENGINE_MODEL_PATH")


def parse_gpu(raw: String) raises -> Bool:
    """MOJO_ENGINE_GPU: the strict 0/1 flag parser
    (cycle-3 critic fix G015, S1-12 / R05-3). Any other
    spelling, banana included, refuses by name at load
    instead of silently selecting the GPU through the
    loose diag predicate."""
    return parse_flag(raw, "MOJO_ENGINE_GPU")


def parse_gpu_budget_bytes(raw: String) raises -> Int:
    """Parse and validate a GPU budget byte count.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_BUDGET_BYTES is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_BUDGET_BYTES must be"
            " positive, got "
            + String(parsed)
        )
    return parsed


# =====================================================================
# BEGIN Wave E Lane E3 block: parsers for the Glimmer op
# defaults above. Same discipline as the other values here:
# split out of load() so the refusal names are directly
# testable, every bad value refused as mojo_engine_config
# naming its env var.
# =====================================================================


def parse_rms_eps(raw: String) raises -> Float32:
    """MOJO_ENGINE_RMS_EPS: RMSNorm epsilon; the op refuses
    eps <= 0 by name, so config does too."""
    var v = _parse_float(raw, "MOJO_ENGINE_RMS_EPS")
    if v <= Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_RMS_EPS must be positive, got "
            + String(v)
        )
    return v


def parse_rope_base(raw: String) raises -> Float32:
    """MOJO_ENGINE_ROPE_BASE: RoPE frequency base; the op
    refuses base <= 1 by name, so config does too."""
    var v = _parse_float(raw, "MOJO_ENGINE_ROPE_BASE")
    if v <= Float32(1.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_ROPE_BASE must be > 1, got "
            + String(v)
        )
    return v


def parse_rope_angle_source(raw: String) raises -> String:
    """MOJO_ENGINE_ROPE_ANGLE_SOURCE: where the CPU RoPE
    op's angles come from (cycle-2 fix G359). compute is
    the standing per-pair evaluation; table reads a
    caller-owned per-position table built with the
    identical Float64 formula (bit-identical output)."""
    if raw == "compute" or raw == "table":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_ROPE_ANGLE_SOURCE value '"
        + raw
        + "' is not an angle source (legal: compute, table)"
    )


def parse_logit_scale(raw: String) raises -> Float32:
    """MOJO_ENGINE_LOGIT_SCALE: final-logit scale; any finite
    value is legal (the op refuses only non-finite)."""
    return _parse_float(raw, "MOJO_ENGINE_LOGIT_SCALE")


def parse_logit_softcap(raw: String) raises -> Float32:
    """MOJO_ENGINE_LOGIT_SOFTCAP: final-logit softcap; the op
    refuses cap < 0 by name (0 = no cap), so config does too.
    """
    var v = _parse_float(raw, "MOJO_ENGINE_LOGIT_SOFTCAP")
    if v < Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_LOGIT_SOFTCAP must be"
            " >= 0 (0 = no cap), got "
            + String(v)
        )
    return v


def parse_head_dim(raw: String) raises -> Int:
    """MOJO_ENGINE_HEAD_DIM: attention head dimension."""
    return _parse_positive(raw, "MOJO_ENGINE_HEAD_DIM")


def parse_hidden(raw: String) raises -> Int:
    """MOJO_ENGINE_HIDDEN: model hidden width."""
    return _parse_positive(raw, "MOJO_ENGINE_HIDDEN")


def parse_vocab(raw: String) raises -> Int:
    """MOJO_ENGINE_VOCAB: tokenizer vocabulary size."""
    return _parse_positive(raw, "MOJO_ENGINE_VOCAB")


# ===== END Wave E Lane E3 block (parsers) =====


def load_model(view: EnvView) raises -> ModelKnobs:
    """The model module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = ModelKnobs()
    var raw_path = view.get("MOJO_ENGINE_MODEL_PATH")
    if raw_path:
        knobs.model_path = parse_model_path(raw_path.value())
    var raw_ctx = view.get("MOJO_ENGINE_CONTEXT_LEN")
    if raw_ctx:
        knobs.context_len = parse_context_len(raw_ctx.value())
    var raw_budget = view.get("MOJO_ENGINE_GPU_BUDGET_BYTES")
    if raw_budget:
        knobs.gpu_budget_bytes = parse_gpu_budget_bytes(raw_budget.value())
    var raw_gpu = view.get("MOJO_ENGINE_GPU")
    if raw_gpu:
        knobs.use_gpu = parse_gpu(raw_gpu.value())
    var raw_eps = view.get("MOJO_ENGINE_RMS_EPS")
    if raw_eps:
        knobs.rms_eps = parse_rms_eps(raw_eps.value())
    var raw_base = view.get("MOJO_ENGINE_ROPE_BASE")
    if raw_base:
        knobs.rope_base = parse_rope_base(raw_base.value())
    var raw_angle_source = view.get("MOJO_ENGINE_ROPE_ANGLE_SOURCE")
    if raw_angle_source:
        knobs.rope_angle_source = parse_rope_angle_source(
            raw_angle_source.value()
        )
    var raw_scale = view.get("MOJO_ENGINE_LOGIT_SCALE")
    if raw_scale:
        knobs.logit_scale = parse_logit_scale(raw_scale.value())
    var raw_cap = view.get("MOJO_ENGINE_LOGIT_SOFTCAP")
    if raw_cap:
        knobs.logit_softcap = parse_logit_softcap(raw_cap.value())
    var raw_hd = view.get("MOJO_ENGINE_HEAD_DIM")
    if raw_hd:
        knobs.head_dim = parse_head_dim(raw_hd.value())
    var raw_hidden = view.get("MOJO_ENGINE_HIDDEN")
    if raw_hidden:
        knobs.hidden = parse_hidden(raw_hidden.value())
    var raw_vocab = view.get("MOJO_ENGINE_VOCAB")
    if raw_vocab:
        knobs.vocab = parse_vocab(raw_vocab.value())
    return knobs^
