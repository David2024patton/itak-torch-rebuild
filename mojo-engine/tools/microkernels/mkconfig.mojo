# microkernels/mkconfig.mojo - the harness's own config.
#
# THE SWITCH. MOJO_ENGINE_MICRO_KERNELS (default off)
# gates the harness's run, baseline and compare modes:
# a launch that does not set it gets a named refusal
# (microkernels_not_enabled), so no microkernel run
# ever happens by accident and no engine-side hook
# fires without the operator's explicit opt-in. The
# switch is read through the engine's own lookup seam
# (config.core.EnvView over config.settings'
# production view: settings file under environment)
# and parsed by the engine's own strict 0/1 parser
# (config.core.parse_flag), so its spelling, layering
# and refusals are the engine's, not a reimplementation.
#
# WHY THE SWITCH LIVES HERE AND NOT IN THE ENGINE
# REGISTRY. The settings registry (123 knobs at the
# freeze) is the inventory of values the ENGINE reads
# while it runs; every entry has an owning engine
# module whose behavior it steers. Nothing in the
# engine reads MOJO_ENGINE_MICRO_KERNELS: the harness
# is a tool, invoked explicitly like the tuner, and
# the tuner (a much larger tool) carries no engine
# registry knob either. An engine knob no engine code
# consumes would be a registry entry that lies. The
# switch therefore lives in the tool's own config,
# read through the engine's seam, and the engine
# registry delta of this module is exactly zero.
#
# Everything else the harness needs (warmup, reps,
# tolerance, the sampler's planted configuration, and
# every kernel shape) is data in this file, named and
# in one place, never literals scattered through the
# hammers (David's limits-as-config law). Runner flags
# may override warmup/reps/tolerance per launch.

from config.core import EnvView, parse_flag

comptime SWITCH_ENV_NAME = "MOJO_ENGINE_MICRO_KERNELS"
comptime DEFAULT_WARMUP = 1
comptime DEFAULT_REPS = 5
comptime DEFAULT_TOLERANCE_PCT = 2.0

# The planted sampler configuration the sampler hammer
# times: a realistic sampling point (the full pipeline:
# temperature scaling, top-k, top-p, min-p off), not
# the greedy shortcut.
comptime PLANTED_TEMPERATURE = Float32(0.7)
comptime PLANTED_TOP_K = 40
comptime PLANTED_TOP_P = Float32(0.95)
comptime PLANTED_SEED = UInt64(12345)


struct MkConfig(Copyable, Movable):
    """The harness's loaded configuration."""

    var enabled: Bool
    var warmup: Int
    var reps: Int
    var tolerance_pct: Float64

    def __init__(
        out self,
        enabled: Bool = False,
        warmup: Int = DEFAULT_WARMUP,
        reps: Int = DEFAULT_REPS,
        tolerance_pct: Float64 = DEFAULT_TOLERANCE_PCT,
    ):
        self.enabled = enabled
        self.warmup = warmup
        self.reps = reps
        self.tolerance_pct = tolerance_pct


def load_mk_config(view: EnvView) raises -> MkConfig:
    """Load the harness config from one lookup view.
    The switch is the only env/file value; a bad
    spelling refuses by name through the engine's own
    parse_flag, exactly as an engine knob would."""
    var cfg = MkConfig()
    var raw = view.get(SWITCH_ENV_NAME)
    if raw:
        cfg.enabled = parse_flag(raw.value(), SWITCH_ENV_NAME)
    return cfg^


def require_enabled(cfg: MkConfig) raises:
    """The run gate: refuse by name while the switch is
    off. list mode never calls this (the registry is
    read-only information); run, baseline and compare
    all do."""
    if not cfg.enabled:
        raise Error(
            "microkernels_not_enabled: set "
            + SWITCH_ENV_NAME
            + "=1 (env or settings file) to run the"
            + " microkernel hammers"
        )


struct KernelShape(Copyable, Movable):
    """One kernel's shape under one named set. Fields
    are read only by the kernels that use them; the
    registry and this table together say exactly what
    every hammer times."""

    var rows: Int
    var cols: Int
    var batch: Int
    var elements: Int
    var stored: Int
    var q_heads: Int
    var kv_heads: Int
    var head_dim: Int
    var appends: Int
    var vocab: Int
    var inner: Int

    def __init__(
        out self,
        rows: Int = 0,
        cols: Int = 0,
        batch: Int = 0,
        elements: Int = 0,
        stored: Int = 0,
        q_heads: Int = 0,
        kv_heads: Int = 0,
        head_dim: Int = 0,
        appends: Int = 0,
        vocab: Int = 0,
        inner: Int = 1,
    ):
        self.rows = rows
        self.cols = cols
        self.batch = batch
        self.elements = elements
        self.stored = stored
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.appends = appends
        self.vocab = vocab
        self.inner = inner


def shape_set_names() -> List[String]:
    """The named shape sets, in run order."""
    var names = List[String]()
    names.append("unit")
    names.append("bench")
    return names^


def shape_for(set_name: String, kernel_name: String) raises -> KernelShape:
    """The shape of one kernel under one named set.
    Unknown set or kernel refuses by name; a kernel
    with no shape in a set is a harness bug and must
    never silently time a zero shape."""
    if set_name != "unit" and set_name != "bench":
        raise Error(
            "microkernels_unknown_shape: no shape set named '" + set_name + "'"
        )
    var unit = set_name == "unit"
    # GEMV family: rows x cols, cols a multiple of 256
    # for the K plants (the super-block width).
    if kernel_name == "gemv_f32":
        if unit:
            return KernelShape(rows=8, cols=64, inner=3)
        return KernelShape(rows=256, cols=6656, inner=10)
    if (
        kernel_name == "gemv_q4k"
        or kernel_name == "gemv_q5k"
        or kernel_name == "gemv_q6k"
    ):
        if unit:
            return KernelShape(rows=4, cols=256, inner=3)
        return KernelShape(rows=256, cols=6656, inner=10)
    # GEMM family: batch x rows x cols.
    if kernel_name == "gemm_f32":
        if unit:
            return KernelShape(batch=2, rows=8, cols=64, inner=3)
        return KernelShape(batch=16, rows=256, cols=1024, inner=5)
    if kernel_name == "gemm_q4k":
        if unit:
            return KernelShape(batch=2, rows=4, cols=256, inner=3)
        return KernelShape(batch=16, rows=256, cols=1024, inner=5)
    # Dequant family: one row decode of `elements`.
    if (
        kernel_name == "dequant_f16"
        or kernel_name == "dequant_q8_0"
        or kernel_name == "dequant_q4_0"
        or kernel_name == "dequant_q2_k"
        or kernel_name == "dequant_q3_k"
        or kernel_name == "dequant_iq4_nl"
    ):
        if unit:
            return KernelShape(elements=256, inner=3)
        return KernelShape(elements=1048576, inner=5)
    # Attention step: one decode position attending
    # over `stored` rows.
    if kernel_name == "attention_step":
        if unit:
            return KernelShape(
                stored=8, q_heads=4, kv_heads=2, head_dim=16, inner=3
            )
        return KernelShape(
            stored=512, q_heads=32, kv_heads=2, head_dim=128, inner=20
        )
    # KV append: `appends` positions into one global
    # layer; a rep builds a fresh cache (untimed) and
    # times the appends only. The bench count is large
    # (4,096) because one append is microseconds: a
    # rep must carry enough appends for the median to
    # stand above scheduler jitter.
    if kernel_name == "kv_append":
        if unit:
            return KernelShape(kv_heads=2, head_dim=16, appends=16, inner=1)
        return KernelShape(kv_heads=2, head_dim=128, appends=4096, inner=1)
    # Sampler step: one full distribution build over
    # `vocab` planted logits (bench uses Glimmer's
    # real vocab, 202,048).
    if kernel_name == "sampler_step":
        if unit:
            return KernelShape(vocab=1024, inner=3)
        return KernelShape(vocab=202048, inner=3)
    raise Error(
        "microkernels_no_shape: kernel '"
        + kernel_name
        + "' has no shape in set '"
        + set_name
        + "'"
    )


def shape_dimensions(kernel_name: String, shape: KernelShape) -> String:
    """The dimension string a result is filed under
    (cycle-3 fix G215): the shape's own numbers, not
    the set name, so a baseline row pins the exact
    dimensions it was measured at and a dimension
    change surfaces as SHAPE-CHANGED. Field order per
    family follows the KernelShape table above."""
    if kernel_name == "gemv_f32" or kernel_name.startswith("gemv_"):
        return (
            String(shape.rows)
            + "x"
            + String(shape.cols)
            + "x"
            + String(shape.inner)
        )
    if kernel_name.startswith("gemm_"):
        return (
            String(shape.batch)
            + "x"
            + String(shape.rows)
            + "x"
            + String(shape.cols)
            + "x"
            + String(shape.inner)
        )
    if kernel_name.startswith("dequant_"):
        return String(shape.elements) + "x" + String(shape.inner)
    if kernel_name == "attention_step":
        return (
            String(shape.stored)
            + "x"
            + String(shape.q_heads)
            + "x"
            + String(shape.kv_heads)
            + "x"
            + String(shape.head_dim)
            + "x"
            + String(shape.inner)
        )
    if kernel_name == "kv_append":
        return (
            String(shape.kv_heads)
            + "x"
            + String(shape.head_dim)
            + "x"
            + String(shape.appends)
            + "x"
            + String(shape.inner)
        )
    if kernel_name == "sampler_step":
        return String(shape.vocab) + "x" + String(shape.inner)
    return String("unknown")
