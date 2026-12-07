# config/core.mojo - the config core: the lookup seam, the
# shared scalar parsers, and EngineConfig itself.
#
# Alias note: parse_nonempty_text was named parse_serve_dir
# until the cycle-2 critic fix G407 rename; it is the one
# non-empty-text parser for every text knob, not a
# serve-only directory parser.
#
# David's law: operational limits are config with defaults,
# never compiled-in constants scattered through the code.
# Every setting lives in exactly one place (the owning
# module file under src/config/), each one overridable by
# an env var at launch, and a bad value is refused BY NAME
# at load time instead of being silently clamped or
# ignored. Two named seams read the environment outside
# this package, each documented in its own file: the diag
# seam (src/diag.mojo, MOJO_ENGINE_DEBUG, consulted on
# every call) and the one-shot refusal path in the runner
# mains (MOJO_ENGINE_OTEL_ENDPOINT, read raw because a
# refusal can fire before config loads). Any other direct
# env read outside this package is a defect against this
# paragraph.
#
# The split (modularity restructure step 2, 2026-11-30):
# this file is the core that pulls the config modules in.
# Each module file owns its knobs' defaults, its parse_*
# defs, a small per-module struct, and its own cross-knob
# validation. load() below is only an orchestrator: it
# calls the module loaders in a fixed documented order,
# runs the validations in the order the pre-split load()
# ran them, and assembles EngineConfig as a composition
# of the module structs.
#
# THE SEAM. The one interface between this core and the
# module files is EnvView: a single lookup,
# get(name) -> Optional[String]. A name whose value is
# unset or empty reads as None, which is exactly the
# pre-split load()'s rule (every knob treated "" as
# unset). The settings-file lane (step 3, 2026-11-30)
# plugged into this seam as designed: the production
# view layers the editable settings file UNDER the
# environment (compiled default < settings file <
# environment), and no parser was touched twice. See
# config/settings.mojo for the format, the registry, and
# the reload plan.

from std.math import isnan, isinf
from std.os import getenv

from config.attention import AttentionKnobs, load_attention
from config.dispatch import DispatchKnobs, load_dispatch
from config.kernels import KernelsKnobs, load_kernels, validate_kernels
from config.load_plan import (
    LoadPlanKnobs,
    load_load_plan,
    validate_load_plan,
)
from config.kv import KvKnobs, load_kv
from config.lookup import LookupKnobs, load_lookup, validate_lookup
from config.model import ModelKnobs, load_model
from config.prefill import PrefillKnobs, load_prefill, validate_prefill
from config.prefix import PrefixKnobs, load_prefix
from config.sampler import SamplerKnobs, load_sampler
from config.serve import ServeKnobs, load_serve, validate_serve
from config.paths import PathsKnobs, load_paths
from config.reasons import ReasonsKnobs, load_reasons
from config.settings import emit_effective, load_env_view
from config.spec import SpecKnobs, load_spec, validate_spec
from config.speedmon import SpeedmonKnobs, load_speedmon
from config.telemetry import TelemetryKnobs, load_telemetry
from config.tokenizer import TokenizerKnobs, load_tokenizer

# Versioning is real SemVer (major.minor.patch). History:
# the line ran as 1.<release number> up to the standing
# 1.07 release, which reads 1.7.0 under SemVer (Cycle-1
# fix T36).
# Cycle-1 fix T36: the constant now carries real SemVer
# (major.minor.patch, the repo's versioning law): the
# standing 1.07 release reads 1.7.0.
comptime ENGINE_NAME = "mojo-engine"
comptime ENGINE_VERSION = "1.7.0"


struct EnvView(Copyable, Movable):
    """The config lookup seam: one name in, one optional
    raw value out, plus the name of the source that
    supplied it. Two layers, in precedence order: the
    process environment, then the settings file's values
    (config/settings.mojo). The bare view EnvView() is
    the env-only layer, exactly the pre-settings
    behavior; the production view comes from
    config.settings.load_env_view.
    """

    var file_values: Dict[String, String]
    var settings_path: String
    var settings_present: Bool

    def __init__(out self):
        self.file_values = Dict[String, String]()
        self.settings_path = String("")
        self.settings_present = False

    @staticmethod
    def with_file_layer(
        var values: Dict[String, String], path: String, present: Bool
    ) -> EnvView:
        """A view backed by a loaded settings file under
        the environment."""
        var view = EnvView()
        view.file_values = values^
        view.settings_path = path
        view.settings_present = present
        return view^

    def get(self, name: String) -> Optional[String]:
        """The raw value for name, or None when no layer
        supplies one. An unset or empty env value falls
        through to the file layer (the pre-split load()'s
        "" rule, stated once here); an empty file value
        reads as unset the same way (cycle-2 critic fix
        G372: the "" rule applies to both layers); a name
        no layer supplies reads as None."""
        var raw = getenv(name)
        if raw != "":
            return Optional[String](raw)
        var from_file = self.file_values.get(name)
        if from_file and from_file.value() != "":
            return Optional[String](from_file.value())
        return Optional[String](None)

    def source(self, name: String) -> String:
        """Which layer supplies name's value: "env",
        "file", or "default" (no layer supplies one, so
        the compiled default stands). The effective
        record and the reload lines report this. Mirrors
        get(): an empty file value reads as unset here
        too, so the source never claims file provenance
        for a knob running its default (cycle-3 fix
        G291)."""
        if getenv(name) != "":
            return String("env")
        var from_file = self.file_values.get(name)
        if from_file and from_file.value() != "":
            return String("file")
        return String("default")


def _parse_positive(raw: String, env_name: String) raises -> Int:
    """Shared positive-whole-number parse for the attention
    and prefill GEMM knobs; refuses by name like the other
    config values."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be positive, got "
            + String(parsed)
        )
    return parsed


def _parse_nonnegative(raw: String, env_name: String) raises -> Int:
    """Shared non-negative-whole-number parse for the knobs
    where 0 is a meaningful value rather than an error (the
    Wave L1 lookup window and history bounds: 0 = unbounded);
    refuses by name like the other config values."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be at least 0, got "
            + String(parsed)
        )
    return parsed


def _parse_float(raw: String, env_name: String) raises -> Float32:
    """Shared finite-float parse for the op-default knobs.

    Float64(raw) refuses non-numeric text itself; NaN and the
    infinities PARSE in Mojo, so they are refused here by
    name, matching the ops' own bad-value rules (their CPU
    twins refuse non-finite eps/base/scale/cap by name too).
    """
    var parsed: Float64
    try:
        parsed = Float64(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a number: '"
            + raw
            + "'"
        )
    if isnan(parsed) or isinf(parsed):
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be finite, got '"
            + raw
            + "'"
        )
    # Cycle-1 fix L26: the f64 check above passes
    # huge-but-finite values (1e300) that narrow to
    # +Inf in Float32. The narrowed value re-checks
    # finite before it can reach a knob.
    var narrowed = Float32(parsed)
    if isnan(narrowed) or isinf(narrowed):
        raise Error(
            "config_float_out_of_range: "
            + env_name
            + " value '"
            + raw
            + "' is finite as f64 but outside Float32's"
            + " finite range"
        )
    return narrowed


def parse_flag(raw: String, env_name: String) raises -> Bool:
    """Shared 0/1 parse for the experiment flags: the only
    legal spellings are "0" and "1", so a typo can never
    silently read as a flag state."""
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise Error(
        "mojo_engine_config: " + env_name + " must be 0 or 1, got '" + raw + "'"
    )


def parse_nonempty_text(raw: String, env_name: String) raises -> String:
    """A non-empty text knob (directory paths, the dispatch
    table text, the arch string): any non-empty value is
    accepted as text; existence/shape is checked by the
    consumer at use time with its own named refusal."""
    if raw == "":
        raise Error("mojo_engine_config: " + env_name + " must not be empty")
    return raw


struct EngineConfig(Copyable, Movable):
    """One loaded configuration; build via EngineConfig.load().

    A composition of the per-module structs, one field per
    config module, plus build_sha: the git head sha of the
    tree this binary was built from, supplied through config
    at launch (MOJO_ENGINE_BUILD_SHA) and stamped into every
    run record's hash chain. Empty when the operator does
    not supply it; the chain still computes, over the empty
    provenance, and the record shows it empty. Plus
    settings_file: the resolved settings path the load
    consulted ("" for a config built without one, as in
    tests); the serve watch polls it for live reloads.
    """

    var model: ModelKnobs
    var attention: AttentionKnobs
    var kernels: KernelsKnobs
    var prefill: PrefillKnobs
    var spec: SpecKnobs
    var lookup: LookupKnobs
    var load_plan: LoadPlanKnobs
    var prefix: PrefixKnobs
    var sampler: SamplerKnobs
    var dispatch: DispatchKnobs
    var serve: ServeKnobs
    var telemetry: TelemetryKnobs
    var speedmon: SpeedmonKnobs
    var paths: PathsKnobs
    var tokenizer: TokenizerKnobs
    var reasons: ReasonsKnobs
    var kv: KvKnobs
    var build_sha: String
    var settings_file: String

    def __init__(
        out self,
        var model: ModelKnobs = ModelKnobs(),
        var attention: AttentionKnobs = AttentionKnobs(),
        var kernels: KernelsKnobs = KernelsKnobs(),
        var prefill: PrefillKnobs = PrefillKnobs(),
        var spec: SpecKnobs = SpecKnobs(),
        var lookup: LookupKnobs = LookupKnobs(),
        var load_plan: LoadPlanKnobs = LoadPlanKnobs(),
        var prefix: PrefixKnobs = PrefixKnobs(),
        var sampler: SamplerKnobs = SamplerKnobs(),
        var dispatch: DispatchKnobs = DispatchKnobs(),
        var serve: ServeKnobs = ServeKnobs(),
        var telemetry: TelemetryKnobs = TelemetryKnobs(),
        var speedmon: SpeedmonKnobs = SpeedmonKnobs(),
        var paths: PathsKnobs = PathsKnobs(),
        var tokenizer: TokenizerKnobs = TokenizerKnobs(),
        var reasons: ReasonsKnobs = ReasonsKnobs(),
        var kv: KvKnobs = KvKnobs(),
        build_sha: String = "",
        settings_file: String = "",
    ):
        self.model = model^
        self.attention = attention^
        self.kernels = kernels^
        self.prefill = prefill^
        self.spec = spec^
        self.lookup = lookup^
        self.load_plan = load_plan^
        self.prefix = prefix^
        self.sampler = sampler^
        self.dispatch = dispatch^
        self.serve = serve^
        self.telemetry = telemetry^
        self.speedmon = speedmon^
        self.paths = paths^
        self.tokenizer = tokenizer^
        self.reasons = reasons^
        self.kv = kv^
        self.build_sha = build_sha
        self.settings_file = settings_file

    @staticmethod
    def load() raises -> EngineConfig:
        """Load over the defaults from the production
        view: the settings file layered under the
        environment (config/settings.mojo). Emits the
        effective-settings record through the diag seam
        before returning. Raises a named error on any bad
        value from either source, or on a malformed
        settings file; the caller decides how to present
        the refusal.
        """
        var view = load_env_view()
        var cfg = Self.load_from(view)
        _ = emit_effective(cfg, view)
        return cfg^

    @staticmethod
    def load_from(view: EnvView) raises -> EngineConfig:
        """Load from one prepared view. The orchestrator:
        module loaders run in the fixed order below, then
        the validations run in the order the pre-split
        load() ran them (each module's own rules in its
        validate_* def; the one cross-module rule that is
        no single module's, the draft-source exclusivity,
        lives here). Raises a named error
        (mojo_engine_config: ...) on any bad value; the
        caller decides how to present the refusal.
        """
        var model = load_model(view)
        var attention = load_attention(view)
        var prefill = load_prefill(view)
        var serve = load_serve(view)
        var kernels = load_kernels(view)
        var spec = load_spec(view)
        var load_plan = load_load_plan(view)
        validate_load_plan(load_plan, model.context_len)
        var prefix = load_prefix(view)
        var lookup = load_lookup(view)
        var sampler = load_sampler(view)
        validate_spec(spec)
        validate_lookup(lookup)
        # Cross-module validation: the two draft sources
        # are mutually exclusive (the Rust SpecMode is one
        # enum for exactly this reason); both set refuses
        # by name rather than silently picking one.
        if lookup.enabled and spec.dflash:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_LOOKUP and"
                " MOJO_ENGINE_SPEC_DFLASH each select a draft"
                " source; set only one"
            )
        validate_prefill(prefill)
        validate_kernels(kernels)
        var dispatch = load_dispatch(view)
        validate_serve(serve)
        var telemetry = load_telemetry(view)
        var speedmon = load_speedmon(view)
        var paths = load_paths(view)
        var tokenizer = load_tokenizer(view)
        var reasons = load_reasons(view)
        var kv = load_kv(view)

        # Build provenance for the run-record hash chain: a
        # plain stamp, taken as given ("" when unset).
        var build_sha = String("")
        var raw_sha = view.get("MOJO_ENGINE_BUILD_SHA")
        if raw_sha:
            build_sha = raw_sha.value()

        return EngineConfig(
            model=model^,
            attention=attention^,
            kernels=kernels^,
            prefill=prefill^,
            spec=spec^,
            lookup=lookup^,
            load_plan=load_plan^,
            prefix=prefix^,
            sampler=sampler^,
            dispatch=dispatch^,
            serve=serve^,
            telemetry=telemetry^,
            speedmon=speedmon^,
            paths=paths^,
            tokenizer=tokenizer^,
            reasons=reasons^,
            kv=kv^,
            build_sha=build_sha,
            settings_file=view.settings_path,
        )
