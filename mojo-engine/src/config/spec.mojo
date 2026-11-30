# config/spec.mojo - the spec module's knobs: speculative
# decoding, DFlash first (Wave PL-SPEC).
#
# Owns: SpecKnobs, its defaults, its parse_* defs,
# load_spec, and validate_spec (the burst range, the
# depth inside it, the verify T range). The draft-source
# exclusivity rule (this module's dflash flag vs the
# lookup module's flag) is cross-module and lives in the
# core orchestrator.

from config.core import EnvView, _parse_positive, parse_flag, parse_serve_dir

# Wave PL-SPEC knobs (2026-11-29): speculative decoding,
# DFlash first. Everything off / inert by default: the flag
# earns a default only with card proof filed in this repo
# (the F1-B rule). The burst rule for adaptive draft length
# (harvested design note (b) in the F1-B wave note, from the
# Astral study): +1 draft token after a fully accepted round,
# -1 after an early reject, clamped to
# [DEFAULT_SPEC_BURST_MIN, DEFAULT_SPEC_BURST_MAX] = [2, 6];
# DEFAULT_SPEC_DEPTH is where the length starts. The verify
# block runs T tokens per weight read through the dedicated
# small-T verify GEMV class (harvested note (a)); its legal
# T range is [DEFAULT_SPEC_VERIFY_MIN_T,
# DEFAULT_SPEC_VERIFY_MAX_T] = [2, 8], a config range, not a
# compiled-in constant. spec_draft_path names the draft GGUF;
# empty means no draft file configured, and requesting the
# flag with no path refuses BY NAME at session build
# (spec_draft_not_loaded), never a silent plain fallback.
comptime DEFAULT_SPEC_DFLASH = False
comptime DEFAULT_SPEC_DRAFT_PATH = ""
comptime DEFAULT_SPEC_DEPTH = 4
comptime DEFAULT_SPEC_BURST_MIN = 2
comptime DEFAULT_SPEC_BURST_MAX = 6
comptime DEFAULT_SPEC_VERIFY_MIN_T = 2
comptime DEFAULT_SPEC_VERIFY_MAX_T = 8


struct SpecKnobs(Copyable, Movable):
    """The spec module's values."""

    var dflash: Bool
    var draft_path: String
    var depth: Int
    var burst_min: Int
    var burst_max: Int
    var verify_min_t: Int
    var verify_max_t: Int

    def __init__(
        out self,
        dflash: Bool = DEFAULT_SPEC_DFLASH,
        draft_path: String = DEFAULT_SPEC_DRAFT_PATH,
        depth: Int = DEFAULT_SPEC_DEPTH,
        burst_min: Int = DEFAULT_SPEC_BURST_MIN,
        burst_max: Int = DEFAULT_SPEC_BURST_MAX,
        verify_min_t: Int = DEFAULT_SPEC_VERIFY_MIN_T,
        verify_max_t: Int = DEFAULT_SPEC_VERIFY_MAX_T,
    ):
        self.dflash = dflash
        self.draft_path = draft_path
        self.depth = depth
        self.burst_min = burst_min
        self.burst_max = burst_max
        self.verify_min_t = verify_min_t
        self.verify_max_t = verify_max_t


def parse_spec_dflash(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_DFLASH: run generation through the
    speculative draft/verify loop (DFlash draft)."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_DFLASH")


def parse_spec_draft_path(raw: String) raises -> String:
    """MOJO_ENGINE_SPEC_DRAFT_PATH: the draft GGUF path."""
    return parse_serve_dir(raw, "MOJO_ENGINE_SPEC_DRAFT_PATH")


def parse_spec_depth(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_DEPTH: the starting draft length."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_DEPTH")


def parse_spec_burst_min(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MIN: adaptive draft length floor."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MIN")


def parse_spec_burst_max(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MAX: adaptive draft length cap."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MAX")


def parse_spec_verify_min_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MIN_T: smallest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MIN_T")


def parse_spec_verify_max_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MAX_T: largest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MAX_T")


def load_spec(view: EnvView) raises -> SpecKnobs:
    """The spec module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = SpecKnobs()
    var raw_spec = view.get("MOJO_ENGINE_SPEC_DFLASH")
    if raw_spec:
        knobs.dflash = parse_spec_dflash(raw_spec.value())
    var raw_draft_path = view.get("MOJO_ENGINE_SPEC_DRAFT_PATH")
    if raw_draft_path:
        knobs.draft_path = parse_spec_draft_path(raw_draft_path.value())
    var raw_depth = view.get("MOJO_ENGINE_SPEC_DEPTH")
    if raw_depth:
        knobs.depth = parse_spec_depth(raw_depth.value())
    var raw_burst_min = view.get("MOJO_ENGINE_SPEC_BURST_MIN")
    if raw_burst_min:
        knobs.burst_min = parse_spec_burst_min(raw_burst_min.value())
    var raw_burst_max = view.get("MOJO_ENGINE_SPEC_BURST_MAX")
    if raw_burst_max:
        knobs.burst_max = parse_spec_burst_max(raw_burst_max.value())
    var raw_vmin = view.get("MOJO_ENGINE_SPEC_VERIFY_MIN_T")
    if raw_vmin:
        knobs.verify_min_t = parse_spec_verify_min_t(raw_vmin.value())
    var raw_vmax = view.get("MOJO_ENGINE_SPEC_VERIFY_MAX_T")
    if raw_vmax:
        knobs.verify_max_t = parse_spec_verify_max_t(raw_vmax.value())
    return knobs^


def validate_spec(knobs: SpecKnobs) raises:
    """The spec module's cross-knob rules: the burst range
    must be a range, the starting depth must sit inside
    it, and the verify T range must be a range. Each
    refusal names the knobs involved."""
    if knobs.burst_min > knobs.burst_max:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_BURST_MIN ("
            + String(knobs.burst_min)
            + ") exceeds MOJO_ENGINE_SPEC_BURST_MAX ("
            + String(knobs.burst_max)
            + ")"
        )
    if knobs.depth < knobs.burst_min or knobs.depth > knobs.burst_max:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_DEPTH ("
            + String(knobs.depth)
            + ") is outside the burst range ["
            + String(knobs.burst_min)
            + ", "
            + String(knobs.burst_max)
            + "]"
        )
    if knobs.verify_min_t > knobs.verify_max_t:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_VERIFY_MIN_T ("
            + String(knobs.verify_min_t)
            + ") exceeds MOJO_ENGINE_SPEC_VERIFY_MAX_T ("
            + String(knobs.verify_max_t)
            + ")"
        )
