# config/lookup.mojo - the lookup module's knobs: the
# history lookup draft source (Wave L1), the second
# DraftSource behind the PL-SPEC seam.
#
# Owns: LookupKnobs, its defaults, its parse_* defs,
# load_lookup, and validate_lookup (the min-inside-max
# rule, which is this module's own). The draft-source
# exclusivity rule (this module's flag vs the spec
# module's dflash flag) is cross-module and lives in the
# core orchestrator.

from config.core import EnvView, _parse_nonnegative, _parse_positive, parse_flag

# Wave L1 knobs (2026-11-29): the history lookup draft
# source, the second DraftSource behind the PL-SPEC seam.
# MOJO_ENGINE_SPEC_LOOKUP selects it (mutually exclusive
# with SPEC_DFLASH: the core orchestrator refuses both by
# name). The five numeric knobs are the proven Rust
# NgramConfig defaults (crates/itak-spec): the longest
# suffix tried first, the shortest suffix allowed to
# propose, the most tokens one proposal can carry, how far
# back an occurrence's start may sit (65536; 0 = the whole
# history), and how much committed history is retained
# (1048576; 0 = everything). All inert by default under
# the same earning-a-default rule as every experiment
# flag in this package.
comptime DEFAULT_SPEC_LOOKUP = False
comptime DEFAULT_SPEC_LOOKUP_MAX_MATCH = 8
comptime DEFAULT_SPEC_LOOKUP_MIN_MATCH = 2
comptime DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS = 16
comptime DEFAULT_SPEC_LOOKUP_WINDOW = 65536
comptime DEFAULT_SPEC_LOOKUP_HISTORY = 1048576


struct LookupKnobs(Copyable, Movable):
    """The lookup module's values."""

    var enabled: Bool
    var max_match: Int
    var min_match: Int
    var max_proposals: Int
    var window: Int
    var history: Int

    def __init__(
        out self,
        enabled: Bool = DEFAULT_SPEC_LOOKUP,
        max_match: Int = DEFAULT_SPEC_LOOKUP_MAX_MATCH,
        min_match: Int = DEFAULT_SPEC_LOOKUP_MIN_MATCH,
        max_proposals: Int = DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
        window: Int = DEFAULT_SPEC_LOOKUP_WINDOW,
        history: Int = DEFAULT_SPEC_LOOKUP_HISTORY,
    ):
        self.enabled = enabled
        self.max_match = max_match
        self.min_match = min_match
        self.max_proposals = max_proposals
        self.window = window
        self.history = history


def parse_spec_lookup(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_LOOKUP: run generation through the
    speculative draft/verify loop with the history lookup
    draft source."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_LOOKUP")


def parse_spec_lookup_max_match(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH: the longest
    suffix the lookup tries first."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")


def parse_spec_lookup_min_match(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH: the shortest
    suffix allowed to propose."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")


def parse_spec_lookup_max_proposals(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS: the most
    tokens one lookup proposal can carry."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS")


def parse_spec_lookup_window(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_WINDOW: how far back an
    occurrence's start may sit, in tokens; 0 searches the
    whole history."""
    return _parse_nonnegative(raw, "MOJO_ENGINE_SPEC_LOOKUP_WINDOW")


def parse_spec_lookup_history(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_HISTORY: committed history
    retained, in tokens; 0 retains everything."""
    return _parse_nonnegative(raw, "MOJO_ENGINE_SPEC_LOOKUP_HISTORY")


def load_lookup(view: EnvView) raises -> LookupKnobs:
    """The lookup module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = LookupKnobs()
    var raw_lookup = view.get("MOJO_ENGINE_SPEC_LOOKUP")
    if raw_lookup:
        knobs.enabled = parse_spec_lookup(raw_lookup.value())
    var raw_lk_max = view.get("MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")
    if raw_lk_max:
        knobs.max_match = parse_spec_lookup_max_match(raw_lk_max.value())
    var raw_lk_min = view.get("MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")
    if raw_lk_min:
        knobs.min_match = parse_spec_lookup_min_match(raw_lk_min.value())
    var raw_lk_prop = view.get("MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS")
    if raw_lk_prop:
        knobs.max_proposals = parse_spec_lookup_max_proposals(
            raw_lk_prop.value()
        )
    var raw_lk_win = view.get("MOJO_ENGINE_SPEC_LOOKUP_WINDOW")
    if raw_lk_win:
        knobs.window = parse_spec_lookup_window(raw_lk_win.value())
    var raw_lk_hist = view.get("MOJO_ENGINE_SPEC_LOOKUP_HISTORY")
    if raw_lk_hist:
        knobs.history = parse_spec_lookup_history(raw_lk_hist.value())
    return knobs^


def validate_lookup(knobs: LookupKnobs) raises:
    """The lookup module's cross-knob rule: the match
    range must be a range."""
    if knobs.min_match > knobs.max_match:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH ("
            + String(knobs.min_match)
            + ") exceeds MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH ("
            + String(knobs.max_match)
            + ")"
        )
