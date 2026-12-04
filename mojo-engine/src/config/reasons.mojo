# config/reasons.mojo - the reason ledger module's knobs:
# the queryable record of refusals, caps, gate decisions,
# and slowdowns (src/reasons/).
#
# Owns: ReasonsKnobs, its defaults, its parse_* defs, and
# load_reasons. Two knobs: the ledger switch and the
# ledger's entry bound.
#
# CLASS (settings registry): restart-only (memory). The
# ledger is constructed once at process start from these
# values, beside the telemetry sink, and holds its switch
# state and its bound for the process's life; there is no
# live rebind, so a live change cannot take effect and
# the settings law refuses it by name instead
# (settings_reload_restart_required), the same class as
# MOJO_ENGINE_OTEL_ENDPOINT, whose consumer is built the
# same way. The switch's default is off: with it off the
# ledger holds nothing, records nothing, and engine
# behavior is byte-identical to a build without the
# module.

from config.core import EnvView, _parse_positive, parse_flag

comptime DEFAULT_REASON_LEDGER = False
comptime DEFAULT_REASON_LEDGER_MAX_ENTRIES = 1024


struct ReasonsKnobs(Copyable, Movable):
    """The reason ledger module's values."""

    var enabled: Bool
    var max_entries: Int

    def __init__(
        out self,
        enabled: Bool = DEFAULT_REASON_LEDGER,
        max_entries: Int = DEFAULT_REASON_LEDGER_MAX_ENTRIES,
    ):
        self.enabled = enabled
        self.max_entries = max_entries


def parse_reason_ledger(raw: String) raises -> Bool:
    """MOJO_ENGINE_REASON_LEDGER: enable the reason
    ledger (src/reasons/): every refusal, cap, gate
    decision, and slowdown routed through the ledger's
    seam records lands in one bounded, queryable store.
    Off by default; off is a pure no-op."""
    return parse_flag(raw, "MOJO_ENGINE_REASON_LEDGER")


def parse_reason_ledger_max_entries(raw: String) raises -> Int:
    """MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES: the
    ledger's capacity in entries; past it the oldest
    entries are evicted and the eviction count is kept
    on the ledger, never silent."""
    return _parse_positive(raw, "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES")


def load_reasons(view: EnvView) raises -> ReasonsKnobs:
    """The reason ledger module's values: the recorded
    defaults, each overridden by its env value when the
    view has one."""
    var knobs = ReasonsKnobs()
    var raw_enabled = view.get("MOJO_ENGINE_REASON_LEDGER")
    if raw_enabled:
        knobs.enabled = parse_reason_ledger(raw_enabled.value())
    var raw_max = view.get("MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES")
    if raw_max:
        knobs.max_entries = parse_reason_ledger_max_entries(raw_max.value())
    return knobs^
