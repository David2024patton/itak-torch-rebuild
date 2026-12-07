# config/dispatch.mojo - the dispatch module's knobs:
# tuned dispatch (Wave H3, src/dispatch/table.mojo).
#
# Owns: DispatchKnobs, its defaults, its parse_* defs,
# and load_dispatch. No cross-knob validation: the table
# text's content is validated by the dispatch module's
# own parser at use.

from config.core import EnvView, parse_flag, parse_nonempty_text

# Wave H3 knobs (2026-11-29): tuned dispatch.
# table_spec is the operator table as text
# (src/dispatch/table.mojo format); empty means the
# seeded table built from filed measurements.
# arch is an operator fact like serve_backend_target:
# the arch string dispatch keys are resolved against,
# recorded, never probed.
#
# PROMOTED to default ON by the dispatch-default wave
# (2026-11-30), on David's approval ("Turn on the proven
# speed set through the dispatch table", 2026-11-30).
# The promotion evidence is filed: every seeded row is
# card-proven on the RX 7900 XTX (the H3 wave note), and
# card window 5(e) (bench/mojo-engine-card-windows-
# 2026-11-30.md) measured dispatch resolution equal to
# the manual flags within 0.24 percent noise with zero
# misses and zero losers on the exercised keys. This is
# the one deliberate exception to the off-by-default law
# in this package, and it covers exactly this enabling
# default and the seeded proven rows, nothing else.
# Reversal is one setting: MOJO_ENGINE_TUNED_DISPATCH=0
# skips every variant resolution and returns the config
# flags as the variant story (proven by test); the paths
# combination resolution and an explicitly set
# MOJO_ENGINE_MATMUL_OPERAND constraint still run on both
# branches, as dispatched_flags documents.
comptime DEFAULT_TUNED_DISPATCH = True
comptime DEFAULT_DISPATCH_TABLE = ""
comptime DEFAULT_DISPATCH_ARCH = "gfx1100"


struct DispatchKnobs(Copyable, Movable):
    """The dispatch module's values."""

    var tuned_dispatch: Bool
    var table_spec: String
    var arch: String

    def __init__(
        out self,
        tuned_dispatch: Bool = DEFAULT_TUNED_DISPATCH,
        table_spec: String = DEFAULT_DISPATCH_TABLE,
        arch: String = DEFAULT_DISPATCH_ARCH,
    ):
        self.tuned_dispatch = tuned_dispatch
        self.table_spec = table_spec
        self.arch = arch


def parse_tuned_dispatch(raw: String) raises -> Bool:
    """MOJO_ENGINE_TUNED_DISPATCH: resolve the kernel-variant
    flags through the dispatch table at model construction."""
    return parse_flag(raw, "MOJO_ENGINE_TUNED_DISPATCH")


def parse_dispatch_table(raw: String) raises -> String:
    """MOJO_ENGINE_DISPATCH_TABLE: the operator dispatch
    table as text; empty selects the seeded table, so this
    parser only runs on a set (non-empty) value and passes
    it through; the dispatch module's own parser validates
    the text at use."""
    return parse_nonempty_text(raw, "MOJO_ENGINE_DISPATCH_TABLE")


def parse_dispatch_arch(raw: String) raises -> String:
    """MOJO_ENGINE_DISPATCH_ARCH: the arch string dispatch
    keys resolve against (an operator fact, never probed)."""
    return parse_nonempty_text(raw, "MOJO_ENGINE_DISPATCH_ARCH")


def load_dispatch(view: EnvView) raises -> DispatchKnobs:
    """The dispatch module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = DispatchKnobs()
    var raw_td = view.get("MOJO_ENGINE_TUNED_DISPATCH")
    if raw_td:
        knobs.tuned_dispatch = parse_tuned_dispatch(raw_td.value())
    var raw_dt = view.get("MOJO_ENGINE_DISPATCH_TABLE")
    if raw_dt:
        knobs.table_spec = parse_dispatch_table(raw_dt.value())
    var raw_da = view.get("MOJO_ENGINE_DISPATCH_ARCH")
    if raw_da:
        knobs.arch = parse_dispatch_arch(raw_da.value())
    return knobs^
