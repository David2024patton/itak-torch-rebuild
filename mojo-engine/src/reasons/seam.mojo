# reasons/seam.mojo - the reason ledger's wiring: how
# the store is built from config, how the standing
# choke points feed it, and the one-shot path for
# refusals that fire before a process ledger exists.
#
# THE CHOKE POINTS. The ledger feeds at the same points
# the telemetry sink feeds (its header names them:
# engine start, dispatch resolution, refusals), because
# those are the points where verdicts already gather:
#   - the runner mains construct the ledger beside the
#     telemetry sink, from the loaded config;
#   - dispatch resolution: every DispatchDecision that
#     carries an alarm (a key that missed or lost, the
#     fallback taken instead) is a gate decision, and
#     record_dispatch_decisions lands each one from the
#     same EffectiveFlags the telemetry dispatch span
#     reads, at the same call site;
#   - refusals: the mains' catches and the serve loop's
#     refusal sites record beside their tel.refusal
#     calls, and a refusal that escapes before the
#     ledger exists (a config load refusal is the
#     common case) takes the one-shot path below.
# Any other verdict-bearing diag emission can land
# through the ledger's record_diag tap (reasons/
# ledger.mojo), which classifies the seam's own lines;
# call sites keep their shape either way.

from config.core import EnvView
from config.reasons import ReasonsKnobs, load_reasons
from dispatch.table import EffectiveFlags

from reasons.entry import KIND_GATE
from reasons.ledger import ReasonLedger


def ledger_from_knobs(knobs: ReasonsKnobs) raises -> ReasonLedger:
    """Build the process ledger from the loaded config's
    reasons knobs: the one construction the mains
    perform, beside the telemetry sink's. Raises through
    the ledger's validating factory (cycle-3 fix G154),
    so a bad bound refuses at construction where the
    mains already handle config refusals."""
    return ReasonLedger.new(knobs.enabled, knobs.max_entries)


def record_dispatch_decisions(
    mut ledger: ReasonLedger, eff: EffectiveFlags
) -> Int:
    """Record the dispatch resolution's gate decisions:
    one gate entry per decision carrying an alarm (a
    miss or a measured loser; a hit carries no alarm
    and diverts nothing, so it is not a ledger event).
    The entry's reason is the alarm verbatim, the same
    line resolve_and_log puts on the diag seam. Returns
    the number recorded."""
    var recorded = 0
    if not ledger.enabled:
        return recorded
    for i in range(len(eff.decisions)):
        var d = eff.decisions[i].copy()
        if d.alarm != "":
            ledger.record("dispatch", KIND_GATE, d.alarm)
            recorded += 1
    return recorded


def print_reason_dump(ledger: ReasonLedger):
    """The readback: print the ledger block (header plus
    one plain line per entry) to the process output.
    The generate runner calls this at the end of a run
    when the switch is on, so "why did it slow down,
    why did it refuse" is answered by the run's own
    tail. A disabled ledger prints nothing."""
    if not ledger.enabled:
        return
    print("REASON_LEDGER")
    var lines = ledger.dump_lines()
    for i in range(len(lines)):
        print(lines[i])


def report_reason_oneshot(error_text: String, origin: String):
    """Record one refusal through a throwaway ledger,
    for the runner main() catches: a refusal that fires
    before the process ledger exists (a config load
    refusal is the common case) still lands on the
    record when the switch is set. The knobs are read
    through the config loader over a bare env-only view
    (the settings file layer is part of what may have
    refused, the same gap the telemetry one-shot names);
    a bad reasons value on this path leaves the ledger
    off rather than masking the original refusal.
    Nothing here raises, and the recorded entry is
    printed as the dump before returning, because the
    store dies with the process."""
    var knobs: ReasonsKnobs
    try:
        knobs = load_reasons(EnvView())
    except:
        return
    if not knobs.enabled:
        return
    try:
        var ledger = ledger_from_knobs(knobs)
        ledger.record_refusal(origin, error_text)
        print_reason_dump(ledger)
    except:
        return
