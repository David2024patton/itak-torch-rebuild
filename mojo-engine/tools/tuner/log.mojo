# tuner/log.mojo - the sweep harness's named log lines.
#
# Every stage verdict the harness reaches is emitted
# through the engine's diag seam under the phase
# "tuner", in the seam's own format:
#   [mojo_engine][tuner] tuner_<event>: <detail>
# so a sweep's story is readable in the same record as
# the engine's own (MOJO_ENGINE_DEBUG=1 turns it on).
# Events are named, never free prose alone:
#   tuner_enumerate   the combination space, counted
#   tuner_resolve     one combination's referee verdict
#   tuner_refused     a combination refused, by name
#   tuner_duplicate   a combination resolving to an
#                     earlier combination's signature
#   tuner_ledger      a ledger append or resume read
#   tuner_report      a ranked table generated
#   tuner_prepare     a card step script prepared
#   tuner_refusal     the harness itself refusing, by
#                     name (malformed registry, ledger
#                     or environment)

from diag import log_debug


def tlog(event: String, detail: String) -> String:
    """Emit one named tuner line through the diag seam.
    Returns the emitted line ("" while the seam is off),
    exactly the seam's own contract."""
    return log_debug("tuner", "tuner_" + event + ": " + detail)
