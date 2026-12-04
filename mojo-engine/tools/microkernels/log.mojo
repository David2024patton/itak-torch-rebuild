# microkernels/log.mojo - the harness's named log lines.
#
# Every verdict the harness reaches is emitted through
# the engine's diag seam under the phase "microkernels",
# in the seam's own format:
#   [mojo_engine][microkernels] microkernels_<event>: <detail>
# so a microkernel run's story is readable in the same
# record as the engine's own (MOJO_ENGINE_DEBUG=1 turns
# it on). Events are named, never free prose alone:
#   microkernels_list      the registry, counted
#   microkernels_result    one kernel's measured line
#   microkernels_owed      a device row reported
#                          CARD-OWED, not measured
#   microkernels_compare   a comparison verdict
#   microkernels_refusal   the harness itself refusing,
#                          by name (switch off, unknown
#                          kernel or shape, malformed
#                          baseline)

from diag import log_debug


def mlog(event: String, detail: String) -> String:
    """Emit one named microkernels line through the diag
    seam. Returns the emitted line ("" while the seam is
    off), exactly the seam's own contract."""
    return log_debug("microkernels", "microkernels_" + event + ": " + detail)
