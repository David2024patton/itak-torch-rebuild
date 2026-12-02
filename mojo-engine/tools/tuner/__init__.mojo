# tuner - the Mojo engine's autotune sweep harness.
#
# One core pulls modules in (David's modularity law): each
# file in this package owns one job.
#
#   textutil.mojo  text, number and file helpers
#   log.mojo       the tuner's named log lines (diag seam)
#   registry.mojo  the switch inventory, read from the
#                  engine's own registries at runtime
#   combine.mojo   combinations and their enumeration
#   resolve.mojo   the correctness referee: a combination
#                  resolved through the engine's own
#                  config loaders and dispatch table
#   battery.mojo   the fixed test battery every
#                  combination runs, as data
#   ledger.mojo    the resumable run ledger (md + jsonl)
#   report.mojo    the ranked results table generator,
#                  plus the bench RUNS.md runs index and
#                  the bench CURRENT.md stats sections
#   runner.mojo    the driver: enumerate / host /
#                  prepare-card / record / report modes
#   main.mojo      the thin entry point
#
# The harness measures and ranks. It never promotes,
# never changes a default, and never grants a gate
# exception: combinations that move the fingerprint are
# flagged NUMERICS-REVIEW for David's call.
