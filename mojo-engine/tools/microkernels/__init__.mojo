# microkernels - the Mojo engine's per-module micro
# test kernels.
#
# One core pulls modules in (David's modularity law):
# each file in this package owns one job.
#
#   textutil.mojo   text, number and file helpers
#   log.mojo        the harness's named log lines
#                   (diag seam, phase "microkernels")
#   mkconfig.mojo   the harness's own config: the
#                   MOJO_ENGINE_MICRO_KERNELS switch
#                   (read through the engine's EnvView
#                   seam and parse_flag parser), the
#                   named shape sets, warmup/reps and
#                   the regression tolerance, as data
#   plant.mojo      planted input builders and the
#                   hand-computed expectations the
#                   self-tests check against
#   registry.mojo   the kernel registry as data: one
#                   row per suspect module (name,
#                   module, unit, host or device kind,
#                   and for device rows the existing
#                   server-proof executor that already
#                   isolates the module)
#   hammers.mojo    the timed hammers: one per host
#                   registry row, each timing ONLY its
#                   module's own CPU twin over planted
#                   inputs
#   compare.mojo    the baseline file format and the
#                   regression comparison (a regression
#                   names its module)
#   runner.mojo     the driver: list / run / baseline /
#                   compare modes
#   main.mojo       the thin entry point
#
# The harness measures and names. It never promotes,
# never changes a default, and never grants a gate
# exception. Device rows are registered against the
# server proofs that already isolate their module and
# are reported CARD-OWED on a host run, never faked.
