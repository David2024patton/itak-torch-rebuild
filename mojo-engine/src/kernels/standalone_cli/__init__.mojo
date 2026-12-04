# kernels.standalone_cli package - the shared standalone
# kernel CLI harness (cycle-2 critic fix G282's leaf,
# foldered by G227).
#
# One job per file:
#   standalone_cli.mojo  the seven standalone GEMV
#                        kernels' shared argument
#                        parsing, fixture reading, and
#                        named-refusal helpers.
#
# Import the module files directly (from
# kernels.standalone_cli.standalone_cli import ...),
# the pattern the config package uses.
