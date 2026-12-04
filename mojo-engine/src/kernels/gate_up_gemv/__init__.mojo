# kernels.gate_up_gemv package - the fused gate+up
# GEMV family (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   gate_up_gemv.mojo  the fused gate+up kernel, the
#                      shared Q4_K block dot, and the
#                      CPU twin.
#
# Import the module files directly (from
# kernels.gate_up_gemv.gate_up_gemv import ...), the
# pattern the config package uses.
