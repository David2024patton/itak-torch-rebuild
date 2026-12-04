# kernels.q6k_gemv package - the Q6_K GEMV family
# (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   q6k_gemv.mojo     the standing Q6_K GEMV kernels
#                     (per-row, wave32, VDR) and their
#                     shared helpers, plus the CPU twin.
#   q6k_gemv_r2.mojo  the 2-row staged variant
#                     (q6k_gemv_kernel_vdr_r2) and its
#                     launch helpers.
#
# Import the module files directly (from
# kernels.q6k_gemv.q6k_gemv import ...), the pattern
# the config package uses.
