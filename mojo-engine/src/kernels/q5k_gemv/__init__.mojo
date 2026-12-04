# kernels.q5k_gemv package - the Q5_K GEMV family
# (foldered by cycle-2 critic fix G227; the variant
# split itself is cycle-2 fix G060).
#
# One job per file:
#   q5k_gemv.mojo      shared helpers, the per-row
#                      kernel, the CPU twin, the
#                      standalone CLI.
#   q5k_gemv_vdr.mojo  the VDR variant kernels.
#   q5k_gemv_r2.mojo   the VDR 2-row variant kernels.
#   q5k_gemv_g16.mojo  the G16 variant kernel.
#   q5k_gemv_w32.mojo  the wave32 variant kernel.
#
# Import the module files directly (from
# kernels.q5k_gemv.q5k_gemv import ...), the pattern
# the config package uses.
