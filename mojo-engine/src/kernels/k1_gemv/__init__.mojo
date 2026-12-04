# kernels.k1_gemv package - the K1 Q4_K GEMV family
# (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   k1_gemv.mojo  the K1 Q4_K GEMV kernels (per-row,
#                 wave32, VDR), the Q4_K scale helpers,
#                 and the CPU twin.
#
# Import the module files directly (from
# kernels.k1_gemv.k1_gemv import ...), the pattern
# the config package uses.
