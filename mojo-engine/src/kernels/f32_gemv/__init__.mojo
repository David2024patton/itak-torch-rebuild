# kernels.f32_gemv package - the F32 GEMV family
# (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   f32_gemv.mojo  the F32 GEMV kernel and its CPU
#                  twin, plus the standalone CLI.
#
# Import the module files directly (from
# kernels.f32_gemv.f32_gemv import ...), the pattern
# the config package uses.
