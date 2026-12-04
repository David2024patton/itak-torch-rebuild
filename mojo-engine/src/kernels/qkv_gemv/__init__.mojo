# kernels.qkv_gemv package - the fused QKV GEMV
# family (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   qkv_gemv.mojo  the fused QKV kernels (standing,
#                  mixed-V, and the staged-VDR V
#                  variant), the segment helpers, and
#                  the CPU twins.
#
# Import the module files directly (from
# kernels.qkv_gemv.qkv_gemv import ...), the pattern
# the config package uses.
