# kernels.gemm package - the batched prefill GEMM
# family (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   gemm.mojo           the register-tiled F32-operand
#                       GEMMs and their CPU twins.
#   gemm_wmma.mojo      the F2 WMMA GEMMs and the
#                       header-cache variants.
#   gemm_f16_wmma.mojo  the dequantize-once F16 WMMA
#                       GEMMs (wide, big-tile,
#                       double-buffered).
#   gemm_wmma_wide.mojo the W1 wide-tile WMMA GEMMs.
#
# Import the module files directly (from
# kernels.gemm.gemm import ...), the pattern the
# config package uses.
