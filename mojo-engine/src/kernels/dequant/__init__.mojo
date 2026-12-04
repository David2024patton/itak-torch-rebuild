# kernels.dequant package - the dequantization family
# (foldered by cycle-2 critic fix G227).
#
# One job per file:
#   dequant.mojo      per-element and whole-tensor
#                     dequantizers for the GGUF types,
#                     the DT_* type-id constants, and
#                     the tabled IQ dispatcher.
#   dequant_f16.mojo  the dequantize-once F16 kernels
#                     for the prefill WMMA route.
#   f16conv.mojo      the f16 conversion leaf (cycle-2
#                     fix G192): f16_to_f32 and its
#                     pointer/list/GPU siblings, one
#                     definition for the whole tree.
#
# Import the module files directly (from
# kernels.dequant.dequant import ...), the pattern
# the config package uses.
