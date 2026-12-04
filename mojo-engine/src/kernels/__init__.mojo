# kernels package: Mojo/MAX GPU kernels, one folder per
# kernel family (cycle-2 critic fix G227; the shape
# kernels.iq established).
#
# One folder per family, each with its own __init__.mojo
# carrying the one-job-per-file map:
#   dequant/        dequantizers, DT_* ids, f16 leaf.
#   f32_gemv/       the F32 GEMV.
#   gate_up_gemv/   the fused gate+up GEMV.
#   gemm/           the batched prefill GEMMs.
#   iq/             the grid IQ decoders.
#   k1_gemv/        the K1 Q4_K GEMV.
#   q5k_gemv/       the Q5_K GEMV family.
#   q6k_gemv/       the Q6_K GEMV family.
#   qkv_gemv/       the fused QKV GEMV.
#   standalone_cli/ the standalone kernels' CLI harness.
#   verify_gemv/    the device-vs-CPU GEMV verifier.
#
# Import the module files directly (from
# kernels.q6k_gemv.q6k_gemv import ...), the pattern the
# config package uses.
