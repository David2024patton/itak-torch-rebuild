# kernels.verify_gemv package - the device-vs-CPU
# GEMV verification kernels (foldered by cycle-2
# critic fix G227).
#
# One job per file:
#   verify_gemv.mojo  the standalone verifier: device
#                     GEMV kernels for the proven
#                     dtypes against their CPU twins.
#
# Import the module files directly (from
# kernels.verify_gemv.verify_gemv import ...), the
# pattern the config package uses.
