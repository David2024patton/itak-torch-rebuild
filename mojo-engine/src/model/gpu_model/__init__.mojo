# gpu_model package - the resident GPU model
# (cycle-2 fix G063): the struct and its open/session
# surface live in open.mojo; the decode, prefill, and
# capture method bodies live in the sibling slices as
# free functions the struct's one-line methods delegate
# to. This facade re-exports GpuGlimmerModel so
# `from model.gpu_model import GpuGlimmerModel` keeps
# working unchanged.

from model.gpu_model.open import GpuGlimmerModel
