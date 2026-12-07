# gpu package: the MAX device plumbing for the Mojo/MAX
# telemetry: the modules in this package emit spans
# through the telemetry seam (cycle-2 fix G078).
# engine (Wave C lane C1, 2026-11-07).
#
# context.mojo: GpuRuntime (DeviceContext ownership, budget
# accounting against MOJO_ENGINE_GPU_BUDGET_BYTES, upload /
# download / zero-filled buffer helpers, named refusals).
# weights.mojo: DeviceWeights (one device buffer per tensor
# slot, uploaded once from the CPU GlimmerModel's cache).
# device_kv.mojo: DeviceKvCache (B1's layout on device, one-row
# staging + scatter append, whole-buffer copies forbidden).
# device_kv_plan.mojo / device_kv_kernels.mojo: its pure
# layout/append/checkpoint planning and its six kernels plus
# the kv_append_slots_consecutive host helper
# (split out cycle-2 G061; device_kv.mojo re-exports them).
# device_kv_bf16.mojo / device_kv_f16.mojo /
# device_kv_fp8.mojo: the half-precision and FP8 device
# KV stores (cast-on-read widening pairs, per-head FP8
# scales), each with its own _plan / _kernels siblings on
# the same split. kv_store.mojo: the DeviceKvStore trait all
# four stores conform to. kv_checkpoint_route.mojo: the
# checkpoint/rewind route over the stores. load_plan.mojo:
# the load budget plan and its session ledger.
# scratch.mojo: the decode step's pooled device scratch.
