# gpu package: the MAX device plumbing for the Mojo/MAX
# engine (Wave C lane C1, 2026-11-07).
#
# context.mojo: GpuRuntime (DeviceContext ownership, budget
# accounting against MOJO_ENGINE_GPU_BUDGET_BYTES, upload /
# download / zero-filled buffer helpers, named refusals).
# weights.mojo: DeviceWeights (one device buffer per tensor
# slot, uploaded once from the CPU GlimmerModel's cache).
# device_kv.mojo: DeviceKvCache (B1's layout on device, one-row
# staging + scatter append, whole-buffer copies forbidden).
# device_kv_bf16.mojo / device_kv_f16.mojo /
# device_kv_fp8.mojo: the half-precision and FP8 device
# KV stores (cast-on-read widening pairs, per-head FP8
# scales). kv_store.mojo: the DeviceKvStore trait all
# four stores conform to. kv_checkpoint_route.mojo: the
# checkpoint/rewind route over the stores. load_plan.mojo:
# the load budget plan and its session ledger.
# scratch.mojo: the decode step's pooled device scratch.
