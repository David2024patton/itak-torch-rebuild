# Cooperative-matrix SPIR-V artifacts

The `.spv` files in this folder are checked in on purpose, and this note
is how they are produced and verified.

## Why binaries are checked in

The K23 and K24 cooperative-matrix kernels load precompiled SPIR-V
(`include_bytes!` in `crates/wgpu-compute/src/kernels/k23_q4k_coopmat.rs`
and `k24_q4k_coopmat.rs`) because the wgpu/Naga path cannot compile or
validate this module: wgpu 27 has no cooperative-matrix IR. The GLSL
sources (`.comp`) sit beside the artifacts and are the source of truth;
the binaries are build outputs that the repo carries because the runtime
needs them as-is.

## How they are built

- `rebuild.sh` rebuilds the K23 artifact; `rebuild-k24.sh` does the
  same for K24. Both compile with `glslangValidator -V
  --target-env vulkan1.3`, the conservative floor for the KHR
  cooperative-matrix extension on this backend's Vulkan 1.4 devices.

## How they are verified

Each rebuild script:

1. validates the fresh artifact with `spirv-val`,
2. disassembles it with `spirv-dis` into the checked-in
   `.spv.dis.txt` beside the artifact, and
3. refuses to pass unless the disassembly carries the cooperative
   matrix ops its kernel exists for, per kernel: K23 (`rebuild.sh`)
   requires all four ops: `OpTypeCooperativeMatrixKHR`,
   `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`, and
   `OpCooperativeMatrixStoreKHR`. K24 (`rebuild-k24.sh`) requires the
   first three and refuses to pass if `OpCooperativeMatrixStoreKHR`
   is present: the v2 fold is in-register, so a store op in the K24
   artifact means it regressed to the K23 LDS round-trip.

On top of that, the Rust wrappers carry unit tests that walk the
checked-in artifact's instruction stream and require the same
per-kernel rule: `spirv_artifact_carries_coopmat_ops` in
`k23_q4k_coopmat.rs` requires all four ops, and
`spirv_artifact_carries_coopmat_ops_and_no_store` in
`k24_q4k_coopmat.rs` requires the first three plus the absence of
the store op, so a stale or swapped binary fails the workspace
test gate without a rebuild.
