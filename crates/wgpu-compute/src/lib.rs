//! `wgpu-compute`: the wgpu (Vulkan) implementation of
//! [`muse_glimmer::Compute`], sibling to `cpu-compute`.
//!
//! Naming: PLAN.md and BACKEND.md call the backend family
//! `itak-backend` (the backend trait, `detect()`, and its
//! implementations under one module contract). The implementations
//! land as their own crates beside each other, the way
//! `cpu-compute` landed for the CPU SIMD slot without taking the
//! family name; this crate is the family's wgpu member, and its
//! [`detect`] is the family's hardware detection: adapter facts,
//! a written selection policy, granted-limits verification, and
//! the chosen adapter recorded for the health surface.
//!
//! What is real in this landing (TODO T-4.2, first tiers):
//!
//! - **Device selection** ([`detect`]): Vulkan discrete GPU or a
//!   named refusal listing every adapter seen. llvmpipe counts as
//!   no adapter, per BACKEND.md Section 6. The device opens with
//!   the adapter's own limits and the granted limits are verified
//!   against the kernels' floor before anything runs.
//! - **K1, the Q4_K dequant GEMV** ([`kernels::k1_q4k_gemv`]):
//!   77.3 percent of Glimmer's streamed bytes, reading the ggml
//!   block layout directly in WGSL, checked against the `gguf`
//!   crate's CPU dequantizer plus `torch-math` on synthetic rows
//!   here and on the real file's tensors through the `k1_check`
//!   example, and benched against llama.cpp's measured 708 GB/s
//!   through the `k1_bench` example (results in BACKEND.md).
//! - **K2, the Q6_K dequant GEMV** ([`kernels::k2_q6k_gemv`]):
//!   17.1 percent of the stream (FFN down, attention V), tuned
//!   parallel shape in K1's family, with its own shipped
//!   geometry (1 row per workgroup, 256 threads; see
//!   k2_q6k_gemv::shipped_shape), with a host-side repack into a
//!   word-aligned device layout (the 210-byte block is not a
//!   whole number of words; the module docs own the reasoning).
//!   Checked and benched through the `k2_check` and `k2_bench`
//!   examples.
//! - **K3, the Q5_K dequant GEMV** ([`kernels::k3_q5k_gemv`]):
//!   the 202,048-row output head, two-dimensional dispatch over
//!   the 65,535-workgroup cap. Checked and benched through the
//!   `k3_check` and `k3_bench` examples.
//!
//! Also wired: K4 (RMSNorm, plain and weighted, plus the
//! residual add) and K7 (SwiGLU and the attention gate), so the
//! FFN runs end to end; K5 (RoPE plus KV append) and K6
//! (grouped-query attention over device-resident KV buffers,
//! with the `attention` crate's cache mirrored on the host for
//! positions and cross-checks), so attention runs end to end;
//! and K8 (the embedding gather in every dtype `cpu-compute`
//! accepts, plus the scale-then-softcap head finishing kernel,
//! proven against `muse_glimmer::softcap_scale`; the trait
//! path's model applies the finishing itself, the resident
//! path runs this kernel). A forward over this backend
//! therefore runs every step on the GPU. Nothing falls back
//! silently; per-op CPU composition is the caller's load-time
//! decision (BACKEND.md Section 6, level L2).
//!
//! The device-resident forward ([`session`]) composes the same
//! kernels without the trait's host round trips: weights
//! upload once, activations and KV stay on the device, and
//! each forward chunk is one command-buffer chain with only
//! the finished logits read back. The trait path remains the
//! executable reference; the resident path is pinned to it by
//! the cross-path session test.

// The coopmat device bridge (coopmat_bridge) is this
// crate's one unsafe site: it creates a Vulkan device
// through wgpu-hal's raw-device interop so the device
// can carry VK_KHR_cooperative_matrix. `deny` (not
// `forbid`) lets that one module opt in with an
// `#[allow(unsafe_code)]` and a written safety
// contract; unsafe anywhere else in the crate is a
// compile error.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod compute;
pub mod routing;
pub mod coopmat_bridge;
pub mod detect;
pub mod device;
pub mod dflash_session;
pub mod diag;
pub mod error;
pub mod kernels;
pub mod profile;
pub mod session;
pub mod timestamps;

pub use compute::WgpuCompute;
pub use detect::{detect, AdapterFacts, DetectPolicy};
pub use device::GpuContext;
pub use dflash_session::{
    DflashRawLayer, DflashRawWeights, DflashSession, DflashSessionConfig, DflashSessionStats,
};
pub use error::{Result, WgpuError};
pub use kernels::k10_q4k_gemm::{GemmShape, K10Call, K10Pipeline, GEMM_MAX_BATCH};
pub use kernels::k11_q6k_gemm::{K11Call, K11Pipeline};
pub use kernels::k12_q8_quant::{K12QuantCall, K12QuantPipeline};
pub use kernels::k13_q4k_mmq::{K13Call, K13Pipeline, MmqShape};
pub use kernels::k14_q6k_mmq::{K14Call, K14Pipeline};
pub use kernels::k15_q4k_mmq_wide::{K15Call, K15Pipeline, WideMmqShape};
pub use kernels::k16_q6k_mmq_wide::{K16Call, K16Pipeline};
pub use kernels::k17_dflash::{K17AttendCall, K17Pipeline, K17RotateCall};
pub use kernels::k18_small_batch::{
    K18Call, K18Q4KPipeline, K18Q5KPipeline, K18Q6KPipeline, SmallShape, SMALL_MAX_BATCH,
};
pub use kernels::k19_q4k_mmv::{K19Call, K19Pipeline, MmvShape, MMV_MAX_BATCH, MMV_MIN_BATCH};
pub use kernels::k1_q4k_gemv::{
    K1ActGeom, K1Call, K1Pipeline, K1Shape, K1Weights, ACT_GATED, ACT_NONE, ACT_SWIGLU,
};
pub use kernels::k20_q6k_mmv::{K20Call, K20Pipeline};
pub use kernels::k21_q5k_mmv::{K21Call, K21Pipeline, K21Shape};
pub use kernels::k21_q5k_mmv_finish::{K21FinishCall, K21FinishPipeline};
pub use kernels::k22_q4k_mmq::{k22_staging_bytes, K22Call, K22Pipeline};
pub use kernels::k23_q4k_mmq::{k23_staging_bytes, K23Call, K23Pipeline};
pub use kernels::k2_q6k_gemv::{K2Call, K2Pipeline, K2Shape, K2Weights};
pub use kernels::k3_q5k_gemv::{
    K3Call, K3Pipeline, K3Shape, K3Weights, FINISH_NONE, FINISH_SCALE, FINISH_SOFTCAP,
};
pub use kernels::k4_rmsnorm::{K4Call, K4Pipeline};
pub use kernels::k5_rope_kv::{K5AppendCall, K5Pipeline, K5RotateCall};
pub use kernels::k6_attention::{
    AttendGeom, DeviceKv, GpuKvState, K6FlashCall, K6Pipeline, K6ReduceCall, K6ScoresCall, LayerKv,
};
pub use kernels::k7_swiglu::{K7Call, K7Pipeline};
pub use kernels::k8_head::{
    K8ArgmaxCall, K8FinishCall, K8GatherRowsCall, K8Pipeline, ARGMAX_GROUPS,
};
pub use kernels::k9_attn_prep::{K9Pipeline, K9PrepCall, PrepArgs};
pub use profile::{
    AdapterKey, CalibrationProfile, ProfileLoad, PROFILE_FORMAT_VERSION, PROFILE_PATH_ENV,
};
pub use session::{ProjBench, ProjBenchCall, ResidentSession, SessionStats};
pub use timestamps::{
    argmax_of, build_git, build_version, capture_sidecar_path, diff_capture_records,
    diff_manifest_fields, fingerprint_f32, fingerprint_hex, fingerprint_model_file,
    fingerprint_u32, manifest_fields, manifest_sidecar_path, parse_capture_csv,
    register_model_file, registered_model_file, render_capture_csv, CaptureDiff, CaptureDivergence,
    CaptureRecord, DiagAccumulator, DiagMode, DiagRecorder, DiagStamp, DispatchMeta,
    DispatchRecord, Fnv1a64, KernelSummary, ModelFileInfo, RunManifest, MODEL_FINGERPRINT_METHOD,
};
