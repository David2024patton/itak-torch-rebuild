//! [`WgpuCompute`]: the wgpu backend behind `muse_glimmer::Compute`.
//!
//! What runs on the device: `proj` (and through it `lm_head`)
//! for Q4_K, Q6_K, and Q5_K tensors, through kernels K1, K2,
//! and K3 respectively, selected by the tensor's dtype; the
//! norms and the residual add through K4; `attention` end to
//! end, with K5 rotating Q and K on the sliding layers and
//! appending the rotated keys and the values into this
//! backend's own resident KV buffers, and K6 running the
//! scores and the online-softmax reduce over them (the host
//! mirror in the backend's KV state holds the same rows, so
//! the device buffers and the `Cache` trait's position
//! contract cannot drift apart); `swiglu_ffn` end to end
//! (K1 gate and up, K7 activation, K2 down) with `attn_gate`
//! through K7; and the embedding gather through K8. Nothing
//! is silently substituted: BACKEND.md Section 6 puts per-op
//! CPU fallback at load time as the caller's disclosed
//! composition decision, so this backend never detours a
//! step to the CPU behind the caller's back.
//!
//! The device-resident forward (the session in
//! `crate::session`, with the DFlash draft session beside
//! it) is the crate's other half: it keeps the whole forward
//! on the device and routes its projections through the
//! wider kernel ladder (the K9 to K24 products, the split-K
//! reducer, and the cooperative-matrix variants) under the
//! routing switches resolved in this module. The shipped
//! defaults at this writing: the MMV ceiling is 16, staged
//! flash is on, the K21F head route is on, the cooperative
//! matrix rung is on with K24 selected, split-K is fixed
//! factor 4, and F16 KV storage is off; each switch keeps
//! its named env override and its fail-closed fallback.
//!
//! Data path, stated plainly: weight tensors upload once and are
//! cached by name (per-tensor device buffers, BACKEND.md
//! Section 5); each `proj` call uploads its input rows and reads
//! its output rows back, because the trait's currency is host
//! slices. When the forward itself becomes device-resident, the
//! per-call transfers are what go away; the kernels and the cache
//! stay.

use std::cell::RefCell;
use std::collections::HashMap;

use muse_glimmer::{
    AttentionRequest, Cache, Compute, Dtype, GlimmerConfig, GlimmerError, LayerKind, LayerWeights,
    Result, TensorView,
};

use crate::detect::{detect, DetectPolicy};
use crate::device::GpuContext;
use crate::kernels::k10_q4k_gemm::K10Pipeline;
use crate::kernels::k11_q6k_gemm::K11Pipeline;
use crate::kernels::k12_q8_quant::K12QuantPipeline;
use crate::kernels::k13_q4k_mmq::K13Pipeline;
use crate::kernels::k14_q6k_mmq::K14Pipeline;
use crate::kernels::k15_q4k_mmq_wide::K15Pipeline;
use crate::kernels::k16_q6k_mmq_wide::K16Pipeline;
use crate::kernels::k17_dflash::K17Pipeline;
use crate::kernels::k18_small_batch::{K18Q4KPipeline, K18Q5KPipeline, K18Q6KPipeline};
use crate::kernels::k19_q4k_mmv::K19Pipeline;
use crate::kernels::k1_q4k_gemv::{K1Pipeline, K1Weights, ACT_GATED, ACT_NONE, ACT_SWIGLU};
use crate::kernels::k20_q6k_mmv::K20Pipeline;
use crate::kernels::k21_q5k_mmv::K21Pipeline;
use crate::kernels::k21_q5k_mmv_finish::K21FinishPipeline;
use crate::kernels::k22_q4k_mmq::K22Pipeline;
use crate::kernels::k23_q4k_coopmat::K23Pipeline as K23CoopmatPipeline;
use crate::kernels::k23_q4k_mmq::K23Pipeline;
use crate::kernels::k24_q4k_coopmat::K24Pipeline as K24CoopmatPipeline;
use crate::kernels::k2_q6k_gemv::{K2Pipeline, K2Weights};
use crate::kernels::k3_q5k_gemv::{K3Pipeline, K3Weights};
use crate::kernels::k4_rmsnorm::K4Pipeline;
use crate::kernels::k5_rope_kv::K5Pipeline;
use crate::kernels::k6_attention::{AttendGeom, GpuKvState, K6Pipeline};
use crate::kernels::k7_swiglu::K7Pipeline;
use crate::kernels::k8_head::K8Pipeline;
use crate::kernels::k9_attn_prep::K9Pipeline;

use crate::diag::dbg_log;

pub use crate::routing::{
    CHUNKED_GEMV_MAX_ROWS_ENV, COOPMAT_ENV, COOPMAT_V2_ENV, DEFAULT_CHUNKED_GEMV_MAX_ROWS,
    DEFAULT_COOPMAT,
    DEFAULT_COOPMAT_V2, DEFAULT_K21F_HEAD, DEFAULT_MMV_MAX_ROWS, DEFAULT_SMALL_BATCH_MAX_ROWS,
    DEFAULT_WIDE_MIN_ROWS, FLASH_STAGED_ENV, K21F_HEAD_ENV, K22_MMQ_ENV, K23_MMQ_ENV,
    KV_F16_ENV, MMQ_SPLITK_ENV, MMV_MAX_ROWS_ENV, SMALL_BATCH_MAX_ROWS_ENV, WIDE_MIN_ROWS_ENV,
};
pub(crate) use crate::routing::flash_coopmat::{
    log_coopmat_fallback, log_flash_staged_fallback, resolve_coopmat, resolve_flash_staged,
    resolve_k23_mmq,
};
pub(crate) use crate::routing::head_storage::{
    log_coopmat_v2_fallback, log_k21f_head_fallback, log_kv_f16_fallback, resolve_coopmat_v2,
    resolve_k21f_head, resolve_kv_f16,
};
pub(crate) use crate::routing::ladder_switches::{resolve_chunked_gemv_max_rows, resolve_k22_mmq};
#[cfg(test)]
pub(crate) use crate::routing::mmv_bands::default_mmv_bands;
pub(crate) use crate::routing::mmv_bands::{
    load_construction_profile, log_mmv_band_fallbacks, log_mmv_profile_cell_fallbacks,
    mmv_shape_of,
    resolve_mmv_bands_with_profile, MmvBands, MmvFamily, MmvShape,
};
pub(crate) use crate::routing::mmv_ceiling::{
    resolve_mmv_max_rows_with_profile, resolve_small_batch_max_rows, resolve_wide_min_rows,
};
pub(crate) use crate::routing::splitk::{
    log_mmq_splitk_fallback, mmq_splitk_factor, resolve_mmq_splitk, MmqSplitK,
};

/// Build a [`GlimmerError::StepFailed`] for `step` with `detail`.
fn step_failed(step: &'static str, detail: impl Into<String>) -> GlimmerError {
    GlimmerError::StepFailed {
        step,
        detail: detail.into(),
    }
}

/// The mainline ggml type id of a [`Dtype`], for naming types in
/// refusals (the table is pinned in `muse-glimmer`'s weights
/// module; `Bf16` is 30).
fn dtype_id(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::Q4_0 => 2,
        Dtype::Q8_0 => 8,
        Dtype::Q2K => 10,
        Dtype::Q3K => 11,
        Dtype::Q4K => 12,
        Dtype::Q5K => 13,
        Dtype::Q6K => 14,
        Dtype::Bf16 => 30,
        Dtype::Unknown(id) => id,
    }
}

/// A weight tensor resident on the device, in whichever kernel's
/// layout its dtype dictates. The cache keys these by tensor
/// name, and the name is an identity: a later tensor arriving
/// under a cached name with a different dtype or geometry is a
/// refusal, not a re-upload.
#[derive(Debug)]
enum CachedWeights {
    /// Q4_K, through kernel K1.
    Q4K(K1Weights),
    /// Q6_K, through kernel K2.
    Q6K(K2Weights),
    /// Q5_K, through kernel K3.
    Q5K(K3Weights),
}

impl CachedWeights {
    /// The (input width, output rows, raw byte length) the
    /// cached upload was made from.
    fn geometry(&self) -> (usize, usize, u64) {
        match self {
            CachedWeights::Q4K(w) => (w.in_features, w.out_rows, w.byte_len),
            CachedWeights::Q6K(w) => (w.in_features, w.out_rows, w.byte_len),
            CachedWeights::Q5K(w) => (w.in_features, w.out_rows, w.byte_len),
        }
    }

    /// The kernel name this entry's dtype runs through, for
    /// refusal messages.
    fn kernel(&self) -> &'static str {
        match self {
            CachedWeights::Q4K(_) => "K1 (Q4_K)",
            CachedWeights::Q6K(_) => "K2 (Q6_K)",
            CachedWeights::Q5K(_) => "K3 (Q5_K)",
        }
    }
}

/// The wgpu [`Compute`] backend. Constructing one selects an
/// adapter and opens a device (see [`crate::detect`]), so
/// construction is the fallible step; a constructed backend has a
/// live device and every kernel pipeline compiled. Stateful in
/// exactly one way, like `cpu-compute`: it owns the KV cache of
/// the one sequence it is serving (device buffers plus a host
/// mirror, in [`GpuKvState`]). Construct one per sequence, and
/// call [`WgpuCompute::reset`] to abandon a sequence and start
/// over.
#[derive(Debug)]
pub struct WgpuCompute {
    ctx: GpuContext,
    k1: K1Pipeline,
    k1_gated: K1Pipeline,
    k1_swiglu: K1Pipeline,
    k2: K2Pipeline,
    k2_swiglu: K2Pipeline,
    k3: K3Pipeline,
    k4: K4Pipeline,
    k5: K5Pipeline,
    k6: K6Pipeline,
    k7: K7Pipeline,
    k8: K8Pipeline,
    k9: K9Pipeline,
    k10: Option<K10Pipeline>,
    k10_gated: Option<K10Pipeline>,
    k10_swiglu: Option<K10Pipeline>,
    k11: Option<K11Pipeline>,
    k11_swiglu: Option<K11Pipeline>,
    k12: K12QuantPipeline,
    k12_gated: K12QuantPipeline,
    k12_swiglu: K12QuantPipeline,
    k13: Option<K13Pipeline>,
    k14: Option<K14Pipeline>,
    k22: Option<K22Pipeline>,
    k22_mmq: bool,
    /// Whether the resident session routes multi-row
    /// attention calls through K6's staged flash form,
    /// resolved once at construction from
    /// [`FLASH_STAGED_ENV`], never a constant compiled into
    /// the routing. The pipeline itself lives in the K6 set
    /// and may be absent on a low-storage device; the
    /// session checks both.
    flash_staged: bool,
    k23: Option<K23Pipeline>,
    k23_mmq: bool,
    k23_coopmat: Option<K23CoopmatPipeline>,
    coopmat: bool,
    /// The MMQ split-K routing config for the standard
    /// products, resolved once at construction from
    /// [`MMQ_SPLITK_ENV`], never a constant compiled into
    /// the routing. The split pipelines live inside the
    /// K13/K14 pipelines and are built regardless of this
    /// config; the session reads the mode and the factor
    /// rule at plan build.
    mmq_splitk: MmqSplitK,
    k24_coopmat: Option<K24CoopmatPipeline>,
    coopmat_v2: bool,
    k15: Option<K15Pipeline>,
    k16: Option<K16Pipeline>,
    wide_min_rows: u32,
    k17: K17Pipeline,
    k18_q4k: Option<K18Q4KPipeline>,
    k18_q6k: Option<K18Q6KPipeline>,
    k18_q5k: Option<K18Q5KPipeline>,
    small_batch_max_rows: u32,
    k19: K19Pipeline,
    k20: K20Pipeline,
    k21: K21Pipeline,
    // The finish-carrying K21 pipeline: read by the
    // resident session's block head routing
    // (bench/k21-finish-2026-11-06.md).
    k21_finish: K21FinishPipeline,
    /// Whether the resident session's block head may
    /// route to the finish-carrying K21 form at all:
    /// resolved once at construction from
    /// [`K21F_HEAD_ENV`], never a constant compiled
    /// into the routing. `true` (the shipped default,
    /// [`DEFAULT_K21F_HEAD`]) lets the route prepare
    /// wherever the shared band admits the block
    /// batch; `false` (the explicit `0`, or a
    /// fail-closed unrecognized value) keeps the
    /// block head on the K3 fused call no matter
    /// where the shared MMV ceiling sits. The route
    /// additionally requires the shared band to admit
    /// the block batch (see
    /// `session::try_mmv_q5k_finish`).
    k21f_head: bool,
    /// Whether the resident session stores its KV as
    /// packed f16 instead of f32: resolved once at
    /// construction from [`KV_F16_ENV`], never a
    /// constant compiled into the storage. `false` is
    /// the shipped default (unset, explicit `0`, or a
    /// fail-closed unrecognized value): the session's
    /// buffers and dispatch shapes are then exactly
    /// the f32 composition. `true` (the exact value
    /// `1` only) selects f16 storage at session
    /// construction; the conversion happens on write
    /// in K9's f16 preparation form and on read inside
    /// K6's f16 flash forms (see
    /// bench/f16-kv-2026-11-07.md).
    kv_f16: bool,
    mmv_max_rows: u32,
    mmv_bands: MmvBands,
    /// The calibration profile that governed this
    /// backend's MMV resolution, as its adapter key's
    /// one-line description, or `None` when no profile
    /// loaded (uncalibrated machine, or a profile that
    /// failed verification): kept so the capture
    /// manifest can state which profile a run ran
    /// under, or that none did. The profile's values
    /// themselves are already folded into
    /// `mmv_max_rows` and `mmv_bands` at construction.
    mmv_profile_key: Option<String>,
    chunked_gemv_max_rows: u32,
    weights: RefCell<HashMap<String, CachedWeights>>,
    kv: RefCell<Option<GpuKvState>>,
}

impl WgpuCompute {
    /// Open a backend under the default selection policy (discrete
    /// Vulkan or refusal).
    ///
    /// # Errors
    ///
    /// [`crate::error::WgpuError::NoSuitableAdapter`] when no adapter qualifies,
    /// plus the device and pipeline failures of
    /// [`WgpuCompute::with_policy`].
    pub fn new() -> crate::error::Result<Self> {
        Self::with_policy(&DetectPolicy::default())
    }

    /// Open a backend under an explicit selection policy.
    ///
    /// # Errors
    ///
    /// [`crate::error::WgpuError::NoSuitableAdapter`], [`crate::error::WgpuError::DeviceRequest`],
    /// [`crate::error::WgpuError::LimitShortfall`], or [`crate::error::WgpuError::Pipeline`]
    /// when device opening or pipeline compilation fails.
    pub fn with_policy(policy: &DetectPolicy) -> crate::error::Result<Self> {
        Self::from_context(detect(policy)?)
    }

    /// Build a backend over an already-opened context.
    ///
    /// # Errors
    ///
    /// [`crate::error::WgpuError::Pipeline`] when any kernel
    /// shader fails to compile.
    pub fn from_context(ctx: GpuContext) -> crate::error::Result<Self> {
        let k1 = K1Pipeline::new(&ctx.device)?;
        let k1_gated = K1Pipeline::with_shape_act(
            &ctx.device,
            crate::kernels::k1_q4k_gemv::shipped_shape(ctx.device.features()),
            ACT_GATED,
        )?;
        let k1_swiglu = K1Pipeline::with_shape_act(
            &ctx.device,
            crate::kernels::k1_q4k_gemv::shipped_shape(ctx.device.features()),
            ACT_SWIGLU,
        )?;
        let k2 = K2Pipeline::new(&ctx.device)?;
        let k2_swiglu = K2Pipeline::with_shape_act(
            &ctx.device,
            crate::kernels::k2_q6k_gemv::shipped_shape(ctx.device.features()),
            ACT_SWIGLU,
        )?;
        let k3 = K3Pipeline::new(&ctx.device)?;
        let k4 = K4Pipeline::new(&ctx.device)?;
        let k5 = K5Pipeline::new(&ctx.device)?;
        let k6 = K6Pipeline::new(&ctx.device)?;
        let k7 = K7Pipeline::new(&ctx.device)?;
        let k8 = K8Pipeline::new(&ctx.device)?;
        let k9 = K9Pipeline::new(&ctx.device)?;
        // The prefill GEMMs are the one optional pipeline set:
        // a device granting too little workgroup storage for
        // the smallest staged tile gets `None` here, and the
        // resident session keeps its GEMV chunk plans on it
        // (the K10 module docs own the fallback contract).
        let k10 = K10Pipeline::for_device(&ctx.device, ACT_NONE)?;
        let k10_gated = K10Pipeline::for_device(&ctx.device, ACT_GATED)?;
        let k10_swiglu = K10Pipeline::for_device(&ctx.device, ACT_SWIGLU)?;
        let k11 = K11Pipeline::for_device(&ctx.device, ACT_NONE)?;
        let k11_swiglu = K11Pipeline::for_device(&ctx.device, ACT_SWIGLU)?;
        // The prefill MMQ set: the quantizer (K12) is
        // unconditional (its workgroup footprint is two
        // 256-entry arrays), while the product kernels
        // (K13/K14) are optional on the same terms as the
        // GEMMs: a device granting too little workgroup
        // storage for their staging sets gets `None`, and the
        // resident session keeps its GEMM chunk plans there
        // (the K13 module docs own the fallback contract).
        let k12 = K12QuantPipeline::new(&ctx.device, ACT_NONE)?;
        let k12_gated = K12QuantPipeline::new(&ctx.device, ACT_GATED)?;
        let k12_swiglu = K12QuantPipeline::new(&ctx.device, ACT_SWIGLU)?;
        let k13 = K13Pipeline::for_device(&ctx.device)?;
        let k14 = K14Pipeline::for_device(&ctx.device)?;
        // The K22 Q4_K MMQ prototype (the register-
        // organization rework of K13): optional on the
        // same terms as the standard MMQ set, and built
        // regardless of its routing switch so a shader
        // defect fails at construction, not on first
        // routed use. Only its routing is config, read
        // here (see K22_MMQ_ENV); the default keeps it
        // out of the ladder until the server proof
        // moves it.
        let k22 = K22Pipeline::for_device(&ctx.device)?;
        let k22_mmq = resolve_k22_mmq(std::env::var(K22_MMQ_ENV).ok().as_deref());
        dbg_log!(
            "mmq k22 config: enabled={k22_mmq} (env {K22_MMQ_ENV}, only \"1\" enables); \
             k22={}",
            k22.is_some()
        );
        // The staged flash form (K6's blocked rework of
        // the shipped flash): its pipeline was built (or
        // not) inside the K6 set above, on the device's
        // workgroup-storage grant; only its routing is
        // config, read here (see FLASH_STAGED_ENV). The
        // config line names both halves, so a run log shows
        // a switch that cannot engage (enabled with no
        // pipeline) instead of silently timing the shipped
        // form under the staged name.
        let flash_staged_raw = std::env::var(FLASH_STAGED_ENV).ok();
        let flash_staged = resolve_flash_staged(flash_staged_raw.as_deref());
        log_flash_staged_fallback(flash_staged_raw.as_deref());
        dbg_log!(
            "flash staged config: enabled={flash_staged} (env {FLASH_STAGED_ENV}, \
             \"1\" or unset enables, \"0\" disables); staged pipeline={}",
            k6.flash_staged_available()
        );
        // The K23 Q4_K MMQ prototype (K13's organization
        // with llama's staging repack): optional on the
        // same terms as K22, and built regardless of its
        // routing switch so a shader defect fails at
        // construction, not on first routed use. Only its
        // routing is config, read here (see K23_MMQ_ENV);
        // the default keeps it out of the ladder until
        // the server proof moves it.
        let k23 = K23Pipeline::for_device(&ctx.device)?;
        let k23_mmq = resolve_k23_mmq(std::env::var(K23_MMQ_ENV).ok().as_deref());
        dbg_log!(
            "mmq k23 config: enabled={k23_mmq} (env {K23_MMQ_ENV}, only \"1\" enables); \
             k23={}",
            k23.is_some()
        );
        // The K23 Q4_K coopmat MMQ: constructible only
        // on a bridged device (the passthrough module is
        // legal only where the bridge enabled the
        // extension), so it is built from the context's
        // coopmat record rather than unconditionally;
        // its routing switch is read here (see
        // COOPMAT_ENV). The rung is the shipped default
        // since the wave20 verdict flip
        // (bench/coopmat-default-flip-2026-11-07.md);
        // on a stock device the pipeline is absent and
        // the rung refuses by name at plan build.
        let k23_coopmat = match &ctx.coopmat {
            Some(info) => K23CoopmatPipeline::for_device(&ctx.device, info)?,
            None => None,
        };
        let coopmat_raw = std::env::var(COOPMAT_ENV).ok();
        let coopmat = resolve_coopmat(coopmat_raw.as_deref());
        log_coopmat_fallback(coopmat_raw.as_deref());
        dbg_log!(
            "mmq coopmat config: enabled={coopmat} (env {COOPMAT_ENV}, \
             \"1\" or unset enables, \"0\" disables); \
             k23_coopmat={}",
            k23_coopmat.is_some()
        );
        // The MMQ split-K routing config (see
        // MMQ_SPLITK_ENV): resolved here like every
        // routing switch; the split pipelines themselves
        // were built inside K13/K14 above regardless of
        // the mode, so a defect in either form fails at
        // construction. Default fixed 4 (the wave20
        // card verdict; bench/wave20-session-2026-11-07.md
        // leg 1, bench/splitk-default-flip-2026-11-07.md).
        let mmq_splitk_raw = std::env::var(MMQ_SPLITK_ENV).ok();
        log_mmq_splitk_fallback(mmq_splitk_raw.as_deref());
        let mmq_splitk = resolve_mmq_splitk(mmq_splitk_raw.as_deref());
        dbg_log!(
            "mmq splitk config: mode={} (env {MMQ_SPLITK_ENV}: unset is the shipped \
             default fixed:4, \"off\" disables, \"auto\" is the tile-count rule, \
             1..=8 a fixed factor; rollback {MMQ_SPLITK_ENV}=off)",
            mmq_splitk.describe()
        );
        // The K24 Q4_K coopmat MMQ v2: built beside K23
        // from the same bridge record, under the same
        // gates; its selector is read here (see
        // COOPMAT_V2_ENV). K24 is the rung's shipped
        // form since the wave20 verdict flip
        // (bench/coopmat-default-flip-2026-11-07.md);
        // the selector is consulted only when the
        // coopmat switch is on.
        let k24_coopmat = match &ctx.coopmat {
            Some(info) => K24CoopmatPipeline::for_device(&ctx.device, info)?,
            None => None,
        };
        let coopmat_v2_raw = std::env::var(COOPMAT_V2_ENV).ok();
        let coopmat_v2 = resolve_coopmat_v2(coopmat_v2_raw.as_deref());
        log_coopmat_v2_fallback(coopmat_v2_raw.as_deref());
        dbg_log!(
            "mmq coopmat v2 config: selected={coopmat_v2} (env {COOPMAT_V2_ENV}, \
             \"1\" or unset selects K24, \"0\" selects K23; consulted only when \
             the coopmat switch is on); \
             k24_coopmat={}",
            k24_coopmat.is_some()
        );
        let k17 = K17Pipeline::new(&ctx.device)?;
        // The wide-tile double-buffered MMQ set (K15/K16):
        // optional on the same terms as the standard MMQ
        // set (a device granting too little workgroup
        // storage for the double-buffered staging sets gets
        // `None`, and the session keeps its standard MMQ
        // form there). The row threshold at which the
        // session starts preferring them is config, read
        // here (see WIDE_MIN_ROWS_ENV).
        let k15 = K15Pipeline::for_device(&ctx.device)?;
        let k16 = K16Pipeline::for_device(&ctx.device)?;
        let wide_min_rows = resolve_wide_min_rows(std::env::var(WIDE_MIN_ROWS_ENV).ok().as_deref());
        dbg_log!(
            "mmq wide config: min_rows={wide_min_rows} (env {WIDE_MIN_ROWS_ENV}, \
             default {DEFAULT_WIDE_MIN_ROWS}); k15={} k16={}",
            k15.is_some(),
            k16.is_some()
        );
        // The small-batch product set (K18): optional on
        // the same terms as the MMQ sets (a device
        // granting too little workgroup storage for a
        // family's staging set gets `None` for it, and
        // the session keeps that family's GEMV form
        // there). The row threshold at which the session
        // starts preferring them is config, read here
        // (see SMALL_BATCH_MAX_ROWS_ENV); the default
        // keeps them out of the ladder until the server
        // proof moves it.
        let k18_q4k = K18Q4KPipeline::for_device(&ctx.device)?;
        let k18_q6k = K18Q6KPipeline::for_device(&ctx.device)?;
        let k18_q5k = K18Q5KPipeline::for_device(&ctx.device)?;
        let small_batch_max_rows =
            resolve_small_batch_max_rows(std::env::var(SMALL_BATCH_MAX_ROWS_ENV).ok().as_deref());
        dbg_log!(
            "small batch config: max_rows={small_batch_max_rows} (env \
             {SMALL_BATCH_MAX_ROWS_ENV}, default {DEFAULT_SMALL_BATCH_MAX_ROWS}); \
             k18 q4k={} q6k={} q5k={}",
            k18_q4k.is_some(),
            k18_q6k.is_some(),
            k18_q5k.is_some()
        );
        // The register-streaming products (K19 for
        // Q4_K, K20 for Q6_K, K21 for Q5_K): not optional
        // like the staging sets (their only workgroup
        // memory is their reduction partials, so no
        // device class refuses them), and built
        // unconditionally so a shader defect fails at
        // construction like K1's. Only their routing is
        // config (see MMV_MAX_ROWS_ENV); the shipped
        // default opens the gate to the kernels' full
        // band, the server proof having moved it on
        // 2026-11-06 (bench/baseline-session-2026-11-06.md
        // leg (d)), and the band table narrows the gate
        // per family and shape from there.
        let k19 = K19Pipeline::new(&ctx.device)?;
        let k20 = K20Pipeline::new(&ctx.device)?;
        let k21 = K21Pipeline::new(&ctx.device)?;
        // The finish-carrying form of K21, for the
        // Q5_K head sites: plain K21 cannot serve them
        // (they prepare K3 with the fused scale and
        // softcap finish), which is why the 2026-11-06
        // verdict shows K21 firing zero times in the
        // real forward. Built unconditionally like its
        // sibling. Only its block-head routing is
        // config, read here (see K21F_HEAD_ENV): the
        // route requires BOTH this switch on AND the
        // shared MMV band admitting the block batch.
        // The switch defaulted off after the 2026-11-07
        // defaults-confirmation identity failure
        // (bench/k21f-default-guard-2026-11-07.md) and
        // returned to on when the wave18 retest met
        // the guard's reopen criterion
        // (bench/k21f-retest-2026-11-07.md); an
        // unrecognized value fails closed and is
        // logged by name.
        let k21_finish = K21FinishPipeline::new(&ctx.device)?;
        let k21f_head_raw = std::env::var(K21F_HEAD_ENV).ok();
        let k21f_head = resolve_k21f_head(k21f_head_raw.as_deref());
        log_k21f_head_fallback(k21f_head_raw.as_deref());
        dbg_log!(
            "k21f head config: enabled={k21f_head} (env {K21F_HEAD_ENV}, \
             \"1\" or unset enables, \"0\" disables)"
        );
        // The resident session's KV storage format:
        // config only, read here (see KV_F16_ENV); the
        // pipelines for both formats were built inside
        // the K6 and K9 sets above, so a shader defect
        // in the f16 forms fails at construction, not on
        // first use. The default is off: f16 storage
        // ships behind this switch until the card
        // identity gate in bench/f16-kv-2026-11-07.md
        // passes.
        let kv_f16_raw = std::env::var(KV_F16_ENV).ok();
        let kv_f16 = resolve_kv_f16(kv_f16_raw.as_deref());
        log_kv_f16_fallback(kv_f16_raw.as_deref());
        dbg_log!(
            "kv storage config: f16={kv_f16} (env {KV_F16_ENV}, only \"1\" enables; \
             unset or \"0\" keeps f32)"
        );
        // The calibration profile for this adapter
        // (see crate::profile): measured routing values
        // from a prior calibration run on this exact
        // card and driver, loaded before the MMV policy
        // resolves so they take their precedence place
        // under the env overrides and over the shipped
        // table. No profile (the uncalibrated machine)
        // resolves exactly as before.
        let (mmv_profile, mmv_profile_key) = load_construction_profile(&ctx);
        let mmv_max_rows = resolve_mmv_max_rows_with_profile(
            std::env::var(MMV_MAX_ROWS_ENV).ok().as_deref(),
            mmv_profile.as_ref().and_then(|p| p.mmv_max_rows),
        );
        log_mmv_band_fallbacks(mmv_profile.as_ref());
        log_mmv_profile_cell_fallbacks(mmv_profile.as_ref());
        let mmv_bands =
            resolve_mmv_bands_with_profile(|name| std::env::var(name).ok(), mmv_profile.as_ref());
        dbg_log!(
            "mmv config: max_rows={mmv_max_rows} (env {MMV_MAX_ROWS_ENV}, \
             default {DEFAULT_MMV_MAX_ROWS}); profile {}; k19 shape {}, \
             k20 shape {}, k21 shape {}; bands {}",
            mmv_profile_key.as_deref().unwrap_or("none"),
            k19.shape().name(),
            k20.shape().name(),
            k21.shape().name(),
            mmv_bands.describe()
        );
        // The chunked-GEMV dispatch shape: no pipelines
        // of its own (it re-dispatches the GEMV kernels
        // over row windows), only the row threshold at
        // which the session prefers it over the single
        // GEMV dispatch, read here (see
        // CHUNKED_GEMV_MAX_ROWS_ENV); the default keeps
        // it out of the ladder until the head-to-head
        // proof moves it.
        let chunked_gemv_max_rows =
            resolve_chunked_gemv_max_rows(std::env::var(CHUNKED_GEMV_MAX_ROWS_ENV).ok().as_deref());
        dbg_log!(
            "chunked gemv config: max_rows={chunked_gemv_max_rows} (env \
             {CHUNKED_GEMV_MAX_ROWS_ENV}, default {DEFAULT_CHUNKED_GEMV_MAX_ROWS})"
        );
        dbg_log!("backend ready on {}", ctx.adapter.name);
        Ok(WgpuCompute {
            ctx,
            k1,
            k1_gated,
            k1_swiglu,
            k2,
            k2_swiglu,
            k3,
            k4,
            k5,
            k6,
            k7,
            k8,
            k9,
            k10,
            k10_gated,
            k10_swiglu,
            k11,
            k11_swiglu,
            k12,
            k12_gated,
            k12_swiglu,
            k13,
            k14,
            k22,
            k22_mmq,
            flash_staged,
            k23,
            k23_mmq,
            k23_coopmat,
            coopmat,
            mmq_splitk,
            k24_coopmat,
            coopmat_v2,
            k15,
            k16,
            wide_min_rows,
            k17,
            k18_q4k,
            k18_q6k,
            k18_q5k,
            small_batch_max_rows,
            k19,
            k20,
            k21,
            k21_finish,
            k21f_head,
            kv_f16,
            mmv_max_rows,
            mmv_bands,
            mmv_profile_key,
            chunked_gemv_max_rows,
            weights: RefCell::new(HashMap::new()),
            kv: RefCell::new(None),
        })
    }

    /// The device context this backend runs on.
    #[must_use]
    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    /// The K1 (Q4_K GEMV) pipeline. Crate-internal: the
    /// device-resident session ([`crate::session`]) composes the
    /// same pipelines this backend's trait implementation uses,
    /// so the two paths can never drift onto different kernels.
    pub(crate) fn k1(&self) -> &K1Pipeline {
        &self.k1
    }

    /// The K1 pipeline with the attention-gate activation
    /// fused in (the resident session's output projection).
    /// See [`WgpuCompute::k1`].
    pub(crate) fn k1_gated(&self) -> &K1Pipeline {
        &self.k1_gated
    }

    /// The K1 pipeline with the SwiGLU activation fused in
    /// (the resident session's down projection, when the down
    /// tensor is Q4_K). See [`WgpuCompute::k1`].
    pub(crate) fn k1_swiglu(&self) -> &K1Pipeline {
        &self.k1_swiglu
    }

    /// The K2 (Q6_K GEMV) pipeline. See [`WgpuCompute::k1`].
    pub(crate) fn k2(&self) -> &K2Pipeline {
        &self.k2
    }

    /// The K2 pipeline with the SwiGLU activation fused in
    /// (the resident session's down projection, when the down
    /// tensor is Q6_K). See [`WgpuCompute::k1`].
    pub(crate) fn k2_swiglu(&self) -> &K2Pipeline {
        &self.k2_swiglu
    }

    /// The K3 (Q5_K GEMV) pipeline. See [`WgpuCompute::k1`].
    pub(crate) fn k3(&self) -> &K3Pipeline {
        &self.k3
    }

    /// The K4 (RMSNorm and residual add) pipeline. See
    /// [`WgpuCompute::k1`].
    pub(crate) fn k4(&self) -> &K4Pipeline {
        &self.k4
    }

    /// The K6 (grouped-query attention) pipeline. See
    /// [`WgpuCompute::k1`].
    pub(crate) fn k6(&self) -> &K6Pipeline {
        &self.k6
    }

    /// The K7 (SwiGLU and attention gate) pipeline. See
    /// [`WgpuCompute::k1`].
    pub(crate) fn k7(&self) -> &K7Pipeline {
        &self.k7
    }

    /// The K8 (embedding gather and head finishing) pipeline.
    /// See [`WgpuCompute::k1`].
    pub(crate) fn k8(&self) -> &K8Pipeline {
        &self.k8
    }

    /// The K9 (fused attention preparation) pipeline. Only the
    /// device-resident session prepares its calls; the trait
    /// implementation composes K4 and K5 instead. See
    /// [`WgpuCompute::k1`].
    pub(crate) fn k9(&self) -> &K9Pipeline {
        &self.k9
    }

    /// The K10 (Q4_K GEMM) pipeline, when this device grants
    /// the workgroup storage its smallest tile needs. Only
    /// the device-resident session prepares its calls, for
    /// chunk plans at or past the GEMM row threshold; `None`
    /// is the session's signal to keep the GEMV form. See
    /// [`WgpuCompute::k1`].
    pub(crate) fn k10(&self) -> Option<&K10Pipeline> {
        self.k10.as_ref()
    }

    /// The K10 pipeline with the attention-gate activation
    /// fused in. See [`WgpuCompute::k10`].
    pub(crate) fn k10_gated(&self) -> Option<&K10Pipeline> {
        self.k10_gated.as_ref()
    }

    /// The K10 pipeline with the SwiGLU activation fused in.
    /// See [`WgpuCompute::k10`].
    pub(crate) fn k10_swiglu(&self) -> Option<&K10Pipeline> {
        self.k10_swiglu.as_ref()
    }

    /// The K11 (Q6_K GEMM) pipeline, when this device grants
    /// the workgroup storage. See [`WgpuCompute::k10`].
    pub(crate) fn k11(&self) -> Option<&K11Pipeline> {
        self.k11.as_ref()
    }

    /// The K11 pipeline with the SwiGLU activation fused in.
    /// See [`WgpuCompute::k10`].
    pub(crate) fn k11_swiglu(&self) -> Option<&K11Pipeline> {
        self.k11_swiglu.as_ref()
    }

    /// The K12 (Q8_1 activation quantizer) pipeline. Only the
    /// device-resident session prepares its calls, for chunk
    /// plans at or past the GEMM row threshold when an MMQ
    /// product pipeline exists to consume the quantized form.
    /// See [`WgpuCompute::k1`].
    pub(crate) fn k12(&self) -> &K12QuantPipeline {
        &self.k12
    }

    /// The K12 pipeline with the attention-gate activation
    /// applied before quantization. See [`WgpuCompute::k12`].
    pub(crate) fn k12_gated(&self) -> &K12QuantPipeline {
        &self.k12_gated
    }

    /// The K12 pipeline with the SwiGLU activation applied
    /// before quantization. See [`WgpuCompute::k12`].
    pub(crate) fn k12_swiglu(&self) -> &K12QuantPipeline {
        &self.k12_swiglu
    }

    /// The K13 (Q4_K MMQ) pipeline, when this device grants
    /// the workgroup storage its staging set needs. Only the
    /// device-resident session prepares its calls; `None` is
    /// the session's signal to keep the GEMM form. See
    /// [`WgpuCompute::k10`].
    pub(crate) fn k13(&self) -> Option<&K13Pipeline> {
        self.k13.as_ref()
    }

    /// The K14 (Q6_K MMQ) pipeline, when this device grants
    /// the workgroup storage. See [`WgpuCompute::k13`].
    pub(crate) fn k14(&self) -> Option<&K14Pipeline> {
        self.k14.as_ref()
    }

    /// The K22 (Q4_K MMQ, register-organization
    /// prototype) pipeline, when this device grants the
    /// workgroup storage its staging set needs. See
    /// [`WgpuCompute::k13`] for the fallback contract.
    pub(crate) fn k22(&self) -> Option<&K22Pipeline> {
        self.k22.as_ref()
    }

    /// Whether the resident session prefers the K22
    /// product over the standard K13 product for Q4_K MMQ
    /// projections: config resolved at construction from
    /// [`K22_MMQ_ENV`], never a constant compiled into the
    /// selection seam. `false` (the default) leaves the
    /// shipped ladder untouched.
    pub(crate) fn k22_mmq(&self) -> bool {
        self.k22_mmq
    }

    /// Whether the resident session routes multi-row
    /// attention calls through K6's staged flash form:
    /// config resolved at construction from
    /// [`FLASH_STAGED_ENV`], never a constant compiled into
    /// the routing. `true` is the default (the variable
    /// unset); the explicit off is the value `0` on the
    /// same variable. The session also requires
    /// the staged pipeline to exist on this device
    /// (`K6Pipeline::flash_staged_available`) and the call
    /// to carry more than one row.
    pub(crate) fn flash_staged(&self) -> bool {
        self.flash_staged
    }

    /// The K23 (Q4_K MMQ, staging-repack prototype)
    /// pipeline, when this device grants the workgroup
    /// storage its staging set needs. See
    /// [`WgpuCompute::k13`] for the fallback contract.
    pub(crate) fn k23(&self) -> Option<&K23Pipeline> {
        self.k23.as_ref()
    }

    /// Whether the resident session prefers the K23
    /// product over the standard K13 product for Q4_K MMQ
    /// projections (below K22's rung): config resolved at
    /// construction from [`K23_MMQ_ENV`], never a constant
    /// compiled into the selection seam. `false` (the
    /// default) leaves the shipped ladder untouched.
    pub(crate) fn k23_mmq(&self) -> bool {
        self.k23_mmq
    }

    /// The K23 (Q4_K coopmat MMQ) pipeline, present only
    /// on a device opened through the coopmat bridge
    /// whose probes passed. See [`WgpuCompute::k13`] for
    /// the fallback contract.
    pub(crate) fn k23_coopmat(&self) -> Option<&K23CoopmatPipeline> {
        self.k23_coopmat.as_ref()
    }

    /// Whether the resident session prefers the
    /// coopmat product over the other Q4_K MMQ forms:
    /// config resolved at construction from
    /// [`COOPMAT_ENV`], never a constant compiled into
    /// the selection seam. `true` is the shipped
    /// default since the wave20 verdict flip
    /// (bench/coopmat-default-flip-2026-11-07.md);
    /// `false` (the env's explicit `0`, the rollback)
    /// leaves the standard ladder untouched.
    pub(crate) fn coopmat(&self) -> bool {
        self.coopmat
    }

    /// The MMQ split-K routing config: config resolved
    /// at construction from [`MMQ_SPLITK_ENV`], never a
    /// constant compiled into the selection seam.
    /// The shipped default is [`DEFAULT_MMQ_SPLITK`]
    /// (fixed factor 4); [`MmqSplitK::Off`] is the
    /// explicit-off position and restores the unsplit
    /// ladder.
    pub(crate) fn mmq_splitk(&self) -> MmqSplitK {
        self.mmq_splitk
    }

    /// The split factor this backend's config selects
    /// for a projection with the given unsplit tile count
    /// and super-block columns (see [`mmq_splitk_factor`]
    /// for the rule). A factor of 1 means the unsplit
    /// product serves.
    pub(crate) fn mmq_splitk_factor_for(&self, tiles: u32, blocks_per_row: u32) -> u32 {
        mmq_splitk_factor(self.mmq_splitk, tiles, blocks_per_row)
    }

    /// The K24 (Q4_K coopmat MMQ v2, register-resident)
    /// pipeline, present only on a device opened through
    /// the coopmat bridge whose probes passed. See
    /// [`WgpuCompute::k13`] for the fallback contract.
    pub(crate) fn k24_coopmat(&self) -> Option<&K24CoopmatPipeline> {
        self.k24_coopmat.as_ref()
    }

    /// Whether the resident session prefers the K24
    /// coopmat v2 product over the K23 coopmat product
    /// when the coopmat routing switch is on: config
    /// resolved at construction from [`COOPMAT_V2_ENV`],
    /// never a constant compiled into the selection
    /// seam. `true` is the shipped default since the
    /// wave20 verdict flip
    /// (bench/coopmat-default-flip-2026-11-07.md);
    /// `false` (the env's explicit `0`, the rollback)
    /// leaves the coopmat rung serving K23 exactly.
    pub(crate) fn coopmat_v2(&self) -> bool {
        self.coopmat_v2
    }

    /// The K17 (DFlash NEOX rotate + draft attention)
    /// pipeline. Crate-internal: the draft session
    /// ([`crate::dflash_session`]) composes it.
    pub(crate) fn k17(&self) -> &K17Pipeline {
        &self.k17
    }

    /// The K15 (Q4_K wide-tile double-buffered MMQ)
    /// pipeline, when this device grants the workgroup
    /// storage its double-buffered staging set needs. See
    /// [`WgpuCompute::k13`] for the fallback contract.
    pub(crate) fn k15(&self) -> Option<&K15Pipeline> {
        self.k15.as_ref()
    }

    /// The K16 (Q6_K wide-tile double-buffered MMQ)
    /// pipeline, when this device grants the workgroup
    /// storage. See [`WgpuCompute::k15`].
    pub(crate) fn k16(&self) -> Option<&K16Pipeline> {
        self.k16.as_ref()
    }

    /// The chunk row count at or past which the resident
    /// session prefers the wide MMQ products (K15/K16)
    /// over the standard ones (K13/K14): config resolved
    /// at construction from [`WIDE_MIN_ROWS_ENV`], never a
    /// constant compiled into the selection seam.
    pub(crate) fn wide_min_rows(&self) -> u32 {
        self.wide_min_rows
    }

    /// The K18 (Q4_K small-batch) pipeline, when this
    /// device grants the workgroup storage its staging
    /// set needs. See [`WgpuCompute::k13`] for the
    /// fallback contract.
    pub(crate) fn k18_q4k(&self) -> Option<&K18Q4KPipeline> {
        self.k18_q4k.as_ref()
    }

    /// The K18 (Q6_K small-batch) pipeline, when this
    /// device grants the workgroup storage. See
    /// [`WgpuCompute::k18_q4k`].
    pub(crate) fn k18_q6k(&self) -> Option<&K18Q6KPipeline> {
        self.k18_q6k.as_ref()
    }

    /// The K18 (Q5_K small-batch) pipeline, when this
    /// device grants the workgroup storage. See
    /// [`WgpuCompute::k18_q4k`].
    pub(crate) fn k18_q5k(&self) -> Option<&K18Q5KPipeline> {
        self.k18_q5k.as_ref()
    }

    /// The largest batch row count at which the resident
    /// session prefers the small-batch products (K18)
    /// over the GEMV forms, inside the band from 2 rows
    /// up: config resolved at construction from
    /// [`SMALL_BATCH_MAX_ROWS_ENV`], never a constant
    /// compiled into the selection seam. The shipped
    /// default (1) routes nothing.
    pub(crate) fn small_batch_max_rows(&self) -> u32 {
        self.small_batch_max_rows
    }

    /// The K19 (Q4_K register-streaming small-batch)
    /// pipeline. Unconditional: the kernel's only
    /// workgroup memory is its reduction partials, so no
    /// device class refuses it (contrast the K18 staging
    /// sets, which are `Option`s). It is still only
    /// routed to under [`WgpuCompute::mmv_max_rows`].
    pub(crate) fn k19(&self) -> &K19Pipeline {
        &self.k19
    }

    /// The K20 (Q6_K register-streaming small-batch)
    /// pipeline. Unconditional: the kernel's only
    /// workgroup memory is its reduction partials, so no
    /// device class refuses it (contrast the K18 staging
    /// sets, which are `Option`s). It is still only
    /// routed to under [`WgpuCompute::mmv_max_rows`].
    pub(crate) fn k20(&self) -> &K20Pipeline {
        &self.k20
    }

    /// The K21 (Q5_K register-streaming small-batch)
    /// pipeline. Unconditional: its only workgroup
    /// memory is the reduction partials, so no device
    /// class refuses it. See [`WgpuCompute::k18_q4k`]
    /// for the staged sets' fallback contract.
    pub(crate) fn k21(&self) -> &K21Pipeline {
        &self.k21
    }

    /// The K21 finish-carrying pipeline (the Q5_K
    /// register-streaming small-batch product with
    /// K3's fused head finish at its reduction's final
    /// store), for the resident session's Q5_K head
    /// sites. Registered at construction; the block
    /// head site routes to it through the session's
    /// finish ladder rung (see
    /// bench/k21-finish-2026-11-06.md), and only when
    /// [`WgpuCompute::k21f_head`] also allows it.
    pub(crate) fn k21_finish(&self) -> &K21FinishPipeline {
        &self.k21_finish
    }

    /// Whether the resident session's block head may
    /// route its Q5_K product to the finish-carrying
    /// K21 form: config resolved at construction from
    /// [`K21F_HEAD_ENV`], never a constant compiled
    /// into the selection seam. `true` (the shipped
    /// default, [`DEFAULT_K21F_HEAD`]) is necessary
    /// but not sufficient, the shared band must also
    /// admit the block batch (see
    /// `session::try_mmv_q5k_finish`); `false` (the
    /// explicit `0`, or a fail-closed unrecognized
    /// value) leaves the block head on the K3 fused
    /// call at every shared-MMV-ceiling position.
    pub(crate) fn k21f_head(&self) -> bool {
        self.k21f_head
    }

    /// Whether the resident session stores its KV as
    /// packed f16 instead of f32: config resolved at
    /// construction from [`KV_F16_ENV`], never a
    /// constant compiled into the storage seam.
    /// `false` (the shipped default: unset, the exact
    /// `0`, or a fail-closed unrecognized value) keeps
    /// the session's KV buffers and dispatch shapes
    /// byte-identical to the f32 composition; `true`
    /// (the exact value `1` only) selects f16 storage
    /// when a resident session is constructed on this
    /// backend. The DFlash session and the trait path
    /// never consult this switch (their KV is separate,
    /// and f32 by construction).
    pub(crate) fn kv_f16(&self) -> bool {
        self.kv_f16
    }

    /// The largest batch row count at which the resident
    /// session prefers the register-streaming products
    /// (the MMV family: K19 for Q4_K, K20 for Q6_K,
    /// K21 for Q5_K) over the K18 and GEMV forms, inside
    /// the band from 2 rows up: config resolved at
    /// construction from [`MMV_MAX_ROWS_ENV`], never a
    /// constant compiled into the selection seam. The
    /// shipped default (16) opens the gate to the
    /// kernels' full band. One threshold
    /// serves the whole register-streaming family, so an
    /// A/B enables all three arms together; the band
    /// table ([`WgpuCompute::mmv_routes`]) then narrows
    /// the ceiling per family and shape.
    pub(crate) fn mmv_max_rows(&self) -> u32 {
        self.mmv_max_rows
    }

    /// Whether the register-streaming product for
    /// `family` serves a projection of shape class
    /// `shape` at `batch` rows: the batch must sit
    /// under the [`WgpuCompute::mmv_max_rows`] ceiling
    /// AND inside the family's band cell for the shape
    /// (resolved at construction from the
    /// `WGPU_COMPUTE_MMV_*_ROWS` env cells, shipped
    /// defaults derived in
    /// bench/mmv-band-routing-2026-11-06.md). The
    /// ceiling alone used to be the whole policy; the
    /// dose-response cliff in the middle of its band
    /// is what the table removes.
    pub(crate) fn mmv_routes(&self, family: MmvFamily, shape: MmvShape, batch: u32) -> bool {
        self.mmv_bands
            .routes(self.mmv_max_rows, family, shape, batch)
    }

    /// The resolved band table itself, for routing
    /// seams that resolve their candidates from the
    /// policy values directly (the draft session's
    /// ladder; see `dflash_session::proj_candidates`).
    pub(crate) fn mmv_bands(&self) -> &MmvBands {
        &self.mmv_bands
    }

    /// The resolved MMV band table in its one-line described
    /// form, for the capture manifest: the bands are resolved
    /// configuration, so a manifest that omits them cannot
    /// state the run it claims to describe.
    pub(crate) fn mmv_bands_describe(&self) -> String {
        self.mmv_bands.describe()
    }

    /// The calibration profile that governed this
    /// backend's MMV resolution, as the one-line
    /// description of its adapter key, or `None` when
    /// no profile loaded: the capture manifest states
    /// it (as `"none"` when absent) beside the resolved
    /// bands, so a run's governing table is never a
    /// mystery. See [`crate::profile`].
    pub(crate) fn mmv_profile_key(&self) -> Option<&str> {
        self.mmv_profile_key.as_deref()
    }

    /// The largest batch row count at which the resident
    /// session prefers the chunked GEMV form (several
    /// windowed GEMV dispatches at power-of-two row
    /// counts) over the single GEMV dispatch, inside the
    /// band from 2 rows up: config resolved at
    /// construction from [`CHUNKED_GEMV_MAX_ROWS_ENV`],
    /// never a constant compiled into the selection
    /// seam. The shipped default (1) routes nothing.
    pub(crate) fn chunked_gemv_max_rows(&self) -> u32 {
        self.chunked_gemv_max_rows
    }

    /// Drop all stored KV state, device buffers and host mirror.
    /// The next attention call rebuilds the state from its
    /// config and expects the caller's sequence position to be 0
    /// again. Mirrors `CpuCompute::reset`.
    pub fn reset(&self) {
        dbg_log!("gpu kv state reset");
        *self.kv.borrow_mut() = None;
    }

    /// Ensure a device copy of `view`'s tensor exists in the
    /// cache, uploading it through its dtype's kernel on first
    /// use. A later tensor arriving under a cached name with a
    /// different dtype or geometry is a refusal, not a
    /// re-upload: the name is the identity the loader gave it.
    fn ensure_uploaded(&self, view: &TensorView, step: &'static str) -> Result<()> {
        let (inn, out) = (view.shape[0] as usize, view.shape[1] as usize);
        {
            let cache = self.weights.borrow();
            if let Some(existing) = cache.get(&view.name) {
                let (e_in, e_out, e_bytes) = existing.geometry();
                let kind_matches = matches!(
                    (view.dtype, existing),
                    (Dtype::Q4K, CachedWeights::Q4K(_))
                        | (Dtype::Q6K, CachedWeights::Q6K(_))
                        | (Dtype::Q5K, CachedWeights::Q5K(_))
                );
                if !kind_matches || e_in != inn || e_out != out || e_bytes != view.data.len() as u64
                {
                    return Err(step_failed(
                        step,
                        format!(
                            "tensor {} was already uploaded through {} as [{} x {}] ({} bytes) \
                             but now arrives as [{inn} x {out}] ({} bytes) of another kind; \
                             a tensor name is an identity in this backend, not a slot",
                            view.name,
                            existing.kernel(),
                            e_in,
                            e_out,
                            e_bytes,
                            view.data.len()
                        ),
                    ));
                }
                return Ok(());
            }
        }
        let uploaded = match view.dtype {
            Dtype::Q4K => CachedWeights::Q4K(
                self.k1
                    .upload(&self.ctx, &view.name, &view.data, inn, out)
                    .map_err(|e| step_failed(step, e.to_string()))?,
            ),
            Dtype::Q6K => CachedWeights::Q6K(
                self.k2
                    .upload(&self.ctx, &view.name, &view.data, inn, out)
                    .map_err(|e| step_failed(step, e.to_string()))?,
            ),
            Dtype::Q5K => CachedWeights::Q5K(
                self.k3
                    .upload(&self.ctx, &view.name, &view.data, inn, out)
                    .map_err(|e| step_failed(step, e.to_string()))?,
            ),
            other => {
                return Err(step_failed(
                    step,
                    format!(
                        "tensor {} has dtype {} (ggml type id {}), which has no GPU kernel in \
                         this backend yet (K1 covers Q4_K, K2 covers Q6_K, K3 covers Q5_K); \
                         BACKEND.md Section 6 level L2 runs such types on the CPU backend \
                         as a load-time composition decision, not inside this step",
                        view.name,
                        gguf::ggml::type_name(dtype_id(other)),
                        dtype_id(other)
                    ),
                ))
            }
        };
        self.weights
            .borrow_mut()
            .insert(view.name.clone(), uploaded);
        Ok(())
    }

    /// Shared projection body, mirroring `cpu-compute`'s: the FFN
    /// calls it under `swiglu_ffn`, the head under `lm_head`, so
    /// refusals name the step the forward thinks it is in.
    fn proj_impl(
        &self,
        x: &[f32],
        weight: &TensorView,
        rows: usize,
        step: &'static str,
    ) -> Result<Vec<f32>> {
        if weight.shape.len() != 2 {
            return Err(step_failed(
                step,
                format!(
                    "projection tensor {} has shape {:?}, expected [in, out] in GGUF stored order",
                    weight.name, weight.shape
                ),
            ));
        }
        let inn = weight.shape[0] as usize;
        if x.len() != rows * inn {
            return Err(step_failed(
                step,
                format!(
                    "input holds {} elements but {rows} rows of width {inn} need {}",
                    x.len(),
                    rows * inn
                ),
            ));
        }
        self.ensure_uploaded(weight, step)?;
        let cache = self.weights.borrow();
        let cached = cache.get(&weight.name).ok_or_else(|| {
            step_failed(
                step,
                format!(
                    "tensor {} was uploaded but is missing from the cache",
                    weight.name
                ),
            )
        })?;
        match (weight.dtype, cached) {
            (Dtype::Q4K, CachedWeights::Q4K(w)) => self
                .k1
                .run(&self.ctx, w, x)
                .map_err(|e| step_failed(step, e.to_string())),
            (Dtype::Q6K, CachedWeights::Q6K(w)) => self
                .k2
                .run(&self.ctx, w, x)
                .map_err(|e| step_failed(step, e.to_string())),
            (Dtype::Q5K, CachedWeights::Q5K(w)) => self
                .k3
                .run(&self.ctx, w, x)
                .map_err(|e| step_failed(step, e.to_string())),
            _ => Err(step_failed(
                step,
                format!(
                    "tensor {} changed kind between upload and run; the cache holds it \
                     through {}, which its dtype does not select",
                    weight.name,
                    cached.kernel()
                ),
            )),
        }
    }
}

impl Compute for WgpuCompute {
    fn embed(&self, table: &TensorView, tokens: &[u32], cfg: &GlimmerConfig) -> Result<Vec<f32>> {
        self.k8.embed(&self.ctx, table, tokens, cfg)
    }

    fn rms_norm(&self, x: &[f32], weight: &TensorView, rows: usize, eps: f32) -> Result<Vec<f32>> {
        let step = "rms_norm";
        // The norm weight is a small F32 vector in the real file;
        // dequantize it here (the same view-to-values step, with
        // the same byte-length validation, that the CPU backend
        // takes in its dequantize_view) and let K4 run the
        // normalization itself on the device.
        let ty = match weight.dtype {
            Dtype::F32 => gguf::GgmlType::F32,
            Dtype::F16 => gguf::GgmlType::F16,
            Dtype::Q8_0 => gguf::GgmlType::Q8_0,
            Dtype::Q4K => gguf::GgmlType::Q4K,
            Dtype::Q5K => gguf::GgmlType::Q5K,
            Dtype::Q6K => gguf::GgmlType::Q6K,
            Dtype::Bf16 => gguf::GgmlType::Bf16,
            other => {
                return Err(step_failed(
                    step,
                    format!(
                        "norm weight {} has dtype {} (ggml type id {}), which this backend \
                         cannot dequantize for K4",
                        weight.name,
                        gguf::ggml::type_name(dtype_id(other)),
                        dtype_id(other)
                    ),
                ))
            }
        };
        let elements = weight.elements() as usize;
        let expected = ty.byte_len(elements as u64).ok_or_else(|| {
            step_failed(
                step,
                format!(
                    "norm weight {} has {elements} elements, not a whole number of blocks",
                    weight.name
                ),
            )
        })?;
        if expected != weight.data.len() as u64 {
            return Err(step_failed(
                step,
                format!(
                    "norm weight {} holds {} bytes but {elements} elements need {expected}",
                    weight.name,
                    weight.data.len()
                ),
            ));
        }
        let w = gguf::dequant::dequantize(ty, &weight.data, elements)
            .map_err(|e| step_failed(step, e.to_string()))?;
        self.k4
            .rms_norm(&self.ctx, x, &w, rows, eps)
            .map_err(|e| step_failed(step, e.to_string()))
    }

    fn rms_norm_plain(&self, x: &[f32], rows: usize, eps: f32) -> Result<Vec<f32>> {
        self.k4
            .rms_norm_plain(&self.ctx, x, rows, eps)
            .map_err(|e| step_failed("rms_norm_plain", e.to_string()))
    }

    fn proj(&self, x: &[f32], weight: &TensorView, rows: usize) -> Result<Vec<f32>> {
        self.proj_impl(x, weight, rows, "proj")
    }

    fn attention(&self, req: &AttentionRequest<'_>, cache: &mut dyn Cache) -> Result<Vec<f32>> {
        let step = "attention";
        let cfg = req.cfg;
        // The validation mirrors cpu-compute's, the spec: the
        // attention crate stores keys and values at one head
        // dimension, the request's kind must be the config's, and
        // the projections must be whole rows.
        if cfg.key_length != cfg.value_length {
            return Err(step_failed(
                step,
                format!(
                    "key_length {} != value_length {}: the attention crate's KvCache stores keys and values at one head dimension",
                    cfg.key_length, cfg.value_length
                ),
            ));
        }
        if cfg.layer_kind(req.layer) != Some(req.kind) {
            return Err(step_failed(
                step,
                format!(
                    "request kind {:?} does not match the config's kind for layer {}",
                    req.kind, req.layer
                ),
            ));
        }
        let q_width = cfg.q_width() as usize;
        let k_width = cfg.k_width() as usize;
        let v_width = cfg.v_width() as usize;
        if q_width == 0 || req.q.len() % q_width != 0 {
            return Err(step_failed(
                step,
                format!(
                    "query projection holds {} elements, not a whole number of {q_width}-wide rows",
                    req.q.len()
                ),
            ));
        }
        let rows = req.q.len() / q_width;
        if req.k.len() != rows * k_width || req.v.len() != rows * v_width {
            return Err(step_failed(
                step,
                format!(
                    "key/value projections hold {}/{} elements for {rows} rows, expected {}/{}",
                    req.k.len(),
                    req.v.len(),
                    rows * k_width,
                    rows * v_width
                ),
            ));
        }

        let start = cache.position();
        let mut guard = self.kv.borrow_mut();
        if guard.is_none() {
            *guard = Some(GpuKvState::build(cfg, step)?);
        }
        let state = guard.as_mut().expect("kv state was just built");
        state.check_shape(cfg, step)?;
        let appended = state
            .host()
            .next_position(req.layer)
            .map_err(|e| step_failed(step, e.to_string()))?;
        if appended != start {
            return Err(step_failed(
                step,
                format!(
                    "KV state for layer {} is at position {appended} but the sequence cache is at position {start}: \
                     the two disagree, so attending would read the wrong history. \
                     Pair one Cache with one WgpuCompute per sequence, or call WgpuCompute::reset \
                     when a sequence is abandoned (a forward that failed midway leaves the KV state \
                     ahead of the cache and also needs a reset)",
                    req.layer
                ),
            ));
        }

        let head_dim = cfg.key_length as usize;
        let q_heads = cfg.q_heads as usize;
        let kv_heads = cfg.kv_heads as usize;
        let window = match req.kind {
            LayerKind::Global => None,
            LayerKind::SlidingWindow => Some(cfg.sliding_window as usize),
        };

        // Rotate Q and K in place on the device, sliding layers
        // only, at the SWA base; global layers are NoPE and pass
        // through unrotated (src/models/muse-glimmer.cpp).
        let q_buf = self.ctx.upload_f32("attention q", req.q);
        let k_buf = self.ctx.upload_f32("attention k", req.k);
        if req.kind == LayerKind::SlidingWindow {
            self.k5
                .rotate(
                    &self.ctx,
                    &q_buf,
                    rows,
                    q_heads,
                    head_dim,
                    start,
                    cfg.rope_freq_base_swa,
                )
                .map_err(|e| step_failed(step, e.to_string()))?;
            self.k5
                .rotate(
                    &self.ctx,
                    &k_buf,
                    rows,
                    kv_heads,
                    head_dim,
                    start,
                    cfg.rope_freq_base_swa,
                )
                .map_err(|e| step_failed(step, e.to_string()))?;
        }
        // The rotated keys come back exactly once: the host
        // mirror appends what the device computed, so the mirror
        // (positions, cross-checks, tests) and the device buffers
        // can never drift apart in what they hold.
        let k_rot = self
            .ctx
            .read_f32(&k_buf, req.k.len())
            .map_err(|e| step_failed(step, e.to_string()))?;
        for i in 0..rows {
            state
                .host_mut()
                .append(
                    req.layer,
                    &k_rot[i * k_width..(i + 1) * k_width],
                    &req.v[i * v_width..(i + 1) * v_width],
                    start + i,
                )
                .map_err(|e| step_failed(step, e.to_string()))?;
        }
        let (stored, first_pos) = {
            let view = state
                .host()
                .view(req.layer)
                .map_err(|e| step_failed(step, e.to_string()))?;
            let first = view.position_at(0).ok_or_else(|| {
                step_failed(
                    step,
                    "the layer's cache view is empty right after an append",
                )
            })?;
            (view.len(), first)
        };
        let appended_total = state
            .host()
            .next_position(req.layer)
            .map_err(|e| step_failed(step, e.to_string()))?;
        let layer_kv = state.ensure_layer(&self.ctx, req.layer, k_width, appended_total, step)?;
        // K5's second half: append the rotated K rows and the V
        // rows into the layer's resident buffers, at the slots
        // the cache semantics assign.
        let v_buf = self.ctx.upload_f32("attention v", req.v);
        self.k5
            .append(
                &self.ctx,
                &k_buf,
                &v_buf,
                &layer_kv.k,
                &layer_kv.v,
                rows,
                k_width,
                start,
                window,
            )
            .map_err(|e| step_failed(step, e.to_string()))?;
        // K6: scores plus the online-softmax reduce over the
        // resident buffers.
        let geom = AttendGeom {
            rows,
            q_heads,
            kv_heads,
            head_dim,
            stored,
            first_pos,
            start_pos: start,
            window,
            // The trait state's ring holds exactly one window,
            // so its slot modulus is the window itself.
            ring: window,
        };
        let scores = self
            .k6
            .scores(&self.ctx, &q_buf, layer_kv, &geom)
            .map_err(|e| step_failed(step, e.to_string()))?;
        let out = self
            .k6
            .reduce(&self.ctx, &scores, layer_kv, &geom)
            .map_err(|e| step_failed(step, e.to_string()))?;
        dbg_log!(
            "attention layer={} kind={:?} start={} rows={} stored={}",
            req.layer,
            req.kind,
            start,
            rows,
            stored
        );
        Ok(out)
    }

    fn attn_gate(&self, attn_out: &[f32], gate: &[f32]) -> Result<Vec<f32>> {
        self.k7
            .attn_gate(&self.ctx, attn_out, gate)
            .map_err(|e| step_failed("attn_gate", e.to_string()))
    }

    fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.k4
            .add(&self.ctx, a, b)
            .map_err(|e| step_failed("add", e.to_string()))
    }

    fn swiglu_ffn(
        &self,
        x: &[f32],
        w: &LayerWeights,
        rows: usize,
        _cfg: &GlimmerConfig,
    ) -> Result<Vec<f32>> {
        let step = "swiglu_ffn";
        // The FFN end to end: gate and up through K1 (Q4_K in the
        // real file), the activation through K7, and the down
        // projection through K2 (Q6_K).
        let gate = self.proj_impl(x, &w.ffn_gate, rows, step)?;
        let up = self.proj_impl(x, &w.ffn_up, rows, step)?;
        let act = self
            .k7
            .swiglu(&self.ctx, &gate, &up)
            .map_err(|e| step_failed(step, e.to_string()))?;
        self.proj_impl(&act, &w.ffn_down, rows, step)
    }

    fn lm_head(&self, x: &[f32], head: &TensorView, cfg: &GlimmerConfig) -> Result<Vec<f32>> {
        let step = "lm_head";
        if head.shape.len() != 2 {
            return Err(step_failed(
                step,
                format!(
                    "output head {} has shape {:?}, expected [hidden, vocab] in GGUF stored order",
                    head.name, head.shape
                ),
            ));
        }
        let (inn, vocab) = (head.shape[0] as usize, head.shape[1] as usize);
        if inn != x.len() {
            return Err(step_failed(
                step,
                format!(
                    "output head {} reads {inn} inputs but the normed hidden state holds {}",
                    head.name,
                    x.len()
                ),
            ));
        }
        if vocab != cfg.vocab_size as usize {
            return Err(step_failed(
                step,
                format!(
                    "output head {} produces {vocab} logits but the config's vocabulary is {}",
                    head.name, cfg.vocab_size
                ),
            ));
        }
        self.proj_impl(x, head, 1, step)
    }
}

#[cfg(test)]

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k21_finish_pipeline_is_registered() {
        // Registration proof: a backend that
        // constructs carries the finish-carrying K21
        // pipeline, under the same shipped shape as
        // plain K21 (the finish changes the store, not
        // the tile). Skips where no adapter qualifies
        // (this VM); executes on the card, where the
        // construction-time compile of the band-floor
        // finish variant is itself part of the gate.
        let backend = match WgpuCompute::new() {
            Ok(b) => b,
            Err(crate::error::WgpuError::NoSuitableAdapter { seen, .. }) => {
                eprintln!(
                    "skipping k21 finish registration test: no suitable adapter \
                     (enumerated: [{}])",
                    seen.join("; ")
                );
                return;
            }
            Err(e) => panic!("backend construction failed unexpectedly: {e}"),
        };
        assert_eq!(backend.k21_finish().shape(), backend.k21().shape());
    }
}
