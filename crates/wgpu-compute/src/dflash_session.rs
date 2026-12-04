//! The DFlash draft model as a device-resident session:
//! the GPU counterpart of `dflash::DflashModel`, composed
//! in the resident pattern [`crate::session::ResidentSession`]
//! established for the Glimmer target (weights uploaded
//! once, position-addressed resident KV, one command chain
//! per pass, logits readback appended to the same encoder).
//!
//! The semantics are the CPU implementation's, step for
//! step; `crates/dflash` is the spec and the correctness
//! oracle:
//!
//! - **Injection** ([`DflashSession::inject`]): conditioning
//!   rows (the target's layer inputs at `dflash.target_layers`,
//!   concatenated per position) are fused by the `fc`
//!   projection and the encoder output RMSNorm; per layer,
//!   K/V projections of the fused rows, the per-head RMSNorm
//!   and NEOX RoPE on K, stored in the layer's resident KV
//!   buffers AT THEIR ABSOLUTE POSITIONS. The resident KV
//!   is a flat position-addressed space, not a ring: the
//!   CPU cache is a position-keyed map whose reads filter
//!   by mask, and the flat layout is that map's exact
//!   device shape (the sliding window is a read-side mask
//!   here, as it is in the CPU implementation).
//! - **Drafting** ([`DflashSession::forward_block`]): the
//!   noise block is gathered from the (borrowed) embedding
//!   table and run through the draft layers; attention
//!   reads the committed positions plus the block's own
//!   rows under the config's causal flag and per-layer
//!   sliding window (K17); the final RMSNorm and the
//!   (borrowed) output head produce the logits. No logit
//!   scale or softcap: the draft applies none. The pass
//!   never writes the resident KV, exactly like the CPU
//!   drafting pass never writes the cache.
//!
//! Composition: projections walk the same small-batch
//! ladder the resident session walks below its matrix
//! threshold (the register-streaming MMV products first
//! where the band routing table admits the batch, the
//! K18 small-batch products behind them, the chunked
//! GEMV form behind those, the plain K1/K2/K3 GEMV last;
//! see [`prepare_proj`]), K4 for every norm and residual
//! add (per-head norms fold heads into rows), K7 SwiGLU,
//! K8 embedding gather, and K17 for the two primitives
//! no Glimmer kernel provides (NEOX rotate, two-source
//! draft attention). The draft never takes the resident
//! ladder's matrix forms: its blocks are at most
//! `block_size` rows, and staying below the matrix
//! threshold keeps the path free of the activation
//! quantization the MMQ prefill forms carry except
//! where an operator opens the K18 rung, whose quantize
//! is the ladder's own.
//!
//! Refusals speak draft vocabulary: every backend failure
//! is mapped to [`DflashError::StepFailed`] with the step
//! named, so draft callers (the speculative loop) never
//! see a raw backend error. The validation order of both
//! passes mirrors the CPU implementation's exactly; the
//! one deliberate difference is that the borrowed-table
//! resolution (missing table, wrong shape) happens at
//! session construction instead of at the first forward,
//! because the session must upload the tables once.
//!
//! Diagnostics ride the draft's own seam: the session
//! takes an `Arc<dyn dflash::Diag>` and emits the CPU
//! model's event names (`inject.begin`, `forward_block.end`,
//! and friends) plus `session.ready` at construction, and
//! this crate's `dbg_log` carries the device-side detail.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use dflash::{DflashConfig, DflashError, Diag, NullDiag};
use muse_glimmer::{Dtype, GlimmerError, TensorSource, TensorView};

use crate::compute::{mmv_shape_of, MmvBands, MmvFamily, WgpuCompute};
use crate::diag::dbg_log;
use crate::error::WgpuError;
use crate::kernels::k12_q8_quant::K12QuantCall;
use crate::kernels::k17_dflash::{K17AttendCall, K17RotateCall};
use crate::kernels::k18_small_batch::K18Call;
use crate::kernels::k19_q4k_mmv::K19Call;
use crate::kernels::k1_q4k_gemv::K1Call;
use crate::kernels::k20_q6k_mmv::K20Call;
use crate::kernels::k21_q5k_mmv::K21Call;
use crate::kernels::k2_q6k_gemv::K2Call;
use crate::kernels::k3_q5k_gemv::K3Call;
use crate::kernels::k4_rmsnorm::K4Call;
use crate::kernels::k7_swiglu::K7Call;
use crate::kernels::k8_head::K8GatherRowsCall;
use crate::session::{pow2_chunks, upload_norm, upload_proj, ProjWeights, GEMM_MIN_ROWS};
use crate::timestamps::{
    build_git, build_version, CaptureRecord, DiagAccumulator, DiagMode, RunManifest,
};

/// Result alias in draft vocabulary.
type Result<T> = std::result::Result<T, DflashError>;

/// The step name session-level failures carry.
const STEP_SESSION: &str = "dflash session";
/// The step name injection failures carry.
const STEP_INJECT: &str = "dflash inject";
/// The step name drafting failures carry.
const STEP_BLOCK: &str = "dflash forward_block";

/// Rows per injection segment inside one submission. The
/// speculative loop commits whole prompts in one call, so
/// injection segments internally (the resident session's
/// MAX_CHUNK_ROWS discipline) while staying one submission.
const INJECT_CHUNK_ROWS: usize = 64;

/// Map a Glimmer-vocabulary failure into draft vocabulary,
/// preserving a step failure's detail verbatim.
fn de(step: &'static str, e: GlimmerError) -> DflashError {
    match e {
        GlimmerError::StepFailed { detail, .. } => DflashError::StepFailed { step, detail },
        other => DflashError::StepFailed {
            step,
            detail: other.to_string(),
        },
    }
}

/// Map a backend failure into draft vocabulary.
fn we(step: &'static str, e: WgpuError) -> DflashError {
    DflashError::StepFailed {
        step,
        detail: e.to_string(),
    }
}

/// Map a tensor-source failure into the draft's load
/// vocabulary, name for name with the CPU load's mapping.
fn ge(name: &str, e: GlimmerError) -> DflashError {
    match e {
        GlimmerError::MissingTensor { .. } => DflashError::MissingTensor {
            name: name.to_string(),
        },
        // The glimmer source raises shape problems as step
        // failures in its own words; the draft's load does
        // its own shape checks in `checked_raw`, so anything
        // reaching here is a readability failure.
        other => DflashError::TensorUnreadable {
            name: name.to_string(),
            detail: other.to_string(),
        },
    }
}

mod config;
mod ladder;
mod plans;
mod raw_weights;
#[cfg(test)]
mod tests;

pub use config::{DflashSessionConfig, DflashSessionStats};
pub use raw_weights::{DflashRawLayer, DflashRawWeights};
use ladder::*;
use plans::*;

/// The DFlash draft model resident on the device: the
/// GPU counterpart of `dflash::DflashModel`, with the same
/// two passes and the same refusal vocabulary. Borrows
/// the backend like [`crate::session::ResidentSession`]
/// does; the speculative runner leaks the backend for the
/// process lifetime, as it already does for the target's
/// resident session.
pub struct DflashSession<'a> {
    backend: &'a WgpuCompute,
    cfg: DflashConfig,
    conditioning_width: usize,
    target_hidden: u32,
    fc: ProjWeights,
    enc_output_norm: wgpu::Buffer,
    output_norm: wgpu::Buffer,
    /// The resolved embedding table's stored bytes
    /// (the draft's own when present, else the target's).
    embedding: wgpu::Buffer,
    embedding_dtype: Dtype,
    /// The resolved output head (own or borrowed).
    head: ProjWeights,
    layers: Vec<DevLayer>,
    inv_freq: wgpu::Buffer,
    scratch: Scratch,
    /// The committed position set, mirroring the CPU
    /// cache's key set exactly (ascending iteration).
    held: BTreeSet<usize>,
    block_plans: HashMap<usize, BlockPlan>,
    inject_plans: HashMap<usize, InjectPlan>,
    kv_capacity: usize,
    stats: DflashSessionStats,
    diag: Arc<dyn Diag>,
    /// The GPU-timing accumulator (crate::timestamps),
    /// present only when the backend's context carries a
    /// timestamp recorder; distinct from the `diag` event
    /// sink above. `None` is the off path, exactly as in
    /// [`crate::ResidentSession`].
    diag_acc: Option<DiagAccumulator>,
}

impl std::fmt::Debug for DflashSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The diag sink is a trait object without a Debug
        // impl; everything else prints.
        f.debug_struct("DflashSession")
            .field("conditioning_width", &self.conditioning_width)
            .field("layers", &self.layers.len())
            .field("held", &self.held)
            .field("kv_capacity", &self.kv_capacity)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl<'a> DflashSession<'a> {
    /// Build a session over `backend` from the raw
    /// weights, with a silent diagnostic sink. The
    /// borrowed target tables are the raw views of the
    /// target file's `token_embd.weight` and
    /// `output.weight`, consulted only where the draft
    /// file carries none of its own.
    ///
    /// # Errors
    ///
    /// [`DflashError::MissingTargetTensors`] when neither
    /// the draft nor the caller supplies a table;
    /// [`DflashError::ShapeMismatch`] when a resolved
    /// table is not `[hidden, vocab]`;
    /// [`DflashError::StepFailed`] for every device-side
    /// refusal (an unquantized projection dtype, a buffer
    /// past the device's limits, a zero KV capacity), with
    /// the cause in the detail.
    pub fn new(
        backend: &'a WgpuCompute,
        cfg: &DflashConfig,
        weights: &DflashRawWeights,
        target_embedding: Option<&TensorView>,
        target_output: Option<&TensorView>,
        session_cfg: DflashSessionConfig,
    ) -> Result<Self> {
        Self::with_diag(
            backend,
            cfg,
            weights,
            target_embedding,
            target_output,
            session_cfg,
            Arc::new(NullDiag),
        )
    }

    /// Build a session, reporting through `diag` (the
    /// draft's diagnostic seam).
    ///
    /// # Errors
    ///
    /// See [`DflashSession::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_diag(
        backend: &'a WgpuCompute,
        cfg: &DflashConfig,
        weights: &DflashRawWeights,
        target_embedding: Option<&TensorView>,
        target_output: Option<&TensorView>,
        session_cfg: DflashSessionConfig,
        diag: Arc<dyn Diag>,
    ) -> Result<Self> {
        if session_cfg.kv_capacity == 0 {
            return Err(DflashError::StepFailed {
                step: STEP_SESSION,
                detail: "kv_capacity is zero; the resident KV must hold at least one position"
                    .to_string(),
            });
        }
        if weights.layers.len() != cfg.block_count as usize {
            return Err(DflashError::StepFailed {
                step: STEP_SESSION,
                detail: format!(
                    "raw weights carry {} layers for a config of {}",
                    weights.layers.len(),
                    cfg.block_count
                ),
            });
        }
        // Borrowed-table resolution: the CPU forward does
        // this per call; the session does it once, here,
        // because the tables upload once. Same names, same
        // refusal order (embedding before head), same
        // shape requirement.
        let emb_view = weights.embedding.as_ref().or(target_embedding).ok_or(
            DflashError::MissingTargetTensors {
                which: "token_embd.weight",
            },
        )?;
        let out_view =
            weights
                .output
                .as_ref()
                .or(target_output)
                .ok_or(DflashError::MissingTargetTensors {
                    which: "output.weight",
                })?;
        let table_shape = vec![u64::from(cfg.hidden), u64::from(cfg.vocab_size)];
        for view in [emb_view, out_view] {
            if view.shape != table_shape {
                return Err(DflashError::ShapeMismatch {
                    name: view.name.clone(),
                    expected: table_shape.clone(),
                    actual: view.shape.clone(),
                });
            }
        }
        if !matches!(
            emb_view.dtype,
            Dtype::F32
                | Dtype::F16
                | Dtype::Bf16
                | Dtype::Q4K
                | Dtype::Q5K
                | Dtype::Q6K
                | Dtype::Q8_0
        ) {
            return Err(DflashError::StepFailed {
                step: STEP_SESSION,
                detail: format!(
                    "embedding table {} has dtype {:?}; the gather kernel serves f32, f16, bf16, Q4_K, Q5_K, Q6_K, or Q8_0",
                    emb_view.name, emb_view.dtype
                ),
            });
        }

        let ctx = backend.context();
        ctx.check_tensor_fits(&emb_view.name, emb_view.data.len() as u64)
            .map_err(|e| we(STEP_SESSION, e))?;
        let embedding = ctx.upload_bytes(&emb_view.name, &emb_view.data);
        let embedding_dtype = emb_view.dtype;
        let head = upload_proj(backend, out_view, STEP_SESSION).map_err(|e| de(STEP_SESSION, e))?;
        let fc =
            upload_proj(backend, &weights.fc, STEP_SESSION).map_err(|e| de(STEP_SESSION, e))?;
        let enc_output_norm = upload_norm(backend, &weights.enc_output_norm, STEP_SESSION)
            .map_err(|e| de(STEP_SESSION, e))?;
        let output_norm = upload_norm(backend, &weights.output_norm, STEP_SESSION)
            .map_err(|e| de(STEP_SESSION, e))?;

        let k_bytes = (session_cfg.kv_capacity * cfg.k_width() as usize * 4) as u64;
        let v_bytes = (session_cfg.kv_capacity * cfg.v_width() as usize * 4) as u64;
        ctx.check_tensor_fits("dflash resident kv (k)", k_bytes)
            .map_err(|e| we(STEP_SESSION, e))?;
        ctx.check_tensor_fits("dflash resident kv (v)", v_bytes)
            .map_err(|e| we(STEP_SESSION, e))?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for w in &weights.layers {
            let norm = |view: &TensorView| {
                upload_norm(backend, view, STEP_SESSION).map_err(|e| de(STEP_SESSION, e))
            };
            let proj = |view: &TensorView| {
                upload_proj(backend, view, STEP_SESSION).map_err(|e| de(STEP_SESSION, e))
            };
            layers.push(DevLayer {
                attn_norm: norm(&w.attn_norm)?,
                attn_q_norm: norm(&w.attn_q_norm)?,
                attn_k_norm: norm(&w.attn_k_norm)?,
                ffn_norm: norm(&w.ffn_norm)?,
                post_attention_norm: match &w.post_attention_norm {
                    Some(view) => Some(norm(view)?),
                    None => None,
                },
                post_ffw_norm: match &w.post_ffw_norm {
                    Some(view) => Some(norm(view)?),
                    None => None,
                },
                attn_q: proj(&w.attn_q)?,
                attn_k: proj(&w.attn_k)?,
                attn_v: proj(&w.attn_v)?,
                attn_output: proj(&w.attn_output)?,
                ffn_gate: proj(&w.ffn_gate)?,
                ffn_up: proj(&w.ffn_up)?,
                ffn_down: proj(&w.ffn_down)?,
                kv_k: ctx.scratch_buffer("dflash kv k", k_bytes),
                kv_v: ctx.scratch_buffer("dflash kv v", v_bytes),
            });
        }
        let inv_freq =
            backend
                .k17()
                .upload_inv_freq(ctx, cfg.key_length as usize, cfg.rope_freq_base);
        let scratch = Scratch::new(
            backend,
            cfg,
            weights.conditioning_width(),
            session_cfg.kv_capacity,
        )?;
        dbg_log!(
            "dflash session built: layers={} capacity={} conditioning_width={}",
            layers.len(),
            session_cfg.kv_capacity,
            weights.conditioning_width()
        );
        diag.event(
            "session.ready",
            &format!(
                "layers={} kv_capacity={} conditioning_width={} target_hidden={}",
                layers.len(),
                session_cfg.kv_capacity,
                weights.conditioning_width(),
                weights.target_hidden
            ),
        );
        // Capture level: stamp the run manifest now, while
        // the resolved configuration and the draft's shape
        // are all still in hand, mirroring
        // [`crate::ResidentSession`]. A no-op below capture
        // (begin_manifest itself is capture-gated), so the
        // timing and off paths construct exactly as before.
        let mut diag_acc = backend
            .context()
            .diag_recorder()
            .map(|_| DiagAccumulator::from_env());
        if let Some(acc) = &mut diag_acc {
            acc.begin_manifest(Self::capture_manifest(
                backend,
                cfg,
                weights.conditioning_width(),
                weights.target_hidden,
                session_cfg.kv_capacity,
            ));
        }
        Ok(DflashSession {
            backend,
            cfg: cfg.clone(),
            conditioning_width: weights.conditioning_width(),
            target_hidden: weights.target_hidden,
            fc,
            enc_output_norm,
            output_norm,
            embedding,
            embedding_dtype,
            head,
            layers,
            inv_freq,
            scratch,
            held: BTreeSet::new(),
            block_plans: HashMap::new(),
            inject_plans: HashMap::new(),
            kv_capacity: session_cfg.kv_capacity,
            stats: DflashSessionStats::default(),
            diag,
            diag_acc,
        })
    }

    /// The config this session serves.
    pub fn config(&self) -> &DflashConfig {
        &self.cfg
    }

    /// The conditioning row width (from the loaded `fc`).
    pub fn conditioning_width(&self) -> usize {
        self.conditioning_width
    }

    /// The target hidden size derived from `fc` at load:
    /// each position's conditioning row is
    /// `target_layers.len()` rows of this width,
    /// concatenated (the layout capture staging assembles).
    pub fn target_hidden(&self) -> u32 {
        self.target_hidden
    }

    /// Positions currently held in the resident KV: the
    /// CPU cache's `len`.
    pub fn committed_len(&self) -> usize {
        self.held.len()
    }

    /// The held positions, ascending (the CPU cache's
    /// `positions`).
    pub fn positions(&self) -> Vec<usize> {
        self.held.iter().copied().collect()
    }

    /// The session's counters.
    pub fn stats(&self) -> DflashSessionStats {
        DflashSessionStats {
            committed_positions: self.held.len(),
            ..self.stats
        }
    }

    /// Abandon every committed position: the held set
    /// empties and the resident rows become unreachable
    /// (the attention dispatch reads only the positions
    /// array), exactly a fresh CPU cache.
    pub fn reset(&mut self) {
        self.held.clear();
        self.diag
            .event("session.reset", "committed positions cleared");
    }

    /// Drain the diag timestamp recorder into the session's
    /// accumulator, mirroring [`crate::ResidentSession`]:
    /// called after every submitted chunk of the inject,
    /// fuse, and block-forward paths. A no-op off the timing
    /// path.
    fn drain_diag(&mut self) {
        let Some(acc) = &mut self.diag_acc else {
            return;
        };
        let ctx = self.backend.context();
        if let Some(recorder) = ctx.diag_recorder() {
            acc.drain_and_fold(recorder, &ctx.device, &ctx.queue);
        }
    }

    /// Dispatch records the diag accumulator has folded so
    /// far (zero when timing is off or nothing has run).
    #[must_use]
    pub fn diag_dispatch_count(&self) -> u64 {
        self.diag_acc
            .as_ref()
            .map_or(0, DiagAccumulator::total_records)
    }

    /// Names of the kernels the diag accumulator has folded
    /// so far, in name order (empty when timing is off).
    #[must_use]
    pub fn diag_kernel_names(&self) -> Vec<&'static str> {
        self.diag_acc
            .as_ref()
            .map_or_else(Vec::new, DiagAccumulator::kernel_names)
    }

    /// The diag summary table over everything folded so far,
    /// in the `render_summary` CSV format, or `None` when the
    /// session carries no accumulator (timing off).
    #[must_use]
    pub fn diag_summary_csv(&self) -> Option<String> {
        self.diag_acc.as_ref().map(DiagAccumulator::render_csv)
    }

    /// The session section of the capture manifest, as
    /// ordered (name, value) pairs: the draft's own shape.
    /// The draft model's depth is its layer count
    /// (`block_count`); the speculative depth is the spec
    /// session's config, not this session's, and is not
    /// stated here. Pure, so the wiring is unit-testable
    /// without a device.
    fn capture_session_pairs(
        cfg: &DflashConfig,
        conditioning_width: usize,
        target_hidden: u32,
        kv_capacity: usize,
    ) -> Vec<(String, String)> {
        let pair = |name: &str, value: String| (name.to_string(), value);
        vec![
            pair("kind", "dflash".to_string()),
            pair("depth", cfg.block_count.to_string()),
            pair("block_size", cfg.block_size.to_string()),
            pair("hidden", cfg.hidden.to_string()),
            pair("vocab", cfg.vocab_size.to_string()),
            pair("context_length", cfg.context_length.to_string()),
            pair("target_hidden", target_hidden.to_string()),
            pair("conditioning_width", conditioning_width.to_string()),
            pair("kv_capacity", kv_capacity.to_string()),
        ]
    }

    /// The run manifest a draft session stamps at the
    /// capture diag level, mirroring
    /// [`crate::ResidentSession`]'s: build identity from
    /// this crate, adapter and driver identity from the
    /// backend, the resolved configuration the backend
    /// actually runs with (resolved values, never raw env
    /// text), and the draft's own shape
    /// ([`Self::capture_session_pairs`]). The model section
    /// is left empty here; the accumulator fills it from a
    /// noted or registered model file
    /// ([`DiagAccumulator::begin_manifest`]).
    fn capture_manifest(
        backend: &WgpuCompute,
        cfg: &DflashConfig,
        conditioning_width: usize,
        target_hidden: u32,
        kv_capacity: usize,
    ) -> RunManifest {
        let facts = &backend.context().adapter;
        let pair = |name: &str, value: String| (name.to_string(), value);
        RunManifest {
            diag_mode: DiagMode::Capture.name().to_string(),
            build_version: build_version().to_string(),
            git: build_git().to_string(),
            adapter_name: facts.name.clone(),
            adapter_backend: format!("{:?}", facts.backend),
            adapter_device_type: format!("{:?}", facts.device_type),
            adapter_driver: facts.driver.clone(),
            adapter_driver_info: facts.driver_info.clone(),
            resolved_config: vec![
                pair(
                    "small_batch_max_rows",
                    backend.small_batch_max_rows().to_string(),
                ),
                pair("mmv_max_rows", backend.mmv_max_rows().to_string()),
                pair("mmv_bands", backend.mmv_bands_describe()),
                pair(
                    "mmv_profile",
                    backend.mmv_profile_key().unwrap_or("none").to_string(),
                ),
                pair(
                    "chunked_gemv_max_rows",
                    backend.chunked_gemv_max_rows().to_string(),
                ),
                pair("k22_mmq", backend.k22_mmq().to_string()),
                pair("mmq_wide_min_rows", backend.wide_min_rows().to_string()),
                pair("k21f_head", backend.k21f_head().to_string()),
                pair("flash_staged", backend.flash_staged().to_string()),
                pair("mmq_splitk", backend.mmq_splitk().describe()),
                pair("coopmat", backend.coopmat().to_string()),
                pair("coopmat_v2", backend.coopmat_v2().to_string()),
            ],
            model: None,
            session: Self::capture_session_pairs(
                cfg,
                conditioning_width,
                target_hidden,
                kv_capacity,
            ),
        }
    }

    /// Record a completed block forward's read-back logits
    /// with the capture accumulator. One branch off the
    /// capture level, like [`Self::drain_diag`], and the
    /// hash runs over exactly the rows the forward already
    /// read back (the whole block for
    /// [`Self::forward_block`], the returned prefix for
    /// [`Self::forward_block_capped`]): capture adds no GPU
    /// work and no readback.
    fn capture_block(&mut self, logits: &[f32]) {
        if let Some(acc) = &mut self.diag_acc {
            acc.record_forward(CaptureRecord::KIND_BLOCK, logits);
        }
    }

    /// Fingerprint the model file at `path` into this
    /// session's capture manifest (its path, size, and
    /// content fingerprint under
    /// [`crate::timestamps::MODEL_FINGERPRINT_METHOD`]),
    /// mirroring [`crate::ResidentSession::note_model_file`].
    /// With no accumulator (diag off) this is an `Ok(())`
    /// no-op.
    ///
    /// # Errors
    ///
    /// The `io` error when the file cannot be opened,
    /// stated, or read.
    pub fn note_model_file(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        match &mut self.diag_acc {
            Some(acc) => acc.note_model_file(path),
            None => Ok(()),
        }
    }

    /// Record one speculative round with the capture
    /// accumulator, mirroring
    /// [`crate::ResidentSession::note_spec_round`]: the
    /// draft's proposed token ids (fingerprinted) and how
    /// many of them the target accepted. Returns the record
    /// when one was made; off the capture level it records
    /// nothing.
    pub fn note_spec_round(&mut self, proposed: &[u32], accepted: usize) -> Option<CaptureRecord> {
        self.diag_acc
            .as_mut()?
            .record_spec_round(proposed, accepted)
    }

    /// The capture records this session has recorded so far,
    /// in order (empty off the capture level).
    #[must_use]
    pub fn diag_capture_records(&self) -> &[CaptureRecord] {
        self.diag_acc
            .as_ref()
            .map_or(&[], DiagAccumulator::capture_records)
    }

    /// This session's capture manifest rendered as JSON,
    /// when one was begun (capture level only).
    #[must_use]
    pub fn diag_manifest_json(&self) -> Option<String> {
        self.diag_acc
            .as_ref()
            .and_then(DiagAccumulator::manifest_json)
    }

    /// Finish the diag report now: one last drain, then the
    /// tally line and the summary file (when
    /// `WGPU_COMPUTE_DIAG_OUT` named one). Idempotent; the
    /// session's drop calls it for callers that never do.
    pub fn finish_diag_report(&mut self) {
        let Some(acc) = &mut self.diag_acc else {
            return;
        };
        let ctx = self.backend.context();
        if let Some(recorder) = ctx.diag_recorder() {
            acc.drain_and_fold(recorder, &ctx.device, &ctx.queue);
            acc.write_report(recorder.dropped());
        }
    }
}

impl Drop for DflashSession<'_> {
    fn drop(&mut self) {
        // End of run: finish the diag report the caller did
        // not finish explicitly. A no-op off the timing path
        // and after an explicit finish.
        self.finish_diag_report();
    }
}

/// The residual close of one sub-block: with a post norm,
/// the branch is RMSNormed before the add (one K4
/// weighted-residual dispatch, the CPU composition's exact
/// math); without one, a plain K4 add.
#[allow(clippy::too_many_arguments)]
fn close_call(
    backend: &WgpuCompute,
    residual: &wgpu::Buffer,
    branch: &wgpu::Buffer,
    post_norm: Option<&wgpu::Buffer>,
    out: &wgpu::Buffer,
    rows: usize,
    width: usize,
    eps: f32,
) -> DevCall {
    let ctx = backend.context();
    match post_norm {
        Some(weight) => DevCall::Norm(
            backend
                .k4()
                .prepare_norm_residual(ctx, residual, branch, weight, out, rows, width, eps),
        ),
        None => DevCall::Norm(
            backend
                .k4()
                .prepare_add(ctx, residual, branch, out, rows * width),
        ),
    }
}

impl<'a> DflashSession<'a> {
    /// Build (once per row count) the drafting chain.
    fn build_block_plan(&self, rows: usize) -> Result<BlockPlan> {
        let backend = self.backend;
        let ctx = backend.context();
        let cfg = &self.cfg;
        let s = &self.scratch;
        let hidden = cfg.hidden as usize;
        let ffn = cfg.ffn_hidden as usize;
        let q_heads = cfg.q_heads as usize;
        let kv_heads = cfg.kv_heads as usize;
        let key_len = cfg.key_length as usize;
        let value_len = cfg.value_length as usize;
        let eps = cfg.rms_eps;
        let scale = 1.0 / (key_len as f32).sqrt();
        let mut calls: Vec<DevCall> = Vec::new();
        let mut attends: Vec<usize> = Vec::new();
        calls.push(DevCall::Gather(
            backend
                .k8()
                .prepare_gather_rows(
                    ctx,
                    &self.embedding,
                    &s.tokens,
                    &s.stream_a,
                    rows,
                    hidden,
                    self.embedding_dtype,
                )
                .map_err(|e| de(STEP_BLOCK, e))?,
        ));
        let mut cur_is_a = true;
        for (li, layer) in self.layers.iter().enumerate() {
            let (cur, other) = if cur_is_a {
                (&s.stream_a, &s.stream_b)
            } else {
                (&s.stream_b, &s.stream_a)
            };
            // Attention sub-block: pre-norm, Q/K/V, per-head
            // norms (heads folded into rows), NEOX rotates,
            // K17 attention over committed + block, output
            // projection, close.
            calls.push(DevCall::Norm(backend.k4().prepare_rms_norm(
                ctx,
                cur,
                &layer.attn_norm,
                &s.h,
                rows,
                hidden,
                eps,
            )));
            calls.push(prepare_proj(
                backend,
                &layer.attn_q,
                &s.h,
                &s.q8_qs,
                &s.q8_ds,
                &s.q,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(prepare_proj(
                backend,
                &layer.attn_k,
                &s.h,
                &s.q8_qs,
                &s.q8_ds,
                &s.k,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(prepare_proj(
                backend,
                &layer.attn_v,
                &s.h,
                &s.q8_qs,
                &s.q8_ds,
                &s.v,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(DevCall::Norm(backend.k4().prepare_rms_norm(
                ctx,
                &s.q,
                &layer.attn_q_norm,
                &s.qn,
                rows * q_heads,
                key_len,
                eps,
            )));
            calls.push(DevCall::Norm(backend.k4().prepare_rms_norm(
                ctx,
                &s.k,
                &layer.attn_k_norm,
                &s.kn,
                rows * kv_heads,
                key_len,
                eps,
            )));
            calls.push(DevCall::Rotate(
                backend
                    .k17()
                    .prepare_rotate(
                        ctx,
                        &s.qn,
                        &s.block_positions,
                        &self.inv_freq,
                        rows,
                        q_heads,
                        key_len,
                    )
                    .map_err(|e| we(STEP_BLOCK, e))?,
            ));
            calls.push(DevCall::Rotate(
                backend
                    .k17()
                    .prepare_rotate(
                        ctx,
                        &s.kn,
                        &s.block_positions,
                        &self.inv_freq,
                        rows,
                        kv_heads,
                        key_len,
                    )
                    .map_err(|e| we(STEP_BLOCK, e))?,
            ));
            attends.push(calls.len());
            let sliding = if cfg.is_sliding(li) == Some(true) {
                Some(cfg.sliding_window)
            } else {
                None
            };
            calls.push(DevCall::Attend(
                backend
                    .k17()
                    .prepare_attend(
                        ctx,
                        &s.qn,
                        &layer.kv_k,
                        &layer.kv_v,
                        &s.kn,
                        &s.v,
                        &s.positions,
                        &s.attn,
                        rows,
                        q_heads,
                        kv_heads,
                        key_len,
                        value_len,
                        rows,
                        0,
                        0,
                        cfg.causal_attention,
                        sliding,
                        scale,
                    )
                    .map_err(|e| we(STEP_BLOCK, e))?,
            ));
            calls.push(prepare_proj(
                backend,
                &layer.attn_output,
                &s.attn,
                &s.q8_qs,
                &s.q8_ds,
                &s.branch,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(close_call(
                backend,
                cur,
                &s.branch,
                layer.post_attention_norm.as_ref(),
                other,
                rows,
                hidden,
                eps,
            ));
            cur_is_a = !cur_is_a;
            // FFN sub-block: pre-norm, gate/up, SwiGLU,
            // down, close back into the other stream.
            let (cur, other) = if cur_is_a {
                (&s.stream_a, &s.stream_b)
            } else {
                (&s.stream_b, &s.stream_a)
            };
            calls.push(DevCall::Norm(backend.k4().prepare_rms_norm(
                ctx,
                cur,
                &layer.ffn_norm,
                &s.h,
                rows,
                hidden,
                eps,
            )));
            calls.push(prepare_proj(
                backend,
                &layer.ffn_gate,
                &s.h,
                &s.q8_qs,
                &s.q8_ds,
                &s.gate,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(prepare_proj(
                backend,
                &layer.ffn_up,
                &s.h,
                &s.q8_qs,
                &s.q8_ds,
                &s.up,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(DevCall::Swiglu(backend.k7().prepare_swiglu(
                ctx,
                &s.gate,
                &s.up,
                &s.act,
                rows * ffn,
            )));
            calls.push(prepare_proj(
                backend,
                &layer.ffn_down,
                &s.act,
                &s.q8_qs,
                &s.q8_ds,
                &s.branch,
                rows,
                STEP_BLOCK,
            )?);
            calls.push(close_call(
                backend,
                cur,
                &s.branch,
                layer.post_ffw_norm.as_ref(),
                other,
                rows,
                hidden,
                eps,
            ));
            cur_is_a = !cur_is_a;
        }
        let cur = if cur_is_a { &s.stream_a } else { &s.stream_b };
        calls.push(DevCall::Norm(backend.k4().prepare_rms_norm(
            ctx,
            cur,
            &self.output_norm,
            &s.h,
            rows,
            hidden,
            eps,
        )));
        calls.push(prepare_proj(
            backend, &self.head, &s.h, &s.q8_qs, &s.q8_ds, &s.logits, rows, STEP_BLOCK,
        )?);
        Ok(BlockPlan {
            calls,
            attends,
            rows,
            vocab: cfg.vocab_size as usize,
        })
    }

    /// Build (once per segment row count) the injection
    /// chain.
    fn build_inject_plan(&self, rows: usize) -> Result<InjectPlan> {
        let backend = self.backend;
        let ctx = backend.context();
        let cfg = &self.cfg;
        let s = &self.scratch;
        let hidden = cfg.hidden as usize;
        let kv_heads = cfg.kv_heads as usize;
        let key_len = cfg.key_length as usize;
        let eps = cfg.rms_eps;
        let prefix = vec![
            prepare_proj(
                backend,
                &self.fc,
                &s.features,
                &s.q8_qs,
                &s.q8_ds,
                &s.fused,
                rows,
                STEP_INJECT,
            )?,
            DevCall::Norm(backend.k4().prepare_rms_norm(
                ctx,
                &s.fused,
                &self.enc_output_norm,
                &s.fused_n,
                rows,
                hidden,
                eps,
            )),
        ];
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push([
                prepare_proj(
                    backend,
                    &layer.attn_k,
                    &s.fused_n,
                    &s.q8_qs,
                    &s.q8_ds,
                    &s.ik,
                    rows,
                    STEP_INJECT,
                )?,
                prepare_proj(
                    backend,
                    &layer.attn_v,
                    &s.fused_n,
                    &s.q8_qs,
                    &s.q8_ds,
                    &s.iv,
                    rows,
                    STEP_INJECT,
                )?,
                DevCall::Norm(backend.k4().prepare_rms_norm(
                    ctx,
                    &s.ik,
                    &layer.attn_k_norm,
                    &s.ikn,
                    rows * kv_heads,
                    key_len,
                    eps,
                )),
                DevCall::Rotate(
                    backend
                        .k17()
                        .prepare_rotate(
                            ctx,
                            &s.ikn,
                            &s.chunk_positions,
                            &self.inv_freq,
                            rows,
                            kv_heads,
                            key_len,
                        )
                        .map_err(|e| we(STEP_INJECT, e))?,
                ),
            ]);
        }
        Ok(InjectPlan { prefix, layers })
    }

    /// Rewrite the committed positions array from the
    /// held set (ascending u32s). Queue writes are ordered
    /// before the next submission, so a plan prepared once
    /// reads the current set on every block.
    fn write_positions_array(&self) {
        if self.held.is_empty() {
            return;
        }
        let bytes: Vec<u8> = self
            .held
            .iter()
            .flat_map(|p| (*p as u32).to_le_bytes())
            .collect();
        self.backend
            .context()
            .queue
            .write_buffer(&self.scratch.positions, 0, &bytes);
    }

    /// Fuse conditioning features and write the resulting
    /// K/V into the resident KV at `positions`: the GPU
    /// form of `DflashModel::inject`, with the same
    /// validation order and the same refusals. Positions
    /// must be strictly increasing within the call;
    /// re-injecting a held position overwrites its K/V.
    ///
    /// # Errors
    ///
    /// The CPU pass's errors in its order
    /// ([`DflashError::EmptyInput`],
    /// [`DflashError::PositionConflict`],
    /// [`DflashError::SequenceTooLong`],
    /// [`DflashError::ConditioningWidth`]), plus one
    /// session-specific refusal: a position at or past the
    /// configured KV capacity is
    /// [`DflashError::StepFailed`] at step `"dflash inject"`,
    /// naming the capacity to raise.
    pub fn inject(&mut self, features: &[f32], positions: &[usize]) -> Result<()> {
        if positions.is_empty() {
            return Err(DflashError::EmptyInput);
        }
        for pair in positions.windows(2) {
            if pair[1] <= pair[0] {
                return Err(DflashError::PositionConflict {
                    position: pair[1],
                    detail: "injection positions must be strictly increasing within one call"
                        .to_string(),
                });
            }
        }
        let total = positions[positions.len() - 1] + 1;
        if total > self.cfg.context_length as usize {
            return Err(DflashError::SequenceTooLong {
                total,
                context_length: self.cfg.context_length,
            });
        }
        let width = self.conditioning_width;
        if features.len() != positions.len() * width {
            return Err(DflashError::ConditioningWidth {
                expected: width,
                actual: reported_width(features.len(), positions.len()),
            });
        }
        let last = positions[positions.len() - 1];
        if last >= self.kv_capacity {
            self.diag.event(
                "inject.refused",
                &format!(
                    "position {last} is past the session KV capacity of {} positions",
                    self.kv_capacity
                ),
            );
            return Err(DflashError::StepFailed {
                step: STEP_INJECT,
                detail: format!(
                    "position {last} is past the session's KV capacity of {} positions; raise DflashSessionConfig::kv_capacity for this deployment",
                    self.kv_capacity
                ),
            });
        }
        self.diag.event(
            "inject.begin",
            &format!(
                "rows={} positions={}..{} width={}",
                positions.len(),
                positions[0],
                last,
                width
            ),
        );
        let ctx = self.backend.context();
        let k_w = self.cfg.k_width() as usize;
        let v_w = self.cfg.v_width() as usize;
        let mut offset = 0;
        while offset < positions.len() {
            let rows = INJECT_CHUNK_ROWS.min(positions.len() - offset);
            let chunk_positions = &positions[offset..offset + rows];
            let chunk_features = &features[offset * width..(offset + rows) * width];
            let feature_bytes: Vec<u8> = chunk_features
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ctx.queue
                .write_buffer(&self.scratch.features, 0, &feature_bytes);
            let position_bytes: Vec<u8> = chunk_positions
                .iter()
                .flat_map(|p| (*p as u32).to_le_bytes())
                .collect();
            ctx.queue
                .write_buffer(&self.scratch.chunk_positions, 0, &position_bytes);
            if !self.inject_plans.contains_key(&rows) {
                let plan = self.build_inject_plan(rows)?;
                self.inject_plans.insert(rows, plan);
            }
            let plan = &self.inject_plans[&rows];
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dflash inject chain"),
                });
            plan.encode(
                &mut encoder,
                &self.scratch,
                &self.layers,
                chunk_positions,
                k_w,
                v_w,
            );
            ctx.queue.submit([encoder.finish()]);
            self.stats.submissions += 1;
            self.drain_diag();
            offset += rows;
        }
        self.held.extend(positions.iter().copied());
        self.write_positions_array();
        self.stats.injects += 1;
        self.diag.event(
            "inject.end",
            &format!("cached_positions={}", self.held.len()),
        );
        Ok(())
    }

    /// The conditioning fusion on its own (the CPU model's
    /// public seam): `fc` projection followed by the
    /// encoder output RMSNorm, read back to the host.
    ///
    /// # Errors
    ///
    /// [`DflashError::ConditioningWidth`] on a feature
    /// slice that is not `rows` rows of the conditioning
    /// width; [`DflashError::StepFailed`] for device-side
    /// failures.
    pub fn fuse(&mut self, features: &[f32], rows: usize) -> Result<Vec<f32>> {
        let width = self.conditioning_width;
        if features.len() != rows * width {
            return Err(DflashError::ConditioningWidth {
                expected: width,
                actual: reported_width(features.len(), rows),
            });
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let hidden = self.cfg.hidden as usize;
        let ctx = self.backend.context();
        let mut out = Vec::with_capacity(rows * hidden);
        let mut offset = 0;
        while offset < rows {
            let crows = INJECT_CHUNK_ROWS.min(rows - offset);
            let chunk = &features[offset * width..(offset + crows) * width];
            let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.queue.write_buffer(&self.scratch.features, 0, &bytes);
            if !self.inject_plans.contains_key(&crows) {
                let plan = self.build_inject_plan(crows)?;
                self.inject_plans.insert(crows, plan);
            }
            let plan = &self.inject_plans[&crows];
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dflash fuse chain"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dflash fuse prefix"),
                    timestamp_writes: None,
                });
                for call in &plan.prefix {
                    call.encode_into(&mut pass);
                }
            }
            encoder.copy_buffer_to_buffer(
                &self.scratch.fused_n,
                0,
                &self.scratch.fuse_staging,
                0,
                (crows * hidden * 4) as u64,
            );
            ctx.queue.submit([encoder.finish()]);
            self.stats.submissions += 1;
            let part = ctx
                .map_staging(&self.scratch.fuse_staging, crows * hidden)
                .map_err(|e| we(STEP_SESSION, e))?;
            out.extend_from_slice(&part);
            self.stats.readbacks += 1;
            self.drain_diag();
            offset += crows;
        }
        Ok(out)
    }

    /// Run one block through the draft and return
    /// per-position logits, row-major
    /// `[tokens.len()][vocab]`: the GPU form of
    /// `DflashModel::forward_block`, same validation order,
    /// same row meaning (row `i` is the distribution for
    /// the token following block position
    /// `start_position + i`). The pass never writes the
    /// resident KV.
    ///
    /// # Errors
    ///
    /// The CPU pass's errors in its order
    /// ([`DflashError::EmptyInput`],
    /// [`DflashError::BlockTooLong`],
    /// [`DflashError::TokenOutOfRange`],
    /// [`DflashError::SequenceTooLong`]);
    /// [`DflashError::StepFailed`] for device-side
    /// failures. (The borrowed-table refusals the CPU pass
    /// raises here were already settled at construction;
    /// see the module docs.)
    pub fn forward_block(&mut self, tokens: &[u32], start_position: usize) -> Result<Vec<f32>> {
        self.run_block(tokens, start_position, None)
    }

    /// Run one block through the draft and read back only
    /// the first `row_cap` rows of its logits: the prefix
    /// variant of [`Self::forward_block`] for a caller that
    /// consumes a bounded prefix of the block (the
    /// speculative loop slices at most `depth + 1` rows:
    /// the anchor's row plus one per draft it may propose).
    ///
    /// The device still runs the full block: block
    /// attention is non-causal, so a truncated block would
    /// change the earlier rows' distributions. Only the
    /// staging copy and the host map shrink, so the
    /// returned rows are the full forward's first `row_cap`
    /// rows, bit for bit, in the same row-major layout.
    ///
    /// # Errors
    ///
    /// [`DflashError::StepFailed`] under the
    /// `dflash forward_block` step when `row_cap` is not a
    /// true prefix of the block (`1..=tokens.len()`); the
    /// CPU pass's errors, in its order, otherwise.
    pub fn forward_block_capped(
        &mut self,
        tokens: &[u32],
        start_position: usize,
        row_cap: usize,
    ) -> Result<Vec<f32>> {
        self.run_block(tokens, start_position, Some(row_cap))
    }

    /// The block pass behind both public forwards: the
    /// CPU pass's validations in its order, the one
    /// submission, and the readback of the resolved prefix
    /// (the whole block when uncapped).
    fn run_block(
        &mut self,
        tokens: &[u32],
        start_position: usize,
        row_cap: Option<usize>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        if tokens.is_empty() {
            return Err(DflashError::EmptyInput);
        }
        if tokens.len() > cfg.block_size as usize {
            return Err(DflashError::BlockTooLong {
                len: tokens.len(),
                block_size: cfg.block_size,
            });
        }
        for &token in tokens {
            if token >= cfg.vocab_size {
                return Err(DflashError::TokenOutOfRange {
                    token,
                    vocab_size: cfg.vocab_size,
                });
            }
        }
        let total = start_position + tokens.len();
        if total > cfg.context_length as usize {
            return Err(DflashError::SequenceTooLong {
                total,
                context_length: cfg.context_length,
            });
        }
        let rows = tokens.len();
        let read_rows = match row_cap {
            None => rows,
            Some(cap) => capped_rows(rows, cap).ok_or_else(|| DflashError::StepFailed {
                step: STEP_BLOCK,
                detail: format!(
                    "row cap {cap} is not a prefix of the {rows}-row block; \
                     the cap sizes the readback only, never the block"
                ),
            })?,
        };
        self.diag.event(
            "forward_block.begin",
            &format!(
                "tokens={} start={} cached={}",
                tokens.len(),
                start_position,
                self.held.len()
            ),
        );
        if read_rows < rows {
            self.diag.event(
                "forward_block.capped",
                &format!("rows={rows} returned={read_rows}"),
            );
        }
        let vocab = cfg.vocab_size as usize;
        let ctx = self.backend.context();
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        ctx.queue
            .write_buffer(&self.scratch.tokens, 0, &token_bytes);
        let position_bytes: Vec<u8> = (0..rows)
            .flat_map(|i| ((start_position + i) as u32).to_le_bytes())
            .collect();
        ctx.queue
            .write_buffer(&self.scratch.block_positions, 0, &position_bytes);
        if !self.block_plans.contains_key(&rows) {
            let plan = self.build_block_plan(rows)?;
            self.block_plans.insert(rows, plan);
        }
        let plan = &self.block_plans[&rows];
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dflash block forward"),
            });
        plan.encode(
            &mut encoder,
            ctx,
            start_position,
            self.held.len(),
            BlockReadback {
                logits: &self.scratch.logits,
                staging: &self.scratch.staging,
                rows: read_rows,
            },
        );
        ctx.queue.submit([encoder.finish()]);
        self.stats.submissions += 1;
        let logits = ctx
            .map_staging(&self.scratch.staging, read_rows * vocab)
            .map_err(|e| we(STEP_BLOCK, e))?;
        self.stats.blocks += 1;
        self.stats.readbacks += 1;
        self.stats.logits_values_read += logits.len() as u64;
        self.drain_diag();
        self.capture_block(&logits);
        self.diag
            .event("forward_block.end", &format!("logits={}", logits.len()));
        Ok(logits)
    }
}
