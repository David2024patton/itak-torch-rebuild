//! The device-resident forward: [`ResidentSession`].
//!
//! The `Compute` trait path (see [`crate::compute`]) is the
//! backend's correctness reference, but its currency is host
//! slices: every step uploads its input and reads its output
//! back, and the attention step reads the rotated keys back to
//! the host mirror once per layer per token. A Glimmer decode
//! token through that path is on the order of a thousand
//! blocking submissions and measures at 1.98 tok/s against
//! llama.cpp's 44.31 (bench/gpu-proof-2026-10-30.md), while the
//! kernels themselves bench at llama.cpp's bandwidth in
//! isolation. The composition is the cost, not the math.
//!
//! This module is the composition fixed. A session uploads the
//! whole weight set once (and flushes the upload queue before
//! construction returns, so the copies are paid at
//! construction, not inside the first forward), owns the
//! activation scratch, the
//! per-layer KV buffers ([`DeviceKv`], the storage half of the
//! trait path's `GpuKvState`), and the logits buffer, and runs
//! each forward chunk as ONE command-buffer chain: the
//! embedding gather (K8, token ids read from a device buffer),
//! the weightless embedding norm, then per layer the exact
//! step order `muse_glimmer::GlimmerModel::forward_rows` walks
//! (norms K4 with the fused post-norm-plus-residual entry,
//! projections K1/K2/K3, the fused attention preparation K9
//! (the Q/K norms, the sliding layers' RoPE, and the KV append
//! as one dispatch), attention K6, gate and SwiGLU K7), the
//! final
//! norm, the head, and the K8 finishing, with the logits copy
//! into the readback staging appended to the same encoder. The
//! only host traffic per chunk is the token ids in (one queue
//! write of a few bytes per token) and the finished logits out
//! (one map). Nothing else crosses the bus. A multi-chunk
//! `forward` maps only its final chunk's logits (see
//! [`ResidentSession::forward`]): the earlier chunks' copies
//! land in their staging unread, because only the last
//! chunk's logits are ever returned, and skipping their maps
//! is what lets a prefill's chunk submissions pipeline
//! instead of draining the device between chunks.
//!
//! One source of truth for the step order: this driver mirrors
//! `GlimmerModel::forward_rows` line for line, and the crate's
//! resident-session test runs the same synthetic model through
//! the CPU reference, the trait path, and this path and
//! compares every token, so a step-order drift in either
//! driver fails a gate. The settled conventions are the
//! model's own (see `muse-glimmer`'s model docs): post norms
//! normalize the branch at the hardcoded epsilon below and
//! only then add the untouched residual; RoPE applies to the
//! sliding-window layers only; the head finishing scales
//! first, then softcaps. Two readback shapes share the one
//! chain: `forward` returns the finished logits and the
//! caller picks the token exactly as it does from the trait
//! path, while `forward_argmax` appends K8's on-device
//! reduction to the head segment and reads back eight bytes
//! (the winning index and logit, the host sampler's greedy
//! pick) for callers on the greedy path.
//!
//! Two more shapes serve the speculative loop (TODO T-9.6).
//! The block tail runs the same final norm and head over
//! EVERY row of the chunk and reads back `[rows][vocab]`
//! logits: a verify block's per-position distributions, from
//! the one chain, never a second forward. The capturing
//! forwards additionally copy each named layer's input rows
//! (the residual stream A at that layer's entry, exactly what
//! `GlimmerModel::forward_rows` captures) into a readback
//! staging at the layer boundary: the chain's single pass
//! splits into one pass per layer range so the encoder-level
//! copies can sit between them. And [`ResidentSession::
//! rewind_to`] restores an earlier position: KV slots are
//! addressed by absolute position, views derive from the
//! position, and the ring headroom bounds how far back a
//! rewind may reach (see the method's own contract).
//!
//! The prefix-KV store seam (the `itak-kv` crate) hangs off
//! the same facts: a snapshot's rows are in absolute-position
//! order while the device ring is in slot order, so capture
//! and install both route through the slot-remapping runs
//! ([`prefix_slot_runs`]) rather than copying buffers. The
//! seam is gated by itak-kv's fail-closed switch; with it off
//! no session flow consults the store, captures, or installs,
//! and construction is unchanged.
//!
//! Buffer discipline: activations ping-pong between two
//! stream buffers, one chunk of rows at a time. The fused
//! post-norm entry (K4) is what closes each half-layer: it
//! reads the residual stream and the branch and writes the
//! other stream, so no separate add pass exists anywhere in
//! the chain.
//!
//! Debug: session construction and forward log buffer sizes,
//! positions, and submission counts through `crate::diag`;
//! the counts themselves are also returned in
//! [`SessionStats`]. Per-dispatch GPU timing
//! (`crate::timestamps`) needs no caller cooperation either:
//! in timing mode the session drains the recorder after every
//! chunk into its [`DiagAccumulator`] and finishes the report
//! (the summary table to `WGPU_COMPUTE_DIAG_OUT`, when set)
//! at end of run.

use std::collections::HashMap;

use gguf::ggml::GgmlType;
use muse_glimmer::{
    Dtype, GlimmerConfig, GlimmerError, LayerInputCapture, LayerKind, LayerWeights, Result,
    TensorView, Weights,
};

use crate::compute::{mmv_shape_of, MmvFamily, WgpuCompute};
use crate::device::GpuContext;
use crate::diag::dbg_log;
use crate::error::WgpuError;
use crate::kernels::k10_q4k_gemm::K10Call;
use crate::kernels::k11_q6k_gemm::K11Call;
use crate::kernels::k12_q8_quant::K12QuantCall;
use crate::kernels::k13_q4k_mmq::{K13Call, K13SplitCall};
use crate::kernels::k14_q6k_mmq::{K14Call, K14SplitCall};
use crate::kernels::k15_q4k_mmq_wide::K15Call;
use crate::kernels::k16_q6k_mmq_wide::K16Call;
use crate::kernels::k18_small_batch::K18Call;
use crate::kernels::k19_q4k_mmv::K19Call;
use crate::kernels::k1_q4k_gemv::{K1ActGeom, K1Call, K1Weights};
use crate::kernels::k20_q6k_mmv::K20Call;
use crate::kernels::k21_q5k_mmv::K21Call;
use crate::kernels::k21_q5k_mmv_finish::K21FinishCall;
use crate::kernels::k22_q4k_mmq::K22Call;
use crate::kernels::k23_q4k_coopmat::K23Call as K23CoopmatCall;
use crate::kernels::k23_q4k_mmq::K23Call;
use crate::kernels::k24_q4k_coopmat::K24Call as K24CoopmatCall;
use crate::kernels::k2_q6k_gemv::{K2Call, K2Weights};
use crate::kernels::k3_q5k_gemv::{K3Call, K3Weights};
use crate::kernels::k4_rmsnorm::{K4Call, CHAIN_MAX_WIDTH};
use crate::kernels::k6_attention::{AttendGeom, DeviceKv, K6FlashCall, KvStorage};
use crate::kernels::k7_swiglu::K7Call;
use crate::kernels::k8_head::{
    K8ArgmaxCall, K8FinishCall, K8GatherRowsCall, ARGMAX_GROUPS, GATHER_NORM_MAX_WIDTH,
};
use crate::kernels::k9_attn_prep::{K9PrepCall, PrepArgs};
use crate::timestamps::{
    build_git, build_version, CaptureRecord, DiagAccumulator, DiagMode, RunManifest,
};

/// The post-norm epsilon, hardcoded to match the reference
/// converter and `muse_glimmer::model`'s own `POST_NORM_EPS`
/// (not file metadata, and not exported by that crate). The
/// resident-session cross-path test pins this value's effect:
/// if either side's epsilon drifts, the token streams diverge
/// and the gate fails.
const POST_NORM_EPS: f32 = 1e-8;

/// The structural ceiling on rows one forward chunk
/// processes: the ring headroom algebra (window plus cap
/// minus one), the rewind bound, and the scratch design are
/// all built around chunks no larger than this. The
/// operational cap a session actually runs resolves from
/// config at construction ([`CHUNK_ROWS_ENV`]) and never
/// exceeds this ceiling.
const MAX_CHUNK_ROWS: usize = 64;

/// Environment variable naming the chunk row cap override:
/// the most rows one prefill chunk processes. Operational
/// config, not a compiled constant (house law): lower it to
/// shrink per-chunk scratch and the KV ring headroom with
/// it. An unparsable or out-of-range value falls back to
/// [`DEFAULT_CHUNK_ROWS`], with the fallback logged at
/// session construction.
pub const CHUNK_ROWS_ENV: &str = "WGPU_COMPUTE_CHUNK_ROWS";

/// The chunk row cap when the environment does not override
/// it: the structural ceiling, and the value every recorded
/// bench ran at.
pub const DEFAULT_CHUNK_ROWS: usize = 64;

/// Resolve the chunk row cap from the raw environment value:
/// a plain count inside `1..=MAX_CHUNK_ROWS`, or the default
/// when unset, unparsable, or out of range. Pure, so the
/// sizing law is unit-testable without a device.
fn resolve_chunk_rows(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(n) if (1..=MAX_CHUNK_ROWS).contains(&n) => n,
        _ => DEFAULT_CHUNK_ROWS,
    }
}

/// Rows for a chunk of an `n`-token remainder under cap
/// `cap`: the remainder, capped. Pure sizing math, unit
/// tested; the session's `chunk_rows` is this over its
/// resolved cap. Before the flash switch this also shrank
/// under a scores-buffer budget; flash materializes no
/// scores, so the budget is gone and chunks hold the cap at
/// any context length.
fn chunk_rows_for(cap: usize, n: usize) -> usize {
    n.min(cap)
}

/// Whether chunk `index` of a `count`-chunk forward
/// defers its tail readback (the logits vector, or the
/// argmax tail's eight bytes): every chunk but the
/// last. A forward returns only its final chunk's tail,
/// so an earlier chunk's readback would drain the
/// device (the full poll inside `map_staging`) just to
/// discard its contents, and until it returned the host
/// could not prepare the next chunk: the submissions
/// would serialize against the device. A deferred chunk
/// encodes and submits identically (same chain, same
/// head, same logits copy into staging, same diag
/// stamps); only its map is skipped, so the host runs
/// ahead preparing chunk N+1 while the device still
/// runs chunk N. The final chunk always reads back (it
/// carries the return value), so a single-chunk forward
/// (every decode step) never defers. Pure, so the
/// pipelining contract is unit-testable without a
/// device.
fn defers_readback(index: usize, count: usize) -> bool {
    index + 1 < count
}

/// Chunk row count at which a plan's projections switch from
/// the GEMV kernels to the matrix-matrix kernels: the MMQ
/// pair (K12 quantize plus K13/K14, when the backend built
/// them) first, the tiled GEMM kernels (K10/K11, when the
/// backend built them) behind them as the named fallback.
/// The matrix forms stage each weight tile once per chunk,
/// so past a handful of rows they beat re-streaming the
/// weights per row, and below it the GEMV's decode-tuned
/// shape is the right tool. Decode plans (one row) never
/// reach this threshold. The bench record behind the value
/// is in bench/gpu-resident-2026-10-30.md. Crate-visible
/// because the draft session's projection ladder applies
/// the same bound to its chunked rung (see
/// `dflash_session::proj_candidates`).
pub(crate) const GEMM_MIN_ROWS: usize = 16;

mod plan;
mod prefix;
mod proj;
mod routing;
#[cfg(test)]
mod tests;

pub use proj::{ProjBench, ProjBenchCall, SessionStats};
pub(crate) use proj::{upload_proj, ProjWeights};
pub(crate) use routing::{pow2_chunks, upload_norm};

use plan::*;
use prefix::*;

/// A device-resident Glimmer inference session over one
/// [`WgpuCompute`] backend: weights uploaded once at
/// construction, KV resident across forwards, one submission
/// per forward chunk.
///
/// The session borrows the backend; build the backend unboxed
/// (not through the `Compute` trait object) so the session can
/// reach the kernel pipelines.
#[derive(Debug)]
pub struct ResidentSession<'a> {
    /// The backend whose device and pipelines the session uses.
    backend: &'a WgpuCompute,
    /// The model configuration.
    cfg: GlimmerConfig,
    /// The embedding table, resident in its file dtype.
    embedding: wgpu::Buffer,
    /// The embedding table's dtype (K8 gather family selector).
    embedding_dtype: Dtype,
    /// The final norm vector as an f32 buffer.
    final_norm: wgpu::Buffer,
    /// The head (lm_head) projection.
    output: ProjWeights,
    /// Per-layer resident weights.
    layers: Vec<ResidentLayer>,
    /// Per-layer resident KV storage.
    kv: DeviceKv,
    /// The chunk row cap resolved from config at construction
    /// ([`CHUNK_ROWS_ENV`]): prefill chunks never exceed it,
    /// and the windowed layers' ring headroom is sized from
    /// it (window plus cap minus one).
    chunk_cap: usize,
    /// Tokens forwarded so far (the KV's next position).
    position: usize,
    /// The token count of the most recent prefix-store
    /// install, when one happened: the receipt the store flow
    /// reports (see [`ResidentSession::prefix_match`]).
    prefix_match: Option<usize>,
    /// Cached chunk plans by row count.
    plans: HashMap<usize, ChunkPlan>,
    /// Accumulated counters.
    stats: SessionStats,
    /// The diag timing accumulator, present only when the
    /// backend's context carries a timestamp recorder
    /// (timing mode on a capable device). `None` is the off
    /// path: no drains, no report, no behavior change.
    diag_acc: Option<DiagAccumulator>,
}

impl<'a> ResidentSession<'a> {
    /// Build a session: upload every weight tensor of `weights`
    /// to the device once and lay out the KV storage. No
    /// forward runs here; chunk plans build lazily on the
    /// first forward of each row count.
    ///
    /// # Errors
    ///
    /// The model's step-failure shape, under the step that owns
    /// the tensor: a config/weights layer count mismatch, a
    /// key/value width mismatch (the K6 layout stores one row
    /// width for both), a head dimension past the K6 reduce
    /// bound, or a tensor whose dtype its kernel family does
    /// not cover, each refused by name before any upload of
    /// that tensor.
    pub fn new(backend: &'a WgpuCompute, cfg: &GlimmerConfig, weights: &Weights) -> Result<Self> {
        // The chunk cap resolves first, and the geometry it
        // feeds is refused by name before any upload or
        // helper call: a zero cap, a zero sliding window on
        // a windowed layer, or a zero resolved ring would
        // otherwise panic (or wrap) inside the slot and ring
        // helpers mid-build.
        let chunk_cap = resolve_chunk_rows(std::env::var(CHUNK_ROWS_ENV).ok().as_deref());
        dbg_log!(
            "session chunk config: cap={chunk_cap} rows (env {CHUNK_ROWS_ENV}, \
             default {DEFAULT_CHUNK_ROWS}, ceiling {MAX_CHUNK_ROWS})"
        );
        if let Some(refusal) = geometry_refusal(cfg, chunk_cap) {
            return Err(refusal);
        }
        if weights.layers.len() != cfg.layers.len() {
            return Err(GlimmerError::StepFailed {
                step: "session",
                detail: format!(
                    "weights carry {} layers but the config pattern has {}",
                    weights.layers.len(),
                    cfg.layers.len()
                ),
            });
        }
        if cfg.key_length != cfg.value_length {
            return Err(GlimmerError::StepFailed {
                step: "attention",
                detail: format!(
                    "key length {} differs from value length {}; the gpu kv layout stores \
                     keys and values at one row width",
                    cfg.key_length, cfg.value_length
                ),
            });
        }
        if cfg.key_length > 128 {
            return Err(GlimmerError::StepFailed {
                step: "attention",
                detail: format!(
                    "head dim {} exceeds the k6 reduce thread bound of 128",
                    cfg.key_length
                ),
            });
        }
        let ctx = backend.context();
        ctx.check_tensor_fits(&weights.embedding.name, weights.embedding.data.len() as u64)
            .map_err(|e| we(e, "embed"))?;
        let embedding = ctx.upload_bytes(&weights.embedding.name, &weights.embedding.data);
        let final_norm = upload_norm(backend, &weights.final_norm, "rms_norm")?;
        let output = upload_proj(backend, &weights.output, "lm_head")?;
        if output.out_rows() != cfg.vocab_size as usize {
            return Err(GlimmerError::StepFailed {
                step: "lm_head",
                detail: format!(
                    "head matrix produces {} rows but the vocab is {}",
                    output.out_rows(),
                    cfg.vocab_size
                ),
            });
        }
        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut weight_bytes = weights.embedding.data.len();
        for (w, kind) in weights.layers.iter().zip(cfg.layers.iter()) {
            let layer = ResidentLayer::upload(backend, w, *kind)?;
            weight_bytes += layer.weight_bytes();
            layers.push(layer);
        }
        let pattern: Vec<attention::LayerKind> = cfg
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Global => attention::LayerKind::Global,
                LayerKind::SlidingWindow => attention::LayerKind::Windowed {
                    window: cfg.sliding_window as usize,
                },
            })
            .collect();
        // The KV storage format is the backend's
        // resolved switch (WGPU_COMPUTE_KV_F16, see
        // crate::compute): f32 unless the exact value
        // "1" opened it. The session names its resolved
        // format here as well as in the capture manifest,
        // so a run log shows which layout the plans were
        // built against.
        let kv_storage = if backend.kv_f16() {
            KvStorage::F16
        } else {
            KvStorage::F32
        };
        dbg_log!(
            "session kv storage: {} (env WGPU_COMPUTE_KV_F16 resolved on the backend)",
            kv_storage.name()
        );
        dbg_log!(
            "session built: layers={} resident weight bytes={} vocab={} hidden={}",
            layers.len(),
            weight_bytes,
            cfg.vocab_size,
            cfg.hidden
        );
        // The diag accumulator exists exactly when the
        // context carries a recorder; it reads its report
        // destination from the environment once, here.
        let mut diag_acc = ctx.diag_recorder().map(|_| DiagAccumulator::from_env());
        if let Some(acc) = &diag_acc {
            dbg_log!(
                "session diag timing on: drains after every chunk, report to {}",
                acc.out_path().map_or_else(
                    || "the diag channel only".to_string(),
                    |p| p.display().to_string()
                )
            );
        }
        // Capture level: stamp the run manifest now, while
        // the resolved configuration and the session shape
        // are all still in hand. A no-op below capture
        // (begin_manifest itself is capture-gated), so the
        // timing and off paths construct exactly as before.
        if let Some(acc) = &mut diag_acc {
            acc.begin_manifest(Self::capture_manifest(backend, cfg, chunk_cap));
        }
        // Flush the weight uploads before the session is
        // handed out. `upload_bytes` stages its copies on
        // the queue: they execute in queue order ahead of
        // the next submission, so an unflushed session
        // leaves the whole weight set (16.76 GB on the real
        // Glimmer file) to be copied in front of the first
        // forward's first chunk, and that chunk's blocking
        // readback is where the copy time lands: the
        // prefill profile's ~1.7 s first-slice latency
        // (bench/prefill-profile-2026-11-05.md), in the
        // prefill wall but in no kernel's timing, since
        // copies are not dispatches. Submitting an empty
        // command buffer flushes the queue's pending
        // writes and the poll pays the copies here, at
        // construction, where "session built" should mean
        // the weights are resident. The total copy work is
        // unchanged; only its attribution moves.
        ctx.queue.submit([ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("session upload flush"),
            })
            .finish()]);
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GlimmerError::StepFailed {
                step: "session",
                detail: format!("flushing the session's weight uploads failed: {e}"),
            })?;
        Ok(ResidentSession {
            backend,
            cfg: cfg.clone(),
            embedding,
            embedding_dtype: weights.embedding.dtype,
            final_norm,
            output,
            layers,
            kv: DeviceKv::new_with_storage(&pattern, ring_capacity(cfg, chunk_cap), kv_storage),
            chunk_cap,
            position: 0,
            prefix_match: None,
            plans: HashMap::new(),
            stats: SessionStats::default(),
            diag_acc,
        })
    }

    /// The model configuration the session was built for.
    #[must_use]
    pub fn config(&self) -> &GlimmerConfig {
        &self.cfg
    }

    /// Tokens forwarded so far; the next forward continues at
    /// this position.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// The session's accumulated counters.
    #[must_use]
    pub fn stats(&self) -> SessionStats {
        self.stats
    }

    /// Clear the KV and rewind to position zero. Chunk plans
    /// bind the old KV buffers, so they are dropped with it.
    pub fn reset(&mut self) {
        let pattern: Vec<attention::LayerKind> = self
            .cfg
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Global => attention::LayerKind::Global,
                LayerKind::SlidingWindow => attention::LayerKind::Windowed {
                    window: self.cfg.sliding_window as usize,
                },
            })
            .collect();
        self.kv = DeviceKv::new_with_storage(
            &pattern,
            ring_capacity(&self.cfg, self.chunk_cap),
            if self.backend.kv_f16() {
                KvStorage::F16
            } else {
                KvStorage::F32
            },
        );
        self.plans.clear();
        self.position = 0;
        // The prefix receipt belongs to the KV contents just
        // discarded: leaving it set would serve a stale match for
        // a prefix this session no longer holds.
        self.prefix_match = None;
        dbg_log!("session reset: kv cleared, position 0");
    }

    /// Open the persistent prefix store from the environment,
    /// when the seam is enabled: `None` when itak-kv's
    /// fail-closed switch ([`itak_kv::ENABLE_ENV`]) is off, in
    /// which case NO store is opened and no store directory is
    /// created; `Some` of the open result when it is on. This
    /// is the only door through which a session flow reaches
    /// the store, so the switch-off path provably touches no
    /// disk state.
    pub fn prefix_store_open() -> Option<std::result::Result<itak_kv::PrefixStore, itak_kv::KvError>>
    {
        if !itak_kv::prefix_store_enabled() {
            return None;
        }
        Some(itak_kv::PrefixStore::open(&itak_kv::StoreConfig::from_env()))
    }

    /// The token count the most recent prefix install restored
    /// into this session, or `None` when no install has
    /// happened: the store flow's receipt, also stamped into
    /// the diag manifest's session section at install time
    /// (capture level) as `prefix_restored_tokens`.
    #[must_use]
    pub fn prefix_match(&self) -> Option<usize> {
        self.prefix_match
    }

    /// Capture the session's current device KV into an itak-kv
    /// snapshot: the prefix-KV store's input, read back from
    /// the device at the session's current position.
    ///
    /// Per layer, the snapshot carries exactly the visible
    /// rows ([`prefix_visible_range`]): every row for a global
    /// layer, the last `sliding_window` rows for a windowed
    /// one, tagged with the first stored row's absolute
    /// position. Windowed rows are read out of the device ring
    /// (capacity `sliding_window + chunk_cap - 1`) through
    /// [`prefix_slot_runs`], so the rows come back in absolute
    /// position order, not slot order: the readback is a
    /// slot-remapping read, one ranged read per contiguous
    /// slot run (at most two runs per windowed layer).
    ///
    /// Gated by the prefix store switch: with the switch off
    /// this refuses by name (see [`prefix_switch_refusal`])
    /// instead of reading anything back. A session at position
    /// zero has no prefix and refuses by name too. A session
    /// whose KV storage is f16 refuses by name before any
    /// readback (see [`prefix_storage_refusal`]): the snapshot
    /// format is f32 and the seam does not convert.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `prefix_capture` for
    /// the switch-off, f16-storage, and empty refusals, under
    /// `attention` for a layer with no device buffers, and the
    /// snapshot's own validation refusal if the reassembled
    /// rows disagree with the geometry (a divergence between
    /// the device state's shape and the session's position
    /// bookkeeping, named rather than stored).
    pub fn capture_prefix_snapshot(
        &mut self,
        model_fingerprint: &str,
    ) -> Result<itak_kv::KvSnapshot> {
        if !itak_kv::prefix_store_enabled() {
            return Err(prefix_switch_refusal("prefix_capture"));
        }
        if let Some(refusal) = prefix_storage_refusal("prefix_capture", self.kv.storage()) {
            return Err(refusal);
        }
        if self.position == 0 {
            return Err(GlimmerError::StepFailed {
                step: "prefix_capture",
                detail: "session position is 0; there is no prefix to capture".to_string(),
            });
        }
        let ctx = self.backend.context();
        let row = self.cfg.k_width() as usize;
        let ring = ring_capacity(&self.cfg, self.chunk_cap);
        let window = self.cfg.sliding_window as usize;
        let mut layers = Vec::with_capacity(self.cfg.layers.len());
        for (index, kind) in self.cfg.layers.iter().enumerate() {
            let layer_kv = self.kv.layer(index, "attention")?;
            let (first, rows) = prefix_visible_range(kind, window, self.position);
            let mut keys = Vec::with_capacity(rows * row);
            let mut values = Vec::with_capacity(rows * row);
            for run in prefix_slot_runs(kind, first, rows, ring) {
                keys.extend_from_slice(
                    &ctx.read_f32_at(&layer_kv.k, run.slot * row, run.count * row)
                        .map_err(|e| we(e, "attention"))?,
                );
                values.extend_from_slice(
                    &ctx.read_f32_at(&layer_kv.v, run.slot * row, run.count * row)
                        .map_err(|e| we(e, "attention"))?,
                );
            }
            layers.push(itak_kv::LayerSnapshot {
                first_position: first,
                keys,
                values,
            });
        }
        let snapshot = itak_kv::KvSnapshot {
            geometry: prefix_geometry(&self.cfg),
            model_fingerprint: model_fingerprint.to_string(),
            token_count: self.position,
            layers,
        };
        snapshot.validate().map_err(|e| GlimmerError::StepFailed {
            step: "prefix_capture",
            detail: e.to_string(),
        })?;
        self.stats.prefix_captures += 1;
        dbg_log!(
            "prefix capture: {} tokens, {} layers, fingerprint {}",
            snapshot.token_count,
            snapshot.layers.len(),
            snapshot.model_fingerprint
        );
        Ok(snapshot)
    }

    /// Install a verified prefix snapshot into the device KV
    /// and set the session position to its token count, so the
    /// next forward continues at the first unmatched token.
    /// Returns the installed token count.
    ///
    /// Order of operations is the safety contract. The switch
    /// is checked first, then the KV storage format (an f16
    /// session refuses by name, see [`prefix_storage_refusal`],
    /// before the snapshot is even compared); then the
    /// snapshot is validated whole
    /// ([`validate_prefix_snapshot`]: self-consistency,
    /// geometry against this session, the caller's required
    /// fingerprint, non-empty, within the context capacity)
    /// while the session is still untouched. Only a snapshot
    /// that passes every check reaches the reset: the session
    /// resets (fresh [`DeviceKv`], chunk plans dropped, since
    /// plans bind the old KV buffers), each layer's buffers are
    /// ensured for the installed count, and the stored rows
    /// are uploaded through the queue's buffer-write path at
    /// their remapped slots ([`prefix_slot_runs`]): global
    /// rows at slots `0..n` in one run, windowed rows at
    /// `position % ring_capacity` in at most two runs, where
    /// the ring is `sliding_window + chunk_cap - 1`, NOT the
    /// host cache's exact window. The writes ride the queue in
    /// order ahead of the next forward's submission, so no
    /// flush or readback is needed here.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `prefix_install`
    /// naming the refusal (switch off, f16 KV storage,
    /// inconsistent snapshot, geometry mismatch, fingerprint
    /// mismatch, empty, or past the context capacity), with
    /// the session left exactly as it was; or a device failure
    /// from ensuring the KV buffers after validation, which is
    /// a hardware refusal, not a snapshot refusal.
    pub fn install_prefix_snapshot(
        &mut self,
        snapshot: &itak_kv::KvSnapshot,
        expected_fingerprint: &str,
    ) -> Result<usize> {
        if !itak_kv::prefix_store_enabled() {
            return Err(prefix_switch_refusal("prefix_install"));
        }
        if let Some(refusal) = prefix_storage_refusal("prefix_install", self.kv.storage()) {
            return Err(refusal);
        }
        let matched = validate_prefix_snapshot(&self.cfg, expected_fingerprint, snapshot)?;
        self.reset();
        let ctx = self.backend.context();
        let row = self.cfg.k_width() as usize;
        let ring = ring_capacity(&self.cfg, self.chunk_cap);
        for (index, layer_snap) in snapshot.layers.iter().enumerate() {
            let kind = self.cfg.layers[index];
            self.kv
                .ensure_layer(ctx, index, row, snapshot.token_count, "attention")?;
            let layer_kv = self.kv.layer(index, "attention")?;
            let rows = layer_snap.rows(row);
            for run in prefix_slot_runs(&kind, layer_snap.first_position, rows, ring) {
                let k_slice = &layer_snap.keys[run.row * row..(run.row + run.count) * row];
                let k_bytes: Vec<u8> = k_slice.iter().flat_map(|v| v.to_le_bytes()).collect();
                ctx.queue
                    .write_buffer(&layer_kv.k, (run.slot * row * 4) as u64, &k_bytes);
                let v_slice = &layer_snap.values[run.row * row..(run.row + run.count) * row];
                let v_bytes: Vec<u8> = v_slice.iter().flat_map(|v| v.to_le_bytes()).collect();
                ctx.queue
                    .write_buffer(&layer_kv.v, (run.slot * row * 4) as u64, &v_bytes);
            }
        }
        self.position = matched;
        self.prefix_match = Some(matched);
        self.stats.prefix_restores += 1;
        self.stats.prefix_restored_tokens += matched as u64;
        if let Some(acc) = &mut self.diag_acc {
            acc.note_session_pair("prefix_restored_tokens", matched.to_string());
        }
        dbg_log!(
            "prefix install: restored {matched} tokens (fingerprint {}); session position \
             is {matched}, the next forward continues at the first unmatched token",
            snapshot.model_fingerprint
        );
        Ok(matched)
    }

    /// Look `tokens` up in the prefix store and install the
    /// longest verified hit: the session-level restore flow.
    /// Returns the installed token count, or `None` when the
    /// store does not serve this sequence.
    ///
    /// `None` is the fallback contract, never a failure: the
    /// switch is off, the session is not at position zero (a
    /// restore is a session-start act; installing mid-sequence
    /// would reset state the caller is using), the session's
    /// KV storage is f16 (snapshots are f32 and the seam does
    /// not convert, see [`prefix_storage_refusal`]; the
    /// install half refuses the same combination by name, and
    /// this flow names it on the diag channel instead of
    /// surfacing it as an error), the store holds no verified
    /// prefix of `tokens`, the store refuses its read, or the
    /// hit fails this session's own install validation
    /// (geometry, fingerprint, capacity). Each of those is
    /// named on the diag channel, and in every `None` case the
    /// session is left exactly as it was, so the caller falls
    /// back to the normal cold prefill. A device failure during
    /// an install that already passed validation is the one
    /// hard error, matching
    /// [`ResidentSession::install_prefix_snapshot`].
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] only for a device failure
    /// during the install phase.
    pub fn restore_prefix_from_store(
        &mut self,
        store: &mut itak_kv::PrefixStore,
        tokens: &[u32],
        model_fingerprint: &str,
    ) -> Result<Option<usize>> {
        if !itak_kv::prefix_store_enabled() {
            return Ok(None);
        }
        if self.position != 0 {
            dbg_log!(
                "prefix restore skipped: session position is {}, not 0; a restore is a \
                 session-start act and the live sequence is left alone",
                self.position
            );
            return Ok(None);
        }
        if let Some(refusal) = prefix_storage_refusal("prefix_restore", self.kv.storage()) {
            dbg_log!("prefix restore skipped: {refusal}; cold prefill serves");
            return Ok(None);
        }
        let geometry = prefix_geometry(&self.cfg);
        let hit = match store.lookup(
            tokens,
            Some(&geometry),
            Some(model_fingerprint),
            itak_kv::now_unix(),
        ) {
            Ok(hit) => hit,
            Err(e) => {
                dbg_log!("prefix restore skipped: store lookup refused: {e}; cold prefill serves");
                return Ok(None);
            }
        };
        let Some(hit) = hit else {
            return Ok(None);
        };
        if hit.token_count == 0 {
            return Ok(None);
        }
        if let Err(e) = validate_prefix_snapshot(&self.cfg, model_fingerprint, &hit.snapshot) {
            dbg_log!("prefix restore skipped: the store hit fails install validation: {e}; cold prefill serves");
            return Ok(None);
        }
        let matched = self.install_prefix_snapshot(&hit.snapshot, model_fingerprint)?;
        Ok(Some(matched))
    }

    /// Capture the session's current prefix and store it under
    /// `tokens`: the store flow's write half, called after a
    /// cold prefill of exactly `tokens` completed. The session
    /// position must equal the token count (the snapshot covers
    /// positions `0..position` by construction, so storing it
    /// under any other token list would file one sequence's KV
    /// under another's key: refused by name).
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `prefix_store` for
    /// the switch-off, position, capture, and store refusals.
    pub fn capture_and_store_prefix(
        &mut self,
        store: &mut itak_kv::PrefixStore,
        tokens: &[u32],
        model_fingerprint: &str,
    ) -> Result<()> {
        if !itak_kv::prefix_store_enabled() {
            return Err(prefix_switch_refusal("prefix_store"));
        }
        if self.position != tokens.len() {
            return Err(GlimmerError::StepFailed {
                step: "prefix_store",
                detail: format!(
                    "session position {} does not equal the {} tokens to store under; a \
                     snapshot covers exactly the forwarded prefix, so any other token \
                     list would file one sequence's KV under another's key",
                    self.position,
                    tokens.len()
                ),
            });
        }
        let snapshot = self.capture_prefix_snapshot(model_fingerprint)?;
        store
            .put(tokens, &snapshot, itak_kv::now_unix())
            .map_err(|e| GlimmerError::StepFailed {
                step: "prefix_store",
                detail: e.to_string(),
            })?;
        dbg_log!(
            "prefix store: stored {} tokens under fingerprint {model_fingerprint}",
            tokens.len()
        );
        Ok(())
    }

    /// Run one forward over `tokens` with the prefix store in
    /// the loop: the whole session-level flow in one call.
    ///
    /// At session start (position zero, switch on) the longest
    /// stored prefix of `tokens` is installed and only the
    /// unmatched suffix is forwarded. A hit covering the whole
    /// prompt is installed in full, then rewound by one
    /// position and its last token re-forwarded, because a
    /// forward's logits are produced by that token's forward
    /// and no snapshot carries logits; the re-forward costs
    /// one token and reproduces exactly the cold run's last
    /// step. After the forward completes, the full prefix is
    /// captured and stored (hit or miss), so a later session
    /// can restore it; a capture or store failure there is
    /// named on the diag channel and never fails a forward
    /// whose logits are already computed.
    ///
    /// With the switch off, or mid-sequence, this is exactly
    /// [`ResidentSession::forward`]: no store is consulted, no
    /// capture happens, and the encode path is unchanged.
    ///
    /// # Errors
    ///
    /// The same validation and step failures as
    /// [`ResidentSession::forward`], plus a device failure
    /// during a prefix install.
    pub fn forward_with_prefix_store(
        &mut self,
        store: &mut itak_kv::PrefixStore,
        tokens: &[u32],
        model_fingerprint: &str,
    ) -> Result<Vec<f32>> {
        if !itak_kv::prefix_store_enabled() || self.position != 0 {
            return self.forward(tokens);
        }
        let matched = self
            .restore_prefix_from_store(store, tokens, model_fingerprint)?
            .unwrap_or(0);
        let logits = if matched > 0 && matched == tokens.len() {
            // The whole prompt was restored; rewind one
            // position and re-forward the last token so the
            // returned logits are that token's forward product,
            // exactly as the cold path computes them.
            self.rewind_to(matched - 1)?;
            self.forward(&tokens[matched - 1..])?
        } else {
            self.forward(&tokens[matched..])?
        };
        if let Err(e) = self.capture_and_store_prefix(store, tokens, model_fingerprint) {
            dbg_log!(
                "prefix store: post-forward capture/store failed: {e}; the forward's \
                 result stands"
            );
        }
        Ok(logits)
    }

    /// Run one forward over `tokens` and return the finished
    /// logits of the last token, exactly the values the trait
    /// path's `GlimmerModel::forward` returns. The prompt is
    /// processed in chunks (one submission each); a
    /// single-token decode is one chunk, one submission, one
    /// readback. A multi-chunk forward reads back only its
    /// final chunk (see [`defers_readback`]): the chunk
    /// submissions pipeline, the host preparing chunk N+1
    /// while the device still runs chunk N, and the final
    /// chunk's blocking map is the call's only device wait.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::EmptyInput`] on an empty slice and
    /// [`GlimmerError::TokenOutOfRange`] naming the first token
    /// past the vocabulary, matching the model's own
    /// validation; kernel refusals surface as
    /// [`GlimmerError::StepFailed`] under the owning step.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.validate_tokens(tokens)?;
        // Counted at the end, on success only (see forward's
        // return): a refused forward is not a served forward.
        // The chunk count is known before any chunk runs
        // (the cap is fixed for the session's life), so the
        // loop can mark every chunk but the last deferred:
        // their logits are computed and copied exactly as
        // before but never mapped, and the submissions
        // pipeline instead of each one draining the device
        // on a blocking readback whose contents the next
        // iteration would overwrite unread.
        let mut count = 0usize;
        let mut remaining = tokens.len();
        while remaining > 0 {
            let rows = self.chunk_rows(remaining);
            count += 1;
            remaining -= rows;
        }
        let mut rest = tokens;
        let mut logits = Vec::new();
        let mut index = 0usize;
        while !rest.is_empty() {
            let rows = self.chunk_rows(rest.len());
            let defer = defers_readback(index, count);
            match self
                .forward_chunk(&rest[..rows], ChunkTail::Logits, &[], defer)?
                .0
            {
                ChunkOutcome::Logits(chunk_logits) => logits = chunk_logits,
                // A deferred chunk produces no outcome; the
                // final chunk's logits are the forward's.
                ChunkOutcome::Deferred => {}
                ChunkOutcome::Argmax(..) | ChunkOutcome::Block(..) => {
                    unreachable!("logits tail yields logits")
                }
            }
            rest = &rest[rows..];
            index += 1;
        }
        self.capture_forward(CaptureRecord::KIND_FORWARD, &logits);
        self.stats.forwards += 1;
        self.stats.tokens += tokens.len() as u64;
        Ok(logits)
    }

    /// Run one forward over `tokens` and return the greedy
    /// next token and its finished logit, reduced ON THE
    /// DEVICE: the same forward as [`ResidentSession::forward`]
    /// (same chunks, same chain, same head), except each
    /// chunk's head segment appends K8's argmax reduction and
    /// the readback is the reduction's eight bytes (winning
    /// index, winning logit) instead of the logits vector.
    /// The winner is the host sampler's greedy pick (maximum
    /// logit, lowest index on an exact tie), so a generation
    /// driven by this method token-matches one driven by
    /// `forward` plus a host argmax, which is the property
    /// the resident-session test pins. Callers that need the
    /// full distribution (sampling, top-k, probabilities)
    /// keep using `forward`; this method exists for the
    /// greedy path, where the vector itself is waste. Like
    /// `forward`, a multi-chunk call defers every chunk's
    /// readback but the final chunk's (see
    /// [`defers_readback`]): an intermediate chunk's winner
    /// is overwritten unread by the next chunk, so its
    /// eight-byte map was the same pure serialization.
    ///
    /// # Errors
    ///
    /// The same validation and step failures as
    /// [`ResidentSession::forward`].
    pub fn forward_argmax(&mut self, tokens: &[u32]) -> Result<(u32, f32)> {
        self.validate_tokens(tokens)?;
        // Counted at the end, on success only (see forward's
        // return): a refused forward is not a served forward.
        // The same deferral as `forward`: the chunk count
        // is known up front, and every chunk but the last
        // submits without its readback.
        let mut count = 0usize;
        let mut remaining = tokens.len();
        while remaining > 0 {
            let rows = self.chunk_rows(remaining);
            count += 1;
            remaining -= rows;
        }
        let mut rest = tokens;
        let mut winner = (0, f32::NEG_INFINITY);
        let mut index = 0usize;
        while !rest.is_empty() {
            let rows = self.chunk_rows(rest.len());
            let defer = defers_readback(index, count);
            match self
                .forward_chunk(&rest[..rows], ChunkTail::Argmax, &[], defer)?
                .0
            {
                ChunkOutcome::Argmax(id, logit) => winner = (id, logit),
                // A deferred chunk's winner is never read;
                // the final chunk's winner is the call's.
                ChunkOutcome::Deferred => {}
                ChunkOutcome::Logits(_) | ChunkOutcome::Block(_) => {
                    unreachable!("argmax tail yields argmax")
                }
            }
            rest = &rest[rows..];
            index += 1;
        }
        self.capture_argmax(winner);
        self.stats.forwards += 1;
        self.stats.tokens += tokens.len() as u64;
        Ok(winner)
    }

    /// Run one forward over `tokens` and return the finished
    /// logits of the last token plus, for each layer index in
    /// `capture_layers`, the residual rows that entered that
    /// layer ([`LayerInputCapture`], ascending layer order):
    /// the resident counterpart of
    /// `GlimmerModel::forward_capturing`, with the same
    /// additive-capture contract. Captures span the whole
    /// forward: a prompt that splits into chunks yields one
    /// capture per layer with the chunks' rows concatenated
    /// in position order.
    ///
    /// # Errors
    ///
    /// The same validation and step failures as
    /// [`ResidentSession::forward`], plus
    /// [`GlimmerError::CaptureLayerOutOfRange`] for a capture
    /// index at or past the layer count, refused before any
    /// chunk runs (the model's own rule).
    pub fn forward_capturing(
        &mut self,
        tokens: &[u32],
        capture_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<LayerInputCapture>)> {
        self.validate_tokens(tokens)?;
        let layers = self.validate_capture(capture_layers)?;
        // Counted at the end, on success only (see forward's
        // return): a refused forward is not a served forward.
        let mut rest = tokens;
        let mut logits = Vec::new();
        let mut captures: Vec<LayerInputCapture> = Vec::new();
        while !rest.is_empty() {
            let rows = self.chunk_rows(rest.len());
            let (outcome, chunk_captures) =
                self.forward_chunk(&rest[..rows], ChunkTail::Logits, &layers, false)?;
            match outcome {
                ChunkOutcome::Logits(chunk_logits) => logits = chunk_logits,
                ChunkOutcome::Argmax(..) | ChunkOutcome::Block(..) | ChunkOutcome::Deferred => {
                    unreachable!("logits tail yields logits")
                }
            }
            merge_captures(&mut captures, chunk_captures);
            rest = &rest[rows..];
        }
        self.capture_forward(CaptureRecord::KIND_FORWARD, &logits);
        self.stats.forwards += 1;
        self.stats.tokens += tokens.len() as u64;
        Ok((logits, captures))
    }

    /// Run one forward over `tokens` and return the finished
    /// logits of EVERY token in the block, row-major
    /// `[tokens][vocab]`, plus the layer-input captures
    /// `capture_layers` names (possibly none): the resident
    /// counterpart of `GlimmerModel::forward_block_capturing`,
    /// and the verify-round forward of the speculative loop.
    /// Each row is finished exactly as [`ResidentSession::
    /// forward`] finishes its single row (the same final norm
    /// and head, run at the block's batch through the block
    /// tail), so row `i` is the distribution for the token
    /// following the prefix extended by `tokens[..=i]`.
    ///
    /// # Errors
    ///
    /// The same validation and step failures as
    /// [`ResidentSession::forward_capturing`].
    pub fn forward_block_capturing(
        &mut self,
        tokens: &[u32],
        capture_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<LayerInputCapture>)> {
        self.validate_tokens(tokens)?;
        let layers = self.validate_capture(capture_layers)?;
        // Counted at the end, on success only (see forward's
        // return): a refused forward is not a served forward.
        let mut rest = tokens;
        let mut logits: Vec<f32> = Vec::new();
        let mut captures: Vec<LayerInputCapture> = Vec::new();
        while !rest.is_empty() {
            let rows = self.chunk_rows(rest.len());
            let (outcome, chunk_captures) =
                self.forward_chunk(&rest[..rows], ChunkTail::BlockLogits, &layers, false)?;
            match outcome {
                ChunkOutcome::Block(chunk_logits) => logits.extend_from_slice(&chunk_logits),
                ChunkOutcome::Logits(_) | ChunkOutcome::Argmax(..) | ChunkOutcome::Deferred => {
                    unreachable!("block tail yields block logits")
                }
            }
            merge_captures(&mut captures, chunk_captures);
            rest = &rest[rows..];
        }
        self.capture_forward(CaptureRecord::KIND_BLOCK, &logits);
        self.stats.forwards += 1;
        self.stats.tokens += tokens.len() as u64;
        Ok((logits, captures))
    }

    /// Rewind the session to an earlier `position`: the KV
    /// entries at positions `position..` are abandoned, and
    /// the next forward continues at `position`, overwriting
    /// them positionally.
    ///
    /// Soundness: KV slots are addressed by absolute position
    /// (global layers) or by `position % ring` (windowed
    /// layers), every attention view derives from the position
    /// a chunk ends at, and a chunk's appends land before its
    /// queries attend. The one hazard is the windowed ring: a
    /// discarded write can alias a committed key a full ring
    /// away. The ring spans `window + chunk_cap - 1`
    /// positions, so an alias lands inside a later query's
    /// window only when the discarded span exceeds the
    /// session's chunk cap (the algebra is the ring
    /// capacity comment's own). This method therefore refuses
    /// a rewind discarding more than `chunk_cap`
    /// positions; [`ResidentSession::reset`] is the path for
    /// a full rewind. A speculative round discards at most
    /// its block (depth + 1 positions), far inside the bound.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under the `session` step
    /// when `position` is ahead of the current position or
    /// the discarded span exceeds the bound above.
    pub fn rewind_to(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(GlimmerError::StepFailed {
                step: "session",
                detail: format!(
                    "rewind to {position} is ahead of the current position {}",
                    self.position
                ),
            });
        }
        let span = self.position - position;
        if span > self.chunk_cap {
            return Err(GlimmerError::StepFailed {
                step: "session",
                detail: format!(
                    "rewind from {} to {position} discards {span} positions, past the \
                     {}-position ring headroom; reset the session instead",
                    self.position, self.chunk_cap
                ),
            });
        }
        if span > 0 {
            dbg_log!(
                "session rewind: position {} -> {position} (span {span}); entries past the \
                 target are never read (views derive from position) and are overwritten \
                 positionally by the next forward",
                self.position
            );
            self.position = position;
        }
        Ok(())
    }

    /// Validate a capture layer list the model's way (an
    /// index at or past the layer count refuses with
    /// [`GlimmerError::CaptureLayerOutOfRange`]) and return
    /// it sorted ascending with duplicates removed: the
    /// chain segments and the returned captures both walk
    /// layers in ascending order.
    fn validate_capture(&self, capture_layers: &[usize]) -> Result<Vec<usize>> {
        let mut layers: Vec<usize> = capture_layers.to_vec();
        for &layer in &layers {
            if layer >= self.cfg.block_count as usize {
                return Err(GlimmerError::CaptureLayerOutOfRange {
                    layer,
                    block_count: self.cfg.block_count,
                });
            }
        }
        layers.sort_unstable();
        layers.dedup();
        Ok(layers)
    }

    /// The input validation both forward entry points share,
    /// matching the model's own: [`GlimmerError::EmptyInput`]
    /// on an empty slice and [`GlimmerError::TokenOutOfRange`]
    /// naming the first token past the vocabulary.
    fn validate_tokens(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(GlimmerError::EmptyInput);
        }
        for &token in tokens {
            if token >= self.cfg.vocab_size {
                return Err(GlimmerError::TokenOutOfRange {
                    token,
                    vocab_size: self.cfg.vocab_size,
                });
            }
        }
        Ok(())
    }

    /// Rows for the next chunk of an `n`-token remainder: the
    /// remainder under the session's resolved chunk cap.
    /// Flash attention materializes no scores, so no budget
    /// shrinks the chunk at long context (the two-pass form's
    /// scores scratch did, and chunks decayed to a handful of
    /// rows at full context; that decay is gone with it).
    fn chunk_rows(&self, n: usize) -> usize {
        chunk_rows_for(self.chunk_cap, n)
    }

    /// Stored entries and first stored position for layer
    /// `kind` after a chunk ending at absolute position `end`.
    /// Windowed layers expose the whole ring (window plus
    /// chunk headroom); the K6 mask applies the true window
    /// per query, so the extra entries are simply never
    /// visible to the queries they are too old for.
    fn view_of(&self, kind: LayerKind, end: usize) -> (usize, usize) {
        match kind {
            LayerKind::Global => (end, 0),
            LayerKind::SlidingWindow => {
                let stored = end.min(ring_capacity(&self.cfg, self.chunk_cap));
                (stored, end - stored)
            }
        }
    }

    /// Run one chunk: ensure KV, refresh the plan's positions,
    /// upload the token ids, encode the whole chain into one
    /// command buffer, submit once, and read back per `tail`:
    /// the finished logits, the on-device argmax reduction
    /// over them (eight bytes), or every row's finished
    /// logits. When `capture_layers` is non-empty the chain
    /// encodes as one pass per layer range, with an encoder
    /// copy of stream A into the capture staging at each
    /// named layer's entry; the copies are not dispatches and
    /// the stats count none. When `defer_readback` is set (a
    /// non-final chunk of a multi-chunk `forward` or
    /// `forward_argmax`, see [`defers_readback`]) the chunk
    /// encodes and submits identically but skips its map and
    /// yields [`ChunkOutcome::Deferred`]: the tail's copy
    /// still lands in the plan's staging, unread. Deferral
    /// is honored only for the logits and argmax tails
    /// without captures; every other shape reads back as
    /// before.
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        tail: ChunkTail,
        capture_layers: &[usize],
        defer_readback: bool,
    ) -> Result<(ChunkOutcome, Vec<LayerInputCapture>)> {
        let ctx = self.backend.context();
        let rows = tokens.len();
        let start = self.position;
        let end = start + rows;
        let defer = defer_readback
            && matches!(tail, ChunkTail::Logits | ChunkTail::Argmax)
            && capture_layers.is_empty();

        // Grow the KV first: growth submits its own copy
        // command buffers (counted apart) and replaces layer
        // buffers, which the plan currency check below sees.
        let kv_width = self.cfg.k_width() as usize;
        let caps_before: Vec<usize> = (0..self.layers.len())
            .map(|i| self.kv.layer(i, "attention").map_or(0, |l| l.capacity))
            .collect();
        for i in 0..self.layers.len() {
            self.kv.ensure_layer(ctx, i, kv_width, end, "attention")?;
        }
        let grew = (0..self.layers.len())
            .any(|i| self.kv.layer(i, "attention").map_or(0, |l| l.capacity) != caps_before[i]);
        if grew {
            self.stats.aux_submissions += 1;
        }

        // A plan stays current while it binds the session's
        // current KV buffers; flash attention keeps no scores
        // scratch, so no coverage condition rides along (the
        // two-pass form rebuilt plans as the scores capacity
        // grew with position).
        let current = self
            .plans
            .get(&rows)
            .is_some_and(|p| p.is_current(&self.kv));
        if !current {
            let plan = ChunkPlan::build(
                self.backend,
                &self.cfg,
                &self.layers,
                &self.final_norm,
                &self.output,
                &self.embedding,
                self.embedding_dtype,
                &self.kv,
                rows,
                ring_capacity(&self.cfg, self.chunk_cap),
            )?;
            self.plans.insert(rows, plan);
        }

        let views: Vec<(usize, usize)> = self
            .cfg
            .layers
            .iter()
            .map(|kind| self.view_of(*kind, end))
            .collect();
        let plan = self
            .plans
            .get_mut(&rows)
            .ok_or_else(|| GlimmerError::StepFailed {
                step: "session",
                detail: format!("chunk plan for {rows} rows missing after build"),
            })?;
        plan.set_positions(ctx, start, &views);
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        ctx.queue
            .write_buffer(&plan.scratch.tokens, 0, &token_bytes);
        let hidden = self.cfg.hidden as usize;
        // Capture staging for this chunk only: one
        // [rows][hidden] slab per named layer, created when a
        // capturing forward asked for it (a plain forward
        // never allocates it).
        let capture_staging: Option<wgpu::Buffer> = if capture_layers.is_empty() {
            None
        } else {
            Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("session capture staging"),
                size: (capture_layers.len() * rows * hidden * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }))
        };
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident forward"),
            });
        if let Some(staging_buf) = &capture_staging {
            // Segmented chain: after the layers before a named
            // layer have run, stream A holds that layer's input
            // rows; copy them out, then resume the chain in a
            // fresh pass. The first segment also carries the
            // chain's opening (gather and embedding norm), so a
            // capture of layer 0 reads the post-norm stream.
            let mut from = 0usize;
            for (slot, &layer) in capture_layers.iter().enumerate() {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("resident forward chain"),
                        timestamp_writes: None,
                    });
                    if slot == 0 {
                        plan.encode_open(&mut pass);
                    }
                    plan.encode_layers(&mut pass, from..layer);
                }
                encoder.copy_buffer_to_buffer(
                    &plan.scratch.stream_a,
                    0,
                    staging_buf,
                    (slot * rows * hidden * 4) as u64,
                    (rows * hidden * 4) as u64,
                );
                from = layer;
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("resident forward chain"),
                    timestamp_writes: None,
                });
                plan.encode_layers(&mut pass, from..plan.layers.len());
            }
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident forward chain"),
                timestamp_writes: None,
            });
            plan.encode_chain(&mut pass);
        }
        // The last-row copy feeds the standalone final norm;
        // a folded close already emitted the head input. A
        // block-tail chunk does not need it: its final norm
        // reads stream A directly.
        if tail != ChunkTail::BlockLogits && plan.final_norm.is_some() {
            plan.copy_last_row(&mut encoder, &self.cfg);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident forward head"),
                timestamp_writes: None,
            });
            match tail {
                ChunkTail::BlockLogits => plan.encode_block_head(&mut pass),
                _ => {
                    plan.encode_head(&mut pass);
                    if tail == ChunkTail::Argmax {
                        plan.encode_argmax(&mut pass);
                    }
                }
            }
        }
        match tail {
            ChunkTail::Logits => plan.copy_logits(&mut encoder, &self.cfg),
            ChunkTail::Argmax => plan.copy_argmax(&mut encoder),
            ChunkTail::BlockLogits => plan.copy_block_logits(&mut encoder, &self.cfg),
        }
        let dispatches = match tail {
            ChunkTail::Logits => plan.dispatch_count,
            ChunkTail::Argmax => plan.dispatch_count + 2,
            ChunkTail::BlockLogits => {
                plan.dispatch_count
                    - 1
                    - u64::from(plan.final_norm.is_some())
                    - u64::from(plan.finish.is_some())
                    + plan.block_dispatch_count
            }
        };
        let staging = plan.scratch.staging.clone();
        let argmax_staging = plan.scratch.argmax_staging.clone();
        let block_staging = plan.scratch.block_staging.clone();
        ctx.queue.submit([encoder.finish()]);
        self.stats.submissions += 1;
        self.stats.chunks += 1;
        self.stats.dispatches += dispatches;
        let outcome = match tail {
            // Deferred: the submission stands, the tail's
            // copy is in staging, and no map drains the
            // device for contents nobody will read. The
            // forward's final chunk reads back for all of
            // them.
            ChunkTail::Logits if defer => ChunkOutcome::Deferred,
            ChunkTail::Argmax if defer => ChunkOutcome::Deferred,
            ChunkTail::Logits => {
                let logits = ctx
                    .map_staging(&staging, self.cfg.vocab_size as usize)
                    .map_err(|e| we(e, "lm_head"))?;
                self.stats.readbacks += 1;
                ChunkOutcome::Logits(logits)
            }
            ChunkTail::Argmax => {
                // The staging's two words are the winning
                // index (as u32 bits in the first word's place)
                // and the winning logit itself.
                let words = ctx
                    .map_staging(&argmax_staging, 2)
                    .map_err(|e| we(e, "lm_head"))?;
                self.stats.argmax_readbacks += 1;
                ChunkOutcome::Argmax(words[0].to_bits(), words[1])
            }
            ChunkTail::BlockLogits => {
                let logits = ctx
                    .map_staging(&block_staging, rows * self.cfg.vocab_size as usize)
                    .map_err(|e| we(e, "lm_head"))?;
                self.stats.readbacks += 1;
                ChunkOutcome::Block(logits)
            }
        };
        let captures = match &capture_staging {
            Some(staging_buf) => {
                let flat = ctx
                    .map_staging(staging_buf, capture_layers.len() * rows * hidden)
                    .map_err(|e| we(e, "capture"))?;
                capture_layers
                    .iter()
                    .enumerate()
                    .map(|(slot, &layer)| LayerInputCapture {
                        layer,
                        rows: flat[slot * rows * hidden..(slot + 1) * rows * hidden].to_vec(),
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        self.position = end;
        dbg_log!(
            "session forward: rows={rows} start={start} end={end} dispatches={dispatches} \
             submissions={}",
            self.stats.submissions
        );
        // The chunk's submission is complete and read back,
        // so its timestamp stamps are final: drain them into
        // the report before the next chunk starts filling
        // the window again. A no-op off the timing path.
        self.drain_diag();
        Ok((outcome, captures))
    }

    /// The run manifest a resident session stamps at the
    /// capture diag level: build identity from this crate,
    /// adapter and driver identity from the backend, the
    /// resolved configuration the backend and this session
    /// actually run with (resolved values, never raw env
    /// text), and the session's own shape. The model section
    /// is left empty here; the accumulator fills it from a
    /// noted or registered model file
    /// ([`DiagAccumulator::begin_manifest`]).
    fn capture_manifest(
        backend: &WgpuCompute,
        cfg: &GlimmerConfig,
        chunk_cap: usize,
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
                pair("k23_mmq", backend.k23_mmq().to_string()),
                pair("mmq_wide_min_rows", backend.wide_min_rows().to_string()),
                pair("k21f_head", backend.k21f_head().to_string()),
                pair("flash_staged", backend.flash_staged().to_string()),
                pair("mmq_splitk", backend.mmq_splitk().describe()),
                pair("kv_f16", backend.kv_f16().to_string()),
                pair("coopmat", backend.coopmat().to_string()),
                pair("coopmat_v2", backend.coopmat_v2().to_string()),
                pair("prefix_store", itak_kv::prefix_store_enabled().to_string()),
            ],
            model: None,
            session: vec![
                pair("kind", "resident".to_string()),
                pair("layers", cfg.layers.len().to_string()),
                pair("hidden", cfg.hidden.to_string()),
                pair("vocab", cfg.vocab_size.to_string()),
                pair("context_length", cfg.context_length.to_string()),
                pair("sliding_window", cfg.sliding_window.to_string()),
                pair("key_length", cfg.key_length.to_string()),
                pair("value_length", cfg.value_length.to_string()),
                pair(
                    "kv_ring_capacity",
                    ring_capacity(cfg, chunk_cap).to_string(),
                ),
                pair("chunk_rows_cap", chunk_cap.to_string()),
            ],
        }
    }

    /// Record a completed forward's logits with the capture
    /// accumulator. One branch off the capture level, like
    /// [`ResidentSession::drain_diag`], and the hash runs
    /// over the vector the forward already read back: capture
    /// adds no GPU work and no readback.
    fn capture_forward(&mut self, kind: &'static str, logits: &[f32]) {
        if let Some(acc) = &mut self.diag_acc {
            acc.record_forward(kind, logits);
        }
    }

    /// Record a device-argmax forward's winner with the
    /// capture accumulator (capture level only).
    fn capture_argmax(&mut self, winner: (u32, f32)) {
        if let Some(acc) = &mut self.diag_acc {
            acc.record_argmax(winner.0, winner.1);
        }
    }

    /// Fingerprint the model file at `path` into this
    /// session's capture manifest (its path, size, and
    /// content fingerprint under
    /// [`crate::timestamps::MODEL_FINGERPRINT_METHOD`]). A
    /// session is built from weights, and weights carry no
    /// path, so the driver that opened the file states it
    /// here (or registers it once per process through
    /// [`crate::register_model_file`]). With no accumulator
    /// (diag off) this is an `Ok(())` no-op.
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
    /// accumulator: the draft's proposed token ids
    /// (fingerprinted) and how many of them the target
    /// accepted. The speculative driver calls this once per
    /// completed round on the TARGET session; off the
    /// capture level it records nothing. Returns the record
    /// when one was made.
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

    /// Drain the diag timestamp recorder into the session's
    /// accumulator. Called after every chunk submission (and
    /// from [`ResidentSession::finish_diag_report`]); with no
    /// recorder this is one branch and nothing else, which is
    /// what keeps the off path's encode and submission stream
    /// byte-identical.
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

    /// Finish the diag report now: one last drain, then the
    /// tally line and the summary file (when
    /// `WGPU_COMPUTE_DIAG_OUT` named one). Idempotent; the
    /// session's drop calls it for callers that never do, so
    /// every timing run leaves its report behind.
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

impl Drop for ResidentSession<'_> {
    fn drop(&mut self) {
        // End of run: whatever the caller did not finish
        // explicitly, finish here. A no-op off the timing
        // path and after an explicit finish.
        self.finish_diag_report();
    }
}

/// What a forward chunk's head segment returns to the host:
/// the finished logits vector, the on-device argmax
/// reduction over it, or every row's finished logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkTail {
    /// Read back the finished logits (`forward`).
    Logits,
    /// Reduce the finished logits on the device and read
    /// back the winner (`forward_argmax`).
    Argmax,
    /// Read back every row's finished logits through the
    /// block head segment (`forward_block_capturing`).
    BlockLogits,
}

/// A forward chunk's result, per its [`ChunkTail`].
enum ChunkOutcome {
    /// The finished logits of the chunk's last token.
    Logits(Vec<f32>),
    /// The winning token id and its finished logit.
    Argmax(u32, f32),
    /// Every row's finished logits, row-major `[rows][vocab]`.
    Block(Vec<f32>),
    /// No outcome: a deferred chunk of a multi-chunk
    /// `forward` or `forward_argmax`, submitted without
    /// its readback. Its tail copy landed in the plan's
    /// staging unread; the call's final chunk produces
    /// the only outcome the caller sees.
    Deferred,
}
