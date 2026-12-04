use super::*;
use super::prefix::*;
use super::routing::*;

/// Counters a session accumulates over its life: the receipt
/// the resident path exists to produce. `submissions` counts
/// forward submissions only; KV growth copies (geometric,
/// amortized away over a run) count separately in
/// `aux_submissions` so the steady-state number is never
/// dressed up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionStats {
    /// Forward calls served.
    pub forwards: u64,
    /// Chunks those forwards split into (one submission each).
    pub chunks: u64,
    /// Queue submissions carrying a forward chain.
    pub submissions: u64,
    /// KV growth copy submissions outside the forward chains.
    pub aux_submissions: u64,
    /// Logits readbacks (one per `forward` call: a
    /// multi-chunk forward defers every chunk's readback
    /// but the last chunk's, whose single blocking map
    /// collects the only logits the call returns; the
    /// per-chunk logits copies still land in staging,
    /// unmapped).
    pub readbacks: u64,
    /// Argmax readbacks (one per `forward_argmax` call,
    /// under the same deferral as [`Self::readbacks`]):
    /// eight bytes each (the winning index and logit)
    /// instead of the logits vector's 808 KB at the real
    /// vocabulary.
    pub argmax_readbacks: u64,
    /// Compute dispatches recorded (across all chunks).
    pub dispatches: u64,
    /// Tokens forwarded.
    pub tokens: u64,
    /// Prefix snapshots installed from the prefix store
    /// (see [`ResidentSession::install_prefix_snapshot`]).
    pub prefix_restores: u64,
    /// Tokens those installs restored, in total: the prefill
    /// work the store saved this session.
    pub prefix_restored_tokens: u64,
    /// Prefix snapshots this session captured (see
    /// [`ResidentSession::capture_prefix_snapshot`]).
    pub prefix_captures: u64,
}

/// A projection matrix after the session's one-time upload:
/// the kernel weight handle of whichever family the tensor's
/// dtype belongs to. Selection mirrors the trait path's
/// `ensure_uploaded` exactly (Q4_K, Q6_K, Q5_K; everything
/// else refused by name), so the two paths accept and refuse
/// the same files.
#[derive(Debug)]
pub(crate) enum ProjWeights {
    /// Q4_K weights for K1.
    Q4K(K1Weights),
    /// Q6_K weights for K2.
    Q6K(K2Weights),
    /// Q5_K weights for K3.
    Q5K(K3Weights),
}

impl ProjWeights {
    /// Element count of the resident weight bytes, for logging.
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            ProjWeights::Q4K(w) => w.byte_len as usize,
            ProjWeights::Q6K(w) => w.byte_len as usize,
            ProjWeights::Q5K(w) => w.byte_len as usize,
        }
    }

    /// Total output rows this matrix produces per token.
    pub(crate) fn out_rows(&self) -> usize {
        match self {
            ProjWeights::Q4K(w) => w.out_rows,
            ProjWeights::Q6K(w) => w.out_rows,
            ProjWeights::Q5K(w) => w.out_rows,
        }
    }
}

/// One prepared projection dispatch in a forward plan: a
/// GEMV call on decode-shaped plans, or its matrix-matrix
/// counterpart on chunk plans past [`GEMM_MIN_ROWS`] when
/// the backend built the matrix pipelines: the MMQ pair
/// (a K12 quantize dispatch feeding a K13/K14 product
/// dispatch) when the device built the MMQ set, the GEMM
/// dispatch (K10/K11) behind it as the fallback. The forms
/// bind the same resident weight buffers and the same
/// `[rows][width]` activation layout, so the choice is
/// per-plan and invisible to the chain's step order.
///
/// An MMQ form whose activation is one stage of a layer's
/// `h` may carry NO quantize of its own (`quant: None`):
/// its quantize is the layer's shared one (see [`HShare`]),
/// prepared once over `h` into the dedicated scratch pair
/// and encoded by the layer plan ahead of every member
/// product. The product binds the same buffers either way,
/// so the bytes it reads are the per-call quantize's bytes,
/// bit for bit.
#[derive(Debug)]
pub(crate) enum ProjCall {
    /// K1 dispatch.
    Q4K(K1Call),
    /// K2 dispatch.
    Q6K(K2Call),
    /// K3 dispatch.
    Q5K(K3Call),
    /// K10 (Q4_K GEMM) dispatch.
    GemmQ4K(K10Call),
    /// K11 (Q6_K GEMM) dispatch.
    GemmQ6K(K11Call),
    /// K12 quantize + K13 (Q4_K MMQ) dispatches.
    MmqQ4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K13Call,
    },
    /// K12 quantize + K14 (Q6_K MMQ) dispatches.
    MmqQ6K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K14Call,
    },
    /// K12 quantize + K13 split-K (Q4_K MMQ) dispatches:
    /// the split product and its reduction are two
    /// dispatches inside the one call. Constructed only
    /// when the backend's split-K config selects a factor
    /// of 2 or more for the projection's shape; at shipped
    /// defaults (split-K off) this variant never appears
    /// in a plan.
    MmqSplitQ4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The split product + reduction dispatch pair.
        mmq: K13SplitCall,
    },
    /// K12 quantize + K14 split-K (Q6_K MMQ) dispatches.
    /// See [`ProjCall::MmqSplitQ4K`].
    MmqSplitQ6K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The split product + reduction dispatch pair.
        mmq: K14SplitCall,
    },
    /// K12 quantize + K15 (Q4_K wide-tile double-buffered
    /// MMQ) dispatches.
    MmqWideQ4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K15Call,
    },
    /// K12 quantize + K16 (Q6_K wide-tile double-buffered
    /// MMQ) dispatches.
    MmqWideQ6K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K16Call,
    },
    /// K12 quantize + K22 (Q4_K MMQ in the
    /// register-organization prototype form) dispatches.
    /// Constructed only when the backend's K22 switch is
    /// on; at shipped defaults this variant never appears
    /// in a plan.
    MmqK22Q4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K22Call,
    },
    /// K12 quantize + K23 (Q4_K MMQ in the
    /// staging-repack prototype form) dispatches.
    /// Constructed only when the backend's K23 switch is
    /// on and its K22 switch is off; at shipped defaults
    /// this variant never appears in a plan.
    MmqK23Q4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K23Call,
    },
    /// K12 quantize + K23 (Q4_K coopmat MMQ, the
    /// cooperative-matrix product) dispatches. Constructed
    /// only when the backend's coopmat switch is on, its
    /// v2 selector is off, and a bridged device supplied
    /// the pipeline; at shipped defaults the v2 form
    /// below serves the rung instead (the selector
    /// defaults on since the wave20 verdict flip), so
    /// this variant appears only behind the rollback or
    /// as the v2 form's fallback.
    MmqCoopmatQ4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K23CoopmatCall,
    },
    /// K12 quantize + K24 (Q4_K coopmat MMQ v2, the
    /// register-resident form of K23) dispatches.
    /// Constructed only when the backend's coopmat switch
    /// is on, its v2 selector is on, and a bridged device
    /// supplied the pipeline; at shipped defaults both
    /// switches are on (the wave20 verdict flip), so on a
    /// bridged device this variant is the rung's plan.
    MmqCoopmatV2Q4K {
        /// The activation quantize dispatch, or `None` when
        /// this projection reads its layer's shared `h`
        /// quantize instead (see the enum's docs).
        quant: Option<K12QuantCall>,
        /// The integer product dispatch.
        mmq: K24CoopmatCall,
    },
    /// K12 quantize + K18 (Q4_K small-batch) dispatches.
    SmallQ4K {
        /// The activation quantize dispatch.
        quant: K12QuantCall,
        /// The integer product dispatch.
        mmq: K18Call,
    },
    /// K12 quantize + K18 (Q6_K small-batch) dispatches.
    SmallQ6K {
        /// The activation quantize dispatch.
        quant: K12QuantCall,
        /// The integer product dispatch.
        mmq: K18Call,
    },
    /// K12 quantize + K18 (Q5_K small-batch) dispatches.
    SmallQ5K {
        /// The activation quantize dispatch.
        quant: K12QuantCall,
        /// The integer product dispatch.
        mmq: K18Call,
    },
    /// K19 (Q4_K register-streaming small-batch) dispatch:
    /// a single dispatch, no quantize in front of it (the
    /// kernel consumes the f32 rows directly, so its
    /// dispatch count is the GEMV's).
    MmvQ4K(K19Call),
    /// K21 (Q5_K register-streaming small-batch) dispatch:
    /// one dispatch, no quantize (the MMV form reads the
    /// f32 input directly, like the GEMV).
    MmvQ5K(K21Call),
    /// K21F (Q5_K register-streaming small-batch with the
    /// head's fused finish) dispatch: one dispatch, no
    /// quantize (the MMV form reads the f32 input
    /// directly, like the GEMV), carrying K3's finish
    /// (logit scale, tanh softcap) at its reduction's
    /// final store. Only the block head site prepares
    /// it; its dispatch count is the K3 fused head's.
    MmvQ5KFinish(K21FinishCall),
    /// K20 (Q6_K register-streaming small-batch) dispatch:
    /// a single dispatch, no quantize in front of it (the
    /// kernel consumes the f32 rows directly, so its
    /// dispatch count is the GEMV's).
    MmvQ6K(K20Call),
    /// K1 dispatches chunked at power-of-two row counts
    /// (the chunked GEMV form): one windowed GEMV call
    /// per chunk, in row order, covering the batch.
    ChunkedQ4K(Vec<K1Call>),
    /// K2 dispatches chunked at power-of-two row counts
    /// (the chunked GEMV form; see [`ProjCall::ChunkedQ4K`]).
    ChunkedQ6K(Vec<K2Call>),
    /// K3 dispatches chunked at power-of-two row counts
    /// (the chunked GEMV form; see [`ProjCall::ChunkedQ4K`]).
    ChunkedQ5K(Vec<K3Call>),
    /// K7 activation dispatch + the plain projection it
    /// feeds: the routed form of a fused-activation
    /// projection (the gated output projection, the
    /// SwiGLU-fused down projection). The K7 dispatch
    /// materializes the activation (K7's own math, the
    /// strided form over the fused forms' geometry) into
    /// packed scratch rows, and `proj` is a plain
    /// [`prepare_proj`] call over them, chosen by the
    /// same ladder every plain projection takes.
    /// Constructed only below [`GEMM_MIN_ROWS`], only
    /// when a rung below the matrix forms admits the
    /// batch, and only with a materialization buffer
    /// supplied; the fused forms serve every other case.
    /// At shipped defaults the MMV rung is open inside
    /// its measured cells, so this variant appears
    /// exactly where the band table admits the batch
    /// (the K18 and chunked rungs stay closed); with
    /// the MMV ceiling set to 1 every rung is closed
    /// and this variant never appears in a plan.
    ActProj {
        /// The K7 activation dispatch (gate or SwiGLU,
        /// strided form).
        act: K7Call,
        /// The projection over the materialized rows.
        proj: Box<ProjCall>,
    },
}

impl ProjCall {
    /// Record this dispatch into the open compute `pass`.
    pub(crate) fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        match self {
            ProjCall::Q4K(c) => c.encode_into(pass),
            ProjCall::Q6K(c) => c.encode_into(pass),
            ProjCall::Q5K(c) => c.encode_into(pass),
            ProjCall::GemmQ4K(c) => c.encode_into(pass),
            ProjCall::GemmQ6K(c) => c.encode_into(pass),
            ProjCall::MmqQ4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqQ6K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqSplitQ4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqSplitQ6K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqWideQ4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqWideQ6K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqK22Q4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqK23Q4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqCoopmatQ4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::MmqCoopmatV2Q4K { quant, mmq } => {
                if let Some(q) = quant {
                    q.encode_into(pass);
                }
                mmq.encode_into(pass);
            }
            ProjCall::SmallQ4K { quant, mmq } => {
                quant.encode_into(pass);
                mmq.encode_into(pass);
            }
            ProjCall::SmallQ6K { quant, mmq } => {
                quant.encode_into(pass);
                mmq.encode_into(pass);
            }
            ProjCall::SmallQ5K { quant, mmq } => {
                quant.encode_into(pass);
                mmq.encode_into(pass);
            }
            ProjCall::MmvQ4K(c) => c.encode_into(pass),
            ProjCall::MmvQ5K(c) => c.encode_into(pass),
            ProjCall::MmvQ5KFinish(c) => c.encode_into(pass),
            ProjCall::MmvQ6K(c) => c.encode_into(pass),
            ProjCall::ChunkedQ4K(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            ProjCall::ChunkedQ6K(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            ProjCall::ChunkedQ5K(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            ProjCall::ActProj { act, proj } => {
                act.encode_into(pass);
                proj.encode_into(pass);
            }
        }
    }

    /// Compute dispatches this projection records into the
    /// open pass: one for every form but the quantized
    /// forms, whose quantize is a dispatch of its own. An
    /// MMQ form riding its layer's shared quantize records
    /// one: the shared dispatch is counted once on the
    /// layer plan, not once per member. The K18 small
    /// forms always prepare their own quantize (they
    /// never ride the share), so they record two. A
    /// chunked GEMV form records one per chunk dispatch.
    pub(crate) fn dispatches(&self) -> u64 {
        match self {
            ProjCall::MmqQ4K { quant, .. }
            | ProjCall::MmqQ6K { quant, .. }
            | ProjCall::MmqWideQ4K { quant, .. }
            | ProjCall::MmqWideQ6K { quant, .. }
            | ProjCall::MmqK22Q4K { quant, .. }
            | ProjCall::MmqK23Q4K { quant, .. }
            | ProjCall::MmqCoopmatQ4K { quant, .. }
            | ProjCall::MmqCoopmatV2Q4K { quant, .. } => 1 + u64::from(quant.is_some()),
            // A split form records two dispatches of its
            // own (the split product and its reduction),
            // plus its quantize when it carries one.
            ProjCall::MmqSplitQ4K { quant, .. } | ProjCall::MmqSplitQ6K { quant, .. } => {
                2 + u64::from(quant.is_some())
            }
            ProjCall::SmallQ4K { .. } | ProjCall::SmallQ6K { .. } | ProjCall::SmallQ5K { .. } => 2,
            ProjCall::ChunkedQ4K(calls) => calls.len() as u64,
            ProjCall::ChunkedQ6K(calls) => calls.len() as u64,
            ProjCall::ChunkedQ5K(calls) => calls.len() as u64,
            ProjCall::ActProj { proj, .. } => 1 + proj.dispatches(),
            _ => 1,
        }
    }

    /// The product kernel of this form, under the diag
    /// timestamps system's name for it: the sweep
    /// harness's naming (see [`ProjBenchCall`]). A
    /// composed form (a K12 quantize feeding its product,
    /// a K7 activation feeding its projection) is named
    /// by its product kernel; the quantize or activation
    /// is part of the measured composition.
    pub(crate) fn product_kernel_name(&self) -> &'static str {
        match self {
            ProjCall::Q4K(_) => "k1_q4k_gemv",
            ProjCall::Q6K(_) => "k2_q6k_gemv",
            ProjCall::Q5K(_) => "k3_q5k_gemv",
            ProjCall::GemmQ4K(_) => "k10_q4k_gemm",
            ProjCall::GemmQ6K(_) => "k11_q6k_gemm",
            ProjCall::MmqQ4K { .. } => "k13_q4k_mmq",
            ProjCall::MmqQ6K { .. } => "k14_q6k_mmq",
            ProjCall::MmqSplitQ4K { .. } => "k13_q4k_mmq_split",
            ProjCall::MmqSplitQ6K { .. } => "k14_q6k_mmq_split",
            ProjCall::MmqK22Q4K { .. } => "k22_q4k_mmq",
            ProjCall::MmqK23Q4K { .. } => "k23_q4k_mmq",
            ProjCall::MmqCoopmatQ4K { .. } => "k23_q4k_coopmat",
            ProjCall::MmqCoopmatV2Q4K { .. } => "k24_q4k_coopmat",
            ProjCall::MmqWideQ4K { .. } => "k15_q4k_mmq_wide",
            ProjCall::MmqWideQ6K { .. } => "k16_q6k_mmq_wide",
            ProjCall::SmallQ4K { .. } => "k18_q4k_small",
            ProjCall::SmallQ6K { .. } => "k18_q6k_small",
            ProjCall::SmallQ5K { .. } => "k18_q5k_small",
            ProjCall::MmvQ4K(_) => "k19_q4k_mmv",
            ProjCall::MmvQ6K(_) => "k20_q6k_mmv",
            ProjCall::MmvQ5K(_) => "k21_q5k_mmv",
            ProjCall::MmvQ5KFinish(_) => "k21_q5k_mmv_finish",
            ProjCall::ChunkedQ4K(_) => "k1_q4k_gemv",
            ProjCall::ChunkedQ6K(_) => "k2_q6k_gemv",
            ProjCall::ChunkedQ5K(_) => "k3_q5k_gemv",
            ProjCall::ActProj { proj, .. } => proj.product_kernel_name(),
        }
    }

    /// Whether this form quantizes its activation to Q8
    /// before the product (the MMQ and small-batch forms):
    /// its output answers to the crate's 5% quantization
    /// band against the f32 GEMV form, not to the tight
    /// reassociation bound. A routed form answers for the
    /// product it wraps.
    pub(crate) fn activation_quantized(&self) -> bool {
        match self {
            ProjCall::ActProj { proj, .. } => proj.activation_quantized(),
            ProjCall::Q4K(_)
            | ProjCall::Q6K(_)
            | ProjCall::Q5K(_)
            | ProjCall::GemmQ4K(_)
            | ProjCall::GemmQ6K(_)
            | ProjCall::MmvQ4K(_)
            | ProjCall::MmvQ6K(_)
            | ProjCall::MmvQ5K(_)
            | ProjCall::MmvQ5KFinish(_)
            | ProjCall::ChunkedQ4K(_)
            | ProjCall::ChunkedQ6K(_)
            | ProjCall::ChunkedQ5K(_) => false,
            _ => true,
        }
    }
}

/// Upload one projection tensor for the session, once. The
/// refusal text matches the trait path's projection entry, so
/// a dtype with no GEMV family fails the same way on both
/// paths.
pub(crate) fn upload_proj(
    backend: &WgpuCompute,
    view: &TensorView,
    step: &'static str,
) -> Result<ProjWeights> {
    if view.shape.len() != 2 {
        return Err(GlimmerError::StepFailed {
            step,
            detail: format!(
                "tensor {} has shape {:?}; expected [in, out]",
                view.name, view.shape
            ),
        });
    }
    let (inn, out) = (view.shape[0] as usize, view.shape[1] as usize);
    let ctx = backend.context();
    match view.dtype {
        Dtype::Q4K => backend
            .k1()
            .upload(ctx, &view.name, &view.data, inn, out)
            .map(ProjWeights::Q4K)
            .map_err(|e| we(e, step)),
        Dtype::Q6K => backend
            .k2()
            .upload(ctx, &view.name, &view.data, inn, out)
            .map(ProjWeights::Q6K)
            .map_err(|e| we(e, step)),
        Dtype::Q5K => backend
            .k3()
            .upload(ctx, &view.name, &view.data, inn, out)
            .map(ProjWeights::Q5K)
            .map_err(|e| we(e, step)),
        other => Err(GlimmerError::StepFailed {
            step,
            detail: format!(
                "tensor {} has dtype {other:?}; the gemv kernels cover Q4_K, Q6_K, and Q5_K",
                view.name
            ),
        }),
    }
}

/// A projection matrix uploaded for the small-batch
/// sweep harness (`examples/mmv_sweep.rs`): the same
/// resident weight handle the session builds through
/// [`upload_proj`], from raw parts instead of a
/// [`TensorView`], so the harness can sweep synthetic
/// tensors at real model shapes. Prepares go through
/// [`prepare_proj`] itself, the session's own routing
/// ladder, so the variant a sweep measures is the
/// variant the session would dispatch under the same
/// environment: the two can never drift onto different
/// kernels.
pub struct ProjBench {
    pub(crate) weights: ProjWeights,
    pub(crate) in_features: usize,
    pub(crate) out_features: usize,
}

impl ProjBench {
    /// Upload one synthetic projection tensor. The
    /// dtype acceptance and refusal text mirror
    /// [`upload_proj`] exactly: Q4_K, Q6_K, and Q5_K
    /// upload; everything else is refused by name.
    pub fn upload(
        backend: &WgpuCompute,
        name: &str,
        dtype: Dtype,
        raw: &[u8],
        in_features: usize,
        out_features: usize,
    ) -> Result<ProjBench> {
        let step = "proj_bench";
        let ctx = backend.context();
        let weights = match dtype {
            Dtype::Q4K => backend
                .k1()
                .upload(ctx, name, raw, in_features, out_features)
                .map(ProjWeights::Q4K)
                .map_err(|e| we(e, step))?,
            Dtype::Q6K => backend
                .k2()
                .upload(ctx, name, raw, in_features, out_features)
                .map(ProjWeights::Q6K)
                .map_err(|e| we(e, step))?,
            Dtype::Q5K => backend
                .k3()
                .upload(ctx, name, raw, in_features, out_features)
                .map(ProjWeights::Q5K)
                .map_err(|e| we(e, step))?,
            other => {
                return Err(GlimmerError::StepFailed {
                    step,
                    detail: format!(
                        "tensor {name} has dtype {other:?}; the gemv kernels cover Q4_K, Q6_K, and Q5_K"
                    ),
                });
            }
        };
        Ok(ProjBench {
            weights,
            in_features,
            out_features,
        })
    }

    /// Resident weight bytes of the uploaded tensor:
    /// the stream the timed dispatch reads.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.weights.byte_len()
    }

    /// Input width of the projection.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output width of the projection.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Prepare one projection dispatch at `batch` rows
    /// through the session's routing ladder
    /// ([`prepare_proj`], no shared `h` quantize: the
    /// bench measures one projection at a time, so each
    /// quantized form prepares its own quantize exactly
    /// as it does for a non-`h` projection in a forward).
    pub fn prepare(
        &self,
        backend: &WgpuCompute,
        input: &wgpu::Buffer,
        q8_qs: &wgpu::Buffer,
        q8_ds: &wgpu::Buffer,
        output: &wgpu::Buffer,
        batch: usize,
    ) -> Result<ProjBenchCall> {
        prepare_proj(
            backend,
            &self.weights,
            input,
            q8_qs,
            q8_ds,
            output,
            batch,
            "proj_bench",
            None,
        )
        .map(|call| ProjBenchCall { call })
    }
}

/// One prepared projection dispatch for the sweep
/// harness: the session's own [`ProjCall`], wrapped so
/// the harness can encode it, name the kernel form the
/// routing chose, and classify its numerics (a form
/// that quantizes its activation answers to the wider
/// quantization band, not to reassociation noise).
pub struct ProjBenchCall {
    pub(crate) call: ProjCall,
}

impl ProjBenchCall {
    /// Record this dispatch into the open compute pass.
    pub fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.call.encode_into(pass);
    }

    /// Compute dispatches this projection records: the
    /// session's own accounting (see
    /// [`ProjCall::dispatches`]).
    #[must_use]
    pub fn dispatches(&self) -> u64 {
        self.call.dispatches()
    }

    /// The product kernel the routing chose, under the
    /// diag timestamps system's name for it. A composed
    /// form (a K12 quantize feeding its product) is
    /// named by its product kernel; the quantize is
    /// part of the measured composition.
    #[must_use]
    pub fn kernel_name(&self) -> &'static str {
        self.call.product_kernel_name()
    }

    /// Whether this form quantizes its activation to
    /// Q8 before the product (the MMQ and small-batch
    /// forms): its output answers to the crate's 5%
    /// quantization band against the f32 GEMV form, not
    /// to the tight reassociation bound.
    #[must_use]
    pub fn quantized(&self) -> bool {
        self.call.activation_quantized()
    }
}
