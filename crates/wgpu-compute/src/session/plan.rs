use super::*;
use super::prefix::*;
use super::proj::*;
use super::routing::*;

/// One layer's resident weights: projection handles plus the
/// six norm vectors as f32 buffers. Projections the plan can
/// batch or pair (the Q/K/V set, the FFN gate/up pair) upload
/// concatenated when their dtypes allow it, and the individual
/// handles beside a batch stay `None`: a layer's weights live
/// on the device exactly once, in whichever form its plan
/// dispatches.
#[derive(Debug)]
pub(crate) struct ResidentLayer {
    /// Sliding or global, from the config pattern.
    pub(crate) kind: LayerKind,
    /// Attention norm vector, `[hidden]`.
    pub(crate) attn_norm: wgpu::Buffer,
    /// Query norm vector, `[head_dim]`.
    pub(crate) attn_q_norm: wgpu::Buffer,
    /// Key norm vector, `[head_dim]`.
    pub(crate) attn_k_norm: wgpu::Buffer,
    /// Post-attention norm vector, `[hidden]`.
    pub(crate) post_attention_norm: wgpu::Buffer,
    /// Feed-forward norm vector, `[hidden]`.
    pub(crate) ffn_norm: wgpu::Buffer,
    /// Post-feed-forward norm vector, `[hidden]`.
    pub(crate) post_ffw_norm: wgpu::Buffer,
    /// The concatenated attention weights: Q, K, V (plus the
    /// gate segment when [`ResidentLayer::batch_gate`]
    /// holds), or, when V is another family, the partial
    /// batch Q, K, gate (see [`ResidentLayer::batch_has_v`]).
    pub(crate) attn_batch: Option<ProjWeights>,
    /// Whether the batch carries the value projection. When
    /// it does not, V keeps its own projection and buffer,
    /// and the gate rides as the batch's third segment.
    pub(crate) batch_has_v: bool,
    /// Whether the batch carries the attention gate as its
    /// last segment (only when the output projection is Q4_K
    /// and so can consume the gate fused; see the plan
    /// builder).
    pub(crate) batch_gate: bool,
    /// Query projection (absent when batched).
    pub(crate) attn_q: Option<ProjWeights>,
    /// Key projection (absent when batched).
    pub(crate) attn_k: Option<ProjWeights>,
    /// Value projection (absent when batched).
    pub(crate) attn_v: Option<ProjWeights>,
    /// Attention gate projection (absent when it rides the
    /// batch as the fourth segment).
    pub(crate) attn_gate: Option<ProjWeights>,
    /// Attention output projection.
    pub(crate) attn_output: ProjWeights,
    /// The concatenated FFN gate+up weights, present when
    /// both are Q4_K and the down projection can consume the
    /// pair with the SwiGLU activation fused (a Q4_K or Q6_K
    /// down; see the plan builder).
    pub(crate) ffn_pair: Option<ProjWeights>,
    /// FFN gate projection (absent when paired).
    pub(crate) ffn_gate: Option<ProjWeights>,
    /// FFN up projection (absent when paired).
    pub(crate) ffn_up: Option<ProjWeights>,
    /// FFN down projection.
    pub(crate) ffn_down: ProjWeights,
}

impl ResidentLayer {
    /// Upload one layer's weights for the session.
    pub(crate) fn upload(backend: &WgpuCompute, w: &LayerWeights, kind: LayerKind) -> Result<Self> {
        let mat = |v: &TensorView| v.shape.len() == 2;
        // The attention batch: Q, K, V concatenated when all
        // three are Q4_K, with the gate riding as a fourth
        // segment when it and the output projection are also
        // Q4_K (the output projection then consumes the gate
        // fused and the separate gate projection disappears).
        // When V is another family (a Q6_K V on half the real
        // model's layers) but Q, K, the gate, and the output
        // projection are Q4_K, the partial batch Q, K, gate
        // still forms and V keeps its own projection: the
        // three fused projections share one activation and sit
        // adjacent in the step order either way.
        let qk_q4k = [&w.attn_q, &w.attn_k]
            .iter()
            .all(|v| v.dtype == Dtype::Q4K && mat(v));
        let v_q4k = w.attn_v.dtype == Dtype::Q4K && mat(&w.attn_v);
        let gate_fusable = w.attn_gate.dtype == Dtype::Q4K
            && mat(&w.attn_gate)
            && w.attn_output.dtype == Dtype::Q4K
            && mat(&w.attn_output);
        let (attn_batch, batch_has_v, batch_gate) = if qk_q4k && v_q4k {
            let mut views = vec![&w.attn_q, &w.attn_k, &w.attn_v];
            if gate_fusable {
                views.push(&w.attn_gate);
            }
            (
                Some(upload_batch(backend, &views, "proj")?),
                true,
                gate_fusable,
            )
        } else if qk_q4k && gate_fusable {
            (
                Some(upload_batch(
                    backend,
                    &[&w.attn_q, &w.attn_k, &w.attn_gate],
                    "proj",
                )?),
                false,
                true,
            )
        } else {
            (None, false, false)
        };
        let batched = attn_batch.is_some();
        // The FFN pair: gate and up concatenated when both
        // are Q4_K and the down projection's family carries
        // the fused SwiGLU form (K1 or K2); any other down
        // keeps the separate projections and the K7 stage.
        let down_fuses = matches!(w.ffn_down.dtype, Dtype::Q4K | Dtype::Q6K) && mat(&w.ffn_down);
        let ffn_pair = if down_fuses
            && w.ffn_gate.dtype == Dtype::Q4K
            && mat(&w.ffn_gate)
            && w.ffn_up.dtype == Dtype::Q4K
            && mat(&w.ffn_up)
        {
            Some(upload_batch(
                backend,
                &[&w.ffn_gate, &w.ffn_up],
                "swiglu_ffn",
            )?)
        } else {
            None
        };
        let paired = ffn_pair.is_some();
        Ok(ResidentLayer {
            kind,
            attn_norm: upload_norm(backend, &w.attn_norm, "rms_norm")?,
            attn_q_norm: upload_norm(backend, &w.attn_q_norm, "rms_norm")?,
            attn_k_norm: upload_norm(backend, &w.attn_k_norm, "rms_norm")?,
            post_attention_norm: upload_norm(backend, &w.post_attention_norm, "rms_norm")?,
            ffn_norm: upload_norm(backend, &w.ffn_norm, "rms_norm")?,
            post_ffw_norm: upload_norm(backend, &w.post_ffw_norm, "rms_norm")?,
            attn_batch,
            batch_has_v,
            batch_gate,
            attn_q: if batched {
                None
            } else {
                Some(upload_proj(backend, &w.attn_q, "proj")?)
            },
            attn_k: if batched {
                None
            } else {
                Some(upload_proj(backend, &w.attn_k, "proj")?)
            },
            attn_v: if batch_has_v {
                None
            } else {
                Some(upload_proj(backend, &w.attn_v, "proj")?)
            },
            attn_gate: if batch_gate {
                None
            } else {
                Some(upload_proj(backend, &w.attn_gate, "proj")?)
            },
            attn_output: upload_proj(backend, &w.attn_output, "proj")?,
            ffn_pair,
            ffn_gate: if paired {
                None
            } else {
                Some(upload_proj(backend, &w.ffn_gate, "swiglu_ffn")?)
            },
            ffn_up: if paired {
                None
            } else {
                Some(upload_proj(backend, &w.ffn_up, "swiglu_ffn")?)
            },
            ffn_down: upload_proj(backend, &w.ffn_down, "swiglu_ffn")?,
        })
    }

    /// Resident weight bytes across the layer, for the build
    /// log line.
    pub(crate) fn weight_bytes(&self) -> usize {
        let opt = |w: &Option<ProjWeights>| w.as_ref().map_or(0, |p| p.byte_len());
        opt(&self.attn_batch)
            + opt(&self.attn_q)
            + opt(&self.attn_k)
            + opt(&self.attn_v)
            + opt(&self.attn_gate)
            + self.attn_output.byte_len()
            + opt(&self.ffn_pair)
            + opt(&self.ffn_gate)
            + opt(&self.ffn_up)
            + self.ffn_down.byte_len()
    }
}

/// Activation scratch for one chunk geometry. Stream buffers
/// A and B ping-pong: the embedding gather lands in B, the
/// weightless norm writes A, each layer's post-attention fused
/// norm reads A and writes B, its post-FFN fused norm reads B
/// and writes A, so every layer enters with the residual in A
/// and leaves it in A.
#[derive(Debug)]
pub(crate) struct Scratch {
    /// Token id buffer, `[rows]` u32, rewritten per chunk.
    pub(crate) tokens: wgpu::Buffer,
    /// Residual stream A, `[rows][hidden]`.
    pub(crate) stream_a: wgpu::Buffer,
    /// Residual stream B, `[rows][hidden]`.
    pub(crate) stream_b: wgpu::Buffer,
    /// Normed hidden rows, `[rows][hidden]`.
    pub(crate) h: wgpu::Buffer,
    /// Post-norm branch rows, `[rows][hidden]`.
    pub(crate) branch: wgpu::Buffer,
    /// Batched QKV projection rows, `[rows][batch width]`:
    /// the concatenated projection's output, laid out per
    /// layer as Q, K, V (and the gate) segments. Sized for the
    /// widest batch among the layers; a layer whose batch is
    /// narrower simply packs its rows tighter at the front.
    pub(crate) qkv: wgpu::Buffer,
    /// Paired FFN gate+up rows, `[rows][2 * ffn]`: the paired
    /// projection's output, gate segment first.
    pub(crate) ffn_pair: wgpu::Buffer,
    /// Query rows as projected, `[rows][q_width]`.
    pub(crate) q: wgpu::Buffer,
    /// Query rows after the Q norm (and, on sliding layers,
    /// the rotation), `[rows][q_width]`: the fused preparation
    /// (K9) writes here from the raw projection rows (a buffer
    /// may not be bound read-only and read-write in one
    /// dispatch, so no step in this design aliases its input),
    /// and the flash attention reads it. Keys need no such buffer:
    /// K9 writes the prepared keys straight into the KV store.
    pub(crate) q_normed: wgpu::Buffer,
    /// Key rows as projected, `[rows][kv_width]`.
    pub(crate) k: wgpu::Buffer,
    /// Value rows, `[rows][kv_width]`.
    pub(crate) v: wgpu::Buffer,
    /// Attention output rows from the reduce, `[rows][q_width]`.
    pub(crate) attn: wgpu::Buffer,
    /// Attention rows after the gate multiply, `[rows][q_width]`.
    pub(crate) attn_gated: wgpu::Buffer,
    /// Attention gate rows, `[rows][q_width]`.
    pub(crate) gate: wgpu::Buffer,
    /// FFN gate rows, `[rows][ffn]`.
    pub(crate) ffn_gate: wgpu::Buffer,
    /// FFN up rows, `[rows][ffn]`.
    pub(crate) ffn_up: wgpu::Buffer,
    /// FFN activated rows, `[rows][ffn]`.
    pub(crate) ffn_act: wgpu::Buffer,
    /// K12's quantized activations for the chain's
    /// single-consumer quantizes: the packed int8 words,
    /// `[rows][blocks][8]` u32, blocks counted at the widest
    /// projection input a plan quantizes (hidden, attention,
    /// or FFN width). One buffer serves them all: dispatches
    /// inside a pass are totally ordered, each quantize
    /// immediately precedes its product, and no two of these
    /// quantized forms are ever live at once. The layers'
    /// shared `h` quantizes do NOT land here; they have the
    /// dedicated pair below, because their bytes must stay
    /// live across a whole stage while this pair's forms
    /// come and go.
    pub(crate) q8_qs: wgpu::Buffer,
    /// K12's quantized activation scales: one `vec4<f32>`
    /// per block, beside [`Scratch::q8_qs`].
    pub(crate) q8_ds: wgpu::Buffer,
    /// The layers' shared `h` quantizes land here: the
    /// packed int8 words of one stage's quantize of `h`,
    /// bound by every member product of that stage (see
    /// [`HShare`]). Sized exactly like the general pair: a
    /// stage quantizes `h` at the hidden width, which the
    /// general pair's block count already covers. The two
    /// stages of a layer reuse this pair in turn; see
    /// [`HShare`] for why that is safe.
    pub(crate) q8h_qs: wgpu::Buffer,
    /// The shared quantize's scales, beside
    /// [`Scratch::q8h_qs`].
    pub(crate) q8h_ds: wgpu::Buffer,
    /// The last row of stream A, copied out for the head,
    /// `[hidden]`.
    pub(crate) last_row: wgpu::Buffer,
    /// The normed last row, `[hidden]`.
    pub(crate) head_in: wgpu::Buffer,
    /// Finished logits, `[vocab]`.
    pub(crate) logits: wgpu::Buffer,
    /// Logits readback staging, `[vocab]`, `COPY_DST | MAP_READ`.
    pub(crate) staging: wgpu::Buffer,
    /// Argmax reduction partials, `[ARGMAX_GROUPS][2]` u32
    /// (value bits, index) pairs.
    pub(crate) argmax_partials: wgpu::Buffer,
    /// Argmax reduction result, `[2]` u32 (winning index,
    /// winning logit's bits).
    pub(crate) argmax_result: wgpu::Buffer,
    /// Argmax readback staging, `[2]` u32, `COPY_DST |
    /// MAP_READ`: the eight bytes an argmax-tail chunk returns
    /// instead of the logits vector.
    pub(crate) argmax_staging: wgpu::Buffer,
    /// The final-normed hidden rows for the block tail,
    /// `[rows][hidden]`: the standalone final norm over every
    /// row of stream A, where the standard head consumes only
    /// the last row (through `head_in`).
    pub(crate) block_head_in: wgpu::Buffer,
    /// Finished logits for every row, `[rows][vocab]`: the
    /// block tail's output, read back by verify rounds.
    pub(crate) block_logits: wgpu::Buffer,
    /// Block logits readback staging, `[rows][vocab]`,
    /// `COPY_DST | MAP_READ`.
    pub(crate) block_staging: wgpu::Buffer,
}

impl Scratch {
    /// Allocate the scratch for `rows` chunk rows. There is
    /// deliberately no attention scores buffer: flash
    /// attention never materializes scores, so no scratch
    /// here grows with the stored position count.
    /// `qkv_width` is the widest batched-QKV row among the
    /// layers (0 when no layer batches; the buffer then takes
    /// a token element and is never bound).
    pub(crate) fn new(ctx: &GpuContext, cfg: &GlimmerConfig, rows: usize, qkv_width: usize) -> Self {
        let act = |label: &str, elems: usize| ctx.scratch_buffer(label, (elems * 4) as u64);
        let hidden = cfg.hidden as usize;
        let q_width = cfg.q_width() as usize;
        let kv_width = cfg.k_width() as usize;
        let ffn = cfg.ffn_hidden as usize;
        let vocab = cfg.vocab_size as usize;
        // Q8_1 blocks at the widest width any projection in
        // the chain quantizes (see the field docs).
        let q8_blocks = hidden.max(q_width).max(ffn).div_ceil(32);
        Scratch {
            tokens: ctx.scratch_buffer("session tokens", (rows * 4) as u64),
            stream_a: act("session stream a", rows * hidden),
            stream_b: act("session stream b", rows * hidden),
            h: act("session h", rows * hidden),
            branch: act("session branch", rows * hidden),
            qkv: act("session qkv", rows * qkv_width.max(1)),
            ffn_pair: act("session ffn pair", rows * 2 * ffn),
            q: act("session q", rows * q_width),
            q_normed: act("session q normed", rows * q_width),
            k: act("session k", rows * kv_width),
            v: act("session v", rows * kv_width),
            attn: act("session attn", rows * q_width),
            attn_gated: act("session attn gated", rows * q_width),
            gate: act("session gate", rows * q_width),
            ffn_gate: act("session ffn gate", rows * ffn),
            ffn_up: act("session ffn up", rows * ffn),
            ffn_act: act("session ffn act", rows * ffn),
            q8_qs: act("session q8 qs", rows * q8_blocks * 8),
            q8_ds: act("session q8 ds", rows * q8_blocks * 4),
            q8h_qs: act("session q8h qs", rows * q8_blocks * 8),
            q8h_ds: act("session q8h ds", rows * q8_blocks * 4),
            last_row: act("session last row", hidden),
            head_in: act("session head in", hidden),
            logits: act("session logits", vocab),
            staging: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("session logits staging"),
                size: (vocab * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            argmax_partials: act("session argmax partials", ARGMAX_GROUPS * 2),
            argmax_result: act("session argmax result", 2),
            argmax_staging: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("session argmax staging"),
                size: 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            block_head_in: act("session block head in", rows * hidden),
            block_logits: act("session block logits", rows * vocab),
            block_staging: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("session block logits staging"),
                size: (rows * vocab * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }
}

/// One layer's prepared dispatches within a chunk plan, in
/// forward order. The position-dependent calls (prep, flash)
/// are refreshed per chunk through their setters
/// before encoding; everything else is fixed at plan build.
#[derive(Debug)]
pub(crate) struct LayerPlan {
    /// `rms_norm(h = norm(stream_a, attn_norm))` (absent for
    /// layers past the first on chained plans: the previous
    /// layer's boundary chain already produced this layer's
    /// `h`).
    pub(crate) attn_norm: Option<K4Call>,
    /// The attention stage's shared K12 quantize of `h`
    /// (absent when no attention-stage projection took an
    /// MMQ form: decode plans and GEMM-served plans
    /// quantize nothing). Encoded right after the attention
    /// norm, ahead of every member product; the gate
    /// projection, encoded in the post-attention half, is
    /// its last reader.
    pub(crate) quant_attn: Option<K12QuantCall>,
    /// The FFN stage's shared K12 quantize of `h` (absent
    /// on the same terms as [`LayerPlan::quant_attn`]).
    /// Encoded after the post-attention chain produces the
    /// FFN stage's `h`, ahead of the gate and up products.
    pub(crate) quant_ffn: Option<K12QuantCall>,
    /// Q projection (or the whole batched QKV projection,
    /// when the layer batches), h to q (or to the qkv rows).
    pub(crate) proj_q: ProjCall,
    /// K projection (absent when batched).
    pub(crate) proj_k: Option<ProjCall>,
    /// V projection (absent when batched).
    pub(crate) proj_v: Option<ProjCall>,
    /// The fused attention preparation (K9): the Q and K
    /// norms, the sliding layers' RoPE, and the KV append in
    /// one dispatch.
    pub(crate) prep: K9PrepCall,
    /// The fused flash attention over the resident KV: the
    /// only attention form a session plan runs, at every row
    /// count (decode rows and prefill chunks alike). The
    /// two-pass scores + reduce form stays with the trait
    /// path, which steps one row at a time through the K6
    /// one-shot entry points.
    pub(crate) flash: K6FlashCall,
    /// Gate projection, h to gate (absent when the gate rides
    /// the QKV batch; present beside a fused output projection
    /// when the gate uploads separately).
    pub(crate) proj_gate: Option<ProjCall>,
    /// Gated multiply, q-attention rows by gate rows (absent
    /// when the output projection consumes the gate fused).
    pub(crate) gate_mul: Option<K7Call>,
    /// Output projection, attention rows to branch (with the
    /// gate activation fused in when `gate_mul` is absent).
    pub(crate) proj_o: ProjCall,
    /// Fused post-attention norm and residual add:
    /// stream_b = norm(branch) + stream_a (unchained plans
    /// only; chained plans fold it into `post_chain`).
    pub(crate) post_attn: Option<K4Call>,
    /// The two-stage chain: post-attention norm + residual
    /// and the FFN norm in one dispatch (chained plans only).
    pub(crate) post_chain: Option<K4Call>,
    /// `rms_norm(h = norm(stream_b, ffn_norm))` (unchained
    /// plans only).
    pub(crate) ffn_norm: Option<K4Call>,
    /// FFN gate projection (or the paired gate+up projection,
    /// when the layer pairs), h to the gate rows (or the pair
    /// rows).
    pub(crate) proj_fg: ProjCall,
    /// FFN up projection (absent when paired).
    pub(crate) proj_fu: Option<ProjCall>,
    /// SwiGLU activation, gate and up to act (absent when the
    /// down projection consumes the pair with the activation
    /// fused).
    pub(crate) swiglu: Option<K7Call>,
    /// FFN down projection, activated rows to branch.
    pub(crate) proj_fd: ProjCall,
    /// The boundary chain: post-FFN norm + residual and the
    /// NEXT layer's attention norm in one dispatch (chained
    /// plans, every layer but the last).
    pub(crate) boundary: Option<K4Call>,
    /// The close: post-FFN norm + residual with the head's
    /// final norm folded in, emitting the head input from
    /// the last row (chained plans, the last layer only).
    pub(crate) close: Option<K4Call>,
    /// Fused post-FFN norm and residual add:
    /// stream_a = norm(branch) + stream_b (unchained plans,
    /// and the last layer of chained plans).
    pub(crate) post_ffw: Option<K4Call>,
    /// Compute dispatches this layer records, counted at
    /// build from the fusions its weights qualified for.
    pub(crate) dispatch_count: u64,
}

impl LayerPlan {
    /// Refresh the position-dependent uniforms for a chunk
    /// whose KV view holds `stored` entries starting at
    /// absolute position `first_pos`, with queries at absolute
    /// position `start` onward.
    pub(crate) fn set_geometry(&mut self, ctx: &GpuContext, stored: usize, first_pos: usize, start: usize) {
        self.prep.set_start_position(ctx, start);
        self.flash.set_geometry(ctx, stored, first_pos, start);
    }

    /// Record the pre-attention dispatches: the attention
    /// norm and the Q/K/V projections (one batched dispatch
    /// when the layer batches). The fused preparation opens
    /// [`LayerPlan::encode_attention`].
    pub(crate) fn encode_pre_attention(&self, pass: &mut wgpu::ComputePass<'_>) {
        if let Some(n) = &self.attn_norm {
            n.encode_into(pass);
        }
        if let Some(q) = &self.quant_attn {
            q.encode_into(pass);
        }
        self.proj_q.encode_into(pass);
        if let Some(k) = &self.proj_k {
            k.encode_into(pass);
        }
        if let Some(v) = &self.proj_v {
            v.encode_into(pass);
        }
    }

    /// Record the attention dispatches proper: the fused
    /// preparation (norms, rotation, append), then the fused
    /// flash attention, the plan's one attention dispatch at
    /// every row count.
    pub(crate) fn encode_attention(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.prep.encode_into(pass);
        self.flash.encode_into(pass);
    }

    /// Record the post-attention dispatches: the gate
    /// projection and multiply (each absent when the output
    /// projection fuses the gate), the output projection, the
    /// fused post-attention norm, and the whole FFN half
    /// closing with the fused post-FFN norm.
    pub(crate) fn encode_post_attention(&self, pass: &mut wgpu::ComputePass<'_>) {
        if let Some(g) = &self.proj_gate {
            g.encode_into(pass);
        }
        if let Some(m) = &self.gate_mul {
            m.encode_into(pass);
        }
        self.proj_o.encode_into(pass);
        if let Some(p) = &self.post_attn {
            p.encode_into(pass);
        }
        if let Some(c) = &self.post_chain {
            c.encode_into(pass);
        }
        if let Some(n) = &self.ffn_norm {
            n.encode_into(pass);
        }
        if let Some(q) = &self.quant_ffn {
            q.encode_into(pass);
        }
        self.proj_fg.encode_into(pass);
        if let Some(u) = &self.proj_fu {
            u.encode_into(pass);
        }
        if let Some(s) = &self.swiglu {
            s.encode_into(pass);
        }
        self.proj_fd.encode_into(pass);
        if let Some(b) = &self.boundary {
            b.encode_into(pass);
        }
        if let Some(c) = &self.close {
            c.encode_into(pass);
        }
        if let Some(p) = &self.post_ffw {
            p.encode_into(pass);
        }
    }

    /// Compute dispatches this layer contributes, counted at
    /// build time from the fusions its weights qualified for
    /// (see the plan builder's accounting).
    pub(crate) fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }
}

/// A cached forward plan for one chunk geometry: the scratch
/// plus every prepared dispatch of the chain. Plans bind the
/// session's weight buffers, its scratch, and the KV buffers
/// as they stood at build time; a KV growth replaces a layer's
/// buffers, which invalidates the plan (the session compares
/// capacities and rebuilds).
#[derive(Debug)]
pub(crate) struct ChunkPlan {
    /// Chunk row count this plan serves.
    pub(crate) rows: usize,
    /// KV capacities per layer at build time.
    pub(crate) kv_caps: Vec<usize>,
    /// The chunk's activation scratch.
    pub(crate) scratch: Scratch,
    /// Embedding gather over the device token buffer (the
    /// fused gather+norm form when the hidden width fits
    /// its register residency, writing stream A directly).
    pub(crate) gather: K8GatherRowsCall,
    /// Weightless embedding norm, stream B to stream A
    /// (absent when the gather is the fused gather+norm).
    pub(crate) embed_norm: Option<K4Call>,
    /// Per-layer dispatch plans, in layer order.
    pub(crate) layers: Vec<LayerPlan>,
    /// Final norm over the copied-out last row (absent on
    /// chained plans: the last layer's close folds it in
    /// and emits the head input directly).
    pub(crate) final_norm: Option<K4Call>,
    /// Head projection, head input to logits.
    pub(crate) head: ProjCall,
    /// Head finishing over the logits, in place (absent when
    /// the head is Q5_K: the finishing map is fused into the
    /// head kernel's final store instead).
    pub(crate) finish: Option<K8FinishCall>,
    /// The on-device argmax reduction over the finished
    /// logits (an argmax-tail chunk appends its two
    /// dispatches to the head segment and reads back eight
    /// bytes instead of the logits vector).
    pub(crate) argmax: K8ArgmaxCall,
    /// Block tail, first dispatch: the final norm over every
    /// row of stream A into the block head input. The chain
    /// leaves every row's final residual in stream A (the last
    /// layer's close writes it for all rows even though it
    /// emits the standard head input for the last row only),
    /// so this reproduces the head input per row.
    pub(crate) block_final_norm: K4Call,
    /// Block tail head projection, block head input to block
    /// logits, at the chunk's full batch.
    pub(crate) block_head: ProjCall,
    /// Block tail finishing over the block logits, in place
    /// (absent when the head is Q5_K, exactly as the standard
    /// head's `finish`).
    pub(crate) block_finish: Option<K8FinishCall>,
    /// Compute dispatches one block-tail chunk records in its
    /// head segment (the block final norm, the head, and the
    /// finishing when separate).
    pub(crate) block_dispatch_count: u64,
    /// Compute dispatches one chunk of this plan records.
    pub(crate) dispatch_count: u64,
}

/// Which fusions a layer's weights qualified for: the
/// shape half of the layer's dispatch accounting, kept
/// apart from the prepared calls so the accounting is a
/// pure function the unit tests can pin without a device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerFusionShape {
    /// The QKV batch formed (the full Q, K, V batch or
    /// the partial Q, K, gate batch).
    pub(crate) batched: bool,
    /// The batch carries both V and the gate (a full
    /// batch with the gate riding): the separate gate
    /// projection disappears as well.
    pub(crate) full_batch_gate: bool,
    /// The output projection consumes the gate fused, so
    /// the K7 gate multiply disappears.
    pub(crate) gate_fused: bool,
    /// The FFN gate+up pair formed: the up projection and
    /// the K7 SwiGLU disappear.
    pub(crate) ffn_paired: bool,
    /// The norm chains run (the hidden width fits their
    /// register residency).
    pub(crate) chained: bool,
    /// The first layer: on chained plans its attention
    /// norm is its own dispatch, where every later
    /// layer's rides the previous layer's boundary chain.
    pub(crate) first: bool,
}

/// Count one layer's dispatches in a chunk plan.
///
/// From the unfused layer's 17, less one because the
/// flash attention is a single K6 dispatch where the
/// two-pass form was two. The QKV batch removes two
/// projections (K and V on a full batch; K and the gate
/// projection on a partial batch, where V stays), and one
/// more when a full batch also carries the gate. The
/// fused gate removes the K7 multiply, the FFN pair
/// removes the up projection and the K7 SwiGLU, and the
/// chains remove one norm dispatch per layer plus the
/// attention norm of every layer past the first (folded
/// into the previous layer's boundary chain).
///
/// The base counts every projection as one dispatch.
/// `proj_dispatches` carries each projection's real count
/// in chain order (Q, K, V, gate, output, FFN gate, FFN
/// up, FFN down), ONE for an absent projection, and the
/// extras over one are added back: an MMQ projection with
/// its own K12 quantize records two. A projection riding
/// its stage's shared quantize records one (the product
/// alone), and `shared_quantizes` adds the shared
/// dispatches back, once per stage that gained a member:
/// that is the whole arithmetic of quantize-once, one
/// quantize per stage in place of one per member.
pub(crate) fn layer_dispatch_count(
    shape: LayerFusionShape,
    proj_dispatches: [u64; 8],
    shared_quantizes: u64,
) -> u64 {
    let mut count: u64 = 16;
    if shape.batched {
        count -= 2;
        if shape.full_batch_gate {
            count -= 1;
        }
    }
    if shape.gate_fused {
        count -= 1;
    }
    if shape.ffn_paired {
        count -= 2;
    }
    if shape.chained {
        count -= 1;
        if !shape.first {
            count -= 1;
        }
    }
    for d in proj_dispatches {
        count += d - 1;
    }
    count + shared_quantizes
}

impl ChunkPlan {
    /// Build the plan: allocate scratch and prepare every
    /// dispatch against the session's resident buffers.
    ///
    /// # Errors
    ///
    /// The first kernel refusal, wrapped under its step name.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        backend: &WgpuCompute,
        cfg: &GlimmerConfig,
        layers: &[ResidentLayer],
        final_norm_w: &wgpu::Buffer,
        output: &ProjWeights,
        embedding: &wgpu::Buffer,
        embedding_dtype: Dtype,
        kv: &DeviceKv,
        rows: usize,
        ring_cap: usize,
    ) -> Result<Self> {
        let ctx = backend.context();
        let qkv_width = layers
            .iter()
            .filter_map(|l| l.attn_batch.as_ref().map(ProjWeights::out_rows))
            .max()
            .unwrap_or(0);
        let scratch = Scratch::new(ctx, cfg, rows, qkv_width);
        let hidden = cfg.hidden as usize;
        let head_dim = cfg.key_length;
        let q_width = cfg.q_width() as usize;
        let kv_width = cfg.k_width() as usize;
        let ffn = cfg.ffn_hidden as usize;
        let eps = cfg.rms_eps;
        // (The plan builder reads individual handles through
        // `need`, which refuses in the session's shape when a
        // batching decision left one behind; see below.)

        // The embedding gather and the weightless norm over
        // it: one fused dispatch when the hidden width fits
        // the fused kernel's register residency (the normed
        // rows land in stream A directly), the two dispatches
        // otherwise.
        let (gather, embed_norm) = if hidden <= GATHER_NORM_MAX_WIDTH {
            let gather = backend.k8().prepare_gather_rows_norm(
                ctx,
                embedding,
                &scratch.tokens,
                &scratch.stream_a,
                rows,
                hidden,
                eps,
                embedding_dtype,
            )?;
            (gather, None)
        } else {
            let gather = backend.k8().prepare_gather_rows(
                ctx,
                embedding,
                &scratch.tokens,
                &scratch.stream_b,
                rows,
                hidden,
                embedding_dtype,
            )?;
            let embed_norm = backend.k4().prepare_rms_norm_plain(
                ctx,
                &scratch.stream_b,
                &scratch.stream_a,
                rows,
                hidden,
                eps,
            );
            (gather, Some(embed_norm))
        };

        let mut layer_plans = Vec::with_capacity(layers.len());
        let mut kv_caps = Vec::with_capacity(layers.len());
        for (i, layer) in layers.iter().enumerate() {
            let kv_layer = kv.layer(i, "attention")?;
            kv_caps.push(kv_layer.capacity);
            // The append slots positions modulo the ring
            // capacity (window plus chunk headroom), and K6
            // reads them back modulo the same ring; the mask
            // window stays the config's window.
            let window = match layer.kind {
                LayerKind::SlidingWindow => Some(cfg.sliding_window as usize),
                LayerKind::Global => None,
            };
            let ring = window.map(|_| ring_cap);
            // The norm chains (K4's two-stage form) run when
            // the hidden width fits their register residency;
            // wider models keep the separate norm dispatches.
            let chained = hidden <= CHAIN_MAX_WIDTH;
            let last = i + 1 == layers.len();
            let attn_norm = if chained && i > 0 {
                // The previous layer's boundary chain writes
                // this layer's h.
                None
            } else {
                Some(backend.k4().prepare_rms_norm(
                    ctx,
                    &scratch.stream_a,
                    &layer.attn_norm,
                    &scratch.h,
                    rows,
                    hidden,
                    eps,
                ))
            };
            // The layer's two shared `h` quantizes (see
            // HShare): one for the attention stage's
            // projections, one for the FFN stage's, both
            // landing in the dedicated scratch pair.
            // Members join as their projections are
            // prepared below; the calls move onto the
            // layer plan at its construction.
            let mut share_attn = HShare::new(&scratch.q8h_qs, &scratch.q8h_ds);
            let mut share_ffn = HShare::new(&scratch.q8h_qs, &scratch.q8h_ds);
            // The attention projections and the fused
            // preparation (K9: the Q/K norms, the sliding
            // layers' rotation, and the KV append in one
            // dispatch). Batched layers project Q, K, V (and
            // the gate, when it rides along) in ONE dispatch
            // into the qkv rows, and the preparation reads its
            // segments out of them; a partial batch (Q, K,
            // gate) leaves V on its own projection and buffer,
            // and the preparation reads V from there (its own
            // stride). Unbatched layers keep the three
            // projections and the preparation reads the three
            // buffers. Either way the preparation's math is
            // the K4/K5 composition the trait path still runs
            // as the reference.
            let (proj_q, proj_k, proj_v, prep) = if let Some(batch) = &layer.attn_batch {
                let call = prepare_proj(
                    backend,
                    batch,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.qkv,
                    rows,
                    "proj",
                    Some(&mut share_attn),
                )?;
                let stride = batch.out_rows();
                let (proj_v, v_in, v_stride, v_off) = if layer.batch_has_v {
                    (None, &scratch.qkv, stride, q_width + kv_width)
                } else {
                    let proj_v = prepare_proj(
                        backend,
                        need(&layer.attn_v)?,
                        &scratch.h,
                        &scratch.q8_qs,
                        &scratch.q8_ds,
                        &scratch.v,
                        rows,
                        "proj",
                        Some(&mut share_attn),
                    )?;
                    (Some(proj_v), &scratch.v, kv_width, 0)
                };
                let prep = backend
                    .k9()
                    .prepare(
                        ctx,
                        &PrepArgs {
                            q_in: &scratch.qkv,
                            q_stride: stride,
                            q_off: 0,
                            k_in: &scratch.qkv,
                            kv_stride: stride,
                            k_off: q_width,
                            v_in,
                            v_stride,
                            v_off,
                            q_w: &layer.attn_q_norm,
                            k_w: &layer.attn_k_norm,
                            q_out: &scratch.q_normed,
                            kv_k: &kv_layer.k,
                            kv_v: &kv_layer.v,
                            kv_f16: kv_layer.storage == KvStorage::F16,
                            rows,
                            q_heads: cfg.q_heads as usize,
                            kv_heads: cfg.kv_heads as usize,
                            head_dim: head_dim as usize,
                            start_pos: 0,
                            ring,
                            rotate: layer.kind == LayerKind::SlidingWindow,
                            base: cfg.rope_freq_base_swa,
                            eps,
                        },
                    )
                    .map_err(|e| we(e, "attention"))?;
                (call, None, proj_v, prep)
            } else {
                let proj_q = prepare_proj(
                    backend,
                    need(&layer.attn_q)?,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.q,
                    rows,
                    "proj",
                    Some(&mut share_attn),
                )?;
                let proj_k = prepare_proj(
                    backend,
                    need(&layer.attn_k)?,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.k,
                    rows,
                    "proj",
                    Some(&mut share_attn),
                )?;
                let proj_v = prepare_proj(
                    backend,
                    need(&layer.attn_v)?,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.v,
                    rows,
                    "proj",
                    Some(&mut share_attn),
                )?;
                let prep = backend
                    .k9()
                    .prepare(
                        ctx,
                        &PrepArgs {
                            q_in: &scratch.q,
                            q_stride: q_width,
                            q_off: 0,
                            k_in: &scratch.k,
                            kv_stride: kv_width,
                            k_off: 0,
                            v_in: &scratch.v,
                            v_stride: kv_width,
                            v_off: 0,
                            q_w: &layer.attn_q_norm,
                            k_w: &layer.attn_k_norm,
                            q_out: &scratch.q_normed,
                            kv_k: &kv_layer.k,
                            kv_v: &kv_layer.v,
                            kv_f16: kv_layer.storage == KvStorage::F16,
                            rows,
                            q_heads: cfg.q_heads as usize,
                            kv_heads: cfg.kv_heads as usize,
                            head_dim: head_dim as usize,
                            start_pos: 0,
                            ring,
                            rotate: layer.kind == LayerKind::SlidingWindow,
                            base: cfg.rope_freq_base_swa,
                            eps,
                        },
                    )
                    .map_err(|e| we(e, "attention"))?;
                (proj_q, Some(proj_k), Some(proj_v), prep)
            };
            let geom = AttendGeom {
                rows,
                q_heads: cfg.q_heads as usize,
                kv_heads: cfg.kv_heads as usize,
                head_dim: head_dim as usize,
                stored: 1,
                first_pos: 0,
                start_pos: 0,
                window,
                ring,
            };
            // Every plan runs the fused flash attention:
            // decode rows and prefill chunks alike. The
            // kernel is shape-generic (one workgroup per
            // query row and head, the causal position taken
            // per row, keys slotted modulo the ring), so the
            // sliding mask and the chunked ring carry over
            // unchanged, and no scores buffer is materialized
            // at any context length.
            //
            // With the backend's staged-flash switch on
            // (WGPU_COMPUTE_FLASH_STAGED), multi-row plans
            // take the staged form instead: same bindings,
            // params, and output, with K/V walked in blocks
            // of 32 keys staged in workgroup memory (see
            // FLASH_STAGED_SHADER). Single-row plans keep
            // the shipped form even with the switch on: a
            // one-row workgroup would stage a block for one
            // active row of eight, the same reasoning that
            // routes llama's N == 1 calls to its scalar path
            // (ggml-vulkan.cpp, get_fa_tuning_params). With
            // the switch off, or on a device whose staged
            // pipeline was never built, this is exactly the
            // shipped call.
            let flash = if backend.flash_staged()
                && rows > 1
                && backend.k6().flash_staged_available()
            {
                backend.k6().prepare_flash_staged(
                    ctx,
                    &scratch.q_normed,
                    kv_layer,
                    &scratch.attn,
                    &geom,
                )
            } else {
                backend
                    .k6()
                    .prepare_flash(ctx, &scratch.q_normed, kv_layer, &scratch.attn, &geom)
            }
            .map_err(|e| we(e, "attention"))?;
            // The gate and the output projection. When the
            // output weights are Q4_K, the gate multiply fuses
            // into the output projection's activation stage
            // (K1's gated form, K7's exact sigmoid over the
            // same gate values), reading the gate rows from
            // the batch's fourth segment when they ride it, or
            // from their own projection otherwise; the K7
            // multiply dispatch disappears either way, except
            // when a plain-ladder rung admits the batch and
            // the routed form (see prepare_gated_proj)
            // brings the strided K7 gate back in front of a
            // plain product. Any
            // other output family keeps the trait composition:
            // separate gate projection, K7 multiply, plain
            // output projection.
            let (proj_gate, gate_mul, proj_o, gate_fused) =
                if matches!(layer.attn_output, ProjWeights::Q4K(_)) {
                    if layer.batch_gate {
                        let batch = need(&layer.attn_batch)?;
                        // The gate is the batch's last
                        // segment: fourth when V rides the
                        // batch, third on a partial batch.
                        let gate_off = if layer.batch_has_v {
                            q_width + 2 * kv_width
                        } else {
                            q_width + kv_width
                        };
                        let call = prepare_gated_proj(
                            backend,
                            &layer.attn_output,
                            &scratch.attn,
                            &scratch.qkv,
                            &scratch.q8_qs,
                            &scratch.q8_ds,
                            &scratch.branch,
                            Some(&scratch.attn_gated),
                            rows,
                            &K1ActGeom {
                                a_stride_elems: q_width,
                                b_stride_elems: batch.out_rows(),
                                b_off_elems: gate_off,
                            },
                            "proj",
                        )?;
                        (None, None, call, true)
                    } else if matches!(layer.attn_gate, Some(ProjWeights::Q4K(_))) {
                        let proj_gate = prepare_proj(
                            backend,
                            need(&layer.attn_gate)?,
                            &scratch.h,
                            &scratch.q8_qs,
                            &scratch.q8_ds,
                            &scratch.gate,
                            rows,
                            "proj",
                            Some(&mut share_attn),
                        )?;
                        let call = prepare_gated_proj(
                            backend,
                            &layer.attn_output,
                            &scratch.attn,
                            &scratch.gate,
                            &scratch.q8_qs,
                            &scratch.q8_ds,
                            &scratch.branch,
                            Some(&scratch.attn_gated),
                            rows,
                            &K1ActGeom {
                                a_stride_elems: q_width,
                                b_stride_elems: q_width,
                                b_off_elems: 0,
                            },
                            "proj",
                        )?;
                        (Some(proj_gate), None, call, true)
                    } else {
                        let proj_gate = prepare_proj(
                            backend,
                            need(&layer.attn_gate)?,
                            &scratch.h,
                            &scratch.q8_qs,
                            &scratch.q8_ds,
                            &scratch.gate,
                            rows,
                            "proj",
                            Some(&mut share_attn),
                        )?;
                        let gate_mul = backend.k7().prepare_gate(
                            ctx,
                            &scratch.attn,
                            &scratch.gate,
                            &scratch.attn_gated,
                            rows * q_width,
                        );
                        let proj_o = prepare_proj(
                            backend,
                            &layer.attn_output,
                            &scratch.attn_gated,
                            &scratch.q8_qs,
                            &scratch.q8_ds,
                            &scratch.branch,
                            rows,
                            "proj",
                            None,
                        )?;
                        (Some(proj_gate), Some(gate_mul), proj_o, false)
                    }
                } else {
                    let proj_gate = prepare_proj(
                        backend,
                        need(&layer.attn_gate)?,
                        &scratch.h,
                        &scratch.q8_qs,
                        &scratch.q8_ds,
                        &scratch.gate,
                        rows,
                        "proj",
                        Some(&mut share_attn),
                    )?;
                    let gate_mul = backend.k7().prepare_gate(
                        ctx,
                        &scratch.attn,
                        &scratch.gate,
                        &scratch.attn_gated,
                        rows * q_width,
                    );
                    let proj_o = prepare_proj(
                        backend,
                        &layer.attn_output,
                        &scratch.attn_gated,
                        &scratch.q8_qs,
                        &scratch.q8_ds,
                        &scratch.branch,
                        rows,
                        "proj",
                        None,
                    )?;
                    (Some(proj_gate), Some(gate_mul), proj_o, false)
                };
            // The post-attention close and the FFN norm: one
            // chained dispatch when chained (the intermediate
            // stream row stays in the kernel's registers
            // between the stages), the two dispatches
            // otherwise.
            let (post_attn, post_chain, ffn_norm) = if chained {
                let chain = backend
                    .k4()
                    .prepare_norm_chain(
                        ctx,
                        &scratch.stream_a,
                        &scratch.branch,
                        &layer.post_attention_norm,
                        &layer.ffn_norm,
                        &scratch.stream_b,
                        &scratch.h,
                        rows,
                        hidden,
                        POST_NORM_EPS,
                        eps,
                    )
                    .map_err(|e| we(e, "rms_norm"))?;
                (None, Some(chain), None)
            } else {
                let post_attn = backend.k4().prepare_norm_residual(
                    ctx,
                    &scratch.stream_a,
                    &scratch.branch,
                    &layer.post_attention_norm,
                    &scratch.stream_b,
                    rows,
                    hidden,
                    POST_NORM_EPS,
                );
                let ffn_norm = backend.k4().prepare_rms_norm(
                    ctx,
                    &scratch.stream_b,
                    &layer.ffn_norm,
                    &scratch.h,
                    rows,
                    hidden,
                    eps,
                );
                (Some(post_attn), None, Some(ffn_norm))
            };
            // The FFN half. Paired layers project gate and up
            // in ONE dispatch into the pair rows, and the down
            // projection consumes the pair with the SwiGLU
            // activation fused into its activation stage
            // (K1's or K2's SwiGLU form, K7's exact silu over
            // the same gate/up values): the up projection and
            // the K7 dispatch both disappear, except when a
            // plain-ladder rung admits the batch and the
            // routed form (see prepare_swiglu_proj) brings
            // the strided K7 SwiGLU back in front of a plain
            // product. Unpaired layers
            // keep the trait composition: two projections, the
            // K7 activation, the plain down projection.
            let (proj_fg, proj_fu, swiglu, proj_fd) = if let Some(pair) = &layer.ffn_pair {
                let proj_fg = prepare_proj(
                    backend,
                    pair,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.ffn_pair,
                    rows,
                    "swiglu_ffn",
                    Some(&mut share_ffn),
                )?;
                let geom = K1ActGeom {
                    a_stride_elems: 2 * ffn,
                    b_stride_elems: 2 * ffn,
                    b_off_elems: ffn,
                };
                let proj_fd = prepare_swiglu_proj(
                    backend,
                    &layer.ffn_down,
                    &scratch.ffn_pair,
                    &scratch.ffn_pair,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.branch,
                    Some(&scratch.ffn_act),
                    rows,
                    &geom,
                    "swiglu_ffn",
                )?;
                (proj_fg, None, None, proj_fd)
            } else {
                let proj_fg = prepare_proj(
                    backend,
                    need(&layer.ffn_gate)?,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.ffn_gate,
                    rows,
                    "swiglu_ffn",
                    Some(&mut share_ffn),
                )?;
                let proj_fu = prepare_proj(
                    backend,
                    need(&layer.ffn_up)?,
                    &scratch.h,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.ffn_up,
                    rows,
                    "swiglu_ffn",
                    Some(&mut share_ffn),
                )?;
                let swiglu = backend.k7().prepare_swiglu(
                    ctx,
                    &scratch.ffn_gate,
                    &scratch.ffn_up,
                    &scratch.ffn_act,
                    rows * ffn,
                );
                let proj_fd = prepare_proj(
                    backend,
                    &layer.ffn_down,
                    &scratch.ffn_act,
                    &scratch.q8_qs,
                    &scratch.q8_ds,
                    &scratch.branch,
                    rows,
                    "swiglu_ffn",
                    None,
                )?;
                (proj_fg, Some(proj_fu), Some(swiglu), proj_fd)
            };
            // The layer's close: chained plans fold the
            // post-FFN norm and the NEXT layer's attention
            // norm into one boundary chain; the last layer's
            // close folds the head's final norm in instead
            // (its stream's last row becomes the head input
            // in the same dispatch). Unchained plans close
            // with the plain post-FFN norm.
            let (boundary, close, post_ffw) = if chained && !last {
                let next = &layers[i + 1];
                let chain = backend
                    .k4()
                    .prepare_norm_chain(
                        ctx,
                        &scratch.stream_b,
                        &scratch.branch,
                        &layer.post_ffw_norm,
                        &next.attn_norm,
                        &scratch.stream_a,
                        &scratch.h,
                        rows,
                        hidden,
                        POST_NORM_EPS,
                        eps,
                    )
                    .map_err(|e| we(e, "rms_norm"))?;
                (Some(chain), None, None)
            } else if chained {
                let close = backend
                    .k4()
                    .prepare_norm_close(
                        ctx,
                        &scratch.stream_b,
                        &scratch.branch,
                        &layer.post_ffw_norm,
                        final_norm_w,
                        &scratch.stream_a,
                        &scratch.head_in,
                        rows,
                        hidden,
                        POST_NORM_EPS,
                        eps,
                    )
                    .map_err(|e| we(e, "rms_norm"))?;
                (None, Some(close), None)
            } else {
                let post_ffw = backend.k4().prepare_norm_residual(
                    ctx,
                    &scratch.stream_b,
                    &scratch.branch,
                    &layer.post_ffw_norm,
                    &scratch.stream_a,
                    rows,
                    hidden,
                    POST_NORM_EPS,
                );
                (None, None, Some(post_ffw))
            };
            // Dispatch accounting (layer_dispatch_count
            // carries the arithmetic): the fusion shape
            // from the layer's weights, the prepared
            // projections' own counts (an absent projection
            // counts one, contributing no extra), and one
            // dispatch per shared quantize that gained a
            // member.
            let dispatch_count = layer_dispatch_count(
                LayerFusionShape {
                    batched: layer.attn_batch.is_some(),
                    full_batch_gate: layer.batch_gate && layer.batch_has_v,
                    gate_fused,
                    ffn_paired: layer.ffn_pair.is_some(),
                    chained,
                    first: i == 0,
                },
                [
                    proj_q.dispatches(),
                    proj_k.as_ref().map_or(1, ProjCall::dispatches),
                    proj_v.as_ref().map_or(1, ProjCall::dispatches),
                    proj_gate.as_ref().map_or(1, ProjCall::dispatches),
                    proj_o.dispatches(),
                    proj_fg.dispatches(),
                    proj_fu.as_ref().map_or(1, ProjCall::dispatches),
                    proj_fd.dispatches(),
                ],
                share_attn.dispatches() + share_ffn.dispatches(),
            );
            layer_plans.push(LayerPlan {
                attn_norm,
                quant_attn: share_attn.call,
                quant_ffn: share_ffn.call,
                proj_q,
                proj_k,
                proj_v,
                prep,
                flash,
                proj_gate,
                gate_mul,
                proj_o,
                post_attn,
                post_chain,
                ffn_norm,
                proj_fg,
                proj_fu,
                swiglu,
                proj_fd,
                boundary,
                close,
                post_ffw,
                dispatch_count,
            });
        }

        // The final norm: folded into the last layer's close
        // on chained plans (the close emits the head input);
        // a standalone dispatch over the copied-out last row
        // otherwise.
        let final_norm = if hidden <= CHAIN_MAX_WIDTH {
            None
        } else {
            Some(backend.k4().prepare_rms_norm(
                ctx,
                &scratch.last_row,
                final_norm_w,
                &scratch.head_in,
                1,
                hidden,
                eps,
            ))
        };
        // The head and its finishing: a Q5_K head takes the
        // finishing map fused into its kernel's final store
        // (K3's finish modes, K8's exact expressions applied
        // once per logit at its only store); any other head
        // family keeps the separate K8 finishing dispatch.
        let (head, finish) = if let ProjWeights::Q5K(w) = output {
            let mode = if cfg.logit_softcap > 0.0 {
                crate::kernels::k3_q5k_gemv::FINISH_SOFTCAP
            } else {
                crate::kernels::k3_q5k_gemv::FINISH_SCALE
            };
            let head = backend
                .k3()
                .prepare_with_finish(
                    ctx,
                    w,
                    &scratch.head_in,
                    &scratch.logits,
                    1,
                    mode,
                    cfg.logit_scale,
                    cfg.logit_softcap,
                )
                .map(ProjCall::Q5K)
                .map_err(|e| we(e, "lm_head"))?;
            (head, None)
        } else {
            let head = prepare_proj(
                backend,
                output,
                &scratch.head_in,
                &scratch.q8_qs,
                &scratch.q8_ds,
                &scratch.logits,
                1,
                "lm_head",
                None,
            )?;
            let finish = if cfg.logit_softcap > 0.0 {
                backend
                    .k8()
                    .prepare_finish(
                        ctx,
                        &scratch.logits,
                        cfg.vocab_size as usize,
                        cfg.logit_scale,
                        cfg.logit_softcap,
                    )
                    .map_err(|e| we(e, "lm_head"))?
            } else {
                backend.k8().prepare_scale(
                    ctx,
                    &scratch.logits,
                    cfg.vocab_size as usize,
                    cfg.logit_scale,
                )
            };
            (head, Some(finish))
        };
        let argmax = backend
            .k8()
            .prepare_argmax(
                ctx,
                &scratch.logits,
                cfg.vocab_size as usize,
                &scratch.argmax_partials,
                &scratch.argmax_result,
            )
            .map_err(|e| we(e, "lm_head"))?;
        // The block head segment: the standard head's family
        // split at the chunk's full batch. A Q5_K head takes
        // its fused finishing at any batch (K3's contract is
        // [batch, out]): the finish-carrying MMV form (K21F)
        // prepares it when its own head switch is on AND
        // the shared MMV band admits the block batch (the
        // switch defaults on since the wave18 retest met
        // the guard's reopen criterion; the explicit `0`
        // closes it; see k21f_head_admits), with
        // the K3 fused call behind any refusal, so the
        // finish is the same map on both paths and only the
        // product engine changes; the
        // other families take their GEMV form directly
        // rather than prepare_proj's matrix forms, because
        // the head is a GEMV-shaped projection at every size
        // the standard head runs (one row), and the block
        // tail must not change the head's arithmetic family
        // as the batch grows.
        let block_final_norm = backend.k4().prepare_rms_norm(
            ctx,
            &scratch.stream_a,
            final_norm_w,
            &scratch.block_head_in,
            rows,
            hidden,
            eps,
        );
        let (block_head, block_finish) = if let ProjWeights::Q5K(w) = output {
            let mode = if cfg.logit_softcap > 0.0 {
                crate::kernels::k3_q5k_gemv::FINISH_SOFTCAP
            } else {
                crate::kernels::k3_q5k_gemv::FINISH_SCALE
            };
            // The finish form first when its two-part
            // gate admits the block batch; the K3 fused
            // call on None (head switch off, band
            // refused, prepare refused), asked for
            // exactly what the finish form was asked
            // for, so the site's finish request is
            // identical on both paths.
            let head = match try_mmv_q5k_finish(
                backend,
                w,
                &scratch.block_head_in,
                &scratch.block_logits,
                rows as u32,
                mode,
                cfg.logit_scale,
                cfg.logit_softcap,
            ) {
                Some(c) => c,
                None => backend
                    .k3()
                    .prepare_with_finish(
                        ctx,
                        w,
                        &scratch.block_head_in,
                        &scratch.block_logits,
                        rows as u32,
                        mode,
                        cfg.logit_scale,
                        cfg.logit_softcap,
                    )
                    .map(ProjCall::Q5K)
                    .map_err(|e| we(e, "lm_head"))?,
            };
            (head, None)
        } else {
            let head = match output {
                ProjWeights::Q4K(w) => backend
                    .k1()
                    .prepare(
                        ctx,
                        w,
                        &scratch.block_head_in,
                        &scratch.block_logits,
                        rows as u32,
                    )
                    .map(ProjCall::Q4K)
                    .map_err(|e| we(e, "lm_head"))?,
                ProjWeights::Q6K(w) => backend
                    .k2()
                    .prepare(
                        ctx,
                        w,
                        &scratch.block_head_in,
                        &scratch.block_logits,
                        rows as u32,
                    )
                    .map(ProjCall::Q6K)
                    .map_err(|e| we(e, "lm_head"))?,
                ProjWeights::Q5K(_) => unreachable!("the Q5_K head is handled above"),
            };
            let finish = if cfg.logit_softcap > 0.0 {
                backend
                    .k8()
                    .prepare_finish(
                        ctx,
                        &scratch.block_logits,
                        rows * cfg.vocab_size as usize,
                        cfg.logit_scale,
                        cfg.logit_softcap,
                    )
                    .map_err(|e| we(e, "lm_head"))?
            } else {
                backend.k8().prepare_scale(
                    ctx,
                    &scratch.block_logits,
                    rows * cfg.vocab_size as usize,
                    cfg.logit_scale,
                )
            };
            (head, Some(finish))
        };
        let block_dispatch_count = 1 + block_head.dispatches() + u64::from(block_finish.is_some());
        let dispatch_count = 1
            + u64::from(embed_norm.is_some())
            + layer_plans
                .iter()
                .map(LayerPlan::dispatch_count)
                .sum::<u64>()
            + 1
            + u64::from(final_norm.is_some())
            + u64::from(finish.is_some());
        Ok(ChunkPlan {
            rows,
            kv_caps,
            scratch,
            gather,
            embed_norm,
            layers: layer_plans,
            final_norm,
            head,
            finish,
            argmax,
            block_final_norm,
            block_head,
            block_finish,
            block_dispatch_count,
            dispatch_count,
        })
    }

    /// Whether the plan still binds the session's current KV
    /// buffers (capacities unchanged since build). Flash
    /// attention keeps no position-sized scratch, so KV
    /// currency is the only condition.
    pub(crate) fn is_current(&self, kv: &DeviceKv) -> bool {
        self.kv_caps.len() == kv.layer_count()
            && self
                .kv_caps
                .iter()
                .enumerate()
                .all(|(i, cap)| kv.layer(i, "attention").is_ok_and(|l| l.capacity == *cap))
    }

    /// Refresh every position-dependent uniform for a chunk
    /// starting at absolute position `start`, given each
    /// layer's post-append view (`stored`, `first_pos`).
    pub(crate) fn set_positions(&mut self, ctx: &GpuContext, start: usize, views: &[(usize, usize)]) {
        for (plan, (stored, first_pos)) in self.layers.iter_mut().zip(views.iter()) {
            plan.set_geometry(ctx, *stored, *first_pos, start);
        }
    }

    /// Record the chunk's main chain into the open compute
    /// `pass`: gather, embedding norm, every layer in forward
    /// order (the preparation carries the sliding layers'
    /// RoPE). The whole chain is ONE pass: a pass per dispatch
    /// measured at roughly 26 microseconds of combined
    /// host-record and GPU transition time per dispatch on the
    /// proof hardware, which at 1,071 dispatches per Glimmer
    /// token cost more than the weight streaming itself;
    /// inside one pass wgpu inserts the hazard barriers
    /// between dispatches and nothing else is paid per
    /// dispatch but the launch.
    pub(crate) fn encode_chain(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.encode_open(pass);
        self.encode_layers(pass, 0..self.layers.len());
    }

    /// Record the chain's opening into the open compute
    /// `pass`: the embedding gather and the weightless
    /// embedding norm. Split from [`Self::encode_layers`] so
    /// a capturing chunk can stop the chain at a layer
    /// boundary (an encoder copy of stream A) and resume it
    /// in a fresh pass.
    pub(crate) fn encode_open(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.gather.encode_into(pass);
        if let Some(n) = &self.embed_norm {
            n.encode_into(pass);
        }
    }

    /// Record one contiguous range of layers into the open
    /// compute `pass`, in forward order.
    pub(crate) fn encode_layers(&self, pass: &mut wgpu::ComputePass<'_>, range: std::ops::Range<usize>) {
        for plan in &self.layers[range] {
            plan.encode_pre_attention(pass);
            plan.encode_attention(pass);
            plan.encode_post_attention(pass);
        }
    }

    /// Record the block head segment into the open compute
    /// `pass`: the block final norm, the block head
    /// projection, and its finishing, in place over the
    /// block logits buffer.
    pub(crate) fn encode_block_head(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.block_final_norm.encode_into(pass);
        self.block_head.encode_into(pass);
        if let Some(f) = &self.block_finish {
            f.encode_into(pass);
        }
    }

    /// Copy the finished block logits into their readback
    /// staging (an encoder-level operation, recorded last on
    /// a block-tail chunk).
    pub(crate) fn copy_block_logits(&self, encoder: &mut wgpu::CommandEncoder, cfg: &GlimmerConfig) {
        encoder.copy_buffer_to_buffer(
            &self.scratch.block_logits,
            0,
            &self.scratch.block_staging,
            0,
            (self.rows * cfg.vocab_size as usize * 4) as u64,
        );
    }

    /// Copy the stream's last row into the head's input
    /// buffer (an encoder-level operation, recorded between
    /// the chain pass and the head pass).
    pub(crate) fn copy_last_row(&self, encoder: &mut wgpu::CommandEncoder, cfg: &GlimmerConfig) {
        let hidden_bytes = u64::from(cfg.hidden) * 4;
        encoder.copy_buffer_to_buffer(
            &self.scratch.stream_a,
            (self.rows - 1) as u64 * hidden_bytes,
            &self.scratch.last_row,
            0,
            hidden_bytes,
        );
    }

    /// Record the head segment into the open compute `pass`:
    /// final norm, head projection, finishing, in place over
    /// the logits buffer.
    pub(crate) fn encode_head(&self, pass: &mut wgpu::ComputePass<'_>) {
        if let Some(n) = &self.final_norm {
            n.encode_into(pass);
        }
        self.head.encode_into(pass);
        if let Some(f) = &self.finish {
            f.encode_into(pass);
        }
    }

    /// Copy the finished logits into the readback staging
    /// (an encoder-level operation, recorded last).
    pub(crate) fn copy_logits(&self, encoder: &mut wgpu::CommandEncoder, cfg: &GlimmerConfig) {
        encoder.copy_buffer_to_buffer(
            &self.scratch.logits,
            0,
            &self.scratch.staging,
            0,
            u64::from(cfg.vocab_size) * 4,
        );
    }

    /// Record the argmax reduction into the open head `pass`,
    /// after the head segment: the two reduction dispatches
    /// over the finished logits.
    pub(crate) fn encode_argmax(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.argmax.encode_into(pass);
    }

    /// Copy the argmax result (winning index and logit, two
    /// words) into its readback staging (an encoder-level
    /// operation, recorded last on an argmax-tail chunk).
    pub(crate) fn copy_argmax(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(
            &self.scratch.argmax_result,
            0,
            &self.scratch.argmax_staging,
            0,
            8,
        );
    }
}
