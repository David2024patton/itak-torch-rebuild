use super::*;

/// The width figure a conditioning-width refusal reports,
/// the CPU implementation's own helper.
pub(crate) fn reported_width(total: usize, rows: usize) -> usize {
    total.checked_div(rows).unwrap_or(total)
}

/// The readback prefix a capped block forward resolves:
/// `row_cap` rows of the `rows`-row block when the cap is
/// a true prefix (`1..=rows`), else no resolution and the
/// caller refuses by name. A pure function so the cap
/// contract is testable without a device.
pub(crate) fn capped_rows(rows: usize, row_cap: usize) -> Option<usize> {
    (1..=rows).contains(&row_cap).then_some(row_cap)
}

/// One draft layer's device residency: projection handles,
/// norm vectors as f32 buffers, and the position-addressed
/// KV space.
#[derive(Debug)]
pub(crate) struct DevLayer {
    pub(crate) attn_norm: wgpu::Buffer,
    pub(crate) attn_q_norm: wgpu::Buffer,
    pub(crate) attn_k_norm: wgpu::Buffer,
    pub(crate) ffn_norm: wgpu::Buffer,
    pub(crate) post_attention_norm: Option<wgpu::Buffer>,
    pub(crate) post_ffw_norm: Option<wgpu::Buffer>,
    pub(crate) attn_q: ProjWeights,
    pub(crate) attn_k: ProjWeights,
    pub(crate) attn_v: ProjWeights,
    pub(crate) attn_output: ProjWeights,
    pub(crate) ffn_gate: ProjWeights,
    pub(crate) ffn_up: ProjWeights,
    pub(crate) ffn_down: ProjWeights,
    /// Committed K rows, slot = absolute position:
    /// `[kv_capacity][k_width]` f32.
    pub(crate) kv_k: wgpu::Buffer,
    /// Committed V rows, same addressing: `[kv_capacity][v_width]`.
    pub(crate) kv_v: wgpu::Buffer,
}

/// The session's activation scratch, sized once for the
/// largest shapes the config allows (a full block, one
/// injection segment).
#[derive(Debug)]
pub(crate) struct Scratch {
    pub(crate) stream_a: wgpu::Buffer,
    pub(crate) stream_b: wgpu::Buffer,
    pub(crate) h: wgpu::Buffer,
    pub(crate) q: wgpu::Buffer,
    pub(crate) k: wgpu::Buffer,
    pub(crate) v: wgpu::Buffer,
    pub(crate) qn: wgpu::Buffer,
    pub(crate) kn: wgpu::Buffer,
    pub(crate) attn: wgpu::Buffer,
    pub(crate) branch: wgpu::Buffer,
    pub(crate) gate: wgpu::Buffer,
    pub(crate) up: wgpu::Buffer,
    pub(crate) act: wgpu::Buffer,
    pub(crate) logits: wgpu::Buffer,
    /// Logits readback staging (`COPY_DST | MAP_READ`).
    pub(crate) staging: wgpu::Buffer,
    /// Block token ids, `[block_size]` u32.
    pub(crate) tokens: wgpu::Buffer,
    /// The committed position set, sorted ascending,
    /// `[kv_capacity]` u32; the attention dispatch reads
    /// its first `committed` entries.
    pub(crate) positions: wgpu::Buffer,
    /// The current block's positions, `[block_size]` u32.
    pub(crate) block_positions: wgpu::Buffer,
    /// Injection conditioning rows, one segment.
    pub(crate) features: wgpu::Buffer,
    pub(crate) fused: wgpu::Buffer,
    pub(crate) fused_n: wgpu::Buffer,
    pub(crate) ik: wgpu::Buffer,
    pub(crate) iv: wgpu::Buffer,
    pub(crate) ikn: wgpu::Buffer,
    /// One injection segment's positions, u32.
    pub(crate) chunk_positions: wgpu::Buffer,
    /// Fused-rows readback staging (`COPY_DST | MAP_READ`).
    pub(crate) fuse_staging: wgpu::Buffer,
    /// K12's quantized activations for the projection
    /// ladder's K18 rung: the packed int8 words,
    /// `[rows][blocks][8]` u32, blocks counted at the
    /// widest projection input a plan quantizes (the
    /// conditioning width, hidden, attention-out, or
    /// FFN width). One pair serves every projection:
    /// dispatches inside a pass are totally ordered,
    /// each quantize immediately precedes its product,
    /// and no two quantized forms are ever live at once
    /// (the resident scratch's own discipline).
    pub(crate) q8_qs: wgpu::Buffer,
    /// K12's quantized activation scales: one
    /// `vec4<f32>` per block, beside [`Scratch::q8_qs`].
    pub(crate) q8_ds: wgpu::Buffer,
}

impl Scratch {
    pub(crate) fn new(
        backend: &WgpuCompute,
        cfg: &DflashConfig,
        conditioning_width: usize,
        kv_capacity: usize,
    ) -> Result<Self> {
        let ctx = backend.context();
        let rows = cfg.block_size as usize;
        let hidden = cfg.hidden as usize;
        // Q8_1 blocks at the widest width any projection
        // in either plan quantizes (see the field docs),
        // rows at the largest plan either pass builds.
        let q8_rows = rows.max(INJECT_CHUNK_ROWS);
        let q8_blocks = conditioning_width
            .max(hidden)
            .max(cfg.attn_out_width() as usize)
            .max(cfg.ffn_hidden as usize)
            .div_ceil(32);
        let buf = |label: &str, elems: usize| ctx.scratch_buffer(label, (elems * 4) as u64);
        let staging = |label: &str, elems: usize| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (elems * 4).max(4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        Ok(Scratch {
            stream_a: buf("dflash stream a", rows * hidden),
            stream_b: buf("dflash stream b", rows * hidden),
            h: buf("dflash normed", rows * hidden),
            q: buf("dflash q", rows * cfg.q_width() as usize),
            k: buf("dflash block k", rows * cfg.k_width() as usize),
            v: buf("dflash block v", rows * cfg.v_width() as usize),
            qn: buf("dflash q normed", rows * cfg.q_width() as usize),
            kn: buf("dflash k normed", rows * cfg.k_width() as usize),
            attn: buf("dflash attn out", rows * cfg.attn_out_width() as usize),
            branch: buf("dflash branch", rows * hidden),
            gate: buf("dflash ffn gate", rows * cfg.ffn_hidden as usize),
            up: buf("dflash ffn up", rows * cfg.ffn_hidden as usize),
            act: buf("dflash ffn act", rows * cfg.ffn_hidden as usize),
            logits: buf("dflash logits", rows * cfg.vocab_size as usize),
            staging: staging("dflash logits staging", rows * cfg.vocab_size as usize),
            tokens: buf("dflash tokens", rows),
            positions: buf("dflash committed positions", kv_capacity),
            block_positions: buf("dflash block positions", rows),
            features: buf("dflash features", INJECT_CHUNK_ROWS * conditioning_width),
            fused: buf("dflash fused", INJECT_CHUNK_ROWS * hidden),
            fused_n: buf("dflash fused normed", INJECT_CHUNK_ROWS * hidden),
            ik: buf(
                "dflash inject k",
                INJECT_CHUNK_ROWS * cfg.k_width() as usize,
            ),
            iv: buf(
                "dflash inject v",
                INJECT_CHUNK_ROWS * cfg.v_width() as usize,
            ),
            ikn: buf(
                "dflash inject k normed",
                INJECT_CHUNK_ROWS * cfg.k_width() as usize,
            ),
            chunk_positions: buf("dflash chunk positions", INJECT_CHUNK_ROWS),
            fuse_staging: staging("dflash fuse staging", INJECT_CHUNK_ROWS * hidden),
            q8_qs: buf("dflash q8 qs", q8_rows * q8_blocks * 8),
            q8_ds: buf("dflash q8 ds", q8_rows * q8_blocks * 4),
        })
    }
}

/// A prepared drafting chain for one block row count,
/// cached across calls (the resident session's plan
/// discipline). Every layer's attention call carries its
/// own params buffer, so the runtime params (block start,
/// committed count) are rewritten per call on each of
/// them through its params buffer.
#[derive(Debug)]
pub(crate) struct BlockPlan {
    pub(crate) calls: Vec<DevCall>,
    /// Indices of the attention calls in `calls`, one
    /// per layer, in layer order.
    pub(crate) attends: Vec<usize>,
    /// Block rows this plan serves.
    pub(crate) rows: usize,
    /// Vocabulary width of the logits readback.
    pub(crate) vocab: usize,
}

/// The readback half of a block encode: the buffer the
/// chain's logits land in, the staging they are copied to,
/// and how many of the block's rows the host takes.
pub(crate) struct BlockReadback<'a> {
    pub(crate) logits: &'a wgpu::Buffer,
    pub(crate) staging: &'a wgpu::Buffer,
    pub(crate) rows: usize,
}

impl BlockPlan {
    /// Encode the block chain, then copy the first
    /// `readback.rows` logit rows into the readback staging.
    /// The chain always computes every row (block attention
    /// is non-causal; a shorter block is a different draft);
    /// `readback.rows` sizes only the host transfer.
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &crate::device::GpuContext,
        block_start: usize,
        committed: usize,
        readback: BlockReadback<'_>,
    ) {
        for &attend in &self.attends {
            if let DevCall::Attend(call) = &self.calls[attend] {
                call.set_runtime(ctx, block_start as u32, committed as u32);
            }
        }
        // The caller refuses a cap outside `1..=rows` by
        // name before encoding; this assert is the seam's
        // own invariant, since a copy longer than the plan
        // would read past the logits the chain wrote.
        debug_assert!(
            readback.rows >= 1 && readback.rows <= self.rows,
            "readback rows {} outside the plan's 1..={} rows",
            readback.rows,
            self.rows
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dflash block chain"),
                timestamp_writes: None,
            });
            for call in &self.calls {
                call.encode_into(&mut pass);
            }
        }
        encoder.copy_buffer_to_buffer(
            readback.logits,
            0,
            readback.staging,
            0,
            (readback.rows * self.vocab * 4) as u64,
        );
    }
}

/// A prepared injection chain for one segment row count:
/// the fusion prefix plus, per layer, the K/V projection
/// set. Encoding interleaves each layer's dispatch pass
/// with the encoder copies that land its rows in the
/// resident KV at their absolute positions (the scratch
/// K/V buffers are reused per layer, so the copies cannot
/// be deferred past the next layer's pass).
#[derive(Debug)]
pub(crate) struct InjectPlan {
    pub(crate) prefix: Vec<DevCall>,
    pub(crate) layers: Vec<[DevCall; 4]>,
}

impl InjectPlan {
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scratch: &Scratch,
        layers: &[DevLayer],
        positions: &[usize],
        k_width: usize,
        v_width: usize,
    ) {
        for (li, calls) in self.layers.iter().enumerate() {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dflash inject segment"),
                    timestamp_writes: None,
                });
                if li == 0 {
                    for call in &self.prefix {
                        call.encode_into(&mut pass);
                    }
                }
                for call in calls {
                    call.encode_into(&mut pass);
                }
            }
            let layer = &layers[li];
            for (start, len) in contiguous_runs(positions) {
                let dst = (positions[start] * k_width * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    &scratch.ikn,
                    (start * k_width * 4) as u64,
                    &layer.kv_k,
                    dst,
                    (len * k_width * 4) as u64,
                );
                let dst = (positions[start] * v_width * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    &scratch.iv,
                    (start * v_width * 4) as u64,
                    &layer.kv_v,
                    dst,
                    (len * v_width * 4) as u64,
                );
            }
        }
    }
}

/// Maximal contiguous runs in a strictly increasing
/// position list, as `(first index, length)` pairs: one
/// encoder copy per run instead of one per row.
pub(crate) fn contiguous_runs(positions: &[usize]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < positions.len() {
        let mut len = 1;
        while i + len < positions.len() && positions[i + len] == positions[i + len - 1] + 1 {
            len += 1;
        }
        runs.push((i, len));
        i += len;
    }
    runs
}
