use super::*;

/// One prepared device dispatch in a pass plan.
#[derive(Debug)]
pub(crate) enum DevCall {
    /// K1 (Q4_K GEMV) projection.
    Proj1(K1Call),
    /// K2 (Q6_K GEMV) projection.
    Proj2(K2Call),
    /// K3 (Q5_K GEMV) projection.
    Proj3(K3Call),
    /// K19 (Q4_K register-streaming) projection: the
    /// ladder's MMV rung for the Q4_K family.
    Mmv1(K19Call),
    /// K20 (Q6_K register-streaming) projection: the
    /// ladder's MMV rung for the Q6_K family.
    Mmv2(K20Call),
    /// K21 (Q5_K register-streaming) projection: the
    /// ladder's MMV rung for the Q5_K family.
    Mmv3(K21Call),
    /// K12 quantize + K18 small-batch product: the
    /// ladder's small-batch rung, one variant for all
    /// three families (the call types are shared).
    Small {
        /// The activation quantize dispatch.
        quant: K12QuantCall,
        /// The integer product dispatch.
        mmq: K18Call,
    },
    /// K1 dispatches chunked at power-of-two row
    /// counts: the ladder's chunked GEMV rung.
    Chunked1(Vec<K1Call>),
    /// K2 dispatches chunked at power-of-two row
    /// counts: the ladder's chunked GEMV rung.
    Chunked2(Vec<K2Call>),
    /// K3 dispatches chunked at power-of-two row
    /// counts: the ladder's chunked GEMV rung.
    Chunked3(Vec<K3Call>),
    /// K4 norm or residual add.
    Norm(K4Call),
    /// K7 SwiGLU.
    Swiglu(K7Call),
    /// K8 embedding gather.
    Gather(K8GatherRowsCall),
    /// K17 NEOX rotate.
    Rotate(K17RotateCall),
    /// K17 draft attention.
    Attend(K17AttendCall),
}

impl DevCall {
    pub(crate) fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        match self {
            DevCall::Proj1(c) => c.encode_into(pass),
            DevCall::Proj2(c) => c.encode_into(pass),
            DevCall::Proj3(c) => c.encode_into(pass),
            DevCall::Mmv1(c) => c.encode_into(pass),
            DevCall::Mmv2(c) => c.encode_into(pass),
            DevCall::Mmv3(c) => c.encode_into(pass),
            DevCall::Small { quant, mmq } => {
                quant.encode_into(pass);
                mmq.encode_into(pass);
            }
            DevCall::Chunked1(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            DevCall::Chunked2(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            DevCall::Chunked3(calls) => {
                for c in calls {
                    c.encode_into(pass);
                }
            }
            DevCall::Norm(c) => c.encode_into(pass),
            DevCall::Swiglu(c) => c.encode_into(pass),
            DevCall::Gather(c) => c.encode_into(pass),
            DevCall::Rotate(c) => c.encode_into(pass),
            DevCall::Attend(c) => c.encode_into(pass),
        }
    }
}

/// One rung of the draft projection ladder, in the
/// order [`prepare_proj`] tries them. The GEMV form is
/// not a rung: it is the unconditional last resort the
/// ladder falls back to, exactly as in the resident
/// session's ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjForm {
    /// The register-streaming MMV products (K19/K20/K21).
    Mmv,
    /// The K18 small-batch products (K12 quantize + K18).
    Small,
    /// The chunked GEMV form (windowed GEMV dispatches
    /// at power-of-two row counts).
    Chunked,
}

/// The routing family and geometry of one projection:
/// the family's band cell and the shape class are what
/// the routing policy resolves on.
pub(crate) fn proj_dims(weights: &ProjWeights) -> (MmvFamily, usize, usize) {
    match weights {
        ProjWeights::Q4K(w) => (MmvFamily::Q4K, w.in_features, w.out_rows),
        ProjWeights::Q6K(w) => (MmvFamily::Q6K, w.in_features, w.out_rows),
        ProjWeights::Q5K(w) => (MmvFamily::Q5K, w.in_features, w.out_rows),
    }
}

/// The rungs the draft ladder tries for one projection,
/// in ladder order, resolved from the same policy the
/// resident session resolves: the band routing table
/// ([`MmvBands`], narrowed by the global MMV ceiling)
/// for the MMV rung, the small-batch ceiling for the
/// K18 rung, and the chunked ceiling plus the matrix
/// threshold bound for the chunked rung. Every
/// expression here is the resident predicate's own
/// (`session::mmv_applies`, `session::small_batch_applies`,
/// `session::chunked_gemv_applies`) over the resolved
/// policy values, and [`prepare_proj`] walks exactly
/// this list, so the unit tests below pin the prepare
/// path's resolution, not a copy of it. A pure function
/// of the resolved values so the pin needs no device.
///
/// At shipped defaults the MMV ceiling is 16 (the
/// small and chunked ceilings stay 1), so the list
/// carries the MMV rung exactly where the band table
/// admits the batch and nothing else. With
/// `WGPU_COMPUTE_MMV_MAX_ROWS=1` every ceiling is
/// closed and the list is empty at every batch: the
/// GEMV form serves, byte-identical to the pre-ladder
/// draft.
#[allow(clippy::too_many_arguments)]
pub(crate) fn proj_candidates(
    bands: &MmvBands,
    mmv_ceiling: u32,
    small_max: u32,
    chunked_max: u32,
    family: MmvFamily,
    in_features: usize,
    out_rows: usize,
    batch: u32,
) -> Vec<ProjForm> {
    let mut forms = Vec::new();
    if bands.routes(
        mmv_ceiling,
        family,
        mmv_shape_of(in_features, out_rows),
        batch,
    ) {
        forms.push(ProjForm::Mmv);
    }
    if batch >= 2 && batch <= small_max {
        forms.push(ProjForm::Small);
    }
    if batch >= 2 && batch <= chunked_max && (batch as usize) < GEMM_MIN_ROWS {
        forms.push(ProjForm::Chunked);
    }
    forms
}

/// Try the MMV rung for one projection: the family's
/// register-streaming product over the f32 input rows
/// themselves, no quantize in front of it. `None` when
/// the prepare refuses the shape (logged by name): the
/// ladder continues. Applicability is the caller's
/// decision ([`proj_candidates`]); this is the prepare
/// half only, mirroring the resident ladder's
/// `try_mmv_*` bodies.
pub(crate) fn try_mmv_draft(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<DevCall> {
    let ctx = backend.context();
    match weights {
        ProjWeights::Q4K(w) => match backend.k19().prepare(ctx, w, input, output, batch) {
            Ok(c) => Some(DevCall::Mmv1(c)),
            Err(e) => {
                dbg_log!("mmv q4k refused at the product prepare: {e}; the ladder continues");
                None
            }
        },
        ProjWeights::Q6K(w) => match backend.k20().prepare(ctx, w, input, output, batch) {
            Ok(c) => Some(DevCall::Mmv2(c)),
            Err(e) => {
                dbg_log!("mmv q6k refused at the product prepare: {e}; the ladder continues");
                None
            }
        },
        ProjWeights::Q5K(w) => match backend.k21().prepare(ctx, w, input, output, batch) {
            Ok(c) => Some(DevCall::Mmv3(c)),
            Err(e) => {
                dbg_log!("mmv q5k refused at the product prepare: {e}; the ladder continues");
                None
            }
        },
    }
}

/// Try the K18 rung for one projection: the K12 plain
/// quantize of `input` feeding the family's K18
/// product. `None` when the device built no K18
/// pipeline for the family or a prepare refuses
/// (logged by name): the ladder continues.
pub(crate) fn try_small_draft(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<DevCall> {
    let ctx = backend.context();
    let (family, in_features, _) = proj_dims(weights);
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!(
                "small {} refused at the quantize prepare: {e}; the ladder continues",
                family.name()
            );
            return None;
        }
    };
    let product = match weights {
        ProjWeights::Q4K(w) => backend
            .k18_q4k()?
            .prepare(ctx, w, q8_qs, q8_ds, output, batch),
        ProjWeights::Q6K(w) => backend
            .k18_q6k()?
            .prepare(ctx, w, q8_qs, q8_ds, output, batch),
        ProjWeights::Q5K(w) => backend
            .k18_q5k()?
            .prepare(ctx, w, q8_qs, q8_ds, output, batch),
    };
    match product {
        Ok(mmq) => Some(DevCall::Small { quant, mmq }),
        Err(e) => {
            dbg_log!(
                "small {} refused at the product prepare: {e}; the ladder continues",
                family.name()
            );
            None
        }
    }
}

/// Try the chunked rung for one projection: the batch
/// served as one windowed GEMV dispatch per
/// power-of-two chunk ([`pow2_chunks`], the resident
/// ladder's own decomposition). `None` when a window
/// prepare refuses (logged by name): the ladder
/// continues to the whole-batch GEMV form.
pub(crate) fn try_chunked_draft(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<DevCall> {
    let ctx = backend.context();
    match weights {
        ProjWeights::Q4K(w) => {
            let mut calls = Vec::new();
            for (start, len) in pow2_chunks(batch) {
                match backend.k1().prepare_rows(ctx, w, input, output, start, len) {
                    Ok(c) => calls.push(c),
                    Err(e) => {
                        dbg_log!("chunked q4k refused at the window prepare: {e}; the gemv form serves it");
                        return None;
                    }
                }
            }
            Some(DevCall::Chunked1(calls))
        }
        ProjWeights::Q6K(w) => {
            let mut calls = Vec::new();
            for (start, len) in pow2_chunks(batch) {
                match backend.k2().prepare_rows(ctx, w, input, output, start, len) {
                    Ok(c) => calls.push(c),
                    Err(e) => {
                        dbg_log!("chunked q6k refused at the window prepare: {e}; the gemv form serves it");
                        return None;
                    }
                }
            }
            Some(DevCall::Chunked2(calls))
        }
        ProjWeights::Q5K(w) => {
            let mut calls = Vec::new();
            for (start, len) in pow2_chunks(batch) {
                match backend.k3().prepare_rows(ctx, w, input, output, start, len) {
                    Ok(c) => calls.push(c),
                    Err(e) => {
                        dbg_log!("chunked q5k refused at the window prepare: {e}; the gemv form serves it");
                        return None;
                    }
                }
            }
            Some(DevCall::Chunked3(calls))
        }
    }
}

/// Prepare one projection dispatch: the draft walks
/// the same ladder the resident session walks below
/// its matrix threshold. The register-streaming MMV
/// products serve first where the band routing table
/// admits the batch (the global
/// `WGPU_COMPUTE_MMV_MAX_ROWS` ceiling narrowed by the
/// per-(family, shape) cells of measured wins), the
/// K18 small-batch products behind them where the
/// small-batch ceiling admits it, the chunked GEMV
/// form behind those, and the plain K1/K2/K3 GEMV
/// last. The matrix forms are the one resident rung
/// the draft does not take: its row counts are block
/// and segment counts, and the MMQ forms' activation
/// quantization is a prefill tool (the module docs
/// carry the reasoning). Every form consumes the same
/// resident buffers, so the choice never changes the
/// chain's data layout, and a rung's prepare refusal
/// falls through to the next rung by name, never a
/// silent substitution inside a dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_proj(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    rows: usize,
    step: &'static str,
) -> Result<DevCall> {
    let ctx = backend.context();
    let batch = rows as u32;
    let (family, in_features, out_rows) = proj_dims(weights);
    let candidates = proj_candidates(
        backend.mmv_bands(),
        backend.mmv_max_rows(),
        backend.small_batch_max_rows(),
        backend.chunked_gemv_max_rows(),
        family,
        in_features,
        out_rows,
        batch,
    );
    if !candidates.contains(&ProjForm::Mmv) && batch >= 2 && batch <= backend.mmv_max_rows() {
        // The ceiling admits the batch but the band
        // cell excludes it: the mid-band cliff the
        // table exists to remove, logged by name like
        // the resident ladder logs it, so an A/B can
        // see the fall-throughs it is made of.
        let shape = mmv_shape_of(in_features, out_rows);
        dbg_log!(
            "mmv {} {} excludes batch {batch} (in {in_features}, out {out_rows}); \
             the ladder continues",
            family.name(),
            shape.name()
        );
    }
    for form in candidates {
        let call = match form {
            ProjForm::Mmv => try_mmv_draft(backend, weights, input, output, batch),
            ProjForm::Small => {
                try_small_draft(backend, weights, input, q8_qs, q8_ds, output, batch)
            }
            ProjForm::Chunked => try_chunked_draft(backend, weights, input, output, batch),
        };
        if let Some(call) = call {
            return Ok(call);
        }
    }
    match weights {
        ProjWeights::Q4K(w) => backend
            .k1()
            .prepare(ctx, w, input, output, batch)
            .map(DevCall::Proj1),
        ProjWeights::Q6K(w) => backend
            .k2()
            .prepare(ctx, w, input, output, batch)
            .map(DevCall::Proj2),
        ProjWeights::Q5K(w) => backend
            .k3()
            .prepare(ctx, w, input, output, batch)
            .map(DevCall::Proj3),
    }
    .map_err(|e| we(step, e))
}
