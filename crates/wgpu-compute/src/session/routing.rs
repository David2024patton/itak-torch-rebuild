use super::*;
use super::prefix::*;
use super::proj::*;

/// Choose the Q4_K MMQ product for an already-prepared
/// K12 quantize call: the coopmat product first when
/// the backend's coopmat switch is on (the K24 v2 form
/// when the backend's v2 selector is also on, the K23
/// v1 form behind it), then the wide
/// product (K15) when the batch is at or past the
/// backend's wide row threshold, then the K22
/// register-organization prototype when the backend's
/// K22 switch is on, then the K23 staging-repack
/// prototype when the backend's K23 switch is on, the
/// standard product (K13) behind all of them. The
/// standard rung itself serves in split-K form when the
/// backend's split-K config selects a factor of 2 or
/// more for the projection's shape (see
/// [`crate::compute::MMQ_SPLITK_ENV`]); the split is a
/// property of the standard product, not a rung above
/// the prototypes, so it never stacks on an unproven
/// form. At shipped defaults the coopmat rung leads the
/// ladder (its switch and selector both default on
/// since the wave20 verdict flip,
/// bench/coopmat-default-flip-2026-11-07.md) and the
/// opt-in prototype rungs behind it are skipped without
/// being consulted; on a device without a coopmat
/// pipeline the rung refuses by name here and the
/// ladder below serves exactly as it did before the
/// flip. The standard rung itself serves in split or
/// unsplit form per the backend's split-K config
/// (shipped default fixed factor 4).
/// `None` when no pipeline
/// exists or every prepare refuses: the caller then
/// takes the GEMM form. Every refusal is logged by name;
/// the choice is made here, at plan-build time, and
/// never substitutes inside a dispatch. All the MMQ
/// projection forms (plain, gated, SwiGLU) share this
/// product choice: the activation transform lives in the
/// quantize call they hand over, upstream of the
/// product, so the ladder is one code path per family.
pub(crate) fn mmq_product_q4k(
    backend: &WgpuCompute,
    weights: &K1Weights,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
    quant: Option<K12QuantCall>,
) -> Option<ProjCall> {
    let ctx = backend.context();
    if backend.coopmat() {
        if backend.coopmat_v2() {
            match backend.k24_coopmat() {
                Some(k24) => match k24.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                    Ok(mmq) => return Some(ProjCall::MmqCoopmatV2Q4K { quant, mmq }),
                    Err(e) => {
                        dbg_log!(
                            "mmq coopmat v2 q4k refused at the product prepare: {e}; \
                             the v1 coopmat form serves it"
                        );
                    }
                },
                None => {
                    dbg_log!(
                        "mmq coopmat v2 q4k selected by env but no coopmat v2 pipeline \
                         exists on this device (stock device, or a bridged device \
                         failing the kernel's gates); the v1 coopmat form serves it"
                    );
                }
            }
        }
        match backend.k23_coopmat() {
            Some(k23) => match k23.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                Ok(mmq) => return Some(ProjCall::MmqCoopmatQ4K { quant, mmq }),
                Err(e) => {
                    dbg_log!(
                        "mmq coopmat q4k refused at the product prepare: {e}; \
                         the standard ladder serves it"
                    );
                }
            },
            None => {
                dbg_log!(
                    "mmq coopmat q4k requested by env but no coopmat pipeline exists \
                     on this device (stock device, or a bridged device failing the \
                     kernel's gates); the standard ladder serves it"
                );
            }
        }
    }
    if batch >= backend.wide_min_rows() {
        if let Some(wide) = backend.k15() {
            match wide.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                Ok(mmq) => return Some(ProjCall::MmqWideQ4K { quant, mmq }),
                Err(e) => {
                    dbg_log!(
                        "mmq wide q4k refused at the product prepare: {e}; \
                         the standard mmq form serves it"
                    );
                }
            }
        }
    }
    if backend.k22_mmq() {
        if let Some(k22) = backend.k22() {
            match k22.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                Ok(mmq) => return Some(ProjCall::MmqK22Q4K { quant, mmq }),
                Err(e) => {
                    dbg_log!(
                        "mmq k22 q4k refused at the product prepare: {e}; \
                         the standard mmq form serves it"
                    );
                }
            }
        }
    }
    if backend.k23_mmq() {
        if let Some(k23) = backend.k23() {
            match k23.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                Ok(mmq) => return Some(ProjCall::MmqK23Q4K { quant, mmq }),
                Err(e) => {
                    dbg_log!(
                        "mmq k23 q4k refused at the product prepare: {e}; \
                         the standard mmq form serves it"
                    );
                }
            }
        }
    }
    let mmq = backend.k13()?;
    let tiles = (weights.out_rows as u64).div_ceil(u64::from(mmq.shape().tile_n)) as u32;
    let splits = backend.mmq_splitk_factor_for(tiles, (weights.in_features / 256) as u32);
    if splits >= 2 {
        match mmq.prepare_split(ctx, weights, q8_qs, q8_ds, output, batch, splits) {
            Ok(mmq) => return Some(ProjCall::MmqSplitQ4K { quant, mmq }),
            Err(e) => {
                dbg_log!(
                    "mmq split q4k refused at the product prepare: {e}; \
                     the unsplit product serves it"
                );
            }
        }
    }
    match mmq.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
        Ok(mmq) => Some(ProjCall::MmqQ4K { quant, mmq }),
        Err(e) => {
            dbg_log!("mmq q4k refused at the product prepare: {e}; the gemm form serves it");
            None
        }
    }
}

/// Choose the Q6_K MMQ product for an already-prepared
/// K12 quantize call: the wide product (K16) first past
/// the wide row threshold, the standard product (K14)
/// behind it. See [`mmq_product_q4k`] for the contract.
pub(crate) fn mmq_product_q6k(
    backend: &WgpuCompute,
    weights: &K2Weights,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
    quant: Option<K12QuantCall>,
) -> Option<ProjCall> {
    let ctx = backend.context();
    if batch >= backend.wide_min_rows() {
        if let Some(wide) = backend.k16() {
            match wide.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
                Ok(mmq) => return Some(ProjCall::MmqWideQ6K { quant, mmq }),
                Err(e) => {
                    dbg_log!(
                        "mmq wide q6k refused at the product prepare: {e}; \
                         the standard mmq form serves it"
                    );
                }
            }
        }
    }
    let mmq = backend.k14()?;
    let tiles = (weights.out_rows as u64).div_ceil(u64::from(mmq.shape().tile_n)) as u32;
    let splits = backend.mmq_splitk_factor_for(tiles, (weights.in_features / 256) as u32);
    if splits >= 2 {
        match mmq.prepare_split(ctx, weights, q8_qs, q8_ds, output, batch, splits) {
            Ok(mmq) => return Some(ProjCall::MmqSplitQ6K { quant, mmq }),
            Err(e) => {
                dbg_log!(
                    "mmq split q6k refused at the product prepare: {e}; \
                     the unsplit product serves it"
                );
            }
        }
    }
    match mmq.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
        Ok(mmq) => Some(ProjCall::MmqQ6K { quant, mmq }),
        Err(e) => {
            dbg_log!("mmq q6k refused at the product prepare: {e}; the gemm form serves it");
            None
        }
    }
}

/// One layer stage's shared K12 quantize of the layer's
/// `h` activation, and the scratch pair it lands in.
///
/// A layer reads the same `h` content through several
/// projections in one stage: the attention stage (the QKV
/// batch, or Q, K, V separately, plus the separate V of a
/// partial batch and a separate gate projection) all read
/// the `h` the attention norm produced, and the FFN stage
/// (the gate+up pair, or gate and up separately) reads the
/// `h` the post-attention chain produced. Every one of
/// those projections, in MMQ form, used to prepare its own
/// K12 plain quantize of that identical buffer at the
/// identical batch and width: the same kernel over the
/// same bytes, so the outputs were the same bytes computed
/// again. The share prepares the quantize ONCE per stage,
/// into the plan's dedicated pair (`Scratch::q8h_qs` /
/// `Scratch::q8h_ds`, kept apart from the general pair so
/// no single-consumer quantize can clobber it mid-stage),
/// and each member product binds that pair and carries no
/// quantize of its own: byte-identical by construction,
/// because the member products read exactly the bytes
/// their own quantize dispatches would have written.
///
/// The two stages are two shares over two different `h`
/// contents (the post-attention chain rewrites `h` between
/// them); they reuse the one dedicated pair in turn, which
/// is safe because every attention-stage product is encoded
/// before the FFN stage's quantize (the gate projection,
/// the attention stage's last consumer, opens the
/// post-attention encode, ahead of the chain that produces
/// the FFN stage's `h`).
///
/// A projection joins only when its input width matches
/// the width the share was prepared at; a mismatched width
/// keeps its own quantize over the general pair, exactly
/// as before the share existed. The share's call is
/// prepared lazily by its first member and installed only
/// when that member's product also prepares: a member
/// whose product refuses falls back to the GEMM form with
/// the share untouched.
#[derive(Debug)]
pub(crate) struct HShare<'a> {
    /// The shared quantized activations (the dedicated
    /// pair's packed int8 words).
    pub(crate) qs: &'a wgpu::Buffer,
    /// The shared quantized scales, beside [`HShare::qs`].
    pub(crate) ds: &'a wgpu::Buffer,
    /// The shared quantize call, once the first member has
    /// installed it.
    pub(crate) call: Option<K12QuantCall>,
    /// The input width the share quantizes at, set with
    /// the call.
    pub(crate) in_features: Option<usize>,
    /// Projections riding the share (their products bind
    /// the pair and record no quantize of their own).
    pub(crate) members: usize,
}

impl<'a> HShare<'a> {
    /// A fresh share over the plan's dedicated pair.
    pub(crate) fn new(qs: &'a wgpu::Buffer, ds: &'a wgpu::Buffer) -> Self {
        HShare {
            qs,
            ds,
            call: None,
            in_features: None,
            members: 0,
        }
    }

    /// Whether `in_features` may ride this share: the
    /// width is unset (no member yet) or matches the width
    /// the share quantizes at.
    pub(crate) fn admits(&self, in_features: usize) -> bool {
        self.in_features.is_none() || self.in_features == Some(in_features)
    }

    /// Dispatches the share contributes to the layer: one
    /// when at least one member rides it, none otherwise.
    pub(crate) fn dispatches(&self) -> u64 {
        u64::from(self.call.is_some())
    }
}

/// Try the MMQ form of a plain Q4_K projection: the K12
/// plain quantize of `input` feeding the product
/// [`mmq_product_q4k`] chooses. `None` (with the refusal
/// logged by name) when the device built no MMQ pipeline
/// or a prepare refuses the shape: the caller then takes
/// the GEMM form. This is the fallback ladder's
/// composition step, at plan-build time; it never
/// substitutes inside a dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_mmq_q4k(
    backend: &WgpuCompute,
    weights: &K1Weights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
    share: Option<&mut HShare<'_>>,
) -> Option<ProjCall> {
    if backend.k13().is_none() && backend.k15().is_none() {
        return None;
    }
    let ctx = backend.context();
    if let Some(share) = share {
        if share.admits(weights.in_features) {
            // The shared form: the product binds the
            // share's pair and carries no quantize; the
            // share's quantize is prepared now if this is
            // its first member, but installed only when
            // the product prepares too, so a refusal here
            // leaves the share exactly as it was and the
            // caller takes the GEMM form.
            let mut fresh = None;
            if share.call.is_none() {
                match backend.k12().prepare(
                    ctx,
                    input,
                    share.qs,
                    share.ds,
                    batch,
                    weights.in_features,
                ) {
                    Ok(q) => fresh = Some(q),
                    Err(e) => {
                        dbg_log!(
                            "mmq q4k refused at the shared quantize prepare: {e}; \
                             the gemm form serves it"
                        );
                        return None;
                    }
                }
            }
            let call = mmq_product_q4k(backend, weights, share.qs, share.ds, output, batch, None)?;
            if share.call.is_none() {
                share.call = fresh.take();
                share.in_features = Some(weights.in_features);
            }
            share.members += 1;
            return Some(call);
        }
        // A width the share does not quantize at never
        // joins it: the projection keeps its own quantize
        // over the general pair, below.
    }
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, weights.in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!("mmq q4k refused at the quantize prepare: {e}; the gemm form serves it");
            return None;
        }
    };
    mmq_product_q4k(backend, weights, q8_qs, q8_ds, output, batch, Some(quant))
}

/// Try the MMQ form of a plain Q6_K projection (K12 plain
/// quantize feeding the product [`mmq_product_q6k`]
/// chooses). See [`try_mmq_q4k`] for the fallback
/// contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_mmq_q6k(
    backend: &WgpuCompute,
    weights: &K2Weights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
    share: Option<&mut HShare<'_>>,
) -> Option<ProjCall> {
    if backend.k14().is_none() && backend.k16().is_none() {
        return None;
    }
    let ctx = backend.context();
    if let Some(share) = share {
        if share.admits(weights.in_features) {
            // The shared form, as in [`try_mmq_q4k`].
            let mut fresh = None;
            if share.call.is_none() {
                match backend.k12().prepare(
                    ctx,
                    input,
                    share.qs,
                    share.ds,
                    batch,
                    weights.in_features,
                ) {
                    Ok(q) => fresh = Some(q),
                    Err(e) => {
                        dbg_log!(
                            "mmq q6k refused at the shared quantize prepare: {e}; \
                             the gemm form serves it"
                        );
                        return None;
                    }
                }
            }
            let call = mmq_product_q6k(backend, weights, share.qs, share.ds, output, batch, None)?;
            if share.call.is_none() {
                share.call = fresh.take();
                share.in_features = Some(weights.in_features);
            }
            share.members += 1;
            return Some(call);
        }
    }
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, weights.in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!("mmq q6k refused at the quantize prepare: {e}; the gemm form serves it");
            return None;
        }
    };
    mmq_product_q6k(backend, weights, q8_qs, q8_ds, output, batch, Some(quant))
}

/// Whether `batch` sits in the small-batch band the
/// backend's config enables: 2 rows up to the resolved
/// `small_batch_max_rows` threshold (default 1, which
/// enables nothing). The kernel's own cap
/// ([`crate::kernels::k18_small_batch::SMALL_MAX_BATCH`])
/// bounds the band from above at prepare.
pub(crate) fn small_batch_applies(backend: &WgpuCompute, batch: u32) -> bool {
    batch >= 2 && batch <= backend.small_batch_max_rows()
}

/// Whether the register-streaming product for
/// `family` serves a projection of shape
/// (`in_features` x `out_rows`) at `batch` rows: the
/// backend's routing table
/// ([`WgpuCompute::mmv_routes`]) admits the batch
/// only under the global ceiling (2 rows up to the
/// resolved `mmv_max_rows`, shipped default 16, the
/// kernels' full band since the 2026-11-06 flip) AND
/// inside the (family, shape) cell of
/// measured wins from the 2026-11-06 sweep
/// (bench/mmv-band-routing-2026-11-06.md). A batch
/// the ceiling admits but the cell excludes is the
/// mid-band cliff the table exists to remove; it is
/// logged by name so an A/B can see the fall-throughs
/// it is made of, and the ladder continues exactly
/// as it did before the table existed. The kernels'
/// own band ([`crate::kernels::k19_q4k_mmv::MMV_MIN_BATCH`]
/// ..=[`crate::kernels::k19_q4k_mmv::MMV_MAX_BATCH`],
/// the same constants in every family module) still
/// bounds every cell at prepare.
pub(crate) fn mmv_applies(
    backend: &WgpuCompute,
    family: MmvFamily,
    in_features: usize,
    out_rows: usize,
    batch: u32,
) -> bool {
    let shape = mmv_shape_of(in_features, out_rows);
    if backend.mmv_routes(family, shape, batch) {
        return true;
    }
    if batch >= 2 && batch <= backend.mmv_max_rows() {
        dbg_log!(
            "mmv {} {} excludes batch {batch} (in {in_features}, out {out_rows}); \
             the ladder continues",
            family.name(),
            shape.name()
        );
    }
    false
}

/// The MMV band's arithmetic over a resolved threshold:
/// 2 rows up to `max_rows`. Factored out of
/// [`mmv_applies`] so the band half of the gate the
/// finish form consults (the head's K21F rung, which
/// has no (family, shape) cell in the routing table)
/// is testable without a device, in this module's
/// pure-test idiom.
pub(crate) fn mmv_band_admits(max_rows: u32, batch: u32) -> bool {
    batch >= 2 && batch <= max_rows
}

/// Whether the K21F finish form may serve the block
/// head at `batch`: BOTH halves of its gate must
/// admit. The first half is the route's own switch
/// ([`WgpuCompute::k21f_head`], resolved at
/// construction from `WGPU_COMPUTE_K21F_HEAD`: on by
/// default since the wave18 retest met the guard's
/// reopen criterion, off only on the explicit `0` or
/// a fail-closed unrecognized value; the switch was
/// added, default off, after the 2026-11-07
/// defaults-confirmation identity failure; see
/// bench/k21f-default-guard-2026-11-07.md and
/// bench/k21f-retest-2026-11-07.md). The
/// second half is the shared MMV band's admission
/// ([`mmv_band_admits`] over the resolved
/// `mmv_max_rows`): opening the shared ceiling for
/// the plain MMV products must never by itself open
/// the head route; the route's own switch position
/// is always consulted too. Factored as a pure
/// function over the two resolved values so the
/// combined gate is unit-pinnable without a device.
pub(crate) fn k21f_head_admits(head_switch: bool, max_rows: u32, batch: u32) -> bool {
    head_switch && mmv_band_admits(max_rows, batch)
}

/// Try the K19 register-streaming form of a plain Q4_K
/// projection: one dispatch over the f32 input rows
/// themselves, no quantize in front of it. `None` when
/// the batch is outside the configured band or the
/// prepare refuses the shape (logged by name): the
/// caller then continues down the ladder. This is the
/// fallback ladder's composition step, at plan-build
/// time; it never substitutes inside a dispatch.
pub(crate) fn try_mmv_q4k(
    backend: &WgpuCompute,
    weights: &K1Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !mmv_applies(
        backend,
        MmvFamily::Q4K,
        weights.in_features,
        weights.out_rows,
        batch,
    ) {
        return None;
    }
    match backend
        .k19()
        .prepare(backend.context(), weights, input, output, batch)
    {
        Ok(c) => Some(ProjCall::MmvQ4K(c)),
        Err(e) => {
            dbg_log!("mmv q4k refused at the product prepare: {e}; the ladder continues");
            None
        }
    }
}

/// Try the K20 register-streaming form of a plain Q6_K
/// projection: one dispatch over the f32 input rows
/// themselves, no quantize in front of it. `None` when
/// the batch is outside the configured band or the
/// prepare refuses the shape (logged by name): the
/// caller then continues down the ladder. This is the
/// fallback ladder's composition step, at plan-build
/// time; it never substitutes inside a dispatch.
pub(crate) fn try_mmv_q6k(
    backend: &WgpuCompute,
    weights: &K2Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !mmv_applies(
        backend,
        MmvFamily::Q6K,
        weights.in_features,
        weights.out_rows,
        batch,
    ) {
        return None;
    }
    match backend
        .k20()
        .prepare(backend.context(), weights, input, output, batch)
    {
        Ok(c) => Some(ProjCall::MmvQ6K(c)),
        Err(e) => {
            dbg_log!("mmv q6k refused at the product prepare: {e}; the ladder continues");
            None
        }
    }
}

/// Try the K18 small-batch form of a plain Q4_K
/// projection: the K12 plain quantize of `input`
/// feeding the K18 product. `None` when the batch is
/// outside the configured band, the device built no
/// K18 Q4_K pipeline, or a prepare refuses the shape
/// (logged by name): the caller then takes the GEMV
/// form. This is the fallback ladder's composition
/// step, at plan-build time; it never substitutes
/// inside a dispatch.
pub(crate) fn try_small_q4k(
    backend: &WgpuCompute,
    weights: &K1Weights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !small_batch_applies(backend, batch) {
        return None;
    }
    let small = backend.k18_q4k()?;
    let ctx = backend.context();
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, weights.in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!("small q4k refused at the quantize prepare: {e}; the gemv form serves it");
            return None;
        }
    };
    match small.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
        Ok(mmq) => Some(ProjCall::SmallQ4K { quant, mmq }),
        Err(e) => {
            dbg_log!("small q4k refused at the product prepare: {e}; the gemv form serves it");
            None
        }
    }
}

/// Try the K18 small-batch form of a plain Q6_K
/// projection. See [`try_small_q4k`] for the contract.
pub(crate) fn try_small_q6k(
    backend: &WgpuCompute,
    weights: &K2Weights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !small_batch_applies(backend, batch) {
        return None;
    }
    let small = backend.k18_q6k()?;
    let ctx = backend.context();
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, weights.in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!("small q6k refused at the quantize prepare: {e}; the gemv form serves it");
            return None;
        }
    };
    match small.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
        Ok(mmq) => Some(ProjCall::SmallQ6K { quant, mmq }),
        Err(e) => {
            dbg_log!("small q6k refused at the product prepare: {e}; the gemv form serves it");
            None
        }
    }
}

/// Try the K18 small-batch form of a plain Q5_K
/// projection. See [`try_small_q4k`] for the contract.
pub(crate) fn try_small_q5k(
    backend: &WgpuCompute,
    weights: &K3Weights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !small_batch_applies(backend, batch) {
        return None;
    }
    let small = backend.k18_q5k()?;
    let ctx = backend.context();
    let quant = match backend
        .k12()
        .prepare(ctx, input, q8_qs, q8_ds, batch, weights.in_features)
    {
        Ok(q) => q,
        Err(e) => {
            dbg_log!("small q5k refused at the quantize prepare: {e}; the gemv form serves it");
            return None;
        }
    };
    match small.prepare(ctx, weights, q8_qs, q8_ds, output, batch) {
        Ok(mmq) => Some(ProjCall::SmallQ5K { quant, mmq }),
        Err(e) => {
            dbg_log!("small q5k refused at the product prepare: {e}; the gemv form serves it");
            None
        }
    }
}

/// Whether `batch` sits in the chunked-GEMV band the
/// backend's config enables: 2 rows up to the resolved
/// `chunked_gemv_max_rows` threshold (default 1, which
/// enables nothing), and below [`GEMM_MIN_ROWS`], where
/// the matrix forms own the ladder.
pub(crate) fn chunked_gemv_applies(backend: &WgpuCompute, batch: u32) -> bool {
    batch >= 2 && batch <= backend.chunked_gemv_max_rows() && (batch as usize) < GEMM_MIN_ROWS
}

/// Decompose `batch` into power-of-two row chunks,
/// largest first, as `(start, len)` pairs in row order:
/// 7 decomposes to `[(0, 4), (4, 2), (6, 1)]`. Every
/// chunk's row count is a power of two: the counts the
/// published strix-llama.cpp RADV report found scaling
/// through the small-batch path, where arbitrary counts
/// (3, 5, 6) ran several times slower than 1, 2, 4 (see
/// bench/chunked-gemv-2026-11-05.md). A power-of-two
/// batch decomposes to itself, one chunk.
pub(crate) fn pow2_chunks(batch: u32) -> Vec<(u32, u32)> {
    let mut chunks = Vec::new();
    let mut start = 0u32;
    let mut rest = batch;
    while rest > 0 {
        let len = 1u32 << (31 - rest.leading_zeros());
        chunks.push((start, len));
        start += len;
        rest -= len;
    }
    chunks
}

/// Try the chunked GEMV form of a plain Q4_K projection:
/// the batch served as one windowed K1 dispatch per
/// power-of-two chunk (see [`pow2_chunks`]), instead of
/// one dispatch at the batch's own count. `None` when
/// the batch is outside the configured band or a window
/// prepare refuses (logged by name): the caller then
/// takes the whole-batch GEMV form. This is the fallback
/// ladder's composition step, at plan-build time; it
/// never substitutes inside a dispatch. The form
/// prepares no quantize: like every GEMV form it reads
/// the resident activation rows directly, so the
/// quantize-once sharing the quantized forms ride is
/// neither duplicated nor disturbed by chunking.
pub(crate) fn try_chunked_q4k(
    backend: &WgpuCompute,
    weights: &K1Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !chunked_gemv_applies(backend, batch) {
        return None;
    }
    let ctx = backend.context();
    let mut calls = Vec::new();
    for (start, len) in pow2_chunks(batch) {
        match backend
            .k1()
            .prepare_rows(ctx, weights, input, output, start, len)
        {
            Ok(c) => calls.push(c),
            Err(e) => {
                dbg_log!("chunked q4k refused at the window prepare: {e}; the gemv form serves it");
                return None;
            }
        }
    }
    Some(ProjCall::ChunkedQ4K(calls))
}

/// Try the chunked GEMV form of a plain Q6_K
/// projection. See [`try_chunked_q4k`] for the contract.
pub(crate) fn try_chunked_q6k(
    backend: &WgpuCompute,
    weights: &K2Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !chunked_gemv_applies(backend, batch) {
        return None;
    }
    let ctx = backend.context();
    let mut calls = Vec::new();
    for (start, len) in pow2_chunks(batch) {
        match backend
            .k2()
            .prepare_rows(ctx, weights, input, output, start, len)
        {
            Ok(c) => calls.push(c),
            Err(e) => {
                dbg_log!("chunked q6k refused at the window prepare: {e}; the gemv form serves it");
                return None;
            }
        }
    }
    Some(ProjCall::ChunkedQ6K(calls))
}

/// Try the chunked GEMV form of a plain Q5_K
/// projection. See [`try_chunked_q4k`] for the contract.
pub(crate) fn try_chunked_q5k(
    backend: &WgpuCompute,
    weights: &K3Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !chunked_gemv_applies(backend, batch) {
        return None;
    }
    let ctx = backend.context();
    let mut calls = Vec::new();
    for (start, len) in pow2_chunks(batch) {
        match backend
            .k3()
            .prepare_rows(ctx, weights, input, output, start, len)
        {
            Ok(c) => calls.push(c),
            Err(e) => {
                dbg_log!("chunked q5k refused at the window prepare: {e}; the gemv form serves it");
                return None;
            }
        }
    }
    Some(ProjCall::ChunkedQ5K(calls))
}

/// Try the K21 register-streaming form of a plain
/// Q5_K projection: the f32 input feeds the product
/// directly, no quantize dispatch. `None` when the
/// batch is outside the configured band or the
/// prepare refuses the shape (logged by name): the
/// caller then continues down the ladder. This is the
/// fallback ladder's composition step, at plan-build
/// time; it never substitutes inside a dispatch.
pub(crate) fn try_mmv_q5k(
    backend: &WgpuCompute,
    weights: &K3Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
) -> Option<ProjCall> {
    if !mmv_applies(
        backend,
        MmvFamily::Q5K,
        weights.in_features,
        weights.out_rows,
        batch,
    ) {
        return None;
    }
    let ctx = backend.context();
    match backend.k21().prepare(ctx, weights, input, output, batch) {
        Ok(c) => Some(ProjCall::MmvQ5K(c)),
        Err(e) => {
            dbg_log!("mmv q5k refused at the product prepare: {e}; the ladder continues");
            None
        }
    }
}

/// Try the K21F finish-carrying form of a Q5_K head
/// projection: K21's register-streaming product with
/// K3's fused finish at its store, the finish request
/// (`mode`, `scale`, `cap`) forwarded to the prepare
/// verbatim, exactly as the head site hands it to
/// K3's `prepare_with_finish`. `None` when the
/// route's own head switch is off (the explicit `0`
/// position, or a fail-closed unrecognized value;
/// the shipped default is on; [`k21f_head_admits`]),
/// when the batch is outside the shared band, or
/// when the prepare
/// refuses the shape or the finish (logged by name):
/// the head site then prepares the K3 fused call it
/// builds today, so a refusal changes the product
/// engine never and the finish not at all. Batch 1
/// never reaches the prepare (the band half of the
/// gate refuses it), so the standard head, batch 1
/// by construction, stays K3's. This is the fallback
/// ladder's composition step, at plan-build time; it
/// never substitutes inside a dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_mmv_q5k_finish(
    backend: &WgpuCompute,
    weights: &K3Weights,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: u32,
    mode: u32,
    scale: f32,
    cap: f32,
) -> Option<ProjCall> {
    if !k21f_head_admits(backend.k21f_head(), backend.mmv_max_rows(), batch) {
        return None;
    }
    let ctx = backend.context();
    match backend
        .k21_finish()
        .prepare_with_finish(ctx, weights, input, output, batch, mode, scale, cap)
    {
        Ok(c) => Some(ProjCall::MmvQ5KFinish(c)),
        Err(e) => {
            dbg_log!(
                "mmv q5k finish refused at the product prepare: {e}; \
                 the k3 fused form serves it"
            );
            None
        }
    }
}

/// Prepare one projection dispatch over resident buffers.
/// At chunk sizes past [`GEMM_MIN_ROWS`] the Q4_K and Q6_K
/// families dispatch through the matrix-matrix forms: the
/// MMQ pair when the backend built it, the GEMM kernels
/// (K10/K11) behind them when it built those; below the
/// threshold, and for Q5_K (the one-row head) at any size,
/// the GEMV kernels run. Three rungs sit between those:
/// in the register-streaming band (2 rows up to the
/// backend's configured `mmv_max_rows`, shipped open
/// at 16 and narrowed by the band table),
/// the MMV register-streaming products serve their
/// families first in that family's ladder when its band
/// is open and the (family, shape) cell of the
/// measured-win routing table admits the batch (K19 for
/// Q4_K, K20 for Q6_K, K21 for Q5_K;
/// bench/mmv-band-routing-2026-11-06.md);
/// the register-streaming form is the band's structural
/// challenger, and the A/B should not be confounded; see
/// bench/mmv-prototype-2026-11-05.md,
/// bench/mmv-q6k-2026-11-05.md and
/// bench/mmv-q5k-2026-11-05.md); behind them, in the
/// small-batch band (2 rows up to the backend's
/// configured `small_batch_max_rows`, shipped off), the
/// K18 small-batch products serve all three families
/// when the backend built them; and in the chunked band
/// (2 rows up to the backend's configured
/// `chunked_gemv_max_rows`, shipped off), the GEMV
/// kernels themselves serve the batch as several
/// windowed dispatches at power-of-two row counts (the
/// chunked GEMV form), tried after K18 and before the
/// single whole-batch GEMV dispatch. So each family's
/// ladder reads: MMV, then K18, then chunked, then the
/// single whole-batch GEMV dispatch. Every form
/// consumes the same resident buffers, so the choice
/// never changes the chain's data layout. `share` is the layer stage's
/// shared `h` quantize (see [`HShare`]) when this
/// projection reads the layer's `h`, and `None` for every
/// other input: the GEMV and GEMM forms never consult
/// it, since they quantize nothing, and neither do the
/// K18 forms, which prepare their own quantize exactly
/// as the MMQ forms did before the share existed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_proj(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: usize,
    step: &'static str,
    share: Option<&mut HShare<'_>>,
) -> Result<ProjCall> {
    let ctx = backend.context();
    let matrix = batch >= GEMM_MIN_ROWS;
    let batch = batch as u32;
    match weights {
        ProjWeights::Q4K(w) => {
            if matrix {
                if let Some(c) = try_mmq_q4k(backend, w, input, q8_qs, q8_ds, output, batch, share)
                {
                    return Ok(c);
                }
                if let Some(g) = backend.k10() {
                    return g
                        .prepare(ctx, w, input, output, batch)
                        .map(ProjCall::GemmQ4K)
                        .map_err(|e| we(e, step));
                }
            }
            if let Some(c) = try_mmv_q4k(backend, w, input, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_small_q4k(backend, w, input, q8_qs, q8_ds, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_chunked_q4k(backend, w, input, output, batch) {
                return Ok(c);
            }
            backend
                .k1()
                .prepare(ctx, w, input, output, batch)
                .map(ProjCall::Q4K)
                .map_err(|e| we(e, step))
        }
        ProjWeights::Q6K(w) => {
            if matrix {
                if let Some(c) = try_mmq_q6k(backend, w, input, q8_qs, q8_ds, output, batch, share)
                {
                    return Ok(c);
                }
                if let Some(g) = backend.k11() {
                    return g
                        .prepare(ctx, w, input, output, batch)
                        .map(ProjCall::GemmQ6K)
                        .map_err(|e| we(e, step));
                }
            }
            if let Some(c) = try_mmv_q6k(backend, w, input, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_small_q6k(backend, w, input, q8_qs, q8_ds, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_chunked_q6k(backend, w, input, output, batch) {
                return Ok(c);
            }
            backend
                .k2()
                .prepare(ctx, w, input, output, batch)
                .map(ProjCall::Q6K)
                .map_err(|e| we(e, step))
        }
        ProjWeights::Q5K(w) => {
            if let Some(c) = try_mmv_q5k(backend, w, input, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_small_q5k(backend, w, input, q8_qs, q8_ds, output, batch) {
                return Ok(c);
            }
            if let Some(c) = try_chunked_q5k(backend, w, input, output, batch) {
                return Ok(c);
            }
            backend
                .k3()
                .prepare(ctx, w, input, output, batch)
                .map(ProjCall::Q5K)
                .map_err(|e| we(e, step))
        }
    }
}

/// Whether any rung of the plain-projection ladder below
/// the matrix forms would serve a projection of `family`
/// at (`in_features` x `out_rows`) and `batch`: the
/// band-routed MMV product, the K18 small-batch product
/// (when the device built the family's pipeline), or the
/// chunked GEMV form. The fused-activation prepares
/// ([`prepare_gated_proj`], [`prepare_swiglu_proj`])
/// consult this before decomposing into a K7
/// materialization plus a plain [`prepare_proj`]: when no
/// rung admits the batch, the ladder's answer is the
/// plain GEMV product, and the fused form is that same
/// product with the activation folded in, in one dispatch
/// instead of two, so the fused form serves it and
/// nothing changes. At shipped defaults the MMV rung is
/// open inside its measured cells, so this is true
/// exactly where the band table admits the batch (the
/// K18 and chunked rungs stay closed); with the MMV
/// ceiling set to 1 every rung is closed, this is false
/// at every batch, and the fused forms serve everything,
/// exactly as before routing.
pub(crate) fn routed_rung_admits(
    backend: &WgpuCompute,
    family: MmvFamily,
    in_features: usize,
    out_rows: usize,
    batch: u32,
) -> bool {
    if mmv_applies(backend, family, in_features, out_rows, batch) {
        return true;
    }
    if small_batch_applies(backend, batch) {
        let built = match family {
            MmvFamily::Q4K => backend.k18_q4k().is_some(),
            MmvFamily::Q6K => backend.k18_q6k().is_some(),
            MmvFamily::Q5K => backend.k18_q5k().is_some(),
        };
        if built {
            return true;
        }
    }
    chunked_gemv_applies(backend, batch)
}

/// The product half of a routed fused-activation
/// projection: a plain [`prepare_proj`] over the
/// materialized activation rows in `act`, when the batch
/// sits below the matrix forms and a rung below them
/// admits it (see [`routed_rung_admits`]). `None` when
/// the fused form serves instead: the batch is out of
/// the routed range, no rung admits it, or the ladder's
/// prepare refuses (logged by name), in which case the
/// fused form is the floor and serves the projection
/// exactly as it did before routing existed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_product(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    family: MmvFamily,
    in_features: usize,
    out_rows: usize,
    act: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    batch: usize,
    step: &'static str,
    what: &'static str,
) -> Option<ProjCall> {
    if !(2..GEMM_MIN_ROWS).contains(&batch) {
        return None;
    }
    if !routed_rung_admits(backend, family, in_features, out_rows, batch as u32) {
        return None;
    }
    match prepare_proj(
        backend, weights, act, q8_qs, q8_ds, output, batch, step, None,
    ) {
        Ok(proj) => Some(proj),
        Err(e) => {
            dbg_log!("routed {what} refused at the ladder prepare: {e}; the fused form serves it");
            None
        }
    }
}

/// Prepare the gated output projection (a Q4_K projection
/// whose activation is the attention rows gated by a second
/// stream): on chunk plans past [`GEMM_MIN_ROWS`], the MMQ
/// form (the gated K12 quantize feeding the product
/// [`mmq_product_q4k`] chooses: the wide K15 form past the
/// wide row threshold, the standard K13 form behind it)
/// when the backend built it, the GEMM's gated form behind
/// it, K1's gated form otherwise. Below the matrix forms,
/// when a rung of the plain ladder admits the batch and
/// the caller supplies a materialization buffer
/// (`act_out`), the routed form: K7's strided gate
/// materializes the activation and a plain
/// [`prepare_proj`] computes the product (see
/// [`routed_product`]). The geometry contract is the
/// same [`K1ActGeom`] in every form.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_gated_proj(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input_a: &wgpu::Buffer,
    input_b: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    act_out: Option<&wgpu::Buffer>,
    batch: usize,
    geom: &K1ActGeom,
    step: &'static str,
) -> Result<ProjCall> {
    let ctx = backend.context();
    let ProjWeights::Q4K(w) = weights else {
        return Err(GlimmerError::StepFailed {
            step,
            detail: "the gated output projection is a Q4_K form; \
                     other families keep the trait composition"
                .to_string(),
        });
    };
    if batch >= GEMM_MIN_ROWS {
        if backend.k13().is_some() || backend.k15().is_some() {
            let quant = backend.k12_gated().prepare_act(
                ctx,
                input_a,
                input_b,
                q8_qs,
                q8_ds,
                batch as u32,
                w.in_features,
                geom,
            );
            match quant {
                Ok(quant) => {
                    if let Some(c) =
                        mmq_product_q4k(backend, w, q8_qs, q8_ds, output, batch as u32, Some(quant))
                    {
                        return Ok(c);
                    }
                }
                Err(e) => {
                    dbg_log!(
                        "mmq gated q4k refused at the quantize prepare: {e}; \
                         the gemm form serves it"
                    );
                }
            }
        }
        if let Some(g) = backend.k10_gated() {
            return g
                .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
                .map(ProjCall::GemmQ4K)
                .map_err(|e| we(e, step));
        }
    }
    if let Some(act) = act_out {
        if let Some(proj) = routed_product(
            backend,
            weights,
            MmvFamily::Q4K,
            w.in_features,
            w.out_rows,
            act,
            q8_qs,
            q8_ds,
            output,
            batch,
            step,
            "gated q4k",
        ) {
            let act_call = backend.k7().prepare_gate_strided(
                ctx,
                input_a,
                input_b,
                act,
                batch,
                w.in_features,
                geom,
            );
            return Ok(ProjCall::ActProj {
                act: act_call,
                proj: Box::new(proj),
            });
        }
    }
    backend
        .k1_gated()
        .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
        .map(ProjCall::Q4K)
        .map_err(|e| we(e, step))
}

/// Prepare a SwiGLU-fused down projection over whichever
/// family the down weights belong to: on chunk plans past
/// [`GEMM_MIN_ROWS`], the MMQ form (the SwiGLU K12 quantize
/// feeding the family's product kernel) when the backend
/// built it, the GEMM's SwiGLU form behind it, the family's
/// GEMV SwiGLU form otherwise. Below the matrix forms,
/// when a rung of the plain ladder admits the batch and
/// the caller supplies a materialization buffer
/// (`act_out`), the routed form: K7's strided SwiGLU
/// materializes the activation and a plain
/// [`prepare_proj`] computes the product (see
/// [`routed_product`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_swiglu_proj(
    backend: &WgpuCompute,
    weights: &ProjWeights,
    input_a: &wgpu::Buffer,
    input_b: &wgpu::Buffer,
    q8_qs: &wgpu::Buffer,
    q8_ds: &wgpu::Buffer,
    output: &wgpu::Buffer,
    act_out: Option<&wgpu::Buffer>,
    batch: usize,
    geom: &K1ActGeom,
    step: &'static str,
) -> Result<ProjCall> {
    let ctx = backend.context();
    let matrix = batch >= GEMM_MIN_ROWS;
    match weights {
        ProjWeights::Q4K(w) => {
            if matrix {
                if backend.k13().is_some() || backend.k15().is_some() {
                    let quant = backend.k12_swiglu().prepare_act(
                        ctx,
                        input_a,
                        input_b,
                        q8_qs,
                        q8_ds,
                        batch as u32,
                        w.in_features,
                        geom,
                    );
                    match quant {
                        Ok(quant) => {
                            if let Some(c) = mmq_product_q4k(
                                backend,
                                w,
                                q8_qs,
                                q8_ds,
                                output,
                                batch as u32,
                                Some(quant),
                            ) {
                                return Ok(c);
                            }
                        }
                        Err(e) => {
                            dbg_log!(
                                "mmq swiglu q4k refused at the quantize prepare: {e}; \
                                 the gemm form serves it"
                            );
                        }
                    }
                }
                if let Some(g) = backend.k10_swiglu() {
                    return g
                        .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
                        .map(ProjCall::GemmQ4K)
                        .map_err(|e| we(e, step));
                }
            }
            if let Some(act) = act_out {
                if let Some(proj) = routed_product(
                    backend,
                    weights,
                    MmvFamily::Q4K,
                    w.in_features,
                    w.out_rows,
                    act,
                    q8_qs,
                    q8_ds,
                    output,
                    batch,
                    step,
                    "swiglu q4k",
                ) {
                    let act_call = backend.k7().prepare_swiglu_strided(
                        ctx,
                        input_a,
                        input_b,
                        act,
                        batch,
                        w.in_features,
                        geom,
                    );
                    return Ok(ProjCall::ActProj {
                        act: act_call,
                        proj: Box::new(proj),
                    });
                }
            }
            backend
                .k1_swiglu()
                .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
                .map(ProjCall::Q4K)
                .map_err(|e| we(e, step))
        }
        ProjWeights::Q6K(w) => {
            if matrix {
                if backend.k14().is_some() || backend.k16().is_some() {
                    let quant = backend.k12_swiglu().prepare_act(
                        ctx,
                        input_a,
                        input_b,
                        q8_qs,
                        q8_ds,
                        batch as u32,
                        w.in_features,
                        geom,
                    );
                    match quant {
                        Ok(quant) => {
                            if let Some(c) = mmq_product_q6k(
                                backend,
                                w,
                                q8_qs,
                                q8_ds,
                                output,
                                batch as u32,
                                Some(quant),
                            ) {
                                return Ok(c);
                            }
                        }
                        Err(e) => {
                            dbg_log!(
                                "mmq swiglu q6k refused at the quantize prepare: {e}; \
                                 the gemm form serves it"
                            );
                        }
                    }
                }
                if let Some(g) = backend.k11_swiglu() {
                    return g
                        .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
                        .map(ProjCall::GemmQ6K)
                        .map_err(|e| we(e, step));
                }
            }
            if let Some(act) = act_out {
                if let Some(proj) = routed_product(
                    backend,
                    weights,
                    MmvFamily::Q6K,
                    w.in_features,
                    w.out_rows,
                    act,
                    q8_qs,
                    q8_ds,
                    output,
                    batch,
                    step,
                    "swiglu q6k",
                ) {
                    let act_call = backend.k7().prepare_swiglu_strided(
                        ctx,
                        input_a,
                        input_b,
                        act,
                        batch,
                        w.in_features,
                        geom,
                    );
                    return Ok(ProjCall::ActProj {
                        act: act_call,
                        proj: Box::new(proj),
                    });
                }
            }
            backend
                .k2_swiglu()
                .prepare_act(ctx, w, input_a, input_b, output, batch as u32, geom)
                .map(ProjCall::Q6K)
                .map_err(|e| we(e, step))
        }
        ProjWeights::Q5K(_) => Err(GlimmerError::StepFailed {
            step,
            detail: "a swiglu-fused down projection has no Q5_K form".to_string(),
        }),
    }
}

/// Dequantize one norm weight to f32 on the host and upload it
/// once. The dtype acceptance mirrors the trait path's
/// `rms_norm` conversion exactly: F32, F16, BF16, Q8_0, Q4_K,
/// Q5_K, Q6_K dequantize; anything else refuses by name.
pub(crate) fn upload_norm(
    backend: &WgpuCompute,
    view: &TensorView,
    step: &'static str,
) -> Result<wgpu::Buffer> {
    let ty = match view.dtype {
        Dtype::F32 => GgmlType::F32,
        Dtype::F16 => GgmlType::F16,
        Dtype::Bf16 => GgmlType::Bf16,
        Dtype::Q8_0 => GgmlType::Q8_0,
        Dtype::Q4K => GgmlType::Q4K,
        Dtype::Q5K => GgmlType::Q5K,
        Dtype::Q6K => GgmlType::Q6K,
        other => {
            return Err(GlimmerError::StepFailed {
                step,
                detail: format!(
                    "norm weight {} has dtype {other:?}; rms_norm dequantizes f32, f16, bf16, \
                     Q8_0, Q4_K, Q5_K, or Q6_K",
                    view.name
                ),
            })
        }
    };
    if view.shape.len() != 1 || view.shape[0] == 0 {
        return Err(GlimmerError::StepFailed {
            step,
            detail: format!(
                "norm weight {} has shape {:?}; expected a non-empty row vector",
                view.name, view.shape
            ),
        });
    }
    let n = view.shape[0] as usize;
    let values = gguf::dequant::dequantize(ty, &view.data, n).map_err(|e| {
        GlimmerError::StepFailed {
            step,
            detail: e.to_string(),
        }
    })?;
    Ok(backend.context().upload_f32(&view.name, &values))
}

/// Upload several same-input-width Q4_K projection tensors
/// as ONE concatenated weight set (see
/// [`crate::kernels::k1_q4k_gemv::K1Pipeline::upload_multi`]):
/// the batched form the plan builder dispatches once for what
/// were several projections. The shape check matches
/// [`upload_proj`]'s, so a malformed part refuses the same way
/// on both paths.
pub(crate) fn upload_batch(
    backend: &WgpuCompute,
    views: &[&TensorView],
    step: &'static str,
) -> Result<ProjWeights> {
    let mut parts = Vec::with_capacity(views.len());
    for view in views {
        if view.shape.len() != 2 {
            return Err(GlimmerError::StepFailed {
                step,
                detail: format!(
                    "tensor {} has shape {:?}; expected [in, out]",
                    view.name, view.shape
                ),
            });
        }
        parts.push((
            view.data.as_ref(),
            view.shape[0] as usize,
            view.shape[1] as usize,
        ));
    }
    backend
        .k1()
        .upload_multi(backend.context(), &views[0].name, &parts)
        .map(ProjWeights::Q4K)
        .map_err(|e| we(e, step))
}

/// Read an individual projection handle a batching decision
/// was supposed to leave behind: unreachable by construction
/// (the upload keeps the handle exactly when no batch or pair
/// covers it), refused in the session's shape if it happens.
pub(crate) fn need(w: &Option<ProjWeights>) -> Result<&ProjWeights> {
    w.as_ref().ok_or_else(|| GlimmerError::StepFailed {
        step: "session",
        detail: "a layer weight is missing beside its batching decision".to_string(),
    })
}
