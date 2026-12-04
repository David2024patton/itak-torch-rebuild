//! K23 (the Q4_K MMQ product with llama's staging
//! repack) against the host reference running the
//! same quantized math, and against K13 (the shipped Q4_K
//! MMQ) on the same inputs, at the prefill band the kernel
//! exists for: batches 16, 32, 64, plus a 62-row chunk
//! tail (the 1,022-token prefill's last chunk shape).
//!
//! K23 runs K13's exact math (the same integer dots and
//! per-sub-block scale fold, in the same order), so both
//! gates use the crate's MMQ reassociation bound
//! (`check_close`, the GEMM gates' bound): the reference
//! gate is the correctness claim, and the K13 gate is the
//! parity claim the routing relies on (a plan can swap
//! the forms without moving a byte or changing the math
//! beyond float reassociation).
//!
//! These tests need a discrete Vulkan GPU under the
//! default selection policy. On a machine without one
//! they print the refusal and pass; shader validity on
//! any adapter is gated separately in
//! `shader_compile.rs`, and the real-file proof runs on
//! the server through the prefill A/B
//! (bench/k23-mmq-repack-2026-11-06.md).

mod common;
use common::{
    backend_or_skip, check_close, host_quantize, k13_parity, lcg_input,
    reference_mmq_q4k, synthetic_q4k,
};

use wgpu_compute::kernels::k1_q4k_gemv::K1Pipeline;
use wgpu_compute::kernels::k23_q4k_mmq::K23Pipeline;

/// Unpack a quantized row's words into per-element quants.

/// ggml's `get_scale_min_k4`, mirrored from the gguf crate.

#[test]
fn k23_mmq_matches_reference_and_k13_at_prefill_batches() {
    let Some(backend) = backend_or_skip() else {
        return;
    };
    let ctx = backend.context();
    let k23 = K23Pipeline::new(&ctx.device).expect("k23 pipeline builds");
    let k13 = k13_parity(&backend);
    let (inn, out_rows) = (512usize, 100usize);
    let bytes = synthetic_q4k(inn, out_rows);
    let k1 = K1Pipeline::new(&ctx.device).expect("k1 pipeline");
    let weights = k1
        .upload(ctx, "synthetic.q4k.k23", &bytes, inn, out_rows)
        .expect("k1 upload");
    for batch in [16usize, 32, 64] {
        let x = lcg_input(400 + batch as u64, batch * inn);
        let (qs, ds) = host_quantize(&x, inn);
        let got = k23
            .run(ctx, &weights, &qs, &ds, batch as u32)
            .expect("k23 run");
        let want = reference_mmq_q4k(&bytes, inn, out_rows, &qs, &ds, batch);
        check_close(&format!("k23 vs reference batch {batch}"), &got, &want);
        { let k13 = &k13;
            let shipped = k13
                .run(ctx, &weights, &qs, &ds, batch as u32)
                .expect("k13 run");
            check_close(&format!("k23 vs k13 batch {batch}"), &got, &shipped);
        }
    }
}

#[test]
fn k23_mmq_matches_reference_and_k13_on_a_chunk_tail() {
    let Some(backend) = backend_or_skip() else {
        return;
    };
    let ctx = backend.context();
    let k23 = K23Pipeline::new(&ctx.device).expect("k23 pipeline builds");
    let k13 = k13_parity(&backend);
    // The 1,022-token prefill runs fifteen 64-row chunks
    // and one 62-row tail; the tail's partial batch tile
    // (and an out_rows that is not a tile multiple) is
    // the shape the guards exist for.
    let (inn, out_rows, batch) = (512usize, 100usize, 62usize);
    let bytes = synthetic_q4k(inn, out_rows);
    let k1 = K1Pipeline::new(&ctx.device).expect("k1 pipeline");
    let weights = k1
        .upload(ctx, "synthetic.q4k.k23tail", &bytes, inn, out_rows)
        .expect("k1 upload");
    let x = lcg_input(462, batch * inn);
    let (qs, ds) = host_quantize(&x, inn);
    let got = k23
        .run(ctx, &weights, &qs, &ds, batch as u32)
        .expect("k23 run");
    let want = reference_mmq_q4k(&bytes, inn, out_rows, &qs, &ds, batch);
    check_close("k23 vs reference batch 62", &got, &want);
    { let k13 = &k13;
        let shipped = k13
            .run(ctx, &weights, &qs, &ds, batch as u32)
            .expect("k13 run");
        check_close("k23 vs k13 batch 62", &got, &shipped);
    }
}

#[test]
fn k23_mmq_refuses_out_of_band_batches_by_name() {
    let Some(backend) = backend_or_skip() else {
        return;
    };
    let ctx = backend.context();
    let k23 = K23Pipeline::new(&ctx.device).expect("k23 pipeline builds");
    let (inn, out_rows) = (512usize, 64usize);
    let bytes = synthetic_q4k(inn, out_rows);
    let k1 = K1Pipeline::new(&ctx.device).expect("k1 pipeline");
    let weights = k1
        .upload(ctx, "synthetic.q4k.k23band", &bytes, inn, out_rows)
        .expect("k1 upload");
    let qs_buf = ctx.scratch_buffer("k23 band qs", 4096);
    let ds_buf = ctx.scratch_buffer("k23 band ds", 4096);
    let out_buf = ctx.scratch_buffer("k23 band out", 4096);
    for batch in [0u32, 65] {
        let err = k23
            .prepare(ctx, &weights, &qs_buf, &ds_buf, &out_buf, batch)
            .expect_err("out-of-band batch must refuse");
        assert!(
            err.to_string().contains("outside 1..=64"),
            "batch {batch}: refusal names the band: {err}"
        );
    }
}
