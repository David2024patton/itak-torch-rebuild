//! Shared test support for the wgpu-compute integration tests.
//!
//! One canonical copy of the helpers nearly every test file
//! used to carry privately: `backend_or_skip` (the
//! `k1_synthetic.rs` version, with the REQUIRE_GPU escalation),
//! `check_close` (per-element bound: 2e-3 + 5e-5 * |want|
//! per element), and the LCG byte/float generators.
//! Test files pull what they need with `mod common;` plus a
//! `use common::{...}` line; per-file copies are gone so the
//! skip and tolerance behavior cannot drift between files.

#![allow(dead_code)]

use wgpu_compute::kernels::k12_q8_quant::quantize_row_q8_1;
use wgpu_compute::kernels::k13_q4k_mmq::{K13Pipeline, MmqShape};
use wgpu_compute::{WgpuCompute, WgpuError};

/// A backend, or `None` after printing why this machine cannot
/// provide one.
pub fn backend_or_skip() -> Option<WgpuCompute> {
    match WgpuCompute::new() {
        Ok(b) => Some(b),
        Err(WgpuError::NoSuitableAdapter { seen, .. }) => {
            eprintln!(
                "skipping GPU test: no suitable adapter (enumerated: [{}])",
                seen.join("; ")
            );
            if std::env::var("WGPU_COMPUTE_TEST_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                panic!(
                    "WGPU_COMPUTE_TEST_REQUIRE_GPU=1 but no suitable adapter (enumerated: [{}])",
                    seen.join("; ")
                );
            }
            None
        }
        Err(e) => panic!("backend construction failed unexpectedly: {e}"),
    }
}

/// Assert two result sets agree element by element:
/// each element's tolerance is relative to that
/// element's own magnitude, plus a small floor, so one
/// large correct element cannot license absolute error
/// on a small one.
pub fn check_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_rel = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let diff = (g - w).abs();
        let tol = 2e-3 + 5e-5 * w.abs();
        max_rel = max_rel.max(diff / w.abs().max(1.0));
        assert!(diff <= tol, "{label}: element {i}: got {g}, want {w} (diff {diff}, tol {tol} per-element)");
    }
    eprintln!("{label}: max scaled diff {max_rel:.3e}");
}

pub fn lcg_input(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as u32) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

pub fn lcg_bytes(seed: u8, count: usize) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(31).wrapping_add(17);
            state
        })
        .collect()
}

// ---- Shared MMQ gate body (the k22_mmq / k23_mmq clone pair) ----

/// A synthetic Q4_K tensor's raw bytes (the MMQ test's
/// fixture: rotating (d, dmin) headers over LCG payloads).
pub fn synthetic_q4k(in_elems: usize, out_rows: usize) -> Vec<u8> {
    let blocks_per_row = in_elems / 256;
    let mut data = Vec::with_capacity(out_rows * blocks_per_row * 144);
    let headers: [(u16, u16); 4] = [
        (0x3c00, 0x3400),
        (0x3800, 0x0000),
        (0x4000, 0x2e66),
        (0x3e00, 0x3800),
    ];
    for row in 0..out_rows {
        for blk in 0..blocks_per_row {
            let (d, dmin) = headers[(row + blk) % headers.len()];
            let mut block = [0u8; 144];
            block[0..2].copy_from_slice(&d.to_le_bytes());
            block[2..4].copy_from_slice(&dmin.to_le_bytes());
            block[4..144].copy_from_slice(&lcg_bytes((row * 7 + blk * 13 + 5) as u8, 140)[..]);
            data.extend_from_slice(&block);
        }
    }
    data
}

pub fn unpack_qs(words: &[u32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        for byte in w.to_le_bytes() {
            out.push(i32::from(byte as i8));
        }
    }
    out
}

pub fn scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// The host MMQ reference for Q4_K: exact integer dots of
/// the weight nibbles against the host-quantized
/// activations, folded per sub-block in super-block order
/// with the same f32 expression the kernels use
/// (`vec_dot_q4_K_q8_1`'s shape). Copied from the K13
/// test's reference: the MMQ gates are against the same math.
pub fn reference_mmq_q4k(
    raw: &[u8],
    in_elems: usize,
    out_rows: usize,
    qs: &[u32],
    ds: &[f32],
    batch: usize,
) -> Vec<f32> {
    let blocks_per_row = in_elems / 256;
    let blocks32 = in_elems / 32;
    let mut out = vec![0.0f32; batch * out_rows];
    for m in 0..batch {
        let qx = unpack_qs(&qs[m * blocks32 * 8..(m + 1) * blocks32 * 8]);
        let row_ds = &ds[m * blocks32 * 4..(m + 1) * blocks32 * 4];
        for n in 0..out_rows {
            let mut acc = 0.0f32;
            for b in 0..blocks_per_row {
                let block = &raw[(n * blocks_per_row + b) * 144..][..144];
                let d = gguf::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dmin = gguf::dequant::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                let scales = &block[4..16];
                let payload = &block[16..144];
                for j in 0..8usize {
                    let (sc, mn) = scale_min_k4(j, scales);
                    let g = j / 2;
                    let hi = j % 2 == 1;
                    let mut sumi: i64 = 0;
                    for l in 0..32 {
                        let byte = payload[g * 32 + l];
                        let nib = if hi { byte >> 4 } else { byte & 0xF };
                        sumi += i64::from(nib) * i64::from(qx[b * 256 + j * 32 + l]);
                    }
                    let blk32 = b * 8 + j;
                    let (dx, s) = (row_ds[blk32 * 4], row_ds[blk32 * 4 + 1]);
                    acc += (d * f32::from(sc)) * (dx * sumi as f32) - (dmin * f32::from(mn)) * s;
                }
            }
            out[m * out_rows + n] = acc;
        }
    }
    out
}

/// Quantize every row of `x` on the host: the reference
/// the GPU pipeline runs are checked against.
pub fn host_quantize(x: &[f32], width: usize) -> (Vec<u32>, Vec<f32>) {
    let mut qs = Vec::new();
    let mut ds = Vec::new();
    for row in x.chunks_exact(width) {
        let (q, d) = quantize_row_q8_1(row);
        qs.extend_from_slice(&q);
        ds.extend_from_slice(&d);
    }
    (qs, ds)
}

/// The K13 pipeline this device can build for the parity
/// leg: the shipped shape, or the m64 tile directly when
/// the grant covers it (same math either way; the tile
/// only changes which workgroup computes a row).
/// Construction errors propagate: the parity leg is a
/// claim of these tests, never silently optional.
pub fn k13_parity(backend: &WgpuCompute) -> K13Pipeline {
    let ctx = backend.context();
    if let Some(shape) = wgpu_compute::kernels::k13_q4k_mmq::shipped_shape(&ctx.device.limits()) {
        return K13Pipeline::with_shape(&ctx.device, shape).expect("k13 parity pipeline builds");
    }
    K13Pipeline::with_shape(&ctx.device, MmqShape::new(64)).expect("k13 parity pipeline builds")
}

#[cfg(test)]
mod tests {
    use super::check_close;

    /// The per-element bound's host proof: an element
    /// wrong by 0.05 beside a large correct element must
    /// FAIL. Under the old set-scale bound (tol 0.052 at
    /// set scale 1000) this pair passed.
    #[test]
    #[should_panic]
    fn check_close_rejects_a_wrong_small_element_beside_a_large_one() {
        check_close("per-element proof", &[1000.0, 0.05], &[1000.0, 0.0]);
    }

    /// Positive control: elements inside their own
    /// per-element bounds pass, so the panic above is
    /// the bound firing, not an always-failing helper.
    #[test]
    fn check_close_accepts_elements_inside_their_per_element_bounds() {
        check_close("per-element control", &[1000.0, 0.001], &[1000.0, 0.0]);
    }
}
