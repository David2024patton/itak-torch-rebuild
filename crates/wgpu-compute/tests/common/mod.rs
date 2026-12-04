//! Shared test support for the wgpu-compute integration tests.
//!
//! One canonical copy of the helpers nearly every test file
//! used to carry privately: `backend_or_skip` (the
//! `k1_synthetic.rs` version, with the REQUIRE_GPU escalation),
//! `check_close` (the `k22_mmq.rs` version, bound
//! 2e-3 + 5e-5 * scale), and the LCG byte/float generators.
//! Test files pull what they need with `mod common;` plus a
//! `use common::{...}` line; per-file copies are gone so the
//! skip and tolerance behavior cannot drift between files.

#![allow(dead_code)]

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

/// Assert two result sets agree within reassociation
/// noise (the GEMM test's bound: relative to the result
/// set's own magnitude scale, plus a small floor).
pub fn check_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let scale = want.iter().fold(0.0f32, |a, w| a.max(w.abs()));
    let tol = 2e-3 + 5e-5 * scale;
    let mut max_diff = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let diff = (g - w).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff <= tol,
            "{label}: element {i}: got {g}, want {w} (diff {diff}, tol {tol} at set scale {scale})"
        );
    }
    eprintln!(
        "{label}: max abs diff {max_diff:.3e} (set scale {scale:.3e}, rel {:.3e})",
        max_diff / scale.max(1.0)
    );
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
