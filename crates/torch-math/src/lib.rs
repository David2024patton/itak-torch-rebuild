//! `torch-math`: reference `f32` math primitives for the iTaK Torch engine.
//!
//! This crate is the math the audit of the old Go native engine demanded
//! (audit of the old Go native engine, 2026-10; findings summarised in
//! this paragraph): the forward
//! there had no RoPE at all, no final norm before the LM head, an RMSNorm
//! epsilon hardcoded to `1e-6`, and the FFN activation hardcoded to
//! SwiGLU for every family. Here, every one of those choices is a
//! parameter: `eps`, the RoPE base, the softcap, and the final logit
//! scale are arguments, never constants, and SwiGLU and GEGLU are
//! separate functions because different families use different ones.
//!
//! Design rules:
//!
//! - `f32` reference implementations. Clarity over speed; SIMD and GPU
//!   kernels come later behind these same signatures and are verified
//!   against this crate.
//! - Accumulation (norm sums, dot products) is done in `f64` so the
//!   reference is the most accurate version of each formula; values
//!   are stored as `f32`.
//! - No panics on shape mismatch or bad configuration. Every fallible
//!   function returns [`Result`] with a named [`MathError`]. (The old
//!   engine swallowed load errors and silently kept random weights;
//!   this crate's contract is the opposite: misuse is loud and named.)
//! - Dependency-free on purpose: the reference crate stays auditable.
//!
//! Debug logging: every public vector and fallible function logs its
//! shapes and config to stderr (the scalar activations `silu` and
//! `gelu_tanh` are logged once per call by the gated drivers that call
//! them) when the flag set by [`set_debug`] is on. Off by default.

#![forbid(unsafe_code)]
// The module carries its own gates (David's rule: linting built in
// from birth), independent of the workspace manifest's lint settings.
#![deny(warnings)]
#![deny(clippy::all)]

use std::fmt;

pub mod activation;
pub mod diag;
pub mod linalg;
pub mod logits;
pub mod norm;
pub mod rope;
pub mod rope_interleaved;

pub use activation::{geglu, gelu_tanh, sigmoid, silu, swiglu};
pub use diag::{debug_enabled, set_debug};

pub(crate) use diag::dbg_log;
pub use linalg::{matmul, matvec};
pub use logits::{logit_scale, logit_softcap};
pub use norm::rms_norm;
pub use rope::{rope, rope_partial};
pub use rope_interleaved::{rope_interleaved, rope_interleaved_partial};

/// Result type for `torch-math` operations.
pub type Result<T> = std::result::Result<T, MathError>;

/// Errors returned by `torch-math`. Shape and configuration problems
/// are reported here, never by panicking and never by silently
/// substituting anything.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MathError {
    /// An input that must be non-empty was empty.
    EmptyInput {
        /// Name of the operation that rejected the input.
        op: &'static str,
    },
    /// Two slices that must have equal length did not.
    LengthMismatch {
        /// Name of the operation that rejected the input.
        op: &'static str,
        /// The length the operation required.
        expected: usize,
        /// The length it was given.
        actual: usize,
    },
    /// A flat buffer did not match its declared `rows * cols` shape.
    ShapeMismatch {
        /// Name of the operation that rejected the input.
        op: &'static str,
        /// Element count implied by the declared shape.
        expected: usize,
        /// Element count of the buffer actually passed.
        actual: usize,
    },
    /// The inner dimensions of a matmul did not agree (`a_cols != b_rows`).
    DimensionMismatch {
        /// Name of the operation that rejected the input.
        op: &'static str,
        /// Columns of the left operand.
        a_cols: usize,
        /// Rows of the right operand.
        b_rows: usize,
    },
    /// An input slice contained a NaN or infinite element at the
    /// given index: the operation refuses rather than returning
    /// NaN outputs in an Ok.
    NonFiniteInput {
        /// Name of the operation that rejected the input.
        op: &'static str,
        /// Index of the first non-finite element in the input.
        index: usize,
    },
    /// A configuration parameter was out of range.
    InvalidConfig {
        /// Name of the operation that rejected the configuration.
        op: &'static str,
        /// Name of the offending parameter.
        param: &'static str,
        /// Why the value is invalid.
        reason: &'static str,
    },
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { op } => write!(f, "{op}: input must not be empty"),
            Self::LengthMismatch {
                op,
                expected,
                actual,
            } => write!(
                f,
                "{op}: length mismatch, expected {expected}, got {actual}"
            ),
            Self::ShapeMismatch {
                op,
                expected,
                actual,
            } => write!(
                f,
                "{op}: buffer holds {actual} elements, shape requires {expected}"
            ),
            Self::DimensionMismatch { op, a_cols, b_rows } => write!(
                f,
                "{op}: inner dimensions disagree, a_cols={a_cols} but b_rows={b_rows}"
            ),
            Self::NonFiniteInput { op, index } => write!(
                f,
                "{op}: input element at index {index} is not finite"
            ),
            Self::InvalidConfig { op, param, reason } => {
                write!(f, "{op}: invalid {param}: {reason}")
            }
        }
    }
}

impl std::error::Error for MathError {}


#[cfg(test)]
pub(crate) mod test_util {
    /// Assert two floats agree within an absolute tolerance. Expected
    /// values in this crate's tests are `f64` constants computed by
    /// hand or taken from published values, so the comparison happens
    /// in `f64` against the `f32` result.
    pub fn assert_close(actual: f32, expected: f64, tol: f64) {
        let diff = (f64::from(actual) - expected).abs();
        assert!(
            diff <= tol,
            "expected {expected}, got {actual} (diff {diff} exceeds tol {tol})"
        );
    }

    /// [`assert_close`] elementwise over a slice.
    pub fn assert_vec_close(actual: &[f32], expected: &[f64], tol: f64) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "length mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        );
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_close(*a, *e, tol);
        }
    }
}
