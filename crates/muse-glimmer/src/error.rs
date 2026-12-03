//! Error types for the muse-glimmer module.
//!
//! Design rule (carried from the 2026-10-29 audit of the original Go
//! engine): every failure is loud and names the thing that failed. The
//! original loader silently substituted pseudo-random weights for any
//! tensor it could not read; that defect class is banned here. A missing
//! metadata key, a missing tensor, or a forward step that has no
//! implementation yet is a named error, never a fallback value.

use std::fmt;

/// Result alias for muse-glimmer operations.
pub type Result<T> = std::result::Result<T, GlimmerError>;

/// Everything that can go wrong while configuring, loading, or running
/// the Muse Glimmer architecture module.
#[derive(Debug)]
pub enum GlimmerError {
    /// A metadata key the config requires is absent from the file.
    MissingMetadata {
        /// The full GGUF metadata key that was required.
        key: &'static str,
    },
    /// A metadata key is present but its value cannot describe a model
    /// (wrong length pattern, impossible head counts, and so on).
    InvalidMetadata {
        /// The full GGUF metadata key at fault.
        key: &'static str,
        /// What is wrong with the value.
        detail: String,
    },
    /// `general.architecture` names a different architecture. This module
    /// serves exactly one arch string and refuses all others.
    WrongArchitecture {
        /// The architecture string found in the file.
        found: String,
    },
    /// A tensor the forward needs is not in the weight source. The old
    /// engine kept random placeholder weights in this situation; here it
    /// is an error, always.
    MissingTensor {
        /// The full GGUF tensor name that was required.
        name: String,
    },
    /// A tensor's stored shape is not the shape the config requires
    /// for that name: the loader refuses at load instead of letting
    /// the forward discover it as a wrong-width matmul or a silently
    /// misread row.
    ShapeMismatch {
        /// The full GGUF tensor name.
        name: String,
        /// Dimensions the config requires, in GGUF stored order.
        expected: Vec<u64>,
        /// Dimensions the source actually carries, in GGUF stored order.
        actual: Vec<u64>,
    },
    /// A forward pass would push the sequence past the model's
    /// context length; refused before any compute runs, with the
    /// cache untouched.
    SequenceTooLong {
        /// Total sequence length the pass would reach.
        total: usize,
        /// The model's context length, from its metadata.
        context_length: u32,
    },
    /// A tensor is present in the weight source but cannot be delivered
    /// as stored (for example a ggml type the source cannot size or
    /// read). Kept distinct from [`GlimmerError::MissingTensor`]: the
    /// name exists, the bytes are unusable, and conflating the two
    /// sends debugging in the wrong direction.
    TensorUnreadable {
        /// The full GGUF tensor name that was requested.
        name: String,
        /// Why the source refused it, in the source's own words.
        detail: String,
    },
    /// A forward step has no implementation yet. Skeleton stage: the
    /// math lives in the kernel crate, and until a real `Compute`
    /// implementation is wired in, the step refuses by name instead of
    /// returning placeholder numbers.
    Unimplemented {
        /// Stable name of the step that refused (for example `embed`).
        step: &'static str,
    },
    /// A forward step ran and failed: a shape mismatch, an
    /// unsupported tensor dtype, or an error handed up from the
    /// kernel or KV crates. Carries the step name plus the underlying
    /// failure in its own words, so a real backend's refusals stay as
    /// loud and specific as the skeleton's.
    StepFailed {
        /// Stable name of the step that failed (for example
        /// `attention`).
        step: &'static str,
        /// The underlying failure, in the failing component's own
        /// words.
        detail: String,
    },
    /// A captured-states forward was asked to capture a layer index
    /// the model does not have. Capture is additive tooling for the
    /// speculation stack (SPEC-itak-spec Q1: a draft model consumes
    /// target layer inputs at named layers); an out-of-range request
    /// is refused by name before any compute runs, never clamped to
    /// the nearest real layer.
    CaptureLayerOutOfRange {
        /// The layer index that was requested.
        layer: usize,
        /// The model's layer count, so the valid range is visible.
        block_count: u32,
    },
    /// `forward` was called with zero tokens.
    EmptyInput,
    /// A token id is outside the model's vocabulary.
    TokenOutOfRange {
        /// The offending token id.
        token: u32,
        /// The model's vocabulary size.
        vocab_size: u32,
    },
}

impl fmt::Display for GlimmerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GlimmerError::MissingMetadata { key } => {
                write!(f, "required GGUF metadata key is absent: {key}")
            }
            GlimmerError::InvalidMetadata { key, detail } => {
                write!(f, "GGUF metadata key {key} is invalid: {detail}")
            }
            GlimmerError::WrongArchitecture { found } => {
                write!(
                    f,
                    "this module serves architecture \"muse-glimmer\" only, file declares \"{found}\""
                )
            }
            GlimmerError::MissingTensor { name } => {
                write!(
                    f,
                    "required tensor is absent from the weight source: {name}"
                )
            }
            GlimmerError::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor {name}: shape {actual:?} does not match the shape the config requires {expected:?}"
            ),
            GlimmerError::SequenceTooLong {
                total,
                context_length,
            } => write!(
                f,
                "sequence would reach {total} tokens, past the model's context length of {context_length}"
            ),
            GlimmerError::TensorUnreadable { name, detail } => {
                write!(
                    f,
                    "tensor {name} is present in the weight source but unreadable: {detail}"
                )
            }
            GlimmerError::Unimplemented { step } => {
                write!(f, "forward step is not implemented yet: {step}")
            }
            GlimmerError::StepFailed { step, detail } => {
                write!(f, "forward step {step} failed: {detail}")
            }
            GlimmerError::CaptureLayerOutOfRange { layer, block_count } => {
                write!(
                    f,
                    "capture requested layer {layer} but the model has {block_count} layers"
                )
            }
            GlimmerError::EmptyInput => {
                write!(f, "forward called with zero tokens")
            }
            GlimmerError::TokenOutOfRange { token, vocab_size } => {
                write!(
                    f,
                    "token id {token} is outside the vocabulary of {vocab_size}"
                )
            }
        }
    }
}

impl std::error::Error for GlimmerError {}
