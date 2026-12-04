//! itak-loader: the bridge between the `gguf` crate and the
//! architecture modules (ARCHITECTURE.md module grid, TODO T-2.1).
//!
//! The arch modules (here `muse-glimmer`) never parse files. They read
//! metadata through their [`Metadata`](muse_glimmer::Metadata) trait
//! and weights through their
//! [`TensorSource`](muse_glimmer::TensorSource) trait. This crate is
//! the implementor of those traits over a parsed
//! [`gguf::GgufFile`], plus the inventory check that verifies a file
//! against the arch module's published expectation before any weight
//! bytes move:
//!
//! - [`load_config`] parses a [`GlimmerConfig`] from a real file's
//!   metadata, end to end, with the arch module's fail-loud key naming
//!   intact.
//! - [`coverage`] compares the file's tensor names against
//!   [`muse_glimmer::expected_tensor_names`]; [`CoverageReport::
//!   require_complete`](CoverageReport::require_complete) fails by
//!   name on any miss, all misses at once.
//! - [`load_weights`] runs the coverage gate first, then loads the
//!   full weight set through the [`TensorSource`] adapter. A partially
//!   loaded model is never returned.
//!
//! Diagnostics are built in from birth (David's rule): structured
//! `key=value` debug lines flow through [`diag`] whenever
//! `ITAK_LOADER_DEBUG` is set or [`diag::set_debug_enabled`] is
//! called.
//!
//! Quick start:
//!
//! ```no_run
//! use std::path::Path;
//! let file = gguf::GgufFile::open(Path::new("model.gguf")).unwrap();
//! let cfg = itak_loader::load_config(&file).unwrap();
//! let report = itak_loader::coverage(&file, &cfg);
//! report.require_complete().unwrap();
//! let weights = itak_loader::load_weights(&file, &cfg).unwrap();
//! println!("{} layers loaded", weights.layers.len());
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod adapter;
pub mod coverage;
pub mod diag;
pub mod error;

pub use adapter::{DflashMetadata, DflashTensorSource, GgufMetadata, GgufTensorSource};
pub use coverage::{coverage, coverage_dflash, CoverageReport};
pub use error::{LoaderError, Result};

use dflash::DflashConfig;
use gguf::GgufFile;
use muse_glimmer::{GlimmerConfig, Weights};

/// Parse the Muse Glimmer config from a parsed GGUF file's metadata.
///
/// # Errors
/// The arch module's own errors, unwrapped: a missing key is
/// [`GlimmerError::MissingMetadata`](muse_glimmer::GlimmerError)
/// naming the key, a wrong `general.architecture` is a refusal naming
/// what the file declares.
pub fn load_config(file: &GgufFile) -> muse_glimmer::Result<GlimmerConfig> {
    let cfg = GlimmerConfig::from_metadata(&GgufMetadata::new(file))?;
    diag::debug(
        "config_loaded",
        &format!(
            "arch={} layers={} hidden={} vocab={} pattern_source={:?}",
            muse_glimmer::ARCHITECTURE,
            cfg.block_count,
            cfg.hidden,
            cfg.vocab_size,
            cfg.pattern_source
        ),
    );
    Ok(cfg)
}

/// Load the full Glimmer weight set from a parsed GGUF file, gated on
/// the inventory check: coverage runs first and fails by name on any
/// miss, so the error lists every absent tensor instead of whichever
/// one the load order happened to reach first.
///
/// # Errors
/// [`LoaderError::MissingTensors`] when the inventory is incomplete;
/// the arch module's errors (as [`LoaderError::Glimmer`]) when a
/// present tensor cannot be delivered as stored.
pub fn load_weights(file: &GgufFile, cfg: &GlimmerConfig) -> Result<Weights> {
    load_weights_prechecked(file, cfg, &coverage(file, cfg))
}

/// Load the full Glimmer weight set gated on a coverage report the
/// caller already computed, instead of running the inventory check
/// a second time. Callers that already hold the report for their
/// own gate or printout (the engine's load path, the generation
/// example) pass it in here, so the inventory runs once per load;
/// [`load_weights`] stays as the wrapper for callers that do not.
///
/// # Errors
/// [`LoaderError::MissingTensors`] when the supplied report is
/// incomplete; the arch module's errors (as [`LoaderError::Glimmer`])
/// when a present tensor cannot be delivered as stored.
pub fn load_weights_prechecked(
    file: &GgufFile,
    cfg: &GlimmerConfig,
    report: &CoverageReport,
) -> Result<Weights> {
    report.require_complete()?;
    let weights = Weights::load(&GgufTensorSource::new(file), cfg)?;
    diag::debug(
        "weights_loaded",
        &format!("layers={}", weights.layers.len()),
    );
    Ok(weights)
}

/// Parse the DFlash draft config from a parsed GGUF file's metadata
/// (SPEC-itak-spec E3).
///
/// # Errors
/// The dflash module's own errors, unwrapped: a missing key is
/// [`DflashError::MissingMetadata`](dflash::DflashError) naming the
/// key, a wrong `general.architecture` is a refusal naming what the
/// file declares.
pub fn load_dflash_config(file: &GgufFile) -> dflash::Result<DflashConfig> {
    let cfg = DflashConfig::from_metadata(&DflashMetadata::new(file))?;
    diag::debug(
        "dflash_config_loaded",
        &format!(
            "arch={} layers={} hidden={} vocab={} block_size={} target_layers={:?}",
            dflash::ARCHITECTURE,
            cfg.block_count,
            cfg.hidden,
            cfg.vocab_size,
            cfg.block_size,
            cfg.target_layers
        ),
    );
    Ok(cfg)
}

/// Load the full DFlash weight set from a parsed GGUF file, gated
/// on the inventory check exactly as [`load_weights`] gates the
/// target's: coverage runs first and fails by name on any miss.
///
/// # Errors
/// [`LoaderError::MissingTensors`] when the inventory is incomplete;
/// the dflash module's errors (as [`LoaderError::Dflash`]) when a
/// present tensor cannot be delivered as stored, or when the file
/// carries a variant this module refuses.
pub fn load_dflash_weights(file: &GgufFile, cfg: &DflashConfig) -> Result<dflash::Weights> {
    coverage_dflash(file, cfg).require_complete()?;
    let weights = dflash::Weights::load(&DflashTensorSource::new(file), cfg)?;
    diag::debug(
        "dflash_weights_loaded",
        &format!(
            "layers={} target_hidden={} conditioning_width={}",
            weights.layers.len(),
            weights.target_hidden,
            weights.conditioning_width()
        ),
    );
    Ok(weights)
}
