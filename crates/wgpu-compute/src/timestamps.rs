//! Per-dispatch GPU timestamp instrumentation: every kernel,
//! every block (David's order, 2026-11-04). When enabled, each
//! prepared call carries a [`DiagStamp`]; its `encode_into`
//! brackets the dispatch with two timestamp writes inside the
//! pass, and a later [`DiagRecorder::drain`] resolves the query
//! set in one extra submission and emits one structured record
//! per dispatch through this crate's diagnostic channel (the
//! `[wgpu-compute-diag]` lines on stderr), so a smoke run
//! reports everything that fired, in order, with GPU durations.
//!
//! The drain is driven by the sessions themselves: every
//! resident session drains after each submitted chunk and
//! folds the records into a [`DiagAccumulator`], which writes
//! the per-kernel summary table to the [`DIAG_OUT_ENV`] file
//! when the run finishes. No caller has to collect anything
//! by hand for a real run to produce the report.
//!
//! Logger name: `wgpu-compute::timestamps`, records under the
//! `[wgpu-compute-diag]` prefix. Raise it with
//! `WGPU_COMPUTE_DIAG=timing`; the config default is off, and off
//! means no query set, no resolve buffers, and no behavior
//! change anywhere (verdict runs stay clean by construction).
//! `WGPU_COMPUTE_DIAG=capture` implies `timing` and adds the
//! data level: a run manifest (build, adapter, resolved
//! config, model file fingerprint, session config) and a
//! fingerprint of every completed forward's output, so two
//! runs can be diffed mechanically when one of them computed
//! the wrong thing (see the capture section below).
//! Failure modes: a device without the timestamp features
//! refuses the recorder at device open (named in the diag log,
//! instrumentation simply absent); a full query window drops
//! stamps and counts them rather than corrupting timings.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Result, WgpuError};

/// Environment variable gating the instrumentation:
/// `off` (default), `timing`, or `capture`.
pub const DIAG_ENV: &str = "WGPU_COMPUTE_DIAG";

/// Environment variable naming the file a session writes its
/// per-kernel summary table to when its run finishes (see
/// [`DiagAccumulator`]).
pub const DIAG_OUT_ENV: &str = "WGPU_COMPUTE_DIAG_OUT";

/// Hard wgpu cap on one query set: a `QuerySetDescriptor`
/// count above this fails validation when the set is created
/// (measured on the real card under RADV: an 8192-query set
/// panicked before any dispatch was timed). Every query set
/// this module creates is sized at or under it.
pub const MAX_QUERIES_PER_SET: u32 = 4096;

/// Dispatch capacity of one query window: the query set holds
/// two timestamps per dispatch, so one capped set yields
/// `MAX_QUERIES_PER_SET / 2` dispatch windows. One resident
/// forward of the full model fires on the order of a thousand
/// dispatches, so a window covers about two forwards; the
/// sessions drain after every chunk (one submission, a few
/// hundred dispatches), which keeps them far inside it.
/// Overflow drops and counts, never wraps into another
/// dispatch's slots.
///
/// One capped set, not several: the drain path resolves one
/// contiguous range into one resolve/staging buffer pair, and
/// a second set would add a second resolve range, a second
/// copy, and per-set slot mapping for partial windows, all to
/// buy capacity the per-forward drain cadence never reaches.
pub const MAX_DISPATCHES: u32 = MAX_QUERIES_PER_SET / 2;

// The sizing rule, pinned at compile time: the recorder's one
// query set can never exceed the wgpu cap, and the window can
// never shrink below the 2048-dispatch floor, whatever the
// constants above are later edited to.
const _: () = assert!(MAX_DISPATCHES * 2 <= MAX_QUERIES_PER_SET);
const _: () = assert!(MAX_QUERIES_PER_SET <= 4096);
const _: () = assert!(MAX_DISPATCHES >= 2048);

/// Queries in the recorder's one query set: two per dispatch
/// in the window, at or under [`MAX_QUERIES_PER_SET`] by the
/// compile-time pin above. The resolve and staging buffers
/// are sized off this same count.
fn window_query_count() -> u32 {
    MAX_DISPATCHES * 2
}

/// The instrumentation mode, parsed from [`DIAG_ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagMode {
    /// No instrumentation: no query resources are created.
    Off,
    /// Per-dispatch GPU timestamps on.
    Timing,
    /// Timestamps on, plus the capture level: the run
    /// manifest and per-forward data fingerprints the
    /// accumulator records (see [`DiagAccumulator::begin_manifest`]
    /// and [`DiagAccumulator::record_forward`]). Capture
    /// implies timing everywhere the two are distinguished:
    /// it needs the same recorder, the same features, and the
    /// same session accumulator.
    Capture,
}

impl DiagMode {
    /// Parse a raw env value: only the exact strings `timing`
    /// and `capture` enable instrumentation; anything else
    /// (including a missing variable) is off, so a typo fails
    /// closed to the clean path.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> DiagMode {
        match raw {
            Some("timing") => DiagMode::Timing,
            Some("capture") => DiagMode::Capture,
            _ => DiagMode::Off,
        }
    }

    /// The mode the current process environment requests.
    #[must_use]
    pub fn from_env() -> DiagMode {
        DiagMode::parse(std::env::var(DIAG_ENV).ok().as_deref())
    }

    /// The mode's env spelling, for manifests and log lines.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DiagMode::Off => "off",
            DiagMode::Timing => "timing",
            DiagMode::Capture => "capture",
        }
    }

    /// Whether this mode runs the timestamp machinery at all:
    /// timing, and capture which implies it. Device open asks
    /// for the timestamp features exactly when this holds, so
    /// the off path's device request is unchanged.
    #[must_use]
    pub fn requests_timestamps(self) -> bool {
        self != DiagMode::Off
    }

    /// Whether this is the capture level.
    #[must_use]
    pub fn is_capture(self) -> bool {
        self == DiagMode::Capture
    }

    /// Whether this mode, on a device granted `features`,
    /// creates a recorder. Both timestamp features are
    /// required: set-level queries for resolution and
    /// inside-pass writes for per-dispatch brackets.
    #[must_use]
    pub fn wants_recorder(self, features: wgpu::Features) -> bool {
        self.requests_timestamps()
            && features.contains(
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
            )
    }
}

pub mod capture;
pub mod fingerprint;
pub mod manifest;
pub mod recorder;
pub mod report;

pub use capture::{
    diff_capture_records, parse_capture_csv, render_capture_csv, CaptureDiff, CaptureDivergence,
    CaptureRecord, CAPTURE_CSV_HEADER,
};
pub use fingerprint::{
    argmax_of, fingerprint_f32, fingerprint_hex, fingerprint_model_file, fingerprint_u32,
    register_model_file, registered_model_file, Fnv1a64, ModelFileInfo, MODEL_FINGERPRINT_METHOD,
};
pub use manifest::{
    build_git, build_version, capture_sidecar_path, diff_manifest_fields, manifest_fields,
    manifest_sidecar_path, RunManifest,
};
pub use recorder::{
    delta_anomaly_count, delta_ns, rate_gbps, render_summaries, render_summary, summarize,
    DiagRecorder, DiagStamp,
    DispatchMeta, DispatchRecord, KernelSummary, SlotAllocator,
};
pub use report::DiagAccumulator;
