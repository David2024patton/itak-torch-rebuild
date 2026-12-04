//! The diag report accumulator: folds dispatch records into the run report.

use super::*;

/// The session-side half of the diag story: the running
/// summary one run accumulates as its session drains the
/// recorder. A session creates one only when its context
/// carries a recorder (timing mode on a capable device), so
/// its absence is the off path's guarantee that no report
/// work happens at all.
///
/// Cadence: the owning session calls
/// [`DiagAccumulator::drain_and_fold`] after every submitted
/// chunk. One chunk is one submission of a few hundred
/// dispatches (the full model's chunk measured 445; the
/// fixture's under a hundred), far inside the 2048-dispatch
/// window, so pending stamps never approach the cap and the
/// only way a stamp is lost is a single chunk bigger than
/// the whole window, which no plan shape produces; even then
/// the loss is the recorder's counted drop, surfaced in the
/// finish line, never a silent one. Folding after each drain
/// also bounds memory: the accumulator holds one aggregate
/// row per kernel, not one record per dispatch, however long
/// the run.
///
/// Finish: [`DiagAccumulator::write_report`] (the sessions
/// call it from their end-of-run finish, explicit or at drop)
/// prints the one-line tally through the diag channel and,
/// when [`DIAG_OUT_ENV`] named a file at construction,
/// writes the summary table there, in the exact
/// [`render_summary`] format. Diagnostics never fail the run
/// they observe: a failed drain or a failed write is counted
/// and reported on the channel, and generation proceeds.
///
/// Capture: an accumulator whose mode is
/// [`DiagMode::Capture`] additionally holds the run manifest
/// and the per-forward fingerprint records (the capture
/// section below); `write_report` then also writes the two
/// sidecar files beside the summary table. A timing-mode
/// accumulator holds neither, and its finish is unchanged.
#[derive(Debug)]
pub struct DiagAccumulator {
    pub(crate) out_path: Option<PathBuf>,
    pub(crate) mode: DiagMode,
    pub(crate) by_kernel: BTreeMap<&'static str, KernelSummary>,
    pub(crate) total_records: u64,
    pub(crate) total_ns: u64,
    pub(crate) drain_failures: u64,
    pub(crate) finished: bool,
    pub(crate) manifest: Option<RunManifest>,
    pub(crate) pending_model: Option<ModelFileInfo>,
    pub(crate) capture_records: Vec<CaptureRecord>,
}

impl DiagAccumulator {
    /// An accumulator reporting to `out_path` (or to the diag
    /// channel only, when `None`). Mode is
    /// [`DiagMode::Off`]: folds and reports timing records
    /// exactly as before, and records no capture data.
    #[must_use]
    pub fn new(out_path: Option<PathBuf>) -> DiagAccumulator {
        DiagAccumulator::with_mode(out_path, DiagMode::Off)
    }

    /// An accumulator reporting to `out_path` under an
    /// explicit diag `mode`. The mode only gates the capture
    /// level (manifest, forward fingerprints, sidecars); the
    /// timing fold is identical in every mode.
    #[must_use]
    pub fn with_mode(out_path: Option<PathBuf>, mode: DiagMode) -> DiagAccumulator {
        DiagAccumulator {
            out_path,
            mode,
            by_kernel: BTreeMap::new(),
            total_records: 0,
            total_ns: 0,
            drain_failures: 0,
            finished: false,
            manifest: None,
            pending_model: None,
            capture_records: Vec::new(),
        }
    }

    /// An accumulator whose report file is whatever
    /// [`DIAG_OUT_ENV`] names in the current environment
    /// (unset: channel only), under the mode [`DIAG_ENV`]
    /// requests. Both are read once, at construction, so a
    /// run's destination and level cannot move mid-flight.
    #[must_use]
    pub fn from_env() -> DiagAccumulator {
        DiagAccumulator::with_mode(
            std::env::var_os(DIAG_OUT_ENV).map(PathBuf::from),
            DiagMode::from_env(),
        )
    }

    /// The diag mode this accumulator runs at.
    #[must_use]
    pub fn mode(&self) -> DiagMode {
        self.mode
    }

    /// Whether this accumulator records capture data
    /// (manifest and forward fingerprints).
    #[must_use]
    pub fn is_capture(&self) -> bool {
        self.mode.is_capture()
    }

    /// The report file this accumulator writes at finish, if
    /// it has one.
    #[must_use]
    pub fn out_path(&self) -> Option<&std::path::Path> {
        self.out_path.as_deref()
    }

    /// Dispatch records folded so far.
    #[must_use]
    pub fn total_records(&self) -> u64 {
        self.total_records
    }

    /// Drains that failed (and were reported on the channel)
    /// so far.
    #[must_use]
    pub fn drain_failures(&self) -> u64 {
        self.drain_failures
    }

    /// Names of the kernels folded so far, in name order.
    #[must_use]
    pub fn kernel_names(&self) -> Vec<&'static str> {
        self.by_kernel.keys().copied().collect()
    }

    /// Fold resolved records into the running aggregates:
    /// the same per-kernel sums [`summarize`] computes, kept
    /// incrementally.
    fn fold_records(&mut self, records: &[DispatchRecord]) {
        for r in records {
            self.total_records += 1;
            self.total_ns += r.duration_ns;
            let entry = self
                .by_kernel
                .entry(r.kernel)
                .or_insert_with(|| KernelSummary {
                    kernel: r.kernel.to_string(),
                    count: 0,
                    total_ns: 0,
                    total_bytes: 0,
                });
            entry.count += 1;
            entry.total_ns += r.duration_ns;
            entry.total_bytes += r.weight_bytes;
        }
    }

    /// Drain the recorder once and fold whatever it resolved
    /// into the running aggregates. Returns how many records
    /// the drain resolved. A failed drain is counted and
    /// reported through the diag channel; it is never
    /// propagated, because diagnostics must not fail the
    /// generation they observe.
    pub fn drain_and_fold(
        &mut self,
        recorder: &DiagRecorder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> usize {
        match recorder.drain(device, queue) {
            Ok(_) => {
                let records = recorder.take_records();
                let n = records.len();
                self.fold_records(&records);
                n
            }
            Err(e) => {
                self.drain_failures += 1;
                eprintln!("[wgpu-compute-diag] drain failed: {e}");
                0
            }
        }
    }

    /// The summary table over everything folded so far, in
    /// the exact [`render_summary`] format.
    #[must_use]
    pub fn render_csv(&self) -> String {
        let mut rows: Vec<KernelSummary> = self.by_kernel.values().cloned().collect();
        rows.sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then(a.kernel.cmp(&b.kernel)));
        render_summaries(&rows, self.total_ns, self.total_records)
    }

    /// Finish the run's report, once: print the tally line
    /// through the diag channel and write the summary table
    /// to the report file when one is configured and any
    /// records were folded. Under capture, the manifest and
    /// fingerprint sidecars are written first (their own
    /// emptiness rule: a begun manifest or any capture record
    /// is enough), so a capture run leaves its diffable record
    /// even when it folded no dispatch timings. `dropped` is
    /// the recorder's lifetime drop count, passed in because
    /// the accumulator does not own the recorder. Later calls
    /// are no-ops. Returns whether this call performed the
    /// finish.
    pub fn write_report(&mut self, dropped: u64) -> bool {
        if self.finished {
            return false;
        }
        self.finished = true;
        self.write_capture_sidecars();
        if self.total_records == 0 && dropped == 0 && self.drain_failures == 0 {
            return true;
        }
        let failures = if self.drain_failures == 0 {
            String::new()
        } else {
            format!(", {} drain failures", self.drain_failures)
        };
        match &self.out_path {
            Some(path) if self.total_records > 0 => match std::fs::write(path, self.render_csv()) {
                Ok(()) => eprintln!(
                    "[wgpu-compute-diag] session report: {} dispatches across {} kernels, \
                         {dropped} dropped{failures}, report written to {}",
                    self.total_records,
                    self.by_kernel.len(),
                    path.display()
                ),
                Err(e) => eprintln!(
                    "[wgpu-compute-diag] session report: {} dispatches across {} kernels, \
                         {dropped} dropped{failures}, report write to {} failed: {e}",
                    self.total_records,
                    self.by_kernel.len(),
                    path.display()
                ),
            },
            _ => eprintln!(
                "[wgpu-compute-diag] session report: {} dispatches across {} kernels, \
                 {dropped} dropped{failures}, no report file ({DIAG_OUT_ENV} unset)",
                self.total_records,
                self.by_kernel.len()
            ),
        }
        true
    }
}

// ----------------------------------------------------------------
// Capture level: data fingerprints and the run manifest.
//
// Timing answers "how long did each dispatch take". Capture
// answers the question timing cannot: "what did the run
// actually compute". A session running at the capture level
// emits a run manifest when it starts (what binary, what
// adapter and driver, what the resolved configuration was,
// which model file, what session shape) and records a
// fingerprint of every completed forward's output logits, so
// a wrong-data report stops being an argument about whose
// numbers look right: two capture runs diff mechanically, and
// the diff names the first forward where they diverge.
// ----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timestamps::manifest::tests::sample_manifest;
    use crate::timestamps::recorder::tests::record;

    #[test]
    fn accumulator_folds_and_renders_like_the_collector() {
        // The session-side fold must aggregate exactly what
        // summarize() computes over the raw records, across
        // any number of drains: the rendered table over the
        // folded state is byte-identical to render_summary
        // over the concatenated record set.
        let records = vec![
            record("k1_q4k_gemv", 100, 300),
            record("k4_rmsnorm", 0, 900),
            record("k1_q4k_gemv", 300, 100),
        ];
        let mut acc = DiagAccumulator::new(None);
        assert_eq!(acc.total_records(), 0);
        assert!(acc.kernel_names().is_empty());
        acc.fold_records(&records);
        assert_eq!(acc.total_records(), 3);
        assert_eq!(acc.kernel_names(), vec!["k1_q4k_gemv", "k4_rmsnorm"]);
        assert_eq!(acc.render_csv(), render_summary(&records));
        acc.fold_records(&records);
        assert_eq!(acc.total_records(), 6);
        let doubled: Vec<DispatchRecord> = records.iter().chain(&records).cloned().collect();
        assert_eq!(acc.render_csv(), render_summary(&doubled));
    }
    #[test]
    fn accumulator_writes_its_report_once() {
        let path =
            std::env::temp_dir().join(format!("wgpu-compute-diag-acc-{}.csv", std::process::id()));
        let _ = std::fs::remove_file(&path);

        // Nothing folded and nothing dropped: the finish is
        // performed (and spent) but no file appears.
        let mut empty = DiagAccumulator::new(Some(path.clone()));
        assert!(empty.write_report(0));
        assert!(!path.exists(), "an empty run writes no report file");
        assert!(!empty.write_report(0), "the finish happens once");

        // Records folded: the file lands with the summary
        // table, and a second finish neither rewrites it nor
        // reports again.
        let mut acc = DiagAccumulator::new(Some(path.clone()));
        acc.fold_records(&[record("k1_q4k_gemv", 100, 300)]);
        assert!(acc.write_report(2));
        let text = std::fs::read_to_string(&path).expect("report file written");
        assert!(text.contains("k1_q4k_gemv,1,"), "report rows: {text}");
        assert!(text.contains("TOTAL,1,"), "report total: {text}");
        std::fs::write(&path, "sentinel").expect("plant sentinel");
        assert!(!acc.write_report(2));
        assert_eq!(
            std::fs::read_to_string(&path).expect("sentinel readable"),
            "sentinel",
            "a second finish must not rewrite the report"
        );
        let _ = std::fs::remove_file(&path);
    }
    #[test]
    fn accumulator_capture_flow_writes_both_sidecars() {
        let dir =
            std::env::temp_dir().join(format!("wgpu-compute-diag-capture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("run.csv");
        let mut acc = DiagAccumulator::with_mode(Some(out.clone()), DiagMode::Capture);
        acc.begin_manifest(sample_manifest());
        assert!(acc.manifest_json().is_some());
        let first = acc
            .record_forward(CaptureRecord::KIND_FORWARD, &[0.0, 1.0, 0.5])
            .expect("capture records");
        assert_eq!(first.seq, 0);
        assert_eq!(first.argmax, Some(1));
        acc.record_forward(CaptureRecord::KIND_BLOCK, &[2.0, 1.0])
            .expect("block records");
        acc.record_argmax(42, 3.25).expect("argmax records");
        acc.record_spec_round(&[10, 11, 12], 2)
            .expect("round records");
        assert_eq!(acc.capture_record_count(), 4);
        assert!(acc.write_report(0));
        let manifest_path = manifest_sidecar_path(&out);
        let capture_path = capture_sidecar_path(&out);
        let manifest_text = std::fs::read_to_string(&manifest_path).expect("manifest sidecar");
        assert!(manifest_text.contains("\"diag_mode\":\"capture\""));
        let capture_text = std::fs::read_to_string(&capture_path).expect("capture sidecar");
        let parsed = parse_capture_csv(&capture_text).expect("sidecar parses");
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[3].kind, CaptureRecord::KIND_ROUND);
        assert_eq!(parsed[3].accepted, Some(2));
        assert!(diff_capture_records(&parsed, acc.capture_records()).identical());
        // A second finish writes nothing again.
        assert!(!acc.write_report(0));

        // Timing mode: capture entry points are all inert and
        // no sidecars appear beside the report.
        let tout = dir.join("timing.csv");
        let mut timing = DiagAccumulator::with_mode(Some(tout.clone()), DiagMode::Timing);
        assert!(timing
            .record_forward(CaptureRecord::KIND_FORWARD, &[1.0])
            .is_none());
        assert!(timing.record_spec_round(&[1], 1).is_none());
        timing.begin_manifest(sample_manifest());
        assert!(timing.manifest_json().is_none());
        timing.fold_records(&[record("k1_q4k_gemv", 100, 300)]);
        assert!(timing.write_report(0));
        assert!(!manifest_sidecar_path(&tout).exists());
        assert!(!capture_sidecar_path(&tout).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn accumulator_note_model_file_fills_the_manifest() {
        let dir = std::env::temp_dir().join(format!(
            "wgpu-compute-diag-notemodel-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"GGUF note-model contents").expect("write model");
        let mut acc = DiagAccumulator::with_mode(None, DiagMode::Capture);
        // Noted BEFORE the manifest begins: held as pending
        // and merged at begin.
        acc.note_model_file(&model).expect("note before begin");
        acc.begin_manifest(sample_manifest());
        let json = acc.manifest_json().expect("manifest begun");
        let fields = manifest_fields(&json);
        let path = fields
            .iter()
            .find(|(k, _)| k == "model.path")
            .map(|(_, v)| v.as_str());
        assert_eq!(path, Some(model.display().to_string().as_str()));
        // Noted AFTER begin: replaces the manifest's model.
        let other = dir.join("other.gguf");
        std::fs::write(&other, b"GGUF other contents, different bytes").expect("write other");
        acc.note_model_file(&other).expect("note after begin");
        let fields = manifest_fields(&acc.manifest_json().expect("manifest still there"));
        let size = fields
            .iter()
            .find(|(k, _)| k == "model.size_bytes")
            .map(|(_, v)| v.as_str());
        assert_eq!(size, Some("36"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
