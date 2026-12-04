//! Run manifests: the hand-rolled JSON writer, parser, and field diff.

use super::*;

use super::capture::{push_json_pairs, push_json_string};

/// This crate's version: the build half of the manifest
/// every run can state without help.
#[must_use]
pub fn build_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The source revision the binary was built from, when the
/// build exported `ITAK_GIT_HASH`; `"unknown"` otherwise.
/// Never guessed: a manifest that cannot know says so.
#[must_use]
pub fn build_git() -> &'static str {
    option_env!("ITAK_GIT_HASH").unwrap_or("unknown")
}

/// A run's manifest: everything a capture run states about
/// itself when its session starts, so a later diff can first
/// answer "were these even the same run" before it compares
/// a single fingerprint. Rendered as one JSON document
/// ([`RunManifest::render_json`]), printed on the diag
/// channel at session start and written to the
/// `.manifest.json` sidecar at finish.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunManifest {
    /// The diag mode the run executed at (`capture`).
    pub diag_mode: String,
    /// Crate version ([`build_version`]).
    pub build_version: String,
    /// Source revision ([`build_git`]).
    pub git: String,
    /// Adapter name as the driver reported it.
    pub adapter_name: String,
    /// Adapter backend (`Vulkan` on the GPU path).
    pub adapter_backend: String,
    /// Adapter device type classification.
    pub adapter_device_type: String,
    /// Driver name string from the adapter.
    pub adapter_driver: String,
    /// Driver info string from the adapter.
    pub adapter_driver_info: String,
    /// The resolved configuration, as ordered (name, value)
    /// pairs: every `WGPU_COMPUTE_*` value the run actually
    /// resolved, in its resolved form, not the raw env text.
    pub resolved_config: Vec<(String, String)>,
    /// The model file, when one was noted or registered.
    pub model: Option<ModelFileInfo>,
    /// The session's own shape, as ordered (name, value)
    /// pairs (kind, layer count, capacities, as applicable).
    pub session: Vec<(String, String)>,
}

impl RunManifest {
    /// Render the manifest as one compact JSON document.
    /// Field order is fixed as written here, so two renders
    /// of the same manifest are byte-identical.
    #[must_use]
    pub fn render_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"format\":\"wgpu-compute-diag-manifest\",\"format_version\":1");
        out.push_str(",\"diag_mode\":");
        push_json_string(&mut out, &self.diag_mode);
        out.push_str(",\"build\":{\"version\":");
        push_json_string(&mut out, &self.build_version);
        out.push_str(",\"git\":");
        push_json_string(&mut out, &self.git);
        out.push_str("},\"adapter\":{\"name\":");
        push_json_string(&mut out, &self.adapter_name);
        out.push_str(",\"backend\":");
        push_json_string(&mut out, &self.adapter_backend);
        out.push_str(",\"device_type\":");
        push_json_string(&mut out, &self.adapter_device_type);
        out.push_str(",\"driver\":");
        push_json_string(&mut out, &self.adapter_driver);
        out.push_str(",\"driver_info\":");
        push_json_string(&mut out, &self.adapter_driver_info);
        out.push_str("},\"resolved_config\":");
        push_json_pairs(&mut out, &self.resolved_config);
        out.push_str(",\"model\":");
        match &self.model {
            None => out.push_str("null"),
            Some(m) => {
                out.push_str("{\"path\":");
                push_json_string(&mut out, &m.path);
                out.push_str(",\"size_bytes\":");
                out.push_str(&m.size_bytes.to_string());
                out.push_str(",\"fingerprint\":");
                push_json_string(&mut out, &m.fingerprint);
                out.push_str(",\"fingerprint_method\":");
                push_json_string(&mut out, &m.method);
                out.push('}');
            }
        }
        out.push_str(",\"session\":");
        push_json_pairs(&mut out, &self.session);
        out.push('}');
        out
    }
}

/// Extract a manifest JSON document's scalar leaves as
/// (dotted path, value) pairs, sorted by path: strings
/// unescaped, numbers and literals as written, a `null`
/// object member as the value `"null"`. Deliberately a
/// small reader for the manifest shape [`RunManifest::render_json`]
/// emits (objects of scalars, one level of nesting), not a
/// general JSON parser: it stops at the first malformation
/// and returns what it has.
#[must_use]
pub fn manifest_fields(json: &str) -> Vec<(String, String)> {
    let bytes = json.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();
    manifest_skip_ws(bytes, &mut pos);
    if pos < bytes.len() && bytes[pos] == b'{' {
        manifest_object(bytes, &mut pos, "", &mut out);
    }
    out.sort();
    out
}

/// Compare two manifests' field sets ([`manifest_fields`]
/// output): one line per field that differs, is missing, or
/// is extra, sorted by field path. An empty result means the
/// manifests state the same run.
#[must_use]
pub fn diff_manifest_fields(a: &[(String, String)], b: &[(String, String)]) -> Vec<String> {
    let am: BTreeMap<&str, &str> = a.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let bm: BTreeMap<&str, &str> = b.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut diffs = Vec::new();
    for (k, av) in &am {
        match bm.get(k) {
            None => diffs.push(format!("{k}: only in first ({av})")),
            Some(bv) if bv != av => diffs.push(format!("{k}: {av} != {bv}")),
            _ => {}
        }
    }
    for (k, bv) in &bm {
        if !am.contains_key(k) {
            diffs.push(format!("{k}: only in second ({bv})"));
        }
    }
    diffs
}

fn manifest_skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

/// Read one JSON string at `pos` (which must sit on its
/// opening quote), returning its unescaped contents and
/// advancing past the closing quote. `None` on malformation.
fn manifest_string(bytes: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let c = bytes[*pos];
        *pos += 1;
        match c {
            b'"' => return Some(out),
            b'\\' => {
                if *pos >= bytes.len() {
                    return None;
                }
                let e = bytes[*pos];
                *pos += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if *pos + 4 > bytes.len() {
                            return None;
                        }
                        let hex = std::str::from_utf8(&bytes[*pos..*pos + 4]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(code).unwrap_or('?'));
                        *pos += 4;
                    }
                    _ => return None,
                }
            }
            _ => {
                // Multi-byte UTF-8 passes through byte by
                // byte; the buffer is valid UTF-8 on both
                // sides of the escape handling, so collect
                // the raw byte and rebuild at the end is not
                // an option mid-string. Push the byte's char
                // via a one-byte re-decode: bytes >= 0x80 are
                // continuation/lead bytes of the original
                // &str, so decode the full sequence here.
                if c < 0x80 {
                    out.push(c as char);
                } else {
                    let width = if c >= 0xF0 {
                        4
                    } else if c >= 0xE0 {
                        3
                    } else {
                        2
                    };
                    let start = *pos - 1;
                    let end = (start + width).min(bytes.len());
                    match std::str::from_utf8(&bytes[start..end]) {
                        Ok(s) => {
                            out.push_str(s);
                            *pos = end;
                        }
                        Err(_) => return None,
                    }
                }
            }
        }
    }
    None
}

/// Parse one JSON value at `pos`, recording scalar leaves
/// under the dotted `path`. Objects recurse; anything else
/// scalar is recorded as written.
fn manifest_value(bytes: &[u8], pos: &mut usize, path: &str, out: &mut Vec<(String, String)>) {
    manifest_skip_ws(bytes, pos);
    if *pos >= bytes.len() {
        return;
    }
    match bytes[*pos] {
        b'{' => manifest_object(bytes, pos, path, out),
        b'"' => {
            if let Some(s) = manifest_string(bytes, pos) {
                out.push((path.to_string(), s));
            }
        }
        b'[' => {
            // The manifest shape carries no arrays; skip a
            // balanced one without recording it.
            let mut depth = 0usize;
            while *pos < bytes.len() {
                let c = bytes[*pos];
                *pos += 1;
                match c {
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            break;
                        }
                    }
                    b'"' => {
                        *pos -= 1;
                        let _ = manifest_string(bytes, pos);
                    }
                    _ => {}
                }
            }
        }
        _ => {
            let start = *pos;
            while *pos < bytes.len()
                && !matches!(bytes[*pos], b',' | b'}' | b']')
                && !bytes[*pos].is_ascii_whitespace()
            {
                *pos += 1;
            }
            if *pos > start {
                if let Ok(s) = std::str::from_utf8(&bytes[start..*pos]) {
                    out.push((path.to_string(), s.to_string()));
                }
            }
        }
    }
}

fn manifest_object(bytes: &[u8], pos: &mut usize, prefix: &str, out: &mut Vec<(String, String)>) {
    // Caller has verified the current byte is '{'.
    *pos += 1;
    loop {
        manifest_skip_ws(bytes, pos);
        if *pos >= bytes.len() {
            return;
        }
        if bytes[*pos] == b'}' {
            *pos += 1;
            return;
        }
        let Some(key) = manifest_string(bytes, pos) else {
            return;
        };
        manifest_skip_ws(bytes, pos);
        if *pos >= bytes.len() || bytes[*pos] != b':' {
            return;
        }
        *pos += 1;
        let path = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        manifest_value(bytes, pos, &path, out);
        manifest_skip_ws(bytes, pos);
        if *pos < bytes.len() && bytes[*pos] == b',' {
            *pos += 1;
            continue;
        }
        if *pos < bytes.len() && bytes[*pos] == b'}' {
            *pos += 1;
        }
        return;
    }
}

/// The capture half of [`DiagAccumulator`]: manifest,
/// forward fingerprints, and the sidecar finish. Every entry
/// point is a no-op (returning `None` where it returns a
/// record) unless the accumulator's mode is
/// [`DiagMode::Capture`], so timing and off runs pay one mode
/// check per forward and nothing else.
impl DiagAccumulator {
    /// Begin the run manifest at session start: restamp its
    /// mode field from this accumulator's own mode (the
    /// accumulator is the authority on the level it runs
    /// at), fill its model section from a model file noted
    /// earlier ([`DiagAccumulator::note_model_file`]) or,
    /// failing that, the process registration
    /// ([`registered_model_file`]), then print it on the diag
    /// channel. The stored manifest is what the finish writes
    /// to the `.manifest.json` sidecar. A no-op outside
    /// capture mode.
    pub fn begin_manifest(&mut self, mut manifest: RunManifest) {
        if !self.is_capture() {
            return;
        }
        manifest.diag_mode = self.mode.name().to_string();
        if manifest.model.is_none() {
            manifest.model = self.pending_model.take().or_else(registered_model_file);
        }
        eprintln!("[wgpu-compute-diag] manifest: {}", manifest.render_json());
        self.manifest = Some(manifest);
    }

    /// Fingerprint the model file at `path` into the
    /// manifest: into the begun manifest when there is one,
    /// held as pending for [`DiagAccumulator::begin_manifest`]
    /// when there is not yet.
    ///
    /// # Errors
    ///
    /// The `io` error from [`fingerprint_model_file`].
    pub fn note_model_file(&mut self, path: &Path) -> std::io::Result<()> {
        let info = fingerprint_model_file(path)?;
        match &mut self.manifest {
            Some(manifest) => manifest.model = Some(info),
            None => self.pending_model = Some(info),
        }
        Ok(())
    }

    /// The begun manifest rendered as JSON, when one was
    /// begun.
    #[must_use]
    pub fn manifest_json(&self) -> Option<String> {
        self.manifest.as_ref().map(RunManifest::render_json)
    }

    /// Stamp one (name, value) pair into the begun manifest's
    /// session section, replacing an existing pair of the same
    /// name: the post-construction reporting seam for session
    /// events the construction-time manifest cannot know yet
    /// (the prefix store's restored token count is the first
    /// consumer). Capture-gated like every entry point in this
    /// impl: outside capture mode, or before a manifest was
    /// begun, it records nothing.
    pub fn note_session_pair(&mut self, name: &str, value: String) {
        if !self.is_capture() {
            return;
        }
        if let Some(manifest) = &mut self.manifest {
            match manifest.session.iter_mut().find(|(n, _)| n == name) {
                Some(pair) => pair.1 = value,
                None => manifest.session.push((name.to_string(), value)),
            }
        }
    }

    /// The capture records recorded so far, in order.
    #[must_use]
    pub fn capture_records(&self) -> &[CaptureRecord] {
        &self.capture_records
    }

    /// How many capture records were recorded so far.
    #[must_use]
    pub fn capture_record_count(&self) -> usize {
        self.capture_records.len()
    }

    fn push_capture(
        &mut self,
        kind: &'static str,
        values: u64,
        hash: String,
        argmax: Option<u32>,
        accepted: Option<u64>,
    ) -> CaptureRecord {
        let record = CaptureRecord {
            seq: self.capture_records.len() as u64,
            kind,
            values,
            hash,
            argmax,
            accepted,
        };
        eprintln!(
            "[wgpu-compute-diag] capture #{} {} values={} hash={} argmax={} accepted={}",
            record.seq,
            record.kind,
            record.values,
            record.hash,
            record
                .argmax
                .map_or_else(|| "-".to_string(), |v| v.to_string()),
            record
                .accepted
                .map_or_else(|| "-".to_string(), |v| v.to_string()),
        );
        self.capture_records.push(record.clone());
        record
    }

    /// Record one completed forward's output logits: their
    /// fingerprint, and for a plain `forward` the greedy
    /// token they imply. `kind` is
    /// [`CaptureRecord::KIND_FORWARD`] or
    /// [`CaptureRecord::KIND_BLOCK`] (a block's rows carry no
    /// single argmax). The hash runs over the vector the
    /// caller already read back; capture adds no GPU work and
    /// no readback. Returns the record, or `None` outside
    /// capture mode.
    pub fn record_forward(&mut self, kind: &'static str, logits: &[f32]) -> Option<CaptureRecord> {
        if !self.is_capture() {
            return None;
        }
        let hash = fingerprint_hex(fingerprint_f32(logits));
        let argmax = if kind == CaptureRecord::KIND_FORWARD {
            argmax_of(logits)
        } else {
            None
        };
        Some(self.push_capture(kind, logits.len() as u64, hash, argmax, None))
    }

    /// Record a device-argmax forward's winner: the
    /// fingerprint covers the (id, logit) pair, the only
    /// output that forward reads back. Returns the record,
    /// or `None` outside capture mode.
    pub fn record_argmax(&mut self, id: u32, logit: f32) -> Option<CaptureRecord> {
        if !self.is_capture() {
            return None;
        }
        let mut h = Fnv1a64::new();
        h.update_u64(2);
        h.update_u32_slice(&[id]);
        h.update_f32_slice(&[logit]);
        Some(self.push_capture(
            CaptureRecord::KIND_ARGMAX,
            2,
            fingerprint_hex(h.finish()),
            Some(id),
            None,
        ))
    }

    /// Record one speculative round: the draft's proposed
    /// ids (fingerprinted) and how many of them the target
    /// accepted. Returns the record, or `None` outside
    /// capture mode.
    pub fn record_spec_round(
        &mut self,
        proposed: &[u32],
        accepted: usize,
    ) -> Option<CaptureRecord> {
        if !self.is_capture() {
            return None;
        }
        let hash = fingerprint_hex(fingerprint_u32(proposed));
        Some(self.push_capture(
            CaptureRecord::KIND_ROUND,
            proposed.len() as u64,
            hash,
            None,
            Some(accepted as u64),
        ))
    }

    /// Write the capture sidecars at finish (capture mode
    /// only): the manifest JSON beside the report path, and
    /// the capture CSV beside it. Runs when a manifest was
    /// begun or any capture record exists; failures are
    /// reported on the diag channel, never propagated, like
    /// every other diag write.
    pub(crate) fn write_capture_sidecars(&mut self) {
        if !self.is_capture() {
            return;
        }
        if self.manifest.is_none() && self.capture_records.is_empty() {
            return;
        }
        let Some(out) = self.out_path.clone() else {
            eprintln!(
                "[wgpu-compute-diag] capture report: {} records, manifest {}begun, \
                 no sidecar files ({DIAG_OUT_ENV} unset)",
                self.capture_records.len(),
                if self.manifest.is_some() { "" } else { "not " },
            );
            return;
        };
        let mut notes: Vec<String> = Vec::new();
        if let Some(manifest) = &self.manifest {
            let path = manifest_sidecar_path(&out);
            match std::fs::write(&path, format!("{}\n", manifest.render_json())) {
                Ok(()) => notes.push(format!("manifest written to {}", path.display())),
                Err(e) => notes.push(format!("manifest write to {} failed: {e}", path.display())),
            }
        }
        let path = capture_sidecar_path(&out);
        match std::fs::write(&path, render_capture_csv(&self.capture_records)) {
            Ok(()) => notes.push(format!("capture records written to {}", path.display())),
            Err(e) => notes.push(format!(
                "capture records write to {} failed: {e}",
                path.display()
            )),
        }
        eprintln!(
            "[wgpu-compute-diag] capture report: {} records; {}",
            self.capture_records.len(),
            notes.join("; ")
        );
    }
}

/// The sidecar path for a run's manifest: the report path
/// with `.manifest.json` appended (`report.csv` becomes
/// `report.csv.manifest.json`).
#[must_use]
pub fn manifest_sidecar_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".manifest.json");
    PathBuf::from(name)
}

/// The sidecar path for a run's capture records: the report
/// path with `.capture.csv` appended.
#[must_use]
pub fn capture_sidecar_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".capture.csv");
    PathBuf::from(name)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample_manifest() -> RunManifest {
        RunManifest {
            diag_mode: "capture".to_string(),
            build_version: build_version().to_string(),
            git: "unknown".to_string(),
            adapter_name: "AMD Radeon RX 7900 XTX".to_string(),
            adapter_backend: "Vulkan".to_string(),
            adapter_device_type: "DiscreteGpu".to_string(),
            adapter_driver: "radv".to_string(),
            adapter_driver_info: "Mesa 26.0.8".to_string(),
            resolved_config: vec![
                ("diag".to_string(), "capture".to_string()),
                ("mmv_max_rows".to_string(), "16".to_string()),
                // The staged-flash resolution rides the sample
                // because it rides both sessions' real manifests
                // (ResidentSession::capture_manifest and its
                // DflashSession mirror stamp `flash_staged`
                // beside the other switch pairs): the defaults-
                // confirmation session (bench/defaults-
                // confirmation-2026-11-07.md, leg 2) found the
                // resolution observable nowhere in the manifest
                // or any shipped log line, and this pair is the
                // fix. The pin keeps the rendered-field shape
                // honest for the key the sessions now emit.
                ("flash_staged".to_string(), "true".to_string()),
            ],
            model: None,
            session: vec![
                ("kind".to_string(), "resident".to_string()),
                ("layers".to_string(), "52".to_string()),
            ],
        }
    }
    #[test]
    fn manifest_renders_and_its_fields_diff() {
        let manifest = sample_manifest();
        let json = manifest.render_json();
        assert!(json.contains("\"format\":\"wgpu-compute-diag-manifest\""));
        assert!(json.contains("\"model\":null"));
        let fields = manifest_fields(&json);
        let lookup = |key: &str| {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(lookup("diag_mode"), Some("capture"));
        assert_eq!(lookup("adapter.driver"), Some("radv"));
        assert_eq!(lookup("adapter.driver_info"), Some("Mesa 26.0.8"));
        assert_eq!(lookup("resolved_config.mmv_max_rows"), Some("16"));
        assert_eq!(lookup("resolved_config.flash_staged"), Some("true"));
        assert_eq!(lookup("session.layers"), Some("52"));
        assert_eq!(lookup("model"), Some("null"));
        // Identical manifests diff to nothing.
        assert!(diff_manifest_fields(&fields, &fields).is_empty());
        // A driver change diffs to exactly that field.
        let mut other = sample_manifest();
        other.adapter_driver_info = "Mesa 25.3".to_string();
        let diffs = diff_manifest_fields(&fields, &manifest_fields(&other.render_json()));
        assert_eq!(diffs.len(), 1, "diffs: {diffs:?}");
        assert!(
            diffs[0].starts_with("adapter.driver_info"),
            "diff: {}",
            diffs[0]
        );
        // A noted model file renders as an object and its
        // fingerprint becomes a diffable field.
        let mut with_model = sample_manifest();
        with_model.model = Some(ModelFileInfo {
            path: "C:\\models\\weird \"quoted\" name.gguf".to_string(),
            size_bytes: 16_756_683_904,
            fingerprint: "0123456789abcdef".to_string(),
            method: MODEL_FINGERPRINT_METHOD.to_string(),
        });
        let fields = manifest_fields(&with_model.render_json());
        let lookup = |key: &str| {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(lookup("model.size_bytes"), Some("16756683904"));
        assert_eq!(lookup("model.fingerprint"), Some("0123456789abcdef"));
        assert_eq!(
            lookup("model.path"),
            Some("C:\\models\\weird \"quoted\" name.gguf"),
            "an escaped path round-trips through the field reader"
        );
    }
}
