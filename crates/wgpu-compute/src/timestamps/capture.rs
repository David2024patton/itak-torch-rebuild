//! Capture records: the CSV format, its parser, and the diff.

#[cfg(test)]
use super::fingerprint::fingerprint_f32;

/// One capture record: a single thing a capture run computed,
/// in run order. Forwards carry their output logits'
/// fingerprint; rounds carry the draft's proposed ids'
/// fingerprint plus the accepted count. Records are the unit
/// the diff utility compares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureRecord {
    /// Record index within the run, from 0, in record order.
    pub seq: u64,
    /// Record kind: one of the `KIND_*` constants.
    pub kind: &'static str,
    /// Values fingerprinted: the logits length for forward
    /// kinds, 2 for an argmax record (the id/logit pair), the
    /// proposed count for a round.
    pub values: u64,
    /// The data fingerprint, 16 lowercase hex digits.
    pub hash: String,
    /// The forward's greedy token, when the record carries
    /// one (`forward` and `argmax` records).
    pub argmax: Option<u32>,
    /// Draft tokens accepted this round (`round` records).
    pub accepted: Option<u64>,
}

impl CaptureRecord {
    /// A plain forward's finished logits (`forward`).
    pub const KIND_FORWARD: &'static str = "forward";
    /// A device-argmax forward's winner (`forward_argmax`).
    pub const KIND_ARGMAX: &'static str = "argmax";
    /// A block forward's finished logits, every row
    /// (`forward_block_capturing`).
    pub const KIND_BLOCK: &'static str = "block";
    /// One speculative round: proposed ids plus acceptance.
    pub const KIND_ROUND: &'static str = "round";

    /// This record as one capture CSV row (no trailing
    /// newline); empty fields for data the kind does not
    /// carry.
    #[must_use]
    pub fn to_csv_row(&self) -> String {
        format!(
            "{},{},{},{},{},{}",
            self.seq,
            self.kind,
            self.values,
            self.hash,
            self.argmax.map_or_else(String::new, |v| v.to_string()),
            self.accepted.map_or_else(String::new, |v| v.to_string()),
        )
    }
}

/// The capture CSV header line; a capture sidecar is this
/// line plus one [`CaptureRecord::to_csv_row`] per record.
pub const CAPTURE_CSV_HEADER: &str = "seq,kind,values,hash,argmax,accepted";

/// Render capture records as the capture CSV document.
#[must_use]
pub fn render_capture_csv(records: &[CaptureRecord]) -> String {
    let mut out = String::from(CAPTURE_CSV_HEADER);
    out.push('\n');
    for r in records {
        out.push_str(&r.to_csv_row());
        out.push('\n');
    }
    out
}

/// Parse a capture CSV document back into records, the
/// exact inverse of [`render_capture_csv`].
///
/// # Errors
///
/// A `String` naming the line when the header differs, a
/// row has the wrong field count, a kind is not one of the
/// four record kinds, or a number does not parse.
pub fn parse_capture_csv(text: &str) -> std::result::Result<Vec<CaptureRecord>, String> {
    let mut lines = text.lines();
    let header = lines.next().ok_or("empty capture csv")?;
    if header != CAPTURE_CSV_HEADER {
        return Err(format!("bad capture csv header: {header:?}"));
    }
    let mut records = Vec::new();
    for (i, line) in lines.enumerate() {
        if line.is_empty() {
            continue;
        }
        let lineno = i + 2;
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != 6 {
            return Err(format!(
                "capture csv line {lineno}: {} fields, want 6",
                fields.len()
            ));
        }
        let bad = |what: &str, s: &str| format!("capture csv line {lineno}: bad {what} {s:?}");
        let seq = fields[0]
            .parse::<u64>()
            .map_err(|_| bad("seq", fields[0]))?;
        let kind = match fields[1] {
            "forward" => CaptureRecord::KIND_FORWARD,
            "argmax" => CaptureRecord::KIND_ARGMAX,
            "block" => CaptureRecord::KIND_BLOCK,
            "round" => CaptureRecord::KIND_ROUND,
            other => return Err(format!("capture csv line {lineno}: unknown kind {other:?}")),
        };
        let values = fields[2]
            .parse::<u64>()
            .map_err(|_| bad("values", fields[2]))?;
        let argmax = if fields[4].is_empty() {
            None
        } else {
            Some(
                fields[4]
                    .parse::<u32>()
                    .map_err(|_| bad("argmax", fields[4]))?,
            )
        };
        let accepted = if fields[5].is_empty() {
            None
        } else {
            Some(
                fields[5]
                    .parse::<u64>()
                    .map_err(|_| bad("accepted", fields[5]))?,
            )
        };
        records.push(CaptureRecord {
            seq,
            kind,
            values,
            hash: fields[3].to_string(),
            argmax,
            accepted,
        });
    }
    Ok(records)
}

/// The first point where two capture record sequences
/// disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureDivergence {
    /// Sequence number of the diverging record.
    pub seq: u64,
    /// The field that differs: `kind`, `values`, `hash`,
    /// `argmax`, `accepted`, or `presence` (one run has a
    /// record the other lacks).
    pub field: &'static str,
    /// The first run's record at the divergence, when it has
    /// one.
    pub a: Option<CaptureRecord>,
    /// The second run's record at the divergence, when it
    /// has one.
    pub b: Option<CaptureRecord>,
}

/// The outcome of diffing two capture record sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureDiff {
    /// Records compared before the outcome was decided: all
    /// of them when identical, the diverging index + 1 when
    /// not.
    pub compared: u64,
    /// The first divergence, or `None` when the sequences
    /// agree record for record.
    pub divergence: Option<CaptureDivergence>,
}

impl CaptureDiff {
    /// Whether the two sequences are record-for-record equal.
    #[must_use]
    pub fn identical(&self) -> bool {
        self.divergence.is_none()
    }
}

/// Diff two capture record sequences position by position:
/// the first record whose sequence number, kind, value count,
/// fingerprint, argmax, or accepted count differs is the
/// divergence, and a length mismatch diverges at the first
/// record only one run has. This is the mechanical answer to
/// "where did the wrong run go wrong": every record before the named step agrees in sequence, kind, value count, fingerprint, argmax, and accepted count; fingerprint agreement is change-detector evidence, not proof the values were identical.
#[must_use]
pub fn diff_capture_records(a: &[CaptureRecord], b: &[CaptureRecord]) -> CaptureDiff {
    let shared = a.len().min(b.len());
    for i in 0..shared {
        let (x, y) = (&a[i], &b[i]);
        let field = if x.seq != y.seq {
            Some("seq")
        } else if x.kind != y.kind {
            Some("kind")
        } else if x.values != y.values {
            Some("values")
        } else if x.hash != y.hash {
            Some("hash")
        } else if x.argmax != y.argmax {
            Some("argmax")
        } else if x.accepted != y.accepted {
            Some("accepted")
        } else {
            None
        };
        if let Some(field) = field {
            return CaptureDiff {
                compared: (i + 1) as u64,
                divergence: Some(CaptureDivergence {
                    seq: x.seq,
                    field,
                    a: Some(x.clone()),
                    b: Some(y.clone()),
                }),
            };
        }
    }
    if a.len() != b.len() {
        let (longer_a, extra) = if a.len() > b.len() {
            (true, a[shared].clone())
        } else {
            (false, b[shared].clone())
        };
        return CaptureDiff {
            compared: (shared + 1) as u64,
            divergence: Some(CaptureDivergence {
                seq: extra.seq,
                field: "presence",
                a: longer_a.then_some(extra.clone()),
                b: (!longer_a).then_some(extra),
            }),
        };
    }
    CaptureDiff {
        compared: shared as u64,
        divergence: None,
    }
}

/// Escape a string for the manifest JSON: quotes, backslash,
/// and control characters; everything else passes through
/// (the manifest is UTF-8 text, read by humans and by
/// [`manifest_fields`]).
fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    out.push_str(&json_escape(value));
    out.push('"');
}

pub(crate) fn push_json_pairs(out: &mut String, pairs: &[(String, String)]) {
    out.push('{');
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_string(out, k);
        out.push(':');
        push_json_string(out, v);
    }
    out.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture_record(
        seq: u64,
        kind: &'static str,
        hash: &str,
        argmax: Option<u32>,
        accepted: Option<u64>,
    ) -> CaptureRecord {
        CaptureRecord {
            seq,
            kind,
            values: 4,
            hash: hash.to_string(),
            argmax,
            accepted,
        }
    }
    #[test]
    fn capture_csv_round_trips_through_parse() {
        let records = vec![
            capture_record(
                0,
                CaptureRecord::KIND_FORWARD,
                "d9c063aea94e0421",
                Some(17),
                None,
            ),
            capture_record(
                1,
                CaptureRecord::KIND_ARGMAX,
                "aaaaaaaaaaaaaaaa",
                Some(3),
                None,
            ),
            capture_record(2, CaptureRecord::KIND_BLOCK, "bbbbbbbbbbbbbbbb", None, None),
            capture_record(
                3,
                CaptureRecord::KIND_ROUND,
                "c3bd5d17f5820309",
                None,
                Some(5),
            ),
        ];
        let text = render_capture_csv(&records);
        assert!(text.starts_with(CAPTURE_CSV_HEADER));
        let parsed = parse_capture_csv(&text).expect("our own csv parses");
        assert_eq!(parsed, records);
        // Malformed input refuses with a locating message.
        assert!(parse_capture_csv("").is_err());
        assert!(parse_capture_csv("seq,kind,values,hash,argmax\n").is_err());
        let bad = format!("{CAPTURE_CSV_HEADER}\n0,weird,4,aa,,\n");
        assert!(parse_capture_csv(&bad).unwrap_err().contains("line 2"));
    }
    #[test]
    fn capture_diff_names_the_first_divergence() {
        let a = vec![
            capture_record(0, CaptureRecord::KIND_FORWARD, "aa", Some(1), None),
            capture_record(1, CaptureRecord::KIND_FORWARD, "bb", Some(2), None),
            capture_record(2, CaptureRecord::KIND_ROUND, "cc", None, Some(4)),
        ];
        assert!(diff_capture_records(&a, &a).identical());
        assert_eq!(diff_capture_records(&a, &a).compared, 3);
        // A hash change at seq 1: everything before it is
        // proven equal, and the diff names seq 1 and the field.
        let mut b = a.clone();
        b[1].hash = "bd".to_string();
        let diff = diff_capture_records(&a, &b);
        let div = diff.divergence.expect("a divergence");
        assert_eq!(div.seq, 1);
        assert_eq!(div.field, "hash");
        assert_eq!(diff.compared, 2);
        // An acceptance change is its own field.
        let mut c = a.clone();
        c[2].accepted = Some(3);
        let div = diff_capture_records(&a, &c).divergence.expect("divergence");
        assert_eq!(div.seq, 2);
        assert_eq!(div.field, "accepted");
        // A sequence-number change is its own field too: two
        // runs whose records agree in content but not in seq
        // are not record-for-record equal.
        let mut d = a.clone();
        d[1].seq = 7;
        let div = diff_capture_records(&a, &d).divergence.expect("divergence");
        assert_eq!(div.field, "seq");
        assert_eq!(div.seq, 1);
        // A run that stops early diverges by presence at the
        // first record it lacks.
        let div = diff_capture_records(&a, &a[..2])
            .divergence
            .expect("divergence");
        assert_eq!(div.seq, 2);
        assert_eq!(div.field, "presence");
        assert!(div.a.is_some());
        assert!(div.b.is_none());
    }
    /// Cost probe for the bench note (not a gate): run with
    /// `--ignored --nocapture` to print what one forward's
    /// fingerprint costs at Glimmer's vocab (202,048 values)
    /// and at a full block (16 rows of it).
    #[test]
    #[ignore]
    fn capture_hash_cost_measurement() {
        let vocab: Vec<f32> = (0..202_048).map(|i| (i % 977) as f32 * 0.25).collect();
        let block: Vec<f32> = vocab.iter().copied().cycle().take(202_048 * 16).collect();
        let start = std::time::Instant::now();
        let mut acc = 0u64;
        for _ in 0..200 {
            acc ^= fingerprint_f32(&vocab);
        }
        let per_vocab = start.elapsed() / 200;
        let start = std::time::Instant::now();
        for _ in 0..20 {
            acc ^= fingerprint_f32(&block);
        }
        let per_block = start.elapsed() / 20;
        eprintln!(
            "fingerprint_f32: vocab 202048 values in {:?} ({:.1} MB/s of f32 data), \
             block 16x vocab in {:?} (checksum {acc:016x})",
            per_vocab,
            (202_048 * 4) as f64 / per_vocab.as_secs_f64() / 1.0e6,
            per_block,
        );
    }
}
