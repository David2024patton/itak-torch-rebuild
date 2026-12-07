//! GGUF metadata: the key-value section between the header and the tensor
//! directory. Values keep the exact type the file stored; the typed getters
//! on [`Metadata`] widen only where the conversion is lossless and report a
//! named mismatch everywhere else.

use crate::error::{GgufError, Result};

/// One metadata value, mirroring the GGUF value-type enum.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    /// Type 0.
    UInt8(u8),
    /// Type 1.
    Int8(i8),
    /// Type 2.
    UInt16(u16),
    /// Type 3.
    Int16(i16),
    /// Type 4.
    UInt32(u32),
    /// Type 5.
    Int32(i32),
    /// Type 6.
    Float32(f32),
    /// Type 7.
    Bool(bool),
    /// Type 8.
    String(String),
    /// Type 9. GGUF arrays are homogeneous; elements share one value type.
    Array(Vec<MetadataValue>),
    /// Type 10.
    UInt64(u64),
    /// Type 11.
    Int64(i64),
    /// Type 12.
    Float64(f64),
}

impl MetadataValue {
    /// Short type name used in mismatch errors.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::UInt8(_) => "u8",
            Self::Int8(_) => "i8",
            Self::UInt16(_) => "u16",
            Self::Int16(_) => "i16",
            Self::UInt32(_) => "u32",
            Self::Int32(_) => "i32",
            Self::Float32(_) => "f32",
            Self::Bool(_) => "bool",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::UInt64(_) => "u64",
            Self::Int64(_) => "i64",
            Self::Float64(_) => "f64",
        }
    }

    /// The GGUF value-type id for this variant.
    pub fn type_id(&self) -> u32 {
        match self {
            Self::UInt8(_) => 0,
            Self::Int8(_) => 1,
            Self::UInt16(_) => 2,
            Self::Int16(_) => 3,
            Self::UInt32(_) => 4,
            Self::Int32(_) => 5,
            Self::Float32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::UInt64(_) => 10,
            Self::Int64(_) => 11,
            Self::Float64(_) => 12,
        }
    }

    /// Lossless view as u64, for the unsigned and small signed integers.
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt8(v) => Some(u64::from(*v)),
            Self::UInt16(v) => Some(u64::from(*v)),
            Self::UInt32(v) => Some(u64::from(*v)),
            Self::UInt64(v) => Some(*v),
            Self::Int8(v) => u64::try_from(i64::from(*v)).ok(),
            Self::Int16(v) => u64::try_from(i64::from(*v)).ok(),
            Self::Int32(v) => u64::try_from(i64::from(*v)).ok(),
            Self::Int64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Lossless view as i64.
    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::UInt8(v) => Some(i64::from(*v)),
            Self::UInt16(v) => Some(i64::from(*v)),
            Self::UInt32(v) => Some(i64::from(*v)),
            Self::UInt64(v) => i64::try_from(*v).ok(),
            Self::Int8(v) => Some(i64::from(*v)),
            Self::Int16(v) => Some(i64::from(*v)),
            Self::Int32(v) => Some(i64::from(*v)),
            Self::Int64(v) => Some(*v),
            _ => None,
        }
    }

    /// View as f64: exact for f32/f64, and for integers only when
    /// the value converts to f64 and back exactly. Every integer
    /// at or below 2^53 in magnitude is exact in f64; larger
    /// integers are not all exact, so no view or conversion in
    /// this path grants an integer above the bound, and readers
    /// refuse those through the named mismatch.
    fn as_f64(&self) -> Option<f64> {
        const TWO_POW_53: u64 = 1 << 53;
        match self {
            Self::Float32(v) => Some(f64::from(*v)),
            Self::Float64(v) => Some(*v),
            _ => self
                .as_i64()
                .and_then(|v| {
                    let f = v as f64;
                    if v.unsigned_abs() <= TWO_POW_53 && f as i64 == v {
                        Some(f)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    self.as_u64().and_then(|v| {
                        let f = v as f64;
                        if v <= TWO_POW_53 && f as u64 == v {
                            Some(f)
                        } else {
                            None
                        }
                    })
                }),
        }
    }
}

/// The full metadata section of one GGUF file, in file order.
#[derive(Debug, Clone, Default)]
pub struct Metadata {
    entries: Vec<(String, MetadataValue)>,
}

impl Metadata {
    pub(crate) fn from_entries(entries: Vec<(String, MetadataValue)>) -> Self {
        Self { entries }
    }

    /// Number of key-value pairs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the section is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate keys and values in file order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &MetadataValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Raw lookup; `None` when the key is absent.
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Raw lookup that fails loudly when the key is absent.
    pub fn require(&self, key: &str) -> Result<&MetadataValue> {
        self.get(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()).logged())
    }

    /// The typed getters' shared refusal: the key is absent, or it
    /// holds a different type than the getter reads. This helper is
    /// a construction seam of its own (every getter's mismatch
    /// leaves through it), so the emission lives here, once.
    fn mismatch(&self, key: &str, expected: &'static str) -> GgufError {
        let err = match self.get(key) {
            None => GgufError::MissingMetadata(key.to_string()),
            Some(v) => GgufError::MetadataTypeMismatch {
                key: key.to_string(),
                expected,
                found: v.type_name(),
            },
        };
        err.logged()
    }

    /// Integer read as u32. Accepts any integer type whose value fits.
    pub fn get_u32(&self, key: &str) -> Result<u32> {
        let v = self.get_u64(key)?;
        u32::try_from(v).map_err(|_| self.mismatch(key, "u32"))
    }

    /// Integer read as u64. Accepts any integer type whose value fits.
    pub fn get_u64(&self, key: &str) -> Result<u64> {
        match self.require(key)?.as_u64() {
            Some(v) => Ok(v),
            None => Err(self.mismatch(key, "u64")),
        }
    }

    /// Integer read as i64. Accepts any integer type whose value fits.
    pub fn get_i64(&self, key: &str) -> Result<i64> {
        match self.require(key)?.as_i64() {
            Some(v) => Ok(v),
            None => Err(self.mismatch(key, "i64")),
        }
    }

    /// Float read as f32. Accepts f32 storage, and f64 storage only
    /// when the value narrows to f32 exactly (the module's lossless
    /// contract): a lossy narrowing refuses with the mismatch error
    /// instead of silently returning a different number. NaN
    /// narrows to NaN and the infinities narrow to themselves, so
    /// non-finite values are accepted, not refused as a mismatch.
    pub fn get_f32(&self, key: &str) -> Result<f32> {
        match self.require(key)? {
            MetadataValue::Float32(v) => Ok(*v),
            MetadataValue::Float64(v) => {
                let narrowed = *v as f32;
                if v.is_nan() || f64::from(narrowed) == *v {
                    Ok(narrowed)
                } else {
                    Err(self.mismatch(key, "f32"))
                }
            }
            _ => Err(self.mismatch(key, "f32")),
        }
    }

    /// Float read as f64. Accepts f32 and f64 storage.
    pub fn get_f64(&self, key: &str) -> Result<f64> {
        match self.require(key)?.as_f64() {
            Some(v) => Ok(v),
            None => Err(self.mismatch(key, "f64")),
        }
    }

    /// Strict bool read.
    pub fn get_bool(&self, key: &str) -> Result<bool> {
        match self.require(key)? {
            MetadataValue::Bool(v) => Ok(*v),
            _ => Err(self.mismatch(key, "bool")),
        }
    }

    /// Strict string read.
    pub fn get_string(&self, key: &str) -> Result<&str> {
        match self.require(key)? {
            MetadataValue::String(v) => Ok(v.as_str()),
            _ => Err(self.mismatch(key, "string")),
        }
    }

    /// Optional string read: `Ok(None)` when absent, error when present
    /// with the wrong type.
    pub fn opt_string(&self, key: &str) -> Result<Option<&str>> {
        match self.get(key) {
            None => Ok(None),
            Some(MetadataValue::String(v)) => Ok(Some(v.as_str())),
            Some(_) => Err(self.mismatch(key, "string")),
        }
    }

    /// Optional u32 read: `Ok(None)` when absent.
    pub fn opt_u32(&self, key: &str) -> Result<Option<u32>> {
        match self.get(key) {
            None => Ok(None),
            Some(_) => self.get_u32(key).map(Some),
        }
    }

    /// Optional f32 read: `Ok(None)` when absent.
    pub fn opt_f32(&self, key: &str) -> Result<Option<f32>> {
        match self.get(key) {
            None => Ok(None),
            Some(_) => self.get_f32(key).map(Some),
        }
    }

    /// Optional bool read: `Ok(None)` when absent, error when
    /// present with the wrong type.
    pub fn opt_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.get(key) {
            None => Ok(None),
            Some(_) => self.get_bool(key).map(Some),
        }
    }

    /// Optional u32 array read: `Ok(None)` when absent, error when
    /// present with the wrong type or an unconvertible element.
    pub fn opt_u32_array(&self, key: &str) -> Result<Option<Vec<u32>>> {
        match self.get(key) {
            None => Ok(None),
            Some(_) => self.get_u32_array(key).map(Some),
        }
    }

    /// Optional array read: `Ok(None)` when absent, error when
    /// present with the wrong type. The array sibling of the
    /// `opt_*` scalar reads, for optional array probes (a draft
    /// model's sliding-window pattern, for example) whose absence
    /// is a legitimate answer and must not build the strict
    /// getter's missing-key refusal.
    pub fn opt_array(&self, key: &str) -> Result<Option<&Vec<MetadataValue>>> {
        match self.get(key) {
            None => Ok(None),
            Some(MetadataValue::Array(v)) => Ok(Some(v)),
            Some(_) => Err(self.mismatch(key, "array")),
        }
    }

    /// Array read: the raw element list.
    pub fn get_array(&self, key: &str) -> Result<&Vec<MetadataValue>> {
        match self.require(key)? {
            MetadataValue::Array(v) => Ok(v),
            _ => Err(self.mismatch(key, "array")),
        }
    }

    /// Array of strings read (tokenizer vocabularies, merges, and friends).
    pub fn get_string_array(&self, key: &str) -> Result<Vec<String>> {
        let arr = self.get_array(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                MetadataValue::String(s) => out.push(s.clone()),
                other => {
                    return Err(GgufError::MetadataTypeMismatch {
                        key: key.to_string(),
                        expected: "array of string",
                        found: other.type_name(),
                    }
                    .logged())
                }
            }
        }
        Ok(out)
    }

    /// Array of i32 read (token type ids and similar small tables).
    pub fn get_i32_array(&self, key: &str) -> Result<Vec<i32>> {
        let arr = self.get_array(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item.as_i64().and_then(|v| i32::try_from(v).ok()) {
                Some(v) => out.push(v),
                None => {
                    return Err(GgufError::MetadataTypeMismatch {
                        key: key.to_string(),
                        expected: "array of i32",
                        found: item.type_name(),
                    }
                    .logged())
                }
            }
        }
        Ok(out)
    }

    /// Array of u32 read (for example per-layer head counts in hybrid
    /// architectures).
    pub fn get_u32_array(&self, key: &str) -> Result<Vec<u32>> {
        let arr = self.get_array(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item.as_u64().and_then(|v| u32::try_from(v).ok()) {
                Some(v) => out.push(v),
                None => {
                    return Err(GgufError::MetadataTypeMismatch {
                        key: key.to_string(),
                        expected: "array of u32",
                        found: item.type_name(),
                    }
                    .logged())
                }
            }
        }
        Ok(out)
    }

    /// Array of f32 read (for example RoPE scaling factor tables).
    pub fn get_f32_array(&self, key: &str) -> Result<Vec<f32>> {
        let arr = self.get_array(key)?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                MetadataValue::Float32(v) => out.push(*v),
                MetadataValue::Float64(v) => {
                    // Same exactness gate as get_f32: a lossy
                    // narrowing refuses instead of silently
                    // returning a different number.
                    let narrowed = *v as f32;
                    if v.is_nan() || f64::from(narrowed) == *v {
                        out.push(narrowed);
                    } else {
                        return Err(GgufError::MetadataTypeMismatch {
                            key: key.to_string(),
                            expected: "array of f32",
                            found: item.type_name(),
                        }
                        .logged());
                    }
                }
                other => {
                    return Err(GgufError::MetadataTypeMismatch {
                        key: key.to_string(),
                        expected: "array of f32",
                        found: other.type_name(),
                    }
                    .logged())
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diag;

    #[test]
    fn type_mismatch_refusal_emits_its_diag_event() {
        // A previously silent path: the typed getters' mismatch
        // helper constructed MetadataTypeMismatch with no diag
        // call anywhere near it. The refusal must now be on the
        // diagnostic channel, proven against the captured events,
        // not against the source. The probe key is unique to this
        // test, so no parallel test's events can satisfy the
        // assertion.
        let md = Metadata::from_entries(vec![(
            "lane_g_probe.count".to_string(),
            MetadataValue::String("not a number".to_string()),
        )]);
        let err = md
            .get_u32("lane_g_probe.count")
            .expect_err("a string value is not a u32");
        assert!(
            matches!(err, GgufError::MetadataTypeMismatch { .. }),
            "error: {err}"
        );
        assert!(
            diag::captured_errors().iter().any(|l| {
                l.contains("event=metadata_type_mismatch") && l.contains("key=lane_g_probe.count")
            }),
            "the mismatch refusal must emit its diag event"
        );
    }

    #[test]
    fn missing_key_refusal_emits_its_diag_event() {
        let md = Metadata::from_entries(vec![]);
        let err = md
            .require("lane_g_probe.absent")
            .expect_err("an absent key refuses");
        assert!(matches!(err, GgufError::MissingMetadata(_)), "error: {err}");
        assert!(
            diag::captured_errors().iter().any(|l| {
                l.contains("event=missing_metadata") && l.contains("key=lane_g_probe.absent")
            }),
            "the missing-key refusal must emit its diag event"
        );
    }

    #[test]
    fn opt_getters_are_silent_when_the_key_is_absent() {
        // The optional reads exist for probes whose absence is a
        // legitimate answer (an arch's optional override key, for
        // example). They must answer Ok(None) without constructing
        // the MissingMetadata refusal, so no missing_metadata event
        // fires for the probe key. The key is unique to this test.
        let md = Metadata::from_entries(vec![]);
        assert_eq!(md.opt_f32("lane_opt_probe.absent").unwrap(), None);
        assert_eq!(md.opt_u32("lane_opt_probe.absent").unwrap(), None);
        assert_eq!(md.opt_string("lane_opt_probe.absent").unwrap(), None);
        assert_eq!(md.opt_array("lane_opt_probe.absent").unwrap(), None);
        assert!(
            !diag::captured_errors()
                .iter()
                .any(|l| l.contains("lane_opt_probe.absent")),
            "an absent optional key must not emit any diag error"
        );
    }

    #[test]
    fn opt_getter_still_refuses_a_wrong_type_loudly() {
        // Silence is for absence only: a present key holding the
        // wrong kind of value refuses through the same mismatch seam
        // as the strict getters, event included.
        let md = Metadata::from_entries(vec![(
            "lane_opt_probe.wrong_type".to_string(),
            MetadataValue::String("not a float".to_string()),
        )]);
        let err = md
            .opt_f32("lane_opt_probe.wrong_type")
            .expect_err("a string value is not an f32");
        assert!(
            matches!(err, GgufError::MetadataTypeMismatch { .. }),
            "error: {err}"
        );
        assert!(
            diag::captured_errors().iter().any(|l| {
                l.contains("event=metadata_type_mismatch")
                    && l.contains("key=lane_opt_probe.wrong_type")
            }),
            "the wrong-type refusal must emit its diag event"
        );
    }

    #[test]
    fn opt_array_round_trips_a_present_array() {
        // The present-and-correct case: the elements come back
        // untouched, in file order.
        let md = Metadata::from_entries(vec![(
            "lane_opt_probe.pattern".to_string(),
            MetadataValue::Array(vec![
                MetadataValue::Bool(true),
                MetadataValue::Bool(false),
                MetadataValue::Bool(true),
            ]),
        )]);
        let items = md
            .opt_array("lane_opt_probe.pattern")
            .unwrap()
            .expect("a present array reads as Some");
        assert_eq!(items.len(), 3);
        assert!(matches!(items[0], MetadataValue::Bool(true)));
        assert!(matches!(items[1], MetadataValue::Bool(false)));
        assert!(matches!(items[2], MetadataValue::Bool(true)));
    }

    #[test]
    fn get_f64_refuses_integers_beyond_exact_range() {
        // Every integer at or below 2^53 in magnitude is exact in
        // f64 and reads fine; larger integers are not all exact
        // (2^53 + 1 rounds to 2^53 in f64), so both the signed and
        // unsigned routes must return no view for them and get_f64
        // must refuse through the named mismatch.
        let md = Metadata::from_entries(vec![
            (
                "lane_f64_probe.exact".to_string(),
                MetadataValue::UInt64(1 << 53),
            ),
            (
                "lane_f64_probe.over_u".to_string(),
                MetadataValue::UInt64((1 << 53) + 1),
            ),
            (
                "lane_f64_probe.over_i".to_string(),
                MetadataValue::Int64(-((1 << 53) + 1)),
            ),
            ("lane_f64_probe.small".to_string(), MetadataValue::Int32(-7)),
        ]);
        assert_eq!(
            md.get_f64("lane_f64_probe.exact").unwrap(),
            (1u64 << 53) as f64
        );
        assert_eq!(md.get_f64("lane_f64_probe.small").unwrap(), -7.0);
        for key in ["lane_f64_probe.over_u", "lane_f64_probe.over_i"] {
            let err = md.get_f64(key).expect_err("beyond-range must refuse");
            assert!(
                matches!(err, GgufError::MetadataTypeMismatch { .. }),
                "error: {err}"
            );
        }
    }

    #[test]
    fn get_f32_from_f64_requires_exact_narrowing() {
        // 0.5 is exactly representable in f32 and reads fine; 0.1
        // is not, and must refuse by name instead of silently
        // returning the narrowed value. Same per-element rule for
        // arrays.
        let md = Metadata::from_entries(vec![
            (
                "lane_f32_probe.exact".to_string(),
                MetadataValue::Float64(0.5),
            ),
            (
                "lane_f32_probe.lossy".to_string(),
                MetadataValue::Float64(0.1),
            ),
            (
                "lane_f32_probe.arr".to_string(),
                MetadataValue::Array(vec![
                    MetadataValue::Float64(0.25),
                    MetadataValue::Float64(0.1),
                ]),
            ),
        ]);
        assert_eq!(md.get_f32("lane_f32_probe.exact").unwrap(), 0.5f32);
        let err = md
            .get_f32("lane_f32_probe.lossy")
            .expect_err("a lossy narrowing must refuse");
        assert!(
            matches!(err, GgufError::MetadataTypeMismatch { .. }),
            "error: {err}"
        );
        let err = md
            .get_f32_array("lane_f32_probe.arr")
            .expect_err("a lossy array element must refuse");
        assert!(
            matches!(err, GgufError::MetadataTypeMismatch { .. }),
            "error: {err}"
        );
    }

    #[test]
    fn get_f32_accepts_nan_and_infinities_from_f64() {
        let md = Metadata::from_entries(vec![
            (
                "lane_f32_probe.nan".to_string(),
                MetadataValue::Float64(f64::NAN),
            ),
            (
                "lane_f32_probe.pos_inf".to_string(),
                MetadataValue::Float64(f64::INFINITY),
            ),
            (
                "lane_f32_probe.neg_inf".to_string(),
                MetadataValue::Float64(f64::NEG_INFINITY),
            ),
            (
                "lane_f32_probe.nan_arr".to_string(),
                MetadataValue::Array(vec![MetadataValue::Float64(f64::NAN)]),
            ),
        ]);
        assert!(md.get_f32("lane_f32_probe.nan").unwrap().is_nan());
        assert_eq!(
            md.get_f32("lane_f32_probe.pos_inf").unwrap(),
            f32::INFINITY
        );
        assert_eq!(
            md.get_f32("lane_f32_probe.neg_inf").unwrap(),
            f32::NEG_INFINITY
        );
        let arr = md.get_f32_array("lane_f32_probe.nan_arr").unwrap();
        assert_eq!(arr.len(), 1);
        assert!(arr[0].is_nan());
    }

    #[test]
    fn opt_array_still_refuses_a_wrong_type_loudly() {
        // The array sibling of the scalar rule above: silence is
        // for absence only. A present key holding a non-array
        // value refuses through the mismatch seam, event
        // included. The probe key is unique to this test.
        let md = Metadata::from_entries(vec![(
            "lane_opt_probe.wrong_type_array".to_string(),
            MetadataValue::String("not an array".to_string()),
        )]);
        let err = md
            .opt_array("lane_opt_probe.wrong_type_array")
            .expect_err("a string value is not an array");
        assert!(
            matches!(err, GgufError::MetadataTypeMismatch { .. }),
            "error: {err}"
        );
        assert!(
            diag::captured_errors().iter().any(|l| {
                l.contains("event=metadata_type_mismatch")
                    && l.contains("key=lane_opt_probe.wrong_type_array")
            }),
            "the wrong-type refusal must emit its diag event"
        );
    }
}
