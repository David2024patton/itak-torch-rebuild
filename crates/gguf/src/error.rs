//! Error types for the GGUF loader.
//!
//! Design rule (from the 2026-10-29 audit of the old Go loader): every
//! failure is loud and names the thing that failed. There is no error path
//! in this crate that substitutes placeholder data.

use std::fmt;

/// Result alias for loader operations.
pub type Result<T> = std::result::Result<T, GgufError>;

/// Everything that can go wrong while parsing or loading a GGUF file.
#[derive(Debug)]
pub enum GgufError {
    /// Underlying I/O failure (opening or reading the file).
    Io(std::io::Error),
    /// The first four bytes were not the `GGUF` magic.
    BadMagic {
        /// The four bytes actually found.
        found: [u8; 4],
    },
    /// GGUF format version other than 3.
    UnsupportedVersion(u32),
    /// The file ended before a structure was complete.
    Truncated {
        /// What was being read when the file ran out.
        context: &'static str,
        /// Byte offset where the read started.
        offset: u64,
        /// Bytes the read needed.
        needed: u64,
        /// Total file size in bytes.
        file_len: u64,
    },
    /// A dequantize call whose buffer length is not the exact on-disk
    /// length for the element count and type.
    DequantLengthMismatch {
        /// Human-readable name of the tensor's type.
        tensor_type: &'static str,
        /// Element count the caller asked to dequantize.
        elements: u64,
        /// Byte length those elements need, or `None` when the count is
        /// not a whole number of blocks for the type.
        expected: Option<u64>,
        /// Byte length of the buffer actually passed.
        actual: u64,
    },
    /// A metadata key or tensor name was not valid UTF-8.
    InvalidUtf8 {
        /// What the string was (metadata key, tensor name, string value).
        context: &'static str,
    },
    /// A metadata value type id that GGUF does not define.
    UnknownMetadataType(u32),
    /// A string/array length or element count that cannot fit in memory.
    LengthOverflow {
        /// What carried the impossible length.
        context: &'static str,
    },
    /// A tensor was requested by name and is not in the file.
    MissingTensor(String),
    /// A tensor's element count is not a whole number of quantization blocks.
    BadElementCount {
        /// Tensor name.
        tensor: String,
        /// Element count from the tensor directory.
        elements: u64,
        /// Block size of the tensor's type.
        block_size: u64,
    },
    /// A tensor's declared data range falls outside the file.
    TensorOutOfBounds {
        /// Tensor name.
        tensor: String,
        /// Absolute byte offset of the tensor data.
        offset: u64,
        /// Byte length of the tensor data.
        len: u64,
        /// Total file size in bytes.
        file_len: u64,
    },
    /// A tensor uses a type this loader does not dequantize. This is a hard
    /// error by design: the old loader silently substituted random weights
    /// for types it could not read, and that defect class is banned here.
    UnsupportedTensorType {
        /// Tensor name.
        tensor: String,
        /// Mainline ggml type id from the file.
        type_id: u32,
        /// Human-readable type name, or `unknown` for unassigned ids.
        type_name: String,
    },
    /// A structural rule of the GGUF format was violated.
    InvalidFormat {
        /// The structure being parsed.
        context: &'static str,
        /// What was wrong, in plain words.
        detail: String,
    },
    /// A metadata key the caller required is absent.
    MissingMetadata(String),
    /// A metadata key exists but holds a different value type than asked for.
    MetadataTypeMismatch {
        /// Metadata key.
        key: String,
        /// Type the caller asked for.
        expected: &'static str,
        /// Type actually stored in the file.
        found: &'static str,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::BadMagic { found } => {
                write!(f, "bad magic: expected GGUF, found {found:?}")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {v} (this loader reads version 3)")
            }
            Self::Truncated {
                context,
                offset,
                needed,
                file_len,
            } => write!(
                f,
                "file truncated reading {context}: need {needed} bytes at offset {offset}, file is {file_len} bytes"
            ),
            Self::DequantLengthMismatch {
                tensor_type,
                elements,
                expected,
                actual,
            } => write!(
                f,
                "dequantize {tensor_type}: {elements} elements need {expected:?} bytes, got {actual}"
            ),
            Self::InvalidUtf8 { context } => write!(f, "invalid UTF-8 in {context}"),
            Self::UnknownMetadataType(id) => write!(f, "unknown metadata value type id {id}"),
            Self::LengthOverflow { context } => {
                write!(f, "declared length for {context} overflows addressable memory")
            }
            Self::MissingTensor(name) => write!(f, "tensor not found: {name}"),
            Self::BadElementCount {
                tensor,
                elements,
                block_size,
            } => write!(
                f,
                "tensor {tensor}: element count {elements} is not a multiple of block size {block_size}"
            ),
            Self::TensorOutOfBounds {
                tensor,
                offset,
                len,
                file_len,
            } => write!(
                f,
                "tensor {tensor}: data range [{offset}, {}) exceeds file length {file_len}",
                offset.saturating_add(*len)
            ),
            Self::UnsupportedTensorType {
                tensor,
                type_id,
                type_name,
            } => write!(
                f,
                "tensor {tensor}: unsupported type {type_name} (ggml type id {type_id}); this loader dequantizes F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K only"
            ),
            Self::InvalidFormat { context, detail } => {
                write!(f, "invalid GGUF format in {context}: {detail}")
            }
            Self::MissingMetadata(key) => write!(f, "metadata key not found: {key}"),
            Self::MetadataTypeMismatch {
                key,
                expected,
                found,
            } => write!(
                f,
                "metadata key {key}: expected {expected}, found {found}"
            ),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl GgufError {
    /// Emit this error through the crate's diagnostic channel and
    /// return it unchanged: the construction seam every error site
    /// in the crate routes through (`GgufError::Variant { .. }
    /// .logged()`), so a refusal is recorded exactly once, at the
    /// point it is created, before it propagates (diag.rs documents
    /// the same contract). The variant-to-event mapping lives in
    /// [`emit`](Self::emit), whose match is exhaustive: adding a
    /// variant fails compilation there until the new variant has
    /// an event name and fields, so a new error cannot be born
    /// silent by forgetting a call at its construction sites.
    pub(crate) fn logged(self) -> Self {
        self.emit();
        self
    }

    /// The one place a variant becomes a diag event. Field shapes
    /// follow the crate's `key=value` convention and, where the
    /// parser had hand-written events before this seam existed,
    /// keep those event names (bad_magic, missing_tensor, ...).
    fn emit(&self) {
        let (event, fields) = match self {
            Self::Io(e) => ("io_error", format!("error={e}")),
            Self::BadMagic { found } => ("bad_magic", format!("found={found:?}")),
            Self::UnsupportedVersion(v) => ("unsupported_version", format!("version={v}")),
            Self::Truncated {
                context,
                offset,
                needed,
                file_len,
            } => (
                "truncated",
                format!("context={context} offset={offset} needed={needed} file_len={file_len}"),
            ),
            Self::DequantLengthMismatch {
                tensor_type,
                elements,
                expected,
                actual,
            } => (
                "dequant_length_mismatch",
                format!("type={tensor_type} elements={elements} expected={expected:?} actual={actual}"),
            ),
            Self::InvalidUtf8 { context } => ("invalid_utf8", format!("context={context}")),
            Self::UnknownMetadataType(id) => ("unknown_metadata_type", format!("type_id={id}")),
            Self::LengthOverflow { context } => ("length_overflow", format!("context={context}")),
            Self::MissingTensor(name) => ("missing_tensor", format!("name={name}")),
            Self::BadElementCount {
                tensor,
                elements,
                block_size,
            } => (
                "bad_element_count",
                format!("tensor={tensor} elements={elements} block_size={block_size}"),
            ),
            Self::TensorOutOfBounds {
                tensor,
                offset,
                len,
                file_len,
            } => (
                "tensor_out_of_bounds",
                format!("name={tensor} offset={offset} len={len} file_len={file_len}"),
            ),
            Self::UnsupportedTensorType {
                tensor,
                type_id,
                type_name,
            } => (
                "unsupported_type",
                format!("name={tensor} type_id={type_id} type={type_name}"),
            ),
            Self::InvalidFormat { context, detail } => (
                "invalid_format",
                format!("context={context} detail={detail}"),
            ),
            Self::MissingMetadata(key) => ("missing_metadata", format!("key={key}")),
            Self::MetadataTypeMismatch {
                key,
                expected,
                found,
            } => (
                "metadata_type_mismatch",
                format!("key={key} expected={expected} found={found}"),
            ),
        };
        crate::diag::error(event, &fields);
    }
}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        // The conversion is a construction path like any other:
        // an io failure becomes a GgufError here, so it emits
        // here, and the `?` that triggered the conversion does
        // not emit a second time.
        Self::Io(e).logged()
    }
}
