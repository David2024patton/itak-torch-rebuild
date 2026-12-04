//! The GGUF file parser and tensor loader.
//!
//! Parse order follows the format: magic, version, counts, metadata
//! key-values, tensor directory, alignment padding, tensor data. Validation is done once at parse time for everything that can be checked without dequantizing: element counts against block geometry for supported types, and the data ranges of supported tensors against the file length, so a malformed supported tensor fails at open, not mid-run. A tensor of an unsupported type has no computable length; it is refused by name when a read is attempted (see tensor_bytes).
//!
//! Loading is by name and fails loudly: absent tensor, unsupported type,
//! out-of-bounds data are all hard errors. There is deliberately no API
//! that returns placeholder or partially-filled weights.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use crate::dequant;
use crate::diag;
use crate::error::{GgufError, Result};
use crate::ggml::{type_name, GgmlType};
use crate::metadata::{Metadata, MetadataValue};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const SUPPORTED_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u32 = 32;

/// One entry of the tensor directory.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    rel_offset: u64,
    elements: u64,
}

impl TensorInfo {
    /// Tensor name as stored in the file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Dimensions as stored in the file. GGUF stores the contiguous
    /// (row) dimension first: `dims()[0]` is the length of one row.
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Total element count (product of all dimensions).
    pub fn element_count(&self) -> u64 {
        self.elements
    }

    /// Mainline ggml type id as stored in the file.
    pub fn type_id(&self) -> u32 {
        self.type_id
    }

    /// Human-readable ggml type name (for example `Q4_K`, `BF16`).
    pub fn type_name(&self) -> &'static str {
        type_name(self.type_id)
    }

    /// The type, when this loader can dequantize it.
    pub fn ggml_type(&self) -> Option<GgmlType> {
        GgmlType::from_id(self.type_id)
    }

    /// Offset of the tensor data relative to the start of the tensor data
    /// section, exactly as stored in the directory.
    pub fn relative_offset(&self) -> u64 {
        self.rel_offset
    }

    /// On-disk byte length, when the type is supported and the element
    /// count is a whole number of blocks.
    pub fn byte_len(&self) -> Option<u64> {
        self.ggml_type().and_then(|t| t.byte_len(self.elements))
    }
}

/// Backing store for the file image.
///
/// `Owned` is the in-memory buffer handed to
/// [`GgufFile::from_bytes`]. `Mapped` is the on-disk file mapped by
/// [`GgufFile::open`] (PLAN T-2.1): the image occupies no anonymous
/// memory, so opening a model no longer costs its file size in RAM;
/// pages are faulted in by the kernel as tensors are read and can be
/// evicted under memory pressure. Both forms serve the identical
/// byte slice, so nothing downstream of the parse can tell them
/// apart.
#[derive(Debug)]
enum ImageBacking {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

impl ImageBacking {
    /// The whole file image as a byte slice.
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(map) => map,
        }
    }
}

/// Memory-map an opened file for read-only access.
///
/// This is the crate's only unsafe call site (see the crate-level
/// lint note in `lib.rs`).
#[allow(unsafe_code)]
fn map_file(file: &File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: `Mmap::map` is unsafe because the mapping aliases the
    // file's bytes: if another process truncates or rewrites the
    // file while it is mapped, reads of the affected pages can
    // observe changed bytes or fault with SIGBUS past a truncated
    // end instead of returning an error. This loader treats GGUF
    // model files as immutable artifacts for the life of a
    // `GgufFile`: `open` maps the file once, nothing in this crate
    // ever writes through the mapping (it is mapped read-only), and
    // callers must not modify or truncate a file while a `GgufFile`
    // opened from it is alive. That is the standing deployment
    // contract for model files (they are replaced by rename between
    // runs, never edited in place), and it is the same assumption
    // every mmap-backed GGUF reader (llama.cpp included) makes.
    unsafe { memmap2::Mmap::map(file) }
}

/// A parsed GGUF file.
///
/// The file image is either an owned in-memory buffer
/// ([`GgufFile::from_bytes`]) or a memory mapping of the file on
/// disk ([`GgufFile::open`], PLAN T-2.1); the API is the same for
/// both. Everything the engine needs for correctness (typed
/// metadata, per-tensor geometry, checked ranges) is validated
/// here.
#[derive(Debug)]
pub struct GgufFile {
    backing: ImageBacking,
    version: u32,
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    alignment: u32,
    data_start: usize,
}

impl GgufFile {
    /// Open and parse a GGUF file from disk.
    ///
    /// The file is memory-mapped, not read into memory (PLAN T-2.1),
    /// so opening a file costs no anonymous RAM proportional to its
    /// size. The file must not be modified or truncated while the
    /// returned `GgufFile` is alive; see [`map_file`] for the full
    /// contract.
    ///
    /// # Errors
    /// The same named errors as [`GgufFile::from_bytes`] for the
    /// file's contents, plus `Io` when the file cannot be opened or
    /// mapped.
    pub fn open(path: &Path) -> Result<Self> {
        diag::debug("file_open", &format!("path={}", path.display()));
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            // A zero-length file cannot be mapped (and the mapping
            // library refuses it), but it still has a named parse
            // failure: parse the empty image so `open` reports the
            // same `Truncated` error the in-memory path reports.
            return Self::from_bytes(Vec::new());
        }
        let map = map_file(&file)?;
        Self::parse(ImageBacking::Mapped(map))
    }

    /// Parse a GGUF file from an in-memory byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(ImageBacking::Owned(bytes))
    }

    /// Parse a GGUF file from its image backing.
    fn parse(backing: ImageBacking) -> Result<Self> {
        let bytes = backing.as_slice();
        let mut reader = Reader::new(bytes);

        let magic = reader.read_bytes(4, "magic")?;
        if magic != GGUF_MAGIC {
            let found = [magic[0], magic[1], magic[2], magic[3]];
            return Err(GgufError::BadMagic { found }.logged());
        }
        let version = reader.read_u32("version")?;
        if version != SUPPORTED_VERSION {
            return Err(GgufError::UnsupportedVersion(version).logged());
        }
        let tensor_count = reader.read_u64("tensor_count")?;
        let metadata_count = reader.read_u64("metadata_kv_count")?;
        diag::debug(
            "parse_header",
            &format!("version={version} tensors={tensor_count} metadata_kv={metadata_count}"),
        );

        let mut entries = Vec::new();
        let mut seen_keys = std::collections::HashSet::new();
        for _ in 0..metadata_count {
            let key = reader.read_string("metadata key")?;
            let value = read_metadata_value(&mut reader)?;
            if !seen_keys.insert(key.clone()) {
                return Err(GgufError::InvalidFormat {
                    context: "metadata",
                    detail: format!("duplicate metadata key {key}"),
                }
                .logged());
            }
            entries.push((key, value));
        }
        let metadata = Metadata::from_entries(entries);

        let mut tensors = Vec::new();
        let mut index = HashMap::new();
        for _ in 0..tensor_count {
            let name = reader.read_string("tensor name")?;
            let n_dims = reader.read_u32("tensor dimension count")?;
            if !(1..=4).contains(&n_dims) {
                return Err(GgufError::InvalidFormat {
                    context: "tensor directory",
                    detail: format!("tensor {name}: dimension count {n_dims} outside 1..=4"),
                }
                .logged());
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut elements: u64 = 1;
            for _ in 0..n_dims {
                let d = reader.read_u64("tensor dimension")?;
                dims.push(d);
                // ok_or_else, not ok_or: the error must be
                // constructed (and so emitted, via .logged()) only
                // on the failure path, never for a product that fit.
                elements = elements.checked_mul(d).ok_or_else(|| {
                    GgufError::LengthOverflow {
                        context: "tensor element count",
                    }
                    .logged()
                })?;
            }
            let type_id = reader.read_u32("tensor type")?;
            let rel_offset = reader.read_u64("tensor offset")?;
            if let Some(ty) = GgmlType::from_id(type_id) {
                if ty.byte_len(elements).is_none() {
                    return Err(GgufError::BadElementCount {
                        tensor: name,
                        elements,
                        block_size: ty.block_size(),
                    }
                    .logged());
                }
            }
            diag::debug(
                "tensor_dir",
                &format!(
                    "name={name} type={} dims={dims:?} elements={elements} rel_offset={rel_offset}",
                    type_name(type_id)
                ),
            );
            let slot = tensors.len();
            if index.insert(name.clone(), slot).is_some() {
                return Err(GgufError::InvalidFormat {
                    context: "tensor directory",
                    detail: format!("duplicate tensor name {name}"),
                }
                .logged());
            }
            tensors.push(TensorInfo {
                name,
                dims,
                type_id,
                rel_offset,
                elements,
            });
        }

        let alignment = match metadata.opt_u32("general.alignment")? {
            Some(a) => a,
            None => DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 20) {
            return Err(GgufError::InvalidFormat {
                context: "header",
                detail: format!(
                    "general.alignment {alignment} is not a power of two within 1..=1048576"
                ),
            }
            .logged());
        }
        let header_len = reader.position() as u64;
        let data_start_u = align_up(header_len, u64::from(alignment));
        let data_start = usize::try_from(data_start_u).map_err(|_| {
            GgufError::LengthOverflow {
                context: "tensor data offset",
            }
            .logged()
        })?;

        // Bounds-check every supported tensor's data range against the file.
        let file_len = bytes.len() as u64;
        for tensor in &tensors {
            if let Some(len) = tensor.byte_len() {
                // ok_or_else for the same reason as the element
                // count above: construction (and emission) belongs
                // to the failure path only.
                let offset = data_start_u.checked_add(tensor.rel_offset).ok_or_else(|| {
                    GgufError::LengthOverflow {
                        context: "tensor data offset",
                    }
                    .logged()
                })?;
                let in_bounds = offset.checked_add(len).is_some_and(|end| end <= file_len);
                if !in_bounds {
                    return Err(GgufError::TensorOutOfBounds {
                        tensor: tensor.name.clone(),
                        offset,
                        len,
                        file_len,
                    }
                    .logged());
                }
            }
        }

        diag::debug(
            "parse_done",
            &format!(
                "tensors={} metadata_kv={} alignment={alignment} data_start={data_start} file_len={file_len}",
                tensors.len(),
                metadata.len()
            ),
        );

        Ok(Self {
            backing,
            version,
            metadata,
            tensors,
            index,
            alignment,
            data_start,
        })
    }

    /// The whole file image, whichever backing form it has.
    fn bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    /// GGUF format version (always 3 for a successfully parsed file).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The metadata section.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The architecture string (`general.architecture`), the file's own
    /// declaration of what it is.
    pub fn architecture(&self) -> Result<&str> {
        self.metadata.get_string("general.architecture")
    }

    /// Alignment used for the tensor data section.
    pub fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Absolute byte offset where the tensor data section begins.
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// Total file size in bytes.
    pub fn file_len(&self) -> usize {
        self.bytes().len()
    }

    /// All tensor directory entries, in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Tensor names, in file order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(TensorInfo::name)
    }

    /// Whether a tensor with this name exists.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Directory entry for a tensor, or a hard `MissingTensor` error.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        match self.index.get(name) {
            Some(&slot) => Ok(&self.tensors[slot]),
            None => Err(GgufError::MissingTensor(name.to_string()).logged()),
        }
    }

    /// The raw stored bytes of a tensor.
    ///
    /// # Errors
    /// `MissingTensor` when absent; `UnsupportedTensorType` when the type
    /// is not one this loader sizes and dequantizes (a raw read of an
    /// unsized type would be a guess, so it is refused too).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        self.tensor_bytes_for(info)
    }

    fn tensor_bytes_for(&self, info: &TensorInfo) -> Result<&[u8]> {
        let len = match info.byte_len() {
            Some(len) => len,
            None => {
                return Err(GgufError::UnsupportedTensorType {
                    tensor: info.name.clone(),
                    type_id: info.type_id,
                    type_name: type_name(info.type_id).to_string(),
                }
                .logged());
            }
        };
        let start = self
            .data_start
            .checked_add(
                usize::try_from(info.rel_offset).map_err(|_| {
                    GgufError::LengthOverflow {
                        context: "tensor data offset",
                    }
                    .logged()
                })?,
            )
            .ok_or_else(|| {
                GgufError::LengthOverflow {
                    context: "tensor data offset",
                }
                .logged()
            })?;
        let end = start
            .checked_add(usize::try_from(len).map_err(|_| {
                GgufError::LengthOverflow {
                    context: "tensor data offset",
                }
                .logged()
            })?)
            .ok_or_else(|| {
                GgufError::LengthOverflow {
                    context: "tensor data offset",
                }
                .logged()
            })?;
        // Ranges were checked at parse time against the image length;
        // this slice can only fail if the image was mutated behind the
        // API, which the backing forms do not allow from safe code (for
        // the mapped form it would take another process rewriting the
        // file, excluded by the contract on `open`).
        Ok(&self.bytes()[start..end])
    }

    /// Load a tensor fully dequantized to f32.
    ///
    /// # Errors
    /// `MissingTensor` when absent, `UnsupportedTensorType` when the
    /// stored type is not F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, or
    /// Q6_K. No
    /// partial or placeholder data is ever returned.
    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        self.load_f32_for(info)
    }

    /// [`load_f32`](Self::load_f32) from a directory entry directly.
    pub fn load_f32_for(&self, info: &TensorInfo) -> Result<Vec<f32>> {
        let ty = match info.ggml_type() {
            Some(ty) => ty,
            None => {
                return Err(GgufError::UnsupportedTensorType {
                    tensor: info.name.clone(),
                    type_id: info.type_id,
                    type_name: type_name(info.type_id).to_string(),
                }
                .logged());
            }
        };
        let raw = self.tensor_bytes_for(info)?;
        let elements = usize::try_from(info.elements).map_err(|_| {
            GgufError::LengthOverflow {
                context: "tensor element count",
            }
            .logged()
        })?;
        diag::debug(
            "tensor_load",
            &format!(
                "name={} type={} elements={elements} bytes={}",
                info.name,
                info.type_name(),
                raw.len()
            ),
        );
        dequant::dequantize(ty, raw, elements)
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// Byte cursor over the file with format-aware truncation errors.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn read_bytes(&mut self, n: usize, context: &'static str) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(GgufError::Truncated {
                context,
                offset: self.pos as u64,
                needed: n as u64,
                file_len: self.bytes.len() as u64,
            }
            .logged());
        }
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8> {
        Ok(self.read_bytes(1, context)?[0])
    }

    fn read_i8(&mut self, context: &'static str) -> Result<i8> {
        Ok(self.read_u8(context)? as i8)
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16> {
        let b = self.read_bytes(2, context)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self, context: &'static str) -> Result<i16> {
        Ok(self.read_u16(context)? as i16)
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32> {
        let b = self.read_bytes(4, context)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self, context: &'static str) -> Result<i32> {
        Ok(self.read_u32(context)? as i32)
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64> {
        let b = self.read_bytes(8, context)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self, context: &'static str) -> Result<i64> {
        Ok(self.read_u64(context)? as i64)
    }

    fn read_f32(&mut self, context: &'static str) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32(context)?))
    }

    fn read_f64(&mut self, context: &'static str) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64(context)?))
    }

    fn read_bool(&mut self, context: &'static str) -> Result<bool> {
        Ok(self.read_u8(context)? != 0)
    }

    fn read_string(&mut self, context: &'static str) -> Result<String> {
        let len = self.read_u64("string length")?;
        let len =
            usize::try_from(len).map_err(|_| GgufError::LengthOverflow { context }.logged())?;
        let raw = self.read_bytes(len, context)?;
        String::from_utf8(raw.to_vec()).map_err(|_| GgufError::InvalidUtf8 { context }.logged())
    }
}

/// Read one metadata value, dispatching on its GGUF value-type id.
fn read_metadata_value(reader: &mut Reader<'_>) -> Result<MetadataValue> {
    let type_id = reader.read_u32("metadata value type")?;
    let value = match type_id {
        0 => MetadataValue::UInt8(reader.read_u8("metadata u8")?),
        1 => MetadataValue::Int8(reader.read_i8("metadata i8")?),
        2 => MetadataValue::UInt16(reader.read_u16("metadata u16")?),
        3 => MetadataValue::Int16(reader.read_i16("metadata i16")?),
        4 => MetadataValue::UInt32(reader.read_u32("metadata u32")?),
        5 => MetadataValue::Int32(reader.read_i32("metadata i32")?),
        6 => MetadataValue::Float32(reader.read_f32("metadata f32")?),
        7 => MetadataValue::Bool(reader.read_bool("metadata bool")?),
        8 => MetadataValue::String(reader.read_string("metadata string")?),
        9 => {
            let elem_type = reader.read_u32("metadata array element type")?;
            let len = reader.read_u64("metadata array length")?;
            // Every element costs at least one byte on disk; a declared
            // length larger than the rest of the file is impossible.
            if len > reader.remaining() as u64 {
                return Err(GgufError::Truncated {
                    context: "metadata array",
                    offset: reader.position() as u64,
                    needed: len,
                    file_len: reader.bytes.len() as u64,
                }
                .logged());
            }
            let mut items = Vec::new();
            for _ in 0..len {
                items.push(read_metadata_scalar(reader, elem_type)?);
            }
            MetadataValue::Array(items)
        }
        10 => MetadataValue::UInt64(reader.read_u64("metadata u64")?),
        11 => MetadataValue::Int64(reader.read_i64("metadata i64")?),
        12 => MetadataValue::Float64(reader.read_f64("metadata f64")?),
        other => return Err(GgufError::UnknownMetadataType(other).logged()),
    };
    Ok(value)
}

/// Read one array element (arrays cannot nest in GGUF).
fn read_metadata_scalar(reader: &mut Reader<'_>, type_id: u32) -> Result<MetadataValue> {
    let value = match type_id {
        0 => MetadataValue::UInt8(reader.read_u8("array u8")?),
        1 => MetadataValue::Int8(reader.read_i8("array i8")?),
        2 => MetadataValue::UInt16(reader.read_u16("array u16")?),
        3 => MetadataValue::Int16(reader.read_i16("array i16")?),
        4 => MetadataValue::UInt32(reader.read_u32("array u32")?),
        5 => MetadataValue::Int32(reader.read_i32("array i32")?),
        6 => MetadataValue::Float32(reader.read_f32("array f32")?),
        7 => MetadataValue::Bool(reader.read_bool("array bool")?),
        8 => MetadataValue::String(reader.read_string("array string")?),
        10 => MetadataValue::UInt64(reader.read_u64("array u64")?),
        11 => MetadataValue::Int64(reader.read_i64("array i64")?),
        12 => MetadataValue::Float64(reader.read_f64("array f64")?),
        other => return Err(GgufError::UnknownMetadataType(other).logged()),
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_bytes_for_refuses_an_overflowing_offset_by_name() {
        // A forged in-memory TensorInfo whose rel_offset cannot be
        // added to data_start in usize arithmetic: the accessor must
        // refuse with LengthOverflow, not panic or slice a wrapped
        // range. (On the parse path such an offset is rejected
        // earlier, in u64 arithmetic, as TensorOutOfBounds.)
        let file = GgufFile {
            backing: ImageBacking::Owned(vec![0u8; 64]),
            version: 3,
            metadata: Metadata::default(),
            tensors: Vec::new(),
            index: HashMap::new(),
            alignment: 32,
            data_start: 0,
        };
        let info = TensorInfo {
            name: "w".to_string(),
            dims: vec![4],
            type_id: 0,
            rel_offset: u64::MAX,
            elements: 4,
        };
        let err = file.tensor_bytes_for(&info).unwrap_err();
        assert!(
            matches!(
                err,
                GgufError::LengthOverflow {
                    context: "tensor data offset"
                }
            ),
            "wrong error: {err}"
        );
    }
}
