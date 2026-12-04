//! Shared GEMV infrastructure: the grid, row-window, weight
//! handle, activation vocabulary, and f16 packing helpers the
//! GEMV family (K1/K2/K3) and its consumers bind through.
//! Moved verbatim out of `k1_q4k_gemv`, which re-exports every
//! name so existing paths keep working unchanged.

use crate::error::{Result, WgpuError};

/// wgpu's per-dimension dispatch cap on this stack.
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Grid dimensions `(x, y)` for `total` workgroups under the
/// per-dimension cap: x takes as many as it may, y takes the rest,
/// and the shader recovers the flat index as `y * grid_x + x`.
#[must_use]
pub fn grid_dims(total: u64) -> (u32, u32) {
    if total == 0 {
        return (0, 0);
    }
    let x = total.min(u64::from(MAX_WORKGROUPS_PER_DIM)) as u32;
    let y = total.div_ceil(u64::from(x));
    (x, y.min(u64::from(u32::MAX)) as u32)
}

/// A contiguous row window into a projection's input and
/// output buffers, in bytes: a windowed GEMV prepare
/// ([`K1Pipeline::prepare_rows`] and its K2/K3 siblings)
/// binds exactly this window, so the kernel's row 0 is the
/// window's first row and its batch is the window's row
/// count. The window changes only which rows a dispatch
/// covers; the per-row math is the shipped kernel's,
/// untouched.
#[derive(Debug, Clone, Copy)]
pub struct RowWindow {
    /// First row of the window within the caller's buffers.
    pub first_row: u32,
    /// Byte offset of the window's first input row.
    pub in_offset: u64,
    /// Byte length of the window's input rows.
    pub in_bytes: u64,
    /// Byte offset of the window's first output row.
    pub out_offset: u64,
    /// Byte length of the window's output rows.
    pub out_bytes: u64,
}

impl RowWindow {
    /// The input binding for this window: the buffer from
    /// the window's offset, for exactly the window's bytes.
    pub fn in_binding<'a>(&self, buffer: &'a wgpu::Buffer) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: self.in_offset,
            size: std::num::NonZeroU64::new(self.in_bytes),
        })
    }

    /// The output binding for this window (see
    /// [`RowWindow::in_binding`]).
    pub fn out_binding<'a>(&self, buffer: &'a wgpu::Buffer) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: self.out_offset,
            size: std::num::NonZeroU64::new(self.out_bytes),
        })
    }

    /// The diag shape suffix naming the window's first
    /// row, so a chunked dispatch is distinguishable from
    /// a whole-batch one in the timestamp report.
    pub fn stamp_suffix(&self) -> String {
        format!(" win@{}", self.first_row)
    }
}

/// Resolve and validate a row window over a projection's
/// buffers: rows `row_start..row_start + rows` of a tensor
/// with `in_features` input elements per row (at
/// `in_elem_bytes` bytes each) and `out_rows` f32 outputs
/// per row, inside `input` and `output`. Shared by the
/// three GEMV pipelines' windowed prepares.
///
/// # Errors
///
/// [`WgpuError::InvalidTensor`] naming `name` when the
/// window is empty, when it runs past either buffer, or
/// when a window offset is not a multiple of the device's
/// minimum storage-binding offset alignment (a window is
/// a buffer binding, so its offsets carry the binding
/// alignment rule; geometries whose row stride is not a
/// multiple of it cannot be windowed and refuse here, by
/// name, for the caller's fallback to serve whole).
#[allow(clippy::too_many_arguments)]
pub fn resolve_row_window(
    device: &wgpu::Device,
    name: &str,
    in_features: usize,
    in_elem_bytes: u64,
    out_rows: usize,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    row_start: u32,
    rows: u32,
) -> Result<RowWindow> {
    if rows == 0 {
        return Err(WgpuError::InvalidTensor {
            name: format!("{name} call"),
            detail: "row window is empty".to_string(),
        });
    }
    let in_row = in_features as u64 * in_elem_bytes;
    let out_row = out_rows as u64 * 4;
    let end = u64::from(row_start) + u64::from(rows);
    if end * in_row > input.size() || end * out_row > output.size() {
        return Err(WgpuError::InvalidTensor {
            name: format!("{name} call"),
            detail: format!(
                "row window {row_start}..{end} runs past the buffers \
                 (input {} bytes at {in_row} per row, output {} bytes at {out_row} per row)",
                input.size(),
                output.size()
            ),
        });
    }
    let align = u64::from(device.limits().min_storage_buffer_offset_alignment);
    let in_offset = u64::from(row_start) * in_row;
    let out_offset = u64::from(row_start) * out_row;
    if in_offset % align != 0 || out_offset % align != 0 {
        return Err(WgpuError::InvalidTensor {
            name: format!("{name} call"),
            detail: format!(
                "row window at row {row_start} has binding offsets \
                 (input {in_offset}, output {out_offset}) that are not multiples \
                 of the device's {align}-byte storage binding alignment"
            ),
        });
    }
    Ok(RowWindow {
        first_row: row_start,
        in_offset,
        in_bytes: u64::from(rows) * in_row,
        out_offset,
        out_bytes: u64::from(rows) * out_row,
    })
}

/// A Q4_K weight tensor resident on the device: one storage buffer
/// holding the tensor's raw GGUF bytes, bound whole per dispatch
/// (BACKEND.md Section 5's per-tensor buffer strategy).
#[derive(Debug)]
pub struct K1Weights {
    /// Whole-tensor byte length, for the bench's stream accounting.
    pub byte_len: u64,
    /// Input width (elements per row); a whole number of blocks.
    pub in_features: usize,
    /// Output rows.
    pub out_rows: usize,
    pub(crate) buffer: wgpu::Buffer,
}

impl K1Weights {
    /// The resident device buffer holding the tensor's raw
    /// bytes, for the sibling kernel that consumes the same
    /// upload through its own pipelines (K10, the Q4_K GEMM:
    /// a model's weights live on the device exactly once, in
    /// whichever form the session uploaded them, and both the
    /// GEMV and the GEMM bind that one buffer).
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// Activation modes for the llama-family shader, baked in as
/// a literal at generation time: the plain GEMV, the
/// attention-gate form (the activation quads are multiplied by
/// the branch-stable sigmoid of a second input stream before
/// any dot product is taken, which is K7's gate multiply
/// folded into the projection that consumes it), and the
/// SwiGLU form (the quads become `silu(gate) * up` elementwise,
/// K7's SwiGLU folded into the down projection that consumes
/// it). Folding is exact, not approximate: the transform is
/// per-element, applied to the same f32 values K7 would have
/// read from the materialized activation buffer, with K7's
/// own expressions, and every sum the kernel takes (the dots
/// and the activation sums) is taken over the transformed
/// quads, exactly as the unfused composition computes them
/// over the transformed rows.
pub const ACT_NONE: u32 = 0;
/// Attention-gate activation: `a * sigmoid(b)`, K7's
/// branch-stable sigmoid.
pub const ACT_GATED: u32 = 1;
/// SwiGLU activation: `silu(g) * u`, K7's quotient form.
pub const ACT_SWIGLU: u32 = 2;

/// Stream geometry for an activation dispatch (see
/// [`K1Pipeline::prepare_act`]): element strides and the
/// second stream's segment offset, all in elements and all
/// whole Q4_K blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K1ActGeom {
    /// Row stride of stream A, in elements.
    pub a_stride_elems: usize,
    /// Row stride of stream B, in elements.
    pub b_stride_elems: usize,
    /// Element offset of stream B's segment within its row.
    pub b_off_elems: usize,
}

/// Round-to-nearest-even f32 to f16 bit pattern, for packing
/// activations for the f16 shapes. Exact inverse of
/// `gguf::dequant::f16_to_f32` up to the rounding it names.
#[must_use]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        // Inf keeps its class; NaN becomes a quiet NaN half.
        return sign | if frac == 0 { 0x7c00 } else { 0x7e00 };
    }
    let mut e = exp - 112; // the f16 exponent field if normal
    if e >= 0x1f {
        return sign | 0x7c00; // overflow rounds to inf
    }
    if e <= 0 {
        // Subnormal half (or zero): value is m * 2^-24 with m a
        // 10-bit field; shift the 24-bit significand down with
        // round-to-nearest-even on the dropped bits.
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let mut out = m >> shift;
        if rem > halfway || (rem == halfway && (out & 1) == 1) {
            out += 1;
        }
        return sign | (out as u16);
    }
    // Normal half: drop 13 mantissa bits, round to nearest even.
    let mut kept = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (kept & 1) == 1) {
        kept += 1;
        if kept == 0x400 {
            kept = 0;
            e += 1;
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | (kept as u16)
}

/// Pack f32 activations as little-endian f16 bytes, the input
/// buffer layout the f16 shapes read.
#[must_use]
pub fn pack_input_f16(input: &[f32]) -> Vec<u8> {
    input
        .iter()
        .flat_map(|v| f32_to_f16_bits(*v).to_le_bytes())
        .collect()
}
