# dequant_f16.mojo - whole-slot dequantize-to-F16 kernels
# (Beat-It Wave 1, mojo-engine/src/kernels/).
#
# Why this module exists: the Wave F2/W1 WMMA prefill
# GEMMs dequantize every weight element INSIDE the GEMM
# kernel, once per 32-row batch tile - at a 512-token
# prefill each element is dequantized 16 times, and the
# 2026-12-01 diagnosis (bench/mojo-engine-beat-it-
# prefill-2026-12-01.md) measured the prefill GEMM family
# at ~5.2 TFLOP/s effective with the FFN projections
# alone taking 62 percent of the layer time. This module
# dequantizes a whole weight slot to a plain F16 buffer
# ONCE per GEMM call (a streaming pass through the same
# per-element helpers the WMMA staging uses), so the
# GEMM that consumes it (kernels/gemm_f16_wmma.mojo)
# stages plain F16 loads instead of dequant arithmetic.
#
# OPERAND IDENTITY: the value written for element (r, c)
# is _round_f16(element(r, c)) - exactly the F16 operand
# the F2/W1 WMMA staging computes in-kernel
# (q4k_element_ptr(...) cast to Float16, and its Q6_K /
# Q5_K twins). A GEMM over this buffer with the same
# tiling and K order therefore consumes bit-identical
# operands to the WMMA path it replaces; only WHERE the
# dequant runs changes (once, streaming, coalesced)
# never WHAT it produces. The CPU mirrors below are the
# host statement of that identity: each returns the
# f16-rounded element values as Float32, element for
# element what the device kernel writes (read back
# through the exact f16 -> f32 conversion).
#
# Kernel shape: one workgroup per 256-element super-
# block, 256 threads, thread t dequantizes element t of
# the block and writes it at its row-major position.
# Reads go through the proven per-element helpers (their
# header re-reads are L2-broadcast within the block);
# writes are fully coalesced. Grid = rows * (cols / 256)
# workgroups (dequant_f16_grid).
#
# Named refusals: dequant_f16_bad_shape (non-positive
# dims, cols not a multiple of the 256-element super-
# block, a byte list shorter than the shape needs).
# Diag seam: phase `dequant.f16`, via src/diag.mojo.

from max.gpu import thread_idx, block_idx

from diag import log_debug
from kernels.dequant import (
    q6k_element_ptr,
    q6k_element_list,
    q5k_element_ptr,
    q5k_element_list,
)
from kernels.gemm_wmma import (
    SB_ELEMS,
    Q4_SB_BYTES,
    Q6_SB_BYTES,
    Q5_SB_BYTES,
    q4k_element_ptr,
    q4k_element_list,
    _round_f16,
)

comptime DEQUANT_F16_THREADS = 256


# ---- pure shape helpers (VM-testable, no device) -------------


def check_dequant_f16_dims(
    name: String, rows: Int, cols: Int, sb_bytes: Int, w_len: Int
) raises:
    """The dims every dequant-to-F16 shape shares: all
    positive, cols a multiple of the 256-element super-
    block, and the byte list exactly the shape's size."""
    if rows <= 0 or cols <= 0:
        raise Error(
            "dequant_f16_bad_shape: "
            + name
            + " got rows/cols "
            + String(rows)
            + "/"
            + String(cols)
            + ", all must be positive"
        )
    if cols % SB_ELEMS != 0:
        raise Error(
            "dequant_f16_bad_shape: "
            + name
            + " cols must be a multiple of the 256-element"
            + " super-block, got "
            + String(cols)
        )
    var need = rows * (cols // SB_ELEMS) * sb_bytes
    if w_len != need:
        raise Error(
            "dequant_f16_bad_shape: "
            + name
            + " byte list has "
            + String(w_len)
            + " bytes, expected "
            + String(need)
            + " for "
            + String(rows)
            + "x"
            + String(cols)
        )


def dequant_f16_grid(rows: Int, cols: Int) raises -> Int:
    """Workgroups for a dequant launch: one per super-
    block of the [rows][cols] slot."""
    if rows <= 0 or cols <= 0 or cols % SB_ELEMS != 0:
        raise Error(
            "dequant_f16_bad_shape: grid needs positive rows and"
            " super-block cols, got "
            + String(rows)
            + "/"
            + String(cols)
        )
    return rows * (cols // SB_ELEMS)


# ---- CPU mirrors (host reference) -----------------------------
#
# Each mirror walks the slot in row-major order and
# returns the f16-rounded dequantized values as Float32:
# the host statement of what the device kernel writes.


def q4k_dequant_f16_cpu(
    w: List[UInt8], rows: Int, cols: Int
) raises -> List[Float32]:
    """Q4_K slot dequantized to f16-rounded values."""
    check_dequant_f16_dims("q4k_dequant_f16", rows, cols, Q4_SB_BYTES, len(w))
    var row_bytes = (cols // SB_ELEMS) * Q4_SB_BYTES
    var out = List[Float32](capacity=rows * cols)
    out.resize(rows * cols, Float32(0.0))
    for r in range(rows):
        var base = r * row_bytes
        for c in range(cols):
            var sb_off = base + (c >> 8) * Q4_SB_BYTES
            out[r * cols + c] = _round_f16(
                q4k_element_list(w, sb_off, c & 255)
            )
    _ = log_debug(
        "dequant.f16",
        "q4k mirror rows=" + String(rows) + " cols=" + String(cols),
    )
    return out^


def q6k_dequant_f16_cpu(
    w: List[UInt8], rows: Int, cols: Int
) raises -> List[Float32]:
    """Q6_K slot dequantized to f16-rounded values."""
    check_dequant_f16_dims("q6k_dequant_f16", rows, cols, Q6_SB_BYTES, len(w))
    var row_bytes = (cols // SB_ELEMS) * Q6_SB_BYTES
    var out = List[Float32](capacity=rows * cols)
    out.resize(rows * cols, Float32(0.0))
    for r in range(rows):
        var base = r * row_bytes
        for c in range(cols):
            var sb_off = base + (c >> 8) * Q6_SB_BYTES
            out[r * cols + c] = _round_f16(
                q6k_element_list(w, sb_off, c & 255)
            )
    _ = log_debug(
        "dequant.f16",
        "q6k mirror rows=" + String(rows) + " cols=" + String(cols),
    )
    return out^


def q5k_dequant_f16_cpu(
    w: List[UInt8], rows: Int, cols: Int
) raises -> List[Float32]:
    """Q5_K slot dequantized to f16-rounded values."""
    check_dequant_f16_dims("q5k_dequant_f16", rows, cols, Q5_SB_BYTES, len(w))
    var row_bytes = (cols // SB_ELEMS) * Q5_SB_BYTES
    var out = List[Float32](capacity=rows * cols)
    out.resize(rows * cols, Float32(0.0))
    for r in range(rows):
        var base = r * row_bytes
        for c in range(cols):
            var sb_off = base + (c >> 8) * Q5_SB_BYTES
            out[r * cols + c] = _round_f16(
                q5k_element_list(w, sb_off, c & 255)
            )
    _ = log_debug(
        "dequant.f16",
        "q5k mirror rows=" + String(rows) + " cols=" + String(cols),
    )
    return out^


# ---- device kernels -------------------------------------------
#
# One workgroup per super-block; block index decomposes
# as (row, super-block within the row). Thread t writes
# element t. The header loads inside the element helpers
# repeat per thread; they hit the same cache lines the
# whole workgroup reads, so the pass stays a streaming
# read of the packed bytes and a streaming write of the
# F16 buffer.


def q4k_dequant_f16_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    out: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var within = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var row_bytes = sbs_per_row * Q4_SB_BYTES
    var sb_off = row * row_bytes + sb * Q4_SB_BYTES
    var v = q4k_element_ptr(w, sb_off, within)
    out[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()


def q6k_dequant_f16_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    out: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var within = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var row_bytes = sbs_per_row * Q6_SB_BYTES
    var sb_off = row * row_bytes + sb * Q6_SB_BYTES
    var v = q6k_element_ptr(w, sb_off, within)
    out[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()


def q5k_dequant_f16_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    out: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var within = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var row_bytes = sbs_per_row * Q5_SB_BYTES
    var sb_off = row * row_bytes + sb * Q5_SB_BYTES
    var v = q5k_element_ptr(w, sb_off, within)
    out[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()
