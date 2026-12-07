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
# never WHAT it produces. Operand identity is a
# statement about the staged f16 values only; it does
# not by itself prove the consuming GEMM's device
# product, whose proof is the card window named in
# gemm_f16_wmma.mojo. The CPU mirrors below are the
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
from kernels.dequant.dequant import (
    q4k_element_list,
    q4k_element_ptr,
    q6k_element_ptr,
    q6k_element_list,
    q5k_element_ptr,
    q5k_element_list,
    read_f16_ptr,
    scale_min_k4_ptr,
    signed_byte,
)
from kernels.k1_gemv.k1_gemv import scale_min_k4
from kernels.gemm.gemm_wmma import (
    SB_ELEMS,
    Q4_SB_BYTES,
    Q6_SB_BYTES,
    Q5_SB_BYTES,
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
    dst: Pointer[Float16, MutAnyOrigin],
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
    dst[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()


def q6k_dequant_f16_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[Float16, MutAnyOrigin],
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
    dst[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()


def q5k_dequant_f16_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[Float16, MutAnyOrigin],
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
    dst[unsafe_offset=row * Int(cols) + sb * SB_ELEMS + within] = v.cast[
        DType.float16
    ]()


# ---- fast kernels (Beat-It Wave 3) ------------------------------
#
# The wave-3 diagnosis (bench/mojo-engine-beat-it-
# prefill3-2026-12-01.md) priced the kernels above at
# 143-197 GB/s against an 820 GB/s streaming copy on
# the same card: the pass is bound by per-element
# header work (each of the 256 threads re-reads d and
# dmin through the software f16 conversion and
# recomputes its scale pair) and by one-element loads
# and stores. The fast kernels below restructure the
# same math: 32 threads per super-block, each thread
# owns 8 elements inside ONE scale group and computes
# the group's (d*scale, dmin*min) pair once, loads the
# packed quants four bytes at a time, and stores four
# F16 values at a time.
#
# OPERAND IDENTITY, the hard bar: the value written
# for element (r, c) is still _round_f16(element(r,
# c)) - the pair (a, b) = (d*scale, dmin*min) is the
# head of the element helper's own expression
# (d * scale * q - dmin * min) computed once instead
# of 32 times, with the same f32 multiplies in the
# same order, and the tail (a * q - b) is the same
# expression shape. The diagnosis microbench verified
# the restructured kernels bit-exact against the
# kernels above over the full 177M-element gate slot
# (identical FNV hash, all three types), and the
# device proof (tests/server_proof_wmma_f16.mojo,
# Gate D fast arms) holds them bit-exact against the
# CPU mirrors on the card. Launch shape: the same
# grid as the base kernels (dequant_f16_grid, one
# workgroup per super-block) at
# DEQUANT_F16_FAST_THREADS threads.
#
# The per-thread element maps are pure functions so
# the host tests can hold the coverage (every element
# of the super-block owned exactly once) without a
# device: thread t, vec4 group grp (0..1), lane j
# (0..3) covers element fast_within(t, grp) + j.

comptime DEQUANT_F16_FAST_THREADS = 32


def q4k_fast_within(t: Int, grp: Int) -> Int:
    """First element of thread t's vec4 group grp in
    a Q4_K super-block: thread t owns half h = t >> 2
    (32 elements, one scale pair) and the groups at
    offsets (t & 3) * 4 and (t & 3) * 4 + 16."""
    return (t >> 2) * 32 + (t & 3) * 4 + grp * 16


def q5k_fast_within(t: Int, grp: Int) -> Int:
    """Q5_K shares the Q4_K grouping exactly."""
    return (t >> 2) * 32 + (t & 3) * 4 + grp * 16


def q6k_fast_within(t: Int, grp: Int) -> Int:
    """First element of thread t's vec4 group grp in
    a Q6_K super-block: thread t owns half
    h = t >> 4, stream s = (t >> 2) & 3 (32 elements,
    one signed scale) and the groups at l-offsets
    (t & 3) * 8 and (t & 3) * 8 + 4."""
    return (t >> 4) * 128 + ((t >> 2) & 3) * 32 + (t & 3) * 8 + grp * 4


def q4k_dequant_f16_fast_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var sb_off = row * sbs_per_row * Q4_SB_BYTES + sb * Q4_SB_BYTES
    var h = t >> 2
    var o0 = (t & 3) * 4
    var d = read_f16_ptr(w, sb_off)
    var dmin = read_f16_ptr(w, sb_off + 2)
    var sm = scale_min_k4(h, w, sb_off)
    var a = d * sm[0]
    var b = dmin * sm[1]
    var g = h >> 1
    var hi = h & 1 == 1
    for grp in range(2):
        var o = o0 + grp * 16
        var qb = w.unsafe_load[width=4](sb_off + 16 + g * 32 + o)
        var vals = SIMD[DType.float32, 4](0.0)
        for j in range(4):
            var q = (Int(qb[j]) >> 4) if hi else (Int(qb[j]) & 0xF)
            vals[j] = a * Float32(q) - b
        dst.unsafe_store[width=4](
            row * Int(cols) + sb * SB_ELEMS + h * 32 + o,
            vals.cast[DType.float16](),
        )


def q6k_dequant_f16_fast_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var sb_off = row * sbs_per_row * Q6_SB_BYTES + sb * Q6_SB_BYTES
    var half = t >> 4
    var stream = (t >> 2) & 3
    var l8 = (t & 3) * 8
    var sc_idx = half * 8 + stream * 2 + (l8 >> 4)
    var d = read_f16_ptr(w, sb_off + 208)
    var a = d * Float32(signed_byte(w[unsafe_offset=sb_off + 192 + sc_idx]))
    var ql_base = sb_off + half * 64 + (stream & 1) * 32
    var qh_base = sb_off + 128 + half * 32
    var shift = stream * 2
    var hi = stream >= 2
    for grp in range(2):
        var l = l8 + grp * 4
        var qlb = w.unsafe_load[width=4](ql_base + l)
        var qhb = w.unsafe_load[width=4](qh_base + l)
        var vals = SIMD[DType.float32, 4](0.0)
        for j in range(4):
            var ql_byte = Int(qlb[j])
            var hq = (Int(qhb[j]) >> shift) & 3
            var nib = (ql_byte >> 4) if hi else (ql_byte & 0xF)
            vals[j] = a * Float32((nib | (hq << 4)) - 32)
        dst.unsafe_store[width=4](
            row * Int(cols) + sb * SB_ELEMS + half * 128 + stream * 32 + l,
            vals.cast[DType.float16](),
        )


def q5k_dequant_f16_fast_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    dst: Pointer[Float16, MutAnyOrigin],
    cols: Int32,
):
    var idx = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var sbs_per_row = Int(cols) // SB_ELEMS
    var row = idx // sbs_per_row
    var sb = idx % sbs_per_row
    var sb_off = row * sbs_per_row * Q5_SB_BYTES + sb * Q5_SB_BYTES
    var h = t >> 2
    var o0 = (t & 3) * 4
    var d = read_f16_ptr(w, sb_off)
    var dmin = read_f16_ptr(w, sb_off + 2)
    var sm = scale_min_k4_ptr(h, w, sb_off)
    var a = d * sm[0]
    var b = dmin * sm[1]
    var g = h >> 1
    var u = 1 << h
    var hi = h & 1 == 1
    for grp in range(2):
        var o = o0 + grp * 16
        var qb = w.unsafe_load[width=4](sb_off + 48 + g * 32 + o)
        var qhb = w.unsafe_load[width=4](sb_off + 16 + o)
        var vals = SIMD[DType.float32, 4](0.0)
        for j in range(4):
            var nib = (Int(qb[j]) >> 4) if hi else (Int(qb[j]) & 0xF)
            var qh = Int(qhb[j])
            var q = nib + (16 if qh & u != 0 else 0)
            vals[j] = a * Float32(q) - b
        dst.unsafe_store[width=4](
            row * Int(cols) + sb * SB_ELEMS + h * 32 + o,
            vals.cast[DType.float16](),
        )
