# dequant.mojo - shared dequant helpers for the GEMV kernel family
# (mojo-engine/src/kernels/). Lane A3 (Q6_K, Q5_K, F32/F16).
#
# The byte layouts and arithmetic mirror the Rust semantic
# reference, crates/gguf/src/dequant.rs, term for term:
#   Q6_K: 210-byte super-block of 256 elements: ql[0..128],
#         qh[128..192], signed scales sc[192..208], f16 d at 208.
#         Value = d * scale * (q - 32), q a 6-bit value assembled
#         from a ql nibble and two qh bits.
#   Q5_K: 176-byte super-block of 256 elements: f16 d, f16 dmin,
#         12 scale bytes, qh[16..48], ql[48..176]. Same grouping
#         as Q4_K; the fifth bit of each quant lives in qh.
#   F16:  exact half -> float conversion (same code as K1's).
#
# Two flavours of each helper: a device-pointer flavour for the
# GPU kernels and a host-List flavour for the CPU twins, exactly
# the split k1_gemv.mojo established.

from std.memory import bitcast

from diag import log_debug
from kernels.iq.tables import IqTables
from kernels.iq.decode_iq2 import (
    dequant_iq2_s_row,
    dequant_iq2_xs_row,
    dequant_iq2_xxs_row,
)
from kernels.iq.decode_iq3 import dequant_iq3_s_row, dequant_iq3_xxs_row
from kernels.iq.decode_iq1 import dequant_iq1_m_row, dequant_iq1_s_row
from kernels.iq.decode_iq4 import dequant_iq4_xs_row


def f16_to_f32(bits: UInt16) -> Float32:
    # Exact f16 -> f32, identical to k1_gemv.mojo / gguf::dequant.
    # The exp == 31 class follows the GPU bit-trick semantics
    # (f16_to_f32_gpu): Inf stays Inf (signed), NaN stays NaN
    # with its payload shifted into the f32 mantissa - so the
    # host and device decodes agree on all 65,536 patterns
    # (cycle-1 fix T17; the arithmetic decode here previously
    # mapped Inf to NaN).
    var sign: Float32 = -1.0 if (bits >> 15) & 1 == 1 else 1.0
    var exp = Int((bits >> 10) & 0x1F)
    var frac = Int(bits & 0x3FF)
    if exp == 0:
        return sign * Float32(frac) * 5.9604644775390625e-08
    if exp == 31:
        var sign_bit = UInt32((bits >> 15) & 1)
        return bitcast[DType.float32, 1](
            SIMD[DType.uint32, 1](
                (sign_bit << 31) | 0x7F800000 | (UInt32(frac) << 13)
            )
        )
    var v = Float32(1.0) + Float32(frac) / Float32(1024.0)
    var e = exp - 15
    var scale = Float32(1.0)
    if e >= 0:
        for _ in range(e):
            scale *= Float32(2.0)
    else:
        for _ in range(-e):
            scale /= Float32(2.0)
    return sign * v * scale


def read_f16_ptr(w: Pointer[UInt8, MutAnyOrigin], off: Int) -> Float32:
    var bits = UInt16(w[unsafe_offset=off]) | (
        UInt16(w[unsafe_offset=off + 1]) << 8
    )
    return f16_to_f32(bits)


def read_f16_list(w: List[UInt8], off: Int) -> Float32:
    var bits = UInt16(w[off]) | (UInt16(w[off + 1]) << 8)
    return f16_to_f32(bits)


def signed_byte(b: UInt8) -> Int:
    var v = Int(b)
    return v - 256 if v >= 128 else v


# ---- Q4_K-style scale/min unpacking (Q5_K shares it) ----


def scale_min_k4_ptr(
    j: Int, w: Pointer[UInt8, MutAnyOrigin], sb_off: Int
) -> Tuple[Float32, Float32]:
    if j < 4:
        var sc = Int(w[unsafe_offset=sb_off + 4 + j]) & 63
        var m = Int(w[unsafe_offset=sb_off + 8 + j]) & 63
        return (Float32(sc), Float32(m))
    else:
        var hi = Int(w[unsafe_offset=sb_off + 4 + (j + 4)])
        var sc = (hi & 0xF) | (
            (Int(w[unsafe_offset=sb_off + 4 + (j - 4)]) >> 6) << 4
        )
        var m = (hi >> 4) | ((Int(w[unsafe_offset=sb_off + 4 + j]) >> 6) << 4)
        return (Float32(sc), Float32(m))


def scale_min_k4_list(
    j: Int, w: List[UInt8], sb_off: Int
) -> Tuple[Float32, Float32]:
    if j < 4:
        var sc = Int(w[sb_off + 4 + j]) & 63
        var m = Int(w[sb_off + 8 + j]) & 63
        return (Float32(sc), Float32(m))
    else:
        var hi = Int(w[sb_off + 4 + (j + 4)])
        var sc = (hi & 0xF) | ((Int(w[sb_off + 4 + (j - 4)]) >> 6) << 4)
        var m = (hi >> 4) | ((Int(w[sb_off + 4 + j]) >> 6) << 4)
        return (Float32(sc), Float32(m))


# ---- Q6_K single-element dequant (element `within`, 0..255) ----


def q6k_element_ptr(
    w: Pointer[UInt8, MutAnyOrigin], sb_off: Int, within: Int
) -> Float32:
    var half = within >> 7
    var r = within & 127
    var stream = r >> 5
    var l = r & 31
    var is_ = l >> 4
    var ql_base = sb_off + half * 64
    var qh_byte = Int(w[unsafe_offset=sb_off + 128 + half * 32 + l])
    var d = read_f16_ptr(w, sb_off + 208)
    var ql_byte: Int
    var hq: Int
    var sc_idx: Int
    if stream == 0:
        ql_byte = Int(w[unsafe_offset=ql_base + l])
        hq = qh_byte & 3
        sc_idx = is_
    elif stream == 1:
        ql_byte = Int(w[unsafe_offset=ql_base + 32 + l])
        hq = (qh_byte >> 2) & 3
        sc_idx = is_ + 2
    elif stream == 2:
        ql_byte = Int(w[unsafe_offset=ql_base + l])
        hq = (qh_byte >> 4) & 3
        sc_idx = is_ + 4
    else:
        ql_byte = Int(w[unsafe_offset=ql_base + 32 + l])
        hq = (qh_byte >> 6) & 3
        sc_idx = is_ + 6
    var nib = (ql_byte & 0xF) if stream < 2 else (ql_byte >> 4)
    var q = nib | (hq << 4)
    var sc = Float32(
        signed_byte(w[unsafe_offset=sb_off + 192 + half * 8 + sc_idx])
    )
    return d * sc * Float32(q - 32)


def q6k_element_list(w: List[UInt8], sb_off: Int, within: Int) -> Float32:
    var half = within >> 7
    var r = within & 127
    var stream = r >> 5
    var l = r & 31
    var is_ = l >> 4
    var ql_base = sb_off + half * 64
    var qh_byte = Int(w[sb_off + 128 + half * 32 + l])
    var d = read_f16_list(w, sb_off + 208)
    var ql_byte: Int
    var hq: Int
    var sc_idx: Int
    if stream == 0:
        ql_byte = Int(w[ql_base + l])
        hq = qh_byte & 3
        sc_idx = is_
    elif stream == 1:
        ql_byte = Int(w[ql_base + 32 + l])
        hq = (qh_byte >> 2) & 3
        sc_idx = is_ + 2
    elif stream == 2:
        ql_byte = Int(w[ql_base + l])
        hq = (qh_byte >> 4) & 3
        sc_idx = is_ + 4
    else:
        ql_byte = Int(w[ql_base + 32 + l])
        hq = (qh_byte >> 6) & 3
        sc_idx = is_ + 6
    var nib = (ql_byte & 0xF) if stream < 2 else (ql_byte >> 4)
    var q = nib | (hq << 4)
    var sc = Float32(signed_byte(w[sb_off + 192 + half * 8 + sc_idx]))
    return d * sc * Float32(q - 32)


# ---- Q4_K single-element dequant (element `within`, 0..255) ----
# Cycle-1 fix L161: the shared home. This decode used to
# be privately re-implemented in model.mojo's embed path,
# the DFlash draft model's embed path, gpu_embedding's
# element reader, and gemm_wmma; the copies now route
# here, where Q5_K and Q6_K already live.


def q4k_element_ptr(
    w: Pointer[UInt8, MutAnyOrigin], sb_off: Int, within: Int
) -> Float32:
    var d = read_f16_ptr(w, sb_off)
    var dmin = read_f16_ptr(w, sb_off + 2)
    var g = within >> 6
    var p = within & 63
    if p < 32:
        var sm = scale_min_k4_ptr(2 * g, w, sb_off)
        var q = Float32(Int(w[unsafe_offset=sb_off + 16 + g * 32 + p]) & 0xF)
        return d * sm[0] * q - dmin * sm[1]
    else:
        var sm = scale_min_k4_ptr(2 * g + 1, w, sb_off)
        var q = Float32(
            Int(w[unsafe_offset=sb_off + 16 + g * 32 + (p - 32)]) >> 4
        )
        return d * sm[0] * q - dmin * sm[1]


def q4k_element_list(w: List[UInt8], sb_off: Int, within: Int) -> Float32:
    var d = read_f16_list(w, sb_off)
    var dmin = read_f16_list(w, sb_off + 2)
    var g = within >> 6
    var p = within & 63
    if p < 32:
        var sm = scale_min_k4_list(2 * g, w, sb_off)
        var q = Float32(Int(w[sb_off + 16 + g * 32 + p]) & 0xF)
        return d * sm[0] * q - dmin * sm[1]
    else:
        var sm = scale_min_k4_list(2 * g + 1, w, sb_off)
        var q = Float32(Int(w[sb_off + 16 + g * 32 + (p - 32)]) >> 4)
        return d * sm[0] * q - dmin * sm[1]


# ---- Q5_K single-element dequant (element `within`, 0..255) ----


def q5k_element_ptr(
    w: Pointer[UInt8, MutAnyOrigin], sb_off: Int, within: Int
) -> Float32:
    var g = within >> 6
    var p = within & 63
    var l = p & 31
    var byte = Int(w[unsafe_offset=sb_off + 48 + g * 32 + l])
    var qh = Int(w[unsafe_offset=sb_off + 16 + l])
    var d = read_f16_ptr(w, sb_off)
    var dmin = read_f16_ptr(w, sb_off + 2)
    if p < 32:
        var sm = scale_min_k4_ptr(2 * g, w, sb_off)
        var u1 = 1 << (2 * g)
        var q = (byte & 0xF) + (16 if qh & u1 != 0 else 0)
        return d * sm[0] * Float32(q) - dmin * sm[1]
    else:
        var sm = scale_min_k4_ptr(2 * g + 1, w, sb_off)
        var u2 = 1 << (2 * g + 1)
        var q = (byte >> 4) + (16 if qh & u2 != 0 else 0)
        return d * sm[0] * Float32(q) - dmin * sm[1]


def q5k_element_list(w: List[UInt8], sb_off: Int, within: Int) -> Float32:
    var g = within >> 6
    var p = within & 63
    var l = p & 31
    var byte = Int(w[sb_off + 48 + g * 32 + l])
    var qh = Int(w[sb_off + 16 + l])
    var d = read_f16_list(w, sb_off)
    var dmin = read_f16_list(w, sb_off + 2)
    if p < 32:
        var sm = scale_min_k4_list(2 * g, w, sb_off)
        var u1 = 1 << (2 * g)
        var q = (byte & 0xF) + (16 if qh & u1 != 0 else 0)
        return d * sm[0] * Float32(q) - dmin * sm[1]
    else:
        var sm = scale_min_k4_list(2 * g + 1, w, sb_off)
        var u2 = 1 << (2 * g + 1)
        var q = (byte >> 4) + (16 if qh & u2 != 0 else 0)
        return d * sm[0] * Float32(q) - dmin * sm[1]


def note_loaded(module: String, rows: Int, cols: Int) -> String:
    return log_debug(
        module, "shape " + String(rows) + " rows x " + String(cols) + " cols"
    )


# ---------------------------------------------------------------------------
# Whole-tensor row dequantizers (Wave H4 coverage completion).
#
# The element helpers above serve the native GEMV kernels. This
# section is the DECODE side of the coverage table: types the
# engine does not execute natively are dequantized to F32 values
# ONCE at load (model._load_slot) and then run through the F32
# path. The layouts and arithmetic mirror the project's own
# semantic reference, crates/gguf/src/dequant.rs, term for term
# (BF16, Q8_0, Q2_K, Q3_K live there; Q4_K/Q5_K/Q6_K already had
# element helpers above). The legacy and IQ4_NL rows follow the
# mainline ggml block layouts named in each function's comment.
#
# Host List flavour only: decode happens on the host at load, so
# no device-pointer flavour exists for these types, and no GPU
# kernel in this engine consumes their packed bytes.
#
# ggml type ids are re-declared here (the verify_gemv.mojo
# pattern) instead of importing the loader: kernels do not
# import gguf in this tree.
# ---------------------------------------------------------------------------

comptime DT_BF16 = 30
comptime DT_Q8_0 = 8
comptime DT_Q2_K = 10
comptime DT_Q3_K = 11
comptime DT_F32 = 0
comptime DT_F16 = 1
comptime DT_Q4_K = 12
comptime DT_Q5_K = 13
comptime DT_Q6_K = 14
comptime DT_Q4_0 = 2
comptime DT_Q4_1 = 3
comptime DT_Q5_0 = 6
comptime DT_Q5_1 = 7
comptime DT_Q8_1 = 9
comptime DT_IQ4_NL = 20
comptime DT_I8 = 24
comptime DT_I16 = 25
comptime DT_I32 = 26
comptime DT_I64 = 27
comptime DT_F64 = 28
comptime DT_IQ2_XXS = 16
comptime DT_IQ2_XS = 17
comptime DT_IQ3_XXS = 18
comptime DT_IQ1_S = 19
comptime DT_IQ3_S = 21
comptime DT_IQ2_S = 22
comptime DT_IQ4_XS = 23
comptime DT_IQ1_M = 29


def is_grid_iq(type_id: Int) -> Bool:
    """True for the seven grid IQ types: the ones whose
    decode needs the codebook grid tables (kernels/iq).
    IQ4_NL is NOT grid (its codebook is 16 scalar levels,
    decoded above)."""
    return (
        type_id == DT_IQ2_XXS
        or type_id == DT_IQ2_XS
        or type_id == DT_IQ3_XXS
        or type_id == DT_IQ1_S
        or type_id == DT_IQ3_S
        or type_id == DT_IQ2_S
        or type_id == DT_IQ1_M
    )


def is_tabled_iq(type_id: Int) -> Bool:
    """True for every type decoded through the kernels/iq
    tables under the MOJO_ENGINE_DEQUANT_IQ_GRID switch:
    the seven grid types plus IQ4_XS. IQ4_XS holds no
    grid; its nibbles select from the 16-level
    kvalues_iq4nl scalar codebook, which lives in the
    same extracted table set and loads through the same
    validated loader. What kept IQ4_XS out of the first
    IQ landing was its split scale packing (a 6-bit scale
    per 32-group, divided across scales_h and scales_l),
    not its codebook; that packing is implemented in
    kernels/iq/decode_iq4.mojo, so the type joins the
    tabled family here rather than growing a second
    switch for one type."""
    return is_grid_iq(type_id) or type_id == DT_IQ4_XS


def bf16_to_f32(bits: UInt16) -> Float32:
    """bfloat16 -> f32: a pure high-half copy (Rust bf16_to_f32).

    Cycle-1 fix L62: stack scalar bitcast - the
    one-element List form allocated a heap list per
    element converted."""
    return bitcast[DType.float32, 1](
        SIMD[DType.uint32, 1](UInt32(bits) << 16)
    )


def read_bf16_list(w: List[UInt8], off: Int) -> Float32:
    var bits = UInt16(w[off]) | (UInt16(w[off + 1]) << 8)
    return bf16_to_f32(bits)


def f32_from_le_list(w: List[UInt8], off: Int) -> Float32:
    var bits = (
        UInt32(w[off])
        | (UInt32(w[off + 1]) << 8)
        | (UInt32(w[off + 2]) << 16)
        | (UInt32(w[off + 3]) << 24)
    )
    # Cycle-1 fix L62: stack scalar bitcast.
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](bits))


def f64_from_le_list(w: List[UInt8], off: Int) -> Float64:
    var bits = UInt64(0)
    for i in range(8):
        bits |= UInt64(w[off + i]) << UInt64(8 * i)
    # Cycle-1 fix L62: stack scalar bitcast.
    return bitcast[DType.float64, 1](SIMD[DType.uint64, 1](bits))


def _dequant_check(
    type_name: String, elements: Int, block: Int, block_bytes: Int, w: List[UInt8]
) raises:
    if elements % block != 0 or len(w) != (elements // block) * block_bytes:
        raise Error(
            "dequant_bad_shape: "
            + type_name
            + " decode needs whole "
            + String(block)
            + "-element blocks ("
            + String(block_bytes)
            + " bytes each); got "
            + String(elements)
            + " elements in "
            + String(len(w))
            + " bytes"
        )


def dequant_f32_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    _dequant_check("F32", elements, 1, 4, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        out[i] = f32_from_le_list(w, 4 * i)
    return out^


def dequant_f16_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    _dequant_check("F16", elements, 1, 2, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        out[i] = read_f16_list(w, 2 * i)
    return out^


def dequant_bf16_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    _dequant_check("BF16", elements, 1, 2, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        out[i] = read_bf16_list(w, 2 * i)
    return out^


def dequant_q8_0_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q8_0: 34-byte blocks of 32: f16 d, then 32 int8 quants.
    Value = d * q (Rust dequant_q8_0)."""
    _dequant_check("Q8_0", elements, 32, 34, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 34
        var d = read_f16_list(w, off)
        for i in range(32):
            out[b * 32 + i] = d * Float32(signed_byte(w[off + 2 + i]))
    return out^


def dequant_q2_k_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q2_K: 84-byte super-blocks of 256: 16 scale/min bytes,
    64 two-bit quant bytes, then f16 d and f16 dmin (scales and
    quants come FIRST, unlike Q4_K..Q6_K). Each scale byte
    serves one 16-element sub-block: low nibble scale, high
    nibble min. Two chunks of 128; per chunk four 2-bit planes
    (shifts 0, 2, 4, 6), each plane covering two sub-blocks.
    Mirrors Rust dequant_q2_k term for term."""
    _dequant_check("Q2_K", elements, 256, 84, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 84
        var d = read_f16_list(w, off + 80)
        var dmin = read_f16_list(w, off + 82)
        var is_ = 0
        for chunk in range(2):
            var qbase = off + 16 + chunk * 32
            for plane in range(4):
                var shift = plane * 2
                for sub in range(2):
                    var sc = Int(w[off + is_])
                    is_ += 1
                    var dl = d * Float32(sc & 0xF)
                    var ml = dmin * Float32(sc >> 4)
                    for l in range(16):
                        var qv = (Int(w[qbase + sub * 16 + l]) >> shift) & 3
                        out[
                            b * 256 + chunk * 128 + plane * 32 + sub * 16 + l
                        ] = dl * Float32(qv) - ml
    return out^


def _q3k_unpack_scales(w: List[UInt8], off: Int) -> List[Int]:
    """The 16 six-bit scales of a Q3_K block from its 12 packed
    bytes at `off` (the block's scales field). Mirrors the
    uint32 shuffle in Rust unpack_scales_q3_k operation for
    operation; results are the signed-byte readings of the
    shuffled words."""
    comptime KMASK1 = UInt32(0x03030303)
    comptime KMASK2 = UInt32(0x0F0F0F0F)
    var aux = List[UInt32](capacity=4)
    for i in range(3):
        aux.append(
            UInt32(w[off + 4 * i])
            | (UInt32(w[off + 4 * i + 1]) << 8)
            | (UInt32(w[off + 4 * i + 2]) << 16)
            | (UInt32(w[off + 4 * i + 3]) << 24)
        )
    aux.append(UInt32(0))
    var tmp = aux[2]
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4)
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4)
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4)
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4)
    var scales = List[Int](capacity=16)
    for i in range(4):
        for j in range(4):
            var byte = Int((aux[i] >> UInt32(8 * j)) & 0xFF)
            scales.append(byte - 256 if byte >= 128 else byte)
    return scales^


def dequant_q3_k_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q3_K: 110-byte super-blocks of 256: 32 high-bit mask
    bytes, 64 two-bit quant bytes, 12 packed scale bytes, f16
    d. The third bit is NOT stored plainly: a SET mask bit
    means the 2-bit quant stands (0..3), a CLEAR mask bit
    subtracts 4 (-4..-1). The mask bit index advances one bit
    per 32-element plane and is never reset, so the second
    128-element chunk reads bits 4..8 of the same mask bytes.
    Mirrors Rust dequant_q3_k term for term."""
    _dequant_check("Q3_K", elements, 256, 110, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 110
        var scales = _q3k_unpack_scales(w, off + 96)
        var d = read_f16_list(w, off + 108)
        var is_ = 0
        var m = 1
        for chunk in range(2):
            var qbase = off + 32 + chunk * 32
            for plane in range(4):
                var shift = plane * 2
                for sub in range(2):
                    var dl = d * Float32(scales[is_] - 32)
                    is_ += 1
                    for l in range(16):
                        var qv = (Int(w[qbase + sub * 16 + l]) >> shift) & 3
                        var sub4 = 0 if (Int(w[off + sub * 16 + l]) & m) != 0 else 4
                        out[
                            b * 256 + chunk * 128 + plane * 32 + sub * 16 + l
                        ] = dl * Float32(qv - sub4)
                m <<= 1
    return out^


def dequant_q4_0_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q4_0: 18-byte blocks of 32: f16 d, then 16 quant bytes.
    Low nibbles are elements 0..15, high nibbles 16..31.
    Value = d * (q - 8). Mainline ggml block_q4_0 layout."""
    _dequant_check("Q4_0", elements, 32, 18, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 18
        var d = read_f16_list(w, off)
        for i in range(16):
            var byte = Int(w[off + 2 + i])
            out[b * 32 + i] = d * Float32((byte & 0xF) - 8)
            out[b * 32 + i + 16] = d * Float32((byte >> 4) - 8)
    return out^


def dequant_q4_1_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q4_1: 20-byte blocks of 32: f16 d, f16 m, then 16 quant
    bytes (same nibble order as Q4_0). Value = d * q + m.
    Mainline ggml block_q4_1 layout."""
    _dequant_check("Q4_1", elements, 32, 20, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 20
        var d = read_f16_list(w, off)
        var m = read_f16_list(w, off + 2)
        for i in range(16):
            var byte = Int(w[off + 4 + i])
            out[b * 32 + i] = d * Float32(byte & 0xF) + m
            out[b * 32 + i + 16] = d * Float32(byte >> 4) + m
    return out^


def _q5_0_quant(byte: Int, qh: UInt32, idx: Int) -> Int:
    """One Q5_0/Q5_1 5-bit quant: the nibble for element `idx`
    (0..31) plus its fifth bit from the block's shared qh word.
    Elements 0..15 sit in low nibbles and take qh bits 0..15;
    elements 16..31 sit in high nibbles and take qh bits
    16..31. Mainline ggml block_q5_0/block_q5_1 layout."""
    if idx < 16:
        return (byte & 0xF) + (16 if ((qh >> UInt32(idx)) & 1) == 1 else 0)
    return (byte >> 4) + (16 if ((qh >> UInt32(idx)) & 1) == 1 else 0)


def dequant_q5_0_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q5_0: 22-byte blocks of 32: f16 d, u32 qh (the fifth
    bits), then 16 quant bytes. Value = d * (q - 16)."""
    _dequant_check("Q5_0", elements, 32, 22, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 22
        var d = read_f16_list(w, off)
        var qh = (
            UInt32(w[off + 2])
            | (UInt32(w[off + 3]) << 8)
            | (UInt32(w[off + 4]) << 16)
            | (UInt32(w[off + 5]) << 24)
        )
        for i in range(16):
            var byte = Int(w[off + 6 + i])
            out[b * 32 + i] = d * Float32(_q5_0_quant(byte, qh, i) - 16)
            out[b * 32 + i + 16] = d * Float32(
                _q5_0_quant(byte, qh, i + 16) - 16
            )
    return out^


def dequant_q5_1_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q5_1: 24-byte blocks of 32: f16 d, f16 m, u32 qh, then
    16 quant bytes. Value = d * q + m."""
    _dequant_check("Q5_1", elements, 32, 24, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 24
        var d = read_f16_list(w, off)
        var m = read_f16_list(w, off + 2)
        var qh = (
            UInt32(w[off + 4])
            | (UInt32(w[off + 5]) << 8)
            | (UInt32(w[off + 6]) << 16)
            | (UInt32(w[off + 7]) << 24)
        )
        for i in range(16):
            var byte = Int(w[off + 8 + i])
            out[b * 32 + i] = d * Float32(_q5_0_quant(byte, qh, i)) + m
            out[b * 32 + i + 16] = d * Float32(
                _q5_0_quant(byte, qh, i + 16)
            ) + m
    return out^


def dequant_q8_1_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """Q8_1: 36-byte blocks of 32: f16 d, f16 s, then 32 int8
    quants. The s field is d * sum(quants), a dot-product
    shortcut stored for ggml's vec_dot kernels; the values
    themselves are d * q. Mainline ggml block_q8_1 layout."""
    _dequant_check("Q8_1", elements, 32, 36, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 36
        var d = read_f16_list(w, off)
        for i in range(32):
            out[b * 32 + i] = d * Float32(signed_byte(w[off + 4 + i]))
    return out^


def iq4nl_value(idx: Int) raises -> Int:
    """The IQ4_NL non-linear codebook (ggml kvalues_iq4nl):
    the 16 signed levels a nibble selects. An index
    outside 0..15 refuses by name (cycle-2 fix G392):
    falling through to the idx-15 level would silently
    decode a corrupt nibble as a real level."""
    if idx < 0 or idx > 15:
        raise Error(
            "dequant_iq4nl_index_out_of_range: iq4nl_value"
            " index "
            + String(idx)
            + " is outside the codebook's 0..15"
        )
    if idx == 0:
        return -127
    if idx == 1:
        return -104
    if idx == 2:
        return -83
    if idx == 3:
        return -65
    if idx == 4:
        return -49
    if idx == 5:
        return -35
    if idx == 6:
        return -22
    if idx == 7:
        return -10
    if idx == 8:
        return 1
    if idx == 9:
        return 13
    if idx == 10:
        return 25
    if idx == 11:
        return 38
    if idx == 12:
        return 53
    if idx == 13:
        return 69
    if idx == 14:
        return 89
    return 113


def dequant_iq4_nl_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """IQ4_NL: 18-byte blocks of 32: f16 d, then 16 quant
    bytes. Low nibbles are elements 0..15, high nibbles
    16..31; each nibble selects a level from the non-linear
    codebook. Value = d * level. Mainline ggml block_iq4_nl
    layout. (The codebook's one source is the extracted
    kvalues_iq4nl table in kernels/iq; iq4nl_value is
    its typed mirror for this table-less decoder, and
    test_iq_grid's test_iq4nl_codebook_single_source
    binds the two value for value - a fix landing in
    only one fails there. The row shapes cannot be
    shared with IQ4_XS, whose blocks are 256 elements
    with per-group scales.)"""
    _dequant_check("IQ4_NL", elements, 32, 18, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 32):
        var off = b * 18
        var d = read_f16_list(w, off)
        for i in range(16):
            var byte = Int(w[off + 2 + i])
            out[b * 32 + i] = d * Float32(iq4nl_value(byte & 0xF))
            out[b * 32 + i + 16] = d * Float32(iq4nl_value(byte >> 4))
    return out^


def dequant_i8_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    _dequant_check("I8", elements, 1, 1, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        out[i] = Float32(signed_byte(w[i]))
    return out^


def dequant_i16_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    _dequant_check("I16", elements, 1, 2, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        var v = Int(w[2 * i]) | (Int(w[2 * i + 1]) << 8)
        out[i] = Float32(v - 65536 if v >= 32768 else v)
    return out^


def dequant_i32_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """I32 -> F32 narrows: magnitudes at or above 2^24 round
    to the nearest representable f32 (the decode is named,
    and the narrowing is stated here, never silent)."""
    _dequant_check("I32", elements, 1, 4, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        var u = (
            UInt32(w[4 * i])
            | (UInt32(w[4 * i + 1]) << 8)
            | (UInt32(w[4 * i + 2]) << 16)
            | (UInt32(w[4 * i + 3]) << 24)
        )
        # Cycle-1 fix L62: stack scalar bitcast.
        var sv = bitcast[DType.int32, 1](SIMD[DType.uint32, 1](u))
        out[i] = Float32(Float64(sv))
    return out^


def dequant_i64_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """I64 -> F32 narrows through f64 (stated, never silent):
    only magnitudes below 2^24 survive exactly."""
    _dequant_check("I64", elements, 1, 8, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        var bits = UInt64(0)
        for j in range(8):
            bits |= UInt64(w[8 * i + j]) << UInt64(8 * j)
        # Cycle-1 fix L62: stack scalar bitcast.
        var sv = bitcast[DType.int64, 1](SIMD[DType.uint64, 1](bits))
        out[i] = Float32(Float64(sv))
    return out^


def dequant_f64_row(w: List[UInt8], elements: Int) raises -> List[Float32]:
    """F64 -> F32 narrows to the nearest representable f32
    (stated, never silent)."""
    _dequant_check("F64", elements, 1, 8, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for i in range(elements):
        out[i] = Float32(f64_from_le_list(w, 8 * i))
    return out^


def dequantize_tensor(
    type_id: Int, type_name: String, w: List[UInt8], elements: Int
) raises -> List[Float32]:
    """Decode a whole tensor's stored bytes to F32 values.

    The DECODE arm of the coverage table: every type this
    dispatcher serves is dequantized once at load and executed
    through the F32 path. Types executed natively (Q4_K, Q5_K,
    Q6_K) never come here; types with no decode path refuse BY
    NAME as dequant_unsupported_dtype, naming the type the
    tensor actually is, so nothing is ever silently mishandled.
    """
    _ = log_debug(
        "dequant",
        "decode type="
        + type_name
        + " elements="
        + String(elements)
        + " bytes="
        + String(len(w)),
    )
    if type_id == 0:
        return dequant_f32_row(w, elements)
    if type_id == 1:
        return dequant_f16_row(w, elements)
    if type_id == DT_BF16:
        return dequant_bf16_row(w, elements)
    if type_id == DT_Q8_0:
        return dequant_q8_0_row(w, elements)
    if type_id == DT_Q2_K:
        return dequant_q2_k_row(w, elements)
    if type_id == DT_Q3_K:
        return dequant_q3_k_row(w, elements)
    if type_id == DT_Q4_0:
        return dequant_q4_0_row(w, elements)
    if type_id == DT_Q4_1:
        return dequant_q4_1_row(w, elements)
    if type_id == DT_Q5_0:
        return dequant_q5_0_row(w, elements)
    if type_id == DT_Q5_1:
        return dequant_q5_1_row(w, elements)
    if type_id == DT_Q8_1:
        return dequant_q8_1_row(w, elements)
    if type_id == DT_IQ4_NL:
        return dequant_iq4_nl_row(w, elements)
    if type_id == DT_I8:
        return dequant_i8_row(w, elements)
    if type_id == DT_I16:
        return dequant_i16_row(w, elements)
    if type_id == DT_I32:
        return dequant_i32_row(w, elements)
    if type_id == DT_I64:
        return dequant_i64_row(w, elements)
    if type_id == DT_F64:
        return dequant_f64_row(w, elements)
    if is_tabled_iq(type_id):
        raise Error(
            "dequant_iq_tables_required: tensor type "
            + type_name
            + " (ggml type id "
            + String(type_id)
            + ") decodes through the IQ codebook tables;"
            + " call dequantize_tensor_tabled with loaded"
            + " tables (kernels/iq) instead"
        )
    raise Error(
        "dequant_unsupported_dtype: tensor type "
        + type_name
        + " (ggml type id "
        + String(type_id)
        + ") has no decode path in this engine; refusing to"
        + " substitute placeholder values"
    )


def dequantize_tensor_tabled(
    type_id: Int,
    type_name: String,
    w: List[UInt8],
    elements: Int,
    tables: IqTables,
    iq_grid_enabled: Bool,
) raises -> List[Float32]:
    """The dispatcher with the IQ codebook tables in hand.

    Tabled IQ types (the seven grid types plus IQ4_XS;
    is_tabled_iq) route to the kernels/iq decoders when
    iq_grid_enabled (the MOJO_ENGINE_DEQUANT_IQ_GRID
    switch); with the switch off they refuse with the
    EXACT pre-decoder refusal (dequant_unsupported_dtype,
    naming the type), so the opt-out reads back the old
    behavior byte for byte. Every other type delegates to
    dequantize_tensor unchanged; `tables` is only read for
    tabled types, so a caller with no tabled tensors may
    pass an unloaded IqTables.
    """
    if is_tabled_iq(type_id):
        if not iq_grid_enabled:
            raise Error(
                "dequant_unsupported_dtype: tensor type "
                + type_name
                + " (ggml type id "
                + String(type_id)
                + ") has no decode path in this engine; refusing to"
                + " substitute placeholder values"
            )
        _ = log_debug(
            "dequant",
            "decode type="
            + type_name
            + " elements="
            + String(elements)
            + " via=iq_tables",
        )
        if type_id == DT_IQ2_XXS:
            return dequant_iq2_xxs_row(w, elements, tables)
        if type_id == DT_IQ2_XS:
            return dequant_iq2_xs_row(w, elements, tables)
        if type_id == DT_IQ2_S:
            return dequant_iq2_s_row(w, elements, tables)
        if type_id == DT_IQ3_XXS:
            return dequant_iq3_xxs_row(w, elements, tables)
        if type_id == DT_IQ3_S:
            return dequant_iq3_s_row(w, elements, tables)
        if type_id == DT_IQ1_S:
            return dequant_iq1_s_row(w, elements, tables)
        if type_id == DT_IQ4_XS:
            return dequant_iq4_xs_row(w, elements, tables)
        if type_id == DT_IQ1_M:
            return dequant_iq1_m_row(w, elements, tables)
        # Cycle-1 fix L17: the fallthrough that used to sit
        # here decoded ANY unmatched tabled id as IQ1_M.
        # Every tabled type now names its branch; a future
        # type added to is_tabled_iq without a decoder
        # refuses by name instead of decoding as garbage.
        raise Error(
            "dequant_tabled_type_unhandled: tensor type "
            + type_name
            + " (ggml type id "
            + String(type_id)
            + ") is a tabled IQ type with no decoder branch"
            + " in dequantize_tensor_tabled"
        )
    return dequantize_tensor(type_id, type_name, w, elements)
