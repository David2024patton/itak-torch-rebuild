# decode_iq1.mojo - the 1-bit grid IQ decoders: IQ1_S,
# IQ1_M.
#
# Whole 256-element super-blocks to F32, following ggml's
# dequantize_row_iq1_s / dequantize_row_iq1_m operation for
# operation. The IQ1 grids hold SIGNED bytes; every decoded
# value is dl * (grid + delta), where delta is a per-group
# shift of +/- IQ1S_DELTA (0.125) selected by a stored bit.
# Grid index is 11 bits: a qs byte plus three high bits.
#
# Block layouts (ggml-common.h block_iq1_*):
#   IQ1_S (50 B): f16 d; uint8 qs[32]; uint16 qh[8]. Each
#     qh word carries its group's 3-bit scale (bits 12..14),
#     the delta sign (bit 15), and four 3-bit grid-index
#     high fields.
#   IQ1_M (56 B): uint8 qs[32]; uint8 qh[16]; uint8
#     scales[8]. There is no d field: the block scale is
#     an f16 whose bits are scattered across the four
#     scale words and reassembled before use. Each 32
#     group has TWO 3-bit scales (one per 16 elements),
#     packed six bits per group in the scale words; each
#     qh byte carries two grid-index high fields and two
#     delta bits.

from diag import log_debug
from kernels.iq.common import iq_dequant_check, iq_f16_to_f32, iq_read_f16, iq_read_u16
from kernels.iq.tables import IqTables

comptime IQ1S_DELTA = Float32(0.125)


def dequant_iq1_s_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ1_S", elements, 256, 50, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 50
        var d = iq_read_f16(w, off)
        var qs = off + 2
        var qh = off + 34
        for ib in range(8):
            var qh16 = iq_read_u16(w, qh + 2 * ib)
            var dl = d * Float32(2 * ((qh16 >> 12) & 7) + 1)
            var delta = -IQ1S_DELTA if qh16 & 0x8000 != 0 else IQ1S_DELTA
            for l in range(4):
                var idx = Int(w[qs + 4 * ib + l]) | (
                    ((qh16 >> (3 * l)) & 7) << 8
                )
                for j in range(8):
                    out[b * 256 + ib * 32 + l * 8 + j] = dl * (
                        Float32(tables.iq1s_at(idx, j)) + delta
                    )
    _ = log_debug("iq", "decode type=IQ1_S elements=" + String(elements))
    return out^


def dequant_iq1_m_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ1_M", elements, 256, 56, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 56
        var qs = off
        var qh = off + 32
        var scales = off + 48
        var sc0 = iq_read_u16(w, scales)
        var sc1 = iq_read_u16(w, scales + 2)
        var sc2 = iq_read_u16(w, scales + 4)
        var sc3 = iq_read_u16(w, scales + 6)
        var scale_bits = (
            (sc0 >> 12)
            | ((sc1 >> 8) & 0xF0)
            | ((sc2 >> 4) & 0xF00)
            | (sc3 & 0xF000)
        )
        var d = iq_f16_to_f32(UInt16(scale_bits))
        for ib in range(8):
            var scw = iq_read_u16(w, scales + 2 * (ib // 2))
            var shift = 6 * (ib % 2)
            var dl1 = d * Float32(2 * ((scw >> shift) & 7) + 1)
            var dl2 = d * Float32(2 * ((scw >> (shift + 3)) & 7) + 1)
            var qh0 = Int(w[qh + 2 * ib])
            var qh1 = Int(w[qh + 2 * ib + 1])
            var idx0 = Int(w[qs + 4 * ib]) | ((qh0 << 8) & 0x700)
            var idx1 = Int(w[qs + 4 * ib + 1]) | ((qh0 << 4) & 0x700)
            var idx2 = Int(w[qs + 4 * ib + 2]) | ((qh1 << 8) & 0x700)
            var idx3 = Int(w[qs + 4 * ib + 3]) | ((qh1 << 4) & 0x700)
            var d0 = -IQ1S_DELTA if qh0 & 0x08 != 0 else IQ1S_DELTA
            var d1 = -IQ1S_DELTA if qh0 & 0x80 != 0 else IQ1S_DELTA
            var d2 = -IQ1S_DELTA if qh1 & 0x08 != 0 else IQ1S_DELTA
            var d3 = -IQ1S_DELTA if qh1 & 0x80 != 0 else IQ1S_DELTA
            for l in range(4):
                var dl = dl1 if l < 2 else dl2
                var idx_l = (
                    idx0 if l == 0 else idx1 if l == 1 else idx2 if l == 2 else idx3
                )
                var delta_l = (
                    d0 if l == 0 else d1 if l == 1 else d2 if l == 2 else d3
                )
                for j in range(8):
                    out[b * 256 + ib * 32 + l * 8 + j] = dl * (
                        Float32(tables.iq1s_at(idx_l, j)) + delta_l
                    )
    _ = log_debug("iq", "decode type=IQ1_M elements=" + String(elements))
    return out^
