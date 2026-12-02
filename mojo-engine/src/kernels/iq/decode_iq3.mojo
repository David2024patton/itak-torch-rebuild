# decode_iq3.mojo - the 3-bit grid IQ decoders: IQ3_XXS,
# IQ3_S.
#
# Whole 256-element super-blocks to F32, following ggml's
# dequantize_row_iq3_xxs / dequantize_row_iq3_s operation
# for operation. The 3-bit grids pack FOUR values per
# entry (uint32 words), so each grid index yields half an
# 8-element group; two indices fill a group.
#
# Block layouts (ggml-common.h block_iq3_*):
#   IQ3_XXS (98 B): f16 d; uint8 qs[96]. The last 32 qs
#     bytes are scales-and-signs words: per 32-group, the
#     top 4 bits of the word are the scale and the four
#     7-bit fields are sign-table indices. The first 64
#     qs bytes are grid indices, two per 8-group.
#   IQ3_S (110 B): f16 d; uint8 qs[64]; uint8 qh[8];
#     uint8 signs[32]; uint8 scales[4]. Grid index is 9
#     bits: a qs byte plus one qh bit (a different bit
#     position for the first and second index of a pair).
#     Scales are per 64 elements, applied as (1 + 2*n).

from diag import log_debug
from kernels.iq.common import iq_dequant_check, iq_read_f16, iq_read_u32
from kernels.iq.tables import IqTables


def dequant_iq3_xxs_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ3_XXS", elements, 256, 98, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 98
        var d = iq_read_f16(w, off)
        var qs = off + 2
        var sas = qs + 64
        for ib32 in range(8):
            var aux = iq_read_u32(w, sas + 4 * ib32)
            var db = d * (Float32(0.5) + Float32(aux >> 28)) * Float32(0.5)
            var qs_p = qs + 8 * ib32
            for l in range(4):
                var signs = tables.ksigns_at(Int((aux >> UInt32(7 * l)) & 127))
                var g1 = Int(w[qs_p + 2 * l])
                var g2 = Int(w[qs_p + 2 * l + 1])
                for j in range(4):
                    var s0 = Float32(-1.0) if signs & tables.kmask_at(j) != 0 else Float32(1.0)
                    var s1 = Float32(-1.0) if signs & tables.kmask_at(j + 4) != 0 else Float32(1.0)
                    out[b * 256 + ib32 * 32 + l * 8 + j] = (
                        db * Float32(tables.iq3xxs_at(g1, j)) * s0
                    )
                    out[b * 256 + ib32 * 32 + l * 8 + j + 4] = (
                        db * Float32(tables.iq3xxs_at(g2, j)) * s1
                    )
    _ = log_debug("iq", "decode type=IQ3_XXS elements=" + String(elements))
    return out^


def _iq3s_half(
    w: List[UInt8],
    tables: IqTables,
    qs_p: Int,
    qhb: Int,
    signs_p: Int,
    db: Float32,
    mut out: List[Float32],
    out_base: Int,
):
    """One 32-element half of an IQ3_S 64-element group:
    four index pairs against one qh byte."""
    for l in range(4):
        var g1 = Int(w[qs_p + 2 * l]) | ((qhb << (8 - 2 * l)) & 256)
        var g2 = Int(w[qs_p + 2 * l + 1]) | ((qhb << (7 - 2 * l)) & 256)
        var sign_byte = Int(w[signs_p + l])
        for j in range(4):
            var s0 = Float32(-1.0) if sign_byte & tables.kmask_at(j) != 0 else Float32(1.0)
            var s1 = Float32(-1.0) if sign_byte & tables.kmask_at(j + 4) != 0 else Float32(1.0)
            out[out_base + l * 8 + j] = db * Float32(tables.iq3s_at(g1, j)) * s0
            out[out_base + l * 8 + j + 4] = db * Float32(tables.iq3s_at(g2, j)) * s1


def dequant_iq3_s_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ3_S", elements, 256, 110, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 110
        var d = iq_read_f16(w, off)
        var qs = off + 2
        var qh = off + 66
        var signs = off + 74
        var scales = off + 106
        for p in range(4):
            var sc = Int(w[scales + p])
            var db1 = d * Float32(1 + 2 * (sc & 0xF))
            var db2 = d * Float32(1 + 2 * (sc >> 4))
            var base = b * 256 + p * 64
            _iq3s_half(
                w, tables, qs + 16 * p, Int(w[qh + 2 * p]), signs + 8 * p,
                db1, out, base,
            )
            _iq3s_half(
                w, tables, qs + 16 * p + 8, Int(w[qh + 2 * p + 1]),
                signs + 8 * p + 4, db2, out, base + 32,
            )
    _ = log_debug("iq", "decode type=IQ3_S elements=" + String(elements))
    return out^
