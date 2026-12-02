# decode_iq2.mojo - the 2-bit grid IQ decoders: IQ2_XXS,
# IQ2_XS, IQ2_S.
#
# Each function decodes whole 256-element super-blocks to
# F32, following the reference dequantizers in ggml's
# ggml-quants.c (dequantize_row_iq2_xxs / _iq2_xs / _iq2_s)
# operation for operation: same scale reconstruction, same
# grid indexing, same sign application, same multiply
# order. Grid and sign tables come from the loaded
# IqTables (tables.mojo); nothing is embedded here.
#
# Block layouts (ggml-common.h block_iq2_*):
#   IQ2_XXS (66 B): f16 d; uint16 qs[32]. The second word
#     of each 8-byte qs chunk carries the scale (top 4
#     bits) and the four 7-bit sign-table indices; the
#     chunk's first four bytes are the grid indices.
#   IQ2_XS (74 B): f16 d; uint16 qs[32]; uint8 scales[8].
#     Each qs word: low 9 bits grid index, high 7 bits
#     sign-table index. Scale nibbles are per 32-group.
#   IQ2_S (82 B): f16 d; uint8 qs[64]; uint8 qh[8];
#     uint8 scales[8]. Grid index is 10 bits: a qs byte
#     plus two qh bits; the sign bytes are the second
#     half of qs itself.

from diag import log_debug
from kernels.iq.common import iq_dequant_check, iq_read_f16, iq_read_u16, iq_read_u32
from kernels.iq.tables import IqTables


def dequant_iq2_xxs_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ2_XXS", elements, 256, 66, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 66
        var d = iq_read_f16(w, off)
        var qs = off + 2
        for ib32 in range(8):
            var chunk = qs + 4 * ib32
            var aux1 = iq_read_u32(w, chunk + 4)
            var db = d * (Float32(0.5) + Float32(aux1 >> 28)) * Float32(0.25)
            for l in range(4):
                var grid_idx = Int(w[chunk + l])
                var signs = tables.ksigns_at(Int((aux1 >> UInt32(7 * l)) & 127))
                for j in range(8):
                    var s = Float32(-1.0) if signs & tables.kmask_at(j) != 0 else Float32(1.0)
                    out[b * 256 + ib32 * 32 + l * 8 + j] = (
                        db * Float32(tables.iq2xxs_at(grid_idx, j)) * s
                    )
    _ = log_debug("iq", "decode type=IQ2_XXS elements=" + String(elements))
    return out^


def dequant_iq2_xs_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ2_XS", elements, 256, 74, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 74
        var d = iq_read_f16(w, off)
        var qs = off + 2
        var scales = off + 66
        for ib32 in range(8):
            var sc = Int(w[scales + ib32])
            var db0 = d * (Float32(0.5) + Float32(sc & 0xF)) * Float32(0.25)
            var db1 = d * (Float32(0.5) + Float32(sc >> 4)) * Float32(0.25)
            for l in range(4):
                var q16 = iq_read_u16(w, qs + 2 * (4 * ib32 + l))
                var grid_idx = q16 & 511
                var signs = tables.ksigns_at(q16 >> 9)
                var db = db0 if l < 2 else db1
                for j in range(8):
                    var s = Float32(-1.0) if signs & tables.kmask_at(j) != 0 else Float32(1.0)
                    out[b * 256 + ib32 * 32 + l * 8 + j] = (
                        db * Float32(tables.iq2xs_at(grid_idx, j)) * s
                    )
    _ = log_debug("iq", "decode type=IQ2_XS elements=" + String(elements))
    return out^


def dequant_iq2_s_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ2_S", elements, 256, 82, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 82
        var d = iq_read_f16(w, off)
        var qs = off + 2
        var qh = off + 66
        var scales = off + 74
        for ib32 in range(8):
            var sc = Int(w[scales + ib32])
            var db0 = d * (Float32(0.5) + Float32(sc & 0xF)) * Float32(0.25)
            var db1 = d * (Float32(0.5) + Float32(sc >> 4)) * Float32(0.25)
            var qs_p = qs + 4 * ib32
            var signs_p = qs + 32 + 4 * ib32
            for l in range(4):
                var grid_idx = Int(w[qs_p + l]) | (
                    (Int(w[qh + ib32]) << (8 - 2 * l)) & 0x300
                )
                var sign_byte = Int(w[signs_p + l])
                var db = db0 if l < 2 else db1
                for j in range(8):
                    var s = Float32(-1.0) if sign_byte & tables.kmask_at(j) != 0 else Float32(1.0)
                    out[b * 256 + ib32 * 32 + l * 8 + j] = (
                        db * Float32(tables.iq2s_at(grid_idx, j)) * s
                    )
    _ = log_debug("iq", "decode type=IQ2_S elements=" + String(elements))
    return out^
