# decode_iq4.mojo - the IQ4_XS decoder.
#
# IQ4_XS is the tabled IQ family's scalar-codebook member:
# no grid, but its 4-bit codes select from the same
# 16-level non-linear codebook IQ4_NL uses (ggml's
# kvalues_iq4nl), held here as extracted table data like
# every other codebook in this module. What kept IQ4_XS
# refused after the grid types landed was not the codebook
# but its scale packing, which this decoder implements:
# each 32-element group carries a 6-bit scale split across
# scales_h (2 high bits per group) and scales_l (a nibble
# per group), applied as d * (scale - 32).
#
# The function decodes whole 256-element super-blocks to
# F32, following ggml's dequantize_row_iq4_xs
# (ggml-quants.c) operation for operation: same scale
# reconstruction, same nibble order (low nibbles are the
# group's first 16 elements, high nibbles the second 16),
# same multiply order.
#
# Block layout (ggml-common.h block_iq4_xs, 136 bytes;
# static_assert: sizeof(ggml_half) + sizeof(uint16_t)
# + QK_K/64 + QK_K/2 = 2 + 2 + 4 + 128):
#   f16 d; uint16 scales_h; uint8 scales_l[4];
#   uint8 qs[128].

from diag import log_debug
from kernels.iq.common import iq_dequant_check, iq_read_f16, iq_read_u16
from kernels.iq.tables import IqTables


def dequant_iq4_xs_row(
    w: List[UInt8], elements: Int, tables: IqTables
) raises -> List[Float32]:
    iq_dequant_check("IQ4_XS", elements, 256, 136, w)
    var out = List[Float32](capacity=elements)
    out.resize(elements, Float32(0.0))
    for b in range(elements // 256):
        var off = b * 136
        var d = iq_read_f16(w, off)
        var scales_h = iq_read_u16(w, off + 2)
        var scales_l = off + 4
        var qs = off + 8
        for ib in range(8):
            var ls = (
                (Int(w[scales_l + ib // 2]) >> (4 * (ib % 2))) & 0xF
            ) | (((scales_h >> (2 * ib)) & 3) << 4)
            var dl = d * Float32(ls - 32)
            for j in range(16):
                var byte = Int(w[qs + 16 * ib + j])
                out[b * 256 + ib * 32 + j] = dl * Float32(
                    tables.kvalues_at(byte & 0xF)
                )
                out[b * 256 + ib * 32 + j + 16] = dl * Float32(
                    tables.kvalues_at(byte >> 4)
                )
    _ = log_debug("iq", "decode type=IQ4_XS elements=" + String(elements))
    return out^
