# common.mojo - shared helpers for the grid IQ decoders.
#
# The f16 conversion is the single implementation in
# kernels/dequant/f16conv.mojo (a leaf module inside the
# dequant package: it imports nothing from kernels/, so
# kernels/dequant/dequant.mojo, which imports this
# module's decoders, and this module can both point at
# it without an import cycle; cycle-2 critic fix G192). The byte
# readers below are this module's own. The shape check
# raises the same
# named refusal as the rest of the decode arm
# (dequant_bad_shape), so a malformed IQ tensor refuses
# identically whichever decoder it reaches.

from std.memory import bitcast

from kernels.dequant.f16conv import f16_to_f32 as iq_f16_to_f32

from diag import log_debug


def iq_read_f16(w: List[UInt8], off: Int) -> Float32:
    var bits = UInt16(w[off]) | (UInt16(w[off + 1]) << 8)
    return iq_f16_to_f32(bits)


def iq_read_u16(w: List[UInt8], off: Int) -> Int:
    return Int(w[off]) | (Int(w[off + 1]) << 8)


def iq_read_u32(w: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(w[off])
        | (UInt32(w[off + 1]) << 8)
        | (UInt32(w[off + 2]) << 16)
        | (UInt32(w[off + 3]) << 24)
    )


def iq_dequant_check(
    type_name: String, elements: Int, block: Int, block_bytes: Int, w: List[UInt8]
) raises:
    """The decode arm's shape guard, same name and wording
    shape as kernels/dequant/dequant.mojo's _dequant_check."""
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
    _ = log_debug(
        "iq", "check type=" + type_name + " elements=" + String(elements)
    )
