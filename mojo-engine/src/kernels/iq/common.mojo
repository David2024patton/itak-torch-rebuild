# common.mojo - shared helpers for the grid IQ decoders.
#
# The f16 conversion and byte readers mirror the house
# implementations in kernels/dequant.mojo exactly; they are
# restated here so this module is self-contained (the
# dispatcher in kernels/dequant.mojo imports this module,
# never the reverse). The shape check raises the same
# named refusal as the rest of the decode arm
# (dequant_bad_shape), so a malformed IQ tensor refuses
# identically whichever decoder it reaches.

from std.memory import bitcast

from diag import log_debug


def iq_f16_to_f32(bits: UInt16) -> Float32:
    # Exact f16 -> f32, identical to kernels/dequant.mojo,
    # including the exp == 31 class (GPU bit-trick
    # semantics: Inf stays Inf, NaN stays NaN; cycle-1
    # fix T17).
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
    shape as kernels/dequant.mojo's _dequant_check."""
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
