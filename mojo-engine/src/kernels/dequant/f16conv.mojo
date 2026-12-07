# f16conv.mojo - the single f16 -> f32 conversion home
# for the kernel layer (cycle-2 critic fix G192,
# S3-R01-F6).
#
# f16_to_f32, its two byte readers, signed_byte, and the
# GPU bit-trick twin used to be re-implemented per kernel
# file (dequant, k1_gemv, f32_gemv, q5k_gemv, q6k_gemv,
# iq/common), and the cycle-1 T17 Inf/NaN fix had to be
# applied to every copy separately. They live here
# exactly once. This module is a leaf: it imports
# nothing from kernels/, so dequant.mojo (which imports
# the iq decoders) and iq/common.mojo (which the iq
# decoders import) can both point here without an
# import cycle.
#
# The conversions are exact: normals via
# (1 + frac/1024) * 2^(exp-15) (both factors exact in
# f32, power-of-two scaling exact); subnormals via
# frac * 2^-24 (exact); zero signed. The exp == 31
# class follows the GPU bit-trick semantics: Inf stays
# Inf (signed), NaN stays NaN with its payload shifted
# into the f32 mantissa - so the host and device
# decodes agree on all 65,536 patterns (cycle-1 fix
# T17).

from std.memory import bitcast


def f16_to_f32(bits: UInt16) -> Float32:
    # Exact f16 -> f32, the single definition every kernel imports (formerly k1_gemv.mojo's copy) / gguf::dequant.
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

def f16_to_f32_gpu(bits: UInt32) -> Float32:
    # Bit-trick f16 -> f32 for the GPU path, the same construction
    # the shipped wgpu K1 uses: normals rebias the exponent into
    # f32 bits directly, subnormals go through frac * 2^-24 (exact),
    # inf/NaN keep their class so a bad weight still fails the
    # comparison instead of silently changing the math.
    var sign = (bits >> 15) & 1
    var exp = (bits >> 10) & 31
    var frac = bits & 1023
    if exp == 31:
        return bitcast[DType.float32, 1](
            SIMD[DType.uint32, 1]((sign << 31) | 0x7F800000 | (frac << 13))
        )
    if exp == 0:
        var v = Float32(frac) * Float32(5.9604644775390625e-08)
        if sign == 1:
            return -v
        return v
    return bitcast[DType.float32, 1](
        SIMD[DType.uint32, 1]((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    )
