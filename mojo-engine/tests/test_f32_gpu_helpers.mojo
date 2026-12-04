# test_f32_gpu_helpers.mojo - host tests for the tuned
# plain-float GPU kernels' pure helpers (lane mojo-d3-gemv,
# Wave D).
#
# The tuned kernels (src/kernels/f32_gemv.mojo) move weights
# as vec4 loads and decode F16 quads from word pairs; the
# pure pieces are proven here on the host before any card
# run is believed (the test_k1_gpu_helpers.mojo pattern):
#
# 1. f16_to_f32_gpu (bit-trick decode) must equal
#    kernels.dequant.f16_to_f32 on every one of the
#    65,536 f16 patterns, bit for bit, including the
#    inf/NaN class: cycle-1 fix T17 aligned the host
#    decode to the GPU bit-trick semantics there (Inf
#    stays Inf, NaN stays NaN), where the two previously
#    diverged by design. The IQ copy
#    (kernels.iq.common.iq_f16_to_f32) carries the same
#    semantics and is swept the same way.
# 2. f16_quad_from_words must decode a quad's four halves,
#    in order, exactly as the exact decode does, over
#    randomized word pairs (normals, subnormals, zero, and
#    signed values all appear in an LCG sweep).

from std.memory import bitcast
from std.testing import TestSuite, assert_true, assert_equal

from kernels.dequant import dequant
from kernels.f32_gemv.f32_gemv import f16_to_f32_gpu, f16_quad_from_words
from kernels.iq.common import iq_f16_to_f32


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def test_f16_gpu_matches_exact_decode() raises:
    # All 65,536 patterns, compared as BITS (NaN != NaN
    # as a value): the host decode and the GPU bit-trick
    # must be bit-identical everywhere, 0x7C00 -> +Inf
    # and 0xFC00 -> -Inf included.
    var checked = 0
    for bits in range(65536):
        var exact = dequant.f16_to_f32(UInt16(bits))
        var fast = f16_to_f32_gpu(UInt32(bits))
        assert_equal(
            bitcast[DType.uint32, 1](fast)[0],
            bitcast[DType.uint32, 1](exact)[0],
            "f16 bit-trick disagrees with the exact decode",
        )
        checked += 1
    assert_equal(checked, 65536)


def test_f16_iq_copy_matches_gpu_semantics() raises:
    # The IQ host copy carries the same decode: swept
    # against the GPU bit-trick over all patterns.
    for bits in range(65536):
        var iq = iq_f16_to_f32(UInt16(bits))
        var fast = f16_to_f32_gpu(UInt32(bits))
        assert_equal(
            bitcast[DType.uint32, 1](iq)[0],
            bitcast[DType.uint32, 1](fast)[0],
            "iq f16 decode disagrees with the GPU semantics",
        )


def test_f16_quad_from_words_matches_exact_decode() raises:
    var state: UInt32 = 31337
    for _trial in range(256):
        state = lcg_next(state)
        var lo = state
        state = lcg_next(state)
        var hi = state
        # Skip the trial if any half is in the inf/NaN class.
        var halves = List[UInt16](capacity=4)
        halves.append(UInt16(lo & 0xFFFF))
        halves.append(UInt16(lo >> 16))
        halves.append(UInt16(hi & 0xFFFF))
        halves.append(UInt16(hi >> 16))
        var skip = False
        for j in range(4):
            if ((Int(halves[j]) >> 10) & 0x1F) == 31:
                skip = True
        if skip:
            continue
        var quad = f16_quad_from_words(lo, hi)
        for j in range(4):
            var expected = dequant.f16_to_f32(halves[j])
            var got = quad[0] if j == 0 else (
                quad[1] if j == 1 else (quad[2] if j == 2 else quad[3])
            )
            assert_equal(
                got,
                expected,
                "f16 quad decode disagrees with the exact decode",
            )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
