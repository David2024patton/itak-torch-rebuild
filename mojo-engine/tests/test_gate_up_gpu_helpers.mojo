# test_gate_up_gpu_helpers.mojo - host tests for the fused
# gate + up GEMV (Wave F1-B, src/kernels/gate_up_gemv.mojo).
#
# The fusion's claim is narrow: same math, one launch. Two
# proofs on the host:
#
# 1. The CPU twin is bit-identical to the two separate K1
#    CPU GEMVs, by construction (it IS those two calls);
#    asserted element for element so the construction can
#    never drift.
# 2. The factored block dot (gate_up_block_dot's
#    expression, mirrored here over host bytes) summed over
#    one 16-thread group lands on the CPU twin's row value
#    inside the kernel family's bar (rel <= 1e-4, the
#    compare.py metric) for BOTH tensors. The mirror uses
#    the same proven helpers the kernel uses
#    (k1_w32_scales for the scale pairs, unpack_q_f32 for
#    the quads), so what is proven is the factored
#    expression's assembly: pair selection, quad order, and
#    the d / dmin terms.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.gate_up_gemv.gate_up_gemv import gate_up_gemv_cpu
from kernels.k1_gemv.k1_gemv import (
    f16_to_f32,
    k1_gemv_cpu,
    k1_w32_scales,
    unpack_q_f32,
)


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def sb_word(sb: List[UInt8], sb_off: Int, off: Int) -> UInt32:
    return (
        UInt32(sb[sb_off + off])
        | (UInt32(sb[sb_off + off + 1]) << 8)
        | (UInt32(sb[sb_off + off + 2]) << 16)
        | (UInt32(sb[sb_off + off + 3]) << 24)
    )


def synth_weights(state0: UInt32, rows: Int) -> List[UInt8]:
    # rows x 1 super-block of LCG bytes with sane f16
    # super-scales (1.0 / 0.5 per block, as the other helper
    # suites tame them).
    var w = List[UInt8](capacity=rows * 144)
    w.resize(rows * 144, UInt8(0))
    var state = state0
    for i in range(rows * 144):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for r in range(rows):
        w[r * 144 + 0] = UInt8(0x00)
        w[r * 144 + 1] = UInt8(0x3C)
        w[r * 144 + 2] = UInt8(0x00)
        w[r * 144 + 3] = UInt8(0x38)
    return w^


def synth_input(state0: UInt32) -> List[Float32]:
    var x = List[Float32](capacity=256)
    x.resize(256, Float32(0.0))
    var state = state0
    for i in range(256):
        state = lcg_next(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(128.0)
    return x^


def test_cpu_twin_matches_separate_gemvs() raises:
    var w_gate = synth_weights(111, 2)
    var w_up = synth_weights(222, 2)
    var x = synth_input(333)
    var pair = gate_up_gemv_cpu(w_gate, w_up, x, 2, 256)
    var gate = k1_gemv_cpu(w_gate, x, 2, 256)
    var up = k1_gemv_cpu(w_up, x, 2, 256)
    for i in range(2):
        assert_equal(pair[0][i], gate[i], "fused gate row equals separate")
        assert_equal(pair[1][i], up[i], "fused up row equals separate")


def block_dot_mirror(w: List[UInt8], x: List[Float32], t: Int) -> Float32:
    # gate_up_block_dot's expression over host bytes for
    # thread t of a 16-thread group, row 0, block 0.
    var half = t // 8
    var w0_off = 4 + 8 * half + (t % 8)
    var yv = 16 * half + (t % 8)
    var xa = SIMD[DType.float32, 4](
        x[yv * 4], x[yv * 4 + 1], x[yv * 4 + 2], x[yv * 4 + 3]
    )
    var xbq = SIMD[DType.float32, 4](
        x[yv * 4 + 32], x[yv * 4 + 33], x[yv * 4 + 34], x[yv * 4 + 35]
    )
    var xc = SIMD[DType.float32, 4](
        x[yv * 4 + 128], x[yv * 4 + 129], x[yv * 4 + 130], x[yv * 4 + 131]
    )
    var xd = SIMD[DType.float32, 4](
        x[yv * 4 + 160], x[yv * 4 + 161], x[yv * 4 + 162], x[yv * 4 + 163]
    )
    var d = f16_to_f32(UInt16(w[0]) | (UInt16(w[1]) << 8))
    var dmin = f16_to_f32(UInt16(w[2]) | (UInt16(w[3]) << 8))
    var w1 = sb_word(w, 0, 4)
    var w2 = sb_word(w, 0, 8)
    var w3 = sb_word(w, 0, 12)
    var pair_lo = k1_w32_scales(w1, w2, w3, half)
    var pair_hi = k1_w32_scales(w1, w2, w3, half + 2)
    var q0 = unpack_q_f32(sb_word(w, 0, w0_off * 4))
    var q1 = unpack_q_f32(sb_word(w, 0, (w0_off + 16) * 4))
    return d * (
        pair_lo[0] * (q0[0] * xa).reduce_add()
        + pair_lo[1] * (q0[1] * xbq).reduce_add()
        + pair_hi[0] * (q1[0] * xc).reduce_add()
        + pair_hi[1] * (q1[1] * xd).reduce_add()
    ) - dmin * (
        pair_lo[2] * xa.reduce_add()
        + pair_lo[3] * xbq.reduce_add()
        + pair_hi[2] * xc.reduce_add()
        + pair_hi[3] * xd.reduce_add()
    )


def check_mirror(w: List[UInt8], x: List[Float32], label: String) raises:
    var total = Float32(0.0)
    for t in range(16):
        total += block_dot_mirror(w, x, t)
    var cpu_row = k1_gemv_cpu(w, x, 1, 256)
    var diff = total - cpu_row[0]
    if diff < Float32(0.0):
        diff = -diff
    var scale = cpu_row[0]
    if scale < Float32(0.0):
        scale = -scale
    if scale < Float32(1.0):
        scale = Float32(1.0)
    assert_true(
        diff / scale <= Float32(1.0e-4),
        "block-dot mirror must meet the GEMV bar (" + label + ")",
    )


def test_block_dot_mirror_matches_cpu_twin() raises:
    var w_gate = synth_weights(444, 1)
    var w_up = synth_weights(555, 1)
    var x = synth_input(666)
    check_mirror(w_gate, x, "gate")
    check_mirror(w_up, x, "up")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
