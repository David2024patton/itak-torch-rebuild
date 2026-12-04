# test_qkv_gpu_helpers.mojo - host tests for the fused QKV
# GEMV (Wave F1-B, src/kernels/qkv_gemv.mojo).
#
# Three proofs on the host:
#
# 1. The CPU twin is bit-identical to the three separate
#    CPU GEMVs (K1 for Q and K, Q6_K for V) - it IS those
#    calls; asserted element for element so the
#    construction can never drift.
# 2. The segment arithmetic (qkv_segment) maps every
#    workgroup to the right projection at every boundary:
#    a segment mixup writes K rows into the Q buffer, the
#    worst silent failure this fusion could have, so the
#    boundaries are pinned exactly, not sampled.
# 3. The Q/K segment's block-dot assembly, mirrored over
#    host bytes (the factored gate_up_block_dot expression
#    with the 4-groups-per-row stride: with one block per
#    row only subgroup 0 works, and its 16 threads' partials
#    must land on the CPU twin's row inside the bar), for
#    both the Q and K tensors. The V segment is the tuned
#    Q6_K kernel's thread pattern verbatim; its math is
#    proven by that kernel's own suites and by proof 1.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.k1_gemv.k1_gemv import (
    f16_to_f32,
    k1_gemv_cpu,
    k1_w32_scales,
    unpack_q_f32,
)
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from kernels.dequant.dequant import DT_Q4_K, DT_Q6_K
from kernels.qkv_gemv.qkv_gemv import (
    qkv_gemv_cpu,
    qkv_gemv_cpu_vq4k,
    qkv_segment,
    qkv_v_wgs,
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


def synth_q4k(state0: UInt32, rows: Int) -> List[UInt8]:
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


def synth_q6k(state0: UInt32, rows: Int) -> List[UInt8]:
    # Tamed like the q6k helper suite: d = 1.0 (power of
    # two) and scales of +-1/+-2 so the element route's
    # back-division is exact.
    var w = List[UInt8](capacity=rows * 210)
    w.resize(rows * 210, UInt8(0))
    var state = state0
    for i in range(rows * 210):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for r in range(rows):
        for i in range(16):
            w[r * 210 + 192 + i] = UInt8(1 if i % 3 != 0 else 0xFE)
        w[r * 210 + 208] = UInt8(0x00)
        w[r * 210 + 209] = UInt8(0x3C)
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
    var w_q = synth_q4k(101, 4)
    var w_k = synth_q4k(202, 4)
    var w_v = synth_q6k(303, 2)
    var x = synth_input(404)
    var triple = qkv_gemv_cpu(w_q, w_k, w_v, x, 4, 4, 2, 256)
    var q = k1_gemv_cpu(w_q, x, 4, 256)
    var k = k1_gemv_cpu(w_k, x, 4, 256)
    var v = q6k_gemv_cpu(w_v, x, 2, 256)
    for i in range(4):
        assert_equal(triple[0][i], q[i], "fused q row equals separate")
        assert_equal(triple[1][i], k[i], "fused k row equals separate")
    for i in range(2):
        assert_equal(triple[2][i], v[i], "fused v row equals separate")


def test_segment_boundaries() raises:
    # q_wgs = 3, k_wgs = 2, v workgroups = 5 (bids 0..9).
    # Expected mapping restated arithmetically: bids 0-2 are
    # Q (locals 0-2), 3-4 are K (locals 0-1), 5-9 are V
    # (locals 0-4).
    for bid in range(10):
        var want_seg = 0 if bid < 3 else (1 if bid < 5 else 2)
        var want_loc = bid if bid < 3 else (bid - 3 if bid < 5 else bid - 5)
        var seg = qkv_segment(bid, 3, 2)
        assert_equal(seg[0], want_seg, "segment id at boundary")
        assert_equal(seg[1], want_loc, "segment local index")
    # Degenerate widths still map sanely.
    var seg = qkv_segment(0, 1, 1)
    assert_equal(seg[0], 0, "single q workgroup")
    var seg2 = qkv_segment(2, 1, 1)
    assert_equal(seg2[0], 2, "first v workgroup after 1+1")


def block_dot_mirror(w: List[UInt8], x: List[Float32], t: Int) -> Float32:
    # The factored block dot over host bytes (thread t of a
    # 16-thread group, row 0, block 0): the same expression
    # the gate/up suite mirrors, restated here because the
    # Q/K segment assembles it with a different stride.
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
        "q/k segment mirror must meet the GEMV bar (" + label + ")",
    )


def test_v_wgs_dispatch() raises:
    # Tuning wave C1: the V segment's workgroup count is a
    # per-type dispatch, pinned exactly.
    assert_equal(qkv_v_wgs(1024, DT_Q6_K), 1024, "q6k v: one wg per row")
    assert_equal(qkv_v_wgs(1024, DT_Q4_K), 256, "q4k v: one wg per 4 rows")
    assert_equal(qkv_v_wgs(8, DT_Q4_K), 2, "q4k v small")
    assert_equal(qkv_v_wgs(1024, 13), -1, "q5k v: no implemented path")
    assert_equal(qkv_v_wgs(1024, 0), -1, "f32 v: no implemented path")
    # The mixed grid's segment boundaries: q 16 rows (4
    # wgs), k 8 rows (2 wgs), v 8 Q4_K rows (2 wgs); bids
    # 0..7 map Q/K/V with V locals counting WORKGROUPS.
    for bid in range(8):
        var want_seg = 0 if bid < 4 else (1 if bid < 6 else 2)
        var want_loc = bid if bid < 4 else (bid - 4 if bid < 6 else bid - 6)
        var seg = qkv_segment(bid, 4, 2)
        assert_equal(seg[0], want_seg, "mixed segment id")
        assert_equal(seg[1], want_loc, "mixed segment local")


def test_cpu_twin_vq4k_matches_separate_gemvs() raises:
    # The mixed-V twin is bit-identical to the three
    # separate projections for a Q4_K V, by construction
    # (it IS the three K1 CPU GEMVs); asserted element for
    # element so the construction can never drift.
    var w_q = synth_q4k(111, 4)
    var w_k = synth_q4k(222, 4)
    var w_v = synth_q4k(333, 4)
    var x = synth_input(444)
    var triple = qkv_gemv_cpu_vq4k(w_q, w_k, w_v, x, 4, 4, 4, 256)
    var q = k1_gemv_cpu(w_q, x, 4, 256)
    var k = k1_gemv_cpu(w_k, x, 4, 256)
    var v = k1_gemv_cpu(w_v, x, 4, 256)
    for i in range(4):
        assert_equal(triple[0][i], q[i], "mixed q row equals separate")
        assert_equal(triple[1][i], k[i], "mixed k row equals separate")
        assert_equal(triple[2][i], v[i], "mixed v row equals separate")


def test_v_segment_mirror_matches_cpu_twin() raises:
    # The Q4_K V segment assembles the same block dot with
    # the same 4-groups-per-row stride as Q/K; mirrored
    # over a synthetic V tensor against the K1 CPU twin.
    var w_v = synth_q4k(909, 1)
    var x = synth_input(919)
    check_mirror(w_v, x, "v-q4k")


def test_qk_segment_mirror_matches_cpu_twin() raises:
    var w_q = synth_q4k(505, 1)
    var w_k = synth_q4k(606, 1)
    var x = synth_input(707)
    check_mirror(w_q, x, "q")
    check_mirror(w_k, x, "k")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
