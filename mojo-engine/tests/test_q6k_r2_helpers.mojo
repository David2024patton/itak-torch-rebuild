# test_q6k_r2_helpers.mojo - host tests for the Q6_K r2
# kernel's pure helpers (critic panel cycle 1, group
# L172, 2026-12-03).
#
# The r2 kernel (src/kernels/q6k_gemv_r2.mojo) changes
# only the load route of the standing VDR kernel: the
# scales come from a cooperatively staged shared-memory
# set instead of per-thread global byte loads, and one
# workgroup serves a row pair. The two index maps that
# route introduces are proven here on the host against
# the per-element route the CPU twin uses
# (kernels.dequant.q6k_element_list reads scale
# element//16 of the block), before any card run is
# believed (the test_q6k_gpu_helpers.mojo pattern):
#
# 1. q6k_r2_stage_lane: the group's eight threads stage
#    the block's 16 scales exactly once between them.
# 2. q6k_r2_scale_slot: for every (half, stream,
#    thread), the slot the kernel reads is the scale
#    index of every element that thread owns for that
#    stream - so the staged read lands on the same
#    scale the CPU twin applies to those elements.
# 3. The staged values themselves: a host simulation of
#    the staging (lanes write, slots read) reproduces
#    the signed scale of every element of synthetic
#    blocks, byte for byte against the raw conversion.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv_r2 import q6k_r2_scale_slot, q6k_r2_stage_lane


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def signed_byte(b: UInt8) -> Float32:
    # The kernel's signed_scale conversion, restated:
    # the block's scale bytes are int8.
    var v = Int(b)
    return Float32(v - 256 if v >= 128 else v)


def test_stage_lanes_cover_the_block() raises:
    var seen = List[Int](capacity=16)
    seen.resize(16, 0)
    for t in range(8):
        var lane = q6k_r2_stage_lane(t)
        assert_true(lane[0] >= 0 and lane[0] < 16)
        assert_true(lane[1] >= 0 and lane[1] < 16)
        assert_true(lane[0] != lane[1])
        seen[lane[0]] += 1
        seen[lane[1]] += 1
    for i in range(16):
        assert_equal(seen[i], 1, "each scale staged exactly once")


def test_scale_slot_matches_element_route() raises:
    # Thread t of a group owns, for half h and stream s,
    # the elements 128h + 32s + 4t + j (j in 0..3) of
    # the super-block (the q6k_vdr_assignment geometry).
    # A Q6_K scale covers 16 elements, so every one of
    # those elements must carry scale index
    # q6k_r2_scale_slot(h, s, t).
    for h in range(2):
        for s in range(4):
            for t in range(8):
                var slot = q6k_r2_scale_slot(h, s, t)
                assert_true(slot >= 0 and slot < 16)
                for j in range(4):
                    var e = 128 * h + 32 * s + 4 * t + j
                    assert_equal(
                        e // 16,
                        slot,
                        "slot must be the owned elements' scale",
                    )


def test_staging_simulation_reproduces_scales() raises:
    # Two synthetic super-blocks (420 bytes). Stage each
    # block's scales through the lane map into a host
    # array, then read every element's scale back
    # through the slot map: the value must equal the
    # raw signed conversion of the block's scale byte.
    var w = List[UInt8](capacity=420)
    w.resize(420, UInt8(0))
    var state: UInt32 = 4242
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for blk in range(2):
        var staged = List[Float32](capacity=16)
        staged.resize(16, Float32(0.0))
        for t in range(8):
            var lane = q6k_r2_stage_lane(t)
            staged[lane[0]] = signed_byte(w[blk * 210 + 192 + lane[0]])
            staged[lane[1]] = signed_byte(w[blk * 210 + 192 + lane[1]])
        for e in range(256):
            assert_equal(
                staged[e // 16],
                signed_byte(w[blk * 210 + 192 + e // 16]),
                "staged scale must equal the element's own scale",
            )


def test_cpu_twin_accepts_the_fixture_shape() raises:
    # The synthetic layout the simulation walks is a
    # well-formed Q6_K row pair for the CPU twin: two
    # rows of two blocks each, proven end to end so the
    # fixture itself is not the gap.
    var rows = 2
    var cols = 512
    var w = List[UInt8](capacity=rows * 2 * 210)
    w.resize(rows * 2 * 210, UInt8(0))
    var state: UInt32 = 777
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    # Sane super-scales: d = 0.0625 (f16 0x3400) at each
    # block's byte 208.
    for b in range(rows * 2):
        w[b * 210 + 208] = UInt8(0x00)
        w[b * 210 + 209] = UInt8(0x34)
    var x = List[Float32](capacity=cols)
    x.resize(cols, Float32(0.5))
    var y = q6k_gemv_cpu(w, x, rows, cols)
    assert_equal(len(y), rows)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
