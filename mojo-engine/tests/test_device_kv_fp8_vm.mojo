# test_device_kv_fp8_vm.mojo - the device FP8
# cache's pure surface, proved on host (Pathways
# Stage 3, 2026-12-02): the honest byte math at
# Glimmer geometry (elements through the one
# definition plus the scale side data), the batched
# append's consecutive-slot plan rule, the shared
# append refusal surface, and the checkpoint plan's
# FP8 snapshot byte arithmetic (codes + scales).
#
# DeviceKvCacheFp8 itself needs a device (its buffers
# are device buffers); what can be wrong before any
# launch is the math and the plan rules, and those are
# pure. The device copies and the host/device codec
# agreement (the kernels call the host codec's own
# functions) are card work, named as owed in the stage
# filing.

from std.testing import TestSuite, assert_equal, assert_true

from gpu.device_kv import (
    device_kv_checkpoint_plan,
    kv_append_refusal,
    kv_buffer_bytes,
    kv_total_bytes,
)
from gpu.device_kv import kv_append_slots_consecutive
from gpu.device_kv_fp8 import (
    device_kv_fp8_bytes_per_position,
)
from kv.cache import LayerKind, glimmer_layer_pattern
from kv.cache_fp8 import kv_fp8_scale_bytes, kv_fp8_total_bytes


def test_fp8_device_total_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var f32_total = kv_total_bytes(pattern, 2, 128, 131072)
    assert_equal(f32_total, 3653238784)
    var elements = kv_total_bytes(pattern, 2, 128, 131072, "fp8")
    assert_equal(elements, 913309696)
    assert_equal(elements * 4, f32_total)
    var scales = kv_fp8_scale_bytes(pattern, 2, 128, 131072)
    assert_equal(scales, 28540928)
    var total = kv_fp8_total_bytes(pattern, 2, 128, 131072)
    assert_equal(total, 941850624)
    assert_equal(total, elements + scales)


def test_fp8_buffer_bytes_and_per_position() raises:
    # One layer's code buffer at capacity 2048, Glimmer
    # row geometry: 2048 x 256 elements at 1 B.
    assert_equal(kv_buffer_bytes(2048, 2, 128), 2097152)
    assert_equal(kv_buffer_bytes(2048, 2, 128, "fp8"), 524288)
    # Per position per layer: 512 B of codes + 16 B of
    # scales = 528 B.
    assert_equal(device_kv_fp8_bytes_per_position(256, 2), 528)


def test_slots_consecutive_plan_rule() raises:
    var run = List[Int]()
    for s in [3, 4, 5]:
        run.append(s)
    assert_true(kv_append_slots_consecutive(run))
    var wrapped = List[Int]()
    for s in [3, 0, 1]:
        wrapped.append(s)
    assert_true(not kv_append_slots_consecutive(wrapped))
    var single = List[Int]()
    single.append(7)
    assert_true(kv_append_slots_consecutive(single))
    assert_true(not kv_append_slots_consecutive(List[Int]()))


def test_shared_append_refusal_surface() raises:
    var glob = LayerKind.make_global()
    var windowed = LayerKind.make_windowed(4)
    assert_equal(
        kv_append_refusal(glob, 16, 0, 0, 7, 8, 8),
        String("gpu_kv_shape_mismatch"),
    )
    assert_equal(
        kv_append_refusal(glob, 16, 2, 5, 8, 8, 8),
        String("gpu_kv_out_of_order_position"),
    )
    assert_equal(
        kv_append_refusal(glob, 16, 16, 16, 8, 8, 8),
        String("gpu_kv_capacity_exceeded"),
    )
    assert_equal(
        kv_append_refusal(windowed, 4, 9, 9, 8, 8, 8), String("")
    )


def test_checkpoint_plan_fp8_snapshot_bytes() raises:
    # The plan is device_kv's shared pure function; the
    # FP8 checkpoint's snapshot price is entries x row
    # code elements x 2 (K and V) x 1 B, plus entries x
    # scales-per-row x 2 (K and V) x 4 B for the scales
    # the snapshot restores alongside the codes.
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_global())
    kinds.append(LayerKind.make_windowed(8))
    var appended = List[Int]()
    appended.append(3)
    appended.append(3)
    var slots = List[List[Int]]()
    slots.append(List[Int]())
    var ring = List[Int]()
    ring.resize(8, -1)
    slots.append(ring^)
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 3)
    assert_equal(plan.entries(), 3)
    var row = 256
    var sp = 2
    var code_bytes = plan.entries() * row * 2 * 1
    var scale_bytes = plan.entries() * sp * 2 * 4
    assert_equal(code_bytes, 1536)
    assert_equal(scale_bytes, 48)
    assert_equal(code_bytes + scale_bytes, 1584)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
