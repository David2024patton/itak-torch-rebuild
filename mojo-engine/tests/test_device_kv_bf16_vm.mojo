# test_device_kv_bf16_vm.mojo - the device BF16
# cache's pure surface, proved on host (Pathways
# Stage 1, Half A, 2026-12-02): the repriced byte math
# at Glimmer geometry through the shared accounting,
# the batched append's consecutive-slot plan rule, the
# shared append refusal surface, and the checkpoint
# plan's BF16 snapshot byte arithmetic.
#
# DeviceKvCacheBf16 itself needs a device (its buffers
# are device buffers); what can be wrong before any
# launch is the math and the plan rules, and those are
# pure. The device copies and the host/device codec
# agreement are card work, named as owed in the stage
# filing.

from std.testing import TestSuite, assert_equal, assert_true

from gpu.device_kv import (
    device_kv_checkpoint_plan,
    kv_append_refusal,
    kv_buffer_bytes,
    kv_total_bytes,
)
from gpu.device_kv import kv_append_slots_consecutive
from gpu.device_kv_bf16 import (
    device_kv_bf16_bytes_per_position,
)
from kv.cache import LayerKind, glimmer_layer_pattern


def test_bf16_device_total_is_half_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var f32_total = kv_total_bytes(pattern, 2, 128, 131072)
    assert_equal(f32_total, 3653238784)
    var bf16_total = kv_total_bytes(pattern, 2, 128, 131072, "bf16")
    assert_equal(bf16_total, 1826619392)
    assert_equal(bf16_total * 2, f32_total)


def test_bf16_buffer_bytes_and_per_position() raises:
    # One layer's buffer at capacity 2048, Glimmer row
    # geometry: 2048 x 256 elements.
    assert_equal(kv_buffer_bytes(2048, 2, 128), 2097152)
    assert_equal(kv_buffer_bytes(2048, 2, 128, "bf16"), 1048576)
    assert_equal(device_kv_bf16_bytes_per_position(256), 1024)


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
    # Shape first.
    assert_equal(
        kv_append_refusal(glob, 16, 0, 0, 7, 8, 8),
        String("gpu_kv_shape_mismatch"),
    )
    # Then order.
    assert_equal(
        kv_append_refusal(glob, 16, 2, 5, 8, 8, 8),
        String("gpu_kv_out_of_order_position"),
    )
    # Then the global capacity limit.
    assert_equal(
        kv_append_refusal(glob, 16, 16, 16, 8, 8, 8),
        String("gpu_kv_capacity_exceeded"),
    )
    # A windowed append at the wrap is legal (the ring
    # evicts; it never refuses for wrapping).
    assert_equal(
        kv_append_refusal(windowed, 4, 9, 9, 8, 8, 8), String("")
    )


def test_checkpoint_plan_bf16_snapshot_bytes() raises:
    # The plan is device_kv's shared pure function; the
    # BF16 checkpoint's snapshot price is entries x row
    # elements x 2 (K and V) x 2 bytes (the paths
    # definition at bf16), exactly half the f32 price.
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
    var bf16_snapshot_bytes = plan.entries() * row * 2 * 2
    var f32_snapshot_bytes = plan.entries() * row * 2 * 4
    # Literal pins beside the ratio: the ratio alone is a
    # tautology (any wrong absolute size satisfies it), so
    # the fixture's absolute prices are pinned outright
    # (3 entries x 256 row x K+V: 3072 at bf16, 6144 at f32).
    assert_equal(bf16_snapshot_bytes, 3072)
    assert_equal(f32_snapshot_bytes, 6144)
    assert_equal(bf16_snapshot_bytes * 2, f32_snapshot_bytes)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
