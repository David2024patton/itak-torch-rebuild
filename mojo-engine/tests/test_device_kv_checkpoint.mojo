# test_device_kv_checkpoint.mojo - Wave GPU-SPEC: the device
# KV checkpoint/rewind PLAN, proved on host.
#
# DeviceKvCache.checkpoint snapshots ring rows on device;
# what can be wrong before any launch is the plan: which
# slots get guarded, the base accounting, and the refusal
# surface. The plan is a pure function over host-side layer
# state (kinds, appended counts, ring slot_position lists),
# so it is proved here exactly, mirroring the CPU cache's
# checkpoint tests (test_kv_cache) case for case where the
# semantics are shared: the slot selection (including past
# a ring wrap), the restore-index selection at every keep
# point of the span, and every named refusal. The device
# row copies themselves are card work (the coordinator's
# window), gated by the compile gate's probe.

from std.testing import TestSuite, assert_true, assert_equal

from gpu.device_kv import (
    device_kv_checkpoint_plan,
    device_kv_checkpoint_restore_indices,
)
from kv.cache import LayerKind


def _kinds() raises -> List[LayerKind]:
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_global())
    kinds.append(LayerKind.make_windowed(4))
    kinds.append(LayerKind.make_global())
    kinds.append(LayerKind.make_windowed(8))
    return kinds^


def _slots(window: Int, held: List[Int]) -> List[Int]:
    var out = List[Int]()
    out.resize(window, -1)
    for i in range(len(held)):
        out[i] = held[i]
    return out^


def test_plan_global_only_snapshots_nothing() raises:
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_global())
    kinds.append(LayerKind.make_global())
    var appended = List[Int]()
    appended.append(7)
    appended.append(7)
    var slots = List[List[Int]]()
    slots.append(List[Int]())
    slots.append(List[Int]())
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 5)
    assert_equal(plan.base, 7)
    assert_equal(plan.rows, 5)
    assert_equal(plan.entries(), 0)


def test_plan_windowed_slot_selection() raises:
    var kinds = _kinds()
    var appended = List[Int]()
    for _ in range(4):
        appended.append(3)
    var slots = List[List[Int]]()
    slots.append(List[Int]())
    slots.append(_slots(4, [0, 1, 2]))
    slots.append(List[Int]())
    slots.append(_slots(8, [0, 1, 2]))
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 3)
    assert_equal(plan.base, 3)
    # Two windowed layers x 3 positions = 6 guarded slots.
    assert_equal(plan.entries(), 6)
    # Layer 1 (window 4): positions 3,4,5 -> slots 3,0,1;
    # the slot_position records pass through untouched.
    assert_equal(plan.snap_layer[0], 1)
    assert_equal(plan.snap_slot[0], 3)
    assert_equal(plan.snap_position[0], 3)
    assert_equal(plan.snap_slot_position[0], -1)
    assert_equal(plan.snap_slot[1], 0)
    assert_equal(plan.snap_position[1], 4)
    assert_equal(plan.snap_slot_position[1], 0)
    assert_equal(plan.snap_slot[2], 1)
    assert_equal(plan.snap_position[2], 5)
    # Layer 3 (window 8): positions 3,4,5 -> slots 3,4,5.
    assert_equal(plan.snap_layer[3], 3)
    assert_equal(plan.snap_slot[3], 3)
    assert_equal(plan.snap_slot[5], 5)


def test_plan_past_ring_wrap() raises:
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_windowed(4))
    var appended = List[Int]()
    appended.append(6)
    var slots = List[List[Int]]()
    # Ring holds positions 4,5 in slots 0,1 and 2,3 in 2,3.
    slots.append(_slots(4, [4, 5, 2, 3]))
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 3)
    assert_equal(plan.base, 6)
    assert_equal(plan.entries(), 3)
    assert_equal(plan.snap_slot[0], 2)
    assert_equal(plan.snap_position[0], 6)
    assert_equal(plan.snap_slot_position[0], 2)
    assert_equal(plan.snap_slot[1], 3)
    assert_equal(plan.snap_position[1], 7)
    assert_equal(plan.snap_slot[2], 0)
    assert_equal(plan.snap_position[2], 8)
    assert_equal(plan.snap_slot_position[2], 4)


def test_plan_refusals_are_named() raises:
    var kinds = _kinds()
    var appended = List[Int]()
    for _ in range(4):
        appended.append(3)
    var slots = List[List[Int]]()
    slots.append(List[Int]())
    slots.append(_slots(4, [0, 1, 2]))
    slots.append(List[Int]())
    slots.append(_slots(8, [0, 1, 2]))
    var names = List[String]()
    try:
        _ = device_kv_checkpoint_plan(kinds, appended, slots, 0)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = device_kv_checkpoint_plan(kinds, appended, slots, 5)
        names.append("none")
    except e:
        names.append(String(e))
    var drifted = List[Int]()
    drifted.append(3)
    drifted.append(4)
    drifted.append(3)
    drifted.append(3)
    try:
        _ = device_kv_checkpoint_plan(kinds, drifted, slots, 2)
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("gpu_kv_checkpoint_bad_bound") != -1,
        "bad bound refusal misnamed: " + names[0],
    )
    assert_true(
        names[1].find("gpu_kv_checkpoint_bound_exceeds_window") != -1,
        "window bound refusal misnamed: " + names[1],
    )
    assert_true(
        names[2].find("gpu_kv_checkpoint_layer_drift") != -1,
        "drift refusal misnamed: " + names[2],
    )


def test_restore_indices_span() raises:
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_windowed(8))
    var appended = List[Int]()
    appended.append(10)
    var slots = List[List[Int]]()
    slots.append(_slots(8, [8, 9, 2, 3, 4, 5, 6, 7]))
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 4)
    # Keep nothing: every guarded slot restores.
    var all = device_kv_checkpoint_restore_indices(plan, 10)
    assert_equal(len(all), 4)
    # Keep the whole block: nothing restores.
    var none = device_kv_checkpoint_restore_indices(plan, 14)
    assert_equal(len(none), 0)
    # Keep two: positions 12, 13 restore (entries 2, 3).
    var mid = device_kv_checkpoint_restore_indices(plan, 12)
    assert_equal(len(mid), 2)
    assert_equal(mid[0], 2)
    assert_equal(mid[1], 3)
    assert_equal(plan.snap_position[mid[0]], 12)


def test_restore_indices_refuse_out_of_range() raises:
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_windowed(8))
    var appended = List[Int]()
    appended.append(10)
    var slots = List[List[Int]]()
    slots.append(_slots(8, [8, 9, 2, 3, 4, 5, 6, 7]))
    var plan = device_kv_checkpoint_plan(kinds, appended, slots, 4)
    var names = List[String]()
    try:
        _ = device_kv_checkpoint_restore_indices(plan, 9)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = device_kv_checkpoint_restore_indices(plan, 15)
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("gpu_kv_rewind_out_of_range") != -1,
        "low rewind refusal misnamed: " + names[0],
    )
    assert_true(
        names[1].find("gpu_kv_rewind_out_of_range") != -1,
        "high rewind refusal misnamed: " + names[1],
    )


def test_plan_refuses_short_ring_map() raises:
    # Cycle-2 fix G176: a windowed layer whose ring map
    # holds fewer slots than the checkpoint span touches
    # refuses gpu_kv_checkpoint_layer_drift by name instead
    # of trapping on the slot index.
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_windowed(4))
    var appended = List[Int]()
    appended.append(4)
    var slots = List[List[Int]]()
    var ring = List[Int]()
    ring.append(0)
    ring.append(1)
    slots.append(ring^)
    var refused = String("")
    try:
        _ = device_kv_checkpoint_plan(kinds, appended, slots, 3)
    except e:
        refused = String(e)
    assert_true(
        refused.find("gpu_kv_checkpoint_layer_drift") != -1,
        "short ring map refuses as gpu_kv_checkpoint_layer_drift, got: "
        + refused,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
