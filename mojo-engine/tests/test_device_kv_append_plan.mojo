# test_device_kv_append_plan.mojo - cycle-1 fix L4: the
# batched device-KV append PLAN, proved on host.
#
# _kv_append_batch_device's batched arm used to validate
# and COMMIT each row host-side before any scatter launch
# was built, so a mid-plan refusal left phantom stored
# rows. The arm now plans the whole batch first through
# kv_append_batch_plan (pure over host-side layer state),
# issues the launches, and commits last. This file pins
# the plan: exact slots for the legal shapes (global,
# windowed across the ring wrap) and the named refusal
# for the first bad row - including the fault-injection
# case, a batch whose LAST row crosses capacity: the
# plan refuses whole, so the caller commits nothing.

from std.testing import TestSuite, assert_true, assert_equal

from gpu.device_kv import kv_append_batch_plan, kv_i32_checked
from kv.cache import LayerKind


def test_plan_global_slots() raises:
    var slots = kv_append_batch_plan(
        0, LayerKind.make_global(), 8, 3, 3, 3, 8, 8, 8
    )
    assert_equal(len(slots), 3)
    assert_equal(slots[0], 3)
    assert_equal(slots[1], 4)
    assert_equal(slots[2], 5)


def test_plan_windowed_slots_wrap() raises:
    var slots = kv_append_batch_plan(
        1, LayerKind.make_windowed(4), 4, 6, 6, 3, 8, 8, 8
    )
    assert_equal(len(slots), 3)
    assert_equal(slots[0], 2)
    assert_equal(slots[1], 3)
    assert_equal(slots[2], 0)


def test_plan_out_of_order_start_refuses() raises:
    var refused = String("")
    try:
        _ = kv_append_batch_plan(
            0, LayerKind.make_global(), 8, 3, 4, 2, 8, 8, 8
        )
    except e:
        refused = String(e)
    assert_true(refused.find("gpu_kv_out_of_order_position") != -1)


def test_plan_late_capacity_refusal_is_whole() raises:
    # Rows at positions 3 and 4 are legal; position 5
    # crosses the capacity of 5. The plan refuses by name
    # and returns nothing - the caller never reaches the
    # launch or commit steps, so no phantom rows exist.
    var refused = String("")
    try:
        _ = kv_append_batch_plan(
            0, LayerKind.make_global(), 5, 3, 3, 3, 8, 8, 8
        )
    except e:
        refused = String(e)
    assert_true(refused.find("gpu_kv_capacity_exceeded") != -1)


def test_plan_shape_refusal() raises:
    var refused = String("")
    try:
        _ = kv_append_batch_plan(
            0, LayerKind.make_global(), 8, 0, 0, 2, 7, 8, 8
        )
    except e:
        refused = String(e)
    assert_true(refused.find("gpu_kv_shape_mismatch") != -1)

def test_kv_i32_checked_bounds() raises:
    # Cycle-3 fix G039 (seat S1-11): the checked narrowing
    # helper passes the largest Int32 value, and refuses
    # 2^31 and negative sizes/offsets by name instead of
    # wrapping them into a silent no-op kernel launch.
    assert_equal(Int(kv_i32_checked(2147483647, "offset")), 2147483647)
    assert_equal(Int(kv_i32_checked(0, "offset")), 0)
    var refused = String("")
    try:
        _ = kv_i32_checked(2147483648, "offset")
    except e:
        refused = String(e)
    assert_true(refused.find("gpu_kv_size_overflow") != -1)
    var refused_neg = String("")
    try:
        _ = kv_i32_checked(-1, "offset")
    except e:
        refused_neg = String(e)
    assert_true(refused_neg.find("gpu_kv_size_overflow") != -1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
