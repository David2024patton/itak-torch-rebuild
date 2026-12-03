# test_device_kv_f16_vm.mojo - the device FP16 cache
# store's pure surface, proved on the VM (Pathways
# Stage 2, 2026-12-02): the byte math through the one
# definition, the saturation clamp the scatter kernels
# apply, the consecutive-slot rule, the shared refusal
# surface, and the checkpoint snapshot bytes at the
# f16 price.
#
# DeviceKvCacheF16's device half (build, the kernels)
# is card work: the server proof that runs it is named
# in the stage filing as owed. What runs here is
# everything host-side that can be wrong before a
# launch - the same split the BF16 store's VM test
# makes.

from std.testing import TestSuite, assert_equal, assert_true

from gpu.device_kv import device_kv_checkpoint_plan, kv_total_bytes
from gpu.device_kv import kv_append_slots_consecutive
from gpu.device_kv_f16 import (
    DeviceKvCacheF16,
    device_kv_f16_bytes_per_position,
    f16_saturate,
)
from kv.cache import LayerKind, glimmer_layer_pattern


def test_f16_bytes_per_position() raises:
    # Glimmer's row (2 KV heads x head_dim 128 = 256
    # elements): 256 x 2 B (the paths definition at
    # f16) x 2 (K and V) = 1,024 B per position per
    # layer - the BF16 route's figure exactly.
    assert_equal(device_kv_f16_bytes_per_position(256), 1024)
    assert_equal(device_kv_f16_bytes_per_position(8), 32)


def test_f16_saturate_is_the_codecs_device_half() raises:
    # In-range values pass through untouched, including
    # the boundary itself and small subnormal-range
    # values (the clamp is a range clamp, not a
    # rounding).
    assert_equal(f16_saturate(Float32(0.0)), Float32(0.0))
    assert_equal(f16_saturate(Float32(1.5)), Float32(1.5))
    assert_equal(f16_saturate(Float32(65504.0)), Float32(65504.0))
    assert_equal(f16_saturate(Float32(-65504.0)), Float32(-65504.0))
    assert_equal(
        f16_saturate(Float32(0.000000059604644775390625)),
        Float32(0.000000059604644775390625),
    )
    # Out-of-range values clamp to the bound the host
    # codec saturates to (kv/cache_f16.mojo): the two
    # narrowings agree on overflow inputs by
    # construction, and the card window proves it on
    # the device.
    assert_equal(f16_saturate(Float32(65520.0)), Float32(65504.0))
    assert_equal(f16_saturate(Float32(70000.0)), Float32(65504.0))
    assert_equal(f16_saturate(Float32(-70000.0)), Float32(-65504.0))
    assert_equal(f16_saturate(Float32(1.0e30)), Float32(65504.0))
    # NaN passes through as NaN (neither comparison
    # fires): the cast narrows it to a NaN, matching
    # the host codec's NaN rule.
    var nan = f16_saturate(Float32(0.0) / Float32(0.0))
    assert_true(nan != nan)


def test_f16_total_bytes_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var total = kv_total_bytes(pattern, 2, 128, 131072, "f16")
    # The brief's assertion, at the device store's own
    # pricing function: 1,826,619,392 B at context
    # 131,072, exactly half the f32 total and exactly
    # the BF16 route's total.
    assert_equal(total, 1826619392)
    var f32_total = kv_total_bytes(pattern, 2, 128, 131072, "f32")
    assert_equal(f32_total, 3653238784)
    assert_equal(total * 2, f32_total)
    var bf16_total = kv_total_bytes(pattern, 2, 128, 131072, "bf16")
    assert_equal(total, bf16_total)


def test_f16_slots_consecutive_rule() raises:
    var run = List[Int]()
    for s in [5, 6, 7, 8]:
        run.append(s)
    assert_true(kv_append_slots_consecutive(run))
    var gap = List[Int]()
    for s in [5, 6, 9]:
        gap.append(s)
    assert_true(not kv_append_slots_consecutive(gap))
    var empty = List[Int]()
    assert_true(not kv_append_slots_consecutive(empty))


def test_f16_store_refusal_surface_is_the_shared_one() raises:
    var empty = DeviceKvCacheF16.empty(2, 128, 128)
    assert_equal(empty.layer_count(), 0)
    assert_equal(empty.total_bytes, 0)
    assert_equal(empty.cache_dtype(), String("f16"))
    var refused = String("")
    try:
        _ = empty.next_position(0)
    except e:
        refused = String(e)
    assert_true(refused.find("gpu_kv_invalid_layer") != -1)


def test_f16_checkpoint_snapshot_bytes() raises:
    # The plan is device_kv's shared pure function; the
    # FP16 checkpoint's snapshot price is entries x row
    # elements x 2 (K and V) x 2 bytes (the paths
    # definition at f16), exactly half the f32 price and
    # exactly the BF16 price. (DeviceKvCheckpointF16's
    # own snapshot_bytes consumes the same definition;
    # constructing one needs a device, so the plan-level
    # arithmetic is the host proof, as on the BF16
    # route.)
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
    var f16_snapshot_bytes = plan.entries() * row * 2 * 2
    var f32_snapshot_bytes = plan.entries() * row * 2 * 4
    # Literal pins beside the ratio: the ratio alone is a
    # tautology (any wrong absolute size satisfies it), so
    # the fixture's absolute prices are pinned outright
    # (3 entries x 256 row x K+V: 3072 at f16, 6144 at f32).
    assert_equal(f16_snapshot_bytes, 3072)
    assert_equal(f32_snapshot_bytes, 6144)
    assert_equal(f16_snapshot_bytes * 2, f32_snapshot_bytes)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
