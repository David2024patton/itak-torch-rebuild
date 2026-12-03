# test_gpu_model_route_vm.mojo - the model construction
# route switch's pure surface, proved on host (Pathways
# Stage 1, card stage, item 11, 2026-12-02; Stage 2
# extended it to the third store, 2026-12-02).
#
# GpuGlimmerModel itself is device code (its module
# cannot codegen for this host, the standing reason
# only server_proof_* files import it), so what runs
# here is everything host-side that can be wrong before
# a launch:
#   - the construction switch's validation table
#     (gpu.kv_store.cache_store_route_refusal, the exact
#     function __init__ raises before any device work):
#     the built routes pass, the named-but-unbuilt
#     slots refuse path_route_unbuilt, anything else
#     refuses paths_bad_cache_dtype;
#   - the three stores' unbuilt placeholders (the
#     model's unused-route slots): empty() builds no
#     layers on any store, and a built geometry's layer
#     count and priced bytes come from the one
#     definition;
#   - the load plan's repriced budget behavior: a
#     budget a 16-bit plan fits refuses the f32 plan by
#     name (load_plan_over_budget), the plan-level form
#     of construction's own reservation refusal (the
#     runtime reservation itself refuses
#     gpu_budget_exceeded, proved in test_gpu_plumbing).
#
# The device-side proof that construction builds the
# named store and the layer machinery reads it is the
# card stages' legs, filed in bench/mojo-engine-paths-
# bf16a-2026-12-02.md (BF16) and bench/mojo-engine-
# paths-f16-2026-12-02.md (FP16, owed).

from std.testing import TestSuite, assert_equal, assert_true

from gpu.device_kv import DeviceKvCache, kv_total_bytes
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from gpu.kv_store import cache_store_route_refusal
from kv.cache_fp8 import kv_fp8_scale_bytes, kv_fp8_total_bytes
from gpu.load_plan import LoadPlan, plan_load
from kv.cache import glimmer_layer_pattern

comptime TINY_CONTEXT = 128
comptime HUGE_BUDGET = 1 << 40
# A stand-in weights figure for the plan tests (the
# plan prices weights as an input; the route behavior
# under test is the KV line and the budget refusal).
comptime PLAN_WEIGHTS_BYTES = 17_000_000_000
comptime PLAN_SCRATCH_BYTES = 268_435_456


def test_route_validation_table() raises:
    assert_equal(cache_store_route_refusal("f32"), String(""))
    assert_equal(cache_store_route_refusal("bf16"), String(""))
    # Stage 2: f16 is a built route now (cache_f16).
    assert_equal(cache_store_route_refusal("f16"), String(""))
    # Stage 3: fp8 is a built route now (cache_fp8).
    assert_equal(cache_store_route_refusal("fp8"), String(""))
    for dtype in ["i8", "fp4"]:
        var msg = cache_store_route_refusal(dtype)
        assert_true(
            msg.find("path_route_unbuilt") == 0,
            "unbuilt route must refuse path_route_unbuilt, got: " + msg,
        )
    for dtype in ["fp32", "", "bf16x"]:
        var msg = cache_store_route_refusal(dtype)
        assert_true(
            msg.find("paths_bad_cache_dtype") == 0,
            "unknown route must refuse paths_bad_cache_dtype, got: " + msg,
        )


def test_store_placeholders_and_pricing() raises:
    # The unused-route slot: empty() on both stores.
    var f32_empty = DeviceKvCache.empty(2, 128, TINY_CONTEXT)
    assert_equal(f32_empty.layer_count(), 0)
    assert_equal(f32_empty.total_bytes, 0)
    assert_equal(f32_empty.cache_dtype(), String("f32"))
    var bf16_empty = DeviceKvCacheBf16.empty(2, 128, TINY_CONTEXT)
    assert_equal(bf16_empty.layer_count(), 0)
    assert_equal(bf16_empty.total_bytes, 0)
    assert_equal(bf16_empty.cache_dtype(), String("bf16"))
    var f16_empty = DeviceKvCacheF16.empty(2, 128, TINY_CONTEXT)
    assert_equal(f16_empty.layer_count(), 0)
    assert_equal(f16_empty.total_bytes, 0)
    assert_equal(f16_empty.cache_dtype(), String("f16"))
    var fp8_empty = DeviceKvCacheFp8.empty(2, 128, TINY_CONTEXT)
    assert_equal(fp8_empty.layer_count(), 0)
    assert_equal(fp8_empty.total_bytes, 0)
    assert_equal(fp8_empty.cache_dtype(), String("fp8"))
    # The priced bytes at Glimmer geometry come from the
    # one bytes-per-element definition, halved.
    var pattern = glimmer_layer_pattern()
    var f32_total = kv_total_bytes(pattern, 2, 128, TINY_CONTEXT, "f32")
    var bf16_total = kv_total_bytes(pattern, 2, 128, TINY_CONTEXT, "bf16")
    assert_true(f32_total > 0)
    assert_equal(bf16_total * 2, f32_total)
    # Stage 2: the FP16 total is the BF16 total exactly
    # (same 2-byte definition; the formats differ in
    # rounding, never in price).
    var f16_total = kv_total_bytes(pattern, 2, 128, TINY_CONTEXT, "f16")
    assert_equal(f16_total, bf16_total)
    # The FP8 store's price: elements at a quarter of
    # f32 through the same definition, PLUS the scale
    # side data, counted honestly.
    var fp8_elements = kv_total_bytes(
        pattern, 2, 128, TINY_CONTEXT, "fp8"
    )
    assert_equal(fp8_elements * 4, f32_total)
    var fp8_scales = kv_fp8_scale_bytes(pattern, 2, 128, TINY_CONTEXT)
    assert_true(fp8_scales > 0)
    assert_equal(
        kv_fp8_total_bytes(pattern, 2, 128, TINY_CONTEXT),
        fp8_elements + fp8_scales,
    )


def _plan(budget: Int, dtype: String) raises -> LoadPlan:
    return plan_load(
        PLAN_WEIGHTS_BYTES,
        glimmer_layer_pattern(),
        2,
        128,
        TINY_CONTEXT,
        TINY_CONTEXT,
        0,
        0,
        0,
        0,
        0,
        PLAN_SCRATCH_BYTES,
        budget,
        dtype,
    )


def test_bf16_plan_fits_where_f32_plan_refuses() raises:
    var f32_plan = _plan(HUGE_BUDGET, "f32")
    var bf16_plan = _plan(HUGE_BUDGET, "bf16")
    assert_equal(bf16_plan.kv_bytes * 2, f32_plan.kv_bytes)
    assert_equal(bf16_plan.weights_bytes, f32_plan.weights_bytes)
    # A budget that exactly fits the BF16 plan's total:
    # the BF16 plan stands, the f32 plan refuses by name
    # (no context yielding: min == requested).
    var exact = bf16_plan.total_bytes
    var fit = _plan(exact, "bf16")
    assert_equal(fit.context_len, TINY_CONTEXT)
    var refused = String("")
    try:
        _ = _plan(exact, "f32")
        refused = "none"
    except e:
        refused = String(e)
    assert_true(
        refused.find("load_plan_over_budget") >= 0,
        "f32 plan at the bf16 budget must refuse"
        " load_plan_over_budget, got: "
        + refused,
    )


def test_f16_plan_prices_like_bf16() raises:
    # Stage 2: the load plan at f16 carries the same KV
    # line as the plan at bf16 (and half the f32 plan's),
    # so the repriced budget behavior is the BF16
    # route's, unchanged.
    var f32_plan = _plan(HUGE_BUDGET, "f32")
    var f16_plan = _plan(HUGE_BUDGET, "f16")
    var bf16_plan = _plan(HUGE_BUDGET, "bf16")
    assert_equal(f16_plan.kv_bytes, bf16_plan.kv_bytes)
    assert_equal(f16_plan.kv_bytes * 2, f32_plan.kv_bytes)
    assert_equal(f16_plan.total_bytes, bf16_plan.total_bytes)


def test_fp8_plan_prices_elements_plus_scales() raises:
    # Pathways Stage 3: an fp8 plan's KV line is the
    # store's honest reservation (elements + scales),
    # and the scale figure is named on the plan itself.
    var pattern = glimmer_layer_pattern()
    var plan = _plan(HUGE_BUDGET, "fp8")
    assert_equal(
        plan.kv_bytes, kv_fp8_total_bytes(pattern, 2, 128, TINY_CONTEXT)
    )
    assert_equal(
        plan.kv_scale_bytes,
        kv_fp8_scale_bytes(pattern, 2, 128, TINY_CONTEXT),
    )
    assert_true(plan.kv_scale_bytes > 0)
    assert_true(
        plan.summary().find("kv_scale=") != -1,
        "summary must name the scale figure",
    )
    var f32_plan = _plan(HUGE_BUDGET, "f32")
    assert_equal(f32_plan.kv_scale_bytes, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
