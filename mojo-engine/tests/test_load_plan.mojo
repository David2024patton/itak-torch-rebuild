# test_load_plan.mojo - the priced load plan and the
# session ledger (Wave H2).
#
# All pure: the plan prices from the same functions the
# builders reserve with (kv_total_bytes for KV), so the
# hand arithmetic below is checked against those functions
# first, then the yield order, the refusal arithmetic, and
# the ledger's session accounting are asserted on top.
#
# Hand geometry for the small pattern: 2 layers (one
# global, one windowed at 2048), kv_heads 4, head_dim 128.
# One position of one layer costs 4 * 128 * 4 B * 2 (K and
# V) = 4,096 B. The global layer prices at the context;
# the windowed layer prices at min(window, context)
# positions (cycle-1 fix L93: a context shorter than the
# window never pays for positions it cannot hold), so KV
# at context C is (C + min(2048, C)) * 4,096 B:
#   C = 8192 -> 41,943,040    C = 4096 -> 25,165,824
#   C = 2048 -> 16,777,216    C = 1024 -> 8,388,608

from std.testing import TestSuite, assert_true, assert_equal

from gpu.device_kv import kv_total_bytes
from gpu.load_plan import LoadLedger, LoadPlan, emit_plan, plan_load
from kv.cache import LayerKind, glimmer_layer_pattern, kv_size_accounting
from kv.cache_fp8 import kv_fp8_scale_bytes


def _refuses(name: String, err: String) -> Bool:
    return err.find(name) != -1


def _small_pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(2048))
    return pattern^


def test_kv_pricing_matches_hand_arithmetic() raises:
    var pattern = _small_pattern()
    assert_equal(kv_total_bytes(pattern, 4, 128, 8192), 41943040)
    assert_equal(kv_total_bytes(pattern, 4, 128, 4096), 25165824)
    assert_equal(kv_total_bytes(pattern, 4, 128, 2048), 16777216)
    # Context 1024: the windowed layer charges its
    # full window (2048 positions), not the cycle-1
    # L93 cap: the device stores allocate the full
    # window even when it exceeds the context, and
    # cycle-3 fix G014 (part (b)) makes the accounting
    # charge what is allocated - 3072 positions *
    # 4096 B.
    assert_equal(kv_total_bytes(pattern, 4, 128, 1024), 12582912)


def test_fp8_plan_prices_elements_plus_scales() raises:
    # Pathways Stage 3: on the cache_fp8 route the KV
    # line is the builder's honest reservation. Hand
    # arithmetic at the small pattern (context 8192):
    # positions 8192 + 2048 = 10,240; elements at
    # 4 * 128 * 1 B * 2 = 1,024 B per position =
    # 10,485,760; scales at 4 heads * 4 B * 2 = 32 B
    # per position = 327,680; KV total 10,813,440.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        0,
        0,
        0,
        0,
        0,
        500000,
        100000000,
        String("fp8"),
    )
    assert_equal(plan.kv_bytes, 10813440)
    assert_equal(plan.kv_scale_bytes, 327680)
    assert_equal(plan.total_bytes, 12313440)
    assert_true(
        plan.summary().find("kv_scale=327680") != -1,
        "summary must name the scale figure",
    )
    # The same plan on the f32 route carries no scale
    # side data.
    var f32_plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        0,
        0,
        0,
        0,
        0,
        500000,
        100000000,
    )
    assert_equal(f32_plan.kv_scale_bytes, 0)
    assert_equal(f32_plan.kv_bytes, 41943040)


def test_fp8_plan_context_yield_reprices_scales() raises:
    # Budget 8,000,000 against weights 1,000,000 +
    # scratch 500,000 leaves 6,500,000 for KV at 1,056 B
    # per position (1,024 elements + 32 scales): the
    # largest fitting context is 4107 (6,155 positions x
    # 1,056 = 6,499,680; 4108 would price 6,500,736).
    # The yield must reprice the scales at the yielded
    # context, not carry the requested figure.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        0,
        0,
        0,
        0,
        0,
        500000,
        8000000,
        String("fp8"),
    )
    assert_equal(plan.context_len, 4107)
    assert_equal(plan.kv_bytes, 6499680)
    assert_equal(plan.kv_scale_bytes, 196960)
    assert_true(
        plan.summary().find("yields=context") != -1,
        "summary must name the context yield",
    )


def test_exact_fit_no_yields() raises:
    # weights 1,000,000 + kv 41,943,040 + scratch 500,000
    # = 43,443,040, charged against exactly that budget.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        0,
        0,
        0,
        0,
        0,
        500000,
        43443040,
    )
    assert_equal(plan.total_bytes, 43443040)
    assert_equal(plan.headroom(), 0)
    assert_equal(plan.context_len, 8192)
    assert_equal(plan.yields, "none")


def test_comfortable_fit_is_identity() raises:
    # When everything fits, the plan's effective figures ARE
    # the requested figures: building from the plan builds
    # exactly what would have been built without it.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        2000000,
        100000,
        1000,
        10000,
        100,
        500000,
        100000000,
    )
    assert_equal(plan.weights_bytes, 1000000)
    assert_equal(plan.kv_bytes, 41943040)
    assert_equal(plan.prefix_pool_bytes, 2000000)
    assert_equal(plan.draft_bytes, 10100000)
    assert_equal(plan.context_len, 8192)
    assert_equal(plan.draft_cache_capacity, 10000)
    assert_equal(plan.total_bytes, 55543040)
    assert_equal(plan.yields, "none")
    assert_true(
        plan.summary().find("yields=none") != -1,
        "summary must name the yields",
    )


def test_real_glimmer_shape_fits_default_budget() raises:
    # The filed production figures: KV 3,653,238,784 B at
    # context 131,072 over the 52-layer Glimmer pattern
    # (kv_heads 2, head_dim 128), weights 16,743,567,360 B
    # on device, the 512 MiB scratch envelope, against the
    # default budget cap 24,696,061,952 B.
    var pattern = glimmer_layer_pattern()
    assert_equal(kv_total_bytes(pattern, 2, 128, 131072), 3653238784)
    var plan = plan_load(
        16743567360,
        pattern,
        2,
        128,
        131072,
        4096,
        0,
        0,
        0,
        0,
        0,
        536870912,
        24696061952,
    )
    assert_equal(plan.total_bytes, 20933677056)
    assert_equal(plan.headroom(), 3762384896)
    assert_equal(plan.yields, "none")


def test_yield_prefix_pool_first() raises:
    # Over budget by 1,500,000 with a 2,000,000 prefix pool:
    # the pool yields, the context is untouched.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        2000000,
        0,
        0,
        0,
        0,
        0,
        43443040,
    )
    assert_equal(plan.prefix_pool_bytes, 0)
    assert_equal(plan.requested_prefix_pool_bytes, 2000000)
    assert_equal(plan.context_len, 8192)
    assert_equal(plan.total_bytes, 42943040)
    assert_equal(plan.yields, "prefix_pool")


def test_yield_context_shrinks_and_is_maximal() raises:
    # Budget admits exactly the KV at context 4096: the
    # plan lands on 4096, not one position less (4097 would
    # price 4,096 B over).
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        0,
        0,
        0,
        0,
        0,
        0,
        26165824,
    )
    assert_equal(plan.context_len, 4096)
    assert_equal(plan.kv_bytes, 25165824)
    assert_equal(plan.total_bytes, 26165824)
    assert_equal(plan.yields, "context")


def test_yield_prefix_then_context_both_named() raises:
    # The prefix pool alone cannot cover the overage, so
    # both yields apply and both are named, in order.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        1000000,
        0,
        0,
        0,
        0,
        0,
        26165824,
    )
    assert_equal(plan.prefix_pool_bytes, 0)
    assert_equal(plan.context_len, 4096)
    assert_equal(plan.yields, "prefix_pool,context")


def test_yield_draft_cache_after_context_floor() raises:
    # The context floor equals the request (the context
    # cannot move), so the draft cache yields: over by
    # 3,000,000 at 1,000 B per position is exactly 3,000
    # positions, 10,000 -> 7,000.
    var plan = plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        8192,
        0,
        100000,
        1000,
        10000,
        100,
        0,
        50043040,
    )
    assert_equal(plan.context_len, 8192)
    assert_equal(plan.draft_cache_capacity, 7000)
    assert_equal(plan.draft_bytes, 7100000)
    assert_equal(plan.total_bytes, 50043040)
    assert_equal(plan.yields, "draft_cache")


def test_refusal_carries_priced_numbers() raises:
    # Weights alone exceed the budget: no yield can move
    # that, and the refusal carries the priced figures.
    var saw = False
    try:
        _ = plan_load(
            100000000,
            _small_pattern(),
            4,
            128,
            8192,
            8192,
            0,
            0,
            0,
            0,
            0,
            0,
            50000000,
        )
        assert_true(False, "over-budget weights must refuse")
    except e:
        var msg = String(e)
        assert_true(
            _refuses("load_plan_over_budget", msg),
            "refusal must name load_plan_over_budget",
        )
        assert_true(
            msg.find("100000000") != -1,
            "refusal must carry the weights figure",
        )
        assert_true(
            msg.find("50000000") != -1,
            "refusal must carry the budget figure",
        )
        saw = True
    assert_true(saw, "the refusal must have fired")


def test_refusal_after_all_yields_at_floors() raises:
    # Every pool at its floor still does not fit:
    # 40,000,000 weights + 25,165,824 KV at the 4096 floor
    # + 5,100,000 draft at its 5,000-position floor
    # = 70,265,824 against 50,000,000. The refusal names
    # all three yields.
    var saw = False
    try:
        _ = plan_load(
            40000000,
            _small_pattern(),
            4,
            128,
            8192,
            4096,
            500,
            100000,
            1000,
            10000,
            5000,
            0,
            50000000,
        )
        assert_true(False, "floors that do not fit must refuse")
    except e:
        var msg = String(e)
        assert_true(
            _refuses("load_plan_over_budget", msg),
            "refusal must name load_plan_over_budget",
        )
        assert_true(
            msg.find("prefix_pool") != -1
            and msg.find("context") != -1
            and msg.find("draft_cache") != -1,
            "refusal must name every yield it drove to its floor",
        )
        assert_true(
            msg.find("70265824") != -1,
            "refusal must carry the fully yielded total",
        )
        saw = True
    assert_true(saw, "the refusal must have fired")


def test_bad_inputs_refuse_by_name() raises:
    var saw = 0
    try:
        _ = plan_load(
            -1, _small_pattern(), 4, 128, 8192, 1024, 0, 0, 0, 0, 0, 0, 1000
        )
        assert_true(False, "negative weights must refuse")
    except e:
        assert_true(
            _refuses("load_plan_bad_input", String(e)),
            "negative weights must name load_plan_bad_input",
        )
        saw += 1
    try:
        _ = plan_load(
            0, _small_pattern(), 4, 128, 8192, 16384, 0, 0, 0, 0, 0, 0, 1000
        )
        assert_true(False, "a floor above the request must refuse")
    except e:
        assert_true(
            _refuses("load_plan_bad_input", String(e)),
            "floor above request must name load_plan_bad_input",
        )
        saw += 1
    try:
        _ = plan_load(
            0, _small_pattern(), 4, 128, 8192, 1024, 0, 0, 0, 0, 0, 0, 0
        )
        assert_true(False, "a zero budget must refuse")
    except e:
        assert_true(
            _refuses("load_plan_bad_input", String(e)),
            "zero budget must name load_plan_bad_input",
        )
        saw += 1
    try:
        _ = plan_load(
            0, _small_pattern(), 4, 128, 8192, 1024, 0, 0, 1000, 100, 0, 0, 1000
        )
        assert_true(False, "a draft cache with no draft must refuse")
    except e:
        assert_true(
            _refuses("load_plan_bad_input", String(e)),
            "phantom draft must name load_plan_bad_input",
        )
        saw += 1
    assert_equal(saw, 4)


def _ledger_plan() raises -> LoadPlan:
    """One fixed plan of total 55,543,040 for ledger tests
    (the comfortable-fit figures above)."""
    return plan_load(
        1000000,
        _small_pattern(),
        4,
        128,
        8192,
        1024,
        2000000,
        100000,
        1000,
        10000,
        100,
        500000,
        100000000,
    )


def test_ledger_cycles_return_to_zero() raises:
    # The sequential-builds shape: charge, release, repeat.
    # The committed total returns to zero every cycle and
    # the peak is one plan, never a creeping sum.
    var ledger = LoadLedger.new(100000000)
    var plan = _ledger_plan()
    for _ in range(5):
        ledger.charge(plan)
        assert_equal(ledger.committed_bytes, 55543040)
        assert_equal(ledger.live_plans, 1)
        ledger.release(plan)
        assert_equal(ledger.committed_bytes, 0)
        assert_equal(ledger.live_plans, 0)
    assert_equal(ledger.peak_bytes, 55543040)
    assert_equal(ledger.headroom(), 100000000)


def test_ledger_two_live_plans_refuse_then_fit() raises:
    # The 2026-11-29 harness shape: a second model planned
    # while the first is still resident. Each plan fits the
    # budget alone; together they do not, and the ledger
    # refuses the second charge BY NAME before any
    # allocation, carrying the figures. Releasing the first
    # makes the second charge fit.
    var ledger = LoadLedger.new(100000000)
    var plan = _ledger_plan()
    ledger.charge(plan)
    var saw = False
    try:
        ledger.charge(plan)
        assert_true(False, "two live plans over budget must refuse")
    except e:
        var msg = String(e)
        assert_true(
            _refuses("load_plan_ledger_over_budget", msg),
            "refusal must name load_plan_ledger_over_budget",
        )
        assert_true(
            msg.find("55543040") != -1,
            "refusal must carry the committed figure",
        )
        saw = True
    assert_true(saw, "the refusal must have fired")
    assert_equal(ledger.committed_bytes, 55543040)
    ledger.release(plan)
    ledger.charge(plan)
    assert_equal(ledger.committed_bytes, 55543040)
    assert_equal(ledger.live_plans, 1)


def test_ledger_peak_tracks_simultaneous_plans() raises:
    var ledger = LoadLedger.new(200000000)
    var plan = _ledger_plan()
    ledger.charge(plan)
    ledger.charge(plan)
    assert_equal(ledger.committed_bytes, 111086080)
    assert_equal(ledger.peak_bytes, 111086080)
    assert_equal(ledger.live_plans, 2)
    ledger.release(plan)
    assert_equal(ledger.peak_bytes, 111086080)


def test_ledger_bad_release_refuses() raises:
    var ledger = LoadLedger.new(100000000)
    var plan = _ledger_plan()
    var saw = 0
    try:
        ledger.release(plan)
        assert_true(False, "releasing an empty ledger must refuse")
    except e:
        assert_true(
            _refuses("load_plan_ledger_bad_release", String(e)),
            "empty release must name load_plan_ledger_bad_release",
        )
        saw += 1
    ledger.charge(plan)
    ledger.release(plan)
    try:
        ledger.release(plan)
        assert_true(False, "a double release must refuse")
    except e:
        assert_true(
            _refuses("load_plan_ledger_bad_release", String(e)),
            "double release must name load_plan_ledger_bad_release",
        )
        saw += 1
    assert_equal(saw, 2)
    assert_equal(ledger.committed_bytes, 0)


def test_emit_plan_seam_contract() raises:
    # The suite runs this file with the debug seam off, so
    # emit_plan returns "" and prints nothing, exactly
    # diag.log_debug's contract; the summary line itself is
    # the operator-facing text and is asserted directly.
    var plan = _ledger_plan()
    assert_equal(emit_plan(plan), "")
    var line = plan.summary()
    assert_true(line.find("weights=1000000") != -1, "summary names weights")
    assert_true(line.find("kv=41943040") != -1, "summary names kv")
    assert_true(line.find("total=55543040") != -1, "summary names total")
    assert_true(line.find("budget=100000000") != -1, "summary names budget")


def test_accounting_charges_full_window_over_context() raises:
    # Cycle-3 fix G014 (part (b)): when the window
    # exceeds the context, the host accounting charges
    # the full window - what the device stores
    # allocate - not the cycle-1 L93 capped count.
    var pattern = _small_pattern()
    var acct = kv_size_accounting(pattern, 4, 128, 1024)
    assert_equal(acct.windowed_bytes, 2048 * 4096)
    assert_equal(acct.total_bytes, 12582912)
    assert_equal(kv_fp8_scale_bytes(pattern, 4, 128, 1024), 3072 * 32)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
