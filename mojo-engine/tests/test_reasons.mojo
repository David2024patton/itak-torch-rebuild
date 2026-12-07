# test_reasons.mojo - the reason ledger's self-test
# (src/reasons/, Order 2 module 2, 2026-12-04).
#
# Covers the store (entries land in order with their
# fields intact, absent fields marked absent, the bound
# evicts oldest and counts its drops), the queries (by
# module, by kind, by governing switch), the switch-off
# no-op, the diag classifier and field extractor, and
# the seam proofs: real named refusals (a config load
# refusal and the prefix pool's zero-dimension refusal)
# and the dispatch table's real gate decisions land in
# the ledger through the seam's own paths.

from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

from config import EngineConfig, EnvView, parse_settings_text
from dispatch.table import ARCH_GFX1100, apply_dispatch, empty_table
from kv.prefix import PrefixPool
from reasons import (
    KIND_CAP,
    KIND_GATE,
    KIND_REFUSAL,
    KIND_SLOWDOWN,
    ReasonLedger,
    classify_diag,
    diag_fields,
    record_dispatch_decisions,
)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def test_entries_land_in_order_with_fields_intact() raises:
    var ledger = ReasonLedger(True, 10)
    ledger.record(
        "kv.prefix",
        KIND_REFUSAL,
        "prefix_pool_full: pool holds 4 blocks",
        "MOJO_ENGINE_PREFIX_MAX_BLOCKS",
        "4",
        "5",
    )
    ledger.record(
        "gpu.context", KIND_CAP, "runtime created cap=1024", "cap", "1024"
    )
    ledger.record("dispatch", KIND_GATE, "dispatch_miss: no row")
    assert_equal(len(ledger), 3)
    assert_equal(ledger.recorded_count, 3)
    assert_equal(ledger.dropped_count, 0)
    var first = ledger.entries[0].copy()
    assert_equal(first.seq, 1)
    assert_equal(first.module, String("kv.prefix"))
    assert_equal(first.kind, KIND_REFUSAL)
    assert_true(first.has_limit)
    assert_equal(first.limit_name, String("MOJO_ENGINE_PREFIX_MAX_BLOCKS"))
    assert_true(first.has_configured)
    assert_equal(first.configured, String("4"))
    assert_true(first.has_observed)
    assert_equal(first.observed, String("5"))
    assert_true(first.time_ns > 0)
    assert_equal(ledger.entries[1].seq, 2)
    assert_equal(ledger.entries[2].seq, 3)
    var line = first.plain_line()
    assert_true(line.find("seq=1") != -1)
    assert_true(line.find("kind=refusal") != -1)
    assert_true(line.find("limit=MOJO_ENGINE_PREFIX_MAX_BLOCKS") != -1)
    assert_true(line.find("configured=4") != -1)
    assert_true(line.find("observed=5") != -1)


def test_absent_fields_are_marked_absent_never_filled() raises:
    var ledger = ReasonLedger(True, 10)
    ledger.record("dispatch", KIND_GATE, "dispatch_miss: no row")
    var entry = ledger.entries[0].copy()
    assert_false(entry.has_limit)
    assert_false(entry.has_configured)
    assert_false(entry.has_observed)
    var line = entry.plain_line()
    assert_true(line.find("limit=absent") != -1)
    assert_true(line.find("configured=absent") != -1)
    assert_true(line.find("observed=absent") != -1)


def test_bound_evicts_oldest_and_the_drop_is_on_the_record() raises:
    var ledger = ReasonLedger(True, 3)
    for i in range(5):
        ledger.record("m", KIND_CAP, "cap " + String(i))
    assert_equal(len(ledger), 3)
    assert_equal(ledger.recorded_count, 5)
    assert_equal(ledger.dropped_count, 2)
    # The held entries are the newest three; the seq gap
    # (3, 4, 5 held; 1, 2 gone) is the eviction's shape.
    # Cycle-3 fix G154: eviction is a ring, so the raw
    # storage order is not run order; the dump iterates
    # from the ring head and stays in run order.
    var lines = ledger.dump_lines()
    assert_equal(len(lines), 4)
    assert_true(lines[0].find("entries=3") != -1)
    assert_true(lines[0].find("recorded=5") != -1)
    assert_true(lines[0].find("dropped=2") != -1)
    assert_true(lines[0].find("max_entries=3") != -1)
    assert_true(lines[1].find("seq=3") != -1)
    assert_true(lines[2].find("seq=4") != -1)
    assert_true(lines[3].find("seq=5") != -1)


def test_ledger_factory_refuses_nonpositive_bound() raises:
    # Cycle-3 fix G154 (S1-38): ReasonLedger.new refuses
    # max_entries <= 0 by name when enabled; a disabled
    # ledger accepts any bound (it records nothing).
    for bad in [0, -1]:
        var refused = False
        try:
            _ = ReasonLedger.new(True, bad)
        except e:
            refused = String(e).find("reason_ledger_bad_bound") != -1
        assert_true(refused, "non-positive bound must refuse by name")
    var off = ReasonLedger.new(False, 0)
    assert_equal(len(off), 0)


def test_ledger_ring_keeps_run_order_past_the_bound() raises:
    # Cycle-3 fix G154 (S1-38): bound 3, ten records:
    # the dump holds seq 8, 9, 10 in run order with
    # recorded=10 dropped=7.
    var ledger = ReasonLedger.new(True, 3)
    for i in range(10):
        ledger.record("m", KIND_CAP, "cap " + String(i))
    assert_equal(len(ledger), 3)
    assert_equal(ledger.recorded_count, 10)
    assert_equal(ledger.dropped_count, 7)
    var lines = ledger.dump_lines()
    assert_true(lines[1].find("seq=8") != -1)
    assert_true(lines[2].find("seq=9") != -1)
    assert_true(lines[3].find("seq=10") != -1)
    var by_module = ledger.entries_by_module("m")
    assert_equal(by_module[0].seq, 8)
    assert_equal(by_module[2].seq, 10)


def test_queries_filter_by_module_kind_and_switch() raises:
    var ledger = ReasonLedger(True, 10)
    ledger.record(
        "kv.prefix",
        KIND_REFUSAL,
        "prefix_pool_full: pool holds 4 blocks",
        "MOJO_ENGINE_PREFIX_MAX_BLOCKS",
        "4",
        "5",
    )
    ledger.record(
        "kv.prefix", KIND_CAP, "prefix cap reached", "cap", "16"
    )
    ledger.record("dispatch", KIND_GATE, "dispatch_miss: no row")
    ledger.record(
        "gpu.context", KIND_CAP, "runtime created cap=1024", "cap", "1024"
    )
    var by_module = ledger.entries_by_module("kv.prefix")
    assert_equal(len(by_module), 2)
    assert_equal(by_module[0].kind, KIND_REFUSAL)
    assert_equal(by_module[1].kind, KIND_CAP)
    var by_kind = ledger.entries_by_kind(KIND_CAP)
    assert_equal(len(by_kind), 2)
    assert_equal(by_kind[0].module, String("kv.prefix"))
    assert_equal(by_kind[1].module, String("gpu.context"))
    var by_switch = ledger.entries_by_switch(
        "MOJO_ENGINE_PREFIX_MAX_BLOCKS"
    )
    assert_equal(len(by_switch), 1)
    assert_equal(by_switch[0].kind, KIND_REFUSAL)
    var by_cap = ledger.entries_by_switch("cap")
    assert_equal(len(by_cap), 2)
    assert_equal(len(ledger.entries_by_module("serve")), 0)
    assert_equal(len(ledger.entries_by_kind(KIND_SLOWDOWN)), 0)


def test_switch_off_records_nothing() raises:
    var ledger = ReasonLedger(False, 10)
    ledger.record("kv.prefix", KIND_REFUSAL, "prefix_pool_full")
    ledger.record_refusal("config", "mojo_engine_config: bad value")
    var landed = ledger.record_diag(
        "kv.prefix", "prefix_isolation_refused route=cache_bf16"
    )
    assert_false(landed)
    assert_equal(len(ledger), 0)
    assert_equal(ledger.recorded_count, 0)
    assert_equal(ledger.dropped_count, 0)
    var lines = ledger.dump_lines()
    assert_equal(len(lines), 1)
    assert_true(lines[0].find("entries=0") != -1)


def test_classifier_matrix() raises:
    assert_equal(
        classify_diag(
            "kv.cache_bf16", "prefix_isolation_refused route=cache_bf16"
        ),
        KIND_REFUSAL,
    )
    assert_equal(
        classify_diag(
            "generate",
            "golden_first_match_empty_expected: refusing to certify",
        ),
        KIND_REFUSAL,
    )
    assert_equal(
        classify_diag("dispatch", "dispatch_miss: key has no row"),
        KIND_GATE,
    )
    # A refusal outranks the dispatch phase: the order
    # of the rule is part of the contract.
    assert_equal(
        classify_diag("dispatch", "dispatch route refused by name"),
        KIND_REFUSAL,
    )
    assert_equal(
        classify_diag("gpu.context", "runtime created cap=2323232 bytes"),
        KIND_CAP,
    )
    assert_equal(
        classify_diag("gpu.scratch", "scratch drop at park cap n=9"),
        KIND_CAP,
    )
    assert_equal(
        classify_diag(
            "gpu.device_kv", "kv append batched fallback per-row layer=3"
        ),
        KIND_SLOWDOWN,
    )
    assert_equal(classify_diag("model", "loaded 52 layers"), String(""))
    assert_equal(
        classify_diag("runner.generate", "prompt encoded"), String("")
    )


def test_classifier_case_and_precedence() raises:
    # Cycle-3 critic fix G067 (S1-39 + R44-1): the
    # classifier lowercase-normalizes before its
    # content tests, and the content tests run ahead
    # of the dispatch phase fallback.
    assert_equal(
        classify_diag("dispatch", "Refused at cap=3 fallback taken"),
        KIND_REFUSAL,
    )
    assert_equal(
        classify_diag("dispatch", "REFUSAL: route closed"),
        KIND_REFUSAL,
    )
    assert_equal(
        classify_diag("dispatch", "cap=1024 reached"),
        KIND_CAP,
    )
    assert_equal(
        classify_diag("dispatch", "fell back to per-row"),
        KIND_SLOWDOWN,
    )
    assert_equal(
        classify_diag("dispatch", "dispatch_miss: key has no row"),
        KIND_GATE,
    )
    assert_equal(
        classify_diag("Dispatch", "route resolved, alarm raised"),
        KIND_GATE,
    )


def test_diag_fields_extraction() raises:
    var capped = diag_fields("runtime created cap=4096 observed=8192")
    assert_true(capped.has_limit)
    assert_equal(capped.limit_name, String("cap"))
    assert_true(capped.has_configured)
    assert_equal(capped.configured, String("4096"))
    assert_true(capped.has_observed)
    assert_equal(capped.observed, String("8192"))
    var switched = diag_fields(
        "pool full at MOJO_ENGINE_PREFIX_MAX_BLOCKS=4096 blocks"
    )
    assert_true(switched.has_limit)
    assert_equal(
        switched.limit_name, String("MOJO_ENGINE_PREFIX_MAX_BLOCKS")
    )
    assert_equal(switched.configured, String("4096"))
    assert_false(switched.has_observed)
    var plain = diag_fields("loaded 52 layers")
    assert_false(plain.has_limit)
    assert_false(plain.has_configured)
    assert_false(plain.has_observed)


def test_record_diag_tap_lands_verdict_lines_only() raises:
    var ledger = ReasonLedger(True, 10)
    var landed = ledger.record_diag(
        "kv.cache_bf16", "prefix_isolation_refused route=cache_bf16"
    )
    assert_true(landed)
    assert_equal(len(ledger), 1)
    var entry = ledger.entries[0].copy()
    assert_equal(entry.module, String("kv.cache_bf16"))
    assert_equal(entry.kind, KIND_REFUSAL)
    assert_equal(
        entry.reason,
        String("prefix_isolation_refused route=cache_bf16"),
    )
    var plain_landed = ledger.record_diag("model", "loaded 52 layers")
    assert_false(plain_landed)
    assert_equal(len(ledger), 1)


def test_planted_config_refusal_lands_through_the_seam() raises:
    # A real refusal from the real config loader: the
    # ledger's own bound at 0 refuses the whole load by
    # name. The mains' catches record exactly this way
    # (record_refusal with the error text), and the
    # entry must carry the module and the reason.
    var refused = String("")
    try:
        var view = _view_from(
            "[reasons]\nREASON_LEDGER_MAX_ENTRIES = 0\n"
        )
        _ = EngineConfig.load_from(view)
    except e:
        refused = String(e)
    assert_true(refused != String(""))
    assert_true(
        refused.find("MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES") != -1
    )
    var ledger = ReasonLedger(True, 10)
    ledger.record_refusal("config", refused)
    assert_equal(len(ledger), 1)
    var entry = ledger.entries[0].copy()
    assert_equal(entry.module, String("config"))
    assert_equal(entry.kind, KIND_REFUSAL)
    assert_true(
        entry.reason.find("MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES") != -1
    )


def test_planted_prefix_refusal_lands_through_the_seam() raises:
    # A second real named refusal, from the prefix
    # module: a zero dimension refuses the pool build.
    var refused = String("")
    try:
        _ = PrefixPool.new(0, 8, 16, 4)
    except e:
        refused = String(e)
    assert_true(refused.startswith("prefix_zero_dimension"))
    var ledger = ReasonLedger(True, 10)
    ledger.record_refusal("kv.prefix", refused)
    assert_equal(len(ledger), 1)
    assert_equal(ledger.entries[0].module, String("kv.prefix"))
    assert_true(
        ledger.entries[0].reason.find("prefix_zero_dimension") != -1
    )


def test_dispatch_gate_decisions_land_through_the_seam() raises:
    # The real dispatch table on an empty table: every
    # decision is a loud miss carrying an alarm, the
    # exact EffectiveFlags the generate runner records
    # at its choke point.
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
    )
    assert_true(len(eff.decisions) > 0)
    var ledger = ReasonLedger(True, 64)
    var recorded = record_dispatch_decisions(ledger, eff)
    assert_equal(recorded, len(eff.decisions))
    assert_equal(len(ledger), len(eff.decisions))
    var gates = ledger.entries_by_kind(KIND_GATE)
    assert_equal(len(gates), len(eff.decisions))
    for i in range(len(gates)):
        assert_equal(gates[i].module, String("dispatch"))
        assert_true(gates[i].reason.startswith("dispatch_miss:"))
    # And with the switch off the same call records
    # nothing.
    var off = ReasonLedger(False, 64)
    assert_equal(record_dispatch_decisions(off, eff), 0)
    assert_equal(len(off), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
