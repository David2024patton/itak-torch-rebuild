# tuner/test_tuner.mojo - the sweep harness's own
# proofs, run by tools/tuner/run_tuner_tests.sh.
#
# These live outside tests/ on purpose: the engine
# suite's runner refuses any test file its module lists
# do not claim, and the harness must not disturb the
# engine suite. The tuner proves itself here instead.
#
# What is proven:
#   - the inventory reads the standing wave routes out
#     of the seeded dispatch table, at their sites;
#   - the boolean switch set is derived from the config
#     modules' own parsers, and every derived name is a
#     registry knob;
#   - held routes arrive from the lane overlay by name
#     for routes this tree does not carry, while a
#     variant the base table rows and a paths route
#     the in-tree switchboard names are never held
#     (landing update, 2026-12-02: split-dot and the
#     paths routes landed, so the planted overlay now
#     proves the drop rule on them, and the genuinely
#     unlanded names - attn_upstream_bf16, the
#     unearned fp8_economy preset - prove held still
#     works);
#   - the paths switchboard is present on this base
#     and its slots, values, routes, and earned
#     presets are read from its own source;
#   - paths combinations enumerate and the referee
#     rules on them (the built bf16 route resolves on
#     its own signature; the unbuilt routes and the
#     trigger-gated layout refuse by name);
#   - the enumeration's shape is the derived one
#     (counts from the inventory, not constants);
#   - the operator-table serializer round-trips through
#     the engine's own parser with identical decisions;
#   - planted illegal combinations refuse by name (a
#     measured loser force; a garbage knob value);
#   - the default resolves, its signature is stable,
#     and an explicit opt-out moves the signature;
#   - the ledger resumes mid-sweep and refuses a
#     malformed line by name;
#   - the report ranks a synthetic set correctly and
#     flags by the gate's rules;
#   - the golden verdicts (own record, reference,
#     NUMERICS-REVIEW, GOLDEN_FAIL);
#   - the battery's conditional legs;
#   - a planted filing appears in the runs index;
#   - CURRENT.md regeneration preserves a hand note.

from std.testing import TestSuite, assert_true

from dispatch.table import parse_dispatch_table, seeded_table
from tuner.battery import (
    REFERENCE_FP1022,
    REFERENCE_FP512,
    GoldenRecord,
    golden_verdict,
    golden_verdict_multi,
    legs_for,
    load_golden_records,
    reference_records,
    stage_executor,
)
from tuner.combine import (
    Combination,
    enumerate_combinations,
    serialize_table,
    serialize_table_forcing,
)
from tuner.ledger import (
    LedgerRow,
    append_row,
    completed_stages,
    read_ledger,
    row_for,
)
from tuner.registry import build_inventory
from tuner.report import (
    FilingInfo,
    best_known_section,
    combo_flags,
    current_sections,
    filing_info,
    fresh_current,
    generate_report,
    load_facts,
    load_headlines,
    runs_index,
    update_current,
)
from tuner.resolve import resolve_combination
from tuner.runner import Options, run_record
from tuner.textutil import find_sub, list_contains, write_file

comptime SRC = "src"
comptime SCRATCH = "tools/tuner/test-scratch"


def _held_names() raises -> List[String]:
    var inv = build_inventory(SRC, SCRATCH + "/overlay.tsv")
    var names = List[String]()
    for i in range(len(inv.held)):
        names.append(inv.held[i].name)
    return names^


def test_inventory_finds_standing_variants() raises:
    var inv = build_inventory(SRC, "")
    var expected = List[Tuple[String, String]]()
    expected.append(("prefill.gemm", "dequant_f16_dbuf"))
    expected.append(("prefill.attention", "attn_gqa"))
    expected.append(("prefill.attention", "attn_gqa_splitdot"))
    expected.append(("prefill.residency", "prefill_resident"))
    expected.append(("prefill.kv_append", "prefill_kv_append_batch"))
    expected.append(("decode.ffn_pair", "gate_up_separate_vdr"))
    expected.append(("spec.verify_residency", "verify_resident"))
    expected.append(("decode.gemv", "q5k_vdr_hoist"))
    expected.append(("decode.gemv", "vdr"))
    for i in range(len(expected)):
        var found = inv.variant_named(expected[i][0], expected[i][1])
        assert_true(
            Bool(found),
            "missing variant " + expected[i][1] + " at " + expected[i][0],
        )
    var wave32 = inv.variant_named("decode.gemv", "wave32")
    assert_true(Bool(wave32), "wave32 missing at decode.gemv")
    assert_true(wave32.value().loser_only, "wave32 should be loser-only")


def test_boolean_knobs_derived_from_parsers() raises:
    var inv = build_inventory(SRC, "")
    var bools = inv.boolean_knobs()
    assert_true(len(bools) >= 20, "boolean knob set suspiciously small")
    for name in [
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF",
        "MOJO_ENGINE_PREFILL_ATTN_GQA",
        "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT",
        "MOJO_ENGINE_PREFILL_RESIDENT",
        "MOJO_ENGINE_PREFILL_KV_APPEND_BATCH",
        "MOJO_ENGINE_SPEC_VERIFY_RESIDENT",
        "MOJO_ENGINE_GEMV_Q5K_HOIST",
        "MOJO_ENGINE_TUNED_DISPATCH",
    ]:
        assert_true(
            Bool(inv.knob_named(name)),
            "registry lacks " + name,
        )
        var is_bool = False
        for i in range(len(bools)):
            if bools[i].env_name == name:
                is_bool = True
        assert_true(is_bool, name + " not derived as boolean")


def test_overlay_held_routes() raises:
    # The planted overlay names routes from the lanes
    # that built them. Since the landings this tree
    # carries those routes itself, so they must NOT
    # read as held; the names no landing brought in
    # (the Half B attention route, the unearned
    # fp8_economy preset) must still read as held.
    write_file(
        SCRATCH + "/overlay.tsv",
        "beat-it-attn12\tvariant\tattn_gqa_splitdot\ttest\n"
        "paths-bf16\tcache_value\tbf16\ttest\n"
        "paths-bf16\tcache_value\tf32\ttest\n"
        "paths-bf16\tlayout_value\tpaged\ttest\n"
        "paths-bf16\tpreset\tbf16_cache\ttest\n"
        "paths-bf16\tpreset\tfp8_economy\ttest\n"
        "other-lane\tvariant\tattn_upstream_bf16\ttest\n"
        "other-lane\tvariant\tvdr\ttest\n",
    )
    var names = _held_names()
    assert_true(
        not list_contains(names, "attn_gqa_splitdot"),
        "splitdot is seeded in this tree; it must not be held",
    )
    assert_true(
        not list_contains(names, "cache_bf16"),
        "cache_bf16 is an in-tree route; it must not be held",
    )
    assert_true(
        not list_contains(names, "cache_f32"),
        "cache_f32 is an in-tree route; it must not be held",
    )
    assert_true(
        not list_contains(names, "layout_paged"),
        "layout_paged is an in-tree route; it must not be held",
    )
    assert_true(
        not list_contains(names, "bf16_cache"),
        "bf16_cache is an earned preset in this tree; not held",
    )
    assert_true(
        list_contains(names, "fp8_economy"),
        "fp8_economy is an unearned preset name; it must be held",
    )
    assert_true(
        list_contains(names, "attn_upstream_bf16"),
        "attn_upstream_bf16 is rowed in no seeded table and named by no paths slot; it must be held",
    )
    assert_true(not list_contains(names, "vdr"), "vdr must not be held")


def test_paths_present_on_this_base() raises:
    var inv = build_inventory(SRC, "")
    assert_true(
        inv.paths_in_tree,
        "Pathways Stage 1 landed the switchboard; paths.mojo"
        " must read present here",
    )
    var noted = False
    for i in range(len(inv.notes)):
        if find_sub(inv.notes[i], "paths switchboard ABSENT") >= 0:
            noted = True
    assert_true(not noted, "no absence note may stand on this base")
    var routes = inv.paths_route_names()
    for expected in [
        "cache_f32",
        "cache_bf16",
        "cache_f16",
        "cache_fp8",
        "cache_i8",
        "cache_fp4",
        "layout_contiguous",
        "layout_paged",
        "act_f32",
        "act_bf16",
        "act_f16",
        "dequant_bf16",
        "reference",
        "bf16_cache",
    ]:
        assert_true(
            list_contains(routes, expected),
            "in-tree paths route missing: " + expected,
        )


def _combo_by_id(
    combos: List[Combination], id: String
) -> Optional[Combination]:
    for i in range(len(combos)):
        if combos[i].id == id:
            return Optional[Combination](combos[i].copy())
    return Optional[Combination](None)


def test_signature_covers_value_knobs() raises:
    # Two combinations differing only in one value knob
    # must not share a signature (the knob is not on the
    # signature-exempt list); two differing only in an
    # exempt serve knob must share one.
    var inv = build_inventory(SRC, "")
    var a = Combination("planted-vt2", 1, "knob", "planted")
    a.set_knob("MOJO_ENGINE_SPEC_VERIFY_MIN_T", "2")
    var b = Combination("planted-vt4", 1, "knob", "planted")
    b.set_knob("MOJO_ENGINE_SPEC_VERIFY_MIN_T", "4")
    var ra = resolve_combination(a, inv)
    var rb = resolve_combination(b, inv)
    assert_true(ra.ok and rb.ok, "both verify_min_t singles must resolve")
    assert_true(
        ra.signature != rb.signature,
        "a value-knob difference must move the signature",
    )
    assert_true(
        find_sub(ra.signature, "MOJO_ENGINE_SPEC_VERIFY_MIN_T=2") >= 0,
        "the signature must carry the resolved value knob",
    )
    var c = Combination("planted-port-a", 1, "knob", "planted")
    c.set_knob("MOJO_ENGINE_SERVE_PORT", "18001")
    var d = Combination("planted-port-b", 1, "knob", "planted")
    d.set_knob("MOJO_ENGINE_SERVE_PORT", "18002")
    var rc = resolve_combination(c, inv)
    var rd = resolve_combination(d, inv)
    assert_true(rc.ok and rd.ok, "both serve-port singles must resolve")
    assert_true(
        rc.signature == rd.signature,
        "an exempt serve knob must not move the signature",
    )


def test_paths_combinations_resolve() raises:
    var inv = build_inventory(SRC, "")
    var combos = enumerate_combinations(inv, 1)
    var default = resolve_combination(combos[0], inv)
    assert_true(default.ok, "the default must resolve: " + default.detail)
    var bf16 = _combo_by_id(combos, "path-cache_dtype-bf16")
    assert_true(Bool(bf16), "the bf16 cache single must enumerate")
    var bf16_result = resolve_combination(bf16.value(), inv)
    assert_true(
        bf16_result.ok,
        "the built bf16 route must resolve: " + bf16_result.detail,
    )
    assert_true(
        bf16_result.signature != default.signature,
        "the bf16 route must sign differently from the default",
    )
    var preset = _combo_by_id(combos, "preset-bf16_cache")
    assert_true(Bool(preset), "the earned preset must enumerate")
    var preset_result = resolve_combination(preset.value(), inv)
    assert_true(
        preset_result.ok,
        "the bf16_cache preset must resolve: " + preset_result.detail,
    )
    var fp8 = _combo_by_id(combos, "path-cache_dtype-fp8")
    assert_true(Bool(fp8), "the fp8 cache single must enumerate")
    var fp8_result = resolve_combination(fp8.value(), inv)
    assert_true(
        fp8_result.ok,
        "the fp8 route is built (Pathways Stage 3); must resolve: "
        + fp8_result.detail,
    )
    assert_true(
        fp8_result.signature != default.signature,
        "the fp8 route must sign differently from the default",
    )
    var f16 = _combo_by_id(combos, "path-cache_dtype-f16")
    assert_true(Bool(f16), "the f16 cache single must enumerate")
    var f16_result = resolve_combination(f16.value(), inv)
    assert_true(
        f16_result.ok,
        "the f16 route is built (Pathways Stage 2); must resolve: "
        + f16_result.detail,
    )
    assert_true(
        f16_result.signature != default.signature,
        "the f16 route must sign differently from the default",
    )
    var i8 = _combo_by_id(combos, "path-cache_dtype-i8")
    assert_true(Bool(i8), "the i8 cache single must enumerate")
    var i8_result = resolve_combination(i8.value(), inv)
    assert_true(not i8_result.ok, "the i8 route is unbuilt; must refuse")
    assert_true(
        i8_result.refusal == "path_route_unbuilt",
        "i8 must refuse as path_route_unbuilt, got " + i8_result.refusal,
    )
    var paged = _combo_by_id(combos, "path-cache_layout-paged")
    assert_true(Bool(paged), "the paged layout single must enumerate")
    var paged_result = resolve_combination(paged.value(), inv)
    assert_true(not paged_result.ok, "the paged layout must refuse")
    assert_true(
        paged_result.refusal == "path_combo_paged_needs_trigger",
        "paged must refuse as path_combo_paged_needs_trigger, got "
        + paged_result.refusal,
    )


def test_enumeration_shape() raises:
    var inv = build_inventory(SRC, "")
    var bools = inv.boolean_knobs()
    var combos1 = enumerate_combinations(inv, 1)
    var tier0 = 0
    var knob_singles = 0
    var site_forces = 0
    var ids = List[String]()
    for i in range(len(combos1)):
        var c = combos1[i].copy()
        assert_true(not list_contains(ids, c.id), "duplicate id " + c.id)
        ids.append(c.id)
        if c.tier == 0:
            tier0 += 1
        elif c.kind == "knob":
            knob_singles += 1
        elif c.kind == "site":
            site_forces += 1
    assert_true(tier0 == 1, "exactly one default combination")
    assert_true(
        knob_singles == 2 * len(bools),
        "knob singles must be 2 per boolean knob",
    )
    assert_true(
        site_forces == len(inv.variants),
        "site forces must be one per (site, variant) row",
    )
    var combos2 = enumerate_combinations(inv, 2)
    var pairs = 0
    for i in range(len(combos2)):
        if combos2[i].tier == 2:
            pairs += 1
    var n = len(bools)
    assert_true(
        pairs == 4 * (n * (n - 1) // 2),
        "tier 2 must be 4 per unordered boolean pair",
    )


def test_table_serializer_round_trip() raises:
    var table = seeded_table()
    var parsed = parse_dispatch_table(serialize_table(table))
    assert_true(
        len(parsed.entries) == len(table.entries),
        "round trip changed the row count",
    )
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        var a = table.variant_decision(e.key, e.variant)
        var b = parsed.variant_decision(e.key, e.variant)
        assert_true(
            a.hit == b.hit and a.loser == b.loser and a.variant == b.variant,
            "round trip changed a decision at " + e.key.describe(),
        )
    var forced = parse_dispatch_table(
        serialize_table_forcing(table, "prefill.gemm", "dequant_f16_fast")
    )
    var probe = table.entries[0].copy()
    var found = False
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        if e.key.site == "prefill.gemm":
            probe = e.copy()
            found = True
            break
    assert_true(found, "no prefill.gemm row to probe")
    var d = forced.variant_decision(probe.key, "dequant_f16_fast")
    assert_true(d.hit, "forced variant must hit at its site")


def test_planted_illegal_combinations_refuse_by_name() raises:
    var inv = build_inventory(SRC, "")
    var combos = enumerate_combinations(inv, 1)
    var loser_combo = Combination("none", 1, "site", "placeholder")
    var found = False
    for i in range(len(combos)):
        if (
            combos[i].forced_site == "decode.gemv"
            and combos[i].forced_variant == "wave32"
        ):
            loser_combo = combos[i].copy()
            found = True
    assert_true(found, "the wave32 force combination must exist")
    var refused = resolve_combination(loser_combo, inv)
    assert_true(not refused.ok, "forcing a measured loser must refuse")
    assert_true(
        refused.refusal == "dispatch_loser",
        "loser force refusal must name dispatch_loser, got "
        + refused.refusal,
    )
    var bad = Combination("planted-bad-value", 1, "knob", "planted")
    bad.set_knob("MOJO_ENGINE_SAMPLE_TOP_P", "banana")
    var bad_result = resolve_combination(bad, inv)
    assert_true(not bad_result.ok, "a garbage knob value must refuse")
    assert_true(
        bad_result.refusal.startswith("mojo_engine_config"),
        "value refusal must name the config family, got "
        + bad_result.refusal,
    )


def test_default_resolves_and_signatures_move() raises:
    var inv = build_inventory(SRC, "")
    var combos = enumerate_combinations(inv, 1)
    var default = combos[0].copy()
    var first = resolve_combination(default, inv)
    assert_true(first.ok, "the default must resolve: " + first.detail)
    var second = resolve_combination(default, inv)
    assert_true(
        first.signature == second.signature,
        "the default signature must be stable across resolves",
    )
    var opt_out = Combination("planted-opt-out", 1, "knob", "planted")
    opt_out.set_knob("MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA", "0")
    var moved = resolve_combination(opt_out, inv)
    assert_true(moved.ok, "the arena opt-out must resolve")
    assert_true(
        moved.signature != first.signature,
        "an explicit arena opt-out must move the signature"
        " (the table promotes the arena route by default)",
    )
    var splitdot_out = Combination(
        "planted-splitdot-out", 1, "knob", "planted"
    )
    splitdot_out.set_knob("MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT", "0")
    var grouped = resolve_combination(splitdot_out, inv)
    assert_true(grouped.ok, "the split-dot opt-out must resolve")
    assert_true(
        grouped.signature != first.signature,
        "the split-dot opt-out runs the grouped kernel, a distinct"
        " route from the promoted default; its signature must move"
        " (the landing's signature extension exists for this case)",
    )
    # Cycle-1 fix L6: the upstream-attention single must
    # sign distinctly from the default - signature_of
    # omitted the upstream bit and the resolved attn_route,
    # so the sweep recorded the upstream combinations as
    # SKIPPED-DUPLICATE of their non-upstream twins and
    # never timed the route.
    var upstream = Combination("planted-upstream", 1, "knob", "planted")
    upstream.set_knob("MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16", "1")
    upstream.set_knob("MOJO_ENGINE_CACHE_DTYPE", "bf16")
    var upstream_result = resolve_combination(upstream, inv)
    assert_true(
        upstream_result.ok,
        "the upstream single must resolve: " + upstream_result.detail,
    )
    assert_true(
        upstream_result.signature != first.signature,
        "the upstream route must sign differently from the default",
    )
    # Q6K landing (2026-12-03): the L172 knob's single
    # must sign distinctly from the default - signature_of
    # carried no bit for gemv_q6k_r2 when the lane was
    # built, so the knob-on combination would have signed
    # as its knob-off twin and been skipped as a duplicate
    # (the F4 omission class, named by the lane itself).
    var q6k = Combination("planted-q6k-r2", 1, "knob", "planted")
    q6k.set_knob("MOJO_ENGINE_GEMV_Q6K_R2", "1")
    var q6k_result = resolve_combination(q6k, inv)
    assert_true(
        q6k_result.ok,
        "the Q6_K r2 single must resolve: " + q6k_result.detail,
    )
    assert_true(
        q6k_result.signature != first.signature,
        "the Q6_K r2 route must sign differently from the default",
    )


def test_ledger_resume_and_malformed() raises:
    var dir = SCRATCH + "/ledger1"
    append_row(
        dir,
        LedgerRow("s", "combo-a", "resolve", "OK", "signature=td1:x"),
    )
    append_row(
        dir,
        LedgerRow("s", "combo-a", "golden", "PASS", "matches reference"),
    )
    var rows = read_ledger(dir)
    var done = completed_stages(rows, "combo-a")
    assert_true(list_contains(done, "resolve"), "resume must see resolve")
    assert_true(list_contains(done, "golden"), "resume must see golden")
    assert_true(
        not list_contains(done, "prefill"), "resume must not invent prefill"
    )
    write_file(
        SCRATCH + "/ledger2/ledger.jsonl",
        "{\"sweep\":\"s\",\"combo\":\"a\"\n",
    )
    var refused = False
    var refusal = String("")
    try:
        _ = read_ledger(SCRATCH + "/ledger2")
    except e:
        refused = True
        refusal = String(e)
    assert_true(refused, "a malformed ledger line must refuse")
    assert_true(
        refusal.startswith("tuner_ledger_malformed"),
        "the refusal must name tuner_ledger_malformed, got " + refusal,
    )
    var bad_refused = False
    var bad_refusal = String("")
    try:
        append_row(
            dir,
            LedgerRow(
                "s", "c", "prefill", "MEASURED", "prefill512=300;note=a;b"
            ),
        )
    except e:
        bad_refused = True
        bad_refusal = String(e)
    assert_true(
        bad_refused, "a detail with a ';' inside a value must refuse"
    )
    assert_true(
        bad_refusal.startswith("tuner_ledger_bad_detail"),
        "the refusal must name tuner_ledger_bad_detail, got "
        + bad_refusal,
    )


def test_report_ranks_and_flags() raises:
    var inv = build_inventory(SRC, "")
    var combos = List[Combination]()
    combos.append(Combination("combo-fast", 1, "knob", "synthetic"))
    combos.append(Combination("combo-mid", 1, "knob", "synthetic"))
    combos.append(Combination("combo-slow", 1, "knob", "synthetic"))
    combos.append(Combination("combo-refused", 1, "knob", "synthetic"))
    var rows = List[LedgerRow]()
    rows.append(LedgerRow("s", "combo-fast", "prefill", "MEASURED", "prefill512=300;prefill1022=290"))
    rows.append(LedgerRow("s", "combo-mid", "prefill", "MEASURED", "prefill512=200;prefill1022=210"))
    rows.append(LedgerRow("s", "combo-slow", "prefill", "MEASURED", "prefill512=100;prefill1022=90"))
    rows.append(LedgerRow("s", "combo-fast", "fingerprint", "MEASURED", "fp512=1;fp1022=2;dist512=3;dist1022=4;drift_max=2e-6"))
    rows.append(LedgerRow("s", "combo-mid", "fingerprint", "MEASURED", "fp512=1;fp1022=2;dist512=0;dist1022=0;drift_max=5.96e-07"))
    rows.append(LedgerRow("s", "combo-slow", "golden", "NUMERICS-REVIEW", "diverges"))
    rows.append(LedgerRow("s", "combo-refused", "resolve", "REFUSED", "refusal=dispatch_loser;error=planted"))
    var report = generate_report("s", rows, combos, inv)
    var section_start = find_sub(report, "## Prefill @512")
    var section_end = find_sub(report, "## Prefill @1,022")
    assert_true(section_start >= 0 and section_end > section_start, "prefill section missing")
    var section = String(report[byte=section_start:section_end])
    var pf = find_sub(section, "combo-fast")
    var pm = find_sub(section, "combo-mid")
    assert_true(
        pf >= 0 and pm > pf,
        "ranking must be fastest first: fast, mid",
    )
    # G213: combo-slow's golden verdict is
    # NUMERICS-REVIEW, so it is no longer ranked; it
    # appears only in the held list.
    assert_true(
        find_sub(section, "combo-slow") < 0,
        "a NUMERICS-REVIEW combination must not appear in ranked rows",
    )
    var held_start = find_sub(report, "## Held for David's call")
    assert_true(held_start >= 0, "the report must carry the held list")
    var held = String(report[byte=held_start:report.byte_length()])
    assert_true(
        find_sub(held, "combo-slow") >= 0,
        "the NUMERICS-REVIEW combination must appear in the held list",
    )
    assert_true(
        find_sub(report, "REFUSED: dispatch_loser") >= 0,
        "the refused section must carry the refusal name",
    )
    var fast_row_start = find_sub(section, "| 1 | combo-fast")
    assert_true(fast_row_start >= 0, "combo-fast must rank first")
    var fast_row_end = find_sub(section, "\n", fast_row_start)
    var fast_row = String(section[byte=fast_row_start:fast_row_end])
    assert_true(
        find_sub(fast_row, "NUMERICS-REVIEW") >= 0,
        "drift 2e-6 beyond the 1e-6 bound must flag NUMERICS-REVIEW",
    )
    var mid_row_start = find_sub(section, "| 2 | combo-mid")
    assert_true(mid_row_start >= 0, "combo-mid must rank second")
    var mid_row_end = find_sub(section, "\n", mid_row_start)
    var mid_row = String(section[byte=mid_row_start:mid_row_end])
    assert_true(
        find_sub(mid_row, "NUMERICS-REVIEW") < 0,
        "drift 5.96e-07 inside the bound must not flag",
    )


def test_golden_fail_flagged_and_unranked() raises:
    # A combination whose golden stage returned GOLDEN_FAIL
    # carries the GOLDEN_FAIL flag and is excluded from the
    # ranked rows: its speed was measured on wrong tokens.
    var combos = List[Combination]()
    combos.append(Combination("combo-bad", 1, "knob", "synthetic"))
    combos.append(Combination("combo-good", 1, "knob", "synthetic"))
    var rows = List[LedgerRow]()
    rows.append(LedgerRow("s", "combo-bad", "prefill", "MEASURED", "prefill512=999;prefill1022=999"))
    rows.append(LedgerRow("s", "combo-bad", "golden", "GOLDEN_FAIL", "diverges"))
    rows.append(LedgerRow("s", "combo-good", "prefill", "MEASURED", "prefill512=100;prefill1022=90"))
    rows.append(LedgerRow("s", "combo-good", "golden", "PASS", "matches"))
    var flags = combo_flags(rows, "combo-bad")
    assert_true(
        list_contains(flags, "GOLDEN_FAIL"),
        "a GOLDEN_FAIL golden verdict must surface as a flag",
    )
    var inv = build_inventory(SRC, "")
    var report = generate_report("s", rows, combos, inv)
    var section_start = find_sub(report, "## Prefill @512")
    var section_end = find_sub(report, "## Prefill @1,022")
    var section = String(report[byte=section_start:section_end])
    assert_true(
        find_sub(section, "combo-bad") < 0,
        "a GOLDEN_FAIL combination must not appear in ranked rows",
    )
    assert_true(
        find_sub(section, "| 1 | combo-good") >= 0,
        "the passing combination must rank first once the failure is excluded",
    )


def test_best_known_decode_depth_shapes() raises:
    # The best-known table covers the decode-attention
    # depths the battery measures (18 and 2,048 stored
    # beside 512): planted decode_attn rows must surface
    # as their own shape rows.
    var combos = List[Combination]()
    combos.append(Combination("combo-a", 1, "knob", "synthetic"))
    var rows = List[LedgerRow]()
    rows.append(LedgerRow("s", "combo-a", "decode_attn", "MEASURED", "attn18=40.5;attn512=39.0;attn2048=30.25"))
    var facts = load_facts("speed | Plain decode | 1 tok/s | bench/planted.md\n")
    var section = best_known_section(rows, combos, facts)
    assert_true(
        find_sub(section, "Decode at 18 stored") >= 0,
        "the best-known table must carry the 18-stored shape",
    )
    assert_true(
        find_sub(section, "Decode at 2,048 stored") >= 0,
        "the best-known table must carry the 2,048-stored shape",
    )
    assert_true(
        find_sub(section, "40.5") >= 0 and find_sub(section, "30.25") >= 0,
        "the planted depth figures must appear in the table",
    )


def test_report_long_context_tables() raises:
    # The sweep report ranks the long-context shapes the
    # battery's long_context leg records (prefill4096 and
    # attn4096 in the stage row's detail).
    var combos = List[Combination]()
    combos.append(Combination("combo-a", 1, "knob", "synthetic"))
    var rows = List[LedgerRow]()
    rows.append(LedgerRow("s", "combo-a", "long_context", "MEASURED", "prefill4096=210.5;fp4096=1.5;attn4096=28.25"))
    var inv = build_inventory(SRC, "")
    var report = generate_report("s", rows, combos, inv)
    assert_true(
        find_sub(report, "## Prefill @4,096") >= 0,
        "the report must carry the Prefill @4,096 table",
    )
    assert_true(
        find_sub(report, "## Decode at 4,096 stored") >= 0,
        "the report must carry the wrap-depth decode table",
    )
    assert_true(
        find_sub(report, "210.5") >= 0 and find_sub(report, "28.25") >= 0,
        "the planted long-context figures must be ranked",
    )


def test_golden_verdicts() raises:
    var records = load_golden_records("tools/tuner/golden_records.txt")
    var reference = List[Int]()
    for v in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        reference.append(v)
    var moved = reference.copy()
    moved[3] = 999
    var verdict = golden_verdict(records, "td1:unknown", reference)
    assert_true(verdict[0] == "PASS", "reference tokens must pass")
    verdict = golden_verdict(records, "td1:unknown", moved)
    assert_true(
        verdict[0] == "NUMERICS-REVIEW",
        "moved tokens with no record must flag NUMERICS-REVIEW",
    )
    assert_true(
        find_sub(verdict[1], "index 3") >= 0,
        "the divergence index must be recorded",
    )
    var own = List[GoldenRecord]()
    own.append(GoldenRecord("td1:own", moved.copy(), "planted record"))
    verdict = golden_verdict(own, "td1:own", moved)
    assert_true(verdict[0] == "PASS", "its own record must pass")
    verdict = golden_verdict(own, "td1:own", reference)
    assert_true(
        verdict[0] == "GOLDEN_FAIL",
        "diverging from its own record must fail the gate",
    )


def _golden_load_error(path: String) -> String:
    try:
        _ = load_golden_records(path)
        return String("")
    except e:
        return String(e)


def test_golden_records_malformed_refuse_by_name() raises:
    # A malformed golden line must refuse by name, never be
    # silently dropped: a dropped record downgrades the
    # frozen golden gate to a reference comparison.
    var dir = String("tools/tuner/test-scratch")
    var cases = List[Tuple[String, String]]()
    cases.append(
        (
            String("bad_fields"),
            String("key1 | 1,2,3,4,5,6,7,8\n"),
        )
    )
    cases.append(
        (
            String("bad_token"),
            String("key1 | 1,2,3,4,5,6,7,x | planted\n"),
        )
    )
    cases.append(
        (
            String("short_record"),
            String("key1 | 1,2,3,4,5,6,7 | planted\n"),
        )
    )
    cases.append(
        (
            String("long_record"),
            String("key1 | 1,2,3,4,5,6,7,8,9 | planted\n"),
        )
    )
    cases.append(
        (
            String("duplicate_key"),
            String(
                "key1 | 1,2,3,4,5,6,7,8 | planted\n"
                "key1 | 1,2,3,4,5,6,7,8 | planted again\n"
            ),
        )
    )
    cases.append(
        (
            String("reference_repeated"),
            String("reference | 1,2,3,4,5,6,7,8 | planted\n"),
        )
    )
    for i in range(len(cases)):
        var path = dir + "/golden_" + cases[i][0] + ".txt"
        write_file(path, cases[i][1])
        var err = _golden_load_error(path)
        assert_true(
            find_sub(err, "tuner_golden_malformed") >= 0,
            "case " + cases[i][0] + " must refuse tuner_golden_malformed, got: " + err,
        )
    # The honest shapes still load: the standing file, and a
    # well-formed custom record beside the reference.
    var ok_path = dir + "/golden_ok.txt"
    write_file(ok_path, String("key1 | 1,2,3,4,5,6,7,8 | planted\n"))
    var records = load_golden_records(ok_path)
    assert_true(len(records) == 2, "reference plus the planted record")
    assert_true(records[1].key == "key1", "the planted record keeps its key")


def test_battery_conditional_legs() raises:
    var inv = build_inventory(SRC, "")
    var combos = enumerate_combinations(inv, 1)
    var default_legs = legs_for(combos[0], inv)
    assert_true(list_contains(default_legs, "draft"), "default runs draft legs")
    assert_true(
        list_contains(default_legs, "decode_attn"), "default runs attn legs"
    )
    var prefill_knob = Combination("planted-prefill", 1, "knob", "planted")
    prefill_knob.set_knob("MOJO_ENGINE_PREFILL_DEQUANT_F16", "1")
    var legs = legs_for(prefill_knob, inv)
    assert_true(not list_contains(legs, "draft"), "prefill knob: no draft legs")
    assert_true(
        not list_contains(legs, "decode_attn"), "prefill knob: no attn legs"
    )
    var spec_knob = Combination("planted-spec", 1, "knob", "planted")
    spec_knob.set_knob("MOJO_ENGINE_SPEC_DFLASH", "1")
    legs = legs_for(spec_knob, inv)
    assert_true(list_contains(legs, "draft"), "spec knob: draft legs apply")
    var attn_force = Combination("planted-attn", 1, "site", "planted")
    attn_force.forced_site = "prefill.attention"
    legs = legs_for(attn_force, inv)
    assert_true(
        list_contains(legs, "decode_attn"), "attention force: attn legs apply"
    )
    var gqa_single = Combination("planted-gqa", 1, "knob", "planted")
    gqa_single.set_knob("MOJO_ENGINE_PREFILL_ATTN_GQA", "1")
    legs = legs_for(gqa_single, inv)
    assert_true(
        list_contains(legs, "decode_attn"),
        "the GQA single (a prefill-section knob) must still run attn legs",
    )
    var cache_path = Combination("planted-cache-path", 2, "path", "planted")
    cache_path.set_knob("MOJO_ENGINE_CACHE_DTYPE", "bf16")
    legs = legs_for(cache_path, inv)
    assert_true(
        list_contains(legs, "draft"),
        "a cache-dtype path changes KV bytes: draft legs apply",
    )
    var cache_preset = Combination("planted-cache-preset", 2, "preset", "planted")
    cache_preset.set_knob("MOJO_ENGINE_CACHE_LAYOUT", "swizzled")
    legs = legs_for(cache_preset, inv)
    assert_true(
        list_contains(legs, "draft"),
        "a cache-layout preset changes KV bytes: draft legs apply",
    )
    assert_true(
        list_contains(default_legs, "long_context"),
        "default runs the long-context legs",
    )
    var prefill_legs = legs_for(prefill_knob, inv)
    assert_true(
        not list_contains(prefill_legs, "long_context"),
        "a plain prefill knob runs no long-context legs",
    )
    legs = legs_for(gqa_single, inv)
    assert_true(
        list_contains(legs, "long_context"),
        "an attention single runs the long-context legs",
    )
    legs = legs_for(cache_path, inv)
    assert_true(
        list_contains(legs, "long_context"),
        "a cache path runs the long-context legs",
    )


def test_planted_filing_appears_in_runs_index() raises:
    var headlines = load_headlines(
        "mojo-engine-planted-2026-12-02 | Planted headline here\n"
    )
    var info = filing_info(
        "mojo-engine-planted-2026-12-02.md",
        "mojo-engine-planted-2026-12-02.md",
        "# Planted run (2026-12-02)\n\nbody text\n",
        headlines,
    )
    assert_true(info.date == "2026-12-02", "date must come from the name")
    assert_true(
        info.title == "Planted run (2026-12-02)",
        "title must come from the filing heading",
    )
    assert_true(
        info.headline == "Planted headline here",
        "headline must come from the headlines table",
    )
    var own = filing_info(
        "mojo-engine-own-2026-12-02.md",
        "mojo-engine-own-2026-12-02.md",
        "# Own result run\nResult: its own result line wins\n",
        headlines,
    )
    assert_true(
        own.headline == "its own result line wins",
        "a filing's own Result: line must win",
    )
    var filings = List[FilingInfo]()
    filings.append(info.copy())
    var sweep_rows = List[List[LedgerRow]]()
    var sweep_ids = List[String]()
    var index = runs_index(filings, sweep_rows, sweep_ids)
    assert_true(
        find_sub(index, "mojo-engine-planted-2026-12-02.md") >= 0,
        "the planted filing must appear in RUNS.md",
    )
    assert_true(
        find_sub(index, "Planted headline here") >= 0,
        "its headline must appear in RUNS.md",
    )


def test_runs_index_titles_carry_no_em_dash() raises:
    # Cycle-4 fix C4-05: the report stage normalizes an
    # em dash in a copied filing title to a colon when
    # it emits the row (the filings keep their own
    # text; the generated index follows the
    # no-em-dash law).
    var headlines = load_headlines("")
    var info = filing_info(
        "mojo-engine-dash-2026-12-02.md",
        "mojo-engine-dash-2026-12-02.md",
        "# Grid IQ decoders (H4 completion) — 2026-12-02\n\nbody\n",
        headlines,
    )
    assert_true(
        info.title == "Grid IQ decoders (H4 completion): 2026-12-02",
        "an em dash in a filing title must emit as a colon",
    )
    var filings = List[FilingInfo]()
    filings.append(info.copy())
    var sweep_rows = List[List[LedgerRow]]()
    var sweep_ids = List[String]()
    var index = runs_index(filings, sweep_rows, sweep_ids)
    assert_true(
        find_sub(index, "—") < 0,
        "the generated runs index must carry no em dash",
    )


def test_facts_malformed_refuse_by_name() raises:
    # A malformed standing-facts line must refuse by name
    # (tuner_facts_malformed, with the line number), never
    # be silently skipped: a skipped line drops a standing
    # figure from CURRENT.md without anyone noticing.
    var err = String("")
    try:
        _ = load_facts(
            "speed | Plain decode | 1 tok/s | bench/planted.md\n"
            "speed | broken line without fields\n"
        )
    except e:
        err = String(e)
    assert_true(
        find_sub(err, "tuner_facts_malformed") >= 0,
        "a malformed facts line must refuse as tuner_facts_malformed, got: "
        + err,
    )
    assert_true(
        find_sub(err, "line 2") >= 0,
        "the refusal must name the line number, got: " + err,
    )


def test_current_regeneration_preserves_hand_notes() raises:
    var facts = load_facts(
        "speed | Plain decode | 1 tok/s | bench/planted.md\n"
    )
    var combos = List[Combination]()
    var rows = List[LedgerRow]()
    var sections = current_sections(facts, rows, combos)
    var page = fresh_current(sections)
    page += "\nPlanted hand note: keep me across regenerations.\n"
    var facts2 = load_facts(
        "speed | Plain decode | 2 tok/s | bench/planted2.md\n"
    )
    var sections2 = current_sections(facts2, rows, combos)
    var regenerated = update_current(page, sections2)
    assert_true(
        find_sub(regenerated, "Planted hand note: keep me across regenerations.") >= 0,
        "regeneration must preserve hand notes outside the markers",
    )
    assert_true(
        find_sub(regenerated, "2 tok/s") >= 0,
        "regeneration must refresh the generated sections",
    )
    assert_true(
        find_sub(regenerated, "1 tok/s") < 0,
        "the superseded figure must leave the generated section",
    )


def test_reference_records_three() raises:
    # G185: the battery carries the subset fixture's
    # three records, keyed by prompt id, with the
    # fixture's frozen first-8s.
    var refs = reference_records()
    assert_true(len(refs) == 3, "the battery must carry three reference records")
    assert_true(refs[0].key == "factual_capital", "first record is factual_capital")
    assert_true(refs[1].key == "factual_science", "second record is factual_science")
    assert_true(refs[2].key == "factual_history", "third record is factual_history")
    assert_true(refs[0].first8[0] == 13796, "capital first token from the fixture")
    assert_true(refs[1].first8[0] == 465, "science first token from the fixture")
    assert_true(refs[2].first8[0] == 71559, "history first token from the fixture")


def test_golden_verdicts_three_records() raises:
    # G185: PASS requires all three records to match;
    # the first mismatch decides and names the record.
    var records = load_golden_records("tools/tuner/golden_records.txt")
    var refs = reference_records()
    var observed = List[GoldenRecord]()
    for i in range(len(refs)):
        observed.append(
            GoldenRecord(refs[i].key, refs[i].first8.copy(), "planted")
        )
    var verdict = golden_verdict_multi(records, "td1:unknown", observed)
    assert_true(
        verdict[0] == "PASS",
        "matching all three records must PASS, got " + verdict[0],
    )
    var moved = List[GoldenRecord]()
    for i in range(len(refs)):
        var first8 = refs[i].first8.copy()
        if refs[i].key == "factual_history":
            first8[0] = 999
        moved.append(GoldenRecord(refs[i].key, first8^, "planted"))
    verdict = golden_verdict_multi(records, "td1:unknown", moved)
    assert_true(
        verdict[0] == "NUMERICS-REVIEW",
        "a moved factual_history must be NUMERICS-REVIEW, got " + verdict[0],
    )
    assert_true(
        find_sub(verdict[1], "factual_history") >= 0,
        "the verdict must name the mismatching record",
    )


def test_numerics_review_held_not_best_known() raises:
    # G213: a faster NUMERICS-REVIEW combination loses
    # best-known to a PASS combination and appears only
    # in the held list.
    var combos = List[Combination]()
    combos.append(Combination("combo-nr", 1, "knob", "synthetic"))
    combos.append(Combination("combo-pass", 1, "knob", "synthetic"))
    var rows = List[LedgerRow]()
    rows.append(LedgerRow("s", "combo-nr", "prefill", "MEASURED", "prefill512=400;prefill1022=390"))
    rows.append(LedgerRow("s", "combo-nr", "golden", "NUMERICS-REVIEW", "diverges"))
    rows.append(LedgerRow("s", "combo-pass", "prefill", "MEASURED", "prefill512=100;prefill1022=90"))
    rows.append(LedgerRow("s", "combo-pass", "golden", "PASS", "matches"))
    var inv = build_inventory(SRC, "")
    var report = generate_report("s", rows, combos, inv)
    var section_start = find_sub(report, "## Prefill @512")
    var section_end = find_sub(report, "## Prefill @1,022")
    var section = String(report[byte=section_start:section_end])
    assert_true(
        find_sub(section, "| 1 | combo-pass") >= 0,
        "the PASS combination must be best-known once the NR row is held",
    )
    assert_true(
        find_sub(section, "combo-nr") < 0,
        "the NUMERICS-REVIEW combination must not be ranked",
    )
    var facts = load_facts("speed | Plain decode | 1 tok/s | bench/planted.md\n")
    var best = best_known_section(rows, combos, facts)
    assert_true(
        find_sub(best, "combo-nr") < 0,
        "the NUMERICS-REVIEW combination must not reach best-known",
    )
    var held_start = find_sub(report, "## Held for David's call")
    assert_true(held_start >= 0, "the report must carry the held list")
    var held = String(report[byte=held_start:report.byte_length()])
    assert_true(
        find_sub(held, "combo-nr") >= 0,
        "the NUMERICS-REVIEW combination must appear in the held list",
    )


def _record_opts(
    dir: String, stage: String, verdict: String, detail: String
) -> Options:
    var opts = Options()
    opts.mode = "record"
    opts.src = SRC
    opts.sweep = "s"
    opts.out_dir = dir
    opts.max_tier = 1
    opts.combo = "default"
    opts.stage = stage
    opts.verdict = verdict
    opts.detail = detail
    return opts^


def _record_error(opts: Options) -> String:
    try:
        run_record(opts)
    except e:
        return String(e)
    return String("")


comptime PROV_COMMIT = "0123456789abcdef0123456789abcdef01234567"
comptime PROV_SHA = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"


def test_record_provenance_required() raises:
    # G061: a card-stage record without log_sha256
    # refuses unprovenanced; with all three keys it
    # files.
    var dir = SCRATCH + "/ledger3"
    var missing = _record_opts(
        dir,
        "decode",
        "MEASURED",
        "decode=40.5;commit="
        + PROV_COMMIT
        + ";executor=the in-tree timing executor (decode leg, the executor the first-card correction folded timing15's threading into)",
    )
    var err = _record_error(missing)
    assert_true(
        err.startswith("tuner_record_unprovenanced"),
        "a missing log_sha256 must refuse unprovenanced, got " + err,
    )
    var full = _record_opts(
        dir,
        "decode",
        "MEASURED",
        "decode=40.5;commit="
        + PROV_COMMIT
        + ";executor=the in-tree timing executor (decode leg, the executor the first-card correction folded timing15's threading into)"
        + ";log_sha256="
        + PROV_SHA,
    )
    err = _record_error(full)
    assert_true(err == "", "a fully provenanced record must file, got " + err)
    var rows = read_ledger(dir)
    assert_true(
        Bool(row_for(rows, "default", "decode")),
        "the filed row must be in the ledger",
    )


def test_record_unwired_metric_refused() raises:
    # G060: a prefill record carrying prefill512 (a
    # metric no in-tree executor produces) refuses by
    # name; prefill1022 alone files.
    var dir = SCRATCH + "/ledger4"
    var prov = String(
        ";commit="
        + PROV_COMMIT
        + ";executor=unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
        + ";log_sha256="
        + PROV_SHA
    )
    var err = _record_error(
        _record_opts(dir, "prefill", "MEASURED", "prefill512=300" + prov)
    )
    assert_true(
        err.startswith("tuner_record_unwired_metric"),
        "prefill512 on an unwired stage must refuse by name, got " + err,
    )
    err = _record_error(
        _record_opts(dir, "prefill", "MEASURED", "prefill1022=290" + prov)
    )
    assert_true(err == "", "prefill1022 with provenance must file, got " + err)


def test_record_fingerprint_distance_recomputed() raises:
    # G182: a fingerprint record whose dist512 cannot
    # follow from its fp512 refuses mismatch; a
    # consistent record files with the recomputed
    # distances in place of the caller's.
    var dir = SCRATCH + "/ledger5"
    var prov = String(
        ";commit="
        + PROV_COMMIT
        + ";executor=unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
        + ";log_sha256="
        + PROV_SHA
    )
    var bad = _record_opts(
        dir,
        "fingerprint",
        "MEASURED",
        "fp512=370.0;fp1022=100.0;dist512=300;dist1022=0;drift_max=0" + prov,
    )
    var err = _record_error(bad)
    assert_true(
        err.startswith("tuner_record_mismatch"),
        "an impossible dist512 must refuse mismatch, got " + err,
    )
    var good = _record_opts(
        dir,
        "fingerprint",
        "MEASURED",
        "fp512="
        + String(REFERENCE_FP512)
        + ";fp1022="
        + String(REFERENCE_FP1022)
        + ";dist512=0;dist1022=0;drift_max=0"
        + prov,
    )
    err = _record_error(good)
    assert_true(err == "", "a consistent fingerprint record must file, got " + err)
    var rows = read_ledger(dir)
    var row = row_for(rows, "default", "fingerprint")
    assert_true(Bool(row), "the fingerprint row must be filed")
    assert_true(
        find_sub(row.value().detail, "dist512=0.0") >= 0,
        "the filed distance must be the recomputed value",
    )


def test_fingerprint_consistency_flags() raises:
    # G182: combo_flags cross-checks distance against
    # drift in all branches: drift 5e-07 cannot explain
    # dist512=300, so the row flags; drift 5.96e-07
    # with dist 0 does not.
    var rows = List[LedgerRow]()
    rows.append(
        LedgerRow(
            "s",
            "combo-x",
            "fingerprint",
            "MEASURED",
            "fp512=1;fp1022=2;dist512=300;dist1022=0;drift_max=5e-07",
        )
    )
    var flags = combo_flags(rows, "combo-x")
    assert_true(
        list_contains(flags, "NUMERICS-REVIEW"),
        "drift 5e-07 with dist512=300 must flag NUMERICS-REVIEW",
    )
    var rows2 = List[LedgerRow]()
    rows2.append(
        LedgerRow(
            "s",
            "combo-y",
            "fingerprint",
            "MEASURED",
            "fp512=1;fp1022=2;dist512=0;dist1022=0;drift_max=5.96e-07",
        )
    )
    var flags2 = combo_flags(rows2, "combo-y")
    assert_true(
        not list_contains(flags2, "NUMERICS-REVIEW"),
        "drift 5.96e-07 with dist 0 must not flag",
    )


def test_record_golden_three_prompts() raises:
    # G185 + G061 at the runner seam: a golden record
    # files only with all three prompts' observed
    # first-8s and full provenance; a missing prompt
    # refuses tuner_bad_args and a caller verdict that
    # disagrees with the recomputation refuses
    # tuner_record_mismatch.
    var dir = SCRATCH + "/ledger6"
    var prov = String(
        ";commit="
        + PROV_COMMIT
        + ";executor=tests/server_proof_gpu_generate.mojo (teacher-forced gate)"
        + ";log_sha256="
        + PROV_SHA
    )
    var observed = String(
        "observed_factual_capital=13796,26,1573,373,290,2167,26899,1212"
        + ";observed_factual_science=465,30,59,26,2473,2406,290,220"
        + ";observed_factual_history=71559,90930,26,2055,812,290,89311,323"
    )
    var err = _record_error(
        _record_opts(dir, "golden", "PASS", observed + prov)
    )
    assert_true(err == "", "a three-prompt golden record must file, got " + err)
    var dir2 = SCRATCH + "/ledger7"
    var partial = String(
        "observed_factual_capital=13796,26,1573,373,290,2167,26899,1212"
        + ";observed_factual_science=465,30,59,26,2473,2406,290,220"
    )
    err = _record_error(_record_opts(dir2, "golden", "PASS", partial + prov))
    assert_true(
        err.startswith("tuner_bad_args"),
        "a missing prompt must refuse tuner_bad_args, got " + err,
    )
    var dir3 = SCRATCH + "/ledger8"
    err = _record_error(
        _record_opts(dir3, "golden", "GOLDEN_FAIL", observed + prov)
    )
    assert_true(
        err.startswith("tuner_record_mismatch"),
        "a caller verdict against the recomputation must refuse, got " + err,
    )


def test_stage_executor_unwired_strings() raises:
    # G060: the three stages name the unwired string
    # until a shapes executor exists; the wired stages
    # keep their executors.
    var unwired = "unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
    assert_true(stage_executor("prefill") == unwired, "prefill must read unwired")
    assert_true(
        stage_executor("long_context") == unwired,
        "long_context must read unwired",
    )
    assert_true(
        stage_executor("fingerprint") == unwired,
        "fingerprint must read unwired",
    )
    assert_true(
        find_sub(stage_executor("decode"), "in-tree timing executor") >= 0,
        "decode keeps its wired executor",
    )
    assert_true(
        find_sub(stage_executor("decode_attn"), "server_proof_decode_price9") >= 0,
        "decode_attn keeps its wired executor",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
