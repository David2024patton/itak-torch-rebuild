# test_dispatch.mojo - Wave H3: the tuned dispatch table.
#
# Host proofs for src/dispatch/table.mojo, no device:
#   - batch classes split at the evidence boundaries
#     (decode 1; verify band 2..11 under the batch-12
#     kernel-family switch the RAD study documented;
#     batched 12 and up);
#   - the seeded table resolves every seeded key to its
#     measured variant, with its citation attached;
#   - a MISS is loud: the decision carries the alarm line
#     naming the key and the fallback (the AITER 8 percent
#     lesson: a silent miss is the failure mode);
#   - wave32 is a recorded loser: never selected by
#     resolve, and variant_decision names it a loser;
#   - the table is DATA: parsing an operator spec and
#     resolving against it changes dispatch with no
#     recompile, a malformed spec refuses by name, and an
#     operator row is never dressed as a measurement;
#   - the flag seam: apply_dispatch on the seeded table
#     turns on exactly the proven set (VDR, gate/up, the
#     mixed-V QKV pair, WMMA prefill and its wide tile),
#     forces an operator-set wave32 back off, honors an
#     explicit wide opt-out by falling back to the F2
#     resolution, and on an empty table changes nothing
#     at all.

from std.testing import TestSuite, assert_true, assert_false, assert_equal

from config import (
    DispatchKnobs,
    EngineConfig,
    KernelsKnobs,
    ModelKnobs,
    PrefillKnobs,
)
from dispatch.table import (
    ARCH_GFX1100,
    SITE_DECODE_FFN_PAIR,
    SITE_DECODE_GEMV,
    SITE_DECODE_QKV,
    SITE_PREFILL_GEMM,
    SITE_SPEC_VERIFY,
    SITE_SPEC_VERIFY_RESIDENCY,
    SHAPE_ANY,
    SHAPE_PREFILL_512,
    SHAPE_PREFILL_1022,
    SHAPE_ROW,
    VARIANT_FUSE_GATE_UP,
    VARIANT_FUSE_QKV_MIXED_V,
    VARIANT_VDR,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    VARIANT_DEQUANT_F16,
    VARIANT_DEQUANT_F16_BIG,
    VARIANT_DEQUANT_F16_FAST,
    VARIANT_DEQUANT_F16_DBUF,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_PREFILL_RESIDENT,
    VARIANT_PREFILL_KV_APPEND_BATCH,
    VARIANT_DEQUANT_F16_ARENA,
    VARIANT_VERIFY_RESIDENT,
    DispatchKey,
    DispatchTable,
    apply_dispatch,
    dispatched_flags,
    batch_class_of,
    empty_table,
    parse_dispatch_table,
    seeded_table,
    type_name_of,
)


def test_batch_classes() raises:
    assert_equal(batch_class_of(1), "b1")
    assert_equal(batch_class_of(2), "b2_11")
    assert_equal(batch_class_of(8), "b2_11")
    assert_equal(batch_class_of(11), "b2_11")
    assert_equal(batch_class_of(12), "b12p")
    assert_equal(batch_class_of(1022), "b12p")
    var refused = False
    try:
        _ = batch_class_of(0)
    except e:
        refused = String(e).startswith("dispatch_bad_batch")
    assert_true(refused)


def test_type_names() raises:
    assert_equal(type_name_of(12), "Q4_K")
    assert_equal(type_name_of(13), "Q5_K")
    assert_equal(type_name_of(14), "Q6_K")
    assert_equal(type_name_of(0), "F32")
    assert_equal(type_name_of(99), "type_99")


def test_seeded_decode_gemv_selects_vdr() raises:
    var table = seeded_table()
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        var d = table.resolve(
            DispatchKey(SITE_DECODE_GEMV, t, SHAPE_ROW, ARCH_GFX1100, "b1")
        )
        assert_true(d.hit)
        assert_false(d.loser)
        assert_equal(d.variant, VARIANT_VDR)
        assert_equal(
            d.citation, "bench/mojo-engine-wave-tuning-2026-11-29.md"
        )
        assert_equal(d.alarm, "")


def test_seeded_fusions_and_prefill() raises:
    var table = seeded_table()
    var dgu = table.resolve(
        DispatchKey(
            SITE_DECODE_FFN_PAIR, SHAPE_ANY, SHAPE_ANY, ARCH_GFX1100, "b1"
        )
    )
    assert_true(dgu.hit)
    assert_equal(dgu.variant, VARIANT_FUSE_GATE_UP)
    var dq = table.resolve(
        DispatchKey(SITE_DECODE_QKV, "Q4_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_true(dq.hit)
    assert_equal(dq.variant, VARIANT_FUSE_QKV_MIXED_V)
    # Prefill resolves to the wide tile at both measured
    # shapes (the dispatch-default wave's rows: wide beat
    # F2 at both in the 2026-11-30 card window).
    for shape in [SHAPE_PREFILL_512, SHAPE_PREFILL_1022]:
        var dw = table.resolve(
            DispatchKey(
                SITE_PREFILL_GEMM, "Q6_K", shape, ARCH_GFX1100, "b12p"
            )
        )
        assert_true(dw.hit)
        assert_equal(dw.variant, VARIANT_WMMA_WIDE)
        assert_equal(
            dw.citation, "bench/mojo-engine-wave-w1-tiles-2026-11-29.md"
        )
    # The F2 row is still in the table under the same
    # keys, reachable by name: it is the fallback the
    # explicit wide opt-out resolves to.
    var df2 = table.variant_decision(
        DispatchKey(
            SITE_PREFILL_GEMM, "Q6_K", SHAPE_PREFILL_1022, ARCH_GFX1100, "b12p"
        ),
        VARIANT_WMMA,
    )
    assert_true(df2.hit)
    assert_equal(df2.variant, VARIANT_WMMA)
    assert_equal(
        df2.citation, "bench/mojo-engine-wave-f2-2026-11-29.md"
    )
    var dv = table.resolve(
        DispatchKey(SITE_SPEC_VERIFY, "Q5_K", SHAPE_ROW, ARCH_GFX1100, "b2_11")
    )
    assert_true(dv.hit)
    assert_equal(dv.variant, "verify_gemv")


def test_miss_is_loud() raises:
    var table = seeded_table()
    var d = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q8_0", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_false(d.hit)
    assert_false(d.loser)
    assert_equal(d.variant, "reference")
    assert_true(d.alarm.startswith("dispatch_miss:"))
    assert_true("type=Q8_0" in d.alarm)
    assert_true("fallback=reference" in d.alarm)
    # An unmeasured arch misses too: no measurement, no entry.
    var d2 = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q4_K", SHAPE_ROW, "gfx1201", "b1")
    )
    assert_false(d2.hit)
    assert_true("arch=gfx1201" in d2.alarm)


def test_wave32_is_a_recorded_loser() raises:
    var table = seeded_table()
    var key = DispatchKey(
        SITE_DECODE_GEMV, "Q4_K", SHAPE_ROW, ARCH_GFX1100, "b1"
    )
    var d = table.variant_decision(key, VARIANT_WAVE32)
    assert_false(d.hit)
    assert_true(d.loser)
    assert_equal(d.variant, "reference")
    assert_true(d.alarm.startswith("dispatch_loser:"))
    assert_true("18.5 percent slower" in d.alarm)
    # And plain resolution of the key never lands on it.
    var plain = table.resolve(key)
    assert_true(plain.hit)
    assert_true(plain.variant != VARIANT_WAVE32)


def test_edited_table_changes_dispatch() raises:
    var spec = (
        "decode.gemv|Q4_K|row|gfx1100|b1|reference|1|1\n"
        "# a comment line\n"
        "\n"
        "decode.gemv|Q6_K|row|gfx1100|b1|vdr|1|0"
    )
    var table = parse_dispatch_table(spec)
    var d = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q4_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_true(d.hit)
    assert_equal(d.variant, "reference")
    assert_equal(d.citation, "operator table")
    var d2 = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q6_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_true(d2.hit)
    assert_equal(d2.variant, VARIANT_VDR)
    # A type the edited table does not carry now misses:
    # the edit, not the seed, is what dispatch follows.
    var d3 = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q5_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_false(d3.hit)


def test_bad_spec_refuses_by_name() raises:
    var refused = False
    try:
        _ = parse_dispatch_table("decode.gemv|Q4_K|row")
    except e:
        refused = String(e).startswith("dispatch_table_bad_entry")
    assert_true(refused)
    var refused2 = False
    try:
        _ = parse_dispatch_table(
            "decode.gemv|Q4_K|row|gfx1100|b1|vdr|yes|0"
        )
    except e:
        refused2 = String(e).startswith("dispatch_table_bad_entry")
    assert_true(refused2)


def test_bad_type_refuses_by_name() raises:
    # Cycle-3 fix G226 (S1-72 + S2E-F8): the parser
    # validates the tensor_type field like every other
    # enumerated field - an empty type refuses
    # dispatch_table_empty_type and a name outside the
    # keys vocabulary refuses dispatch_table_unknown_type,
    # both naming the line, instead of filing a dead row
    # that can never match a resolution key.
    var refused = False
    try:
        _ = parse_dispatch_table(
            "decode.gemv||row|gfx1100|b1|vdr|1|0"
        )
    except e:
        refused = String(e).startswith("dispatch_table_empty_type")
    assert_true(refused)
    var refused2 = False
    try:
        _ = parse_dispatch_table(
            "decode.gemv|Q6k|row|gfx1100|b1|vdr|1|0"
        )
    except e:
        refused2 = String(e).startswith("dispatch_table_unknown_type")
    assert_true(refused2)


def test_apply_dispatch_seeded() raises:
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.gemv_vdr)
    # Beat-It Wave 9: the gate/up pair resolves to the
    # separate VDR pair (the by-name variant ask), so the
    # fused launch stands OFF at the seeded resolution.
    assert_false(eff.fuse_gate_up)
    assert_true(eff.fuse_qkv)
    assert_true(eff.fuse_qkv_mixed_v)
    assert_true(eff.prefill_wmma)
    # Wide was never set by the operator, so the table's
    # wide rows resolve: prefill runs the wide tile.
    assert_true(eff.prefill_wmma_wide)
    # Beat-It Wave 1: the dequantize-once rows resolve by
    # name ahead of the wide story (never opted out here).
    assert_true(eff.prefill_dequant_f16)
    # Beat-It Wave 2: the big-tile rows resolve by name
    # ahead of the dequant rows, with their route.
    assert_true(eff.prefill_dequant_f16_big)
    # The operator asked for wave32; the table's loser
    # verdict forces it back off, with the decision kept.
    assert_false(eff.gemv_wave32)
    var saw_loser = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].loser:
            saw_loser = True
    assert_true(saw_loser)


def test_apply_dispatch_wide_opt_out_falls_back_to_f2() raises:
    # The precedence rule: an explicit
    # MOJO_ENGINE_PREFILL_WMMA_WIDE=0 (set, value False)
    # opts out of the table's wide rows by name, and
    # prefill falls back to the F2 resolution.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_true(eff.prefill_wmma)
    assert_false(eff.prefill_wmma_wide)
    var saw_f2 = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].hit and eff.decisions[i].variant == VARIANT_WMMA:
            saw_f2 = True
    assert_true(saw_f2)


def test_apply_dispatch_operator_wide_stands() raises:
    # An operator-set wide=True stands as set, and the
    # seam keeps the pair constructible (wide implies
    # the WMMA path it is a variant of).
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_wmma_wide)
    assert_true(eff.prefill_wmma)


def test_apply_dispatch_dequant_opt_out_restores_wide() raises:
    # Beat-It Wave 1 precedence: an explicit
    # MOJO_ENGINE_PREFILL_DEQUANT_F16=0 (set, value False)
    # opts out of the dequantize-once rows by name; the
    # variant is never asked and prefill resolves to the
    # wide rows exactly as before the promotion.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16)
    assert_true(eff.prefill_wmma)
    assert_true(eff.prefill_wmma_wide)
    for i in range(len(eff.decisions)):
        assert_true(eff.decisions[i].variant != VARIANT_DEQUANT_F16)


def test_apply_dispatch_dequant_operator_set_stands() raises:
    # An operator-set dequantize-once flag stands even
    # against a table with no rows for it (the floor rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_dequant_f16)
    var eff_unset = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_false(eff_unset.prefill_dequant_f16)


def _big_operator_table() raises -> DispatchTable:
    # An operator table carrying the big-tile variant at
    # both prefill shapes plus its dequant route rows:
    # the shape an operator spec takes once the variant
    # exists (the seeded rows land with the promotion).
    var spec = String(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_big|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_big|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_big_resolves_with_its_route() raises:
    # Beat-It Wave 2 precedence: the big variant is asked
    # by name ahead of dequant_f16; a hit stands BOTH the
    # variant and its route flag.
    var table = _big_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_big_opt_out_falls_back_to_dequant() raises:
    # An explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0
    # (set, value False) opts out of the big rows by
    # name; the wave-1 dequant resolution still stands.
    var table = _big_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_DEQUANT_F16_BIG
        )


def test_apply_dispatch_big_blocked_by_dequant_opt_out() raises:
    # The dequant opt-out blocks the big variant too,
    # even when the operator set big=True by hand: big
    # never engages without its route.
    var table = _big_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    )
    assert_false(eff.prefill_dequant_f16_big)
    assert_false(eff.prefill_dequant_f16)


def test_apply_dispatch_big_operator_set_stands() raises:
    # An operator-set big flag stands against a table
    # with no rows for it (the floor rule), with its
    # route flag standing beside it.
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)


def _fast_operator_table() raises -> DispatchTable:
    # An operator table carrying the fast variant at
    # both prefill shapes plus its dequant route rows
    # and the big rows: the shape an operator spec
    # takes once the variant exists (the seeded rows
    # land with the promotion).
    var spec = String(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_big|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_big|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_fast|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_fast|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_fast_resolves_with_its_route() raises:
    # Beat-It Wave 3 precedence: the fast variant is
    # asked by name ahead of big and dequant_f16; a hit
    # stands the variant AND its route flag, and it
    # composes with the big variant (both stand).
    var table = _fast_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_fast_opt_out_falls_back() raises:
    # An explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0
    # (set, value False) opts out of the fast rows by
    # name; the big and wave-1 resolutions still stand.
    var table = _fast_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_DEQUANT_F16_FAST
        )


def test_apply_dispatch_fast_blocked_by_dequant_opt_out() raises:
    # The dequant opt-out blocks the fast variant too,
    # even when the operator set fast=True by hand:
    # fast never engages without its route.
    var table = _fast_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        True,
    )
    assert_false(eff.prefill_dequant_f16_fast)
    assert_false(eff.prefill_dequant_f16)


def test_apply_dispatch_fast_operator_set_stands() raises:
    # An operator-set fast flag stands against a table
    # with no rows for it (the floor rule), with its
    # route flag standing beside it.
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_seeded_fast_resolves() raises:
    # Beat-It Wave 3 promotion: the seeded table
    # carries the dequant_f16_fast rows, so the seeded
    # resolution stands the fast variant (with the big
    # variant and the route) at both prefill shapes.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16_big)


def _dbuf_operator_table() raises -> DispatchTable:
    # An operator table carrying the dbuf variant at
    # both prefill shapes plus its kernel, pass, and
    # route rows: the shape an operator spec takes once
    # the variant exists (the seeded rows land with the
    # promotion).
    var spec = String(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_big|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_big|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_fast|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_fast|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_dbuf|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_dbuf|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_dbuf_resolves_with_its_route() raises:
    # Beat-It Wave 4 precedence: the dbuf variant is
    # asked by name ahead of fast and big; a hit stands
    # the variant AND its kernel flag AND its route
    # flag, and it composes with the fast variant (both
    # stand).
    var table = _dbuf_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_dbuf)
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_dbuf_opt_out_falls_back() raises:
    # An explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF
    # =0 (set, value False) opts out of the dbuf rows
    # by name; the fast, big, and wave-1 resolutions
    # still stand, and no dbuf decision is recorded.
    var table = _dbuf_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16_dbuf)
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_DEQUANT_F16_DBUF
        )


def test_apply_dispatch_dbuf_blocked_by_dequant_opt_out() raises:
    # The dequant opt-out blocks the dbuf variant too,
    # even when the operator set dbuf=True by hand:
    # dbuf never engages without its route.
    var table = _dbuf_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_false(eff.prefill_dequant_f16_dbuf)
    assert_false(eff.prefill_dequant_f16)


def test_apply_dispatch_dbuf_blocked_by_big_opt_out() raises:
    # The big opt-out blocks the dbuf variant too, even
    # when the operator set dbuf=True by hand: dbuf is
    # the big kernel's variant and never engages
    # without its kernel. The fast pass and the route
    # still resolve.
    var table = _dbuf_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        True,
    )
    assert_false(eff.prefill_dequant_f16_dbuf)
    assert_false(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_dbuf_operator_set_stands() raises:
    # An operator-set dbuf flag stands against a table
    # with no rows for it (the floor rule), with its
    # kernel flag and its route flag standing beside
    # it.
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_dequant_f16_dbuf)
    assert_true(eff.prefill_dequant_f16_big)
    assert_true(eff.prefill_dequant_f16)


def test_apply_dispatch_seeded_dbuf_resolves() raises:
    # Beat-It Wave 4 promotion: the seeded table
    # carries the dequant_f16_dbuf rows, so the seeded
    # resolution stands the dbuf variant (with the big
    # variant, the fast variant, and the route) at both
    # prefill shapes.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_dbuf)
    assert_true(eff.prefill_dequant_f16_fast)
    assert_true(eff.prefill_dequant_f16_big)


def test_apply_dispatch_empty_table_changes_nothing() raises:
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
    assert_false(eff.gemv_wave32)
    assert_true(eff.fuse_gate_up)
    assert_false(eff.fuse_qkv)
    assert_false(eff.fuse_qkv_mixed_v)
    assert_true(eff.gemv_vdr)
    assert_false(eff.prefill_wmma)
    assert_false(eff.prefill_wmma_wide)
    # Every decision is a loud miss on the empty table.
    assert_true(len(eff.decisions) > 0)
    for i in range(len(eff.decisions)):
        assert_false(eff.decisions[i].hit)
        assert_true(
            eff.decisions[i].alarm.startswith("dispatch_miss:")
        )


def test_apply_dispatch_pass_through_decisions() raises:
    # Cycle-3 fix G224 (S3-F24): the three pass-through
    # knobs (fuse_qkv_vdr, gemm_blockdecode,
    # prefill_wmma_hdrcache) produce explicit decision
    # entries naming the routes they feed, and a planted
    # miss on the empty table stands in the decisions
    # with its alarm (the alarm is also emitted on the
    # diag seam before apply_dispatch returns).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        fuse_qkv_vdr=True,
        gemm_blockdecode=True,
        prefill_wmma_hdrcache=True,
    )
    assert_true(eff.fuse_qkv_vdr)
    assert_true(eff.gemm_blockdecode)
    assert_true(eff.prefill_wmma_hdrcache)
    var saw_qkv_vdr = False
    var saw_blockdecode = False
    var saw_hdrcache = False
    var saw_miss = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == "fuse_qkv_vdr":
            saw_qkv_vdr = True
        if eff.decisions[i].variant == "gemm_blockdecode":
            saw_blockdecode = True
        if eff.decisions[i].variant == "prefill_wmma_hdrcache":
            saw_hdrcache = True
        if eff.decisions[i].alarm.startswith("dispatch_miss:"):
            saw_miss = True
    assert_true(saw_qkv_vdr)
    assert_true(saw_blockdecode)
    assert_true(saw_hdrcache)
    assert_true(saw_miss)


def test_dispatched_flags_off_is_identity() raises:
    # Feature explicitly off (the reversal setting, since
    # the 2026-11-30 promotion made dispatch default-on):
    # the config's flags come back untouched and no
    # resolution ran at all. This is the host proof that
    # the off path cannot change a single launch.
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(
            gemv_wave32=True,
            fuse_gate_up=True,
            gemv_vdr=False,
        ),
        prefill=PrefillKnobs(wmma=True),
        dispatch=DispatchKnobs(tuned_dispatch=False),
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_wave32)
    assert_true(eff.fuse_gate_up)
    assert_false(eff.fuse_qkv)
    assert_false(eff.gemv_vdr)
    assert_true(eff.prefill_wmma)
    assert_equal(len(eff.decisions), 0)


def test_dispatched_flags_on_applies_seeded() raises:
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        dispatch=DispatchKnobs(tuned_dispatch=True),
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_vdr)
    # Beat-It Wave 9: the seeded resolution runs the
    # gate/up pair as two separate VDR launches.
    assert_false(eff.fuse_gate_up)
    assert_true(eff.fuse_qkv)
    assert_true(eff.fuse_qkv_mixed_v)
    assert_true(eff.prefill_wmma)
    assert_true(eff.prefill_wmma_wide)
    assert_true(len(eff.decisions) > 0)


def test_wave9_gate_up_opt_out_reads_back_the_fused_route() raises:
    # Beat-It Wave 9's named opt-out: an operator who
    # explicitly set MOJO_ENGINE_FUSE_GATE_UP=1 (the
    # config carries the _set record) keeps the fused
    # launch under tuned dispatch - the by-name variant
    # ask never runs, and the pair's decision is the
    # fused row's hit, exactly the pre-wave resolution.
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(fuse_gate_up=True, fuse_gate_up_set=True),
        dispatch=DispatchKnobs(tuned_dispatch=True),
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.fuse_gate_up)
    var saw_fused = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == String("fuse_gate_up"):
            assert_true(eff.decisions[i].hit)
            saw_fused = True
        assert_true(
            eff.decisions[i].variant != String("gate_up_separate_vdr")
        )
    assert_true(saw_fused)
    # And the default resolution's pair decision is the
    # by-name variant hit (the promotion's other side).
    var cfg2 = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    var eff2 = dispatched_flags(cfg2)
    assert_false(eff2.fuse_gate_up)
    var saw_separate = False
    for i in range(len(eff2.decisions)):
        if eff2.decisions[i].variant == String("gate_up_separate_vdr"):
            assert_true(eff2.decisions[i].hit)
            saw_separate = True
    assert_true(saw_separate)


def test_wave11_q5k_hoist_resolution() raises:
    # Beat-It Wave 11: the hoisted-header Q5_K variant is
    # asked by name at the Q5_K decode GEMV key, only
    # when the VDR route stands. An operator table that
    # carries the row promotes the head; the seeded
    # table (no row until the card proof lands) does not.
    var spec = String(
        "decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|q5k_vdr_hoist|1|0\n"
        "decode.gemv|Q6_K|row|gfx1100|b1|vdr|1|0"
    )
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        dispatch=DispatchKnobs(table_spec=spec),
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_vdr)
    assert_true(eff.gemv_q5k_hoist)
    var saw_hoist = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == String("q5k_vdr_hoist"):
            assert_true(eff.decisions[i].hit)
            saw_hoist = True
    assert_true(saw_hoist)
    # The seeded table promotes the hoist variant on
    # the diagnosis window's card evidence (hoist_r2
    # 786.74 GB/s against the VDR kernel's 666.21 at
    # the head shape, HEAD_CMP 0 mismatches): the
    # default resolution now selects it.
    var cfg_seeded = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    var eff_seeded = dispatched_flags(cfg_seeded)
    assert_true(eff_seeded.gemv_vdr)
    assert_true(eff_seeded.gemv_q5k_hoist)
    var saw_seeded = False
    for i in range(len(eff_seeded.decisions)):
        if eff_seeded.decisions[i].variant == String("q5k_vdr_hoist"):
            assert_true(eff_seeded.decisions[i].hit)
            saw_seeded = True
    assert_true(saw_seeded)
    # The variant is a variant OF the VDR route: with
    # the VDR rows absent the ask never runs, even with
    # the hoist row present.
    var cfg_novdr = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        dispatch=DispatchKnobs(
            table_spec="decode.gemv|Q5_K|row|gfx1100|b1|q5k_vdr_hoist|1|0"
        ),
    )
    var eff_novdr = dispatched_flags(cfg_novdr)
    assert_false(eff_novdr.gemv_vdr)
    assert_false(eff_novdr.gemv_q5k_hoist)


def test_wave11_q5k_hoist_opt_out_and_operator_positions() raises:
    # Beat-It Wave 11's named opt-out: an operator who
    # explicitly set MOJO_ENGINE_GEMV_Q5K_HOIST=0 (the
    # config carries the _set record) vetoes the table's
    # promotion - the by-name ask never runs and the
    # head resolves to the plain VDR kernel. An
    # operator-set True stands as set under the seeded
    # table as well (the promotion agrees with it).
    var spec = String(
        "decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|q5k_vdr_hoist|1|0\n"
        "decode.gemv|Q6_K|row|gfx1100|b1|vdr|1|0"
    )
    var cfg_out = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(
            gemv_q5k_hoist=False, gemv_q5k_hoist_set=True
        ),
        dispatch=DispatchKnobs(table_spec=spec),
    )
    var eff_out = dispatched_flags(cfg_out)
    assert_true(eff_out.gemv_vdr)
    assert_false(eff_out.gemv_q5k_hoist)
    for i in range(len(eff_out.decisions)):
        assert_true(
            eff_out.decisions[i].variant != String("q5k_vdr_hoist")
        )
    var cfg_on = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(
            gemv_q5k_hoist=True, gemv_q5k_hoist_set=True
        ),
    )
    var eff_on = dispatched_flags(cfg_on)
    assert_true(eff_on.gemv_q5k_hoist)
    # Feature off: the config value passes through
    # untouched, with no decisions at all.
    var cfg_off = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q5k_hoist=True),
        dispatch=DispatchKnobs(tuned_dispatch=False),
    )
    var eff_off = dispatched_flags(cfg_off)
    assert_true(eff_off.gemv_q5k_hoist)
    assert_equal(len(eff_off.decisions), 0)


def test_q6k_r2_knob_gated_resolution() raises:
    # Critic cycle-1 lane (group L172): the Q6_K r2
    # variant is asked by name at the Q6_K decode GEMV
    # key only when the VDR route stands AND the
    # operator's MOJO_ENGINE_GEMV_Q6K_R2 knob is on.
    # The seeded table carries the row as data; the
    # default resolution never asks, so the default is
    # launch-for-launch the standing route.
    var cfg_default = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    var eff_default = dispatched_flags(cfg_default)
    assert_true(eff_default.gemv_vdr)
    assert_false(eff_default.gemv_q6k_r2)
    for i in range(len(eff_default.decisions)):
        assert_true(
            eff_default.decisions[i].variant != String("q6k_vdr_r2")
        )
    # Knob on under the seeded table: the ask runs, the
    # row hits, the flag stands with its decision.
    var cfg_on = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q6k_r2=True, gemv_q6k_r2_set=True),
    )
    var eff_on = dispatched_flags(cfg_on)
    assert_true(eff_on.gemv_q6k_r2)
    var saw_r2 = False
    for i in range(len(eff_on.decisions)):
        if eff_on.decisions[i].variant == String("q6k_vdr_r2"):
            assert_true(eff_on.decisions[i].hit)
            saw_r2 = True
    assert_true(saw_r2)
    # Knob explicitly 0: the named opt-out; the ask
    # never runs and the flag stays off.
    var cfg_out = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q6k_r2=False, gemv_q6k_r2_set=True),
    )
    var eff_out = dispatched_flags(cfg_out)
    assert_false(eff_out.gemv_q6k_r2)
    for i in range(len(eff_out.decisions)):
        assert_true(
            eff_out.decisions[i].variant != String("q6k_vdr_r2")
        )
    # The variant is a variant OF the VDR route: with
    # the VDR rows absent the ask never runs, even with
    # the knob on and the r2 row present.
    var cfg_novdr = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q6k_r2=True, gemv_q6k_r2_set=True),
        dispatch=DispatchKnobs(
            table_spec="decode.gemv|Q6_K|row|gfx1100|b1|q6k_vdr_r2|1|1"
        ),
    )
    var eff_novdr = dispatched_flags(cfg_novdr)
    assert_false(eff_novdr.gemv_vdr)
    # The knob itself stands (the operator floor), but
    # the launch branch requires the VDR route beside
    # it, so with no VDR rows the r2 kernel can never
    # launch: the variant is inert without its route.
    assert_true(eff_novdr.gemv_q6k_r2)
    # A loser row vetoes the knob: the flag is forced
    # back off and the loser decision is recorded.
    var spec_loser = String(
        "decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q6_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q6_K|row|gfx1100|b1|q6k_vdr_r2|0|1"
    )
    var cfg_loser = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q6k_r2=True, gemv_q6k_r2_set=True),
        dispatch=DispatchKnobs(table_spec=spec_loser),
    )
    var eff_loser = dispatched_flags(cfg_loser)
    assert_true(eff_loser.gemv_vdr)
    assert_false(eff_loser.gemv_q6k_r2)
    var saw_loser = False
    for i in range(len(eff_loser.decisions)):
        if eff_loser.decisions[i].loser:
            saw_loser = True
    assert_true(saw_loser)
    # Feature off: the config value passes through
    # untouched, with no decisions at all.
    var cfg_off = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_q6k_r2=True),
        dispatch=DispatchKnobs(tuned_dispatch=False),
    )
    var eff_off = dispatched_flags(cfg_off)
    assert_true(eff_off.gemv_q6k_r2)
    assert_equal(len(eff_off.decisions), 0)


def test_default_config_resolves_exactly_the_proven_set() raises:
    # The promotion proof (dispatch-default wave): a
    # config carrying NO operator choices at all - every
    # knob at its default, which since 2026-11-30 means
    # tuned_dispatch on and the seeded table in force -
    # resolves to exactly the card-proven set, and every
    # exercised key hits: no miss, no loser, no alarm.
    var cfg = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    assert_true(cfg.dispatch.tuned_dispatch)
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_vdr)
    # Beat-It Wave 9 promotion: the separate VDR gate/up
    # pair is part of the proven set a default config
    # resolves (fuse_gate_up stands OFF, and the pair's
    # decision below is the by-name variant hit).
    assert_false(eff.fuse_gate_up)
    assert_true(eff.fuse_qkv)
    assert_true(eff.fuse_qkv_mixed_v)
    assert_true(eff.prefill_wmma)
    assert_true(eff.prefill_wmma_wide)
    # Beat-It Wave 1 promotion: the dequantize-once rows
    # are part of the proven set a default config resolves.
    assert_true(eff.prefill_dequant_f16)
    assert_false(eff.gemv_wave32)
    # Beat-It Wave 2 promotion: the big-tile rows are
    # part of the proven set too - the variant resolves
    # by name at both shapes, with its route.
    assert_true(eff.prefill_dequant_f16_big)
    # Beat-It Wave 3 promotion: the fast rows are part
    # of the proven set too - the variant resolves by
    # name at both shapes, with its route.
    assert_true(eff.prefill_dequant_f16_fast)
    # Beat-It Wave 4 promotion: the dbuf rows are part
    # of the proven set too - the variant resolves by
    # name at both shapes, with its kernel and route.
    assert_true(eff.prefill_dequant_f16_dbuf)
    # Beat-It Wave 5 promotion: the attn_gqa rows are
    # part of the proven set too - the variant
    # resolves by name at both shapes.
    assert_true(eff.prefill_attn_gqa)
    # Beat-It Wave 6 promotion: the resident rows are
    # part of the proven set too - the variant resolves
    # by name at both shapes, with its route.
    assert_true(eff.prefill_resident)
    # Beat-It Wave 7 promotion: the batched KV
    # append rows are part of the proven set too -
    # the variant resolves by name at both shapes.
    assert_true(eff.prefill_kv_append_batch)
    # Beat-It Wave 8 promotion: the arena rows are
    # part of the proven set too - the variant resolves
    # by name at both shapes, with its route.
    assert_true(eff.prefill_dequant_f16_arena)
    # Beat-It Wave 10 promotion: the resident verify
    # row is part of the proven set too - the variant
    # resolves by name at its one shape-independent
    # ask, with its route.
    assert_true(eff.verify_resident)
    # Beat-It Wave 11 promotion: the Q5_K head variant
    # row is part of the proven set too - the variant
    # resolves by name at the decode.gemv Q5_K row ask,
    # with the VDR route standing under it.
    assert_true(eff.gemv_q5k_hoist)
    # Beat-It Wave 12 promotion (landed 2026-12-02
    # under David's grant of the gate's second named
    # exception): the split-dot rows are part of the
    # proven set too - the variant resolves by name
    # at both shapes, with the grouped route standing
    # under it.
    assert_true(eff.prefill_attn_gqa_splitdot)
    # 3 GEMV + 1 head GEMV variant ask (Beat-It Wave
    # 11) + 1 FFN pair + 2 QKV + 20 prefill asks (the
    # dbuf variant ask, the attn_gqa variant ask, the
    # split-dot variant ask (Beat-It Wave 12), the
    # resident variant ask, the kv_append_batch variant
    # ask, the arena variant ask, the fast variant ask,
    # the big variant ask, the dequant variant ask, and
    # the wide/F2 ask per shape) + 1 verify residency
    # ask (Beat-It Wave 10).
    assert_equal(len(eff.decisions), 28)
    for i in range(len(eff.decisions)):
        assert_true(eff.decisions[i].hit)
        assert_false(eff.decisions[i].loser)
        assert_equal(eff.decisions[i].alarm, String(""))
    # The spec verify key, exercised directly: the table
    # resolves it to the verify GEMV class with its byte
    # identity claim, as before this wave.
    var table = seeded_table()
    var dv = table.resolve(
        DispatchKey(
            SITE_SPEC_VERIFY, "Q4_K", SHAPE_ROW, ARCH_GFX1100, "b2_11"
        )
    )
    assert_true(dv.hit)
    assert_equal(dv.variant, "verify_gemv")
    assert_true(
        dv.citation == "bench/mojo-engine-wave-spec-2026-11-29.md"
    )


def test_default_on_reversal_restores_prior_behavior() raises:
    # The reversal proof: the same default-shaped config
    # with the one reversal setting (tuned_dispatch off)
    # returns every flag exactly as configured - the wide
    # flag included - and runs zero resolutions. This is
    # the pre-promotion behavior, launch-for-launch.
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(
            gemv_wave32=True,
            fuse_gate_up=False,
            gemv_vdr=True,
        ),
        prefill=PrefillKnobs(wmma=True, wmma_wide=True),
        dispatch=DispatchKnobs(tuned_dispatch=False),
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_wave32)
    assert_false(eff.fuse_gate_up)
    assert_false(eff.fuse_qkv)
    assert_false(eff.fuse_qkv_mixed_v)
    assert_true(eff.gemv_vdr)
    assert_true(eff.prefill_wmma)
    assert_true(eff.prefill_wmma_wide)
    assert_equal(len(eff.decisions), 0)


def test_alarms_still_fire_under_default_on() raises:
    # Default-on does not mute the alarms: with an
    # operator table that lacks the exercised keys, the
    # resolutions miss LOUDLY (the alarm line names the
    # key and the fallback) and the table sets nothing.
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        dispatch=DispatchKnobs(
            table_spec="decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0"
        ),
    )
    assert_true(cfg.dispatch.tuned_dispatch)
    var eff = dispatched_flags(cfg)
    assert_false(eff.gemv_vdr)
    assert_false(eff.fuse_gate_up)
    assert_false(eff.fuse_qkv)
    assert_false(eff.prefill_wmma)
    assert_false(eff.prefill_wmma_wide)
    var saw_miss = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].alarm.startswith("dispatch_miss:"):
            saw_miss = True
    assert_true(saw_miss)
    # And the loser alarm: an operator table recording
    # wave32 as a loser forces an operator-set wave32
    # back off, by name, under default-on too.
    var cfg2 = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        kernels=KernelsKnobs(gemv_wave32=True),
        dispatch=DispatchKnobs(
            table_spec="decode.gemv|Q4_K|row|gfx1100|b1|wave32|0|0"
        ),
    )
    var eff2 = dispatched_flags(cfg2)
    assert_false(eff2.gemv_wave32)
    var saw_loser = False
    for i in range(len(eff2.decisions)):
        if eff2.decisions[i].loser:
            assert_true(
                eff2.decisions[i].alarm.startswith("dispatch_loser:")
            )
            saw_loser = True
    assert_true(saw_loser)


def test_wave32_rows_stay_unselectable() raises:
    # The recorded loser stays recorded: every wave32 row
    # in the seeded table is selectable=0, so no edit of
    # resolution order can ever select it.
    var table = seeded_table()
    var wave32_rows = 0
    for i in range(len(table.entries)):
        if table.entries[i].variant == VARIANT_WAVE32:
            wave32_rows += 1
            assert_false(table.entries[i].selectable)
    assert_equal(wave32_rows, 3)


def test_dispatched_flags_bad_spec_refuses_by_name() raises:
    var cfg = EngineConfig(
        ModelKnobs("m.gguf", 1024, 1000),
        dispatch=DispatchKnobs(
            tuned_dispatch=True,
            table_spec="not|a|table",
        ),
    )
    var refused = False
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e).startswith("dispatch_table_bad_entry")
    assert_true(refused)



def _gqa_operator_table() raises -> DispatchTable:
    # An operator table carrying the attn_gqa variant
    # at both prefill shapes: the shape an operator
    # spec takes once the variant exists (the seeded
    # rows land with the promotion).
    var spec = String(
        "prefill.attention|any|tokens_512|gfx1100|b12p"
        "|attn_gqa|1|0\n"
        "prefill.attention|any|tokens_1022plus|gfx1100|b12p"
        "|attn_gqa|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_attn_gqa_resolves() raises:
    # Beat-It Wave 5: the attn_gqa variant is asked by
    # name at both prefill shapes; a hit stands the
    # flag, and the decisions record both hits.
    var table = _gqa_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_attn_gqa)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_ATTN_GQA:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_attn_gqa_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_ATTN_GQA=0 (set,
    # value False) opts out of the attn_gqa rows by
    # name: the flag stays off and no attn_gqa decision
    # is recorded at all.
    var table = _gqa_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_attn_gqa)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_ATTN_GQA
        )
        assert_true(
            eff.decisions[i].alarm.find("variant=attn_gqa") == -1
        )


def test_apply_dispatch_attn_gqa_seeded_resolves() raises:
    # Beat-It Wave 5 promotion (dispatch C5): the
    # seeded table carries the attn_gqa rows, so the
    # asks at both shapes HIT by name and the flag
    # stands. (At C3 this test pinned the same asks
    # as loud misses; the card proof flipped it.)
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_attn_gqa)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_ATTN_GQA:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_attn_gqa_operator_set_stands() raises:
    # An operator-set attn_gqa flag stands against a
    # table with no rows for it (the floor rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_attn_gqa)


def _splitdot_operator_table() raises -> DispatchTable:
    # An operator table carrying the split-dot variant
    # at both prefill shapes: the operator-table shape
    # of the variant's rows (the seeded table carries
    # the same rows since the 2026-12-02 landing).
    var spec = String(
        "prefill.attention|any|tokens_512|gfx1100|b12p"
        "|attn_gqa_splitdot|1|0\n"
        "prefill.attention|any|tokens_1022plus|gfx1100|b12p"
        "|attn_gqa_splitdot|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_attn_gqa_splitdot_resolves() raises:
    # Beat-It Wave 12: an operator table that rows the
    # split-dot variant wakes the ask; a hit
    # stands the split-dot flag AND the grouped flag
    # beside it, and the decisions record both hits.
    var table = _splitdot_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_attn_gqa_splitdot)
    assert_true(eff.prefill_attn_gqa)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_ATTN_GQA_SPLITDOT:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_attn_gqa_splitdot_seeded() raises:
    # The wave-12 landing (David's grant of the gate's
    # second named exception, 2026-12-02): the seeded
    # table carries the split-dot rows at both prefill
    # shapes, selectable and honestly not identity,
    # and a default config resolves the flag on with
    # both hits recorded beside the grouped flag.
    var table = seeded_table()
    var rows = 0
    for i in range(len(table.entries)):
        if table.entries[i].variant == VARIANT_ATTN_GQA_SPLITDOT:
            rows += 1
            assert_true(table.entries[i].selectable)
            assert_false(table.entries[i].identity)
    assert_equal(rows, 2)
    var cfg = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    var eff = dispatched_flags(cfg)
    assert_true(eff.prefill_attn_gqa_splitdot)
    assert_true(eff.prefill_attn_gqa)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_ATTN_GQA_SPLITDOT:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_attn_gqa_splitdot_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT=0
    # (set, value False) vetoes the operator rows by
    # name: the flag stays off and no split-dot
    # decision is recorded at all.
    var table = _splitdot_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        prefill_attn_gqa_splitdot=False,
        prefill_attn_gqa_splitdot_set=True,
    )
    assert_false(eff.prefill_attn_gqa_splitdot)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_ATTN_GQA_SPLITDOT
        )


def test_apply_dispatch_attn_gqa_splitdot_blocked_by_gqa_opt_out() raises:
    # An explicit opt-out of the grouped route vetoes
    # the split-dot rows too: the restructure never
    # engages where its base route was refused.
    var table = _splitdot_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        prefill_attn_gqa=False,
        prefill_attn_gqa_set=True,
    )
    assert_false(eff.prefill_attn_gqa_splitdot)
    assert_false(eff.prefill_attn_gqa)


def test_apply_dispatch_attn_gqa_splitdot_operator_set_stands() raises:
    # An operator-set split-dot flag stands against a
    # table with no rows for it (the floor rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        prefill_attn_gqa_splitdot=True,
        prefill_attn_gqa_splitdot_set=True,
    )
    assert_true(eff.prefill_attn_gqa_splitdot)


def _resident_operator_table() raises -> DispatchTable:
    # An operator table carrying the prefill_resident
    # variant at both prefill shapes: the shape an
    # operator spec takes once the variant exists (the
    # seeded rows land with the promotion).
    var spec = String(
        "prefill.residency|any|tokens_512|gfx1100|b12p"
        "|prefill_resident|1|0\n"
        "prefill.residency|any|tokens_1022plus|gfx1100|b12p"
        "|prefill_resident|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_resident_resolves() raises:
    # Beat-It Wave 6: the prefill_resident variant is
    # asked by name at both prefill shapes; a hit
    # stands the flag, and the decisions record both
    # hits.
    var table = _resident_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_resident)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_PREFILL_RESIDENT:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_resident_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_RESIDENT=0 (set,
    # value False) opts out of the resident rows by
    # name: the flag stays off and no resident decision
    # is recorded at all.
    var table = _resident_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_resident)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_PREFILL_RESIDENT
        )
        assert_true(
            eff.decisions[i].alarm.find("variant=prefill_resident")
            == -1
        )


def test_apply_dispatch_resident_seeded_resolves() raises:
    # Beat-It Wave 6 promotion: the seeded table now
    # carries the prefill_resident rows (they landed
    # with the wave's card proof), so the default
    # resolution on the seeded table stands the flag
    # with two recorded hits and no misses.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_resident)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_PREFILL_RESIDENT:
            assert_true(eff.decisions[i].hit)
            hits += 1
        assert_true(
            eff.decisions[i].alarm.find("variant=prefill_resident")
            == -1
        )
    assert_equal(hits, 2)


def test_apply_dispatch_kv_append_batch_seeded_resolves() raises:
    # Beat-It Wave 7 promotion: the seeded table now
    # carries the prefill_kv_append_batch rows (they
    # landed with the wave's card proof), so the
    # default resolution on the seeded table stands
    # the flag with two recorded hits and no misses.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_kv_append_batch)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_PREFILL_KV_APPEND_BATCH:
            assert_true(eff.decisions[i].hit)
            hits += 1
        assert_true(
            eff.decisions[i].alarm.find(
                "variant=prefill_kv_append_batch"
            )
            == -1
        )
    assert_equal(hits, 2)


def test_apply_dispatch_resident_operator_set_stands() raises:
    # An operator-set resident flag stands against a
    # table with no rows for it (the floor rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_resident)


def _verify_resident_operator_table() raises -> DispatchTable:
    # An operator table carrying the verify_resident
    # variant at its one shape-independent key: the
    # shape an operator spec takes once the variant
    # exists (the seeded row lands with the promotion).
    var spec = String(
        "spec.verify_residency|any|any|gfx1100|b2_11"
        "|verify_resident|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_verify_resident_resolves() raises:
    # Beat-It Wave 10: the verify_resident variant is
    # asked by name once, at its shape-independent key;
    # a hit stands the flag, and the decisions record
    # the one hit.
    var table = _verify_resident_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.verify_resident)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_VERIFY_RESIDENT:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 1)


def test_apply_dispatch_verify_resident_opt_out() raises:
    # An explicit MOJO_ENGINE_SPEC_VERIFY_RESIDENT=0
    # (set, value False) opts out of the resident row
    # by name: the flag stays off and no verify
    # residency decision is recorded at all.
    var table = _verify_resident_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        verify_resident=False,
        verify_resident_set=True,
    )
    assert_false(eff.verify_resident)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_VERIFY_RESIDENT
        )
        assert_true(
            eff.decisions[i].alarm.find("variant=verify_resident")
            == -1
        )


def test_apply_dispatch_verify_resident_seeded_resolves() raises:
    # Beat-It Wave 10 promotion: the seeded table
    # carries the verify_resident row (it landed with
    # the wave's card proof), so the default resolution
    # on the seeded table stands the flag with one
    # recorded hit and no miss.
    var table = seeded_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.verify_resident)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_VERIFY_RESIDENT:
            assert_true(eff.decisions[i].hit)
            hits += 1
        assert_true(
            eff.decisions[i].alarm.find("variant=verify_resident")
            == -1
        )
    assert_equal(hits, 1)


def test_apply_dispatch_verify_resident_operator_set_stands() raises:
    # An operator-set verify_resident flag stands
    # against a table with no row for it (the floor
    # rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        verify_resident=True,
    )
    assert_true(eff.verify_resident)


def _kv_append_batch_operator_table() raises -> DispatchTable:
    # An operator table carrying the
    # prefill_kv_append_batch variant at both prefill
    # shapes: the shape an operator spec takes once the
    # variant exists (the seeded rows land with the
    # promotion).
    var spec = String(
        "prefill.kv_append|any|tokens_512|gfx1100|b12p"
        "|prefill_kv_append_batch|1|0\n"
        "prefill.kv_append|any|tokens_1022plus|gfx1100|b12p"
        "|prefill_kv_append_batch|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_kv_append_batch_resolves() raises:
    # Beat-It Wave 7: the prefill_kv_append_batch
    # variant is asked by name at both prefill shapes;
    # a hit stands the flag, and the decisions record
    # both hits.
    var table = _kv_append_batch_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_kv_append_batch)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_PREFILL_KV_APPEND_BATCH:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_seeded_table_resolves_dequant_f16_arena() raises:
    # The seeded table carries the arena rows (Beat-It
    # Wave 8 promotion): a default config resolves the
    # variant by name at both prefill shapes, its
    # citation is the wave-8 filing, and the flag
    # stands.
    var cfg = EngineConfig(ModelKnobs("m.gguf", 1024, 1000))
    var eff = dispatched_flags(cfg)
    assert_true(eff.prefill_dequant_f16_arena)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_DEQUANT_F16_ARENA:
            hits += 1
            assert_true(eff.decisions[i].hit)
            assert_true(
                eff.decisions[i].citation
                == "bench/mojo-engine-beat-it-prefill8-2026-12-01.md"
            )
    assert_equal(hits, 2)


def test_apply_dispatch_kv_append_batch_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_KV_APPEND_BATCH=0
    # (set, value False) opts out of the batched append
    # rows by name: the flag stays off and no
    # kv_append_batch decision is recorded at all.
    var table = _kv_append_batch_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_kv_append_batch)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant
            != VARIANT_PREFILL_KV_APPEND_BATCH
        )
        assert_true(
            eff.decisions[i].alarm.find(
                "variant=prefill_kv_append_batch"
            )
            == -1
        )


def test_apply_dispatch_kv_append_batch_operator_set_stands() raises:
    # An operator-set batched append flag stands
    # against a table with no rows for it (the floor
    # rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    )
    assert_true(eff.prefill_kv_append_batch)


def _arena_operator_table() raises -> DispatchTable:
    # An operator table carrying the dequant_f16_arena
    # variant at both prefill shapes: the shape an
    # operator spec takes once the variant exists (the
    # seeded rows land with the promotion).
    var spec = String(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16|1|0\n"
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_arena|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_arena|1|0"
    )
    return parse_dispatch_table(spec)


def test_apply_dispatch_dequant_f16_arena_resolves() raises:
    # Beat-It Wave 8: the dequant_f16_arena variant is
    # asked by name at both prefill shapes on the GEMM
    # site; a hit stands the provisioning flag alone,
    # and the decisions record both hits.
    var table = _arena_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff.prefill_dequant_f16_arena)
    var hits = 0
    for i in range(len(eff.decisions)):
        if eff.decisions[i].variant == VARIANT_DEQUANT_F16_ARENA:
            assert_true(eff.decisions[i].hit)
            hits += 1
    assert_equal(hits, 2)


def test_apply_dispatch_dequant_f16_arena_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA=0
    # (set, value False) opts out of the arena rows by
    # name: the flag stays off and no arena decision is
    # recorded at all.
    var table = _arena_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16_arena)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_DEQUANT_F16_ARENA
        )


def test_apply_dispatch_dequant_f16_arena_blocked_by_route_opt_out() raises:
    # An explicit MOJO_ENGINE_PREFILL_DEQUANT_F16=0
    # vetoes the arena outright (it never engages
    # without its route): the flag stays off and no
    # arena decision is recorded, even with rows in the
    # table.
    var table = _arena_operator_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_false(eff.prefill_dequant_f16_arena)
    for i in range(len(eff.decisions)):
        assert_true(
            eff.decisions[i].variant != VARIANT_DEQUANT_F16_ARENA
        )


def test_apply_dispatch_dequant_f16_arena_operator_set_stands() raises:
    # An operator-set arena flag stands against a table
    # with no rows for it (the floor rule).
    var table = empty_table()
    var eff = apply_dispatch(
        table,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    )
    assert_true(eff.prefill_dequant_f16_arena)


def _refusal_of(spec: String) -> String:
    try:
        _ = parse_dispatch_table(spec)
    except e:
        return String(e)
    return String("")


def test_parser_refuses_unknown_names() raises:
    # Cycle-2 critic fix G081: the parser validates the
    # closed vocabularies; an unknown site, shape, batch,
    # or variant refuses by name, naming the line.
    var bad_site = _refusal_of(
        "bogus.site|Q4_K|row|gfx1100|b1|vdr|1|0"
    )
    assert_true(bad_site.startswith("dispatch_table_unknown_site"))
    assert_true(bad_site.find("bogus.site") != -1)
    var bad_shape = _refusal_of(
        "decode.gemv|Q4_K|tokens_999|gfx1100|b1|vdr|1|0"
    )
    assert_true(bad_shape.startswith("dispatch_table_unknown_shape"))
    var bad_batch = _refusal_of(
        "decode.gemv|Q4_K|row|gfx1100|b7|vdr|1|0"
    )
    assert_true(bad_batch.startswith("dispatch_table_unknown_batch"))
    var bad_variant = _refusal_of(
        "decode.gemv|Q4_K|row|gfx1100|b1|wmma_wdie|1|0"
    )
    assert_true(
        bad_variant.startswith("dispatch_table_unknown_variant")
    )
    assert_true(bad_variant.find("wmma_wdie") != -1)


def test_parser_refuses_empty_fields() raises:
    # Cycle-2 critic fix G406: an empty site, arch,
    # batch, or variant field refuses by name instead of
    # being accepted as a live entry.
    var no_site = _refusal_of("|Q4_K|row|gfx1100|b1|vdr|1|0")
    assert_true(no_site.startswith("dispatch_table_empty_site"))
    var no_arch = _refusal_of("decode.gemv|Q4_K|row||b1|vdr|1|0")
    assert_true(no_arch.startswith("dispatch_table_empty_arch"))
    var no_batch = _refusal_of("decode.gemv|Q4_K|row|gfx1100||vdr|1|0")
    assert_true(no_batch.startswith("dispatch_table_empty_batch"))
    var no_variant = _refusal_of("decode.gemv|Q4_K|row|gfx1100|b1||1|0")
    assert_true(
        no_variant.startswith("dispatch_table_empty_variant")
    )


def test_seeded_table_round_trips_through_text() raises:
    # G081 proof: every seeded row is inside the closed
    # vocabularies, so the seeded table formatted back
    # to operator text parses clean.
    var seeded = seeded_table()
    var spec = String("")
    for i in range(len(seeded.entries)):
        var e = seeded.entries[i].copy()
        spec += e.key.site + "|" + e.key.tensor_type + "|"
        spec += e.key.shape_class + "|" + e.key.arch + "|"
        spec += e.key.batch_class + "|" + e.variant + "|"
        spec += "1" if e.selectable else "0"
        spec += "|"
        spec += "1" if e.identity else "0"
        spec += "\n"
    var parsed = parse_dispatch_table(spec)
    assert_equal(len(parsed.entries), len(seeded.entries))


def test_by_name_asks_record_miss_decisions() raises:
    # Cycle-2 critic fix G302: the q6k_vdr_r2 and
    # q5k_vdr_hoist by-name asks record their decision
    # on a miss too (the du/da pattern), so the ask is
    # never invisible in the decisions record.
    var eff = apply_dispatch(
        empty_table(),
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        gemv_q5k_hoist=True,
        gemv_q6k_r2=True,
    )
    var saw_q6k = False
    var saw_q5k = False
    for i in range(len(eff.decisions)):
        var alarm = eff.decisions[i].alarm
        if alarm.find("variant=q6k_vdr_r2") != -1:
            saw_q6k = True
            assert_true(alarm.startswith("dispatch_miss:"))
        if alarm.find("variant=q5k_vdr_hoist") != -1:
            saw_q5k = True
            assert_true(alarm.startswith("dispatch_miss:"))
    assert_true(saw_q6k)
    assert_true(saw_q5k)


def test_loser_at_other_shape_clears_hit() raises:
    # Cycle-2 critic fix G185: a measured loser at one
    # shape clears a hit at another; hit-only and
    # loser-only tables resolve as they did before.
    var both = parse_dispatch_table(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_dbuf|1|0\n"
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_dbuf|0|0"
    )
    var eff_both = apply_dispatch(
        both,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_false(eff_both.prefill_dequant_f16_dbuf)
    var hit_only = parse_dispatch_table(
        "prefill.gemm|Q4_K|tokens_512|gfx1100|b12p"
        "|dequant_f16_dbuf|1|0"
    )
    var eff_hit = apply_dispatch(
        hit_only,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_true(eff_hit.prefill_dequant_f16_dbuf)
    var loser_only = parse_dispatch_table(
        "prefill.gemm|Q4_K|tokens_1022plus|gfx1100|b12p"
        "|dequant_f16_dbuf|0|0"
    )
    var eff_loser = apply_dispatch(
        loser_only,
        ARCH_GFX1100,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    assert_false(eff_loser.prefill_dequant_f16_dbuf)


def test_bucketed_resolution_keeps_first_match() raises:
    # Cycle-2 critic fix G367: resolution walks the
    # (site, tensor_type) bucket in table order, so
    # first-match and loser-shadowing semantics are the
    # standing ones, and rows in other buckets never
    # leak into a key's answer.
    var table = parse_dispatch_table(
        "decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0\n"
        "decode.gemv|Q4_K|row|gfx1100|b1|reference|1|1\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|wave32|0|0\n"
        "decode.gemv|Q5_K|row|gfx1100|b1|vdr|1|0"
    )
    var d = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q4_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_true(d.hit)
    assert_equal(d.variant, VARIANT_VDR)
    var d2 = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q5_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_false(d2.hit)
    assert_true(d2.loser)
    var d3 = table.resolve(
        DispatchKey(SITE_DECODE_GEMV, "Q6_K", SHAPE_ROW, ARCH_GFX1100, "b1")
    )
    assert_false(d3.hit)
    assert_false(d3.loser)


def test_batch_zero_refuses_by_name() raises:
    # G074 diag-seam coverage for dispatch/keys.mojo:
    # the refusal raises by name (and, with the seam on,
    # emits the same line through log_debug first).
    var refused = String("")
    try:
        _ = batch_class_of(0)
    except e:
        refused = String(e)
    assert_true(refused.startswith("dispatch_bad_batch"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
