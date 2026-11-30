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
#     mixed-V QKV pair, WMMA prefill), forces an
#     operator-set wave32 back off, and on an empty table
#     changes nothing at all.

from std.testing import TestSuite, assert_true, assert_false, assert_equal

from config import EngineConfig
from dispatch.table import (
    ARCH_GFX1100,
    SITE_DECODE_FFN_PAIR,
    SITE_DECODE_GEMV,
    SITE_DECODE_QKV,
    SITE_PREFILL_GEMM,
    SITE_SPEC_VERIFY,
    SHAPE_ANY,
    SHAPE_PREFILL_1022,
    SHAPE_ROW,
    VARIANT_FUSE_GATE_UP,
    VARIANT_FUSE_QKV_MIXED_V,
    VARIANT_VDR,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    DispatchKey,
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
    var dw = table.resolve(
        DispatchKey(
            SITE_PREFILL_GEMM, "Q6_K", SHAPE_PREFILL_1022, ARCH_GFX1100, "b12p"
        )
    )
    assert_true(dw.hit)
    assert_equal(dw.variant, VARIANT_WMMA)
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


def test_apply_dispatch_seeded() raises:
    var table = seeded_table()
    var eff = apply_dispatch(
        table, ARCH_GFX1100, True, False, False, False, False, False
    )
    assert_true(eff.gemv_vdr)
    assert_true(eff.fuse_gate_up)
    assert_true(eff.fuse_qkv)
    assert_true(eff.fuse_qkv_mixed_v)
    assert_true(eff.prefill_wmma)
    # The operator asked for wave32; the table's loser
    # verdict forces it back off, with the decision kept.
    assert_false(eff.gemv_wave32)
    var saw_loser = False
    for i in range(len(eff.decisions)):
        if eff.decisions[i].loser:
            saw_loser = True
    assert_true(saw_loser)


def test_apply_dispatch_empty_table_changes_nothing() raises:
    var table = empty_table()
    var eff = apply_dispatch(
        table, ARCH_GFX1100, False, True, False, False, True, False
    )
    assert_false(eff.gemv_wave32)
    assert_true(eff.fuse_gate_up)
    assert_false(eff.fuse_qkv)
    assert_false(eff.fuse_qkv_mixed_v)
    assert_true(eff.gemv_vdr)
    assert_false(eff.prefill_wmma)
    # Every decision is a loud miss on the empty table.
    assert_true(len(eff.decisions) > 0)
    for i in range(len(eff.decisions)):
        assert_false(eff.decisions[i].hit)
        assert_true(
            eff.decisions[i].alarm.startswith("dispatch_miss:")
        )


def test_dispatched_flags_off_is_identity() raises:
    # Feature explicitly off (the reversal setting, since
    # the 2026-11-30 promotion made dispatch default-on):
    # the config's flags come back untouched and no
    # resolution ran at all. This is the host proof that
    # the off path cannot change a single launch.
    var cfg = EngineConfig(
        "m.gguf",
        1024,
        1000,
        tuned_dispatch=False,
        gemv_wave32=True,
        fuse_gate_up=True,
        gemv_vdr=False,
        prefill_wmma=True,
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
        "m.gguf", 1024, 1000, tuned_dispatch=True
    )
    var eff = dispatched_flags(cfg)
    assert_true(eff.gemv_vdr)
    assert_true(eff.fuse_gate_up)
    assert_true(eff.fuse_qkv)
    assert_true(eff.fuse_qkv_mixed_v)
    assert_true(eff.prefill_wmma)
    assert_true(len(eff.decisions) > 0)


def test_dispatched_flags_bad_spec_refuses_by_name() raises:
    var cfg = EngineConfig(
        "m.gguf",
        1024,
        1000,
        tuned_dispatch=True,
        dispatch_table_spec="not|a|table",
    )
    var refused = False
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e).startswith("dispatch_table_bad_entry")
    assert_true(refused)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
