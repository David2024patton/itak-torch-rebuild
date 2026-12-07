# test_attention_upstream.mojo - Pathways Stage 1
# Half B (2026-12-02): the upstream RDNA attention
# route (attn_upstream_bf16).
#
# What is pinned here, on host:
# - the knob: default off, the *_set record, the
#   parser's named refusals, the settings registry
#   (behavior class, [prefill] section), and the
#   effective-record read-back.
# - the combination matrix around the route, through
#   dispatched_flags (the resolution every runner
#   uses): the default combination resolves the
#   attention slot to attn_f32; the knob over the f32
#   cache refuses by the design's name
#   (path_combo_upstream_attn_needs_bf16_or_fp8_
#   cache); the knob over cache_bf16 - by slot, by
#   the earned bf16_cache preset - resolves to
#   attn_upstream_bf16; the cache route's own
#   legality still speaks first (an unbuilt cache
#   route refuses path_route_unbuilt before the
#   combination check can run); the tuned-off branch
#   resolves the same legality.
# - the table's honesty about the route: NO seeded
#   entries name attn_upstream_bf16 (rows wait for
#   the card filing that measures the route - the
#   seeding law), and NO entries sit at the new
#   decode.attention site (the site exists; decode
#   resolves to the standing route in this stage).
#   apply_dispatch cannot wake the route either: the
#   flag out is exactly the operator's knob.
# - the route module's own gates: geometry refusals
#   by name (attention_upstream_bad_shape), the
#   store gate's refusal text identical to the
#   combination law's one definition, and the
#   paths.slot line the resolution emits.
# - the DRIFT STUDY: the route's CPU twin (its math
#   class: BF16 operands, f32 scores and
#   accumulation, BF16 probabilities, BF16 output)
#   against the f32 reference twin
#   (attention_batch_causal_cpu) over deterministic
#   fixtures at Glimmer geometry (32 Q heads, 2 KV
#   heads, head_dim 128) and spans 18 / 512 / 2,048.
#   Measured on this host at the build (2026-12-02):
#   worst abs diff 0.00408 / 0.00423 / 0.00443;
#   worst abs as a share of the outputs' peak
#   magnitude 0.00218 / 0.00244 / 0.00255 - the BF16
#   operand-rounding class (~0.25% of full scale),
#   NOT bit-identity: this combination's tier is
#   Tier 2 (design Part 4.2), its token identity a
#   card-stage question. Those build figures were
#   measured on fixtures whose every element was
#   exactly representable in BF16 (multiples of 1/8),
#   so the twin's rounding primitive was the identity
#   on them and the figures understated the class.
#   Cycle-3 fix G046 re-measured with non-BF16-exact
#   fixtures (the _det generator's added 1/1024 term):
#   worst abs diff 0.010808 / 0.004692 / 0.004222;
#   worst abs as a share of peak magnitude 0.005722 /
#   0.002691 / 0.002422 at spans 18 / 512 / 2,048. The
#   frozen bounds below are the smallest {1,2,5} x 10^n
#   values at or above 2x those worsts. Per-element
#   relative diff
#   is deliberately not the bar: attention outputs
#   cross zero, and the measured worst per-element
#   rel (0.53 - 0.98) sits on near-zero elements.
#   The frozen bounds below are the smallest
#   {1,2,5} x 10^n values at or above 2x the
#   re-measured worsts (the LOGIT_BOUND pattern): a
#   change that moves the class trips them by name.
#
# The device side (the route actually running on the
# card) is the owed card stage: tests/
# server_proof_attention_upstream.mojo compiles for
# gfx1100 in this lane and runs there; the filing
# (bench/mojo-engine-paths-halfb-2026-12-02.md)
# carries the full owed list.

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from attention.attention import attn_split_count
from attention.upstream_bf16 import (
    attention_upstream_bf16_cpu,
    attention_upstream_check_store,
    gpu_layer_check_attention_upstream,
)
from config import (
    DEFAULT_PREFILL_ATTN_UPSTREAM_BF16,
    EngineConfig,
    EnvView,
    attn_route_name,
    attn_slot_line,
    knob_value,
    parse_prefill_attn_upstream_bf16,
    parse_settings_text,
    resolve_attn_route,
    upstream_attn_combo_error,
)
from diag import log_debug
from dispatch.table import (
    ARCH_GFX1100,
    SITE_DECODE_ATTENTION,
    SITE_PREFILL_ATTENTION,
    VARIANT_ATTN_UPSTREAM_BF16,
    apply_dispatch,
    dispatched_flags,
    seeded_table,
)
from model.gpu_layer_batch import attention_batch_causal_cpu

comptime COMBO_NAME = "path_combo_upstream_attn_needs_bf16_or_fp8_cache"
# The drift study's frozen bounds (cycle-3 fix G046):
# the smallest {1,2,5} x 10^n values at or above 2x the
# re-measured worsts (abs worst 0.010808 -> 2x 0.021616
# -> 0.05; scale worst 0.005722 -> 2x 0.011444 -> 0.02;
# see the header's derivation).
comptime DRIFT_ABS_BOUND = Float32(0.05)
comptime DRIFT_SCALE_BOUND = Float32(0.02)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def _det(i: Int) -> Float32:
    # Cycle-3 fix G046: the added term is a multiple of
    # 1/1024, below BF16 resolution at these magnitudes,
    # so no fixture element is BF16-exact and the twin's
    # rounding primitive is genuinely exercised (the old
    # values were all multiples of 1/8, exactly
    # representable in BF16, so the rounding was the
    # identity and the study measured nothing).
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0) + Float32(
        ((i * 91 + 7) % 17)
    ) / Float32(1024.0)


def _make(n: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101)
    return x^


def test_upstream_knob_default_off_and_parse() raises:
    assert_equal(DEFAULT_PREFILL_ATTN_UPSTREAM_BF16, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.attn_upstream_bf16, False)
    assert_equal(cfg.prefill.attn_upstream_bf16_set, False)
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16"),
        String("False"),
    )
    assert_equal(parse_prefill_attn_upstream_bf16(String("1")), True)
    assert_equal(parse_prefill_attn_upstream_bf16(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_attn_upstream_bf16(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16")
                != -1,
                "refusal must name MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16",
            )


def test_upstream_knob_loads_from_settings() raises:
    var view = _view_from("[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n")
    var cfg = EngineConfig.load_from(view)
    assert_true(cfg.prefill.attn_upstream_bf16)
    assert_true(cfg.prefill.attn_upstream_bf16_set)
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16"),
        String("True"),
    )


def test_combination_default_resolves_attn_f32() raises:
    var cfg = EngineConfig.load()
    var eff = dispatched_flags(cfg)
    assert_false(eff.prefill_attn_upstream_bf16)
    assert_equal(eff.attn_route, String("attn_f32"))
    assert_equal(attn_route_name(False), String("attn_f32"))
    assert_equal(attn_route_name(True), String("attn_upstream_bf16"))


def test_combination_refuses_upstream_over_f32() raises:
    var view = _view_from("[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n")
    var cfg = EngineConfig.load_from(view)
    var refused = String("")
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e)
    assert_true(
        refused.find(COMBO_NAME) != -1,
        "the combination must refuse by its design name",
    )
    assert_true(refused.find("attn_upstream_bf16") != -1)
    assert_true(refused.find("cache_f32") != -1)


def test_combination_resolves_over_bf16_slot_and_preset() raises:
    var view = _view_from(
        "[paths]\nCACHE_DTYPE = bf16\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg = EngineConfig.load_from(view)
    var eff = dispatched_flags(cfg)
    assert_true(eff.prefill_attn_upstream_bf16)
    assert_equal(eff.attn_route, String("attn_upstream_bf16"))
    assert_equal(eff.cache_dtype, String("bf16"))
    var view2 = _view_from(
        "[paths]\nPATH_PRESET = bf16_cache\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg2 = EngineConfig.load_from(view2)
    var eff2 = dispatched_flags(cfg2)
    assert_true(eff2.prefill_attn_upstream_bf16)
    assert_equal(eff2.attn_route, String("attn_upstream_bf16"))
    assert_equal(eff2.preset, String("bf16_cache"))


def test_combination_cache_legality_speaks_first() raises:
    # The cache route's own legality precedes the
    # combination check: an UNBUILT cache route refuses
    # in resolve_paths, before the attention slot
    # resolves, so the refusal is the cache route's,
    # not the combo's. On this lane's base the unbuilt
    # example was cache_f16; Stage 2 built cache_f16,
    # so the example became cache_fp8; Stage 3 built
    # cache_fp8, so on the merged tree the example is
    # cache_i8 (stage 4, still unbuilt), and cache_f16
    # itself now reaches the combination check and
    # refuses by the combo's name (the Stage 2 law's
    # headline case: an FP16 cache unlocks no upstream
    # attention). Both legs are asserted.
    var view = _view_from(
        "[paths]\nCACHE_DTYPE = i8\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg = EngineConfig.load_from(view)
    var refused = String("")
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e)
    assert_true(refused.find("path_route_unbuilt") != -1)
    assert_true(refused.find(COMBO_NAME) == -1)
    var view16 = _view_from(
        "[paths]\nCACHE_DTYPE = f16\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg16 = EngineConfig.load_from(view16)
    var refused16 = String("")
    try:
        _ = dispatched_flags(cfg16)
    except e:
        refused16 = String(e)
    assert_true(refused16.find(COMBO_NAME) != -1)
    assert_true(refused16.find("path_route_unbuilt") == -1)
    # Stage 3's leg: cache_fp8 is built, and the one
    # law admits it by name, so the fp8 + upstream
    # combination RESOLVES at dispatched_flags - no
    # refusal of either name. (The route's own store
    # gate still refuses the pairing at serve time,
    # because the route's operand feed is BF16-built;
    # that leg is asserted in
    # test_combination_tuned_off_branch_same_legality.)
    var view8 = _view_from(
        "[paths]\nCACHE_DTYPE = fp8\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg8 = EngineConfig.load_from(view8)
    var eff8 = dispatched_flags(cfg8)
    assert_true(eff8.prefill_attn_upstream_bf16)
    assert_equal(eff8.attn_route, String("attn_upstream_bf16"))
    assert_equal(eff8.cache_dtype, String("fp8"))


def test_combination_tuned_off_branch_same_legality() raises:
    var view = _view_from("[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n")
    var cfg = EngineConfig.load_from(view)
    cfg.dispatch.tuned_dispatch = False
    var refused = String("")
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e)
    assert_true(refused.find(COMBO_NAME) != -1)
    var view2 = _view_from(
        "[paths]\nCACHE_DTYPE = bf16\n"
        "[prefill]\nPREFILL_ATTN_UPSTREAM_BF16 = 1\n"
    )
    var cfg2 = EngineConfig.load_from(view2)
    cfg2.dispatch.tuned_dispatch = False
    var eff2 = dispatched_flags(cfg2)
    assert_equal(eff2.attn_route, String("attn_upstream_bf16"))


def test_resolve_attn_route_direct() raises:
    assert_equal(resolve_attn_route(False, "f32", "default"), String("attn_f32"))
    assert_equal(
        resolve_attn_route(True, "bf16", "knob"),
        String("attn_upstream_bf16"),
    )
    var refused = String("")
    try:
        _ = resolve_attn_route(True, "f32", "knob")
    except e:
        refused = String(e)
    assert_true(refused.find(COMBO_NAME) != -1)
    assert_equal(
        attn_slot_line(True, "knob"),
        String(
            "paths.slot slot=attention route=attn_upstream_bf16 source=knob"
        ),
    )
    assert_equal(
        attn_slot_line(False, "default"),
        String("paths.slot slot=attention route=attn_f32 source=default"),
    )


def test_table_seeds_no_upstream_rows_and_no_decode_site_rows() raises:
    var table = seeded_table()
    for i in range(len(table.entries)):
        assert_true(table.entries[i].variant != VARIANT_ATTN_UPSTREAM_BF16)
        assert_true(table.entries[i].key.site != SITE_DECODE_ATTENTION)
    # The site the route DOES serve is the standing
    # prefill site (its rows are the grouped routes').
    assert_equal(SITE_PREFILL_ATTENTION, String("prefill.attention"))
    assert_equal(SITE_DECODE_ATTENTION, String("decode.attention"))


def test_apply_dispatch_cannot_wake_the_route() raises:
    # No ask exists for the variant: the flag out is
    # exactly the operator's knob, and no decision
    # records the variant either way.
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
        prefill_attn_upstream_bf16=True,
        prefill_attn_upstream_bf16_set=True,
    )
    assert_true(eff.prefill_attn_upstream_bf16)
    for i in range(len(eff.decisions)):
        assert_true(eff.decisions[i].variant != VARIANT_ATTN_UPSTREAM_BF16)
    var eff_off = apply_dispatch(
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
    assert_false(eff_off.prefill_attn_upstream_bf16)


def test_route_gates_refuse_by_name() raises:
    gpu_layer_check_attention_upstream(32, 2, 128)
    gpu_layer_check_attention_upstream(8, 8, 64)
    var refused = String("")
    try:
        gpu_layer_check_attention_upstream(32, 2, 72)
    except e:
        refused = String(e)
    assert_true(refused.find("attention_upstream_bad_shape") != -1)
    refused = String("")
    try:
        gpu_layer_check_attention_upstream(30, 4, 128)
    except e:
        refused = String(e)
    assert_true(refused.find("attention_upstream_bad_shape") != -1)
    attention_upstream_check_store("bf16")
    refused = String("")
    try:
        attention_upstream_check_store("f32")
    except e:
        refused = String(e)
    # The store gate's text IS the combination law's
    # one definition.
    assert_equal(refused, upstream_attn_combo_error("f32"))
    assert_true(refused.find(COMBO_NAME) != -1)
    # Stage 3's leg: the gate refuses cache_fp8 too, by
    # the same text - NOT because the combination is
    # illegal (the one law admits fp8 by name, and
    # resolution proves it above), but because the
    # route's operand feed is built over the BF16 store
    # only: the FP8 store's rows are E4M3 codes, and no
    # FP8 operand feed exists yet. The refusal stands
    # at the route's door, before any append, until
    # that feed is built.
    refused = String("")
    try:
        attention_upstream_check_store("fp8")
    except e:
        refused = String(e)
    assert_equal(refused, upstream_attn_combo_error("fp8"))
    assert_true(refused.find(COMBO_NAME) != -1)


def _drift_case(
    name: String, batch: Int, first_stored: Int
) raises -> Tuple[Float32, Float32]:
    var total = first_stored + batch - 1
    var q = _make(batch * 32 * 128, 11)
    var k = _make(total * 2 * 128, 13)
    var v = _make(total * 2 * 128, 17)
    var twin = attention_upstream_bf16_cpu(q, k, v, first_stored, 32, 2, 128)
    var ref_out = attention_batch_causal_cpu(
        q,
        k,
        v,
        first_stored,
        32,
        2,
        128,
        attn_split_count(total, 128, 8),
        32,
    )
    var worst_abs = Float32(0.0)
    var peak = Float32(0.0)
    for i in range(len(ref_out)):
        var a = ref_out[i] if ref_out[i] >= 0 else -ref_out[i]
        if a > peak:
            peak = a
        var d = twin[i] - ref_out[i]
        if d < 0:
            d = -d
        if d > worst_abs:
            worst_abs = d
    var scale_rel = worst_abs / peak
    _ = log_debug(
        "attention.upstream",
        "attention upstream drift fixture="
        + name
        + " span="
        + String(total)
        + " worst_abs="
        + String(worst_abs)
        + " abs_over_peak="
        + String(scale_rel)
        + " class=bf16_operand_rounding tier=2",
    )
    return (worst_abs, scale_rel)


def test_drift_study_bf16_class_not_identity() raises:
    # The route's drift class, frozen from the
    # G046 re-measured figures (see the header): the
    # twin must sit inside the class at every span -
    # and outside bit-identity, which is the honesty
    # check: a twin that agreed exactly would not be
    # modeling BF16 at all.
    var spans = List[Tuple[String, Int, Int]]()
    spans.append(("span18", 8, 11))
    spans.append(("span512", 4, 509))
    spans.append(("span2048", 1, 2048))
    for s in spans:
        var w = _drift_case(s[0], s[1], s[2])
        assert_true(
            w[0] > Float32(0.0),
            "the BF16 class must differ from the f32 reference",
        )
        assert_true(
            w[0] <= DRIFT_ABS_BOUND,
            "worst abs drift past the frozen bound at " + s[0],
        )
        assert_true(
            w[1] <= DRIFT_SCALE_BOUND,
            "scale-relative drift past the frozen bound at " + s[0],
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
