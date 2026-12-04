# test_config_prefill.mojo - the config prefill module's
# defaults and named refusals, split out of
# test_config.mojo in the config split (2026-11-30);
# the test bodies moved verbatim, with field access
# nested the way the split nests it (cfg.spec_depth is
# now cfg.spec.depth and so on).
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults. Env override and bad-value behavior
# at process level are covered by tests/config_probe.mojo
# driven from tests/run_tests.sh; the parse-level
# refusals are covered here directly through the same
# code path load() uses.

from std.testing import TestSuite, assert_true, assert_equal

from config import (
    DEFAULT_PREFILL_WMMA,
    DEFAULT_PREFILL_WMMA_WIDE,
    DEFAULT_PREFILL_DEQUANT_F16,
    DEFAULT_PREFILL_DEQUANT_F16_BIG,
    DEFAULT_PREFILL_DEQUANT_F16_FAST,
    DEFAULT_PREFILL_DEQUANT_F16_DBUF,
    DEFAULT_PREFILL_ATTN_GQA,
    DEFAULT_PREFILL_ATTN_GQA_SPLITDOT,
    DEFAULT_PREFILL_RESIDENT,
    DEFAULT_PREFILL_KV_APPEND_BATCH,
    DEFAULT_PREFILL_DEQUANT_F16_ARENA,
    DEFAULT_PREFILL_DEQUANT_F16_CACHE,
    EngineConfig,
    PrefillKnobs,
    validate_prefill,
    parse_gemm_tiled_min_batch,
    parse_prefill_gemm_min_batch,
    parse_prefill_wmma,
    parse_prefill_wmma_wide,
    parse_prefill_dequant_f16,
    parse_prefill_dequant_f16_big,
    parse_prefill_dequant_f16_fast,
    parse_prefill_dequant_f16_dbuf,
    parse_prefill_attn_gqa,
    parse_prefill_attn_gqa_splitdot,
    parse_prefill_resident,
    parse_prefill_kv_append_batch,
    parse_prefill_dequant_f16_arena,
    parse_prefill_dequant_f16_cache,
)


def test_parse_gemm_knobs_accept_and_refuse() raises:
    assert_equal(parse_prefill_gemm_min_batch("2"), 2)
    assert_equal(parse_prefill_gemm_min_batch("4096"), 4096)
    assert_equal(parse_gemm_tiled_min_batch("8"), 8)
    for raw in ["abc", "0", "-3", "1.5"]:
        var refused = False
        try:
            _ = parse_prefill_gemm_min_batch(raw)
        except e:
            refused = String(e).find("mojo_engine_config") != -1
        assert_true(refused, "min batch must refuse by name: " + raw)
        refused = False
        try:
            _ = parse_gemm_tiled_min_batch(raw)
        except e:
            refused = String(e).find("mojo_engine_config") != -1
        assert_true(refused, "tiled min batch must refuse by name: " + raw)


# Wave E Lane E3: the Glimmer op defaults folded in from
# src/ops/ (GLIMMER_RMS_EPS, GLIMMER_ROPE_BASE,
# GLIMMER_LOGIT_SCALE / GLIMMER_LOGIT_SOFTCAP, GLIMMER_HEAD_DIM,
# GLIMMER_HIDDEN, GLIMMER_VOCAB) keep their exact recorded
# values as EngineConfig defaults, stated here as literals so
# a drift in either the constant or the value fails by name.

def test_f2_flag_default_is_off() raises:
    # The Wave F2 WMMA prefill experiment ships off (the
    # repo rule: a flag earns its default only with card
    # proof filed in this repo).
    assert_equal(DEFAULT_PREFILL_WMMA, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.wmma, False)

def test_parse_f2_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_wmma(String("1")), True)
    assert_equal(parse_prefill_wmma(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and MOJO_ENGINE_PREFILL_WMMA.
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_wmma(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_WMMA") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_WMMA",
            )

def test_w1_flag_default_is_off() raises:
    # The Wave W1 wide-tile WMMA variant ships off (same
    # earning-a-default rule as F2: card proof first).
    # The dispatch-default wave did NOT flip this flag:
    # wide reaches prefill through the dispatch table's
    # rows, and this config default stays off. In a clean
    # environment the flag is also recorded as not set,
    # which is what lets dispatch tell an explicit 0 from
    # the unset default.
    assert_equal(DEFAULT_PREFILL_WMMA_WIDE, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.wmma_wide, False)
    assert_equal(cfg.prefill.wmma_wide_set, False)

def test_parse_w1_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_wmma_wide(String("1")), True)
    assert_equal(parse_prefill_wmma_wide(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and MOJO_ENGINE_PREFILL_WMMA_WIDE.
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_wmma_wide(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_WMMA_WIDE") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_WMMA_WIDE",
            )


def test_beat_it_flag_default_is_off() raises:
    # The Beat-It Wave 1 dequantize-once F16 prefill path
    # ships off (same earning-a-default rule as F2/W1:
    # card proof first, filed in this repo).
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16, False)
    assert_equal(cfg.prefill.dequant_f16_set, False)

def test_parse_beat_it_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_dequant_f16(String("1")), True)
    assert_equal(parse_prefill_dequant_f16(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and MOJO_ENGINE_PREFILL_DEQUANT_F16.
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_dequant_f16(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_DEQUANT_F16") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_DEQUANT_F16",
            )


def test_beat_it_big_flag_default_is_off() raises:
    # The Beat-It Wave 2 big-tile variant ships off (same
    # earning-a-default rule: card proof first, filed in
    # this repo; the dispatch table is the only road to
    # default-on).
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16_BIG, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16_big, False)
    assert_equal(cfg.prefill.dequant_f16_big_set, False)


def test_parse_beat_it_big_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_dequant_f16_big(String("1")), True)
    assert_equal(parse_prefill_dequant_f16_big(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_dequant_f16_big(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG",
            )


def test_beat_it_fast_flag_default_is_off() raises:
    # The Beat-It Wave 3 vectorized dequant variant
    # ships off (same earning-a-default rule: card
    # proof first, filed in this repo; the dispatch
    # table is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16_FAST, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16_fast, False)
    assert_equal(cfg.prefill.dequant_f16_fast_set, False)


def test_parse_beat_it_fast_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_dequant_f16_fast(String("1")), True)
    assert_equal(parse_prefill_dequant_f16_fast(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_dequant_f16_fast(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST",
            )


def test_beat_it_dbuf_flag_default_is_off() raises:
    # The Beat-It Wave 4 double-buffered big-tile
    # variant ships off (same earning-a-default rule:
    # card proof first, filed in this repo; the
    # dispatch table is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16_DBUF, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16_dbuf, False)
    assert_equal(cfg.prefill.dequant_f16_dbuf_set, False)


def test_parse_beat_it_dbuf_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_dequant_f16_dbuf(String("1")), True)
    assert_equal(parse_prefill_dequant_f16_dbuf(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_dequant_f16_dbuf(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF",
            )


def test_beat_it_attn_gqa_flag_default_is_off() raises:
    # The Beat-It Wave 5 GQA-grouped attention
    # variant ships off (same earning-a-default rule:
    # card proof first, filed in this repo; the
    # dispatch table is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_ATTN_GQA, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.attn_gqa, False)
    assert_equal(cfg.prefill.attn_gqa_set, False)


def test_parse_beat_it_attn_gqa_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_attn_gqa(String("1")), True)
    assert_equal(parse_prefill_attn_gqa(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_attn_gqa(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_ATTN_GQA") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_ATTN_GQA",
            )


def test_beat_it_attn_gqa_splitdot_flag_default_is_off() raises:
    # The Beat-It Wave 12 split-dot attention
    # restructure ships off in config: it regroups
    # summation, so it was measurement only until
    # the promotion decision was made with the
    # drift priced (David's grant of the gate's
    # second named exception, 2026-12-02). The
    # dispatch table is what turns it on; the
    # config default stays off.
    assert_equal(DEFAULT_PREFILL_ATTN_GQA_SPLITDOT, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.attn_gqa_splitdot, False)
    assert_equal(cfg.prefill.attn_gqa_splitdot_set, False)


def test_parse_beat_it_attn_gqa_splitdot_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_attn_gqa_splitdot(String("1")), True)
    assert_equal(parse_prefill_attn_gqa_splitdot(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_attn_gqa_splitdot(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT")
                != -1,
                "refusal must name MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT",
            )


def test_beat_it_resident_flag_default_is_off() raises:
    # The Beat-It Wave 6 device-resident prefill
    # route ships off (same earning-a-default rule:
    # card proof first, filed in this repo; the
    # dispatch table is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_RESIDENT, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.resident, False)
    assert_equal(cfg.prefill.resident_set, False)


def test_parse_beat_it_resident_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_resident(String("1")), True)
    assert_equal(parse_prefill_resident(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_resident(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_RESIDENT") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_RESIDENT",
            )


def test_beat_it_kv_append_batch_flag_default_is_off() raises:
    # The Beat-It Wave 7 batched KV append ships
    # off (same earning-a-default rule: card proof
    # first, filed in this repo; the dispatch table
    # is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_KV_APPEND_BATCH, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.kv_append_batch, False)
    assert_equal(cfg.prefill.kv_append_batch_set, False)


def test_parse_beat_it_kv_append_batch_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_kv_append_batch(String("1")), True)
    assert_equal(parse_prefill_kv_append_batch(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_kv_append_batch(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_KV_APPEND_BATCH") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_KV_APPEND_BATCH",
            )


def test_beat_it_dequant_f16_arena_flag_default_is_off() raises:
    # The Beat-It Wave 8 dequant F16 arena ships
    # off (same earning-a-default rule: card proof
    # first, filed in this repo; the dispatch table
    # is the only road to default-on).
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16_ARENA, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16_arena, False)
    assert_equal(cfg.prefill.dequant_f16_arena_set, False)


def test_parse_beat_it_dequant_f16_arena_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_dequant_f16_arena(String("1")), True)
    assert_equal(parse_prefill_dequant_f16_arena(String("0")), False)
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_dequant_f16_arena(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA",
            )


def test_g084_dequant_f16_cache_flag_default_is_off() raises:
    # Cycle-2 fix G084: the per-slot dequant cache
    # ships off; the standing per-call/arena routes are
    # the defaults.
    assert_equal(DEFAULT_PREFILL_DEQUANT_F16_CACHE, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.dequant_f16_cache, False)
    assert_equal(cfg.prefill.dequant_f16_cache_set, False)


def test_g084_dequant_f16_cache_parse_and_combination() raises:
    assert_equal(parse_prefill_dequant_f16_cache(String("1")), True)
    assert_equal(parse_prefill_dequant_f16_cache(String("0")), False)
    # The combination rule: cache without the
    # dequantize-once route refuses by name at config
    # resolution (validate_prefill); with the route on
    # it validates.
    var bad = PrefillKnobs(dequant_f16_cache=True)
    var saw = False
    try:
        validate_prefill(bad)
    except e:
        saw = (
            String(e).find(
                "prefill_dequant_f16_cache_requires_dequant_f16"
            )
            != -1
        )
    assert_true(saw, "cache without dequant must refuse by name")
    var good = PrefillKnobs(dequant_f16=True, dequant_f16_cache=True)
    validate_prefill(good)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
