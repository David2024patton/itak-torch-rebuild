# test_config_load_plan.mojo - the config load_plan module's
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
    DEFAULT_LOAD_PLAN,
    DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN,
    DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS,
    DEFAULT_PREFIX_POOL_BYTES,
    EngineConfig,
    load_plan,
    parse_load_plan,
    parse_load_plan_min_context_len,
    parse_load_plan_min_draft_cache_positions,
    parse_prefix_pool_bytes,
)


def test_h2_knob_defaults_are_inert() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.load_plan.enabled, DEFAULT_LOAD_PLAN)
    assert_equal(cfg.load_plan.enabled, False)
    assert_equal(cfg.load_plan.prefix_pool_bytes, DEFAULT_PREFIX_POOL_BYTES)
    assert_equal(cfg.load_plan.prefix_pool_bytes, 0)
    assert_equal(
        cfg.load_plan.min_context_len, DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN
    )
    assert_equal(cfg.load_plan.min_context_len, 4096)
    assert_equal(
        cfg.load_plan.min_draft_cache_positions,
        DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS,
    )
    assert_equal(cfg.load_plan.min_draft_cache_positions, 1024)

def test_parse_h2_knobs_accept_and_refuse() raises:
    assert_equal(parse_load_plan("1"), True)
    assert_equal(parse_load_plan("0"), False)
    assert_equal(parse_prefix_pool_bytes("0"), 0)
    assert_equal(parse_prefix_pool_bytes("1048576"), 1048576)
    assert_equal(parse_load_plan_min_context_len("8192"), 8192)
    assert_equal(parse_load_plan_min_draft_cache_positions("512"), 512)
    var saw = 0
    try:
        _ = parse_load_plan("yes")
        assert_true(False, "a non-0/1 load plan flag must refuse")
    except e:
        assert_true(
            String(e).find("mojo_engine_config") != -1,
            "refusal must name mojo_engine_config",
        )
        assert_true(
            String(e).find("MOJO_ENGINE_LOAD_PLAN") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_prefix_pool_bytes("-5")
        assert_true(False, "a negative prefix pool must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_PREFIX_POOL_BYTES") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_prefix_pool_bytes("abc")
        assert_true(False, "a non-numeric prefix pool must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_PREFIX_POOL_BYTES") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_load_plan_min_context_len("0")
        assert_true(False, "a zero context floor must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN") != -1,
            "refusal must name its env var",
        )
        saw += 1
    assert_equal(saw, 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
