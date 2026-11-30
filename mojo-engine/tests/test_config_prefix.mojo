# test_config_prefix.mojo - the config prefix module's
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
    DEFAULT_PREFIX_BLOCK_TOKENS,
    DEFAULT_PREFIX_CACHE,
    DEFAULT_PREFIX_MAX_BLOCKS,
    DEFAULT_PREFIX_TOOL_CACHE_MAX,
    EngineConfig,
    parse_prefix_block_tokens,
    parse_prefix_cache,
    parse_prefix_max_blocks,
    parse_prefix_tool_cache_max,
)


def test_h5_knob_defaults_are_inert() raises:
    # H5 ships off (same earning-a-default rule as F1-B and
    # PL-SPEC): no pool, the recorded block size and caps.
    assert_equal(DEFAULT_PREFIX_CACHE, False)
    assert_equal(DEFAULT_PREFIX_BLOCK_TOKENS, 16)
    assert_equal(DEFAULT_PREFIX_MAX_BLOCKS, 4096)
    assert_equal(DEFAULT_PREFIX_TOOL_CACHE_MAX, 512)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefix.enabled, False)
    assert_equal(cfg.prefix.block_tokens, 16)
    assert_equal(cfg.prefix.max_blocks, 4096)
    assert_equal(cfg.prefix.tool_cache_max, 512)

def test_parse_h5_knobs_accept_and_refuse() raises:
    assert_equal(parse_prefix_cache(String("1")), True)
    assert_equal(parse_prefix_cache(String("0")), False)
    assert_equal(parse_prefix_block_tokens(String("8")), 8)
    assert_equal(parse_prefix_max_blocks(String("1024")), 1024)
    assert_equal(parse_prefix_tool_cache_max(String("64")), 64)
    # Bad spellings refuse, naming mojo_engine_config and the
    # knob's own env var.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_PREFIX_CACHE")))
    cases.append((1, String("0"), String("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")))
    cases.append((1, String("-4"), String("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")))
    cases.append((2, String("x"), String("MOJO_ENGINE_PREFIX_MAX_BLOCKS")))
    cases.append((3, String(""), String("MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_prefix_cache(raw)
            elif which == 1:
                _ = parse_prefix_block_tokens(raw)
            elif which == 2:
                _ = parse_prefix_max_blocks(raw)
            else:
                _ = parse_prefix_tool_cache_max(raw)
            assert_true(False, "bad H5 knob must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find(env_name) != -1,
                "refusal must name its env var " + env_name,
            )
            saw += 1
    assert_equal(saw, len(cases))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
