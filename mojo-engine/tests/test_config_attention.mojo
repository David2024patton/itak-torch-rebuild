# test_config_attention.mojo - the config attention module's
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
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    parse_attn_max_splits,
    parse_attn_split_span,
    parse_attn_tile_positions,
)


def test_attn_knob_defaults_are_the_recorded_ones() raises:
    # Wave D Lane D2 starting defaults; a change here must
    # come with the trial record in the wave bench note.
    assert_equal(DEFAULT_ATTN_TILE_POSITIONS, 32)
    assert_equal(DEFAULT_ATTN_MAX_SPLITS, 8)
    assert_equal(DEFAULT_ATTN_SPLIT_SPAN_POSITIONS, 512)

def test_parse_attn_knobs_accept_and_refuse() raises:
    assert_equal(parse_attn_tile_positions("16"), 16)
    assert_equal(parse_attn_max_splits("4"), 4)
    assert_equal(parse_attn_split_span("512"), 512)
    var parsers = List[String]()
    parsers.append("tile")
    parsers.append("splits")
    parsers.append("span")
    var saw = 0
    for raw in [String("abc"), String("0"), String("-2")]:
        for which in range(3):
            try:
                if which == 0:
                    _ = parse_attn_tile_positions(raw)
                elif which == 1:
                    _ = parse_attn_max_splits(raw)
                else:
                    _ = parse_attn_split_span(raw)
                assert_true(False, "bad attn knob must refuse")
            except e:
                assert_true(
                    String(e).find("mojo_engine_config") != -1,
                    "refusal must name mojo_engine_config",
                )
                saw += 1
    assert_equal(saw, 9)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
