# test_config_dispatch.mojo - the config dispatch module's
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
    DEFAULT_DISPATCH_ARCH,
    DEFAULT_DISPATCH_TABLE,
    DEFAULT_TUNED_DISPATCH,
    EngineConfig,
    parse_dispatch_arch,
    parse_dispatch_table,
    parse_tuned_dispatch,
)


def test_h3_knob_defaults() raises:
    # Wave H3, as promoted by the dispatch-default wave
    # (2026-11-30, David's approval): tuned dispatch ON by
    # default, seeded table (empty spec), and the recorded
    # arch fact, in a clean environment.
    assert_equal(DEFAULT_TUNED_DISPATCH, True)
    assert_equal(DEFAULT_DISPATCH_TABLE, String(""))
    assert_equal(DEFAULT_DISPATCH_ARCH, String("gfx1100"))
    var cfg = EngineConfig.load()
    assert_equal(cfg.dispatch.tuned_dispatch, True)
    assert_equal(cfg.dispatch.table_spec, String(""))
    assert_equal(cfg.dispatch.arch, String("gfx1100"))

def test_parse_h3_knobs_accept_and_refuse() raises:
    assert_equal(parse_tuned_dispatch(String("1")), True)
    assert_equal(parse_tuned_dispatch(String("0")), False)
    assert_equal(
        parse_dispatch_arch(String("gfx1201")), String("gfx1201")
    )
    assert_equal(
        parse_dispatch_table(String("decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0")),
        String("decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0"),
    )
    var refused = False
    try:
        _ = parse_tuned_dispatch(String("yes"))
    except e:
        refused = String(e).find("MOJO_ENGINE_TUNED_DISPATCH") != -1
    assert_true(refused)
    var refused2 = False
    try:
        _ = parse_dispatch_arch(String(""))
    except e:
        refused2 = String(e).find("MOJO_ENGINE_DISPATCH_ARCH") != -1
    assert_true(refused2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
