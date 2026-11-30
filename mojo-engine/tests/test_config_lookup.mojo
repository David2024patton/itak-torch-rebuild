# test_config_lookup.mojo - the config lookup module's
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
    DEFAULT_SPEC_LOOKUP,
    DEFAULT_SPEC_LOOKUP_HISTORY,
    DEFAULT_SPEC_LOOKUP_MAX_MATCH,
    DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
    DEFAULT_SPEC_LOOKUP_MIN_MATCH,
    DEFAULT_SPEC_LOOKUP_WINDOW,
    EngineConfig,
    parse_spec_lookup,
    parse_spec_lookup_history,
    parse_spec_lookup_max_match,
    parse_spec_lookup_max_proposals,
    parse_spec_lookup_min_match,
    parse_spec_lookup_window,
)


def test_spec_lookup_knob_defaults_are_inert() raises:
    # Wave L1 ships off, with the proven Rust NgramConfig
    # values recorded as the defaults.
    assert_equal(DEFAULT_SPEC_LOOKUP, False)
    assert_equal(DEFAULT_SPEC_LOOKUP_MAX_MATCH, 8)
    assert_equal(DEFAULT_SPEC_LOOKUP_MIN_MATCH, 2)
    assert_equal(DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS, 16)
    assert_equal(DEFAULT_SPEC_LOOKUP_WINDOW, 65536)
    assert_equal(DEFAULT_SPEC_LOOKUP_HISTORY, 1048576)
    var cfg = EngineConfig.load()
    assert_equal(cfg.lookup.enabled, False)
    assert_equal(cfg.lookup.max_match, 8)
    assert_equal(cfg.lookup.min_match, 2)
    assert_equal(cfg.lookup.max_proposals, 16)
    assert_equal(cfg.lookup.window, 65536)
    assert_equal(cfg.lookup.history, 1048576)

def test_parse_spec_lookup_knobs_accept_and_refuse() raises:
    assert_equal(parse_spec_lookup(String("1")), True)
    assert_equal(parse_spec_lookup(String("0")), False)
    assert_equal(parse_spec_lookup_max_match(String("5")), 5)
    assert_equal(parse_spec_lookup_min_match(String("1")), 1)
    assert_equal(parse_spec_lookup_max_proposals(String("24")), 24)
    # The window and history knobs take 0 (unbounded) as a
    # legal value, unlike the positive-only knobs.
    assert_equal(parse_spec_lookup_window(String("0")), 0)
    assert_equal(parse_spec_lookup_window(String("1024")), 1024)
    assert_equal(parse_spec_lookup_history(String("0")), 0)
    assert_equal(parse_spec_lookup_history(String("99")), 99)
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_SPEC_LOOKUP")))
    cases.append((1, String("0"), String("MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")))
    cases.append((2, String("-1"), String("MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")))
    cases.append(
        (3, String("x"), String("MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS"))
    )
    cases.append((4, String("-2"), String("MOJO_ENGINE_SPEC_LOOKUP_WINDOW")))
    cases.append((5, String("1.5"), String("MOJO_ENGINE_SPEC_LOOKUP_HISTORY")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_spec_lookup(raw)
            elif which == 1:
                _ = parse_spec_lookup_max_match(raw)
            elif which == 2:
                _ = parse_spec_lookup_min_match(raw)
            elif which == 3:
                _ = parse_spec_lookup_max_proposals(raw)
            elif which == 4:
                _ = parse_spec_lookup_window(raw)
            else:
                _ = parse_spec_lookup_history(raw)
            assert_true(False, "bad lookup knob must refuse: " + raw)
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
