# test_config_spec.mojo - the config spec module's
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
    DEFAULT_SPEC_BURST_MAX,
    DEFAULT_SPEC_BURST_MIN,
    DEFAULT_SPEC_DEPTH,
    DEFAULT_SPEC_DFLASH,
    DEFAULT_SPEC_DRAFT_PATH,
    DEFAULT_SPEC_VERIFY_MAX_T,
    DEFAULT_SPEC_VERIFY_MIN_T,
    DEFAULT_SPEC_VERIFY_RESIDENT,
    EngineConfig,
    parse_spec_burst_max,
    parse_spec_burst_min,
    parse_spec_depth,
    parse_spec_dflash,
    parse_spec_draft_path,
    parse_spec_verify_max_t,
    parse_spec_verify_min_t,
    parse_spec_verify_resident,
)


def test_spec_knob_defaults_are_inert() raises:
    # PL-SPEC ships off (same earning-a-default rule as F1-B):
    # no flag, no draft path, and the recorded burst / verify
    # ranges from the harvested design notes.
    assert_equal(DEFAULT_SPEC_DFLASH, False)
    assert_equal(DEFAULT_SPEC_DRAFT_PATH, String(""))
    assert_equal(DEFAULT_SPEC_DEPTH, 4)
    assert_equal(DEFAULT_SPEC_BURST_MIN, 2)
    assert_equal(DEFAULT_SPEC_BURST_MAX, 6)
    assert_equal(DEFAULT_SPEC_VERIFY_MIN_T, 2)
    assert_equal(DEFAULT_SPEC_VERIFY_MAX_T, 8)
    var cfg = EngineConfig.load()
    assert_equal(cfg.spec.dflash, False)
    assert_equal(cfg.spec.draft_path, String(""))
    assert_equal(cfg.spec.depth, 4)
    assert_equal(cfg.spec.burst_min, 2)
    assert_equal(cfg.spec.burst_max, 6)
    assert_equal(cfg.spec.verify_min_t, 2)
    assert_equal(cfg.spec.verify_max_t, 8)
    # Beat-It Wave 10: the resident verify route ships
    # off, with its _set record unset (no operator
    # opt-out standing).
    assert_equal(DEFAULT_SPEC_VERIFY_RESIDENT, False)
    assert_equal(cfg.spec.verify_resident, False)
    assert_equal(cfg.spec.verify_resident_set, False)

def test_parse_spec_knobs_accept_and_refuse() raises:
    assert_equal(parse_spec_dflash(String("1")), True)
    assert_equal(parse_spec_dflash(String("0")), False)
    assert_equal(parse_spec_depth(String("3")), 3)
    assert_equal(parse_spec_burst_min(String("2")), 2)
    assert_equal(parse_spec_burst_max(String("6")), 6)
    assert_equal(parse_spec_verify_min_t(String("2")), 2)
    assert_equal(parse_spec_verify_max_t(String("8")), 8)
    assert_equal(parse_spec_verify_resident(String("1")), True)
    assert_equal(parse_spec_verify_resident(String("0")), False)
    assert_equal(
        parse_spec_draft_path(String("/tmp/d.gguf")), String("/tmp/d.gguf")
    )
    # Bad spellings refuse, naming mojo_engine_config and the
    # knob's own env var.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_SPEC_DFLASH")))
    cases.append((1, String("0"), String("MOJO_ENGINE_SPEC_DEPTH")))
    cases.append((1, String("-2"), String("MOJO_ENGINE_SPEC_DEPTH")))
    cases.append((2, String("x"), String("MOJO_ENGINE_SPEC_BURST_MIN")))
    cases.append((3, String(""), String("MOJO_ENGINE_SPEC_BURST_MAX")))
    cases.append((4, String("1.5"), String("MOJO_ENGINE_SPEC_VERIFY_MIN_T")))
    cases.append((5, String("abc"), String("MOJO_ENGINE_SPEC_VERIFY_MAX_T")))
    cases.append((6, String(""), String("MOJO_ENGINE_SPEC_DRAFT_PATH")))
    cases.append(
        (7, String("yes"), String("MOJO_ENGINE_SPEC_VERIFY_RESIDENT"))
    )
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_spec_dflash(raw)
            elif which == 1:
                _ = parse_spec_depth(raw)
            elif which == 2:
                _ = parse_spec_burst_min(raw)
            elif which == 3:
                _ = parse_spec_burst_max(raw)
            elif which == 4:
                _ = parse_spec_verify_min_t(raw)
            elif which == 5:
                _ = parse_spec_verify_max_t(raw)
            elif which == 7:
                _ = parse_spec_verify_resident(raw)
            else:
                _ = parse_spec_draft_path(raw)
            assert_true(False, "bad spec knob must refuse: " + raw)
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
