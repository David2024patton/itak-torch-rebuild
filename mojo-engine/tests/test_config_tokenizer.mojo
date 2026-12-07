# test_config_tokenizer.mojo - the config tokenizer
# module's defaults and parser, added in cycle-3 fix
# G312: the tokenizer knob (MOJO_ENGINE_TOKENIZER_MERGE,
# cycle-2 fix G118) was the one config module with no
# per-module defaults test and no probe script. This
# file is that proof, in the same shape as the other
# modules' defaults tests.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults.

from std.testing import TestSuite, assert_equal, assert_true

from config import (
    DEFAULT_TOKENIZER_MERGE,
    EngineConfig,
    parse_tokenizer_merge,
)


def test_tokenizer_knob_default_is_the_recorded_one() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.tokenizer.merge, DEFAULT_TOKENIZER_MERGE)
    # The same value stated as a literal, copied from
    # src/config/tokenizer.mojo: the comparison above is
    # circular (load() reads the same constant), so this
    # pin is what makes a changed constant fail by name.
    assert_equal(cfg.tokenizer.merge, String("rescan"))


def test_tokenizer_merge_parser_accepts_both_variants() raises:
    assert_equal(parse_tokenizer_merge("rescan"), String("rescan"))
    assert_equal(parse_tokenizer_merge("queued"), String("queued"))


def test_tokenizer_merge_parser_refuses_bad_value_by_name() raises:
    var refused = False
    try:
        _ = parse_tokenizer_merge("maybe")
    except e:
        refused = (
            String(e).find("mojo_engine_config") >= 0
            and String(e).find("MOJO_ENGINE_TOKENIZER_MERGE") >= 0
        )
    assert_true(
        refused,
        "a bad merge value must refuse as mojo_engine_config naming the env var",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
