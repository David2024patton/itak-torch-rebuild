# test_config_reasons.mojo - the config reasons
# module's defaults, parsers, and registry entries,
# added with the reason ledger lane (2026-12-04) in the
# same shape as the other modules' config tests.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults: the ledger off, its bound 1024.

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from config import (
    DEFAULT_REASON_LEDGER,
    DEFAULT_REASON_LEDGER_MAX_ENTRIES,
    EngineConfig,
    EnvView,
    knob_specs,
    knob_value,
    parse_reason_ledger,
    parse_reason_ledger_max_entries,
    parse_settings_text,
    settings_sections,
)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def test_reasons_knob_defaults_are_the_recorded_ones() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.reasons.enabled, DEFAULT_REASON_LEDGER)
    assert_false(cfg.reasons.enabled)
    assert_equal(
        cfg.reasons.max_entries, DEFAULT_REASON_LEDGER_MAX_ENTRIES
    )
    assert_equal(cfg.reasons.max_entries, 1024)
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_REASON_LEDGER"), String("False")
    )
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES"),
        String("1024"),
    )


def test_reasons_knobs_load_from_the_settings_file() raises:
    var view = _view_from(
        "[reasons]\nREASON_LEDGER = 1\nREASON_LEDGER_MAX_ENTRIES = 7\n"
    )
    assert_equal(
        view.source("MOJO_ENGINE_REASON_LEDGER"), String("file")
    )
    var cfg = EngineConfig.load_from(view)
    assert_true(cfg.reasons.enabled)
    assert_equal(cfg.reasons.max_entries, 7)
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_REASON_LEDGER"), String("True")
    )
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES"),
        String("7"),
    )


def test_parse_reason_ledger_flag() raises:
    assert_true(parse_reason_ledger("1"))
    assert_false(parse_reason_ledger("0"))
    var refused = String("")
    try:
        _ = parse_reason_ledger("2")
    except e:
        refused = String(e)
    assert_true(refused.find("mojo_engine_config:") != -1)
    assert_true(refused.find("MOJO_ENGINE_REASON_LEDGER") != -1)


def test_parse_reason_ledger_max_entries_refuses_by_name() raises:
    assert_equal(parse_reason_ledger_max_entries("4096"), 4096)
    var cases = List[String]()
    cases.append("0")
    cases.append("-3")
    cases.append("many")
    for i in range(len(cases)):
        var refused = String("")
        try:
            _ = parse_reason_ledger_max_entries(cases[i])
        except e:
            refused = String(e)
        assert_true(refused.find("mojo_engine_config:") != -1)
        assert_true(
            refused.find("MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES") != -1
        )


def test_reasons_knobs_are_registered_restart_only() raises:
    var specs = knob_specs()
    var saw_switch = False
    var saw_bound = False
    for i in range(len(specs)):
        if specs[i].env_name == "MOJO_ENGINE_REASON_LEDGER":
            saw_switch = True
            assert_equal(specs[i].section, String("reasons"))
            assert_true(specs[i].memory)
        if specs[i].env_name == "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES":
            saw_bound = True
            assert_equal(specs[i].section, String("reasons"))
            assert_true(specs[i].memory)
    assert_true(saw_switch)
    assert_true(saw_bound)
    var sections = settings_sections()
    var saw_section = False
    for i in range(len(sections)):
        if sections[i] == "reasons":
            saw_section = True
    assert_true(saw_section)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
