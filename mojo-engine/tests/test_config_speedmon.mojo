# test_config_speedmon.mojo - the config speedmon
# module's defaults and parser refusals, added with the
# speed monitor lane (2026-12-04) in the same shape as
# the other modules' config tests.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults: the monitor off, a 100 ms slice,
# a 1,024-slice ring.

from std.testing import TestSuite, assert_equal, assert_true

from config import (
    DEFAULT_SPEED_MONITOR,
    DEFAULT_SPEEDMON_RING_SLICES,
    DEFAULT_SPEEDMON_SLICE_MS,
    EngineConfig,
    EnvView,
    knob_value,
    parse_settings_text,
    parse_speed_monitor,
    parse_speedmon_ring_slices,
    parse_speedmon_slice_ms,
)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def test_speedmon_knob_defaults_are_the_recorded_ones() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.speedmon.enabled, DEFAULT_SPEED_MONITOR)
    assert_equal(cfg.speedmon.enabled, False)
    assert_equal(cfg.speedmon.slice_ms, DEFAULT_SPEEDMON_SLICE_MS)
    assert_equal(cfg.speedmon.slice_ms, 100)
    assert_equal(cfg.speedmon.ring_slices, DEFAULT_SPEEDMON_RING_SLICES)
    assert_equal(cfg.speedmon.ring_slices, 1024)
    assert_equal(knob_value(cfg, "MOJO_ENGINE_SPEED_MONITOR"), String("False"))
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_SPEEDMON_SLICE_MS"), String("100")
    )
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_SPEEDMON_RING_SLICES"),
        String("1024"),
    )


def test_speedmon_knobs_load_from_the_settings_file() raises:
    var view = _view_from(
        "[speedmon]\n"
        "SPEED_MONITOR = 1\n"
        "SPEEDMON_SLICE_MS = 250\n"
        "SPEEDMON_RING_SLICES = 64\n"
    )
    assert_equal(view.source("MOJO_ENGINE_SPEED_MONITOR"), String("file"))
    var cfg = EngineConfig.load_from(view)
    assert_equal(cfg.speedmon.enabled, True)
    assert_equal(cfg.speedmon.slice_ms, 250)
    assert_equal(cfg.speedmon.ring_slices, 64)
    assert_equal(knob_value(cfg, "MOJO_ENGINE_SPEED_MONITOR"), String("True"))


def test_parse_speed_monitor_flag_spellings() raises:
    assert_equal(parse_speed_monitor("1"), True)
    assert_equal(parse_speed_monitor("0"), False)
    for raw in ["2", "yes", "on", ""]:
        var refused = String("")
        try:
            _ = parse_speed_monitor(raw)
        except e:
            refused = String(e)
        assert_true(refused.find("MOJO_ENGINE_SPEED_MONITOR") != -1)


def test_parse_speedmon_limits_refuse_by_name() raises:
    assert_equal(parse_speedmon_slice_ms("1"), 1)
    assert_equal(parse_speedmon_slice_ms("100"), 100)
    assert_equal(parse_speedmon_ring_slices("4096"), 4096)
    for raw in ["0", "-5", "abc"]:
        var refused = String("")
        try:
            _ = parse_speedmon_slice_ms(raw)
        except e:
            refused = String(e)
        assert_true(refused.find("MOJO_ENGINE_SPEEDMON_SLICE_MS") != -1)
        refused = String("")
        try:
            _ = parse_speedmon_ring_slices(raw)
        except e:
            refused = String(e)
        assert_true(refused.find("MOJO_ENGINE_SPEEDMON_RING_SLICES") != -1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
