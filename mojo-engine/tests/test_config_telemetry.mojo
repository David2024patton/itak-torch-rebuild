# test_config_telemetry.mojo - the config telemetry
# module's defaults and parser refusals, added with the
# OTEL exporter lane (2026-12-02) in the same shape as the
# other modules' config tests.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults: the endpoint empty, the exporter
# disabled.

from std.testing import TestSuite, assert_equal, assert_true

from config import (
    DEFAULT_OTEL_ENDPOINT,
    EngineConfig,
    EnvView,
    TelemetryKnobs,
    knob_value,
    parse_otel_endpoint,
    parse_settings_text,
    telemetry_export_endpoint,
)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def test_telemetry_knob_defaults_are_the_recorded_ones() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.telemetry.endpoint, DEFAULT_OTEL_ENDPOINT)
    assert_equal(cfg.telemetry.endpoint, String(""))
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_OTEL_ENDPOINT"), String("")
    )


def test_telemetry_endpoint_loads_from_the_settings_file() raises:
    var view = _view_from(
        "[telemetry]\nOTEL_ENDPOINT = http://127.0.0.1:4318\n"
    )
    assert_equal(
        view.source("MOJO_ENGINE_OTEL_ENDPOINT"), String("file")
    )
    var cfg = EngineConfig.load_from(view)
    assert_equal(
        cfg.telemetry.endpoint, String("http://127.0.0.1:4318")
    )
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_OTEL_ENDPOINT"),
        String("http://127.0.0.1:4318"),
    )


def test_parse_otel_endpoint_accepts_collector_urls() raises:
    assert_equal(
        parse_otel_endpoint("http://127.0.0.1:4318"),
        String("http://127.0.0.1:4318"),
    )
    # Cycle-3 fix G177 (S2E-F5): https refuses at load by
    # name (the exporter has no TLS); it used to be
    # accepted here and could never deliver a span.
    var refused = String("")
    try:
        _ = parse_otel_endpoint("https://collector.example:4318/base")
    except e:
        refused = String(e)
    assert_true(refused.find("uses https") != -1)


def test_parse_otel_endpoint_refuses_by_name() raises:
    var cases = List[String]()
    cases.append("127.0.0.1:4318")
    cases.append("ftp://127.0.0.1:4318")
    cases.append("http://")
    cases.append("http:///traces")
    cases.append("http://exa mple:4318")
    for i in range(len(cases)):
        var refused = String("")
        try:
            _ = parse_otel_endpoint(cases[i])
        except e:
            refused = String(e)
        assert_true(refused.find("mojo_engine_config:") != -1)
        assert_true(
            refused.find("MOJO_ENGINE_OTEL_ENDPOINT") != -1
        )


def test_telemetry_mode_gates_the_export_endpoint() raises:
    # Cycle-3 critic fix G016 (S1-15 / S2E-F1): the
    # mode gates the endpoint at the sink construction
    # sites. off and diag (the default) construct the
    # sink disabled even with an endpoint set; otel
    # passes the configured endpoint through.
    var endpoint = String("http://127.0.0.1:4318")
    assert_equal(
        telemetry_export_endpoint(
            TelemetryKnobs(endpoint=endpoint, mode=String("off"))
        ),
        String(""),
    )
    assert_equal(
        telemetry_export_endpoint(
            TelemetryKnobs(endpoint=endpoint, mode=String("diag"))
        ),
        String(""),
    )
    assert_equal(
        telemetry_export_endpoint(
            TelemetryKnobs(endpoint=endpoint, mode=String("otel"))
        ),
        endpoint,
    )
    assert_equal(
        telemetry_export_endpoint(TelemetryKnobs(endpoint=endpoint)),
        String(""),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
