# test_config_serve.mojo - the config serve module's
# defaults and its cross-knob rule, added in the config
# split (2026-11-30): the serve knobs had parse-level
# tests in test_serve.mojo but no load-level defaults
# proof in test_config.mojo, and validate_serve (the
# default-vs-max tokens rule) had no direct unit test.
# This file is both proofs.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults.

from std.testing import TestSuite, assert_true, assert_equal

from config import (
    DEFAULT_GPU_PEAK_BANDWIDTH_GBPS,
    DEFAULT_SERVE_ATTACH_WARN_TOKENS,
    DEFAULT_SERVE_BACKEND_TARGET,
    DEFAULT_SERVE_DEBUG_RING_LINES,
    DEFAULT_SERVE_HISTORY_DIR,
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_MAX_BODY_BYTES,
    DEFAULT_SERVE_MAX_CONTEXT_BYTES,
    DEFAULT_SERVE_MAX_TOKENS,
    DEFAULT_SERVE_DEFAULT_MAX_TOKENS,
    DEFAULT_SERVE_MODELS_DIR,
    DEFAULT_SERVE_PORT,
    EngineConfig,
    ServeKnobs,
    validate_serve,
)


def test_serve_knob_defaults_are_the_recorded_ones() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.serve.host, DEFAULT_SERVE_HOST)
    assert_equal(cfg.serve.port, DEFAULT_SERVE_PORT)
    assert_equal(cfg.serve.max_body_bytes, DEFAULT_SERVE_MAX_BODY_BYTES)
    assert_equal(
        cfg.serve.default_max_tokens, DEFAULT_SERVE_DEFAULT_MAX_TOKENS
    )
    assert_equal(cfg.serve.max_tokens, DEFAULT_SERVE_MAX_TOKENS)
    assert_equal(cfg.serve.debug_ring_lines, DEFAULT_SERVE_DEBUG_RING_LINES)
    assert_equal(cfg.serve.max_context_bytes, DEFAULT_SERVE_MAX_CONTEXT_BYTES)
    assert_equal(cfg.serve.history_dir, DEFAULT_SERVE_HISTORY_DIR)
    assert_equal(cfg.serve.models_dir, DEFAULT_SERVE_MODELS_DIR)
    assert_equal(cfg.serve.backend_target, DEFAULT_SERVE_BACKEND_TARGET)
    assert_equal(cfg.serve.attach_warn_tokens, DEFAULT_SERVE_ATTACH_WARN_TOKENS)
    assert_equal(
        cfg.serve.gpu_peak_bandwidth_gbps, DEFAULT_GPU_PEAK_BANDWIDTH_GBPS
    )


def test_serve_validate_refuses_default_over_max() raises:
    var refused = False
    try:
        validate_serve(ServeKnobs(default_max_tokens=600, max_tokens=512))
    except e:
        refused = "MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS" in String(e)
    assert_true(refused)
    validate_serve(ServeKnobs(default_max_tokens=512, max_tokens=512))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
