# test_config_sampler.mojo - the config sampler module's
# defaults, added in the config split (2026-11-30): the
# sampler knobs had parse-level tests in test_sampler.mojo
# but no load-level defaults proof in test_config.mojo.
# This file is that proof, in the same shape as the other
# modules' defaults tests.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults.

from std.testing import TestSuite, assert_equal

from config import (
    DEFAULT_SAMPLE_MIN_P,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_TEMPERATURE,
    DEFAULT_SAMPLE_TOP_K,
    DEFAULT_SAMPLE_TOP_P,
    EngineConfig,
)


def test_sampler_knob_defaults_are_the_recorded_ones() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.sampler.temperature, DEFAULT_SAMPLE_TEMPERATURE)
    assert_equal(cfg.sampler.top_k, DEFAULT_SAMPLE_TOP_K)
    assert_equal(cfg.sampler.top_p, DEFAULT_SAMPLE_TOP_P)
    assert_equal(cfg.sampler.seed, DEFAULT_SAMPLE_SEED)
    assert_equal(cfg.sampler.min_p, DEFAULT_SAMPLE_MIN_P)
    # The same values stated as literals, copied from the
    # DEFAULT_* constants in src/config/sampler.mojo: the
    # comparisons above are circular (load() reads the same
    # constants), so these pins are what makes a changed
    # constant fail this test by name.
    assert_equal(cfg.sampler.temperature, Float32(0.0))
    assert_equal(cfg.sampler.top_k, 0)
    assert_equal(cfg.sampler.top_p, Float32(1.0))
    assert_equal(cfg.sampler.seed, UInt64(0))
    assert_equal(cfg.sampler.min_p, Float32(0.0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
