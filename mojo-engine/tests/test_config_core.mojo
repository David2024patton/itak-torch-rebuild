# test_config_core.mojo - the config core's own proofs:
# the orchestrator's clean-env defaults (moved verbatim
# from test_config.mojo in the config split, 2026-11-30)
# and the EnvView lookup seam's contract.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults. Env override and bad-value behavior
# at process level are covered by tests/config_probe.mojo
# driven from tests/run_tests.sh.

from std.testing import TestSuite, assert_true, assert_equal

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    DEFAULT_CONTEXT_LEN,
    DEFAULT_GPU_BUDGET_BYTES,
    DEFAULT_GEMM_TILED_MIN_BATCH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PREFILL_GEMM_MIN_BATCH,
    EngineConfig,
    EnvView,
)


def test_defaults_in_clean_env() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.model.context_len, DEFAULT_CONTEXT_LEN)
    assert_equal(cfg.model.model_path, DEFAULT_MODEL_PATH)
    assert_equal(cfg.model.context_len, 131072)
    assert_equal(cfg.model.gpu_budget_bytes, DEFAULT_GPU_BUDGET_BYTES)
    assert_equal(cfg.attention.tile_positions, DEFAULT_ATTN_TILE_POSITIONS)
    assert_equal(cfg.attention.max_splits, DEFAULT_ATTN_MAX_SPLITS)
    assert_equal(
        cfg.attention.split_span_positions, DEFAULT_ATTN_SPLIT_SPAN_POSITIONS
    )
    assert_equal(cfg.prefill.gemm_min_batch, DEFAULT_PREFILL_GEMM_MIN_BATCH)
    assert_equal(cfg.prefill.gemm_tiled_min_batch, DEFAULT_GEMM_TILED_MIN_BATCH)
    assert_equal(cfg.prefill.gemm_min_batch, 2)
    assert_equal(cfg.prefill.gemm_tiled_min_batch, 8)


def test_env_view_unset_name_is_none() raises:
    # The lookup seam's contract: a name the environment
    # does not provide reads as None, never as an empty
    # string each caller must special-case. (Provided and
    # empty values are exercised at process level by the
    # config probe; a test process cannot set its own
    # environment portably.)
    var view = EnvView()
    assert_true(not view.get("MOJO_ENGINE_DEFINITELY_UNSET_KNOB"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
