# test_serve_settings_reload.mojo - the live-reload plan
# (config/settings.mojo plan_reload, step 3 of the
# modularity restructure, 2026-11-30): behavior knobs
# apply with a named line, memory knobs refuse by name
# with the running value kept, and a merge that would
# break the one cross-class rule refuses whole.
#
# The plan is a pure function of two loaded configs, so
# it is tested here directly; the serve loop's wiring
# (watch, candidate load, adoption) is exercised by the
# serve surface itself. Configs are built from the
# per-module structs with named fields, the same shape
# the loaders produce.

from std.testing import TestSuite, assert_true, assert_equal, assert_false

from config import (
    EngineConfig,
    KernelsKnobs,
    LookupKnobs,
    ModelKnobs,
    PathsKnobs,
    PrefillKnobs,
    PrefixKnobs,
    SamplerKnobs,
    ServeKnobs,
    SpecKnobs,
    ReasonsKnobs,
    TelemetryKnobs,
    plan_reload,
)


def _line_with(lines: List[String], needle: String) -> Bool:
    for i in range(len(lines)):
        if lines[i].find(needle) != -1:
            return True
    return False


def test_behavior_change_applies() raises:
    var running = EngineConfig()
    var candidate = EngineConfig(
        sampler=SamplerKnobs(temperature=Float32(0.8)),
        serve=ServeKnobs(max_tokens=256),
    )
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 2)
    assert_equal(plan.refused, 0)
    assert_equal(plan.config.sampler.temperature, Float32(0.8))
    assert_equal(plan.config.serve.max_tokens, 256)
    assert_true(_line_with(plan.lines, "settings_reload_applied"))
    assert_true(_line_with(plan.lines, "SAMPLE_TEMPERATURE"))
    assert_true(_line_with(plan.lines, "old=0.0 new=0.8"))
    assert_true(_line_with(plan.lines, "SERVE_MAX_TOKENS"))


def test_memory_change_refuses_by_name() raises:
    var running = EngineConfig()
    var candidate = EngineConfig(model=ModelKnobs(context_len=65536))
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 0)
    assert_equal(plan.refused, 1)
    # The running value is kept in the merged config.
    assert_equal(plan.config.model.context_len, 131072)
    assert_true(
        _line_with(plan.lines, "settings_reload_restart_required")
    )
    assert_true(_line_with(plan.lines, "CONTEXT_LEN"))
    assert_true(_line_with(plan.lines, "running=131072 requested=65536"))


def test_mixed_candidate_applies_and_refuses() raises:
    var running = EngineConfig()
    var candidate = EngineConfig(
        model=ModelKnobs(context_len=65536),
        sampler=SamplerKnobs(top_k=40),
    )
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 1)
    assert_equal(plan.refused, 1)
    assert_equal(plan.config.sampler.top_k, 40)
    assert_equal(plan.config.model.context_len, 131072)


def test_identical_candidate_is_quiet() raises:
    var running = EngineConfig()
    var plan = plan_reload(running, EngineConfig())
    assert_equal(plan.applied, 0)
    assert_equal(plan.refused, 0)
    assert_equal(len(plan.lines), 0)


def test_iq_tables_dir_refuses_and_behavior_applies() raises:
    # Cycle-1 fix M1: MOJO_ENGINE_IQ_TABLES_DIR is a
    # memory knob; before the fix _copy_memory_knob had
    # no branch for it, so a reload silently adopted the
    # new dir while reporting it restart-required. One
    # edit changes the dir (memory) and top_k
    # (behavior): the plan must refuse the dir by name,
    # keep the running dir in the merged config, and
    # apply the behavior knob.
    var running = EngineConfig()
    var candidate = EngineConfig(
        kernels=KernelsKnobs(iq_tables_dir=String("/elsewhere/tables")),
        sampler=SamplerKnobs(top_k=40),
    )
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 1)
    assert_equal(plan.refused, 1)
    assert_equal(plan.config.sampler.top_k, 40)
    assert_equal(
        plan.config.kernels.iq_tables_dir,
        running.kernels.iq_tables_dir,
    )
    assert_true(
        _line_with(plan.lines, "settings_reload_restart_required")
    )
    assert_true(_line_with(plan.lines, "IQ_TABLES_DIR"))
    assert_true(
        _line_with(plan.lines, "requested=/elsewhere/tables")
    )


def test_merged_upstream_attn_combination_refuses_whole() raises:
    # Cycle-2 critic fix G083: running has the f32 cache
    # (memory class, kept) and upstream attention off;
    # the candidate turns the behavior-class upstream
    # attention knob on. The merged combination is one
    # resolution refuses, so the reload refuses whole
    # with the combination law's own name instead of
    # reporting the knob applied.
    var running = EngineConfig()
    var candidate = EngineConfig(
        prefill=PrefillKnobs(attn_upstream_bf16=True)
    )
    var refused = String("")
    try:
        _ = plan_reload(running, candidate)
    except e:
        refused = String(e)
    assert_true(
        refused.find(
            "path_combo_upstream_attn_needs_bf16_or_fp8_cache"
        )
        != -1
    )


def test_merged_unbuilt_operand_refuses_whole() raises:
    # Cycle-2 critic fix G083: a candidate whose only
    # change is the bf16 matmul operand (behavior class)
    # merges into a combination resolve_paths refuses as
    # unbuilt, so the reload refuses whole by that name.
    var running = EngineConfig()
    var candidate = EngineConfig(
        paths=PathsKnobs(
            matmul_operand=String("bf16"), matmul_operand_set=True
        )
    )
    var refused = String("")
    try:
        _ = plan_reload(running, candidate)
    except e:
        refused = String(e)
    assert_true(refused.find("path_route_unbuilt") != -1)


def test_merged_exclusivity_refuses_whole() raises:
    # Running has the memory-class draft source on; the
    # candidate turns the behavior-class one on. Neither
    # config alone is invalid, but the merge would be,
    # so the reload refuses with load()'s own error.
    var running = EngineConfig(spec=SpecKnobs(dflash=True))
    var candidate = EngineConfig(lookup=LookupKnobs(enabled=True))
    var refused = String("")
    try:
        _ = plan_reload(running, candidate)
    except e:
        refused = String(e)
    assert_true(refused.find("each select a draft source") != -1)


def test_cycle3_memory_completions_refuse_by_name() raises:
    # Cycle-3 fix G007: _copy_memory_knob had no branch
    # for seven memory knobs (TELEMETRY, OTEL_FLUSH_MODE,
    # REASON_LEDGER, REASON_LEDGER_MAX_ENTRIES,
    # SERVE_HISTORY_CACHE, SERVE_REGISTRY_CACHE,
    # SERVE_MODEL_LIFETIME), so a live reload silently
    # adopted their candidate values. A candidate
    # changing three of them must refuse all three by
    # name and keep the running values in the merged
    # config.
    var running = EngineConfig()
    var candidate = EngineConfig(
        serve=ServeKnobs(model_lifetime=String("resident")),
        telemetry=TelemetryKnobs(flush_mode=String("deferred")),
        reasons=ReasonsKnobs(enabled=True),
    )
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 0)
    assert_equal(plan.refused, 3)
    assert_equal(
        plan.config.serve.model_lifetime,
        running.serve.model_lifetime,
    )
    assert_equal(
        plan.config.telemetry.flush_mode,
        running.telemetry.flush_mode,
    )
    assert_equal(plan.config.reasons.enabled, running.reasons.enabled)
    assert_true(
        _line_with(plan.lines, "settings_reload_restart_required")
    )
    assert_true(_line_with(plan.lines, "SERVE_MODEL_LIFETIME"))
    assert_true(_line_with(plan.lines, "OTEL_FLUSH_MODE"))
    assert_true(_line_with(plan.lines, "REASON_LEDGER"))


def test_prefix_max_blocks_change_refuses_by_name() raises:
    # Cycle-3 fix G198 (S3-F2): PREFIX_MAX_BLOCKS is the
    # prefix pool's construction-time capacity, flipped
    # to memory class with the six kv/rope construction
    # knobs. A candidate changing it refuses by name and
    # keeps the running value, instead of reporting an
    # apply the constructed pool would never see.
    var running = EngineConfig()
    var candidate = EngineConfig(prefix=PrefixKnobs(max_blocks=512))
    var plan = plan_reload(running, candidate)
    assert_equal(plan.applied, 0)
    assert_equal(plan.refused, 1)
    assert_equal(plan.config.prefix.max_blocks, running.prefix.max_blocks)
    assert_true(
        _line_with(plan.lines, "settings_reload_restart_required")
    )
    assert_true(_line_with(plan.lines, "PREFIX_MAX_BLOCKS"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
