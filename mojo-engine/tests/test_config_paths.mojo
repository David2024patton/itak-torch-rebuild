# test_config_paths.mojo - the config paths module
# (Pathways Stage 1, 2026-12-02; Stage 2 additions
# marked): defaults (the reference combination), the
# parsers' named refusals, preset resolution with
# per-slot overrides, the combination-legality
# refusals by name, the one bytes-per-element
# definition and the Glimmer repricing read-back, the
# settings-file layer, and the live-reload classes.
# Stage 2: the f16 cache route resolves, the matmul
# operand constraint binds the prefill flags in
# dispatched_flags, and the upstream-attention
# combination law refuses by name. Half B landing:
# the law's refusal text is upstream_attn_combo_error
# verbatim, asserted below (one law, one text).
#
# Pathways Stage 3 (2026-12-02) moves cache_fp8 out of
# the unbuilt set: it resolves, and its combination is
# bound by the read-route rule
# (path_combo_fp8_needs_read_route), proved below
# against the closed capability table.
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return
# the recorded defaults.

from std.testing import TestSuite, assert_equal, assert_true

from config import (
    EngineConfig,
    EnvView,
    PathsKnobs,
    attention_route_fp8_read,
    cache_bytes_per_element,
    check_fp8_read_route,
    check_upstream_attn_combination,
    knob_value,
    upstream_attn_combo_error,
    parse_activation_dtype,
    parse_cache_dtype,
    parse_cache_layout,
    parse_matmul_operand,
    parse_path_preset,
    parse_sample_path,
    sample_path_slot_line,
    parse_settings_text,
    plan_reload,
    preset_by_name,
    resolve_paths,
)
from dispatch.table import dispatched_flags
from kv.cache import glimmer_layer_pattern, kv_size_accounting


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def _refusal_of_cache_dtype(dtype: String) -> String:
    var knobs = PathsKnobs()
    knobs.cache_dtype = dtype
    knobs.cache_dtype_set = True
    try:
        _ = resolve_paths(knobs)
    except e:
        return String(e)
    return String("")


def test_paths_defaults_are_the_reference_combination() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.paths.preset, String("reference"))
    assert_equal(cfg.paths.cache_dtype, String("f32"))
    assert_equal(cfg.paths.cache_layout, String("contiguous"))
    assert_equal(cfg.paths.matmul_operand, String("f32"))
    assert_equal(cfg.paths.activation_dtype, String("f32"))
    assert_true(not cfg.paths.cache_dtype_set)
    assert_true(not cfg.paths.cache_layout_set)
    assert_true(not cfg.paths.matmul_operand_set)
    assert_true(not cfg.paths.activation_dtype_set)
    assert_equal(cfg.paths.preset_source, String("default"))
    assert_equal(knob_value(cfg, "MOJO_ENGINE_PATH_PRESET"), String("reference"))
    assert_equal(knob_value(cfg, "MOJO_ENGINE_CACHE_DTYPE"), String("f32"))
    # Cycle-2 fix G116: the sample-path slot defaults to
    # the standing host pick, unset.
    assert_equal(cfg.paths.sample_path, String("host"))
    assert_true(not cfg.paths.sample_path_set)
    assert_equal(knob_value(cfg, "MOJO_ENGINE_SAMPLE_PATH"), String("host"))


def test_parsers_accept_the_legal_values() raises:
    assert_equal(parse_path_preset("reference"), String("reference"))
    assert_equal(parse_path_preset("bf16_cache"), String("bf16_cache"))
    for v in ["f32", "bf16", "f16", "fp8", "i8", "fp4"]:
        assert_equal(parse_cache_dtype(v), v)
    assert_equal(parse_cache_layout("contiguous"), String("contiguous"))
    assert_equal(parse_cache_layout("paged"), String("paged"))
    for v in ["f32", "f16", "bf16"]:
        assert_equal(parse_matmul_operand(v), v)
    for v in ["f32", "bf16", "f16"]:
        assert_equal(parse_activation_dtype(v), v)
    assert_equal(parse_sample_path("host"), String("host"))
    assert_equal(parse_sample_path("device"), String("device"))


def test_parsers_refuse_unknown_values_by_name() raises:
    var refused = List[String]()
    try:
        _ = parse_path_preset("fp8_economy")
    except e:
        refused.append(String(e))
    try:
        _ = parse_cache_dtype("f64")
    except e:
        refused.append(String(e))
    try:
        _ = parse_cache_layout("blocked")
    except e:
        refused.append(String(e))
    try:
        _ = parse_matmul_operand("i8")
    except e:
        refused.append(String(e))
    try:
        _ = parse_activation_dtype("fp8")
    except e:
        refused.append(String(e))
    try:
        _ = parse_sample_path("pooled")
    except e:
        refused.append(String(e))
    assert_equal(len(refused), 6)
    assert_true(refused[0].find("paths_bad_preset") != -1)
    assert_true(refused[0].find("MOJO_ENGINE_PATH_PRESET") != -1)
    assert_true(refused[1].find("paths_bad_cache_dtype") != -1)
    assert_true(refused[2].find("paths_bad_cache_layout") != -1)
    assert_true(refused[3].find("paths_bad_matmul_operand") != -1)
    assert_true(refused[4].find("paths_bad_activation_dtype") != -1)
    assert_true(refused[5].find("paths_bad_sample_path") != -1)
    assert_true(refused[5].find("MOJO_ENGINE_SAMPLE_PATH") != -1)


def test_sample_path_stamped_on_effective_flags() raises:
    # Cycle-2 fix G187: dispatched_flags stamps the
    # resolved sample_path on both the unset (default)
    # and set (knob) configurations, and the slot line
    # the resolution emits is the builder's exact text.
    var cfg = EngineConfig.load()
    var flags = dispatched_flags(cfg)
    assert_equal(flags.sample_path, String("host"))
    assert_equal(
        sample_path_slot_line(flags.sample_path, "default"),
        String("paths.slot slot=sample_path route=host source=default"),
    )
    var view = _view_from("[paths]\nSAMPLE_PATH = device\n")
    var cfg2 = EngineConfig.load_from(view)
    var flags2 = dispatched_flags(cfg2)
    assert_equal(flags2.sample_path, String("device"))
    assert_equal(
        sample_path_slot_line(flags2.sample_path, "knob"),
        String("paths.slot slot=sample_path route=device source=knob"),
    )


def test_preset_table_holds_only_earned_presets() raises:
    # Part 3.3: a preset name is data only after its
    # combination is tested and recorded. The table
    # holds the standing combination and bf16_cache,
    # earned by the Stage 1 card windows of 2026-12-02
    # (golden 8/8 token-identical; DECISIONS.md records
    # the combination). Unearned names still refuse as
    # unknown preset names.
    var reference = preset_by_name("reference")
    assert_true(reference)
    assert_equal(reference.value().cache_dtype, String("f32"))
    var bf16_cache = preset_by_name("bf16_cache")
    assert_true(bf16_cache)
    assert_equal(bf16_cache.value().cache_dtype, String("bf16"))
    assert_equal(bf16_cache.value().cache_layout, String("contiguous"))
    assert_equal(bf16_cache.value().matmul_operand, String("f32"))
    assert_equal(bf16_cache.value().activation_dtype, String("f32"))
    assert_true(not preset_by_name("fp8_economy"))


def test_resolution_default_combination_and_lines() raises:
    var resolved = resolve_paths(PathsKnobs())
    assert_equal(resolved.preset, String("reference"))
    assert_equal(resolved.cache_dtype, String("f32"))
    assert_equal(resolved.cache_layout, String("contiguous"))
    assert_equal(resolved.matmul_operand, String("f32"))
    assert_equal(resolved.activation_dtype, String("f32"))
    assert_equal(len(resolved.lines), 5)
    assert_equal(
        resolved.lines[0],
        String("paths.select preset=reference source=default"),
    )
    assert_equal(
        resolved.lines[1],
        String("paths.slot slot=cache_dtype route=cache_f32 source=default"),
    )
    assert_equal(
        resolved.lines[2],
        String(
            "paths.slot slot=cache_layout route=layout_contiguous"
            " source=default"
        ),
    )
    assert_equal(
        resolved.lines[3],
        String("paths.slot slot=matmul_operand route=f32 source=default"),
    )
    assert_equal(
        resolved.lines[4],
        String(
            "paths.slot slot=activation_dtype route=act_f32 source=default"
        ),
    )


def test_resolution_slot_override_wins_over_preset() raises:
    var knobs = PathsKnobs()
    knobs.cache_dtype = "bf16"
    knobs.cache_dtype_set = True
    var resolved = resolve_paths(knobs)
    assert_equal(resolved.cache_dtype, String("bf16"))
    assert_equal(resolved.cache_layout, String("contiguous"))
    assert_equal(
        resolved.lines[1],
        String("paths.slot slot=cache_dtype route=cache_bf16 source=knob"),
    )
    assert_equal(
        resolved.lines[2],
        String(
            "paths.slot slot=cache_layout route=layout_contiguous"
            " source=default"
        ),
    )


def test_resolution_bf16_cache_preset_is_the_base_layer() raises:
    # The earned preset as data: selecting it resolves
    # the recorded combination (cache dtype bf16, every
    # other slot on its standing route), and an explicit
    # slot knob still overrides the preset's value.
    var knobs = PathsKnobs()
    knobs.preset = "bf16_cache"
    var resolved = resolve_paths(knobs)
    assert_equal(resolved.preset, String("bf16_cache"))
    assert_equal(resolved.cache_dtype, String("bf16"))
    assert_equal(resolved.cache_layout, String("contiguous"))
    assert_equal(resolved.matmul_operand, String("f32"))
    assert_equal(resolved.activation_dtype, String("f32"))
    assert_equal(
        resolved.lines[1],
        String("paths.slot slot=cache_dtype route=cache_bf16 source=preset"),
    )
    var overridden = PathsKnobs()
    overridden.preset = "bf16_cache"
    overridden.cache_dtype = "f32"
    overridden.cache_dtype_set = True
    var resolved2 = resolve_paths(overridden)
    assert_equal(resolved2.cache_dtype, String("f32"))


def test_resolution_refuses_unbuilt_cache_routes_by_name() raises:
    # f16 left this list at Stage 2 and fp8 at Stage 3
    # (both routes are built); i8 / fp4 still refuse by
    # name.
    for dtype in ["i8", "fp4"]:
        var refused = _refusal_of_cache_dtype(dtype)
        assert_true(refused.find("path_route_unbuilt") != -1)
        assert_true(refused.find("slot=cache_dtype") != -1)
        assert_true(refused.find("route=cache_" + dtype) != -1)


def test_resolution_builds_the_f16_cache_route() raises:
    # Stage 2: CACHE_DTYPE=f16 resolves to the built
    # cache_f16 route (the refusal it replaces named
    # this stage), on its own and as an override over
    # the bf16_cache preset.
    var knobs = PathsKnobs()
    knobs.cache_dtype = String("f16")
    knobs.cache_dtype_set = True
    var resolved = resolve_paths(knobs)
    assert_equal(resolved.cache_dtype, String("f16"))
    assert_equal(resolved.preset, String("reference"))
    var knobs2 = PathsKnobs()
    knobs2.preset = String("bf16_cache")
    knobs2.cache_dtype = String("f16")
    knobs2.cache_dtype_set = True
    var resolved2 = resolve_paths(knobs2)
    assert_equal(resolved2.cache_dtype, String("f16"))
    assert_equal(resolved2.preset, String("bf16_cache"))


def test_resolution_fp8_resolves_through_the_standing_route() raises:
    # Stage 3: cache_fp8 is built. Resolution succeeds
    # against the standing attention route (attn_f32,
    # the dequantize-on-read route), and the slot line
    # names the route.
    var knobs = PathsKnobs()
    knobs.cache_dtype = "fp8"
    knobs.cache_dtype_set = True
    var resolved = resolve_paths(knobs)
    assert_equal(resolved.cache_dtype, String("fp8"))
    assert_equal(
        resolved.lines[1],
        String("paths.slot slot=cache_dtype route=cache_fp8 source=knob"),
    )
    # The fp8_economy preset is NOT seeded by the build:
    # Tier 2 presets earn seeding from card proof, which
    # is owed (design Part 3.3).
    assert_true(not preset_by_name("fp8_economy"))


def test_fp8_read_route_capability_table_is_closed() raises:
    # Design Part 3.2, as corrected at cycle 3 (G048):
    # exactly one route carries an FP8 read path after
    # stage 3. The upstream route is not one: it reads
    # the cache_bf16 store only, and its FP8 operand
    # feed is unbuilt.
    assert_true(attention_route_fp8_read("attn_f32"))
    assert_true(not attention_route_fp8_read("attn_upstream_bf16"))
    assert_true(not attention_route_fp8_read("attn_state"))
    assert_true(not attention_route_fp8_read("attn_f16"))
    assert_true(not attention_route_fp8_read(""))


def test_fp8_read_route_rule_refuses_by_name() raises:
    # cache_fp8 through a route with no FP8 reader
    # refuses with the combination name, naming both
    # routes.
    var refused = String("")
    try:
        check_fp8_read_route("fp8", "attn_state")
    except e:
        refused = String(e)
    assert_true(refused.find("path_combo_fp8_needs_read_route") != -1)
    assert_true(refused.find("cache_fp8") != -1)
    assert_true(refused.find("attn_state") != -1)
    # The one legal route passes, and the rule binds
    # the fp8 combination only: another dtype with the
    # same attention route is untouched by it.
    check_fp8_read_route("fp8", "attn_f32")
    check_fp8_read_route("f32", "attn_state")
    check_fp8_read_route("bf16", "attn_state")
    # The upstream pairing refuses by name (cycle-3
    # correction, G048): the route has no FP8 read
    # path as built, so the closed table refuses the
    # combination here instead of passing it through
    # to the store gate.
    var refused_up = String("")
    try:
        check_fp8_read_route("fp8", "attn_upstream_bf16")
    except e:
        refused_up = String(e)
    assert_true(refused_up.find("path_combo_fp8_needs_read_route") != -1)
    assert_true(refused_up.find("cache_fp8") != -1)
    assert_true(refused_up.find("attn_upstream_bf16") != -1)
    # Resolution itself enforces the rule when a
    # non-standing attention route is supplied (the
    # Half B selector's future call shape).
    var knobs = PathsKnobs()
    knobs.cache_dtype = "fp8"
    knobs.cache_dtype_set = True
    var refused2 = String("")
    try:
        _ = resolve_paths(knobs, String("attn_state"))
    except e:
        refused2 = String(e)
    assert_true(refused2.find("path_combo_fp8_needs_read_route") != -1)
    # Resolution refuses the upstream pairing by the
    # same name (G048): resolve_paths runs the read
    # route check against the supplied route.
    var refused3 = String("")
    try:
        _ = resolve_paths(knobs, String("attn_upstream_bf16"))
    except e:
        refused3 = String(e)
    assert_true(refused3.find("path_combo_fp8_needs_read_route") != -1)


def test_resolution_refuses_paged_layout_by_its_combo_name() raises:
    var knobs = PathsKnobs()
    knobs.cache_layout = "paged"
    knobs.cache_layout_set = True
    var refused = String("")
    try:
        _ = resolve_paths(knobs)
    except e:
        refused = String(e)
    assert_true(refused.find("path_combo_paged_needs_trigger") != -1)
    assert_true(refused.find("route=layout_paged") != -1)


def test_resolution_refuses_unbuilt_activation_and_matmul() raises:
    var knobs = PathsKnobs()
    knobs.activation_dtype = "bf16"
    knobs.activation_dtype_set = True
    var refused = String("")
    try:
        _ = resolve_paths(knobs)
    except e:
        refused = String(e)
    assert_true(refused.find("path_route_unbuilt") != -1)
    assert_true(refused.find("route=act_bf16") != -1)
    var knobs2 = PathsKnobs()
    knobs2.matmul_operand = "bf16"
    knobs2.matmul_operand_set = True
    var refused2 = String("")
    try:
        _ = resolve_paths(knobs2)
    except e:
        refused2 = String(e)
    assert_true(refused2.find("path_route_unbuilt") != -1)
    assert_true(refused2.find("route=dequant_bf16") != -1)


def test_bytes_per_element_definition() raises:
    assert_equal(cache_bytes_per_element("f32"), 4)
    assert_equal(cache_bytes_per_element("bf16"), 2)
    assert_equal(cache_bytes_per_element("f16"), 2)
    assert_equal(cache_bytes_per_element("fp8"), 1)
    assert_equal(cache_bytes_per_element("i8"), 1)
    var refused = String("")
    try:
        _ = cache_bytes_per_element("fp4")
    except e:
        refused = String(e)
    assert_true(refused.find("path_route_unbuilt") != -1)
    var refused2 = String("")
    try:
        _ = cache_bytes_per_element("f64")
    except e:
        refused2 = String(e)
    assert_true(refused2.find("paths_bad_cache_dtype") != -1)


def test_glimmer_repricing_readback() raises:
    # The design's repricing figures, read back through
    # the one definition at Glimmer geometry (52 layers,
    # 13 global + 39 windowed at 2048, 2 KV heads, head
    # dim 128, context 131,072).
    var pattern = glimmer_layer_pattern()
    var f32_acct = kv_size_accounting(pattern, 2, 128, 131072)
    assert_equal(f32_acct.total_bytes, 3653238784)
    assert_equal(f32_acct.bytes_per_position, 2048)
    var bf16_acct = kv_size_accounting(pattern, 2, 128, 131072, "bf16")
    assert_equal(bf16_acct.total_bytes, 1826619392)
    assert_equal(bf16_acct.bytes_per_position, 1024)
    assert_equal(bf16_acct.total_bytes * 2, f32_acct.total_bytes)
    # Stage 2: the FP16 route prices through the same
    # definition at the same 2 bytes per element: the
    # cache line is IDENTICAL to the BF16 route's
    # (1,826,619,392 B at context 131,072). The two
    # 16-bit formats differ in rounding, never in price.
    var f16_acct = kv_size_accounting(pattern, 2, 128, 131072, "f16")
    assert_equal(f16_acct.total_bytes, 1826619392)
    assert_equal(f16_acct.bytes_per_position, 1024)
    assert_equal(f16_acct.total_bytes, bf16_acct.total_bytes)


def test_paths_knobs_load_from_the_settings_file() raises:
    var view = _view_from("[paths]\nCACHE_DTYPE = bf16\n")
    assert_equal(view.source("MOJO_ENGINE_CACHE_DTYPE"), String("file"))
    var cfg = EngineConfig.load_from(view)
    assert_equal(cfg.paths.cache_dtype, String("bf16"))
    assert_true(cfg.paths.cache_dtype_set)
    assert_equal(knob_value(cfg, "MOJO_ENGINE_CACHE_DTYPE"), String("bf16"))
    var resolved = resolve_paths(cfg.paths)
    assert_equal(resolved.cache_dtype, String("bf16"))


def test_paths_unknown_settings_key_refuses() raises:
    var refused = String("")
    try:
        _ = _view_from("[paths]\nCACHE_DTYPEE = bf16\n")
    except e:
        refused = String(e)
    assert_true(refused.find("settings_unknown_key") != -1)


def test_paths_reload_classes() raises:
    var running = EngineConfig.load()
    var view = _view_from(
        "[paths]\nCACHE_DTYPE = bf16\nMATMUL_OPERAND = f16\n"
        "PATH_PRESET = reference\n"
    )
    var candidate = EngineConfig.load_from(view)
    var plan = plan_reload(running, candidate)
    # The cache dtype is memory class: refused by name,
    # running value kept. The matmul operand is
    # behavior class: applied. (Cycle-2 critic fix
    # G083: the operand value here is f16, a built
    # route; a bf16 operand merge now refuses whole in
    # plan_reload as path_route_unbuilt, the test for
    # which lives with the reload tests.)
    assert_equal(plan.refused, 1)
    assert_equal(plan.applied, 1)
    assert_equal(plan.config.paths.cache_dtype, String("f32"))
    assert_equal(plan.config.paths.matmul_operand, String("f16"))
    var saw_refusal = False
    for i in range(len(plan.lines)):
        if plan.lines[i].find("settings_reload_restart_required") != -1:
            saw_refusal = True
            assert_true(plan.lines[i].find("knob=CACHE_DTYPE") != -1)
    assert_true(saw_refusal)


def test_dispatched_flags_record_the_combination() raises:
    var cfg = EngineConfig.load()
    var eff = dispatched_flags(cfg)
    assert_equal(eff.preset, String("reference"))
    assert_equal(eff.cache_dtype, String("f32"))
    assert_equal(eff.cache_layout, String("contiguous"))
    assert_equal(eff.matmul_operand, String("f32"))
    assert_equal(eff.activation_dtype, String("f32"))
    assert_equal(eff.rope_recipe, String("native"))
    assert_equal(eff.weight_format, String("gguf"))
    assert_equal(eff.device_path, String("gpu"))
    assert_equal(eff.sample_path, String("host"))
    assert_equal(eff.attn_state_layers, String(""))
    var view = _view_from("[paths]\nCACHE_DTYPE = bf16\n")
    var cfg2 = EngineConfig.load_from(view)
    var eff2 = dispatched_flags(cfg2)
    assert_equal(eff2.cache_dtype, String("bf16"))


def test_dispatched_flags_refuse_illegal_combinations() raises:
    # i8 is still unbuilt (stage 4): the refusal
    # survives the whole resolution path. (The example
    # was fp8 at Stage 1, f16 on this lane's base;
    # Stages 2 and 3 built those routes.)
    var view = _view_from("[paths]\nCACHE_DTYPE = i8\n")
    var cfg = EngineConfig.load_from(view)
    var refused = String("")
    try:
        _ = dispatched_flags(cfg)
    except e:
        refused = String(e)
    assert_true(refused.find("path_route_unbuilt") != -1)


def test_matmul_operand_constraint_binds_prefill() raises:
    # Stage 2 (design Part 2.2): the operand slot is a
    # real constraint on the prefill.gemm selection,
    # applied in dispatched_flags on both branches.
    # Contrast pair first: with the knob UNSET, the
    # standing resolution stands untouched (the seeded
    # table's rows select the F16-operand route).
    var base = EngineConfig.load()
    var base_flags = dispatched_flags(base)
    assert_true(base_flags.prefill_dequant_f16)
    assert_true(base_flags.prefill_wmma)
    # Explicit f32: no 16-bit-operand route may stand -
    # the dequant_f16 family and the WMMA family are
    # both vetoed, and the record carries the setting.
    var veto = EngineConfig.load()
    veto.paths.matmul_operand = String("f32")
    veto.paths.matmul_operand_set = True
    var veto_flags = dispatched_flags(veto)
    assert_true(not veto_flags.prefill_dequant_f16)
    assert_true(not veto_flags.prefill_dequant_f16_big)
    assert_true(not veto_flags.prefill_dequant_f16_fast)
    assert_true(not veto_flags.prefill_dequant_f16_dbuf)
    assert_true(not veto_flags.prefill_dequant_f16_arena)
    assert_true(not veto_flags.prefill_wmma)
    assert_true(not veto_flags.prefill_wmma_wide)
    assert_equal(veto_flags.matmul_operand, String("f32"))
    # Explicit f16 with tuned dispatch OFF and the base
    # dequant knob off: the route must stand (the
    # constraint sets it), where the same config without
    # the operand setting leaves it off (the constraint
    # is inert when unset).
    var up = EngineConfig.load()
    up.dispatch.tuned_dispatch = False
    up.prefill.dequant_f16 = False
    up.paths.matmul_operand = String("f16")
    up.paths.matmul_operand_set = True
    var up_flags = dispatched_flags(up)
    assert_true(up_flags.prefill_dequant_f16)
    assert_equal(up_flags.matmul_operand, String("f16"))
    var inert = EngineConfig.load()
    inert.dispatch.tuned_dispatch = False
    inert.prefill.dequant_f16 = False
    var inert_flags = dispatched_flags(inert)
    assert_true(not inert_flags.prefill_dequant_f16)


def _upstream_refusal(attn_route: String, cache_dtype: String) -> String:
    try:
        check_upstream_attn_combination(attn_route, cache_dtype)
    except e:
        return String(e)
    return String("")


def test_upstream_attn_combination_law() raises:
    # Stage 2 (design Part 3.2): the upstream attention
    # route reads the stored format and its gate takes
    # BF16 or FP8 only. FP16 refuses BY NAME - an FP16
    # cache unlocks no upstream attention - as do f32
    # and i8; bf16 and fp8 pass; the engine's own
    # attention routes combine with every cache dtype
    # through cast-on-read.
    var name = "path_combo_upstream_attn_needs_bf16_or_fp8_cache"
    assert_true(
        _upstream_refusal("attn_upstream_bf16", "f16").find(name) != -1
    )
    assert_true(
        _upstream_refusal("attn_upstream_bf16", "f32").find(name) != -1
    )
    assert_true(
        _upstream_refusal("attn_upstream_bf16", "i8").find(name) != -1
    )
    assert_equal(
        _upstream_refusal("attn_upstream_bf16", "bf16"), String("")
    )
    assert_equal(
        _upstream_refusal("attn_upstream_bf16", "fp8"), String("")
    )
    assert_equal(_upstream_refusal("attn_f32", "f16"), String(""))
    assert_equal(_upstream_refusal("attn_f32", "f32"), String(""))
    # One law, one text (the Half B landing merge): the
    # check raises upstream_attn_combo_error verbatim -
    # the same text resolve_attn_route's resolution,
    # the model construction gate, and the batch
    # pre-append gate raise (test_attention_upstream
    # proves the route gates against the same text).
    assert_equal(
        _upstream_refusal("attn_upstream_bf16", "f16"),
        upstream_attn_combo_error("f16"),
    )
    assert_equal(
        _upstream_refusal("attn_upstream_bf16", "f32"),
        upstream_attn_combo_error("f32"),
    )
def test_dispatched_flags_record_the_fp8_combination() raises:
    # Stage 3: CACHE_DTYPE=fp8 resolves end to end and
    # the combination lands on the flags as text, like
    # every other route.
    var view = _view_from("[paths]\nCACHE_DTYPE = fp8\n")
    var cfg = EngineConfig.load_from(view)
    var eff = dispatched_flags(cfg)
    assert_equal(eff.cache_dtype, String("fp8"))
    assert_equal(eff.preset, String("reference"))
    assert_equal(eff.cache_layout, String("contiguous"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
