# test_config_settings.mojo - the settings file layer
# (config/settings.mojo, step 3 of the modularity
# restructure, 2026-11-30): the format parser and its
# named refusals, the file layer behind the EnvView
# seam, the knob registry the classification rides on,
# the effective record, and the change watch.
#
# The parser and the view are tested in memory (the
# parse takes text, the view takes the parsed values);
# the process-level legs (a real file on disk, env over
# file precedence, byte-identical absent-file output)
# are tests/probes/probe_config_settings.sh, driven from
# tests/run_tests.sh. The runner executes this suite in
# a clean environment (no MOJO_ENGINE_* vars set).

from std.testing import TestSuite, assert_true, assert_equal, assert_false

from config import (
    EngineConfig,
    EnvView,
    effective_lines,
    knob_specs,
    knob_value,
    load_settings_file,
    parse_sample_top_p,
    parse_settings_text,
    settings_sections,
    SettingsWatch,
)


def _view_from(text: String) raises -> EnvView:
    var values = parse_settings_text(text, String("test-settings.txt"))
    return EnvView.with_file_layer(values^, String("test-settings.txt"), True)


def test_file_values_behind_the_seam() raises:
    var view = _view_from(
        "[sampler]\nSAMPLE_TEMPERATURE = 0.7\nSAMPLE_TOP_K = 40\n"
    )
    var temp = view.get("MOJO_ENGINE_SAMPLE_TEMPERATURE")
    assert_true(Bool(temp))
    assert_equal(temp.value(), String("0.7"))
    var top_k = view.get("MOJO_ENGINE_SAMPLE_TOP_K")
    assert_true(Bool(top_k))
    assert_equal(top_k.value(), String("40"))
    assert_false(Bool(view.get("MOJO_ENGINE_SAMPLE_TOP_P")))
    assert_equal(
        view.source("MOJO_ENGINE_SAMPLE_TEMPERATURE"), String("file")
    )
    assert_equal(view.source("MOJO_ENGINE_SAMPLE_TOP_P"), String("default"))
    # And the values load into the config itself, through
    # the same parsers the env path uses.
    var cfg = EngineConfig.load_from(view)
    assert_equal(cfg.sampler.temperature, Float32(0.7))
    assert_equal(cfg.sampler.top_k, 40)


def test_empty_file_value_reads_as_unset() raises:
    # Cycle-2 critic fix G372: at the EnvView seam, a
    # file-layer value of "" reads as unset, exactly
    # like an empty environment variable, so the
    # default applies instead of the empty string
    # reaching the knob's parser as a set value. (The
    # text parser separately refuses a valueless line
    # by name; this pins the seam's own rule for any
    # file layer that carries an empty value.)
    var values = Dict[String, String]()
    values["MOJO_ENGINE_MODEL_PATH"] = String("")
    var view = EnvView.with_file_layer(
        values^, String("test-settings.txt"), True
    )
    assert_false(Bool(view.get("MOJO_ENGINE_MODEL_PATH")))
    var cfg = EngineConfig.load_from(view)
    assert_equal(
        cfg.model.model_path, EngineConfig().model.model_path
    )


def test_gpu_knob_registered_and_loads() raises:
    # Cycle-2 critic fix G073: MOJO_ENGINE_GPU is a
    # registered settings knob on the model struct; the
    # file layer drives it like any other knob.
    var view = _view_from("[model]\nGPU = 1\n")
    var cfg = EngineConfig.load_from(view)
    assert_true(cfg.model.use_gpu)
    assert_equal(knob_value(cfg, "MOJO_ENGINE_GPU"), String("True"))
    var plain = EngineConfig()
    assert_false(plain.model.use_gpu)
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_GPU"), String("False")
    )


def test_kv_knobs_load_through_the_seam() raises:
    # Cycle-3 critic fix G011 (S3-F1 / S1-41 / S2E-F4):
    # the eight knobs that bypassed the seam now load
    # into cfg.kv through config/kv.mojo, and knob_value
    # returns each one's spelling (defaults included),
    # so the effective record and plan_reload see them.
    var plain = EngineConfig()
    assert_equal(knob_value(plain, "MOJO_ENGINE_KV_APPEND_DIAG"), String("off"))
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_KV_APPEND_DIAG_EVERY"), String("0")
    )
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_KV_GATHER_SYNC"), String("False")
    )
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_KV_GLOBAL_GROWTH"), String("append")
    )
    assert_equal(knob_value(plain, "MOJO_ENGINE_KV_READ_SEAM"), String("copy"))
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_ROPE_SPAN_POOL"), String("per_call")
    )
    assert_equal(
        knob_value(plain, "MOJO_ENGINE_PREFIX_ROW_MOVE"), String("True")
    )
    assert_equal(knob_value(plain, "MOJO_ENGINE_GGUF_READ"), String("False"))
    # And the file layer drives them like any other knob.
    var view = _view_from(
        "[kv]\nKV_GLOBAL_GROWTH = prealloc_context\n"
        "KV_READ_SEAM = borrow\nKV_GATHER_SYNC = queued\n"
        "[prefix]\nPREFIX_ROW_MOVE = seam\n"
        "[model]\nGGUF_READ = bulk\n"
    )
    var cfg = EngineConfig.load_from(view)
    assert_equal(cfg.kv.global_growth, String("prealloc_context"))
    assert_equal(cfg.kv.read_seam, String("borrow"))
    assert_true(cfg.kv.gather_sync)
    assert_false(cfg.kv.prefix_row_move)
    assert_true(cfg.kv.gguf_read_bulk)
    assert_equal(
        knob_value(cfg, "MOJO_ENGINE_KV_GLOBAL_GROWTH"),
        String("prealloc_context"),
    )


def test_unknown_key_refuses_by_name() raises:
    var refused = String("")
    try:
        _ = parse_settings_text(
            "[sampler]\nSAMPLE_TEMPRATURE = 0.7\n",
            String("test-settings.txt"),
        )
    except e:
        refused = String(e)
    assert_true(refused.find("settings_unknown_key") != -1)
    assert_true(refused.find("SAMPLE_TEMPRATURE") != -1)
    assert_true(refused.find("sampler") != -1)


def test_unknown_section_refuses_by_name() raises:
    var refused = String("")
    try:
        _ = parse_settings_text("[bogus]\nX = 1\n", String("s.txt"))
    except e:
        refused = String(e)
    assert_true(refused.find("settings_unknown_key") != -1)
    assert_true(refused.find("bogus") != -1)


def test_bad_lines_refuse_by_name() raises:
    # No '=' on the line.
    var refused = String("")
    try:
        _ = parse_settings_text(
            "[sampler]\nthis is not a setting\n", String("s.txt")
        )
    except e:
        refused = String(e)
    assert_true(refused.find("settings_bad_line") != -1)
    assert_true(refused.find("line 2") != -1)
    # A key before any section header.
    var refused2 = String("")
    try:
        _ = parse_settings_text("SAMPLE_TOP_K = 3\n", String("s.txt"))
    except e:
        refused2 = String(e)
    assert_true(refused2.find("settings_bad_line") != -1)
    assert_true(refused2.find("line 1") != -1)
    # An empty value.
    var refused3 = String("")
    try:
        _ = parse_settings_text("[sampler]\nSAMPLE_TOP_K =\n", String("s.txt"))
    except e:
        refused3 = String(e)
    assert_true(refused3.find("settings_bad_line") != -1)


def test_duplicate_key_refuses_by_name() raises:
    var refused = String("")
    try:
        _ = parse_settings_text(
            "[sampler]\nSAMPLE_TOP_K = 3\nSAMPLE_TOP_K = 4\n",
            String("s.txt"),
        )
    except e:
        refused = String(e)
    assert_true(refused.find("settings_bad_line") != -1)
    assert_true(refused.find("SAMPLE_TOP_K") != -1)


def test_bad_value_string_matches_env_path() raises:
    # The file path and the env path refuse a bad value
    # with the identical string, because both feed the
    # same parse_* def.
    var env_refusal = String("")
    try:
        _ = parse_sample_top_p(String("1.5"))
    except e:
        env_refusal = String(e)
    assert_true(env_refusal != String(""))
    var file_refusal = String("")
    try:
        var view = _view_from("[sampler]\nSAMPLE_TOP_P = 1.5\n")
        _ = EngineConfig.load_from(view)
    except e:
        file_refusal = String(e)
    assert_equal(file_refusal, env_refusal)


def test_effective_lines_values_and_sources() raises:
    var view = _view_from(
        "[sampler]\nSAMPLE_TEMPERATURE = 0.7\nSAMPLE_TOP_K = 40\n"
    )
    var cfg = EngineConfig.load_from(view)
    var lines = effective_lines(cfg, view)
    assert_equal(len(lines), 126)
    var saw_temp = False
    var saw_top_p = False
    for i in range(len(lines)):
        if lines[i].find("knob=SAMPLE_TEMPERATURE") != -1:
            saw_temp = True
            assert_true(lines[i].find("value=0.7") != -1)
            assert_true(lines[i].find("source=file") != -1)
        if lines[i].find("knob=SAMPLE_TOP_P") != -1:
            saw_top_p = True
            assert_true(lines[i].find("source=default") != -1)
    assert_true(saw_temp)
    assert_true(saw_top_p)
    var summary = lines[len(lines) - 1]
    assert_true(summary.find("knobs=125") != -1)
    assert_true(summary.find("from_file=2") != -1)
    assert_true(summary.find("from_default=123") != -1)
    assert_true(summary.find("from_env=0") != -1)


def test_registry_completeness() raises:
    var specs = knob_specs()
    assert_equal(len(specs), 125)
    var sections = settings_sections()
    assert_equal(len(sections), 18)
    var memory = 0
    var behavior = 0
    for i in range(len(specs)):
        if specs[i].memory:
            memory += 1
        else:
            behavior += 1
        var section_known = False
        for j in range(len(sections)):
            if sections[j] == specs[i].section:
                section_known = True
        assert_true(section_known)
        for j in range(i):
            assert_true(specs[j].env_name != specs[i].env_name)
    # The audit's classification, as implemented:
    # 56 behavior knobs, 32 memory knobs (Beat-It
    # Wave 10 added the resident verify route knob,
    # Wave 11 added GEMV_Q5K_HOIST, and Wave 12 added
    # PREFILL_ATTN_GQA_SPLITDOT, all to behavior; the
    # critic cycle-1 lane (group L172) added
    # GEMV_Q6K_R2 to behavior; the
    # telemetry endpoint joined the memory class with
    # the OTEL exporter lane: the sink binds once at
    # startup; Pathways Stage 1 added the five paths
    # knobs: preset, cache dtype, cache layout, and
    # activation dtype to memory, the matmul operand
    # to behavior; the grid IQ lane added
    # DEQUANT_IQ_GRID to behavior and IQ_TABLES_DIR
    # to memory, a path like MODEL_PATH; Pathways
    # Stage 1 Half B added PREFILL_ATTN_UPSTREAM_
    # BF16 to behavior; the cycle-1 critic fix round
    # registered SAMPLE_MIN_P to behavior, completing
    # the sampler family the registry had missed; the
    # cycle-1 fix round's L29 added
    # SERVE_REQUEST_TIMEOUT_MS to behavior, the serve
    # request read deadline; the cycle-2 critic fix
    # round registered MOJO_ENGINE_GPU to memory, the
    # runners' device switch, previously read by raw
    # getenv outside the registry; the cycle-2 fix
    # round's G079 added SAMPLE_DISTRIBUTION to
    # behavior, G116 SAMPLE_PATH to memory, G321
    # SAMPLE_UPSTREAM_POOL to behavior, G324
    # VERIFY_ROPE_SCALAR_POS to behavior, G178
    # DFLASH_SCRATCH_POOL to behavior, G180
    # DFLASH_INJECT_BATCHED to behavior, G121
    # UPSTREAM_SCRATCH to behavior, and G118
    # TOKENIZER_MERGE to behavior; the same round
    # added MOJO_ENGINE_TELEMETRY, OTEL_FLUSH_MODE,
    # SERVE_HISTORY_CACHE, SERVE_REGISTRY_CACHE, and
    # SERVE_MODEL_LIFETIME to memory (each binds once
    # at startup), and SERVE_READ_MODE to behavior;
    # G072 added KV_APPEND_DIAG and
    # KV_APPEND_DIAG_EVERY to behavior under the new
    # [kv] section, and G059 KV_GATHER_SYNC to behavior; G200 added GGUF_READ to behavior; G245 added PREFIX_ROW_MOVE to behavior; G085 added GEMM_BLOCKDECODE to behavior; G193 added PREFILL_WMMA_HDRCACHE to behavior; G196 added FUSE_QKV_VDR to behavior; the cycle-2 mop-up's G359 added ROPE_ANGLE_SOURCE to behavior; the cycle-2 mop-up's G204 added KV_GLOBAL_GROWTH and KV_READ_SEAM to behavior under [kv], and G309 added ATTN_REDUCE to behavior; G156 added ROPE_SPAN_POOL to behavior under [kv], and G052 added DECODE_FUSE_ADDNORM to behavior; G128 added ATTN_RING_DIRECT to behavior; G084 added PREFILL_DEQUANT_F16_CACHE to behavior; G064 added ATTN_WIDEN to behavior).
        # the speedmon lane (Order 2, module 1)
    # added the speed monitor's three knobs to
    # behavior under the new [speedmon] section:
    # the monitor is built fresh per run, so
    # nothing live is sized by them); the reason
    # ledger lane (2026-12-04) added REASON_LEDGER and
    # REASON_LEDGER_MAX_ENTRIES to memory: the ledger
    # is constructed once at process start beside the
    # telemetry sink and holds both values for the
    # process's life, the OTEL endpoint's class);
    # cycle-4 fix C4-03 added TELEMETRY_BATCH_MAX_SPANS
    # and TELEMETRY_POST_TIMEOUT_MS to memory under
    # [telemetry]: the sink reads both at construction,
    # the same class as the endpoint they join.
    assert_equal(behavior, 77)
    assert_equal(memory, 48)


def test_construction_time_knobs_are_memory_class() raises:
    # Cycle-3 fix G198 (S3-F2): seven knobs are resolved
    # once at construction and stored on the constructed
    # cache, pool, or runtime, so a live reload cannot
    # apply them; they are memory class, and a live
    # change refuses by name as restart-required.
    var names = List[String]()
    names.append("MOJO_ENGINE_KV_GLOBAL_GROWTH")
    names.append("MOJO_ENGINE_ROPE_SPAN_POOL")
    names.append("MOJO_ENGINE_PREFIX_MAX_BLOCKS")
    names.append("MOJO_ENGINE_KV_READ_SEAM")
    names.append("MOJO_ENGINE_KV_GATHER_SYNC")
    names.append("MOJO_ENGINE_KV_APPEND_DIAG")
    names.append("MOJO_ENGINE_KV_APPEND_DIAG_EVERY")
    var specs = knob_specs()
    for n in range(len(names)):
        var found = False
        for i in range(len(specs)):
            if specs[i].env_name == names[n]:
                found = True
                assert_true(specs[i].memory)
        assert_true(found)


def test_knob_value_covers_every_registered_knob() raises:
    # Cycle-3 fix G006/G007/G011: knob_value must spell
    # every registered knob; a missing branch returns ""
    # and blinds the effective record and plan_reload.
    # The legitimate empty spellings are the three String
    # knobs whose documented default is empty:
    # MOJO_ENGINE_DISPATCH_TABLE (the empty table spec),
    # MOJO_ENGINE_SPEC_DRAFT_PATH (no draft model), and
    # MOJO_ENGINE_OTEL_ENDPOINT (export disabled until an
    # endpoint is set). (Close-out correction, 2026-12-06:
    # the redo's full gate run caught this test failing on
    # the two unexempted empty defaults; the exemption list
    # now names all three.)
    var cfg = EngineConfig()
    var specs = knob_specs()
    for i in range(len(specs)):
        if specs[i].env_name == "MOJO_ENGINE_DISPATCH_TABLE":
            continue
        if specs[i].env_name == "MOJO_ENGINE_SPEC_DRAFT_PATH":
            continue
        if specs[i].env_name == "MOJO_ENGINE_OTEL_ENDPOINT":
            continue
        assert_true(knob_value(cfg, specs[i].env_name) != "")


def test_sample_min_p_registered() raises:
    # Cycle-1 fix M2: MOJO_ENGINE_SAMPLE_MIN_P was
    # parsed by config/sampler.mojo but missing from
    # the registry, so a settings file naming it refused
    # as settings_unknown_key and the effective record
    # omitted it. Registered as a sampler behavior knob:
    # the file accepts it, the config carries it, and
    # the printout gains its line with the value in
    # force.
    var view = _view_from("[sampler]\nSAMPLE_MIN_P = 0.05\n")
    var cfg = EngineConfig.load_from(view)
    assert_equal(cfg.sampler.min_p, Float32(0.05))
    var lines = effective_lines(cfg, view)
    var saw_min_p = False
    for i in range(len(lines)):
        if lines[i].find("knob=SAMPLE_MIN_P") != -1:
            saw_min_p = True
            assert_true(lines[i].find("value=0.05") != -1)
            assert_true(lines[i].find("source=file") != -1)
    assert_true(saw_min_p)


def test_absent_file_is_not_an_error() raises:
    var parsed = load_settings_file(
        String("/tmp/mojo-engine-settings-absent-7f3a9c/settings.txt")
    )
    assert_false(parsed.present)
    assert_equal(len(parsed.values), 0)


def test_watch_fires_on_rewrite() raises:
    var path = String("/tmp/mojo-engine-settings-watch-test.txt")
    with open(path, "w") as f:
        _ = f.write("[sampler]\nSAMPLE_TOP_K = 40\n")
    var watch = SettingsWatch(path)
    assert_false(watch.changed())
    with open(path, "w") as f:
        _ = f.write("[sampler]\nSAMPLE_TOP_K = 41\n# edited\n")
    assert_true(watch.changed())
    # The stamp was adopted: no second report for the
    # same edit.
    assert_false(watch.changed())

def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
