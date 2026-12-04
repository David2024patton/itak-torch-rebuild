# test_config_kernels.mojo - the config kernels module's
# defaults and named refusals, split out of
# test_config.mojo in the config split (2026-11-30);
# the test bodies moved verbatim, with field access
# nested the way the split nests it (cfg.spec_depth is
# now cfg.spec.depth and so on).
#
# The runner executes this suite in a clean environment
# (no MOJO_ENGINE_* vars set), so load() must return the
# recorded defaults. Env override and bad-value behavior
# at process level are covered by tests/config_probe.mojo
# driven from tests/run_tests.sh; the parse-level
# refusals are covered here directly through the same
# code path load() uses.

from std.testing import TestSuite, assert_true, assert_equal

from config import (
    DEFAULT_DEQUANT_IQ_GRID,
    DEFAULT_FUSE_GATE_UP,
    DEFAULT_FUSE_QKV,
    DEFAULT_FUSE_QKV_MIXED_V,
    DEFAULT_GEMV_Q5K_HOIST,
    DEFAULT_GEMV_VDR,
    DEFAULT_GEMV_WAVE32,
    DEFAULT_IQ_TABLES_DIR,
    EngineConfig,
    EnvView,
    load_kernels,
    parse_dequant_iq_grid,
    parse_flag,
    parse_fuse_gate_up,
    parse_fuse_qkv,
    parse_fuse_qkv_mixed_v,
    parse_gemv_q5k_hoist,
    parse_gemv_vdr,
    parse_gemv_wave32,
    parse_iq_tables_dir,
    parse_settings_text,
)


def test_f1b_flag_defaults_are_off() raises:
    # The Wave F1-B experiments ship off (the repo rule: a
    # flag earns its default only with card proof filed).
    assert_equal(DEFAULT_GEMV_WAVE32, False)
    assert_equal(DEFAULT_FUSE_QKV, False)
    assert_equal(DEFAULT_FUSE_GATE_UP, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.kernels.gemv_wave32, False)
    assert_equal(cfg.kernels.fuse_qkv, False)
    assert_equal(cfg.kernels.fuse_gate_up, False)
    # Beat-It Wave 9: nothing supplied the flag, so the
    # _set record stands False (dispatch may advise).
    assert_equal(cfg.kernels.fuse_gate_up_set, False)
    assert_equal(cfg.kernels.fuse_qkv_mixed_v, False)
    assert_equal(DEFAULT_FUSE_QKV_MIXED_V, False)
    assert_equal(cfg.kernels.gemv_vdr, False)
    assert_equal(DEFAULT_GEMV_VDR, False)
    # Beat-It Wave 11: the Q5_K hoist flag ships off with
    # its _set record False (dispatch may advise).
    assert_equal(cfg.kernels.gemv_q5k_hoist, False)
    assert_equal(cfg.kernels.gemv_q5k_hoist_set, False)
    assert_equal(DEFAULT_GEMV_Q5K_HOIST, False)


def test_fuse_gate_up_set_records_the_file_layer() raises:
    # The _set record must stand when EITHER layer
    # supplies the flag: the settings file is the layer
    # a test can drive without a process env. A file
    # value of 1 records set + on (the dispatch opt-out
    # position); a file value of 0 records set + off.
    var values = parse_settings_text(
        "[kernels]\nFUSE_GATE_UP = 1\n", String("test-settings.txt")
    )
    var view = EnvView.with_file_layer(
        values^, String("test-settings.txt"), True
    )
    var knobs = load_kernels(view)
    assert_equal(knobs.fuse_gate_up, True)
    assert_equal(knobs.fuse_gate_up_set, True)
    var values0 = parse_settings_text(
        "[kernels]\nFUSE_GATE_UP = 0\n", String("test-settings.txt")
    )
    var view0 = EnvView.with_file_layer(
        values0^, String("test-settings.txt"), True
    )
    var knobs0 = load_kernels(view0)
    assert_equal(knobs0.fuse_gate_up, False)
    assert_equal(knobs0.fuse_gate_up_set, True)

def test_gemv_q5k_hoist_set_records_the_file_layer() raises:
    # Beat-It Wave 11: the _set record, same law as
    # fuse_gate_up's. A file value of 0 records set + off
    # (the dispatch opt-out position: the table's hoist
    # promotion is vetoed); a file value of 1 records
    # set + on.
    var values = parse_settings_text(
        "[kernels]\nGEMV_Q5K_HOIST = 0\n", String("test-settings.txt")
    )
    var view = EnvView.with_file_layer(
        values^, String("test-settings.txt"), True
    )
    var knobs = load_kernels(view)
    assert_equal(knobs.gemv_q5k_hoist, False)
    assert_equal(knobs.gemv_q5k_hoist_set, True)
    var values1 = parse_settings_text(
        "[kernels]\nGEMV_Q5K_HOIST = 1\n", String("test-settings.txt")
    )
    var view1 = EnvView.with_file_layer(
        values1^, String("test-settings.txt"), True
    )
    var knobs1 = load_kernels(view1)
    assert_equal(knobs1.gemv_q5k_hoist, True)
    assert_equal(knobs1.gemv_q5k_hoist_set, True)
    assert_equal(parse_gemv_q5k_hoist(String("1")), True)
    assert_equal(parse_gemv_q5k_hoist(String("0")), False)
    try:
        _ = parse_gemv_q5k_hoist(String("on"))
        assert_true(False, "bad flag must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_GEMV_Q5K_HOIST") != -1,
            "refusal must name its env var",
        )


def test_iq_grid_switch_defaults_and_parse() raises:
    # The grid IQ decode switch ships ON (the decode is
    # reference-proven and Glimmer holds no grid tensors,
    # so the default combination cannot move); the named
    # opt-out is the explicit 0, which reads back the
    # pre-decoder refusal behavior exactly.
    assert_equal(DEFAULT_DEQUANT_IQ_GRID, True)
    assert_equal(DEFAULT_IQ_TABLES_DIR, String("src/kernels/iq/tables"))
    var cfg = EngineConfig.load()
    assert_equal(cfg.kernels.dequant_iq_grid, True)
    assert_equal(cfg.kernels.dequant_iq_grid_set, False)
    assert_equal(cfg.kernels.iq_tables_dir, DEFAULT_IQ_TABLES_DIR)
    assert_equal(parse_dequant_iq_grid(String("1")), True)
    assert_equal(parse_dequant_iq_grid(String("0")), False)
    try:
        _ = parse_dequant_iq_grid(String("on"))
        assert_true(False, "bad flag must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_DEQUANT_IQ_GRID") != -1,
            "refusal must name its env var",
        )
    # The file layer records set + off (the opt-out
    # position the model wiring reads back).
    var values = parse_settings_text(
        "[kernels]\nDEQUANT_IQ_GRID = 0\n", String("test-settings.txt")
    )
    var view = EnvView.with_file_layer(values^, String("test-settings.txt"), True)
    var knobs = load_kernels(view)
    assert_equal(knobs.dequant_iq_grid, False)
    assert_equal(knobs.dequant_iq_grid_set, True)


def test_parse_f1b_flags_accept_and_refuse() raises:
    assert_equal(parse_gemv_wave32(String("1")), True)
    assert_equal(parse_gemv_wave32(String("0")), False)
    assert_equal(parse_fuse_qkv(String("1")), True)
    assert_equal(parse_fuse_qkv(String("0")), False)
    assert_equal(parse_fuse_gate_up(String("1")), True)
    assert_equal(parse_fuse_gate_up(String("0")), False)
    assert_equal(parse_fuse_qkv_mixed_v(String("1")), True)
    assert_equal(parse_fuse_qkv_mixed_v(String("0")), False)
    assert_equal(parse_gemv_vdr(String("1")), True)
    assert_equal(parse_gemv_vdr(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and the flag's own env var: a typo must never silently
    # read as a flag state.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("true"), String("MOJO_ENGINE_GEMV_WAVE32")))
    cases.append((0, String("2"), String("MOJO_ENGINE_GEMV_WAVE32")))
    cases.append((0, String(""), String("MOJO_ENGINE_GEMV_WAVE32")))
    cases.append((1, String("yes"), String("MOJO_ENGINE_FUSE_QKV")))
    cases.append((1, String("-1"), String("MOJO_ENGINE_FUSE_QKV")))
    cases.append((2, String("on"), String("MOJO_ENGINE_FUSE_GATE_UP")))
    cases.append(
        (3, String("on"), String("MOJO_ENGINE_FUSE_QKV_MIXED_V"))
    )
    cases.append((4, String("on"), String("MOJO_ENGINE_GEMV_VDR")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_gemv_wave32(raw)
            elif which == 1:
                _ = parse_fuse_qkv(raw)
            elif which == 2:
                _ = parse_fuse_gate_up(raw)
            elif which == 3:
                _ = parse_fuse_qkv_mixed_v(raw)
            else:
                _ = parse_gemv_vdr(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find(env_name) != -1,
                "refusal must name its env var " + env_name,
            )
            saw += 1
    assert_equal(saw, len(cases))
    # The shared parser itself refuses under the caller's name.
    try:
        _ = parse_flag(String("x"), String("MOJO_ENGINE_TEST_FLAG"))
        assert_true(False, "parse_flag must refuse non-0/1")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_TEST_FLAG") != -1,
            "parse_flag refusal must carry the caller's env name",
        )


def test_parse_iq_tables_dir_refuses_empty_by_name() raises:
    # Cycle-2 critic fix G270: the IQ tables dir goes
    # through the same non-empty-text refusal as the
    # other text knobs; a set-but-empty value refuses
    # naming MOJO_ENGINE_IQ_TABLES_DIR.
    var refused = String("")
    try:
        _ = parse_iq_tables_dir("")
    except e:
        refused = String(e)
    assert_true(refused.find("MOJO_ENGINE_IQ_TABLES_DIR") != -1)
    assert_equal(
        parse_iq_tables_dir("/opt/iq-tables"),
        String("/opt/iq-tables"),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
