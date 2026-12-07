# test_config_model.mojo - the config model module's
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

from std.testing import TestSuite, assert_true, assert_equal, assert_false

from config import (
    DEFAULT_GPU_BUDGET_BYTES,
    DEFAULT_HEAD_DIM,
    DEFAULT_HIDDEN,
    DEFAULT_LOGIT_SCALE,
    DEFAULT_LOGIT_SOFTCAP,
    DEFAULT_RMS_EPS,
    DEFAULT_ROPE_BASE,
    DEFAULT_VOCAB,
    EngineConfig,
    GPU_CARD_TOTAL_BYTES,
    GPU_RESERVE_BYTES,
    parse_context_len,
    parse_gpu,
    parse_gpu_budget_bytes,
    parse_head_dim,
    parse_model_path,
    parse_hidden,
    parse_logit_scale,
    parse_logit_softcap,
    parse_rms_eps,
    parse_rope_base,
    parse_vocab,
)


def test_gpu_budget_default_arithmetic() raises:
    # Card total minus the 1 GiB reserve, the Wave C contract
    # numbers stated as literals so a drift in either constant
    # fails here by name.
    assert_equal(GPU_CARD_TOTAL_BYTES, 25769803776)
    assert_equal(GPU_RESERVE_BYTES, 1073741824)
    assert_equal(DEFAULT_GPU_BUDGET_BYTES, 24696061952)
    assert_equal(
        DEFAULT_GPU_BUDGET_BYTES, GPU_CARD_TOTAL_BYTES - GPU_RESERVE_BYTES
    )

def test_parse_gpu_budget_accepts_and_refuses() raises:
    assert_equal(parse_gpu_budget_bytes("4096"), 4096)
    assert_equal(parse_gpu_budget_bytes("24696061952"), 24696061952)
    var saw = 0
    for raw in [String("abc"), String("0"), String("-5")]:
        try:
            _ = parse_gpu_budget_bytes(raw)
            assert_true(False, "bad GPU budget must refuse")
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_GPU_BUDGET_BYTES") != -1,
                "refusal must name the env var",
            )
            saw += 1
    assert_equal(saw, 3)

def test_parse_accepts_plain_numbers() raises:
    assert_equal(parse_context_len("4096"), 4096)
    assert_equal(parse_context_len("131072"), 131072)

def test_parse_refuses_by_name() raises:
    var saw = 0
    try:
        _ = parse_context_len("abc")
        assert_true(False, "non-numeric context length must refuse")
    except e:
        assert_true(
            String(e).find("mojo_engine_config") != -1,
            "refusal must name mojo_engine_config",
        )
        saw += 1
    try:
        _ = parse_context_len("-5")
        assert_true(False, "negative context length must refuse")
    except e:
        assert_true(
            String(e).find("mojo_engine_config") != -1,
            "refusal must name mojo_engine_config",
        )
        saw += 1
    try:
        _ = parse_context_len("0")
        assert_true(False, "zero context length must refuse")
    except e:
        assert_true(
            String(e).find("mojo_engine_config") != -1,
            "refusal must name mojo_engine_config",
        )
        saw += 1
    assert_equal(saw, 3)

def test_glimmer_op_defaults_are_the_recorded_ones() raises:
    assert_true(DEFAULT_RMS_EPS == Float32(1.0e-5), "rms eps default")
    assert_true(DEFAULT_ROPE_BASE == Float32(500000.0), "rope base default")
    assert_true(
        DEFAULT_LOGIT_SCALE == Float32(0.1961161345243454),
        "logit scale default",
    )
    assert_true(DEFAULT_LOGIT_SOFTCAP == Float32(20.0), "softcap default")
    assert_equal(DEFAULT_HEAD_DIM, 128)
    assert_equal(DEFAULT_HIDDEN, 6656)
    assert_equal(DEFAULT_VOCAB, 202048)
    var cfg = EngineConfig.load()
    assert_true(cfg.model.rms_eps == DEFAULT_RMS_EPS, "cfg rms_eps default")
    assert_true(cfg.model.rope_base == DEFAULT_ROPE_BASE, "cfg rope_base default")
    assert_true(
        cfg.model.logit_scale == DEFAULT_LOGIT_SCALE, "cfg logit_scale default"
    )
    assert_true(
        cfg.model.logit_softcap == DEFAULT_LOGIT_SOFTCAP, "cfg softcap default"
    )
    assert_equal(cfg.model.head_dim, DEFAULT_HEAD_DIM)
    assert_equal(cfg.model.hidden, DEFAULT_HIDDEN)
    assert_equal(cfg.model.vocab, DEFAULT_VOCAB)

def test_parse_glimmer_op_knobs_accept() raises:
    assert_true(parse_rms_eps("0.001") == Float32(0.001), "rms eps parse")
    assert_true(parse_rms_eps("1e-5") == Float32(1.0e-5), "rms eps sci")
    assert_true(
        parse_rope_base("500000") == Float32(500000.0), "rope base parse"
    )
    assert_true(parse_logit_scale("0.5") == Float32(0.5), "scale parse")
    assert_true(parse_logit_softcap("20") == Float32(20.0), "softcap parse")
    assert_true(parse_logit_softcap("0") == Float32(0.0), "softcap 0 = no cap")
    assert_equal(parse_head_dim("128"), 128)
    assert_equal(parse_hidden("6656"), 6656)
    assert_equal(parse_vocab("202048"), 202048)

def test_parse_glimmer_op_knobs_refuse_by_name() raises:
    # (which parser, raw) pairs; every one must refuse naming
    # mojo_engine_config AND its own env var.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("abc"), String("MOJO_ENGINE_RMS_EPS")))
    cases.append((0, String("0"), String("MOJO_ENGINE_RMS_EPS")))
    cases.append((0, String("-1"), String("MOJO_ENGINE_RMS_EPS")))
    cases.append((0, String("nan"), String("MOJO_ENGINE_RMS_EPS")))
    cases.append((0, String("inf"), String("MOJO_ENGINE_RMS_EPS")))
    cases.append((1, String("abc"), String("MOJO_ENGINE_ROPE_BASE")))
    cases.append((1, String("1"), String("MOJO_ENGINE_ROPE_BASE")))
    cases.append((1, String("0.5"), String("MOJO_ENGINE_ROPE_BASE")))
    cases.append((2, String("abc"), String("MOJO_ENGINE_LOGIT_SCALE")))
    cases.append((2, String("nan"), String("MOJO_ENGINE_LOGIT_SCALE")))
    cases.append((3, String("-1"), String("MOJO_ENGINE_LOGIT_SOFTCAP")))
    cases.append((3, String("inf"), String("MOJO_ENGINE_LOGIT_SOFTCAP")))
    cases.append((4, String("0"), String("MOJO_ENGINE_HEAD_DIM")))
    cases.append((5, String("abc"), String("MOJO_ENGINE_HIDDEN")))
    cases.append((6, String("-2"), String("MOJO_ENGINE_VOCAB")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_rms_eps(raw)
            elif which == 1:
                _ = parse_rope_base(raw)
            elif which == 2:
                _ = parse_logit_scale(raw)
            elif which == 3:
                _ = parse_logit_softcap(raw)
            elif which == 4:
                _ = parse_head_dim(raw)
            elif which == 5:
                _ = parse_hidden(raw)
            else:
                _ = parse_vocab(raw)
            assert_true(False, "bad op knob must refuse: " + raw)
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


def test_parse_model_path_refuses_empty_by_name() raises:
    # Cycle-2 critic fix G270: the model path goes
    # through the same non-empty-text refusal as the
    # other text knobs; a set-but-empty value refuses
    # naming MOJO_ENGINE_MODEL_PATH instead of loading
    # as the empty default.
    var refused = String("")
    try:
        _ = parse_model_path("")
    except e:
        refused = String(e)
    assert_true(refused.find("MOJO_ENGINE_MODEL_PATH") != -1)
    assert_equal(
        parse_model_path("/models/qwen.gguf"),
        String("/models/qwen.gguf"),
    )


def test_parse_gpu_strict_flag_banana_refuses() raises:
    # Cycle-3 critic fix G015 (S1-12 / R05-3):
    # MOJO_ENGINE_GPU parses through the strict flag
    # parser; only "1" and "0" are legal spellings, and
    # "banana" (and every other loose-predicate spelling)
    # refuses by name instead of silently selecting the
    # GPU.
    assert_true(parse_gpu("1"))
    assert_false(parse_gpu("0"))
    var saw = 0
    for raw in [
        String("banana"),
        String("false"),
        String("no"),
        String("2"),
        String("ture"),
        String("on"),
    ]:
        try:
            _ = parse_gpu(raw)
            assert_true(False, "bad GPU flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("MOJO_ENGINE_GPU") != -1,
                "refusal must name MOJO_ENGINE_GPU",
            )
            assert_true(
                String(e).find("must be 0 or 1") != -1,
                "refusal must state the 0/1 rule",
            )
            saw += 1
    assert_equal(saw, 6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
