# test_config.mojo - config defaults and named refusals.
#
# The runner executes this suite in a clean environment (no
# MOJO_ENGINE_* vars set), so load() must return the recorded
# defaults. Env override and bad-value behavior at process level
# are covered by tests/config_probe.mojo driven from
# tests/run_tests.sh; the parse-level refusals are covered here
# directly through the same code path load() uses.

from std.testing import TestSuite, assert_true, assert_equal

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    DEFAULT_CONTEXT_LEN,
    DEFAULT_GPU_BUDGET_BYTES,
    DEFAULT_MODEL_PATH,
    EngineConfig,
    GPU_CARD_TOTAL_BYTES,
    GPU_RESERVE_BYTES,
    DEFAULT_GEMM_TILED_MIN_BATCH,
    DEFAULT_PREFILL_GEMM_MIN_BATCH,
    parse_attn_max_splits,
    parse_attn_split_span,
    parse_attn_tile_positions,
    parse_context_len,
    parse_gemm_tiled_min_batch,
    parse_gpu_budget_bytes,
    parse_prefill_gemm_min_batch,
    # Wave E Lane E3: Glimmer op defaults folded from src/ops/.
    DEFAULT_HEAD_DIM,
    DEFAULT_HIDDEN,
    DEFAULT_LOGIT_SCALE,
    DEFAULT_LOGIT_SOFTCAP,
    DEFAULT_RMS_EPS,
    DEFAULT_ROPE_BASE,
    DEFAULT_VOCAB,
    parse_head_dim,
    parse_hidden,
    parse_logit_scale,
    parse_logit_softcap,
    parse_rms_eps,
    parse_rope_base,
    parse_vocab,
    # Wave F1-B: experiment flag defaults and parsers.
    DEFAULT_FUSE_GATE_UP,
    DEFAULT_FUSE_QKV,
    DEFAULT_GEMV_WAVE32,
    parse_flag,
    parse_fuse_gate_up,
    parse_fuse_qkv,
    parse_gemv_wave32,
    # Tuning wave C1: mixed-V fused QKV flag.
    DEFAULT_FUSE_QKV_MIXED_V,
    parse_fuse_qkv_mixed_v,
    # Tuning wave C2: VDR GEMV flag.
    DEFAULT_GEMV_VDR,
    parse_gemv_vdr,
    # Wave F2: WMMA prefill flag default and parser.
    DEFAULT_PREFILL_WMMA,
    parse_prefill_wmma,
    # Wave PL-SPEC: speculative knobs, defaults and parsers.
    DEFAULT_SPEC_BURST_MAX,
    DEFAULT_SPEC_BURST_MIN,
    DEFAULT_SPEC_DEPTH,
    DEFAULT_SPEC_DFLASH,
    DEFAULT_SPEC_DRAFT_PATH,
    DEFAULT_SPEC_VERIFY_MAX_T,
    DEFAULT_SPEC_VERIFY_MIN_T,
    parse_spec_burst_max,
    parse_spec_burst_min,
    parse_spec_depth,
    parse_spec_dflash,
    parse_spec_draft_path,
    parse_spec_verify_max_t,
    parse_spec_verify_min_t,
    # Wave H3: tuned-dispatch knobs, defaults and parsers.
    DEFAULT_DISPATCH_ARCH,
    DEFAULT_DISPATCH_TABLE,
    DEFAULT_TUNED_DISPATCH,
    parse_dispatch_arch,
    parse_dispatch_table,
    parse_tuned_dispatch,
    # Wave L1: lookup knobs, defaults and parsers.
    DEFAULT_SPEC_LOOKUP,
    DEFAULT_SPEC_LOOKUP_HISTORY,
    DEFAULT_SPEC_LOOKUP_MAX_MATCH,
    DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
    DEFAULT_SPEC_LOOKUP_MIN_MATCH,
    DEFAULT_SPEC_LOOKUP_WINDOW,
    parse_spec_lookup,
    parse_spec_lookup_history,
    parse_spec_lookup_max_match,
    parse_spec_lookup_max_proposals,
    parse_spec_lookup_min_match,
    parse_spec_lookup_window,
    # Wave H2: load-plan knobs, defaults and parsers.
    DEFAULT_LOAD_PLAN,
    DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN,
    DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS,
    DEFAULT_PREFIX_POOL_BYTES,
    parse_load_plan,
    parse_load_plan_min_context_len,
    parse_load_plan_min_draft_cache_positions,
    parse_prefix_pool_bytes,
    # Wave H5: prefix-cache knobs, defaults and parsers.
    DEFAULT_PREFIX_BLOCK_TOKENS,
    DEFAULT_PREFIX_CACHE,
    DEFAULT_PREFIX_MAX_BLOCKS,
    DEFAULT_PREFIX_TOOL_CACHE_MAX,
    parse_prefix_block_tokens,
    parse_prefix_cache,
    parse_prefix_max_blocks,
    parse_prefix_tool_cache_max,
    # Wave W1: wide-tile WMMA flag default and parser.
    DEFAULT_PREFILL_WMMA_WIDE,
    parse_prefill_wmma_wide,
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


def test_attn_knob_defaults_are_the_recorded_ones() raises:
    # Wave D Lane D2 starting defaults; a change here must
    # come with the trial record in the wave bench note.
    assert_equal(DEFAULT_ATTN_TILE_POSITIONS, 32)
    assert_equal(DEFAULT_ATTN_MAX_SPLITS, 8)
    assert_equal(DEFAULT_ATTN_SPLIT_SPAN_POSITIONS, 512)


def test_parse_attn_knobs_accept_and_refuse() raises:
    assert_equal(parse_attn_tile_positions("16"), 16)
    assert_equal(parse_attn_max_splits("4"), 4)
    assert_equal(parse_attn_split_span("512"), 512)
    var parsers = List[String]()
    parsers.append("tile")
    parsers.append("splits")
    parsers.append("span")
    var saw = 0
    for raw in [String("abc"), String("0"), String("-2")]:
        for which in range(3):
            try:
                if which == 0:
                    _ = parse_attn_tile_positions(raw)
                elif which == 1:
                    _ = parse_attn_max_splits(raw)
                else:
                    _ = parse_attn_split_span(raw)
                assert_true(False, "bad attn knob must refuse")
            except e:
                assert_true(
                    String(e).find("mojo_engine_config") != -1,
                    "refusal must name mojo_engine_config",
                )
                saw += 1
    assert_equal(saw, 9)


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


def test_parse_gemm_knobs_accept_and_refuse() raises:
    assert_equal(parse_prefill_gemm_min_batch("2"), 2)
    assert_equal(parse_prefill_gemm_min_batch("4096"), 4096)
    assert_equal(parse_gemm_tiled_min_batch("8"), 8)
    for raw in ["abc", "0", "-3", "1.5"]:
        var refused = False
        try:
            _ = parse_prefill_gemm_min_batch(raw)
        except e:
            refused = String(e).find("mojo_engine_config") != -1
        assert_true(refused, "min batch must refuse by name: " + raw)
        refused = False
        try:
            _ = parse_gemm_tiled_min_batch(raw)
        except e:
            refused = String(e).find("mojo_engine_config") != -1
        assert_true(refused, "tiled min batch must refuse by name: " + raw)


# Wave E Lane E3: the Glimmer op defaults folded in from
# src/ops/ (GLIMMER_RMS_EPS, GLIMMER_ROPE_BASE,
# GLIMMER_LOGIT_SCALE / GLIMMER_LOGIT_SOFTCAP, GLIMMER_HEAD_DIM,
# GLIMMER_HIDDEN, GLIMMER_VOCAB) keep their exact recorded
# values as EngineConfig defaults, stated here as literals so
# a drift in either the constant or the value fails by name.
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
    assert_equal(cfg.kernels.fuse_qkv_mixed_v, False)
    assert_equal(DEFAULT_FUSE_QKV_MIXED_V, False)
    assert_equal(cfg.kernels.gemv_vdr, False)
    assert_equal(DEFAULT_GEMV_VDR, False)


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


def test_f2_flag_default_is_off() raises:
    # The Wave F2 WMMA prefill experiment ships off (the
    # repo rule: a flag earns its default only with card
    # proof filed in this repo).
    assert_equal(DEFAULT_PREFILL_WMMA, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.wmma, False)


def test_parse_f2_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_wmma(String("1")), True)
    assert_equal(parse_prefill_wmma(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and MOJO_ENGINE_PREFILL_WMMA.
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_wmma(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_WMMA") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_WMMA",
            )


def test_w1_flag_default_is_off() raises:
    # The Wave W1 wide-tile WMMA variant ships off (same
    # earning-a-default rule as F2: card proof first).
    # The dispatch-default wave did NOT flip this flag:
    # wide reaches prefill through the dispatch table's
    # rows, and this config default stays off. In a clean
    # environment the flag is also recorded as not set,
    # which is what lets dispatch tell an explicit 0 from
    # the unset default.
    assert_equal(DEFAULT_PREFILL_WMMA_WIDE, False)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefill.wmma_wide, False)
    assert_equal(cfg.prefill.wmma_wide_set, False)


def test_parse_w1_flag_accept_and_refuse() raises:
    assert_equal(parse_prefill_wmma_wide(String("1")), True)
    assert_equal(parse_prefill_wmma_wide(String("0")), False)
    # Every other spelling refuses, naming mojo_engine_config
    # and MOJO_ENGINE_PREFILL_WMMA_WIDE.
    for raw in [String("true"), String("2"), String(""), String("on")]:
        try:
            _ = parse_prefill_wmma_wide(raw)
            assert_true(False, "bad flag must refuse: " + raw)
        except e:
            assert_true(
                String(e).find("mojo_engine_config") != -1,
                "refusal must name mojo_engine_config",
            )
            assert_true(
                String(e).find("MOJO_ENGINE_PREFILL_WMMA_WIDE") != -1,
                "refusal must name MOJO_ENGINE_PREFILL_WMMA_WIDE",
            )


def test_spec_knob_defaults_are_inert() raises:
    # PL-SPEC ships off (same earning-a-default rule as F1-B):
    # no flag, no draft path, and the recorded burst / verify
    # ranges from the harvested design notes.
    assert_equal(DEFAULT_SPEC_DFLASH, False)
    assert_equal(DEFAULT_SPEC_DRAFT_PATH, String(""))
    assert_equal(DEFAULT_SPEC_DEPTH, 4)
    assert_equal(DEFAULT_SPEC_BURST_MIN, 2)
    assert_equal(DEFAULT_SPEC_BURST_MAX, 6)
    assert_equal(DEFAULT_SPEC_VERIFY_MIN_T, 2)
    assert_equal(DEFAULT_SPEC_VERIFY_MAX_T, 8)
    var cfg = EngineConfig.load()
    assert_equal(cfg.spec.dflash, False)
    assert_equal(cfg.spec.draft_path, String(""))
    assert_equal(cfg.spec.depth, 4)
    assert_equal(cfg.spec.burst_min, 2)
    assert_equal(cfg.spec.burst_max, 6)
    assert_equal(cfg.spec.verify_min_t, 2)
    assert_equal(cfg.spec.verify_max_t, 8)


def test_parse_spec_knobs_accept_and_refuse() raises:
    assert_equal(parse_spec_dflash(String("1")), True)
    assert_equal(parse_spec_dflash(String("0")), False)
    assert_equal(parse_spec_depth(String("3")), 3)
    assert_equal(parse_spec_burst_min(String("2")), 2)
    assert_equal(parse_spec_burst_max(String("6")), 6)
    assert_equal(parse_spec_verify_min_t(String("2")), 2)
    assert_equal(parse_spec_verify_max_t(String("8")), 8)
    assert_equal(
        parse_spec_draft_path(String("/tmp/d.gguf")), String("/tmp/d.gguf")
    )
    # Bad spellings refuse, naming mojo_engine_config and the
    # knob's own env var.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_SPEC_DFLASH")))
    cases.append((1, String("0"), String("MOJO_ENGINE_SPEC_DEPTH")))
    cases.append((1, String("-2"), String("MOJO_ENGINE_SPEC_DEPTH")))
    cases.append((2, String("x"), String("MOJO_ENGINE_SPEC_BURST_MIN")))
    cases.append((3, String(""), String("MOJO_ENGINE_SPEC_BURST_MAX")))
    cases.append((4, String("1.5"), String("MOJO_ENGINE_SPEC_VERIFY_MIN_T")))
    cases.append((5, String("abc"), String("MOJO_ENGINE_SPEC_VERIFY_MAX_T")))
    cases.append((6, String(""), String("MOJO_ENGINE_SPEC_DRAFT_PATH")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_spec_dflash(raw)
            elif which == 1:
                _ = parse_spec_depth(raw)
            elif which == 2:
                _ = parse_spec_burst_min(raw)
            elif which == 3:
                _ = parse_spec_burst_max(raw)
            elif which == 4:
                _ = parse_spec_verify_min_t(raw)
            elif which == 5:
                _ = parse_spec_verify_max_t(raw)
            else:
                _ = parse_spec_draft_path(raw)
            assert_true(False, "bad spec knob must refuse: " + raw)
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


def test_h2_knob_defaults_are_inert() raises:
    var cfg = EngineConfig.load()
    assert_equal(cfg.load_plan.enabled, DEFAULT_LOAD_PLAN)
    assert_equal(cfg.load_plan.enabled, False)
    assert_equal(cfg.load_plan.prefix_pool_bytes, DEFAULT_PREFIX_POOL_BYTES)
    assert_equal(cfg.load_plan.prefix_pool_bytes, 0)
    assert_equal(
        cfg.load_plan.min_context_len, DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN
    )
    assert_equal(cfg.load_plan.min_context_len, 4096)
    assert_equal(
        cfg.load_plan.min_draft_cache_positions,
        DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS,
    )
    assert_equal(cfg.load_plan.min_draft_cache_positions, 1024)


def test_parse_h2_knobs_accept_and_refuse() raises:
    assert_equal(parse_load_plan("1"), True)
    assert_equal(parse_load_plan("0"), False)
    assert_equal(parse_prefix_pool_bytes("0"), 0)
    assert_equal(parse_prefix_pool_bytes("1048576"), 1048576)
    assert_equal(parse_load_plan_min_context_len("8192"), 8192)
    assert_equal(parse_load_plan_min_draft_cache_positions("512"), 512)
    var saw = 0
    try:
        _ = parse_load_plan("yes")
        assert_true(False, "a non-0/1 load plan flag must refuse")
    except e:
        assert_true(
            String(e).find("mojo_engine_config") != -1,
            "refusal must name mojo_engine_config",
        )
        assert_true(
            String(e).find("MOJO_ENGINE_LOAD_PLAN") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_prefix_pool_bytes("-5")
        assert_true(False, "a negative prefix pool must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_PREFIX_POOL_BYTES") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_prefix_pool_bytes("abc")
        assert_true(False, "a non-numeric prefix pool must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_PREFIX_POOL_BYTES") != -1,
            "refusal must name its env var",
        )
        saw += 1
    try:
        _ = parse_load_plan_min_context_len("0")
        assert_true(False, "a zero context floor must refuse")
    except e:
        assert_true(
            String(e).find("MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN") != -1,
            "refusal must name its env var",
        )
        saw += 1
    assert_equal(saw, 4)
def test_h5_knob_defaults_are_inert() raises:
    # H5 ships off (same earning-a-default rule as F1-B and
    # PL-SPEC): no pool, the recorded block size and caps.
    assert_equal(DEFAULT_PREFIX_CACHE, False)
    assert_equal(DEFAULT_PREFIX_BLOCK_TOKENS, 16)
    assert_equal(DEFAULT_PREFIX_MAX_BLOCKS, 4096)
    assert_equal(DEFAULT_PREFIX_TOOL_CACHE_MAX, 512)
    var cfg = EngineConfig.load()
    assert_equal(cfg.prefix.enabled, False)
    assert_equal(cfg.prefix.block_tokens, 16)
    assert_equal(cfg.prefix.max_blocks, 4096)
    assert_equal(cfg.prefix.tool_cache_max, 512)


def test_parse_h5_knobs_accept_and_refuse() raises:
    assert_equal(parse_prefix_cache(String("1")), True)
    assert_equal(parse_prefix_cache(String("0")), False)
    assert_equal(parse_prefix_block_tokens(String("8")), 8)
    assert_equal(parse_prefix_max_blocks(String("1024")), 1024)
    assert_equal(parse_prefix_tool_cache_max(String("64")), 64)
    # Bad spellings refuse, naming mojo_engine_config and the
    # knob's own env var.
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_PREFIX_CACHE")))
    cases.append((1, String("0"), String("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")))
    cases.append((1, String("-4"), String("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")))
    cases.append((2, String("x"), String("MOJO_ENGINE_PREFIX_MAX_BLOCKS")))
    cases.append((3, String(""), String("MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_prefix_cache(raw)
            elif which == 1:
                _ = parse_prefix_block_tokens(raw)
            elif which == 2:
                _ = parse_prefix_max_blocks(raw)
            else:
                _ = parse_prefix_tool_cache_max(raw)
            assert_true(False, "bad H5 knob must refuse: " + raw)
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


def test_spec_lookup_knob_defaults_are_inert() raises:
    # Wave L1 ships off, with the proven Rust NgramConfig
    # values recorded as the defaults.
    assert_equal(DEFAULT_SPEC_LOOKUP, False)
    assert_equal(DEFAULT_SPEC_LOOKUP_MAX_MATCH, 8)
    assert_equal(DEFAULT_SPEC_LOOKUP_MIN_MATCH, 2)
    assert_equal(DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS, 16)
    assert_equal(DEFAULT_SPEC_LOOKUP_WINDOW, 65536)
    assert_equal(DEFAULT_SPEC_LOOKUP_HISTORY, 1048576)
    var cfg = EngineConfig.load()
    assert_equal(cfg.lookup.enabled, False)
    assert_equal(cfg.lookup.max_match, 8)
    assert_equal(cfg.lookup.min_match, 2)
    assert_equal(cfg.lookup.max_proposals, 16)
    assert_equal(cfg.lookup.window, 65536)
    assert_equal(cfg.lookup.history, 1048576)


def test_parse_spec_lookup_knobs_accept_and_refuse() raises:
    assert_equal(parse_spec_lookup(String("1")), True)
    assert_equal(parse_spec_lookup(String("0")), False)
    assert_equal(parse_spec_lookup_max_match(String("5")), 5)
    assert_equal(parse_spec_lookup_min_match(String("1")), 1)
    assert_equal(parse_spec_lookup_max_proposals(String("24")), 24)
    # The window and history knobs take 0 (unbounded) as a
    # legal value, unlike the positive-only knobs.
    assert_equal(parse_spec_lookup_window(String("0")), 0)
    assert_equal(parse_spec_lookup_window(String("1024")), 1024)
    assert_equal(parse_spec_lookup_history(String("0")), 0)
    assert_equal(parse_spec_lookup_history(String("99")), 99)
    var cases = List[Tuple[Int, String, String]]()
    cases.append((0, String("yes"), String("MOJO_ENGINE_SPEC_LOOKUP")))
    cases.append((1, String("0"), String("MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")))
    cases.append((2, String("-1"), String("MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")))
    cases.append(
        (3, String("x"), String("MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS"))
    )
    cases.append((4, String("-2"), String("MOJO_ENGINE_SPEC_LOOKUP_WINDOW")))
    cases.append((5, String("1.5"), String("MOJO_ENGINE_SPEC_LOOKUP_HISTORY")))
    var saw = 0
    for i in range(len(cases)):
        var which = cases[i][0]
        var raw = cases[i][1]
        var env_name = cases[i][2]
        try:
            if which == 0:
                _ = parse_spec_lookup(raw)
            elif which == 1:
                _ = parse_spec_lookup_max_match(raw)
            elif which == 2:
                _ = parse_spec_lookup_min_match(raw)
            elif which == 3:
                _ = parse_spec_lookup_max_proposals(raw)
            elif which == 4:
                _ = parse_spec_lookup_window(raw)
            else:
                _ = parse_spec_lookup_history(raw)
            assert_true(False, "bad lookup knob must refuse: " + raw)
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


def test_h3_knob_defaults() raises:
    # Wave H3, as promoted by the dispatch-default wave
    # (2026-11-30, David's approval): tuned dispatch ON by
    # default, seeded table (empty spec), and the recorded
    # arch fact, in a clean environment.
    assert_equal(DEFAULT_TUNED_DISPATCH, True)
    assert_equal(DEFAULT_DISPATCH_TABLE, String(""))
    assert_equal(DEFAULT_DISPATCH_ARCH, String("gfx1100"))
    var cfg = EngineConfig.load()
    assert_equal(cfg.dispatch.tuned_dispatch, True)
    assert_equal(cfg.dispatch.table_spec, String(""))
    assert_equal(cfg.dispatch.arch, String("gfx1100"))


def test_parse_h3_knobs_accept_and_refuse() raises:
    assert_equal(parse_tuned_dispatch(String("1")), True)
    assert_equal(parse_tuned_dispatch(String("0")), False)
    assert_equal(
        parse_dispatch_arch(String("gfx1201")), String("gfx1201")
    )
    assert_equal(
        parse_dispatch_table(String("decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0")),
        String("decode.gemv|Q4_K|row|gfx1100|b1|vdr|1|0"),
    )
    var refused = False
    try:
        _ = parse_tuned_dispatch(String("yes"))
    except e:
        refused = String(e).find("MOJO_ENGINE_TUNED_DISPATCH") != -1
    assert_true(refused)
    var refused2 = False
    try:
        _ = parse_dispatch_arch(String(""))
    except e:
        refused2 = String(e).find("MOJO_ENGINE_DISPATCH_ARCH") != -1
    assert_true(refused2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
