# generate_main.mojo - the end-to-end generation runner.
#
# Opens the real Glimmer model through the GGUF loader,
# tokenizes the golden prompt "The capital of France is" with
# the Wave A tokenizer (BOS prepended by the caller, exactly
# as the Rust golden harness builds its prompt ids: encode()
# adds no BOS, the harness does), wraps the model in
# GlimmerForwardAdapter, and runs B4's greedy generate for 16
# tokens at eos 200001. Prints the prompt ids, every produced
# token id, the decoded text, a first-8 golden comparison,
# and first-light timing:
#
#   PREFILL_MS    measured on a SECOND fresh model stepping
#                 the same prompt ids (forward_rows), so the
#                 timed pass cannot pollute the run's cache.
#   GENERATE_MS   the whole generate() call (6 prefill steps
#                 + 15 decode steps + 16 logits evaluations).
#   DECODE_TOK_S  approximate: 15 decode steps over
#                 (GENERATE_MS - PREFILL_MS); the spread of
#                 logits evaluations across that window makes
#                 this a first-light figure, not a benchmark.
#
# Usage (from the mojo-engine/ directory):
#   mojo run -I src src/runner/generate_main.mojo
# Model path comes from EngineConfig (MOJO_ENGINE_MODEL_PATH
# over the compiled default), as everywhere else in the
# engine. Exit 0 on a completed run (the GOLDEN line carries
# the verdict), exit 2 with a REFUSAL line on any refusal.
#
# Wave C (Lane C3): when the environment variable
# MOJO_ENGINE_GPU is set to a value other than "" and "0"
# (the diag seam's convention, diag.debug_value_enabled), the
# run drives GpuGlimmerModel instead of the CPU model, the
# same prints, and the same prefill-measurement construction
# (a second fresh model stepping the prompt ids). Wave F:
# the GPU drive is generate_device (the resident-seam loop,
# generate()'s exact semantics with decode steps resident on
# device); the CPU path still runs B4's generate(). The
# default is the CPU path,
# exactly as Wave B shipped. One printed line names the path
# taken: MODEL_PATH_KIND gpu|cpu. Every other printed line
# keeps its Wave B format.
#
# Wave S1 (PL-SAMPLER): the sampler knobs arrive from
# EngineConfig (MOJO_ENGINE_SAMPLE_*). SAMPLER_MODE prints
# greedy or sampled; sampled prints the four knob values.
# The plain paths call the sampled generate twins only when
# the temperature is positive (a greedy config keeps the
# original loops, so the default run is untouched code as
# well as identical output). The spec paths pass
# temperature / top_p / seed through the sessions'
# from_engine_config seam, which already carries them as
# per-run parameters; top_k has no spec distribution stage,
# so spec + sampled + top_k refuses BY NAME
# (spec_sampler_top_k_unsupported) instead of silently
# dropping the filter.
#
# Wave L1-GPU: MOJO_ENGINE_SPEC_LOOKUP with MOJO_ENGINE_GPU
# set drives the DEVICE session with the host lookup source
# (GpuSpecSession over LookupDraftSource), replacing the
# L1 wave's spec_lookup_device_unsupported refusal. The
# source stays on the host by design (its search is cheap
# text work over the committed history); the target, the
# verify forward, and the walk all run on device through
# the same session the DFlash device arm uses, with an
# empty capture list (the source conditions on tokens
# only). The CPU lookup arm keeps its L1 shape exactly:
# greedy, no sampler prints. The GPU lookup arm composes
# with sampling through the session's from_engine_config
# seam under the same top_k refusal as the DFlash arms.

from std.os import getenv
from std.sys import exit
from std.time import perf_counter_ns

from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from config import emit_effective, knob_specs, load_env_view
from diag import debug_value_enabled, log_debug
from telemetry import (
    Attr,
    Telemetry,
    attr_int,
    attr_string,
    fnv1a64_hex,
    report_refusal_oneshot,
)
from dispatch.table import dispatched_flags
from generate.generate import (
    generate,
    generate_device,
    generate_device_sampled,
    generate_sampled,
)
from generate.sampler import golden_first_match
from gpu.context import GPU_SCRATCH_ENVELOPE_BYTES
from gpu.load_plan import emit_plan, plan_for_gpu_model, plan_load
from gpu.weights import weights_total_bytes
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter, GlimmerModel
from spec.dflash_model import DflashModel
from sampler.sampler import SamplerConfig
from spec.dflash_speculator import DflashSpeculator
from spec.gpu_dflash_cache import dflash_device_cache_bytes
from spec.gpu_dflash_speculator import (
    DeviceDflashSpeculator,
    dflash_device_total_bytes,
)
from spec.gpu_session import GpuSpecSession, gpu_spec_route, lookup_spec_route
from spec.lookup_source import LookupConfig, LookupDraftSource
from spec.session import SpecSession
from tokenizer.gguf_vocab import load_tokenizer_data
from tokenizer.tokenizer import Tokenizer

comptime PROMPT_TEXT = "The capital of France is"
comptime MAX_TOKENS = 16
comptime EOS_ID = 200001


def _strict_ok(tok: Tokenizer, ids: List[Int]) -> Bool:
    try:
        _ = tok.decode(ids)
        return True
    except:
        return False


def _golden() -> List[Int]:
    var g = List[Int]()
    for t in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        g.append(t)
    return g^


def _ids_string(ids: List[Int]) -> String:
    var out = String("[")
    for i in range(len(ids)):
        if i > 0:
            out += ", "
        out += String(ids[i])
    out += "]"
    return out


def _use_gpu() -> Bool:
    """True when MOJO_ENGINE_GPU selects the GPU path: any
    value other than "" and "0", the diag seam's convention."""
    return debug_value_enabled(getenv("MOJO_ENGINE_GPU"))


def _report_results(
    tok: Tokenizer,
    tokens_out: List[Int],
    generate_ms: Int,
    mut tel: Telemetry,
    route: String,
    prompt_tokens: Int,
    sampler_mode: String,
) raises:
    """The result prints shared by both paths, in Wave B
    order and formats: GENERATE_MS, TOKENS_COUNT, TOKENS,
    TEXT, TEXT_STRICT_OK, GOLDEN_FIRST8_MATCH. The OTEL
    lane adds the generate.complete span at the same
    point (same figures, second throat: the telemetry
    sink); a disabled sink makes the call a no-op and
    every print above is unchanged."""
    print("GENERATE_MS", String(generate_ms))
    print("TOKENS_COUNT", String(len(tokens_out)))
    print("TOKENS", _ids_string(tokens_out))

    var text = tok.decode_lossy(tokens_out.copy())
    print("TEXT", text)
    print(
        "TEXT_STRICT_OK",
        String(1 if _strict_ok(tok, tokens_out.copy()) else 0),
    )

    var golden = _golden()
    # The comparison itself is generate.sampler's
    # golden_first_match, the same function the suite's
    # poison gates exercise with a flipped 8th token.
    var gmatch = 1 if golden_first_match(tokens_out, golden) else 0
    print("GOLDEN_FIRST8_MATCH", String(gmatch))
    _ = log_debug(
        "runner",
        "generated "
        + String(len(tokens_out))
        + " tokens, match "
        + String(gmatch),
    )
    tel.generate_complete(
        route, prompt_tokens, len(tokens_out), generate_ms, gmatch, sampler_mode
    )
    tel.flush()


def _report_prefill(prefill_ms: Int, generate_ms: Int):
    """The prefill timing prints, Wave B order and formats."""
    print("PREFILL_MS", String(prefill_ms))
    var decode_ms = generate_ms - prefill_ms
    if decode_ms > 0:
        var step_ms = Float64(decode_ms) / 15.0
        print("DECODE_STEP_MS_APPROX", String(step_ms))
        print("DECODE_TOK_S_APPROX", String(1000.0 / step_ms))
    print("RUNNER_DONE")


def _gpu_generate_phase(
    path: String,
    context_len: Int,
    budget_bytes: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_span: Int,
    prompt: List[Int],
    prefill_gemm_min_batch: Int,
    gemm_tiled_min_batch: Int,
    prefill_batch_min_tokens: Int,
    gemv_wave32: Bool,
    fuse_gate_up: Bool,
    fuse_qkv: Bool,
    fuse_qkv_mixed_v: Bool,
    gemv_vdr: Bool,
    prefill_wmma: Bool,
    load_plan_on: Bool,
    prefix_pool_bytes: Int,
    load_plan_min_context_len: Int,
    prefill_wmma_wide: Bool,
    prefill_dequant_f16: Bool,
    prefill_dequant_f16_big: Bool,
    prefill_dequant_f16_fast: Bool,
    prefill_dequant_f16_dbuf: Bool,
    prefill_attn_gqa: Bool,
    prefill_resident: Bool,
    prefill_kv_append_batch: Bool,
    prefill_dequant_f16_arena: Bool,
    verify_resident: Bool,
    gemv_q5k_hoist: Bool,
    prefill_attn_gqa_splitdot: Bool,
    dequant_iq_grid: Bool,
    iq_tables_dir: String,
    sampler_cfg: SamplerConfig,
    cache_dtype: String,
    prefill_attn_upstream_bf16: Bool,
) raises -> Tuple[List[Int], Int, Int]:
    """Build the GPU model, time its load, generate, and
    DESTROY the model on return. Wave C integration fix: the
    CPU path holds its generate model and its fresh prefill
    model alive at the same time (host RAM shrugs); on device
    two resident models are about 41 GB against a 24 GB card,
    so the GPU path phases the two constructions - the
    prefill model is built only after this one is gone. The
    printed lines and their order are unchanged. Wave H2:
    with the load plan on, the CPU model is priced before
    the device build and the build uses the plan's effective
    context (the requested one whenever the plan fits
    without yielding)."""
    var t0 = perf_counter_ns()
    var cpu_model = GlimmerModel.open_configured(
        path, dequant_iq_grid, iq_tables_dir
    )
    var effective_context = context_len
    if load_plan_on:
        var plan = plan_for_gpu_model(
            cpu_model,
            context_len,
            load_plan_min_context_len,
            prefix_pool_bytes,
            0,
            0,
            0,
            0,
            budget_bytes,
            cache_dtype,
        )
        _ = emit_plan(plan)
        effective_context = plan.context_len
    var model = GpuGlimmerModel(
        cpu_model^,
        effective_context,
        budget_bytes,
        attn_tile,
        attn_max_splits,
        attn_span,
        prefill_gemm_min_batch,
        gemm_tiled_min_batch,
        prefill_batch_min_tokens,
        gemv_wave32,
        fuse_gate_up,
        fuse_qkv,
        fuse_qkv_mixed_v,
        gemv_vdr,
        prefill_wmma,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_resident,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        verify_resident,
        gemv_q5k_hoist,
        prefill_attn_gqa_splitdot,
        cache_dtype,
        prefill_attn_upstream_bf16,
    )
    var t_load = perf_counter_ns()
    var load_ms = Int((t_load - t0) // 1_000_000)
    var t_gen0 = perf_counter_ns()
    var out: List[Int]
    if sampler_cfg.is_greedy():
        out = generate_device(model, prompt.copy(), MAX_TOKENS, EOS_ID)
    else:
        out = generate_device_sampled(
            model, prompt.copy(), MAX_TOKENS, EOS_ID, sampler_cfg
        )
    var t_gen1 = perf_counter_ns()
    var generate_ms = Int((t_gen1 - t_gen0) // 1_000_000)
    return (out^, load_ms, generate_ms)


def _gpu_prefill_phase(
    path: String,
    context_len: Int,
    budget_bytes: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_span: Int,
    prompt: List[Int],
    prefill_gemm_min_batch: Int,
    gemm_tiled_min_batch: Int,
    prefill_batch_min_tokens: Int,
    gemv_wave32: Bool,
    fuse_gate_up: Bool,
    fuse_qkv: Bool,
    fuse_qkv_mixed_v: Bool,
    gemv_vdr: Bool,
    prefill_wmma: Bool,
    load_plan_on: Bool,
    prefix_pool_bytes: Int,
    load_plan_min_context_len: Int,
    prefill_wmma_wide: Bool,
    prefill_dequant_f16: Bool,
    prefill_dequant_f16_big: Bool,
    prefill_dequant_f16_fast: Bool,
    prefill_dequant_f16_dbuf: Bool,
    prefill_attn_gqa: Bool,
    prefill_resident: Bool,
    prefill_kv_append_batch: Bool,
    prefill_dequant_f16_arena: Bool,
    verify_resident: Bool,
    gemv_q5k_hoist: Bool,
    prefill_attn_gqa_splitdot: Bool,
    cache_dtype: String,
    dequant_iq_grid: Bool,
    iq_tables_dir: String,
    prefill_attn_upstream_bf16: Bool,
) raises -> Int:
    """Build a fresh GPU model (the generate model is already
    destroyed), time forward_rows over the prompt ids, and
    destroy it on return. The Wave B prefill construction,
    phased for device memory. Wave H2: priced before the
    build when the load plan is on, exactly as the generate
    phase."""
    var cpu_model = GlimmerModel.open_configured(
        path, dequant_iq_grid, iq_tables_dir
    )
    var effective_context = context_len
    if load_plan_on:
        var plan = plan_for_gpu_model(
            cpu_model,
            context_len,
            load_plan_min_context_len,
            prefix_pool_bytes,
            0,
            0,
            0,
            0,
            budget_bytes,
            cache_dtype,
        )
        _ = emit_plan(plan)
        effective_context = plan.context_len
    var fresh = GpuGlimmerModel(
        cpu_model^,
        effective_context,
        budget_bytes,
        attn_tile,
        attn_max_splits,
        attn_span,
        prefill_gemm_min_batch,
        gemm_tiled_min_batch,
        prefill_batch_min_tokens,
        gemv_wave32,
        fuse_gate_up,
        fuse_qkv,
        fuse_qkv_mixed_v,
        gemv_vdr,
        prefill_wmma,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_resident,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        verify_resident,
        gemv_q5k_hoist,
        prefill_attn_gqa_splitdot,
        cache_dtype,
        prefill_attn_upstream_bf16,
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    return Int((t_pf1 - t_pf0) // 1_000_000)


def _run_spec(
    config: EngineConfig,
    path: String,
    tok: Tokenizer,
    prompt: List[Int],
    sampler_cfg: SamplerConfig,
    mut tel: Telemetry,
) raises:
    """The Wave PL-SPEC path (MOJO_ENGINE_SPEC_DFLASH=1): the
    speculative session over the CPU target with the DFlash
    draft. Same result prints as the plain paths; the spec
    stream starts with the prefill's pending token exactly
    where plain generate()'s first output token sits, and
    the stop rule is the session's (a stop token is emitted
    inclusively - see spec/session). Extra prints name the
    route and the round stats. Prefill timing uses the same
    second-fresh-model construction as the CPU path."""
    print("SPEC_DFLASH", "1")
    print("SPEC_DRAFT_PATH", config.spec.draft_path)
    var t0 = perf_counter_ns()
    var model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var m_layers = model.cfg.layers
    var m_hidden = model.cfg.hidden
    var m_vocab = model.cfg.vocab
    var speculator = DflashSpeculator.open(config.spec.draft_path, model)
    var layers = speculator.model.cfg.target_layers.copy()
    var session = SpecSession[DflashSpeculator].from_engine_config(
        model^,
        speculator^,
        layers,
        config,
        sampler_cfg.temperature,
        sampler_cfg.top_p,
        sampler_cfg.seed,
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "cpu_spec_dflash",
        Int((t_load - t0) // 1_000_000),
        m_layers,
        m_hidden,
        m_vocab,
        List[Attr](),
    )
    tel.flush()

    var t_gen0 = perf_counter_ns()
    session.begin(prompt)
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    _report_results(
        tok,
        out,
        generate_ms,
        tel,
        "cpu_spec_dflash",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )
    print("SPEC_ROUNDS", String(session.stats.rounds))
    print("SPEC_PROPOSED", String(session.stats.proposed))
    print("SPEC_ACCEPTED", String(session.stats.accepted))
    print(
        "SPEC_ACCEPTANCE_RATE", String(session.stats.acceptance_rate())
    )
    tel.spec_verdict(
        "cpu_spec_dflash",
        session.stats.rounds,
        session.stats.proposed,
        session.stats.accepted,
        Float64(session.stats.acceptance_rate()),
    )
    tel.flush()

    var fresh = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    var prefill_ms = (t_pf1 - t_pf0) // 1_000_000
    _report_prefill(prefill_ms, generate_ms)


def _run_lookup(
    config: EngineConfig,
    path: String,
    tok: Tokenizer,
    prompt: List[Int],
    mut tel: Telemetry,
) raises:
    """The Wave L1 path (MOJO_ENGINE_SPEC_LOOKUP=1): the
    speculative session over the CPU target with the
    history lookup draft source. Same result prints as
    _run_spec; the source runs no forward, so there is no
    draft path to print and LOAD_MS carries no draft load.
    Prefill timing uses the same second-fresh-model
    construction as the CPU paths."""
    print("SPEC_LOOKUP", "1")
    var t0 = perf_counter_ns()
    var model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var m_layers = model.cfg.layers
    var m_hidden = model.cfg.hidden
    var m_vocab = model.cfg.vocab
    var source = LookupDraftSource.open(
        model, LookupConfig.from_engine_config(config)
    )
    var layers = List[Int]()
    var session = SpecSession[LookupDraftSource].from_engine_config(
        model^, source^, layers, config
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "cpu_spec_lookup",
        Int((t_load - t0) // 1_000_000),
        m_layers,
        m_hidden,
        m_vocab,
        List[Attr](),
    )
    tel.flush()

    var t_gen0 = perf_counter_ns()
    session.begin(prompt)
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    _report_results(
        tok, out, generate_ms, tel, "cpu_spec_lookup", len(prompt), "greedy"
    )
    print("SPEC_ROUNDS", String(session.stats.rounds))
    print("SPEC_PROPOSED", String(session.stats.proposed))
    print("SPEC_ACCEPTED", String(session.stats.accepted))
    print(
        "SPEC_ACCEPTANCE_RATE", String(session.stats.acceptance_rate())
    )
    tel.spec_verdict(
        "cpu_spec_lookup",
        session.stats.rounds,
        session.stats.proposed,
        session.stats.accepted,
        Float64(session.stats.acceptance_rate()),
    )
    tel.flush()

    var fresh = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    var prefill_ms = (t_pf1 - t_pf0) // 1_000_000
    _report_prefill(prefill_ms, generate_ms)


def _run_gpu_lookup(
    config: EngineConfig,
    path: String,
    tok: Tokenizer,
    prompt: List[Int],
    sampler_cfg: SamplerConfig,
    mut tel: Telemetry,
) raises:
    """The Wave L1-GPU path (MOJO_ENGINE_SPEC_LOOKUP=1 with
    MOJO_ENGINE_GPU set): the speculative session over the
    DEVICE target with the history lookup source driving
    it from the host - GpuSpecSession over
    LookupDraftSource. The source runs no forward and
    holds no device state: it searches the committed
    history on the host (cheap text work, by design) and
    hands the session one proposal list per round; every
    heavy step (the verify forward, the device KV
    checkpoint/rewind, the correction walk's device
    argmax finish) is the device path the DFlash arm
    card-proved. The session is built with an empty
    capture list: the source conditions on tokens only,
    so there is nothing to capture for it. Same result
    prints as _run_lookup plus SPEC_DEVICE.

    Prefill timing is the session's own begin(), as on
    the DFlash device arm: two resident device target
    models do not fit the card, so there is no second
    fresh model to time. Wave H2 composition: with the
    load plan on, the target load is priced before the
    device build (no draft figures: the lookup source
    owns no device bytes) and the build uses the plan's
    effective context, exactly as the plain GPU phases
    price theirs."""
    print("SPEC_LOOKUP", "1")
    print("SPEC_DEVICE", "1")
    var eff = dispatched_flags(config)
    tel.dispatch_resolution(eff)
    tel.flush()
    var t0 = perf_counter_ns()
    var cpu_model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var m_layers = cpu_model.cfg.layers
    var m_hidden = cpu_model.cfg.hidden
    var m_vocab = cpu_model.cfg.vocab
    var plan_attrs = List[Attr]()
    var context_len = config.model.context_len
    if config.load_plan.enabled:
        var plan = plan_for_gpu_model(
            cpu_model,
            config.model.context_len,
            config.load_plan.min_context_len,
            config.load_plan.prefix_pool_bytes,
            0,
            0,
            0,
            0,
            config.model.gpu_budget_bytes,
            eff.cache_dtype,
        )
        _ = emit_plan(plan)
        plan_attrs.append(attr_int("plan.weights_bytes", plan.weights_bytes))
        plan_attrs.append(attr_int("plan.kv_bytes", plan.kv_bytes))
        plan_attrs.append(attr_int("plan.total_bytes", plan.total_bytes))
        plan_attrs.append(attr_int("plan.budget_bytes", plan.budget_bytes))
        plan_attrs.append(attr_int("plan.context_len", plan.context_len))
        plan_attrs.append(attr_string("plan.yields", plan.yields))
        context_len = plan.context_len
    var model = GpuGlimmerModel(
        cpu_model^,
        context_len,
        config.model.gpu_budget_bytes,
        config.attention.tile_positions,
        config.attention.max_splits,
        config.attention.split_span_positions,
        config.prefill.gemm_min_batch,
        config.prefill.gemm_tiled_min_batch,
        config.prefill.batch_min_tokens,
        eff.gemv_wave32,
        eff.fuse_gate_up,
        eff.fuse_qkv,
        eff.fuse_qkv_mixed_v,
        eff.gemv_vdr,
        eff.prefill_wmma,
        eff.prefill_wmma_wide,
        eff.prefill_dequant_f16,
        eff.prefill_dequant_f16_big,
        eff.prefill_dequant_f16_fast,
        eff.prefill_dequant_f16_dbuf,
        eff.prefill_attn_gqa,
        eff.prefill_resident,
        eff.prefill_kv_append_batch,
        eff.prefill_dequant_f16_arena,
        eff.verify_resident,
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
        eff.cache_dtype,
        eff.prefill_attn_upstream_bf16,
    )
    var source = LookupDraftSource.open(
        model.cpu, LookupConfig.from_engine_config(config)
    )
    var layers = List[Int]()
    var session = GpuSpecSession[LookupDraftSource].from_engine_config(
        model^,
        source^,
        layers,
        config,
        sampler_cfg.temperature,
        sampler_cfg.top_p,
        sampler_cfg.seed,
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "gpu_spec_lookup",
        Int((t_load - t0) // 1_000_000),
        m_layers,
        m_hidden,
        m_vocab,
        plan_attrs^,
    )
    tel.flush()

    var t_gen0 = perf_counter_ns()
    session.begin(prompt)
    var t_begin = perf_counter_ns()
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    var begin_ms = (t_begin - t_gen0) // 1_000_000
    _report_results(
        tok,
        out,
        generate_ms,
        tel,
        "gpu_spec_lookup",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )
    print("SPEC_ROUNDS", String(session.stats.rounds))
    print("SPEC_PROPOSED", String(session.stats.proposed))
    print("SPEC_ACCEPTED", String(session.stats.accepted))
    print(
        "SPEC_ACCEPTANCE_RATE", String(session.stats.acceptance_rate())
    )
    tel.spec_verdict(
        "gpu_spec_lookup",
        session.stats.rounds,
        session.stats.proposed,
        session.stats.accepted,
        Float64(session.stats.acceptance_rate()),
    )
    tel.flush()
    _report_prefill(begin_ms, generate_ms)


def _run_gpu_spec(
    config: EngineConfig,
    path: String,
    tok: Tokenizer,
    prompt: List[Int],
    sampler_cfg: SamplerConfig,
    mut tel: Telemetry,
) raises:
    """The Wave GPU-SPEC path (MOJO_ENGINE_SPEC_DFLASH=1 with
    MOJO_ENGINE_GPU set): the speculative session over the
    DEVICE target with the DFlash draft on device -
    GpuSpecSession over DeviceDflashSpeculator. Same result
    prints as _run_spec plus SPEC_DEVICE; the spec stream
    and stop rule are the session's, exactly as the CPU
    path. The draft runtime's budget cap is what remains of
    the configured GPU budget after the target's own
    reservations, so the two contexts together never
    promise more than the operator configured; the draft
    build refuses spec_dflash_device_budget by name when
    its ledger does not fit in the remainder.

    Prefill timing differs from _run_spec by necessity: two
    resident device target models do not fit the card, so
    PREFILL_MS here is the session's own begin() (the
    chunked capturing prefill plus draft priming) measured
    in place, not a second fresh model. It is the real
    priming cost of this path."""
    print("SPEC_DFLASH", "1")
    print("SPEC_DEVICE", "1")
    print("SPEC_DRAFT_PATH", config.spec.draft_path)
    var eff = dispatched_flags(config)
    tel.dispatch_resolution(eff)
    var t0 = perf_counter_ns()
    # Wave H2: with the load plan on, BOTH loads are priced
    # before either device build: the draft is opened on the
    # host against the target's CPU model, priced from the
    # speculator's own byte figures (its fixed bytes carry
    # its runtime's scratch envelope, as open_device's check
    # charges it), and the plan's yielded context and draft
    # capacity are what get built. open_device still
    # re-prices and re-checks against the remainder cap
    # below; the plan is the earlier, fuller accounting
    # (it also charges the prefix pool reservation).
    var cpu_model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var m_layers = cpu_model.cfg.layers
    var m_hidden = cpu_model.cfg.hidden
    var m_vocab = cpu_model.cfg.vocab
    var plan_attrs = List[Attr]()
    var context_len = config.model.context_len
    var draft_capacity = config.model.context_len
    if config.load_plan.enabled:
        var draft_cpu = DflashModel.open(
            config.spec.draft_path,
            cpu_model.embd.copy(),
            cpu_model.output.copy(),
        )
        var requested_capacity = config.model.context_len
        if requested_capacity > draft_cpu.cfg.context_length:
            requested_capacity = draft_cpu.cfg.context_length
        var plan = plan_load(
            weights_total_bytes(cpu_model),
            cpu_model.cfg.kinds.copy(),
            cpu_model.cfg.kv_heads,
            cpu_model.cfg.head_dim,
            config.model.context_len,
            config.load_plan.min_context_len,
            config.load_plan.prefix_pool_bytes,
            dflash_device_total_bytes(draft_cpu, 0)
            + GPU_SCRATCH_ENVELOPE_BYTES,
            dflash_device_cache_bytes(draft_cpu.cfg, 1),
            requested_capacity,
            config.load_plan.min_draft_cache_positions,
            GPU_SCRATCH_ENVELOPE_BYTES,
            config.model.gpu_budget_bytes,
            eff.cache_dtype,
        )
        _ = emit_plan(plan)
        plan_attrs.append(attr_int("plan.weights_bytes", plan.weights_bytes))
        plan_attrs.append(attr_int("plan.kv_bytes", plan.kv_bytes))
        plan_attrs.append(attr_int("plan.draft_bytes", plan.draft_bytes))
        plan_attrs.append(attr_int("plan.total_bytes", plan.total_bytes))
        plan_attrs.append(attr_int("plan.budget_bytes", plan.budget_bytes))
        plan_attrs.append(attr_int("plan.context_len", plan.context_len))
        plan_attrs.append(
            attr_int("plan.draft_cache_capacity", plan.draft_cache_capacity)
        )
        plan_attrs.append(attr_string("plan.yields", plan.yields))
        context_len = plan.context_len
        draft_capacity = plan.draft_cache_capacity
    var model = GpuGlimmerModel(
        cpu_model^,
        context_len,
        config.model.gpu_budget_bytes,
        config.attention.tile_positions,
        config.attention.max_splits,
        config.attention.split_span_positions,
        config.prefill.gemm_min_batch,
        config.prefill.gemm_tiled_min_batch,
        config.prefill.batch_min_tokens,
        eff.gemv_wave32,
        eff.fuse_gate_up,
        eff.fuse_qkv,
        eff.fuse_qkv_mixed_v,
        eff.gemv_vdr,
        eff.prefill_wmma,
        eff.prefill_wmma_wide,
        eff.prefill_dequant_f16,
        eff.prefill_dequant_f16_big,
        eff.prefill_dequant_f16_fast,
        eff.prefill_dequant_f16_dbuf,
        eff.prefill_attn_gqa,
        eff.prefill_resident,
        eff.prefill_kv_append_batch,
        eff.prefill_dequant_f16_arena,
        eff.verify_resident,
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
        eff.cache_dtype,
        eff.prefill_attn_upstream_bf16,
    )
    var draft_cap = config.model.gpu_budget_bytes - model.rt.total_reserved()
    var speculator = DeviceDflashSpeculator.open_device(
        config.spec.draft_path,
        model.cpu,
        draft_capacity,
        draft_cap,
        config.prefill.wmma,
    )
    var layers = speculator.config().target_layers.copy()
    var session = GpuSpecSession[DeviceDflashSpeculator].from_engine_config(
        model^,
        speculator^,
        layers,
        config,
        sampler_cfg.temperature,
        sampler_cfg.top_p,
        sampler_cfg.seed,
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "gpu_spec_dflash",
        Int((t_load - t0) // 1_000_000),
        m_layers,
        m_hidden,
        m_vocab,
        plan_attrs^,
    )
    tel.flush()

    var t_gen0 = perf_counter_ns()
    session.begin(prompt)
    var t_begin = perf_counter_ns()
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    var begin_ms = (t_begin - t_gen0) // 1_000_000
    _report_results(
        tok,
        out,
        generate_ms,
        tel,
        "gpu_spec_dflash",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )
    print("SPEC_ROUNDS", String(session.stats.rounds))
    print("SPEC_PROPOSED", String(session.stats.proposed))
    print("SPEC_ACCEPTED", String(session.stats.accepted))
    print(
        "SPEC_ACCEPTANCE_RATE", String(session.stats.acceptance_rate())
    )
    tel.spec_verdict(
        "gpu_spec_dflash",
        session.stats.rounds,
        session.stats.proposed,
        session.stats.accepted,
        Float64(session.stats.acceptance_rate()),
    )
    tel.flush()
    _report_prefill(begin_ms, generate_ms)


def _run_gpu(
    path: String,
    context_len: Int,
    budget_bytes: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_span: Int,
    tok: Tokenizer,
    prompt: List[Int],
    prefill_gemm_min_batch: Int,
    gemm_tiled_min_batch: Int,
    prefill_batch_min_tokens: Int,
    gemv_wave32: Bool,
    fuse_gate_up: Bool,
    fuse_qkv: Bool,
    fuse_qkv_mixed_v: Bool,
    gemv_vdr: Bool,
    prefill_wmma: Bool,
    load_plan_on: Bool,
    prefix_pool_bytes: Int,
    load_plan_min_context_len: Int,
    prefill_wmma_wide: Bool,
    prefill_dequant_f16: Bool,
    prefill_dequant_f16_big: Bool,
    prefill_dequant_f16_fast: Bool,
    prefill_dequant_f16_dbuf: Bool,
    prefill_attn_gqa: Bool,
    prefill_resident: Bool,
    prefill_kv_append_batch: Bool,
    prefill_dequant_f16_arena: Bool,
    verify_resident: Bool,
    gemv_q5k_hoist: Bool,
    prefill_attn_gqa_splitdot: Bool,
    dequant_iq_grid: Bool,
    iq_tables_dir: String,
    sampler_cfg: SamplerConfig,
    mut tel: Telemetry,
    cache_dtype: String,
    prefill_attn_upstream_bf16: Bool,
) raises:
    """The Wave C GPU path: same run, same prints, driven by
    GpuGlimmerModel. Prefill is measured on a second fresh GPU
    model stepping the same prompt ids (forward_rows), the
    identical construction to the CPU path below, phased so
    only one device model is resident at a time. The Wave D
    attention knobs arrive from run()'s EngineConfig."""
    var phase = _gpu_generate_phase(
        path,
        context_len,
        budget_bytes,
        attn_tile,
        attn_max_splits,
        attn_span,
        prompt,
        prefill_gemm_min_batch,
        gemm_tiled_min_batch,
        prefill_batch_min_tokens,
        gemv_wave32,
        fuse_gate_up,
        fuse_qkv,
        fuse_qkv_mixed_v,
        gemv_vdr,
        prefill_wmma,
        load_plan_on,
        prefix_pool_bytes,
        load_plan_min_context_len,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_resident,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        verify_resident,
        gemv_q5k_hoist,
        prefill_attn_gqa_splitdot,
        dequant_iq_grid,
        iq_tables_dir,
        sampler_cfg,
        cache_dtype,
        prefill_attn_upstream_bf16,
    )
    var out = phase[0].copy()
    print("LOAD_MS", String(phase[1]))
    # The plain GPU arm's load span carries route and time
    # only: the load plan's figures live inside the phased
    # constructions on this arm (the spec arms, whose plan
    # is in scope, carry them in full).
    tel.model_load("gpu", phase[1], -1, -1, -1, List[Attr]())
    tel.flush()
    _report_results(
        tok,
        out,
        phase[2],
        tel,
        "gpu",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )

    var prefill_ms = _gpu_prefill_phase(
        path,
        context_len,
        budget_bytes,
        attn_tile,
        attn_max_splits,
        attn_span,
        prompt,
        prefill_gemm_min_batch,
        gemm_tiled_min_batch,
        prefill_batch_min_tokens,
        gemv_wave32,
        fuse_gate_up,
        fuse_qkv,
        fuse_qkv_mixed_v,
        gemv_vdr,
        prefill_wmma,
        load_plan_on,
        prefix_pool_bytes,
        load_plan_min_context_len,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_resident,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        verify_resident,
        gemv_q5k_hoist,
        prefill_attn_gqa_splitdot,
        cache_dtype,
        dequant_iq_grid,
        iq_tables_dir,
        prefill_attn_upstream_bf16,
    )
    _report_prefill(prefill_ms, phase[2])


def run() raises:
    print("RUNNER", ENGINE_NAME, ENGINE_VERSION)
    # The load steps run separately (the same three steps
    # EngineConfig.load() performs, in the same order) so
    # the runner holds the env view: the telemetry start
    # span reports every knob's source from it.
    var view = load_env_view()
    var config = EngineConfig.load_from(view)
    _ = emit_effective(config, view)
    var path = config.model.model_path
    print("MODEL_PATH", path)
    # The OTEL lane: the telemetry sink is built once, at
    # process start, from the config the load just
    # produced. Disabled (the default) it holds nothing
    # and every call below is a no-op.
    var tel = Telemetry(
        config.telemetry.endpoint,
        ENGINE_NAME,
        ENGINE_VERSION,
        config.build_sha,
    )
    if tel.enabled:
        var from_default = 0
        var from_file = 0
        var from_env = 0
        var specs = knob_specs()
        for i in range(len(specs)):
            var src = view.source(specs[i].env_name)
            if src == "env":
                from_env += 1
            elif src == "file":
                from_file += 1
            else:
                from_default += 1
        tel.engine_start(
            fnv1a64_hex(path),
            config.model.context_len,
            len(specs),
            from_default,
            from_file,
            from_env,
            view.source("MOJO_ENGINE_OTEL_ENDPOINT"),
            config.settings_file,
        )
        tel.flush()

    var data = load_tokenizer_data(path)
    var tok = Tokenizer.build(data^)
    print(
        "TOKENIZER family="
        + tok.family_name()
        + " vocab="
        + String(tok.vocab_size())
        + " bos="
        + String(tok.bos_id())
        + " eos="
        + String(tok.eos_id())
    )

    var prompt = List[Int]()
    prompt.append(tok.bos_id())
    var body = tok.encode(PROMPT_TEXT)
    for i in range(len(body)):
        prompt.append(body[i])
    print("PROMPT_TEXT", PROMPT_TEXT)
    print("PROMPT_IDS", _ids_string(prompt))

    var use_gpu = _use_gpu()
    print("MODEL_PATH_KIND", "gpu" if use_gpu else "cpu")
    # Wave H3: the effective kernel-variant flags. With
    # tuned dispatch off this is the config's own flag set
    # untouched; with it on, the dispatch table has spoken
    # (and logged) before any model is built.
    var eff = dispatched_flags(config)
    tel.dispatch_resolution(eff)
    tel.flush()
    # Wave S1: one SamplerConfig per run from the engine
    # config knobs (construction re-validates by name; the
    # config layer already refused the same values at load).
    # Built before the spec branches because both spec arms
    # consume it; the SAMPLER_MODE prints keep their Wave
    # S1 position below, so the CPU lookup arm's output is
    # byte-identical to the L1 wave's.
    var sampler_cfg = SamplerConfig(
        config.sampler.temperature,
        config.sampler.top_k,
        config.sampler.top_p,
        config.sampler.seed,
        config.sampler.min_p,
    )
    if config.lookup.enabled:
        # Wave L1 + L1-GPU: the lookup arms, chosen by the
        # pure lookup_spec_route. The CPU arm is L1's greedy
        # session, unchanged. The GPU arm drives the device
        # session with the host lookup source; it composes
        # with sampling through the session's
        # from_engine_config seam exactly as the DFlash
        # device arm does, under the same top_k refusal, and
        # prints the sampler lines the DFlash arms print.
        # Both draft flags together never reach here:
        # load() refuses them as mutually exclusive.
        var route = lookup_spec_route(config.lookup.enabled, use_gpu)
        if route == "gpu_lookup":
            if sampler_cfg.top_k > 0 and not sampler_cfg.is_greedy():
                raise Error(
                    "spec_sampler_top_k_unsupported: the speculative"
                    " distribution has no top-k stage; SAMPLE_TOP_K "
                    + String(sampler_cfg.top_k)
                    + " at temperature "
                    + String(sampler_cfg.temperature)
                    + " cannot be honored on the spec path (top_k"
                    " with temperature 0 is inert and stays legal)"
                )
            if sampler_cfg.is_greedy():
                print("SAMPLER_MODE", "greedy")
            else:
                print("SAMPLER_MODE", "sampled")
                print(
                    "SAMPLER_TEMPERATURE", String(sampler_cfg.temperature)
                )
                print("SAMPLER_TOP_K", String(sampler_cfg.top_k))
                print("SAMPLER_TOP_P", String(sampler_cfg.top_p))
                print("SAMPLER_SEED", String(sampler_cfg.seed))
            _run_gpu_lookup(config, path, tok, prompt, sampler_cfg, tel)
        else:
            _run_lookup(config, path, tok, prompt, tel)
        return
    if sampler_cfg.is_greedy():
        print("SAMPLER_MODE", "greedy")
    else:
        print("SAMPLER_MODE", "sampled")
        print("SAMPLER_TEMPERATURE", String(sampler_cfg.temperature))
        print("SAMPLER_TOP_K", String(sampler_cfg.top_k))
        print("SAMPLER_TOP_P", String(sampler_cfg.top_p))
        print("SAMPLER_SEED", String(sampler_cfg.seed))
    if config.spec.dflash:
        if sampler_cfg.top_k > 0 and not sampler_cfg.is_greedy():
            raise Error(
                "spec_sampler_top_k_unsupported: the speculative"
                " distribution has no top-k stage; SAMPLE_TOP_K "
                + String(sampler_cfg.top_k)
                + " at temperature "
                + String(sampler_cfg.temperature)
                + " cannot be honored on the spec path (top_k"
                " with temperature 0 is inert and stays legal)"
            )
        var route = gpu_spec_route(config.spec.dflash, use_gpu)
        if route == "gpu_spec":
            _run_gpu_spec(config, path, tok, prompt, sampler_cfg, tel)
        else:
            _run_spec(config, path, tok, prompt, sampler_cfg, tel)
        return
    if use_gpu:
        _run_gpu(
            path,
            config.model.context_len,
            config.model.gpu_budget_bytes,
            config.attention.tile_positions,
            config.attention.max_splits,
            config.attention.split_span_positions,
            tok,
            prompt,
            config.prefill.gemm_min_batch,
            config.prefill.gemm_tiled_min_batch,
            config.prefill.batch_min_tokens,
            eff.gemv_wave32,
            eff.fuse_gate_up,
            eff.fuse_qkv,
            eff.fuse_qkv_mixed_v,
            eff.gemv_vdr,
            eff.prefill_wmma,
            config.load_plan.enabled,
            config.load_plan.prefix_pool_bytes,
            config.load_plan.min_context_len,
            eff.prefill_wmma_wide,
            eff.prefill_dequant_f16,
            eff.prefill_dequant_f16_big,
        eff.prefill_dequant_f16_fast,
        eff.prefill_dequant_f16_dbuf,
        eff.prefill_attn_gqa,
        eff.prefill_resident,
        eff.prefill_kv_append_batch,
        eff.prefill_dequant_f16_arena,
        eff.verify_resident,
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
            config.kernels.dequant_iq_grid,
            config.kernels.iq_tables_dir,
            sampler_cfg,
            tel,
            eff.cache_dtype,
            eff.prefill_attn_upstream_bf16,
        )
        return

    var t0 = perf_counter_ns()
    var model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "cpu",
        Int((t_load - t0) // 1_000_000),
        model.cfg.layers,
        model.cfg.hidden,
        model.cfg.vocab,
        List[Attr](),
    )
    tel.flush()

    var adapter = GlimmerForwardAdapter(model^)
    var t_gen0 = perf_counter_ns()
    var out: List[Int]
    if sampler_cfg.is_greedy():
        out = generate(adapter, prompt.copy(), MAX_TOKENS, EOS_ID)
    else:
        out = generate_sampled(
            adapter, prompt.copy(), MAX_TOKENS, EOS_ID, sampler_cfg
        )
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    _report_results(
        tok,
        out,
        generate_ms,
        tel,
        "cpu",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )

    # Prefill timing on a second fresh model (see header).
    var fresh = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    var prefill_ms = (t_pf1 - t_pf0) // 1_000_000
    _report_prefill(prefill_ms, generate_ms)


def main():
    try:
        run()
    except e:
        # A refusal that escaped run() (config load, model
        # open, a named arm refusal) still reaches the
        # collector: the one-shot path reads the endpoint
        # from the raw environment, since the config that
        # would name it is the thing that refused.
        report_refusal_oneshot(
            getenv("MOJO_ENGINE_OTEL_ENDPOINT"),
            ENGINE_NAME,
            ENGINE_VERSION,
            String(e),
            "generate_main",
        )
        print("REFUSAL", e)
        exit(2)
