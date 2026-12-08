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
#   DECODE_TOK_S  approximate: the run's actual decode
#                 steps (tokens out minus the prefill
#                 token) over (GENERATE_MS - PREFILL_MS);
#                 the spread of logits evaluations across
#                 that window makes this a first-light
#                 figure, not a benchmark.
#
# Usage (from the mojo-engine/ directory):
#   mojo run -I src src/runner/generate_main.mojo
# Model path comes from EngineConfig (MOJO_ENGINE_MODEL_PATH
# over the compiled default), as everywhere else in the
# engine. Exit 0 on a completed run (the GOLDEN line carries
# the verdict), exit 2 with a REFUSAL line on any refusal.
#
# Wave C (Lane C3): when the environment variable
# MOJO_ENGINE_GPU is set to "1" (the strict flag parser,
# config.model.parse_gpu; any other non-empty spelling
# refuses by name at load, cycle-3 critic fix G015), the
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
#
# SPEEDMON (2026-12-04): MOJO_ENGINE_SPEED_MONITOR=1
# routes the plain arms (CPU here, GPU in gpu_run /
# gpu_phases) through src/speedmon/'s monitored generate
# twins, which feed the effective speed monitor per
# decode token; the run's summary rides the diag seam
# and a speedmon.summary telemetry span. The spec and
# lookup arms above are not wired (their sessions own
# their loops); the switch off runs every arm exactly
# as before.
#
# SPLIT (modularity program, 2026-12-02): this file is
# now the thin entry facade. The feature sections live
# in the runner.generate package (helpers, report,
# gpu_phases, spec_cpu, lookup_cpu, gpu_lookup,
# gpu_spec, gpu_run), moved byte-for-byte; run() and
# main() stay here because `mojo run` addresses this
# file and main() must live in it. Every printed line,
# refusal, and span is unchanged.

from std.os import getenv
from std.sys import exit
from std.time import perf_counter_ns
from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from config import emit_effective, knob_specs, load_env_view
from config import telemetry_export_endpoint
from diag import log_debug
from telemetry import (
    Attr,
    Telemetry,
    attr_int,
    attr_string,
    fnv1a64_hex,
    report_refusal_oneshot,
)
from reasons import (
    ledger_from_knobs,
    print_reason_dump,
    record_dispatch_decisions,
    report_reason_oneshot,
)
from dispatch.table import dispatched_flags
from generate.generate import (
    generate,
    generate_device,
    generate_device_sampled,
    generate_sampled,
)
from model.model import GlimmerForwardAdapter, GlimmerModel
from sampler.sampler import SamplerConfig
from speedmon import DeviceSource, SpeedMonitor
from speedmon.wiring import generate_monitored, generate_sampled_monitored
from spec.gpu_session import GpuSpecSession, gpu_spec_route, lookup_spec_route
from tokenizer.gguf_vocab import load_tokenizer_data
from tokenizer.tokenizer import Tokenizer
from runner.generate.helpers import EOS_ID, MAX_TOKENS, PROMPT_TEXT, _ids_string
from runner.generate.report import _report_prefill, _report_results
from runner.generate.spec_cpu import _run_spec
from runner.generate.lookup_cpu import _run_lookup
from runner.generate.gpu_lookup import _run_gpu_lookup
from runner.generate.gpu_spec import _run_gpu_spec
from runner.generate.gpu_run import _run_gpu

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
        telemetry_export_endpoint(config.telemetry),
        ENGINE_NAME,
        ENGINE_VERSION,
        config.build_sha,
        config.telemetry.flush_mode == "deferred",
        batch_max_spans=config.telemetry.batch_max_spans,
        post_timeout_ms=config.telemetry.post_timeout_ms,
    )
    # The reason ledger, built beside the sink from the
    # same config (MOJO_ENGINE_REASON_LEDGER, off by
    # default): disabled it holds nothing and every call
    # below is a no-op; enabled it collects the run's
    # gate decisions and refusals for the end-of-run
    # dump.
    var ledger = ledger_from_knobs(config.reasons)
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
    tok.merge_mode = config.tokenizer.merge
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
    # Cycle-1 fix L36: a GGUF with no bos_token_id gives
    # bos_id() == -1; prepending it fed token -1 into the
    # model. The BOS is prepended only when the file
    # carries one, and the omission is logged through
    # the diag seam.
    if tok.bos_id() >= 0:
        prompt.append(tok.bos_id())
    else:
        _ = log_debug(
            "runner.generate",
            "no bos_token_id in the GGUF; prompt runs without a BOS",
        )
    var body = tok.encode(PROMPT_TEXT)
    for i in range(len(body)):
        prompt.append(body[i])
    print("PROMPT_TEXT", PROMPT_TEXT)
    print("PROMPT_IDS", _ids_string(prompt))

    var use_gpu = config.model.use_gpu
    print("MODEL_PATH_KIND", "gpu" if use_gpu else "cpu")
    # Wave H3: the effective kernel-variant flags. With
    # tuned dispatch off this is the config's own flag set
    # untouched; with it on, the dispatch table has spoken
    # (and logged) before any model is built.
    var eff = dispatched_flags(config)
    tel.dispatch_resolution(eff)
    tel.flush()
    # The resolution's gate decisions (every alarm the
    # table raised) land in the reason ledger at the
    # same choke point.
    _ = record_dispatch_decisions(ledger, eff)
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
        config.sampler.distribution,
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
        # Cycle-1 fix T38: the top-k refusal gates BOTH
        # lookup arms - it previously sat inside the GPU
        # arm only, while the CPU arm silently ran greedy
        # whatever the sampler flags said.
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
        # Cycle-1 fix L84: the parallel min_p refusal -
        # the speculative distribution has no min-p stage
        # either, and silently dropping SAMPLE_MIN_P was
        # the same defect class as top_k's.
        if sampler_cfg.min_p > Float32(0.0) and not sampler_cfg.is_greedy():
            raise Error(
                "spec_sampler_min_p_unsupported: the speculative"
                " distribution has no min-p stage; SAMPLE_MIN_P "
                + String(sampler_cfg.min_p)
                + " at temperature "
                + String(sampler_cfg.temperature)
                + " cannot be honored on the spec path (min_p"
                " with temperature 0 is inert and stays legal)"
            )
        if route == "gpu_lookup":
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
            _run_lookup(config, path, tok, prompt, sampler_cfg, tel)
        print_reason_dump(ledger)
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
        # Cycle-1 fix L84: the parallel min_p refusal.
        if sampler_cfg.min_p > Float32(0.0) and not sampler_cfg.is_greedy():
            raise Error(
                "spec_sampler_min_p_unsupported: the speculative"
                " distribution has no min-p stage; SAMPLE_MIN_P "
                + String(sampler_cfg.min_p)
                + " at temperature "
                + String(sampler_cfg.temperature)
                + " cannot be honored on the spec path (min_p"
                " with temperature 0 is inert and stays legal)"
            )
        var route = gpu_spec_route(config.spec.dflash, use_gpu)
        if route == "gpu_spec":
            _run_gpu_spec(config, path, tok, prompt, sampler_cfg, tel)
        else:
            _run_spec(config, path, tok, prompt, sampler_cfg, tel)
        print_reason_dump(ledger)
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
            eff.gemv_q6k_r2,
            config.speedmon.enabled,
            config.speedmon.slice_ms,
            config.speedmon.ring_slices,
        )
        print_reason_dump(ledger)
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
    if config.speedmon.enabled:
        # The speed monitor (src/speedmon/): the monitored
        # twins feed it per decode token; the summary rides
        # the diag seam and the telemetry sink after the
        # run. With the switch off this branch is not taken
        # and the standing loops below run exactly as
        # before, no monitor constructed.
        var monitor = SpeedMonitor[DeviceSource](
            True,
            config.speedmon.slice_ms,
            config.speedmon.ring_slices,
            DeviceSource(),
        )
        if sampler_cfg.is_greedy():
            out = generate_monitored(
                adapter, prompt.copy(), MAX_TOKENS, EOS_ID, monitor
            )
        else:
            out = generate_sampled_monitored(
                adapter,
                prompt.copy(),
                MAX_TOKENS,
                EOS_ID,
                sampler_cfg,
                monitor,
            )
        _ = monitor.log_summary()
        monitor.emit_summary(tel)
        tel.flush()
    elif sampler_cfg.is_greedy():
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
    _report_prefill(prefill_ms, generate_ms, len(out) - 1)
    # Cycle-2 fix G289: process-exit drain of any deferred
    # telemetry payloads (a no-op in sync mode).
    tel.drain()
    # The run's reason record, printed as the run's tail
    # when the ledger switch is on (nothing when off).
    print_reason_dump(ledger)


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
        report_reason_oneshot(String(e), "generate_main")
        print("REFUSAL", e)
        exit(2)
