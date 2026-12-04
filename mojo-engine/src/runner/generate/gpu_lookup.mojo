# runner/generate/gpu_lookup.mojo - the device lookup
# arm: GpuSpecSession over the host LookupDraftSource
# (Wave L1-GPU).

from std.time import perf_counter_ns
from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from telemetry import (
    Attr,
    Telemetry,
    attr_int,
    attr_string,
)
from dispatch.table import dispatched_flags
from generate.generate import (
    generate,
)
from gpu.load_plan import emit_plan, plan_for_gpu_model, plan_load
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter, GlimmerModel
from sampler.sampler import SamplerConfig
from spec.gpu_session import GpuSpecSession, gpu_spec_route, lookup_spec_route
from spec.lookup_source import LookupConfig, LookupDraftSource
from tokenizer.tokenizer import Tokenizer
from runner.generate.helpers import EOS_ID, MAX_TOKENS
from runner.generate.report import _report_prefill, _report_results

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
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir,
        config.model.rope_angle_source,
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
        eff.gemv_q6k_r2,
        attn_reduce_tree=config.attention.attn_reduce == "tree",
        fuse_addnorm=config.kernels.decode_fuse_addnorm,
        attn_ring_direct=config.attention.attn_ring_direct,
        prefill_dequant_f16_cache=config.prefill.dequant_f16_cache,
        attn_widen=config.attention.attn_widen == "fused",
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
    _report_prefill(begin_ms, generate_ms, len(out) - 1)
