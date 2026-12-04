# runner/generate/gpu_spec.mojo - the device speculative
# arm: GpuSpecSession over DeviceDflashSpeculator
# (Wave GPU-SPEC).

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
from gpu.context import GPU_SCRATCH_ENVELOPE_BYTES
from gpu.load_plan import emit_plan, plan_for_gpu_model, plan_load
from gpu.weights import weights_total_bytes
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter, GlimmerModel
from spec.dflash_model import DflashModel
from sampler.sampler import SamplerConfig
from spec.gpu_dflash_cache import dflash_device_cache_bytes
from spec.gpu_dflash_speculator import (
    DeviceDflashSpeculator,
    dflash_device_total_bytes,
)
from spec.gpu_session import GpuSpecSession, gpu_spec_route, lookup_spec_route
from tokenizer.tokenizer import Tokenizer
from runner.generate.helpers import EOS_ID, MAX_TOKENS
from runner.generate.report import _report_prefill, _report_results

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
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir,
        config.model.rope_angle_source,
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
        eff.gemv_q6k_r2,
        attn_reduce_tree=config.attention.attn_reduce == "tree",
        fuse_addnorm=config.kernels.decode_fuse_addnorm,
        attn_ring_direct=config.attention.attn_ring_direct,
        prefill_dequant_f16_cache=config.prefill.dequant_f16_cache,
        attn_widen=config.attention.attn_widen == "fused",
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
    _report_prefill(begin_ms, generate_ms, len(out) - 1)
