# runner/serve/generate_timed.mojo - the timed
# generation loops (host seam and device-resident
# seam) and the model build that runs them: fresh
# per request under the standing lifetime, or the
# startup-built resident model under
# MOJO_ENGINE_SERVE_MODEL_LIFETIME=resident
# (cycle-2 fix G006).

from std.time import perf_counter_ns
from dispatch.table import dispatched_flags
from generate.generate import ForwardModel, ResidentForwardModel
from generate.sampler import greedy_argmax
from gpu.load_plan import emit_plan, plan_for_gpu_model
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter, GlimmerModel
from serve.history import (
    MIB_BYTES,
)
from runner.serve.state import GenOutcome, ServeState

def _generate_timed[
    M: ForwardModel
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    reserved_mib: Int,
    kv_mib: Int,
) raises -> GenOutcome:
    """generate()'s exact loop with the prefill/decode split
    timed: identical picks (trait prefill, logits, greedy
    argmax, EOS excluded, never fed back) - the split exists
    because the run record needs prefill_ms and decode_tok_s
    separately, which generate() does not surface."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    var n = len(prompt_ids)
    var t0 = perf_counter_ns()
    var hidden = model.prefill(prompt_ids)
    var t1 = perf_counter_ns()
    var out = List[Int]()
    var steps = 0
    while True:
        var row = model.logits(hidden)
        var next_id = greedy_argmax(row)
        if next_id == eos_id:
            break
        out.append(next_id)
        if len(out) >= max_tokens:
            break
        steps += 1
        hidden = model.step(next_id, n + len(out) - 1)
    var t2 = perf_counter_ns()
    return GenOutcome(
        out^,
        Int((t1 - t0) // 1_000_000),
        Int((t2 - t1) // 1_000_000),
        Int(t1 - t0),
        Int(t2 - t1),
        steps,
        reserved_mib,
        kv_mib,
    )


def _generate_timed_device[
    M: ResidentForwardModel
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    reserved_mib: Int,
    kv_mib: Int,
) raises -> GenOutcome:
    """_generate_timed's loop on the resident seam (Wave F,
    Lane F1-A item 1): identical picks, timing split, and
    step accounting, with decode steps running resident
    (step_device / logits_device) instead of crossing to the
    host at every layer boundary and again into the head."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    var n = len(prompt_ids)
    var t0 = perf_counter_ns()
    var hidden = model.prefill(prompt_ids)
    var t1 = perf_counter_ns()
    var out = List[Int]()
    var steps = 0
    var hidden_dev = model.hidden_device(hidden)
    while True:
        var row = model.logits_device(hidden_dev^)
        var next_id = greedy_argmax(row)
        if next_id == eos_id:
            break
        out.append(next_id)
        if len(out) >= max_tokens:
            break
        steps += 1
        hidden_dev = model.step_device(next_id, n + len(out) - 1)
    var t2 = perf_counter_ns()
    return GenOutcome(
        out^,
        Int((t1 - t0) // 1_000_000),
        Int((t2 - t1) // 1_000_000),
        Int(t1 - t0),
        Int(t2 - t1),
        steps,
        reserved_mib,
        kv_mib,
    )


def _build_gpu_model(st: ServeState) raises -> GpuGlimmerModel:
    """The GPU model build, shared by the fresh-per-request
    path and the resident build (cycle-2 fix G006): one
    build site, so both lifetimes construct the model
    identically."""
    ref cfg = st.config
    if True:
        # The 9-arg constructor with every knob from config,
        # exactly as the proven runner builds it (open_attn
        # would pin the GEMM batch knobs at their defaults and
        # silently drop the MOJO_ENGINE_PREFILL_* overrides).
        var eff = dispatched_flags(cfg)
        # Wave H2: with the load plan on, the fresh build is
        # priced before allocation and built at the plan's
        # effective context (the requested one whenever the
        # plan fits without yielding). Serve rebuilds per
        # request, so the plan is also the per-request ledger
        # check: an over-budget request refuses by name here
        # instead of failing inside an allocation.
        var cpu_model = GlimmerModel.open_configured(
                cfg.model.model_path,
                cfg.kernels.dequant_iq_grid,
                cfg.kernels.iq_tables_dir,
                cfg.model.rope_angle_source,
            )
        var context_len = cfg.model.context_len
        if cfg.load_plan.enabled:
            var plan = plan_for_gpu_model(
                cpu_model,
                cfg.model.context_len,
                cfg.load_plan.min_context_len,
                cfg.load_plan.prefix_pool_bytes,
                0,
                0,
                0,
                0,
                cfg.model.gpu_budget_bytes,
                eff.cache_dtype,
            )
            _ = emit_plan(plan)
            context_len = plan.context_len
        # The constructor's flag tail is bound by keyword
        # from cache_dtype on: the positional tail broke
        # once in the cycle-2 fix round (an inserted
        # parameter shifted gemv_q6k_r2 into the
        # upstream_scratch_pooled slot), so the tail
        # values are named, never counted.
        var model = GpuGlimmerModel(
            cpu_model^,
            context_len,
            cfg.model.gpu_budget_bytes,
            cfg.attention.tile_positions,
            cfg.attention.max_splits,
            cfg.attention.split_span_positions,
            cfg.prefill.gemm_min_batch,
            cfg.prefill.gemm_tiled_min_batch,
            cfg.prefill.batch_min_tokens,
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
        upstream_scratch_pooled=cfg.attention.upstream_scratch == "pooled",
        gemv_q6k_r2=eff.gemv_q6k_r2,
        verify_rope_scalar_pos=cfg.spec.verify_rope_scalar_pos,
        fuse_qkv_vdr=eff.fuse_qkv_vdr,
        gemm_blockdecode=eff.gemm_blockdecode,
        prefill_wmma_hdrcache=eff.prefill_wmma_hdrcache,
        attn_reduce_tree=cfg.attention.attn_reduce == "tree",
        fuse_addnorm=cfg.kernels.decode_fuse_addnorm,
        attn_ring_direct=cfg.attention.attn_ring_direct,
        prefill_dequant_f16_cache=cfg.prefill.dequant_f16_cache,
        attn_widen=cfg.attention.attn_widen == "fused",
        )
        return model^
    raise Error("serve_internal: gpu build fell through")


def _build_cpu_adapter(st: ServeState) raises -> GlimmerForwardAdapter:
    """The CPU adapter build, shared by both lifetimes."""
    ref cfg = st.config
    var cpu = GlimmerModel.open_configured(
        cfg.model.model_path,
        cfg.kernels.dequant_iq_grid,
        cfg.kernels.iq_tables_dir,
        cfg.model.rope_angle_source,
    )
    return GlimmerForwardAdapter(cpu^)


def ensure_resident_model(mut st: ServeState) raises:
    """Build the served model ONCE into ServeState (cycle-2
    fix G006, knob MOJO_ENGINE_SERVE_MODEL_LIFETIME=
    resident). Called from serve_main's run() beside the
    one-time Telemetry construction. A second build while
    resident refuses by name."""
    if st.res_built:
        raise Error(
            "serve_model_already_resident: the resident model"
            " was already built for this serve process"
        )
    if st.gpu:
        st.res_gpu = _build_gpu_model(st)
    else:
        st.res_cpu = _build_cpu_adapter(st)
    st.res_built = True
    st.note(
        "serve.model",
        "model_resident_built backend="
        + String("gpu" if st.gpu else "cpu"),
    )


def _run_generation(
    mut st: ServeState, prompt_ids: List[Int], max_tokens: Int
) raises -> GenOutcome:
    """Run the timed generation. Under the standing lifetime
    (fresh_per_request) the model is built FRESH for this
    request and dies with the call; under resident (G006)
    the request borrows the model built once at startup."""
    if st.config.serve.model_lifetime == "resident":
        if not st.res_built:
            ensure_resident_model(st)
        if st.gpu:
            var reserved = st.res_gpu.value().rt.total_reserved()
            var kv_mib = st.res_gpu.value().kv_total_bytes() // MIB_BYTES
            return _generate_timed_device(
                st.res_gpu.value(),
                prompt_ids,
                max_tokens,
                st.tok.eos_id(),
                reserved // MIB_BYTES,
                kv_mib,
            )
        return _generate_timed(
            st.res_cpu.value(),
            prompt_ids,
            max_tokens,
            st.tok.eos_id(),
            0,
            0,
        )
    if st.gpu:
        var model = _build_gpu_model(st)
        var reserved = model.rt.total_reserved()
        var kv_mib = model.kv_total_bytes() // MIB_BYTES
        return _generate_timed_device(
            model,
            prompt_ids,
            max_tokens,
            st.tok.eos_id(),
            reserved // MIB_BYTES,
            kv_mib,
        )
    var adapter = _build_cpu_adapter(st)
    return _generate_timed(
        adapter, prompt_ids, max_tokens, st.tok.eos_id(), 0, 0
    )
