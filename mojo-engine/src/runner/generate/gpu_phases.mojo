# runner/generate/gpu_phases.mojo - the two phased GPU
# constructions (generate phase, prefill phase) that
# keep only one device model resident at a time.

from std.time import perf_counter_ns
from generate.generate import (
    generate,
    generate_device,
    generate_device_sampled,
    generate_sampled,
)
from speedmon import DeviceSource, SpeedMonitor, SpeedSummary
from speedmon.wiring_device import (
    generate_device_monitored,
    generate_device_sampled_monitored,
)
from gpu.load_plan import emit_plan, plan_for_gpu_model, plan_load
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter, GlimmerModel
from sampler.sampler import SamplerConfig
from runner.generate.helpers import EOS_ID, MAX_TOKENS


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
    gemv_q6k_r2: Bool,
    speedmon_enabled: Bool,
    speedmon_slice_ms: Int,
    speedmon_ring_slices: Int,
) raises -> Tuple[List[Int], Int, Int, SpeedSummary]:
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
        gemv_q6k_r2,
    )
    var t_load = perf_counter_ns()
    var load_ms = Int((t_load - t0) // 1_000_000)
    var t_gen0 = perf_counter_ns()
    var out: List[Int]
    # The speed monitor's summary rides back as the fourth
    # element (an empty summary when the switch is off):
    # the monitor itself dies with the phase, like the
    # model, and the caller holds the figures.
    var summary = SpeedSummary()
    if speedmon_enabled:
        var monitor = SpeedMonitor[DeviceSource](
            True,
            speedmon_slice_ms,
            speedmon_ring_slices,
            DeviceSource(),
        )
        if sampler_cfg.is_greedy():
            out = generate_device_monitored(
                model, prompt.copy(), MAX_TOKENS, EOS_ID, monitor
            )
        else:
            out = generate_device_sampled_monitored(
                model,
                prompt.copy(),
                MAX_TOKENS,
                EOS_ID,
                sampler_cfg,
                monitor,
            )
        summary = monitor.summary()
    elif sampler_cfg.is_greedy():
        out = generate_device(model, prompt.copy(), MAX_TOKENS, EOS_ID)
    else:
        out = generate_device_sampled(
            model, prompt.copy(), MAX_TOKENS, EOS_ID, sampler_cfg
        )
    var t_gen1 = perf_counter_ns()
    var generate_ms = Int((t_gen1 - t_gen0) // 1_000_000)
    return (out^, load_ms, generate_ms, summary^)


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
    dequant_iq_grid: Bool,
    iq_tables_dir: String,
    cache_dtype: String,
    prefill_attn_upstream_bf16: Bool,
    gemv_q6k_r2: Bool,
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
        gemv_q6k_r2,
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    return Int((t_pf1 - t_pf0) // 1_000_000)
