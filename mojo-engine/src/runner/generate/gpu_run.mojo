# runner/generate/gpu_run.mojo - the plain GPU arm:
# the phased generate + prefill constructions driven
# end to end (Wave C).

from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from diag import log_debug
from speedmon import emit_summary_span, summary_line
from telemetry import (
    Attr,
    Telemetry,
)
from model.gpu_model import GpuGlimmerModel
from sampler.sampler import SamplerConfig
from tokenizer.tokenizer import Tokenizer
from runner.generate.gpu_phases import _gpu_generate_phase, _gpu_prefill_phase
from runner.generate.report import _report_prefill, _report_results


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
    gemv_q6k_r2: Bool,
    speedmon_enabled: Bool,
    speedmon_slice_ms: Int,
    speedmon_ring_slices: Int,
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
        gemv_q6k_r2,
        speedmon_enabled,
        speedmon_slice_ms,
        speedmon_ring_slices,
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
    if speedmon_enabled:
        # The speed monitor's summary for the generate
        # phase (the monitor died with the phase; its
        # figures rode back in the tuple): the diag line
        # and the speedmon.summary span, the same figures
        # the CPU arm emits.
        _ = log_debug("speedmon", summary_line(phase[3].copy()))
        emit_summary_span(phase[3].copy(), tel)
        tel.flush()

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
        dequant_iq_grid,
        iq_tables_dir,
        cache_dtype,
        prefill_attn_upstream_bf16,
        gemv_q6k_r2,
    )
    _report_prefill(prefill_ms, phase[2], len(out) - 1)
