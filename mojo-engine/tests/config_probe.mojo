# config_probe.mojo - process-level config check for the runner.
#
# Not a `mojo test` file: tests/run_tests.sh runs this program
# with chosen env vars and asserts on its output and exit code.
# It prints the loaded config, or the named REFUSAL and exit 2
# when the config is bad, exactly as src/main.mojo behaves.

from std.sys import exit

from config import EngineConfig, knob_specs, knob_value


def main():
    try:
        var cfg = EngineConfig.load()
        print("model_path", cfg.model.model_path)
        print("context_len", cfg.model.context_len)
        print("gpu_budget_bytes", cfg.model.gpu_budget_bytes)
        print("attn_tile_positions", cfg.attention.tile_positions)
        print("attn_max_splits", cfg.attention.max_splits)
        print("attn_split_span_positions", cfg.attention.split_span_positions)
        # Wave E Lane E3: Glimmer op defaults folded from src/ops/.
        print("rms_eps", cfg.model.rms_eps)
        print("rope_base", cfg.model.rope_base)
        print("logit_scale", cfg.model.logit_scale)
        print("logit_softcap", cfg.model.logit_softcap)
        print("head_dim", cfg.model.head_dim)
        print("hidden", cfg.model.hidden)
        print("vocab", cfg.model.vocab)
        # Wave F1-B experiment flags (off by default).
        print("gemv_wave32", cfg.kernels.gemv_wave32)
        print("fuse_qkv", cfg.kernels.fuse_qkv)
        print("fuse_gate_up", cfg.kernels.fuse_gate_up)
        # Tuning wave C1 flag (off by default).
        print("fuse_qkv_mixed_v", cfg.kernels.fuse_qkv_mixed_v)
        # Tuning wave C2 flag (off by default).
        print("gemv_vdr", cfg.kernels.gemv_vdr)
        # Wave F2 experiment flag (off by default).
        print("prefill_wmma", cfg.prefill.wmma)
        # Wave PL-SPEC knobs (off / inert by default).
        print("spec_dflash", cfg.spec.dflash)
        print("spec_draft_path", cfg.spec.draft_path)
        print("spec_depth", cfg.spec.depth)
        print("spec_burst_min", cfg.spec.burst_min)
        print("spec_burst_max", cfg.spec.burst_max)
        print("spec_verify_min_t", cfg.spec.verify_min_t)
        print("spec_verify_max_t", cfg.spec.verify_max_t)
        # Wave H2: load-plan knobs (off / inert by default).
        print("load_plan", cfg.load_plan.enabled)
        print("prefix_pool_bytes", cfg.load_plan.prefix_pool_bytes)
        print("load_plan_min_context_len", cfg.load_plan.min_context_len)
        print(
            "load_plan_min_draft_cache_positions",
            cfg.load_plan.min_draft_cache_positions,
        )
        # Wave H5 knobs (off / inert by default).
        print("prefix_cache", cfg.prefix.enabled)
        print("prefix_block_tokens", cfg.prefix.block_tokens)
        print("prefix_max_blocks", cfg.prefix.max_blocks)
        print("prefix_tool_cache_max", cfg.prefix.tool_cache_max)
        # Wave L1 knobs (off / inert by default).
        print("spec_lookup", cfg.lookup.enabled)
        print("spec_lookup_max_match", cfg.lookup.max_match)
        print("spec_lookup_min_match", cfg.lookup.min_match)
        print("spec_lookup_max_proposals", cfg.lookup.max_proposals)
        print("spec_lookup_window", cfg.lookup.window)
        print("spec_lookup_history", cfg.lookup.history)
        # Wave W1 experiment flag (off by default).
        print("prefill_wmma_wide", cfg.prefill.wmma_wide)
        # Dispatch-default wave: was the wide flag set at all.
        print("prefill_wmma_wide_set", cfg.prefill.wmma_wide_set)
        # Wave S1 sampler knobs (the greedy point by default).
        print("sample_temperature", cfg.sampler.temperature)
        print("sample_top_k", cfg.sampler.top_k)
        print("sample_top_p", cfg.sampler.top_p)
        print("sample_seed", cfg.sampler.seed)
        print("sample_min_p", cfg.sampler.min_p)
        # Wave H3 knobs (off / seeded by default).
        print("tuned_dispatch", cfg.dispatch.tuned_dispatch)
        print("dispatch_arch", cfg.dispatch.arch)
        # OTEL lane knob (empty by default: exporter off).
        print("otel_endpoint", cfg.telemetry.endpoint)
        # Kv lane knobs (cycle-3 critic fix G011: the
        # eight knobs routed through config/kv.mojo).
        print("kv_append_diag", cfg.kv.append_diag)
        print("kv_append_diag_every", cfg.kv.append_diag_every)
        print("kv_gather_sync", cfg.kv.gather_sync)
        print("kv_global_growth", cfg.kv.global_growth)
        print("kv_read_seam", cfg.kv.read_seam)
        print("rope_span_pool", cfg.kv.rope_span_pool)
        print("prefix_row_move", cfg.kv.prefix_row_move)
        print("gguf_read_bulk", cfg.kv.gguf_read_bulk)
        # Speedmon lane knobs (off / inert by default).
        print("speed_monitor", cfg.speedmon.enabled)
        print("speedmon_slice_ms", cfg.speedmon.slice_ms)
        print("speedmon_ring_slices", cfg.speedmon.ring_slices)
        # Reason ledger knobs (off by default: ledger off).
        print("reason_ledger", cfg.reasons.enabled)
        print("reason_ledger_max_entries", cfg.reasons.max_entries)
        # Pathways Stage 1 knobs (the reference
        # combination by default).
        print("path_preset", cfg.paths.preset)
        print("cache_dtype", cfg.paths.cache_dtype)
        print("cache_layout", cfg.paths.cache_layout)
        print("matmul_operand", cfg.paths.matmul_operand)
        print("activation_dtype", cfg.paths.activation_dtype)
        # Tokenizer knob (cycle-2 G118; probe coverage
        # added in cycle-3 fix G312).
        print("tokenizer_merge", cfg.tokenizer.merge)
        # Cycle-3 fix G312: every registered knob printed
        # with its value through the registry's own
        # spelling (knob_value), and the count printed
        # beside it; the settings probe greps knob_count
        # against the registry's proven count (125, held
        # by test_config_settings), so a knob added to a
        # module but never registered cannot slip past
        # the process-level probes.
        var specs = knob_specs()
        for i in range(len(specs)):
            print(
                "knob",
                specs[i].env_name,
                knob_value(cfg, specs[i].env_name),
            )
        print("knob_count", len(specs))
    except e:
        print("REFUSAL", e)
        exit(2)
