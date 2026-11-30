#!/usr/bin/env bash
# run_tests.sh - the mojo-engine test gate.
#
# Runs the toolchain's own runner (std.testing.TestSuite
# via each test file's main under `mojo run`) over tests/ in a
# clean environment, then again with the debug seam ON (the diag
# suite asserts both modes against the same code), then drives
# the config probe at process level for the env-override and
# bad-value cases. Any failure exits nonzero.
# shellcheck: NOT RUN on the authoring VM (shellcheck absent
# there, same standing note as bench/gate.sh); bash -n clean.
set -u
cd "$(dirname "$0")/.."

fail() { echo "run_tests: FAIL: $*" >&2; exit 1; }

# Wave E hygiene (Lane E3, item 2): the timing harness verdict-line
# extraction self-test (synthetic logs; pure shell, no toolchain).
bash tests/wave_c_timing_extract_test.sh >/dev/null 2>&1 \
    || fail "wave_c verdict extraction self-test"

# Wave F2 Trap 2 gate: the WMMA disassembly gate. Compiles
# the WMMA launch probe for gfx1100 and counts v_wmma_*
# opcodes in the kernel sidecars; zero fails the suite, so
# no WMMA claim can stand on scalar math under a WMMA name.
bash tests/wmma_disasm_gate.sh || fail "wmma disassembly gate"

# Wave GPU-SPEC compile gate: every new device kernel of
# the speculative port compiles for gfx1100 (sidecar per
# kernel) and the full runner chain builds, so no device
# claim stands on code that never compiled.
bash tests/gpu_spec_compile_gate.sh || fail "gpu spec compile gate"

# Mojo 1.2 has no `mojo test` subcommand; the toolchain's own
# runner is std.testing.TestSuite, discovered and run by each
# test file's main() under `mojo run`.
echo "== TestSuite files (clean env, seam off) =="
for t in tests/test_diag.mojo tests/test_config.mojo tests/test_k1_cpu.mojo tests/test_loader.mojo tests/test_loader_full.mojo tests/test_loader_corpus.mojo tests/test_loader_fuzz.mojo tests/test_q6k_cpu.mojo tests/test_q5k_cpu.mojo tests/test_f32_cpu.mojo tests/test_ops_rms_norm.mojo tests/test_ops_rope.mojo tests/test_ops_swiglu_residual.mojo tests/test_ops_softmax_logit.mojo tests/test_ops_embedding.mojo tests/test_k1_gpu_helpers.mojo tests/test_q6k_gpu_helpers.mojo tests/test_q5k_gpu_helpers.mojo tests/test_f32_gpu_helpers.mojo tests/test_gate_up_gpu_helpers.mojo tests/test_qkv_gpu_helpers.mojo tests/test_tokenizer.mojo tests/test_tokenizer_gguf.mojo tests/test_kv_cache.mojo tests/test_attention_cpu.mojo tests/test_attention_split_cpu.mojo tests/test_generate.mojo tests/test_model_layer.mojo tests/test_gpu_plumbing.mojo tests/test_gpu_layer_vm.mojo tests/test_gpu_embedding_vm.mojo tests/test_gemm_cpu.mojo tests/test_gemm_wmma_cpu.mojo tests/test_gpu_prefill_vm.mojo tests/test_wave_e_batch_vm.mojo tests/test_batch_invariance.mojo tests/test_attention_direct_cpu.mojo tests/test_serve.mojo tests/test_poison_gates.mojo tests/test_spec_sampler.mojo tests/test_verify_gemv_cpu.mojo tests/test_spec_dflash_config.mojo tests/test_spec_dflash_model.mojo tests/test_spec_session.mojo tests/test_verify_wrap.mojo tests/test_device_kv_checkpoint.mojo tests/test_verify_gemv_typed.mojo tests/test_gpu_verify_vm.mojo tests/test_gpu_dflash_vm.mojo tests/test_gpu_spec_session_vm.mojo tests/test_dequant_rows.mojo tests/test_load_plan.mojo tests/test_prefix_cache.mojo tests/test_prefix_affinity.mojo tests/test_prefix_tool_calls.mojo tests/test_dflash_block_proj.mojo tests/test_gpu_argmax_vm.mojo tests/test_spec_lookup.mojo tests/test_spec_lookup_session.mojo tests/test_gpu_lookup_session_vm.mojo tests/test_gemm_wmma_wide_cpu.mojo tests/test_sampler.mojo tests/test_dispatch.mojo tests/test_dispatch_pairing.mojo; do
    env -u MOJO_ENGINE_DEBUG -u MOJO_ENGINE_MODEL_PATH \
        -u MOJO_ENGINE_CONTEXT_LEN \
        mojo run -I src "$t" || fail "TestSuite $t (seam off)"
done

echo "== TestSuite diag (MOJO_ENGINE_DEBUG=1, seam on) =="
env MOJO_ENGINE_DEBUG=1 \
    mojo run -I src tests/test_diag.mojo || fail "TestSuite diag (seam on)"

echo "== config probe: defaults =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -q "context_len 131072" || fail "probe default ctx"
echo "$out" | grep -q "gemv_wave32 False" || fail "probe default wave32 flag"
echo "$out" | grep -q "fuse_qkv False" || fail "probe default fuse qkv flag"
echo "$out" | grep -q "fuse_gate_up False" || fail "probe default fuse gate/up flag"
echo "$out" | grep -q "fuse_qkv_mixed_v False" || fail "probe default fuse qkv mixed-v flag"
echo "$out" | grep -q "gemv_vdr False" || fail "probe default gemv vdr flag"
echo "$out" | grep -q "prefill_wmma False" || fail "probe default prefill wmma flag"
echo "$out" | grep -q "spec_dflash False" || fail "probe default spec flag"
echo "$out" | grep -q "spec_depth 4" || fail "probe default spec depth"
echo "$out" | grep -q "spec_burst_min 2" || fail "probe default spec burst min"
echo "$out" | grep -q "spec_burst_max 6" || fail "probe default spec burst max"
echo "$out" | grep -q "spec_verify_min_t 2" || fail "probe default spec verify min T"
echo "$out" | grep -q "spec_verify_max_t 8" || fail "probe default spec verify max T"
echo "$out" | grep -q "load_plan False" || fail "probe default load plan flag"
echo "$out" | grep -q "prefix_pool_bytes 0" || fail "probe default prefix pool"
echo "$out" | grep -q "load_plan_min_context_len 4096" || fail "probe default load plan min ctx"
echo "$out" | grep -q "load_plan_min_draft_cache_positions 1024" || fail "probe default load plan min draft"
echo "$out" | grep -q "prefix_cache False" || fail "probe default prefix cache flag"
echo "$out" | grep -q "prefix_block_tokens 16" || fail "probe default prefix block tokens"
echo "$out" | grep -q "prefix_max_blocks 4096" || fail "probe default prefix max blocks"
echo "$out" | grep -q "prefix_tool_cache_max 512" || fail "probe default prefix tool cache max"
echo "$out" | grep -q "spec_lookup False" || fail "probe default spec lookup flag"
echo "$out" | grep -q "spec_lookup_max_match 8" || fail "probe default spec lookup max match"
echo "$out" | grep -q "spec_lookup_min_match 2" || fail "probe default spec lookup min match"
echo "$out" | grep -q "spec_lookup_max_proposals 16" || fail "probe default spec lookup max proposals"
echo "$out" | grep -q "spec_lookup_window 65536" || fail "probe default spec lookup window"
echo "$out" | grep -q "spec_lookup_history 1048576" || fail "probe default spec lookup history"
echo "$out" | grep -q "prefill_wmma_wide False" || fail "probe default prefill wmma wide flag"
echo "$out" | grep -q "prefill_wmma_wide_set False" || fail "probe default prefill wmma wide set flag"
echo "$out" | grep -q "sample_temperature 0.0" || fail "probe default sample temperature"
echo "$out" | grep -q "sample_top_k 0" || fail "probe default sample top_k"
echo "$out" | grep -q "sample_top_p 1.0" || fail "probe default sample top_p"
echo "$out" | grep -q "sample_seed 0" || fail "probe default sample seed"
echo "$out" | grep -q "tuned_dispatch True" || fail "probe default tuned dispatch flag"
echo "$out" | grep -q "dispatch_arch gfx1100" || fail "probe default dispatch arch"

echo "== config probe: env override =="
out=$(env MOJO_ENGINE_CONTEXT_LEN=4096 MOJO_ENGINE_MODEL_PATH=/tmp/m.gguf \
    mojo run -I src tests/config_probe.mojo) || fail "probe override"
echo "$out"
echo "$out" | grep -q "context_len 4096" || fail "probe override ctx"
echo "$out" | grep -q "model_path /tmp/m.gguf" || fail "probe override path"

echo "== config probe: bad value refused by name =="
if out=$(env MOJO_ENGINE_CONTEXT_LEN=abc \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad value exited 0"
fi
echo "$out"
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad value refusal unnamed"

echo "== config probe: spec flag override and bad spec values =="
out=$(env MOJO_ENGINE_SPEC_DFLASH=1 MOJO_ENGINE_SPEC_DEPTH=3 \
    MOJO_ENGINE_SPEC_DRAFT_PATH=/tmp/draft.gguf \
    mojo run -I src tests/config_probe.mojo) || fail "probe spec override"
echo "$out"
echo "$out" | grep -q "spec_dflash True" || fail "probe spec override flag"
echo "$out" | grep -q "spec_depth 3" || fail "probe spec override depth"
echo "$out" | grep -q "spec_draft_path /tmp/draft.gguf" \
    || fail "probe spec override draft path"
if out=$(env MOJO_ENGINE_SPEC_DFLASH=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad spec flag exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad spec flag refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DFLASH" \
    || fail "probe bad spec flag refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEC_DEPTH=9 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe out-of-range spec depth exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DEPTH" \
    || fail "probe out-of-range depth refusal must name the env var"

echo "== config probe: load plan knobs =="
out=$(env MOJO_ENGINE_LOAD_PLAN=1 MOJO_ENGINE_PREFIX_POOL_BYTES=1048576 \
    mojo run -I src tests/config_probe.mojo) || fail "probe load plan override"
echo "$out"
echo "$out" | grep -q "load_plan True" || fail "probe load plan override flag"
echo "$out" | grep -q "prefix_pool_bytes 1048576" \
    || fail "probe load plan override prefix pool"
if out=$(env MOJO_ENGINE_LOAD_PLAN=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad load plan flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_LOAD_PLAN" \
    || fail "probe bad load plan flag refusal must name the env var"
if out=$(env MOJO_ENGINE_PREFIX_POOL_BYTES=-5 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative prefix pool exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_PREFIX_POOL_BYTES" \

echo "== config probe: H5 flag override and bad H5 values =="
out=$(env MOJO_ENGINE_PREFIX_CACHE=1 MOJO_ENGINE_PREFIX_BLOCK_TOKENS=8 \
    mojo run -I src tests/config_probe.mojo) || fail "probe H5 override"
echo "$out"
echo "$out" | grep -q "prefix_cache True" || fail "probe H5 override flag"
echo "$out" | grep -q "prefix_block_tokens 8" || fail "probe H5 override block tokens"
if out=$(env MOJO_ENGINE_PREFIX_CACHE=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad H5 flag exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad H5 flag refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_PREFIX_CACHE" \
    || fail "probe bad H5 flag refusal must name the env var"
if out=$(env MOJO_ENGINE_PREFIX_MAX_BLOCKS=0 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad H5 max blocks exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_PREFIX_MAX_BLOCKS" \

echo "== config probe: lookup flag override and bad lookup values =="
out=$(env MOJO_ENGINE_SPEC_LOOKUP=1 MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH=5 \
    MOJO_ENGINE_SPEC_LOOKUP_WINDOW=0 \
    mojo run -I src tests/config_probe.mojo) || fail "probe lookup override"
echo "$out"
echo "$out" | grep -q "spec_lookup True" || fail "probe lookup override flag"
echo "$out" | grep -q "spec_lookup_max_match 5" || fail "probe lookup override max match"
echo "$out" | grep -q "spec_lookup_window 0" || fail "probe lookup override window"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad lookup flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_LOOKUP" \
    || fail "probe bad lookup flag refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH=9 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe min-over-max lookup match exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH" \
    || fail "probe min-over-max refusal must name the min knob"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP=1 MOJO_ENGINE_SPEC_DFLASH=1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe both draft sources exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DFLASH" \

echo "== config probe: W1 wide-tile flag override and refusals =="
out=$(env MOJO_ENGINE_PREFILL_WMMA=1 MOJO_ENGINE_PREFILL_WMMA_WIDE=1 \
    mojo run -I src tests/config_probe.mojo) || fail "probe w1 override"
echo "$out"
echo "$out" | grep -q "prefill_wmma True" || fail "probe w1 override wmma flag"
echo "$out" | grep -q "prefill_wmma_wide True" || fail "probe w1 override wide flag"
echo "$out" | grep -q "prefill_wmma_wide_set True" || fail "probe w1 override wide set flag"
if out=$(env MOJO_ENGINE_PREFILL_WMMA_WIDE=1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe wide-without-wmma exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe wide-without-wmma refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_PREFILL_WMMA_WIDE" \
    || fail "probe wide-without-wmma refusal must name the wide env var"
if out=$(env MOJO_ENGINE_PREFILL_WMMA=1 MOJO_ENGINE_PREFILL_WMMA_WIDE=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad wide flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_PREFILL_WMMA_WIDE" \

echo "== config probe: sampler knob override and bad sampler values =="
out=$(env MOJO_ENGINE_SAMPLE_TEMPERATURE=0.7 MOJO_ENGINE_SAMPLE_TOP_K=40 \
    MOJO_ENGINE_SAMPLE_TOP_P=0.9 MOJO_ENGINE_SAMPLE_SEED=42 \
    mojo run -I src tests/config_probe.mojo) || fail "probe sampler override"
echo "$out"
echo "$out" | grep -q "sample_temperature 0.7" || fail "probe sampler override temperature"
echo "$out" | grep -q "sample_top_k 40" || fail "probe sampler override top_k"
echo "$out" | grep -q "sample_top_p 0.9" || fail "probe sampler override top_p"
echo "$out" | grep -q "sample_seed 42" || fail "probe sampler override seed"
if out=$(env MOJO_ENGINE_SAMPLE_TOP_P=1.5 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe out-of-range top_p exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad top_p refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TOP_P" \
    || fail "probe bad top_p refusal must name the env var"
if out=$(env MOJO_ENGINE_SAMPLE_TEMPERATURE=-1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative temperature exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TEMPERATURE" \
    || fail "probe negative temperature refusal must name the env var"
if out=$(env MOJO_ENGINE_SAMPLE_TOP_K=-3 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative top_k exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TOP_K" \

echo "== config probe: tuned dispatch override and bad value =="
out=$(env MOJO_ENGINE_TUNED_DISPATCH=1 MOJO_ENGINE_DISPATCH_ARCH=gfx1201 \
    mojo run -I src tests/config_probe.mojo) || fail "probe dispatch override"
echo "$out"
echo "$out" | grep -q "tuned_dispatch True" || fail "probe dispatch override flag"
echo "$out" | grep -q "dispatch_arch gfx1201" || fail "probe dispatch override arch"
out=$(env MOJO_ENGINE_TUNED_DISPATCH=0 \
    mojo run -I src tests/config_probe.mojo) || fail "probe dispatch explicit off"
echo "$out"
echo "$out" | grep -q "tuned_dispatch False" || fail "probe dispatch explicit off flag"
if out=$(env MOJO_ENGINE_TUNED_DISPATCH=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad tuned dispatch flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_TUNED_DISPATCH" \
    || fail "probe bad tuned dispatch refusal must name the env var"

echo "== engine hello =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src src/main.mojo) || fail "engine hello"
echo "$out"
echo "$out" | grep -q "mojo-engine 1.07" || fail "hello missing name/version"

echo "run_tests: PASS"
