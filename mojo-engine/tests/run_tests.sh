#!/usr/bin/env bash
# run_tests.sh - the mojo-engine test gate.
#
# Runs the toolchain's own runner (std.testing.TestSuite
# via each test file's main under `mojo run`) over tests/ in a
# clean environment, then again with the debug seam ON (the diag
# suite asserts both modes against the same code), then drives
# the config probe at process level for the env-override and
# bad-value cases. Any failure exits nonzero.
# ShellCheck: clean at -S warning (run in the run_tests.sh gate)
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.." || exit 1

fail() { echo "run_tests: FAIL: $*" >&2; exit 1; }

# Shell lint (cycle-2 fix G434): shellcheck over the gate's
# own shell when available (absent = WARN + skip, never a
# silent pass), and a bash -n syntax gate over the same
# files unconditionally.
if command -v shellcheck >/dev/null 2>&1; then
    shellcheck tests/run_tests.sh tests/run_loader_lane.sh tests/probes/*.sh || fail "shellcheck"
else
    echo "run_tests: WARN shellcheck absent, skipping shell lint" >&2
fi
for s in tests/run_tests.sh tests/run_loader_lane.sh tests/probes/*.sh; do bash -n "$s" || fail "bash -n $s"; done

# Wave E hygiene (Lane E3, item 2): the timing harness verdict-line
# extraction self-test (synthetic logs; pure shell, no toolchain).
bash tests/wave_c_timing_extract_test.sh >/dev/null 2>&1 \
    || fail "wave_c verdict extraction self-test"

# Wave D/E extraction self-test (synthetic logs, stub mojo;
# pure shell, no toolchain): the D/E harnesses' verdict and
# summary extraction fails by name on near-miss verdicts and
# missing timing lines.
bash tests/wave_de_timing_extract_test.sh >/dev/null 2>&1 \
    || fail "wave_d/e verdict extraction self-test"

# Test list mechanism self-test (synthetic fixtures; pure shell,
# no toolchain): proves the assembler assembles and every named
# refusal fires on its planted defect, before the list below is
# trusted to it.
bash tests/test_list_check_test.sh >/dev/null 2>&1 \
    || fail "test list mechanism self-test"

# Server-proof skip-classification self-test (synthetic stub
# mojo; pure shell, no toolchain): pins that a failed proof is
# never reclassified as a skip by an early skip string, and
# that a zero-ran run never prints PASS.
bash tests/run_server_proofs_classify_test.sh >/dev/null 2>&1 \
    || fail "server proofs classify self-test"

# Upstream refusal-names receipt (cycle-2 fix G243's check,
# wired into the gate by cycle-3 fix G164): every refusal name
# in src/sampler/upstream_gpu.mojo's header must have a raise
# site, and every raised sampler_* name must be in the header.
bash tests/upstream_refusal_names_check.sh >/dev/null 2>&1 \
    || fail "upstream refusal names check"

# FP8 golden record check (wired by cycle-3 fix G164): the
# generator's --check mode diffs its recomputed record against
# the committed tests/golden/cache_fp8_record.txt and exits
# nonzero on any drift.
python3 tests/gen_fp8_golden.py --check >/dev/null 2>&1 \
    || fail "fp8 golden record check"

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

# Shell lint gate (cycle-2 fix G189): every shell file in
# tests/ is clean at -S warning, and the gate FAILS when
# the lint tool is absent on the gate host (the G434 step
# above only warns: it covers the gate's own shell before
# anything runs; this leg is the standing lint gate for
# the whole shell tree).
if command -v shellcheck >/dev/null; then
    shellcheck -S warning tests/*.sh || fail "shellcheck gate"
else
    fail "shellcheck gate"
fi

# Mojo 1.2 has no `mojo test` subcommand; the toolchain's own
# runner is std.testing.TestSuite, discovered and run by each
# test file's main() under `mojo run`.
#
# The file list is per-module (modularity split, 2026-11-30):
# each module claims its tests in tests/lists/<module>.txt and
# tests/test_list.sh assembles them in its documented order,
# refusing by name on any gap (unclaimed, missing, duplicated),
# so a test can never silently not run.
echo "== TestSuite files (clean env, seam off) =="
test_list_out=$(bash tests/test_list.sh) || fail "test list assembly"
for t in $test_list_out; do
    # Shell gates and harnesses are claimed in the module
    # lists and printed with a shell: prefix; they run by
    # their own named legs, not as TestSuite files.
    case "$t" in shell:*) continue ;; esac
    env -u MOJO_ENGINE_DEBUG -u MOJO_ENGINE_MODEL_PATH \
        -u MOJO_ENGINE_CONTEXT_LEN \
        mojo run -I src "$t" || fail "TestSuite $t (seam off)"
done

echo "== TestSuite diag (MOJO_ENGINE_DEBUG=1, seam on) =="
env MOJO_ENGINE_DEBUG=1 \
    mojo run -I src tests/test_diag.mojo || fail "TestSuite diag (seam on)"

# Server proofs (claimed in tests/lists/server_proofs.txt):
# not TestSuite files; each runs explicitly, and on a host
# with no GPU device the runner prints SKIP no_gpu_device.
# The runner's SERVER_PROOFS machine line is captured here
# and propagated into the final headline, so a skip-only run
# is never reported as unqualified device proof. On a card
# host this gate must be run with REQUIRE_GPU_PROOFS=1 in
# the environment: a zero-ran run then fails by name instead
# of standing as a skip.
proofs_out=$(bash tests/run_server_proofs.sh) || fail "server proofs"
echo "$proofs_out"
proofs_line=$(printf '%s\n' "$proofs_out" | grep '^SERVER_PROOFS ' | tail -n 1)
[ -n "$proofs_line" ] || fail "server proofs counts line missing"

# Config probe sections (config split, 2026-11-30): one
# script per config module under tests/probes/, called in
# the order the sections ran inline before the split.
bash tests/probes/probe_config_model.sh || fail "config probe sections: model"
bash tests/probes/probe_config_kernels.sh || fail "config probe sections: kernels"
bash tests/probes/probe_config_kv.sh || fail "config probe sections: kv"
bash tests/probes/probe_config_spec.sh || fail "config probe sections: spec"
bash tests/probes/probe_config_load_plan.sh || fail "config probe sections: load plan"
bash tests/probes/probe_config_prefix.sh || fail "config probe sections: prefix"
bash tests/probes/probe_config_lookup.sh || fail "config probe sections: lookup"
bash tests/probes/probe_config_prefill.sh || fail "config probe sections: prefill"
bash tests/probes/probe_config_sampler.sh || fail "config probe sections: sampler"
bash tests/probes/probe_config_dispatch.sh || fail "config probe sections: dispatch"
# Settings file probe (settings lane, 2026-11-30): the
# file layer's process legs (file values, source lines,
# env precedence, file refusals, absent-file identity).
bash tests/probes/probe_config_settings.sh || fail "config probe sections: settings"
bash tests/probes/probe_config_telemetry.sh || fail "config probe sections: telemetry"
bash tests/probes/probe_config_speedmon.sh || fail "config probe sections: speedmon"
bash tests/probes/probe_config_paths.sh || fail "config probe sections: paths"
bash tests/probes/probe_config_reasons.sh || fail "config probe sections: reasons"
bash tests/probes/probe_config_tokenizer.sh || fail "config probe sections: tokenizer"

# Tool harness suites (cycle-3 fix G312): the tuner's and
# the microkernels' own test runners are gates too, so a
# harness regression cannot hide behind the engine suite.
# The microkernel runner's final compare leg is
# rate-sensitive by design (see G215): on a contended
# host it reports swings as regressions.
echo "== tool harness suites =="
bash tools/tuner/run_tuner_tests.sh || fail "tuner harness suite"
bash tools/microkernels/run_microkernel_tests.sh || fail "microkernel harness suite"

# Tokenizer conformance (tiny fixture): the parity harness is
# not a TestSuite file and is claimed in no module list; this
# explicit leg is its gate run. The real-model Glimmer leg is
# server-window only (see the file's header).
echo "== tokenizer parity (tiny fixture) =="
mojo run -I src tests/test_tokenizer_parity.mojo \
    tests/fixtures/tiny.gguf tests/fixtures/tiny.tokref \
    || fail "tokenizer parity (tiny fixture)"

echo "== engine hello =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src src/main.mojo) || fail "engine hello"
echo "$out"
engine_version=$(sed -n 's/^comptime ENGINE_VERSION = "\(.*\)"$/\1/p' src/config/core.mojo)
[ -n "$engine_version" ] || fail "hello version unreadable from src/config/core.mojo"
echo "$out" | grep -q "mojo-engine $engine_version" || fail "hello missing name/version"

proofs_ran=$(printf '%s' "$proofs_line" | sed -n 's/.*ran=\([0-9][0-9]*\).*/\1/p')
proofs_skipped=$(printf '%s' "$proofs_line" | sed -n 's/.*skipped=\([0-9][0-9]*\).*/\1/p')
if [ "$proofs_ran" = "0" ] && [ -n "$proofs_skipped" ] && [ "$proofs_skipped" != "0" ]; then
    echo "run_tests: PASS (host legs; server proofs: 0 ran, $proofs_skipped skipped, device proof NOT exercised on this host)"
else
    echo "run_tests: PASS"
fi
