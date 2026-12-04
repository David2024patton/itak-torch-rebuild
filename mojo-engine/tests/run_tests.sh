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
bash tests/run_server_proofs.sh || fail "server proofs"

# Config probe sections (config split, 2026-11-30): one
# script per config module under tests/probes/, called in
# the order the sections ran inline before the split.
bash tests/probes/probe_config_model.sh || fail "config probe sections: model"
bash tests/probes/probe_config_kernels.sh || fail "config probe sections: kernels"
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

echo "run_tests: PASS"
