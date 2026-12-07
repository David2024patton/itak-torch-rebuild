#!/usr/bin/env bash
# gpu_spec_compile_gate.sh - the Wave GPU-SPEC compile
# gate, extending the F2 Trap 2 pattern (a new kernel
# family gets a compile gate in the same wave that lands
# it, not a new invention).
#
# Law: no device claim stands until the kernels compile
# for the target. This gate is COMPILE-ONLY: it compiles
# and counts sidecars and builds the runner; it never
# executes a kernel, so its PASS is compilation evidence
# only, never a device run, and no filing may cite it as
# one. This gate has two steps:
#   1. Compile the launch probe (tests/gpu_spec_gate_
#      probe.mojo, which enqueues every new device kernel
#      of the wave) for gfx1100 with --emit asm, and
#      require the .amdgcn sidecars: 4 from the verify
#      GEMV module (Q5_K, Q6_K, F32, F16 kernels), 3 from
#      the draft exception module (NEOX RoPE, block
#      scores, block attend), 1 from the device KV module
#      (the checkpoint row copy), 1 from the device argmax
#      module (Wave P2's row argmax). Sidecar FILENAMES
#      carry the module path but the mangled kernel name
#      truncates at the mangling marker, so kernels are
#      counted per module group, not named individually:
#      the probe enqueues exactly 4/3/1/1, so a kernel
#      that failed to instantiate drops its group's count
#      (and a kernel that failed to compile fails the
#      build).
#   2. Build the full runner (src/runner/generate_main.
#      mojo) for the host, which forces the whole
#      host-side chain - GpuSpecSession, the device
#      speculator, the runner's GPU+spec arm - through
#      reachable compilation. (Lazy name resolution can
#      hide a bad import behind an unused-import probe;
#      a reachable build cannot.)
# The gate FAILS when either compile fails or any
# group's sidecar count is short. On success it prints
# one GPU_SPEC_GATE line per group plus a PASS line.
#
# ShellCheck: clean at -S warning (run in the run_tests.sh gate)
# bash -n clean.
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.." || exit 1

fail() { echo "gpu_spec_gate: FAIL: $*" >&2; exit 1; }

OUT_DIR=$(mktemp -d) || fail "mktemp"
trap 'rm -rf "$OUT_DIR"' EXIT

mojo build --target-accelerator gfx1100 --emit asm \
    -I src tests/gpu_spec_gate_probe.mojo -o "$OUT_DIR/probe.s" \
    || fail "gate probe compile for gfx1100"

check_group() {
    pattern="$1"
    want="$2"
    label="$3"
    count=$(ls "$OUT_DIR"/*"${pattern}"*.amdgcn 2>/dev/null | wc -l)
    echo "GPU_SPEC_GATE group ${label} sidecars ${count} expected ${want}"
    [ "$count" -eq "$want" ] || fail "sidecar count for ${label}: got ${count}, want ${want}"
}

check_group "probe_kernels_verify_gemv_" 4 "verify_gemv (q5k q6k f32 f16)"
check_group "probe_spec_gpu_dflash_kernels_" 3 "gpu_dflash_kernels (rope_neox scores attend)"
check_group "probe_gpu_device_kv_" 1 "device_kv (kv_row_copy)"
check_group "probe_spec_gpu_argmax_" 1 "gpu_argmax (row_argmax)"

mojo build --target-accelerator gfx1100 \
    -I src src/runner/generate_main.mojo \
    -o "$OUT_DIR/generate_main" \
    || fail "runner build (host chain compile)"

echo "GPU_SPEC_GATE PASS (compile-only; no kernel executed) kernels 9 target gfx1100 artifact probe.s + 9 kernel sidecars + runner build"
