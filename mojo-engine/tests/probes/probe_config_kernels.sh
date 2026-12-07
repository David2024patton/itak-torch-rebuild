#!/usr/bin/env bash
# probe_config_kernels.sh - the config kernels module's
# process-level probe sections, split out of
# tests/run_tests.sh in the config split (2026-11-30).
# The section bodies are byte-identical to the inline
# originals (grep patterns and fail messages included);
# run_tests.sh calls this file in the position the
# sections ran before the split.
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/../.." || exit 1

fail() { echo "run_tests: FAIL: $*" >&2; exit 1; }

echo "== config probe: defaults (kernels) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "gemv_wave32 False" || fail "probe default wave32 flag"
echo "$out" | grep -qx "fuse_qkv False" || fail "probe default fuse qkv flag"
echo "$out" | grep -qx "fuse_gate_up False" || fail "probe default fuse gate/up flag"
echo "$out" | grep -qx "fuse_qkv_mixed_v False" || fail "probe default fuse qkv mixed-v flag"
echo "$out" | grep -qx "gemv_vdr False" || fail "probe default gemv vdr flag"

echo "== config probe: bad kernels value refuses by name =="
if out=$(env MOJO_ENGINE_GEMV_WAVE32=maybe \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad gemv_wave32 value exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad gemv_wave32 refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_GEMV_WAVE32" \
    || fail "probe bad gemv_wave32 refusal must name the env var"
