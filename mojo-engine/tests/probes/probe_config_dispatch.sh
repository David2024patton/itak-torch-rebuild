#!/usr/bin/env bash
# probe_config_dispatch.sh - the config dispatch module's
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

echo "== config probe: defaults (dispatch) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "tuned_dispatch True" || fail "probe default tuned dispatch flag"
echo "$out" | grep -qx "dispatch_arch gfx1100" || fail "probe default dispatch arch"

echo "== config probe: tuned dispatch override and bad value =="
out=$(env MOJO_ENGINE_TUNED_DISPATCH=1 MOJO_ENGINE_DISPATCH_ARCH=gfx1201 \
    mojo run -I src tests/config_probe.mojo) || fail "probe dispatch override"
echo "$out"
echo "$out" | grep -qx "tuned_dispatch True" || fail "probe dispatch override flag"
echo "$out" | grep -qx "dispatch_arch gfx1201" || fail "probe dispatch override arch"
out=$(env MOJO_ENGINE_TUNED_DISPATCH=0 \
    mojo run -I src tests/config_probe.mojo) || fail "probe dispatch explicit off"
echo "$out"
echo "$out" | grep -qx "tuned_dispatch False" || fail "probe dispatch explicit off flag"
if out=$(env MOJO_ENGINE_TUNED_DISPATCH=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad tuned dispatch flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_TUNED_DISPATCH" \
    || fail "probe bad tuned dispatch refusal must name the env var"
