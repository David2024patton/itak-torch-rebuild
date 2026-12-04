#!/usr/bin/env bash
# probe_config_telemetry.sh - the config telemetry
# module's process-level probe sections, added with the
# OTEL exporter lane (2026-12-02) in the shape of the
# other modules' probe scripts: defaults, an override,
# and the bad-value refusal naming the env var.
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/../.." || exit 1

fail() { echo "run_tests: FAIL: $*"; exit 1; }

echo "== config probe: defaults (telemetry) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "otel_endpoint $" || fail "probe default otel endpoint must be empty"

echo "== config probe: telemetry knob override and bad values =="
out=$(env MOJO_ENGINE_OTEL_ENDPOINT=http://127.0.0.1:4318 \
    mojo run -I src tests/config_probe.mojo) || fail "probe telemetry override"
echo "$out"
echo "$out" | grep -qx "otel_endpoint http://127.0.0.1:4318" || fail "probe telemetry override endpoint"
if out=$(env MOJO_ENGINE_OTEL_ENDPOINT=127.0.0.1:4318 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe scheme-less endpoint exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad endpoint refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_OTEL_ENDPOINT" \
    || fail "probe bad endpoint refusal must name the env var"
if out=$(env MOJO_ENGINE_OTEL_ENDPOINT=ftp://127.0.0.1:4318 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe ftp endpoint exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_OTEL_ENDPOINT" \
    || fail "probe ftp endpoint refusal must name the env var"
