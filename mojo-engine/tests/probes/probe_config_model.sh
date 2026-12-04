#!/usr/bin/env bash
# probe_config_model.sh - the config model module's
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

echo "== config probe: defaults (model) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "context_len 131072" || fail "probe default ctx"

echo "== config probe: env override =="
out=$(env MOJO_ENGINE_CONTEXT_LEN=4096 MOJO_ENGINE_MODEL_PATH=/tmp/m.gguf \
    mojo run -I src tests/config_probe.mojo) || fail "probe override"
echo "$out"
echo "$out" | grep -qx "context_len 4096" || fail "probe override ctx"
echo "$out" | grep -qx "model_path /tmp/m.gguf" || fail "probe override path"

echo "== config probe: bad value refused by name =="
if out=$(env MOJO_ENGINE_CONTEXT_LEN=abc \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad value exited 0"
fi
echo "$out"
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad value refusal unnamed"
