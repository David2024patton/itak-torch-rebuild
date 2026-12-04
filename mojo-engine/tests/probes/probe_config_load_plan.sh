#!/usr/bin/env bash
# probe_config_load_plan.sh - the config load_plan module's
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

echo "== config probe: defaults (load_plan) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "load_plan False" || fail "probe default load plan flag"
echo "$out" | grep -qx "prefix_pool_bytes 0" || fail "probe default prefix pool"
echo "$out" | grep -qx "load_plan_min_context_len 4096" || fail "probe default load plan min ctx"
echo "$out" | grep -qx "load_plan_min_draft_cache_positions 1024" || fail "probe default load plan min draft"

echo "== config probe: load plan knobs =="
out=$(env MOJO_ENGINE_LOAD_PLAN=1 MOJO_ENGINE_PREFIX_POOL_BYTES=1048576 \
    mojo run -I src tests/config_probe.mojo) || fail "probe load plan override"
echo "$out"
echo "$out" | grep -qx "load_plan True" || fail "probe load plan override flag"
echo "$out" | grep -qx "prefix_pool_bytes 1048576" \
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
