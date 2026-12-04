#!/usr/bin/env bash
# probe_config_prefill.sh - the config prefill module's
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

echo "== config probe: defaults (prefill) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "prefill_wmma False" || fail "probe default prefill wmma flag"
echo "$out" | grep -qx "prefill_wmma_wide False" || fail "probe default prefill wmma wide flag"
echo "$out" | grep -qx "prefill_wmma_wide_set False" || fail "probe default prefill wmma wide set flag"

echo "== config probe: W1 wide-tile flag override and refusals =="
out=$(env MOJO_ENGINE_PREFILL_WMMA=1 MOJO_ENGINE_PREFILL_WMMA_WIDE=1 \
    mojo run -I src tests/config_probe.mojo) || fail "probe w1 override"
echo "$out"
echo "$out" | grep -qx "prefill_wmma True" || fail "probe w1 override wmma flag"
echo "$out" | grep -qx "prefill_wmma_wide True" || fail "probe w1 override wide flag"
echo "$out" | grep -qx "prefill_wmma_wide_set True" || fail "probe w1 override wide set flag"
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
