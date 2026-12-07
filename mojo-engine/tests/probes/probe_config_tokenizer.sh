#!/usr/bin/env bash
# probe_config_tokenizer.sh - the config tokenizer
# module's process-level probe sections, added in
# cycle-3 fix G312 in the config split's idiom (the
# tokenizer knob was the one config module with no
# probe script): defaults, the queued override, and
# the bad-value refusal naming the env var.
# run_tests.sh calls this file in the position of the
# other probe sections.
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

echo "== config probe: defaults (tokenizer) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "tokenizer_merge rescan" || fail "probe default tokenizer merge"
echo "$out" | grep -qx "knob MOJO_ENGINE_TOKENIZER_MERGE rescan" || fail "probe registry tokenizer merge"

echo "== config probe: tokenizer knob override and bad value =="
out=$(env MOJO_ENGINE_TOKENIZER_MERGE=queued \
    mojo run -I src tests/config_probe.mojo) || fail "probe tokenizer override"
echo "$out"
echo "$out" | grep -qx "tokenizer_merge queued" || fail "probe tokenizer override merge"
if out=$(env MOJO_ENGINE_TOKENIZER_MERGE=maybe \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad tokenizer merge value exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad tokenizer merge refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_TOKENIZER_MERGE" \
    || fail "probe bad tokenizer merge refusal must name the env var"
