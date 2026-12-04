#!/usr/bin/env bash
# probe_config_lookup.sh - the config lookup module's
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

echo "== config probe: defaults (lookup) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "spec_lookup False" || fail "probe default spec lookup flag"
echo "$out" | grep -qx "spec_lookup_max_match 8" || fail "probe default spec lookup max match"
echo "$out" | grep -qx "spec_lookup_min_match 2" || fail "probe default spec lookup min match"
echo "$out" | grep -qx "spec_lookup_max_proposals 16" || fail "probe default spec lookup max proposals"
echo "$out" | grep -qx "spec_lookup_window 65536" || fail "probe default spec lookup window"
echo "$out" | grep -qx "spec_lookup_history 1048576" || fail "probe default spec lookup history"

echo "== config probe: lookup flag override and bad lookup values =="
out=$(env MOJO_ENGINE_SPEC_LOOKUP=1 MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH=5 \
    MOJO_ENGINE_SPEC_LOOKUP_WINDOW=0 \
    mojo run -I src tests/config_probe.mojo) || fail "probe lookup override"
echo "$out"
echo "$out" | grep -qx "spec_lookup True" || fail "probe lookup override flag"
echo "$out" | grep -qx "spec_lookup_max_match 5" || fail "probe lookup override max match"
echo "$out" | grep -qx "spec_lookup_window 0" || fail "probe lookup override window"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad lookup flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_LOOKUP" \
    || fail "probe bad lookup flag refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH=9 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe min-over-max lookup match exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH" \
    || fail "probe min-over-max refusal must name the min knob"
if out=$(env MOJO_ENGINE_SPEC_LOOKUP=1 MOJO_ENGINE_SPEC_DFLASH=1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe both draft sources exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DFLASH" \
