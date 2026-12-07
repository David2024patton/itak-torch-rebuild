#!/usr/bin/env bash
# probe_config_speedmon.sh - the config speedmon
# module's process-level probe sections, added with the
# speed monitor lane (2026-12-04) in the shape of the
# other modules' probe scripts: defaults, overrides,
# and the bad-value refusals naming the env vars.
set -u
cd "$(dirname "$0")/../.." || exit 1

fail() { echo "run_tests: FAIL: $*"; exit 1; }

echo "== config probe: defaults (speedmon) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "speed_monitor False" || fail "probe default speed monitor must be off"
echo "$out" | grep -qx "speedmon_slice_ms 100" || fail "probe default slice ms"
echo "$out" | grep -qx "speedmon_ring_slices 1024" || fail "probe default ring slices"

echo "== config probe: speedmon knob overrides and bad values =="
out=$(env MOJO_ENGINE_SPEED_MONITOR=1 MOJO_ENGINE_SPEEDMON_SLICE_MS=250 \
    MOJO_ENGINE_SPEEDMON_RING_SLICES=64 \
    mojo run -I src tests/config_probe.mojo) || fail "probe speedmon overrides"
echo "$out"
echo "$out" | grep -qx "speed_monitor True" || fail "probe speed monitor override"
echo "$out" | grep -qx "speedmon_slice_ms 250" || fail "probe slice ms override"
echo "$out" | grep -qx "speedmon_ring_slices 64" || fail "probe ring slices override"
if out=$(env MOJO_ENGINE_SPEED_MONITOR=2 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad speed monitor flag exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEED_MONITOR" \
    || fail "probe bad flag refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEEDMON_SLICE_MS=0 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe zero slice ms exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEEDMON_SLICE_MS" \
    || fail "probe zero slice refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEEDMON_RING_SLICES=-1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative ring slices exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEEDMON_RING_SLICES" \
    || fail "probe negative ring refusal must name the env var"
