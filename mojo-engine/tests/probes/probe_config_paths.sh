#!/usr/bin/env bash
# probe_config_paths.sh - the config paths module's
# process-level probe sections, added with Pathways
# Stage 1 (2026-12-02) in the shape of the other
# modules' probe scripts: defaults (the reference
# combination), overrides, and the bad-value refusals
# naming their env vars.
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

echo "== config probe: defaults (paths) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "path_preset reference" || fail "probe default preset"
echo "$out" | grep -qx "cache_dtype f32" || fail "probe default cache dtype"
echo "$out" | grep -qx "cache_layout contiguous" || fail "probe default cache layout"
echo "$out" | grep -qx "matmul_operand f32" || fail "probe default matmul operand"
echo "$out" | grep -qx "activation_dtype f32" || fail "probe default activation dtype"

echo "== config probe: paths knob overrides =="
out=$(env MOJO_ENGINE_CACHE_DTYPE=bf16 \
    mojo run -I src tests/config_probe.mojo) || fail "probe bf16 override"
echo "$out"
echo "$out" | grep -qx "cache_dtype bf16" || fail "probe bf16 override dtype"
out=$(env MOJO_ENGINE_CACHE_DTYPE=fp8 MOJO_ENGINE_CACHE_LAYOUT=paged \
    mojo run -I src tests/config_probe.mojo) || fail "probe unbuilt values load"
echo "$out"
echo "$out" | grep -qx "cache_dtype fp8" || fail "probe fp8 loads as config"
echo "$out" | grep -qx "cache_layout paged" || fail "probe paged loads as config"

echo "== config probe: earned preset loads =="
# The probe prints knob values, not the resolution:
# the earned preset name loads (resolution itself -
# preset as base layer, slot knobs overriding - is
# unit-proven in test_config_paths).
out=$(env MOJO_ENGINE_PATH_PRESET=bf16_cache \
    mojo run -I src tests/config_probe.mojo) || fail "probe earned preset"
echo "$out"
echo "$out" | grep -qx "path_preset bf16_cache" || fail "probe earned preset name"

echo "== config probe: paths bad values refuse by name =="
if out=$(env MOJO_ENGINE_PATH_PRESET=fp8_economy \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe unearned preset exited 0"
fi
echo "$out" | grep -q "REFUSAL paths_bad_preset" \
    || fail "probe bad preset refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_PATH_PRESET" \
    || fail "probe bad preset refusal must name the env var"
if out=$(env MOJO_ENGINE_CACHE_DTYPE=f64 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad cache dtype exited 0"
fi
echo "$out" | grep -q "REFUSAL paths_bad_cache_dtype" \
    || fail "probe bad cache dtype refusal unnamed"
if out=$(env MOJO_ENGINE_CACHE_LAYOUT=blocked \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad cache layout exited 0"
fi
echo "$out" | grep -q "REFUSAL paths_bad_cache_layout" \
    || fail "probe bad cache layout refusal unnamed"
if out=$(env MOJO_ENGINE_MATMUL_OPERAND=i8 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad matmul operand exited 0"
fi
echo "$out" | grep -q "REFUSAL paths_bad_matmul_operand" \
    || fail "probe bad matmul operand refusal unnamed"
if out=$(env MOJO_ENGINE_ACTIVATION_DTYPE=fp8 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad activation dtype exited 0"
fi
echo "$out" | grep -q "REFUSAL paths_bad_activation_dtype" \
    || fail "probe bad activation dtype refusal unnamed"
