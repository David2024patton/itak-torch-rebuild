#!/usr/bin/env bash
# probe_config_sampler.sh - the config sampler module's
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

echo "== config probe: defaults (sampler) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "sample_temperature 0.0" || fail "probe default sample temperature"
echo "$out" | grep -qx "sample_top_k 0" || fail "probe default sample top_k"
echo "$out" | grep -qx "sample_top_p 1.0" || fail "probe default sample top_p"
echo "$out" | grep -qx "sample_seed 0" || fail "probe default sample seed"
echo "$out" | grep -qx "sample_min_p 0.0" || fail "probe default sample min_p"

echo "== config probe: sampler knob override and bad sampler values =="
out=$(env MOJO_ENGINE_SAMPLE_TEMPERATURE=0.7 MOJO_ENGINE_SAMPLE_TOP_K=40 \
    MOJO_ENGINE_SAMPLE_TOP_P=0.9 MOJO_ENGINE_SAMPLE_SEED=42 \
    MOJO_ENGINE_SAMPLE_MIN_P=0.1 \
    mojo run -I src tests/config_probe.mojo) || fail "probe sampler override"
echo "$out"
echo "$out" | grep -qx "sample_temperature 0.7" || fail "probe sampler override temperature"
echo "$out" | grep -qx "sample_top_k 40" || fail "probe sampler override top_k"
echo "$out" | grep -qx "sample_top_p 0.9" || fail "probe sampler override top_p"
echo "$out" | grep -qx "sample_seed 42" || fail "probe sampler override seed"
echo "$out" | grep -qx "sample_min_p 0.1" || fail "probe sampler override min_p"
if out=$(env MOJO_ENGINE_SAMPLE_MIN_P=1.5 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe out-of-range min_p exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_MIN_P" \
    || fail "probe bad min_p refusal must name the env var"
if out=$(env MOJO_ENGINE_SAMPLE_TOP_P=1.5 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe out-of-range top_p exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad top_p refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TOP_P" \
    || fail "probe bad top_p refusal must name the env var"
if out=$(env MOJO_ENGINE_SAMPLE_TEMPERATURE=-1 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative temperature exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TEMPERATURE" \
    || fail "probe negative temperature refusal must name the env var"
if out=$(env MOJO_ENGINE_SAMPLE_TOP_K=-3 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe negative top_k exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SAMPLE_TOP_K" \
