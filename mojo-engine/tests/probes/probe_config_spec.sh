#!/usr/bin/env bash
# probe_config_spec.sh - the config spec module's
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

echo "== config probe: defaults (spec) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "spec_dflash False" || fail "probe default spec flag"
echo "$out" | grep -qx "spec_depth 4" || fail "probe default spec depth"
echo "$out" | grep -qx "spec_burst_min 2" || fail "probe default spec burst min"
echo "$out" | grep -qx "spec_burst_max 6" || fail "probe default spec burst max"
echo "$out" | grep -qx "spec_verify_min_t 2" || fail "probe default spec verify min T"
echo "$out" | grep -qx "spec_verify_max_t 8" || fail "probe default spec verify max T"

echo "== config probe: spec flag override and bad spec values =="
out=$(env MOJO_ENGINE_SPEC_DFLASH=1 MOJO_ENGINE_SPEC_DEPTH=3 \
    MOJO_ENGINE_SPEC_DRAFT_PATH=/tmp/draft.gguf \
    mojo run -I src tests/config_probe.mojo) || fail "probe spec override"
echo "$out"
echo "$out" | grep -qx "spec_dflash True" || fail "probe spec override flag"
echo "$out" | grep -qx "spec_depth 3" || fail "probe spec override depth"
echo "$out" | grep -qx "spec_draft_path /tmp/draft.gguf" \
    || fail "probe spec override draft path"
if out=$(env MOJO_ENGINE_SPEC_DFLASH=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad spec flag exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad spec flag refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DFLASH" \
    || fail "probe bad spec flag refusal must name the env var"
if out=$(env MOJO_ENGINE_SPEC_DEPTH=9 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe out-of-range spec depth exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_SPEC_DEPTH" \
    || fail "probe out-of-range depth refusal must name the env var"
