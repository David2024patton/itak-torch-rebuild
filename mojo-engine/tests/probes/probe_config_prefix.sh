#!/usr/bin/env bash
# probe_config_prefix.sh - the config prefix module's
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

echo "== config probe: defaults (prefix) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "prefix_cache False" || fail "probe default prefix cache flag"
echo "$out" | grep -qx "prefix_block_tokens 16" || fail "probe default prefix block tokens"
echo "$out" | grep -qx "prefix_max_blocks 4096" || fail "probe default prefix max blocks"
echo "$out" | grep -qx "prefix_tool_cache_max 512" || fail "probe default prefix tool cache max"

echo "== config probe: H5 flag override and bad H5 values =="
out=$(env MOJO_ENGINE_PREFIX_CACHE=1 MOJO_ENGINE_PREFIX_BLOCK_TOKENS=8 \
    mojo run -I src tests/config_probe.mojo) || fail "probe H5 override"
echo "$out"
echo "$out" | grep -qx "prefix_cache True" || fail "probe H5 override flag"
echo "$out" | grep -qx "prefix_block_tokens 8" || fail "probe H5 override block tokens"
if out=$(env MOJO_ENGINE_PREFIX_CACHE=yes \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad H5 flag exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad H5 flag refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_PREFIX_CACHE" \
    || fail "probe bad H5 flag refusal must name the env var"
if out=$(env MOJO_ENGINE_PREFIX_MAX_BLOCKS=0 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad H5 max blocks exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_PREFIX_MAX_BLOCKS" \
