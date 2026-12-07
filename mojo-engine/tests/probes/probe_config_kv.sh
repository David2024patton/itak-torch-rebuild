#!/usr/bin/env bash
# probe_config_kv.sh - the config kv module's
# process-level probe sections (cycle-3 critic fix
# G011, S3-F1): the eight knobs that bypassed the
# settings seam (KV_APPEND_DIAG, KV_APPEND_DIAG_EVERY,
# KV_GATHER_SYNC, KV_GLOBAL_GROWTH, KV_READ_SEAM,
# ROPE_SPAN_POOL, PREFIX_ROW_MOVE, GGUF_READ) now load
# through config/kv.mojo, print in the config probe,
# refuse bad values by name, and take settings-file
# values with the environment still overriding.
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/../.." || exit 1

fail() { echo "run_tests: FAIL: $*"; exit 1; }

echo "== config probe: defaults (kv) =="
out=$(mojo run -I src tests/config_probe.mojo) || fail "probe kv defaults"
echo "$out"
echo "$out" | grep -qx "kv_append_diag off" || fail "probe default kv append diag"
echo "$out" | grep -qx "kv_append_diag_every 0" || fail "probe default kv append diag every"
echo "$out" | grep -qx "kv_gather_sync False" || fail "probe default kv gather sync"
echo "$out" | grep -qx "kv_global_growth append" || fail "probe default kv global growth"
echo "$out" | grep -qx "kv_read_seam copy" || fail "probe default kv read seam"
echo "$out" | grep -qx "rope_span_pool per_call" || fail "probe default rope span pool"
echo "$out" | grep -qx "prefix_row_move True" || fail "probe default prefix row move"
echo "$out" | grep -qx "gguf_read_bulk False" || fail "probe default gguf read"

echo "== config probe: kv overrides and bad values =="
out=$(env MOJO_ENGINE_KV_GLOBAL_GROWTH=prealloc_context \
    MOJO_ENGINE_KV_READ_SEAM=borrow MOJO_ENGINE_KV_GATHER_SYNC=queued \
    MOJO_ENGINE_ROPE_SPAN_POOL=ring4 MOJO_ENGINE_PREFIX_ROW_MOVE=seam \
    MOJO_ENGINE_GGUF_READ=bulk \
    mojo run -I src tests/config_probe.mojo) || fail "probe kv overrides"
echo "$out"
echo "$out" | grep -qx "kv_global_growth prealloc_context" || fail "probe kv override growth"
echo "$out" | grep -qx "kv_read_seam borrow" || fail "probe kv override read seam"
echo "$out" | grep -qx "kv_gather_sync True" || fail "probe kv override gather sync"
echo "$out" | grep -qx "rope_span_pool ring4" || fail "probe kv override rope span pool"
echo "$out" | grep -qx "prefix_row_move False" || fail "probe kv override row move"
echo "$out" | grep -qx "gguf_read_bulk True" || fail "probe kv override gguf read"
if out=$(env MOJO_ENGINE_KV_GLOBAL_GROWTH=banana \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad kv growth exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_KV_GLOBAL_GROWTH" \
    || fail "probe bad kv growth refusal must name the env var"

echo "== config probe: kv settings-file layer =="
tmp_settings=$(mktemp)
printf '[kv]\nKV_GLOBAL_GROWTH = prealloc_context\nKV_READ_SEAM = borrow\n' \
    > "$tmp_settings"
out=$(env MOJO_ENGINE_SETTINGS_FILE="$tmp_settings" \
    mojo run -I src tests/config_probe.mojo) || fail "probe kv file layer"
echo "$out"
echo "$out" | grep -qx "kv_global_growth prealloc_context" || fail "probe kv file growth"
echo "$out" | grep -qx "kv_read_seam borrow" || fail "probe kv file read seam"
out=$(env MOJO_ENGINE_SETTINGS_FILE="$tmp_settings" \
    MOJO_ENGINE_KV_GLOBAL_GROWTH=append \
    mojo run -I src tests/config_probe.mojo) || fail "probe kv env over file"
echo "$out"
echo "$out" | grep -qx "kv_global_growth append" || fail "probe kv env must override file"
rm -f "$tmp_settings"
