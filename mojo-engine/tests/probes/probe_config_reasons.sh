#!/usr/bin/env bash
# probe_config_reasons.sh - the config reasons module's
# process-level probe sections, added with the reason
# ledger lane (2026-12-04) in the shape of the other
# modules' probe scripts: defaults, overrides, and the
# bad-value refusals naming the env vars.
set -u
cd "$(dirname "$0")/../.." || exit 1

fail() { echo "run_tests: FAIL: $*"; exit 1; }

echo "== config probe: defaults (reasons) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "reason_ledger False" || fail "probe default reason ledger flag"
echo "$out" | grep -qx "reason_ledger_max_entries 1024" || fail "probe default reason ledger bound"

echo "== config probe: reasons knob overrides and bad values =="
out=$(env MOJO_ENGINE_REASON_LEDGER=1 MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES=7 \
    mojo run -I src tests/config_probe.mojo) || fail "probe reasons override"
echo "$out"
echo "$out" | grep -qx "reason_ledger True" || fail "probe reasons override flag"
echo "$out" | grep -qx "reason_ledger_max_entries 7" || fail "probe reasons override bound"
if out=$(env MOJO_ENGINE_REASON_LEDGER=2 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe bad ledger flag exited 0"
fi
echo "$out" | grep -q "REFUSAL mojo_engine_config" \
    || fail "probe bad ledger flag refusal unnamed"
echo "$out" | grep -q "MOJO_ENGINE_REASON_LEDGER" \
    || fail "probe bad ledger flag refusal must name the env var"
if out=$(env MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES=0 \
    mojo run -I src tests/config_probe.mojo 2>&1); then
    fail "probe zero ledger bound exited 0"
fi
echo "$out" | grep -q "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES" \
    || fail "probe zero ledger bound refusal must name the env var"
