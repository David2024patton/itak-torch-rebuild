#!/usr/bin/env bash
# probe_config_kernels.sh - the config kernels module's
# process-level probe sections, split out of
# tests/run_tests.sh in the config split (2026-11-30).
# The section bodies are byte-identical to the inline
# originals (grep patterns and fail messages included);
# run_tests.sh calls this file in the position the
# sections ran before the split.
set -u
cd "$(dirname "$0")/../.."

fail() { echo "run_tests: FAIL: $*" >&2; exit 1; }

echo "== config probe: defaults (kernels) =="
out=$(env -u MOJO_ENGINE_MODEL_PATH -u MOJO_ENGINE_CONTEXT_LEN \
    mojo run -I src tests/config_probe.mojo) || fail "probe defaults"
echo "$out"
echo "$out" | grep -qx "gemv_wave32 False" || fail "probe default wave32 flag"
echo "$out" | grep -qx "fuse_qkv False" || fail "probe default fuse qkv flag"
echo "$out" | grep -qx "fuse_gate_up False" || fail "probe default fuse gate/up flag"
echo "$out" | grep -qx "fuse_qkv_mixed_v False" || fail "probe default fuse qkv mixed-v flag"
echo "$out" | grep -qx "gemv_vdr False" || fail "probe default gemv vdr flag"
