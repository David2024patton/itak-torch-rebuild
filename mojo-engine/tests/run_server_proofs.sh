#!/usr/bin/env bash
# run_server_proofs.sh - runs every server_proof_*.mojo claimed
# in tests/lists/server_proofs.txt, in run_loader_lane.sh's
# idiom. The server proofs are not TestSuite files (each header
# says so: run explicitly on a GPU host); before this runner
# existed they were claimed by no list and run by no runner, so
# a GPU route could regress after its card window closed and no
# gate would ever execute its proof again.
#
# On a host with no GPU device, a proof that cannot run is a
# skip, not a failure. Classification convention (cycle-3 fix
# G004): a proof is a skip only when its TERMINAL line (the
# last non-empty line of its combined output) is the device
# refusal itself: it names gpu_no_device (the engine's named
# device-construction refusal), or "target 'unknown' is not
# supported by this build" (no accelerator target exists to
# compile the device code for), or "failed to run the pass
# manager" for the same reason. A skip string appearing
# anywhere earlier in the output classifies nothing: a proof
# that mentions gpu_no_device mid-run and then fails its real
# check is a FAIL. Any other nonzero proof exit fails the
# runner, naming the proof.
#
# The runner always emits a machine line
#   SERVER_PROOFS ran=<n> skipped=<n> failed=<n>
# for run_tests.sh to propagate into its headline. A run in
# which zero proofs executed never prints PASS: its last line
# is "SKIP no_gpu_device (0 ran, N skipped; no proof
# executed)". On a card host the gate must be run with
# REQUIRE_GPU_PROOFS=1 in the environment: a zero-ran run
# then fails by name instead of standing as a skip, so a card
# window can never close on device proof that never ran.
set -u
cd "$(dirname "$0")/.." || exit 1

fail() { echo "run_server_proofs: FAIL: $*" >&2; exit 1; }

LIST=${SERVER_PROOFS_LIST:-tests/lists/server_proofs.txt}
[ -f "$LIST" ] || fail "server proofs list missing: $LIST"

ran=0; skipped=0; failed=0
while IFS= read -r line || [ -n "$line" ]; do
    entry=$(printf '%s' "$line" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    [ -z "$entry" ] && continue
    case "$entry" in \#*) continue ;; esac
    out=$(mojo run -I src "tests/$entry" 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ]; then
        ran=$((ran + 1))
        continue
    fi
    terminal=$(printf '%s\n' "$out" | sed '/^[[:space:]]*$/d' | tail -n 1)
    case "$terminal" in
        *gpu_no_device*|*"target 'unknown' is not supported by this build"*|*"failed to run the pass manager"*)
            skipped=$((skipped + 1))
            ;;
        *)
            echo "run_server_proofs: FAIL: $entry exited $rc" >&2
            printf '%s\n' "$out" | tail -n 5 >&2
            failed=$((failed + 1))
            ;;
    esac
done < "$LIST"

echo "SERVER_PROOFS ran=$ran skipped=$skipped failed=$failed"
[ "$failed" -eq 0 ] || fail "$failed server proof(s) failed"
if [ "$ran" -eq 0 ]; then
    if [ -n "${REQUIRE_GPU_PROOFS:-}" ] && [ "$REQUIRE_GPU_PROOFS" != "0" ]; then
        fail "REQUIRE_GPU_PROOFS is set and 0 proofs ran ($skipped skipped): device proof required but not exercised on this host"
    fi
    echo "run_server_proofs: SKIP no_gpu_device (0 ran, $skipped skipped; no proof executed)"
    exit 0
fi
if [ "$skipped" -gt 0 ]; then
    echo "run_server_proofs: SKIP no_gpu_device ($skipped of $((ran + skipped)) proofs need a GPU device)"
fi
echo "run_server_proofs: PASS ($ran ran, $skipped skipped)"
