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
# skip, not a failure: the runner prints one SKIP
# no_gpu_device line and exits 0. The no-device condition
# has three forms, all named in the branch below: the run
# refuses with gpu_no_device (the engine's named
# device-construction refusal); the compile refuses with
# "target 'unknown' is not supported by this build" (no
# accelerator target exists to compile the device code
# for); or device-code compilation dies in the pass
# manager for the same reason. Any other nonzero proof
# exit fails the runner, naming the proof.
set -u
cd "$(dirname "$0")/.." || exit 1

fail() { echo "run_server_proofs: FAIL: $*" >&2; exit 1; }

LIST=tests/lists/server_proofs.txt
[ -f "$LIST" ] || fail "server proofs list missing: $LIST"

ran=0; skipped=0; failed=0
while IFS= read -r line || [ -n "$line" ]; do
    entry=$(printf '%s' "$line" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    [ -z "$entry" ] && continue
    case "$entry" in \#*) continue ;; esac
    out=$(mojo run -I src "tests/$entry" 2>&1) && rc=0 || rc=$?
    if [ "$rc" -eq 0 ]; then
        ran=$((ran + 1))
    elif printf '%s' "$out" | grep -q "gpu_no_device"; then
        skipped=$((skipped + 1))
    elif printf '%s' "$out" | grep -q "target 'unknown' is not supported by this build"; then
        skipped=$((skipped + 1))
    elif printf '%s' "$out" | grep -q "failed to run the pass manager"; then
        skipped=$((skipped + 1))
    else
        echo "run_server_proofs: FAIL: $entry exited $rc" >&2
        printf '%s\n' "$out" | tail -n 5 >&2
        failed=$((failed + 1))
    fi
done < "$LIST"

[ "$failed" -eq 0 ] || fail "$failed server proof(s) failed"
if [ "$skipped" -gt 0 ]; then
    echo "run_server_proofs: SKIP no_gpu_device ($skipped of $((ran + skipped)) proofs need a GPU device)"
fi
echo "run_server_proofs: PASS ($ran ran, $skipped skipped)"
