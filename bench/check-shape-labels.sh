#!/bin/bash
# check-shape-labels.sh - the 2026-12-01 head-to-head prefill
# bars (llama.cpp about 840 tok/s, the fork 931.92 tok/s) are
# 433-token server timings (llama-server /completion shape),
# not 512-token bars. The 512-token bar on file is llama-bench
# pp512 995.99 +/- 2.39 (bench/baseline-session-2026-11-06.md).
# Any line that pairs the 433 figures with "512" without also
# naming the 433 shape or the 995.99 pp512 bar is the mislabel
# cycle 3 fixed in the bench corpus and cycle 4 found again in
# BACKEND.md, PLAN.md, and docs/specs/SPEC-itak-spec.md
# (finding C4-01). This check sweeps the filing surfaces AND
# the governing docs, so the next shape-label correction is
# caught everywhere at once. Fails by name: each offending
# line is printed, and the exit is 1.
#
# Run from the repo root: bash bench/check-shape-labels.sh
set -u
cd "$(dirname "$0")/.." || exit 1
bad=0
for f in bench/*.md mojo-engine/bench/*.md BACKEND.md PLAN.md docs/specs/*.md; do
    [ -f "$f" ] || continue
    hits=$(grep -E "931\.92|839\.67|\b840\b" "$f" | grep "512" | grep -v "433" | grep -v "995\.99" || true)
    if [ -n "$hits" ]; then
        echo "$hits" | sed "s|^|check-shape-labels: 433-token bar stated at 512 in $f: |"
        bad=1
    fi
done
if [ "$bad" -ne 0 ]; then
    exit 1
fi
echo "check-shape-labels: PASS (no 433-token bar stated at 512)"
