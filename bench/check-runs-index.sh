#!/bin/bash
# check-runs-index.sh - every bench filing must carry a
# row in bench/RUNS.md. A filing with no row is invisible
# to the runs index, which is how the q6k-r2 run went
# missing (cycle 3, S3-F13). Fails by name: each filing
# with no RUNS.md row is printed, and the exit is 1.
# CURRENT.md and RUNS.md are standing pages, not runs,
# and are excluded.
#
# Run from the repo root: bash bench/check-runs-index.sh
set -u
cd "$(dirname "$0")/.." || exit 1
missing=0
for f in bench/*.md mojo-engine/bench/*.md; do
    b=$(basename "$f")
    case "$b" in
        CURRENT.md|RUNS.md) continue ;;
    esac
    if ! grep -qF "$b" bench/RUNS.md; then
        echo "check-runs-index: no RUNS.md row for $f"
        missing=1
    fi
done
if [ "$missing" -ne 0 ]; then
    exit 1
fi
echo "check-runs-index: PASS (every bench filing has a RUNS.md row)"
