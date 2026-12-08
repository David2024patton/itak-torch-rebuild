#!/bin/bash
# check-em-dashes.sh - RULES.md, Writing: "No em dashes in
# prose, docs, or code." Cycle-4 fix C4-05 purged the three
# surfaces its finding named (bench/RUNS.md, golden/README.md,
# mojo-engine/tools/microkernels/README.md) and normalized the
# RUNS generator, but no standing check swept the rest of the
# live docs, and cycle 5 found the character surviving in the
# live research index (research/README.md) and in the
# tokenizer conformance record (cycle-5 finding C5-04). This
# check sweeps the live doc surfaces so the next stray em
# dash is caught everywhere at once. Fails by name: each
# offending line is printed, and the exit is 1.
#
# Coverage (live, non-dated docs): the repo root *.md, docs/
# (including docs/relational-map/ and docs/specs/), the
# research index research/README.md, mojo-engine's *.md
# (README, DESIGN, the WAVE_* interface docs), and the
# tokenizer conformance record
# crates/tokenizer/conformance/encode-bench.md (a living
# record of the current encode implementation's bench).
#
# Exclusions (dated filings and labeled history, left as
# written; an excluded file is named here, never silently
# skipped):
#   IQ-STATUS.md, IQ4XS-STATUS.md, MOD-GPU-LAYER-STATUS.md,
#   MOD-RUNNERS-STATUS.md, TUNER-STATUS.md
#     the wave-era status filings at the repo root: dated
#     records of completed landings.
#   research/streaming-rate-research-2026-11-04.md,
#   research/streaming-rate-key-sources-2026-11-04.md
#     the dated 2026-11-04 research filings, copied verbatim
#     from their run; only the folder's live index is swept.
#   crates/wgpu-compute/K4-K8-RESULTS.md
#     the labeled historical wgpu-compute results record.
# The dated bench notes under bench/ are filings by
# construction and are not swept; bench/RUNS.md is generated
# and its generator normalizes the character (C4-05), so it
# is not swept either.
#
# Run from the repo root: bash bench/check-em-dashes.sh
set -u
cd "$(dirname "$0")/.." || exit 1

excluded() {
    case "$1" in
        IQ-STATUS.md | IQ4XS-STATUS.md | MOD-GPU-LAYER-STATUS.md | \
        MOD-RUNNERS-STATUS.md | TUNER-STATUS.md | \
        research/streaming-rate-research-2026-11-04.md | \
        research/streaming-rate-key-sources-2026-11-04.md | \
        crates/wgpu-compute/K4-K8-RESULTS.md)
            return 0
            ;;
    esac
    return 1
}

bad=0
check_file() {
    [ -f "$1" ] || return 0
    excluded "$1" && return 0
    hits=$(grep -n "—" "$1" || true)
    if [ -n "$hits" ]; then
        echo "$hits" | sed "s|^|check-em-dashes: em dash in $1: |"
        bad=1
    fi
}

for f in *.md; do
    check_file "$f"
done
while IFS= read -r f; do
    check_file "$f"
done <<EOF
$(find docs -name '*.md' | sort)
EOF
check_file research/README.md
for f in mojo-engine/*.md; do
    check_file "$f"
done
check_file crates/tokenizer/conformance/encode-bench.md

if [ "$bad" -ne 0 ]; then
    exit 1
fi
echo "check-em-dashes: PASS (no em dashes in live docs)"
