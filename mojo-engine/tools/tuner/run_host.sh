#!/bin/bash
# tuner/run_host.sh - run the sweep harness in host
# mode: inventory, enumeration, the referee over every
# combination, the ranked report, and the bench
# RUNS.md / CURRENT.md refresh. No card work.
#
# Usage: run_host.sh [sweep-id] [max-tier]
#   sweep-id  ledger directory name under
#             tools/tuner/runs/ (default: host-dry).
#             Re-running with the same id RESUMES from
#             the ledger: stages already recorded are
#             not re-run.
#   max-tier  enumeration depth (default: 1; tier 2
#             adds the boolean pairs and is host-cheap
#             but card-expensive - see the design
#             filing before sweeping it on the card).
#
# The referee requires a clean MOJO_ENGINE_*
# environment (the EnvView seam reads the environment
# over the file layer); this script clears it.
set -euo pipefail

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/../.."

SWEEP="${1:-host-dry}"
TIER="${2:-1}"
OUT="tools/tuner/runs/$SWEEP"
mkdir -p "$OUT/steps"

for v in $(env | grep -oE '^MOJO_ENGINE_[A-Z0-9_]+' || true); do
    unset "$v"
done

# The lane overlay: routes held in unlanded worktrees.
bash tools/tuner/scan_lanes.sh > "$OUT/overlay.tsv"

# The filings list for the RUNS.md index: every bench
# filing in this repo (the repo-root bench/ and the
# wave-12 filing's home under mojo-engine/bench/),
# plus the precision-paths design filing, which still
# lives only in its lane. (Landing update, 2026-12-02:
# the wave-12 and pathways filings the lane entries
# used to point at have landed in this tree; pointing
# at the lane copies now would index them twice.)
{
    for f in ../bench/*.md; do echo "$f"; done
    for f in bench/*.md; do echo "$f"; done
    for f in \
        ../../precision-paths/bench/mojo-engine-precision-paths-design-2026-12-01.md
    do
        if [ -f "$f" ]; then echo "$f"; fi
    done
} > "$OUT/filings.txt"

pixi run mojo run -I src -I tools tools/tuner/main.mojo host \
    --sweep "$SWEEP" \
    --out "$OUT" \
    --max-tier "$TIER" \
    --overlay "$OUT/overlay.tsv" \
    --filings "$OUT/filings.txt"
