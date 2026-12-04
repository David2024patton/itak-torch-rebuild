#!/bin/bash
# microkernels/run_host.sh - run the host hammers
# with the switch set and a clean engine environment.
#
# Usage:
#   bash tools/microkernels/run_host.sh [--shape unit|bench] [mode flags]
# Extra arguments pass through to the harness (for
# example --out FILE). The MOJO_ENGINE_* environment
# is cleared first (the config seam reads the process
# environment over the file layer, so a stray variable
# would rewrite the run), then the harness's own
# switch is set explicitly. Vendor telemetry stays
# off (David's 2026-12-01 rule).
set -euo pipefail
cd "$(dirname "$0")/../.."

for v in $(env | grep -oE '^MOJO_ENGINE_[A-Z0-9_]+' || true); do
    unset "$v"
done
export MOJO_ENGINE_MICRO_KERNELS=1
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1

pixi run mojo run -I src -I tools tools/microkernels/main.mojo run "$@"
