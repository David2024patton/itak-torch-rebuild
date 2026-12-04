#!/bin/bash
# microkernels/run_microkernel_tests.sh - the
# harness's own test suite.
#
# The microkernel tests live in tools/microkernels
# (not tests/) so the engine suite's runner, which
# refuses any test file its module lists do not claim,
# is undisturbed. Run from anywhere; the script finds
# the mojo-engine directory from its own location.
# Needs pixi on PATH (the same invocation the engine
# suite uses).
#
# The harness config reads the process environment
# over the file layer through the engine's EnvView
# seam, so the suite runs under a cleared MOJO_ENGINE_*
# environment: a stray variable would silently rewrite
# the switch states under test. Vendor telemetry stays
# off (David's 2026-12-01 rule).
set -euo pipefail
cd "$(dirname "$0")/../.."

for v in $(env | grep -oE '^MOJO_ENGINE_[A-Z0-9_]+' || true); do
    unset "$v"
done
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1

pixi run mojo run -I src -I tools tools/microkernels/test_microkernels.mojo
