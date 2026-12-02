#!/bin/bash
# tuner/run_tuner_tests.sh - the sweep harness's own
# test suite.
#
# The tuner tests live in tools/tuner (not tests/) so
# the engine suite's runner, which refuses any test
# file its module lists do not claim, is undisturbed.
# Run from anywhere; the script finds the mojo-engine
# directory from its own location. Needs pixi on PATH
# (the same invocation the engine suite uses).
#
# The referee resolves through the engine's EnvView
# seam, which reads the process environment over the
# file layer, so the suite runs under a cleared
# MOJO_ENGINE_* environment: a stray variable would
# silently rewrite the combinations under test.
set -euo pipefail
cd "$(dirname "$0")/../.."

for v in $(env | grep -oE '^MOJO_ENGINE_[A-Z0-9_]+' || true); do
    unset "$v"
done

mkdir -p tools/tuner/test-scratch/ledger1 tools/tuner/test-scratch/ledger2
rm -f tools/tuner/test-scratch/ledger1/ledger.jsonl \
      tools/tuner/test-scratch/ledger1/ledger.md \
      tools/tuner/test-scratch/overlay.tsv

pixi run mojo run -I src -I tools tools/tuner/test_tuner.mojo
