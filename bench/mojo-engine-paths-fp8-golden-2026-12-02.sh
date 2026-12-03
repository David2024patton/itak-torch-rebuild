#!/usr/bin/env bash
# mojo-engine-paths-fp8-golden-2026-12-02.sh - regenerate
# the FP8 cache route's Tier 2 golden record
# (mojo-engine/tests/golden/cache_fp8_record.txt) from
# the host codec path: runs tests/probes/
# probe_fp8_golden.mojo, which drives the filed
# deterministic stream through KvCacheFp8 and prints
# the record (format v1, bench/mojo-engine-paths-fp8-
# 2026-12-02.md).
#
# After regenerating, copy the record's frozen facts
# (the four hashes and the two first-value bit lines)
# into test_fp8_golden_record_holds in
# mojo-engine/tests/test_kv_cache_fp8.mojo: the test
# re-derives the stream and refuses off-record, so the
# record and the test move together or not at all.
#
# shellcheck: NOT RUN on the authoring VM (shellcheck
# absent there, the standing note); bash -n clean.
set -u
cd "$(dirname "$0")/.."

OUT=mojo-engine/tests/golden/cache_fp8_record.txt
mkdir -p mojo-engine/tests/golden
cd mojo-engine
pixi run mojo run -I src tests/probes/probe_fp8_golden.mojo > "../$OUT" \
    || { echo "fp8 golden: probe failed" >&2; exit 1; }
echo "fp8 golden record regenerated: $OUT"
