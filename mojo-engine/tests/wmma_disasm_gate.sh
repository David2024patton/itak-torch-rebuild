#!/usr/bin/env bash
# wmma_disasm_gate.sh - the Wave F2 Trap 2 gate
# (extended by Wave W1 to the wide-tile kernels).
#
# Law: no WMMA claim stands until the disassembly gate
# counts the instructions. This script compiles the launch
# probe (tests/wmma_gate_probe.mojo, which enqueues all
# six WMMA prefill kernels: the three F2 kernels and the
# three W1 wide-tile kernels) for gfx1100 with --emit asm,
# then counts v_wmma_* opcodes in the per-kernel .amdgcn
# sidecar files the compiler emits. The gate FAILS when:
#   - the compile fails,
#   - any of the six WMMA kernels has no sidecar, or
#   - the total v_wmma_* count is zero, or any single
#     kernel's sidecar contains zero.
# On success it prints one WMMA_GATE line per kernel plus
# a PASS line (the diag seam record: artifact identity +
# per-kernel and total counts).
#
# shellcheck: NOT RUN on the authoring VM (shellcheck
# absent there, same standing note as tests/run_tests.sh);
# bash -n clean.
set -u
cd "$(dirname "$0")/.."

fail() { echo "wmma_gate: FAIL: $*" >&2; exit 1; }

OUT_DIR=$(mktemp -d) || fail "mktemp"
trap 'rm -rf "$OUT_DIR"' EXIT

mojo build --target-accelerator gfx1100 --emit asm \
    -I src tests/wmma_gate_probe.mojo -o "$OUT_DIR/probe.s" \
    || fail "gate probe compile for gfx1100"

total=0
for shape in q4k q6k q5k; do
    sidecar=$(ls "$OUT_DIR"/*"${shape}"_gemm_wmm*.amdgcn 2>/dev/null | grep -v 'wmma_wide' | head -1)
    [ -n "$sidecar" ] || fail "no .amdgcn sidecar for ${shape} WMMA kernel"
    count=$(grep -c '^[[:space:]]*v_wmma_' "$sidecar")
    echo "WMMA_GATE kernel ${shape}_gemm_wmma_kernel v_wmma count ${count} artifact $(basename "$sidecar")"
    [ "$count" -ge 1 ] || fail "${shape} WMMA kernel emitted zero v_wmma instructions"
    total=$((total + count))
done
for shape in q4k q6k q5k; do
    sidecar=$(ls "$OUT_DIR"/*gemm_wmma_wide*"${shape}"*.amdgcn 2>/dev/null | head -1)
    [ -n "$sidecar" ] || fail "no .amdgcn sidecar for ${shape} wide WMMA kernel"
    count=$(grep -c '^[[:space:]]*v_wmma_' "$sidecar")
    echo "WMMA_GATE kernel ${shape}_gemm_wmma_wide_kernel v_wmma count ${count} artifact $(basename "$sidecar")"
    [ "$count" -ge 1 ] || fail "${shape} wide WMMA kernel emitted zero v_wmma instructions"
    total=$((total + count))
done
[ "$total" -ge 1 ] || fail "zero v_wmma instructions in the compiled artifact"
echo "WMMA_GATE PASS total v_wmma count ${total} target gfx1100 artifact probe.s + 6 kernel sidecars"
