#!/usr/bin/env bash
# wmma_disasm_gate.sh - the Wave F2 Trap 2 gate
# (extended by Wave W1 to the wide-tile kernels, by
# Beat-It Wave 1 to the F16 wide kernel, by
# Beat-It Wave 2 to the F16 big-tile kernel, and by
# Beat-It Wave 4 to the double-buffered big-tile
# kernel).
#
# Law: no WMMA claim stands until the disassembly gate
# counts the instructions. This script compiles the launch
# probe (tests/wmma_gate_probe.mojo, which enqueues all
# nine WMMA prefill kernels: the three F2 kernels, the
# three W1 wide-tile kernels, the Beat-It F16 wide
# kernel, the Beat-It Wave 2 F16 big-tile kernel, and
# the Beat-It Wave 4 double-buffered big-tile kernel)
# for gfx1100 with --emit asm,
# then counts v_wmma_* opcodes in the per-kernel .amdgcn
# sidecar files the compiler emits. The gate FAILS when:
#   - the compile fails,
#   - any of the nine WMMA kernels has no sidecar, or
#   - the total v_wmma_* count is zero, or any single
#     kernel's sidecar contains zero.
# On success it prints one WMMA_GATE line per kernel plus
# a PASS line (the diag seam record: artifact identity +
# per-kernel and total counts).
#
# ShellCheck: clean at -S warning (run in the run_tests.sh gate)
# bash -n clean.
set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.." || exit 1

fail() { echo "wmma_gate: FAIL: $*" >&2; exit 1; }

OUT_DIR=$(mktemp -d) || fail "mktemp"
trap 'rm -rf "$OUT_DIR"' EXIT

mojo build --target-accelerator gfx1100 --emit asm \
    -I src tests/wmma_gate_probe.mojo -o "$OUT_DIR/probe.s" \
    || fail "gate probe compile for gfx1100"

total=0
# Sidecars are attributed by CONTENT, never by
# filename: the F16 trio's mangled names share a
# truncated prefix, and a glob's first match is
# whichever file ls sorts first, so filename
# selection can count the wrong kernel (or count a
# duplicate while the real kernel's sidecar sits
# uncounted). For each expected kernel symbol,
# exactly one sidecar may contain it.
attribute() {
    sym=$1
    matches=$(grep -l "$sym" "$OUT_DIR"/*.amdgcn 2>/dev/null)
    nmatch=$(printf '%s\n' "$matches" | grep -c amdgcn)
    [ "$nmatch" -eq 1 ] || fail "sidecar attribution for $sym: expected exactly 1 matching sidecar, found $nmatch: $matches"
    sidecar=$matches
    count=$(grep -c '^[[:space:]]*v_wmma_' "$sidecar")
    echo "WMMA_GATE kernel ${sym} v_wmma count ${count} artifact $(basename "$sidecar")"
    [ "$count" -ge 1 ] || fail "${sym} emitted zero v_wmma instructions"
    total=$((total + count))
}
for shape in q4k q6k q5k; do
    attribute "${shape}_gemm_wmma_kernel"
done
for shape in q4k q6k q5k; do
    attribute "${shape}_gemm_wmma_wide_kernel"
done
# Secondary guard for the F16 trio: exactly three
# sidecars carry the module prefix (the attribution
# above then binds each of the three symbols to
# exactly one of them).
f16_sidecars=$(ls "$OUT_DIR"/*gemm_f16_wmma*.amdgcn 2>/dev/null)
f16_count=$(printf '%s\n' "$f16_sidecars" | grep -c amdgcn)
[ "$f16_count" -eq 3 ] || fail "expected 3 f16 WMMA kernel sidecars, found $f16_count"
for sym in f16_gemm_wmma_wide_kernel f16_gemm_wmma_big_kernel f16_gemm_wmma_big_dbuf_kernel; do
    attribute "$sym"
done
[ "$total" -ge 1 ] || fail "zero v_wmma instructions in the compiled artifact"
echo "WMMA_GATE PASS total v_wmma count ${total} target gfx1100 artifact probe.s + 9 kernel sidecars"
