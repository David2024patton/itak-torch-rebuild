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
#   - a sidecar's content does not name the kernel it
#     is counted for (attribution by the embedded .name,
#     never by filename alone; see the attribution note
#     at the counting loops), or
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
# filename alone. The compiler emits no source-level
# kernel names in the sidecars: each .amdgcn carries
# exactly one kernel whose HSA metadata names it
# (.name: <mangled stem>), and the filename is
# probe_<that stem>.amdgcn. Attribution therefore
# binds content to claim: a sidecar counts only when
# its embedded .name matches the expected mangled
# stem pattern for the kernel AND its filename stem
# ends with that same .name (a copied or renamed
# sidecar, whose content names another kernel,
# fails). The F16 trio's three kernels share one
# mangled stem modulo the trailing content hash, so
# no name distinguishes them in the artifacts; the
# trio is attributed as a set: exactly three
# sidecars, three DISTINCT .name values, each
# counted on its own instructions. Landing
# reconciliation (cycle-2 C over B): the G227
# package move (kernels into kernels/gemm/) changed
# the emitted .name stems: the plain kernels now
# carry gemm_wmma_<shape>_ stems, and the three
# wide kernels share ONE stem (gemm_wmma_wide_q...)
# modulo the trailing content hash, so the wide
# trio is attributed as a set exactly like the F16
# trio. Attribution stays by content (.name),
# never by filename alone.
kernel_name() {
    grep -m1 '^[[:space:]]*\.name:' "$1" | sed 's/.*\.name:[[:space:]]*//;s/[[:space:]]*$//'
}
count_sidecar() {
    # $1 = sidecar file, $2 = display name
    name=$(kernel_name "$1")
    stem=$(basename "$1" .amdgcn)
    case "$stem" in
        *"$name") ;;
        *) fail "sidecar $1 content names kernel '$name', which its filename stem '$stem' does not carry" ;;
    esac
    count=$(grep -c '^[[:space:]]*v_wmma_' "$1")
    echo "WMMA_GATE kernel $2 v_wmma count ${count} artifact $(basename "$1")"
    [ "$count" -ge 1 ] || fail "$2 emitted zero v_wmma instructions"
    total=$((total + count))
}
attribute() {
    # $1 = display name, $2 = mangled-stem fragment
    # the kernel's .name must contain
    disp=$1
    frag=$2
    found=""
    foundn=0
    for f in "$OUT_DIR"/*.amdgcn; do
        n=$(kernel_name "$f")
        case "$n" in
            *"$frag"*) found=$f; foundn=$((foundn + 1)) ;;
        esac
    done
    [ "$foundn" -eq 1 ] || fail "sidecar attribution for $disp: expected exactly 1 sidecar whose .name carries '$frag', found $foundn"
    count_sidecar "$found" "$disp"
}
for shape in q4k q6k q5k; do
    attribute "${shape}_gemm_wmma_kernel" "gemm_wmma_${shape}_"
done
wide_sidecars=""
wide_count=0
for f in "$OUT_DIR"/*.amdgcn; do
    n=$(kernel_name "$f")
    case "$n" in
        *gemm_wmma_wide_*) wide_sidecars="$wide_sidecars $f"; wide_count=$((wide_count + 1)) ;;
    esac
done
[ "$wide_count" -eq 3 ] || fail "expected 3 wide WMMA kernel sidecars, found $wide_count"
wide_names=""
for sidecar in $wide_sidecars; do
    n=$(kernel_name "$sidecar")
    case " $wide_names " in
        *" $n "*) fail "wide WMMA sidecars carry a duplicate kernel name '$n': the trio is not three distinct kernels" ;;
    esac
    wide_names="$wide_names $n"
    count_sidecar "$sidecar" "gemm_wmma_wide (q4k/q6k/q5k trio member $n)"
done
f16_sidecars=""
f16_count=0
for f in "$OUT_DIR"/*.amdgcn; do
    n=$(kernel_name "$f")
    case "$n" in
        *gemm_f16_wmma*) f16_sidecars="$f16_sidecars $f"; f16_count=$((f16_count + 1)) ;;
    esac
done
[ "$f16_count" -eq 3 ] || fail "expected 3 f16 WMMA kernel sidecars, found $f16_count"
f16_names=""
for sidecar in $f16_sidecars; do
    n=$(kernel_name "$sidecar")
    case " $f16_names " in
        *" $n "*) fail "f16 WMMA sidecars carry a duplicate kernel name '$n': the trio is not three distinct kernels" ;;
    esac
    f16_names="$f16_names $n"
    count_sidecar "$sidecar" "f16_gemm_wmma (wide/big/dbuf trio member $n)"
done
[ "$total" -ge 1 ] || fail "zero v_wmma instructions in the compiled artifact"
echo "WMMA_GATE PASS total v_wmma count ${total} target gfx1100 artifact probe.s + 9 kernel sidecars"
