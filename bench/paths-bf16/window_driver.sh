#!/usr/bin/env bash
# window_driver.sh - Pathways Stage 1 card stage window
# (2026-12-02). Runs ON ubuntu-server, inside the phase
# lock, against the staged tree whose STAGED_COMMIT must
# match EXPECTED. Builds the paths proof + the generate
# runner, runs the filed legs in order, and leaves every
# log in OUT for foreground extraction by the caller.
# Tenant drain/restore is the CALLER's job (this script
# assumes a drained card and verifies VRAM headroom
# before the first leg).
#
# Usage: window_driver.sh EXPECTED_SHA STAGE_DIR OUT_DIR
set -u

EXPECTED="${1:?expected sha}"
STAGE="${2:?stage dir}"
OUT="${3:?out dir}"
mkdir -p "$OUT"

fail() { echo "window_driver: FAIL: $*" | tee "$OUT/DRIVER_FAIL.txt"; exit 1; }

[ -f "$STAGE/STAGED_COMMIT" ] || fail "STAGED_COMMIT missing in $STAGE"
STAMP=$(cat "$STAGE/STAGED_COMMIT")
[ "$STAMP" = "$EXPECTED" ] || fail "staged $STAMP != expected $EXPECTED"
echo "window_driver: staged commit verified: $STAMP" | tee "$OUT/driver.log"

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud; the telemetry we keep goes to OUR collector
# on this host (OTLP/HTTP), never a vendor's.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
export OTEL_EXPORTER_OTLP_ENDPOINT="${OTEL_EXPORTER_OTLP_ENDPOINT:-http://127.0.0.1:4318}"

ENGINE="$STAGE/mojo-engine"
cd "$ENGINE" || fail "cannot cd $ENGINE"
PIXI="$HOME/mojo-probe/pixi/bin/pixi"
[ -x "$PIXI" ] || fail "pixi missing at $PIXI"

echo "== pixi install ==" >> "$OUT/driver.log"
"$PIXI" install >> "$OUT/build.log" 2>&1 || fail "pixi install"

echo "== build proof ==" >> "$OUT/driver.log"
"$PIXI" run mojo build --target-accelerator gfx1100 -I src \
    tests/server_proof_paths_bf16.mojo -o "$OUT/proof" >> "$OUT/build.log" 2>&1 \
    || fail "build proof"
echo "== build runner ==" >> "$OUT/driver.log"
"$PIXI" run mojo build --target-accelerator gfx1100 -I src \
    src/runner/generate_main.mojo -o "$OUT/runner" >> "$OUT/build.log" 2>&1 \
    || fail "build runner"

# Witness: sysfs busy + VRAM at ~0.5 s for the whole
# window (RUNBOOK Trap 1). Power reads empty on this
# card by standing record; not sampled.
WIT="$OUT/witness.log"
(
    while :; do
        busy=$(cat /sys/class/drm/card2/device/gpu_busy_percent 2>/dev/null || echo "?")
        vram=$(cat /sys/class/drm/card2/device/mem_info_vram_used 2>/dev/null || echo "?")
        echo "$(date -u +%FT%TZ) busy=$busy vram_used=$vram" >> "$WIT"
        sleep 0.5
    done
) &
WITPID=$!
trap 'kill $WITPID 2>/dev/null' EXIT

VRAM_USED=$(cat /sys/class/drm/card2/device/mem_info_vram_used 2>/dev/null || echo unknown)
[ "$VRAM_USED" != "unknown" ] || fail "VRAM read failed"
[ "$VRAM_USED" -le 2147483648 ] || fail "VRAM not drained (used=$VRAM_USED)"

FAILED_LEGS=()

run_leg() {
    local name="$1"; shift
    echo "=== leg $name start $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    [ "$rc" -eq 0 ] || FAILED_LEGS+=("$name:$rc")
    echo "=== leg $name exit=$rc end $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    echo "$name exit=$rc"
}

# VRAM headroom gate (the header's promise): refuse
# before the first leg when the card is not drained,
# mirroring bench/mojo/run_k1_race.sh.
used=$(cat /sys/class/drm/card2/device/mem_info_vram_used 2>/dev/null || echo 0)
if [ "${used:-0}" -gt 2147483648 ]; then
    fail "VRAM not drained (used=$used)"
fi

run_leg construct   "$OUT/proof" construct
run_leg construct_one_f32  "$OUT/proof" construct_one f32
run_leg construct_one_bf16 "$OUT/proof" construct_one bf16
run_leg construct_refusal  "$OUT/proof" construct_refusal
run_leg golden_f32  "$OUT/proof" golden f32
run_leg golden_bf16 "$OUT/proof" golden bf16
run_leg fingerprint_f32  "$OUT/proof" fingerprint f32
run_leg fingerprint_bf16 "$OUT/proof" fingerprint bf16
run_leg drift   "$OUT/proof" drift
run_leg codec   "$OUT/proof" codec
run_leg wrap    "$OUT/proof" wrap
run_leg decode_f32_18   "$OUT/proof" decode f32 18
run_leg decode_f32_512  "$OUT/proof" decode f32 512
run_leg decode_f32_2048 "$OUT/proof" decode f32 2048
run_leg decode_bf16_18   "$OUT/proof" decode bf16 18
run_leg decode_bf16_512  "$OUT/proof" decode bf16 512
run_leg decode_bf16_2048 "$OUT/proof" decode bf16 2048
run_leg prefill_f32  "$OUT/proof" prefill f32
run_leg prefill_bf16 "$OUT/proof" prefill bf16

# Supplementary DFlash acceptance: the runner's device
# spec arm. The DRAFT cache is f32 as built (it has no
# dtype route; item 9 files as unmeasured) - these runs
# record acceptance with the TARGET cache at each
# route, draft cache f32 in both. CONTEXT_LEN=8192:
# the draft's device ledger scales with the configured
# context (8.67 GB at 131,072) and at the default
# context it cannot fit the budget remainder after the
# target's reservation (the first window's refusal,
# spec_dflash_device_budget, on both routes); at 8,192
# both the target reservation and the draft ledger
# shrink and the arm runs.
DRAFT=/mnt/models/Muse-Glimmer-30B/dflash-Muse-Glimmer-30B-Q4_K_M.gguf
# SPEC_VERIFY_MIN_T=1: at the compiled default (2) the
# session refuses a T=1 verify at a generate boundary
# (spec_verify_t_out_of_range) - the standing serve-
# layer contract question filed by wave 10, David's
# SPEC_VERIFY_MIN_T call, identical on both routes.
# The proven value 1 (wave 10's legs) lets the arm run;
# no default is changed by setting it here.
run_leg dflash_f32  env MOJO_ENGINE_GPU=1 MOJO_ENGINE_SPEC_DFLASH=1 \
    MOJO_ENGINE_CONTEXT_LEN=8192 MOJO_ENGINE_SPEC_VERIFY_MIN_T=1 \
    MOJO_ENGINE_SPEC_DRAFT_PATH="$DRAFT" "$OUT/runner"
run_leg dflash_bf16 env MOJO_ENGINE_GPU=1 MOJO_ENGINE_SPEC_DFLASH=1 \
    MOJO_ENGINE_CONTEXT_LEN=8192 MOJO_ENGINE_SPEC_VERIFY_MIN_T=1 \
    MOJO_ENGINE_SPEC_DRAFT_PATH="$DRAFT" MOJO_ENGINE_CACHE_DTYPE=bf16 "$OUT/runner"

run_leg needle_56000  "$OUT/proof" needle 56000
run_leg needle_123000 "$OUT/proof" needle 123000

if [ "${#FAILED_LEGS[@]}" -gt 0 ]; then
    echo "window_driver: FAIL legs: ${FAILED_LEGS[*]}" | tee "$OUT/DRIVER_FAIL.txt"
    exit 1
fi
echo "window_driver: all legs passed" | tee -a "$OUT/driver.log"
