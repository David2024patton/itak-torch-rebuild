#!/bin/bash
# Interleaved K1 race driver (bench tooling for the Mojo kernel
# test; see bench/mojo-kernel-test-2026-11-07.md). Runs on the
# server: holds the phase lock, clears the card tenants, proves
# VRAM drained, then alternates the wgpu and Mojo arms.
#   K1_BENCH=wgpu|mojo|both   arm selection (default both)
#   REPS=N ITERS=N WARMUP=N   shape of the race (defaults 3/200/20)
set -euo pipefail

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud; the telemetry we keep goes to OUR collector
# on this host (OTLP/HTTP), never a vendor's.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
export OTEL_EXPORTER_OTLP_ENDPOINT="${OTEL_EXPORTER_OTLP_ENDPOINT:-http://127.0.0.1:4318}"
ARM="${K1_BENCH:-both}"
REPS="${REPS:-3}"
ITERS="${ITERS:-200}"
WARMUP="${WARMUP:-20}"
STAGE="$HOME/gpu-mojo-test"
FIX="$STAGE/fixture"
BIN="$STAGE/target/release/examples"
# The drain gate's bar: after the tenants are stopped,
# VRAM used must be at or under this many bytes or the
# card is not drained and the race does not run.
DRAIN_MAX_BYTES=2147483648
export PATH="$HOME/.cargo/bin:$HOME/mojo-probe/pixi/bin:$PATH"
export PIXI_HOME="$HOME/mojo-probe/pixi"
export PIXI_NO_TELEMETRY=1

exec 9>/tmp/itak-phase.lock
echo "race: waiting for phase lock"
flock -w 14400 9
echo "race: phase lock held"

vram_used() { cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1; }

restore() {
  echo "race: restoring tenants"
  docker start cortex-cortex-chat-1 cortex-cortex-embed-1 > /dev/null
  systemctl --user start cortex-embed.service
  sleep 10
  echo "race: VRAM after restore: $(vram_used)"
  systemctl --user is-active cortex-embed.service
  docker ps --format '{{.Names}} {{.Status}}' | grep -E 'cortex-cortex-(chat|embed)-1'
}
trap restore EXIT

echo "race: VRAM before clear: $(vram_used)"
echo "race: stopping tenants (cortex-embed.service, cortex-cortex-chat-1, cortex-cortex-embed-1)"
systemctl --user stop cortex-embed.service
docker stop cortex-cortex-chat-1 cortex-cortex-embed-1 > /dev/null
sleep 5
echo "race: VRAM after clear: $(vram_used)"

# Drain gate: the header's "proves VRAM drained" is this
# check. Over the bar means a tenant (or another holder)
# is still on the card; fail before any fixture or race
# work, and the EXIT trap above restores the tenants.
used="$(vram_used)"
if [ "${used:-0}" -gt "$DRAIN_MAX_BYTES" ]; then
  echo "race: FAIL: VRAM not drained (used=$used)"
  exit 1
fi
echo "race: drain gate PASS (used=$used <= $DRAIN_MAX_BYTES)"

echo "=== fixture dump (wgpu correctness vs CPU reference) ==="
"$BIN/k1_fixture_dump" --out "$FIX" || { echo "race: FAIL: k1_fixture_dump"; exit 1; }
echo "=== k1_check anchor (official harness) ==="
"$BIN/k1_check" || { echo "race: FAIL: k1_check anchor"; exit 1; }

echo "=== mojo correctness run ==="
( cd ~/mojo-probe/probe && MOJO_KERNEL_DEBUG=1 ./k1_gemv "$FIX" --iters 0 )
python3 "$(cd "$(dirname "$0")" && pwd)/compare.py" "$FIX" || { echo "race: FAIL: mojo correctness compare"; exit 1; }

echo "=== mojo compile timing (clean rebuild) ==="
( cd ~/mojo-probe/probe && rm -f k1_gemv && /usr/bin/time -f "mojo build wall: %e s" pixi run mojo build k1_gemv.mojo -o k1_gemv 2>&1 | tail -2 )

echo "=== interleaved race: REPS=$REPS ITERS=$ITERS WARMUP=$WARMUP ARM=$ARM ==="
for rep in $(seq 1 "$REPS"); do
  if [ "$ARM" = "both" ] || [ "$ARM" = "wgpu" ]; then
    echo "--- rep $rep wgpu ---"
    "$BIN/k1_bench" --budget-mib 72 --iters "$ITERS" --warmup "$WARMUP" > "$FIX/wgpu_rep$rep.out" 2>&1 || { echo "race: FAIL: k1_bench rep $rep"; exit 1; }
    grep -q "verdict:" "$FIX/wgpu_rep$rep.out" || { echo "race: FAIL: k1_bench rep $rep produced no verdict line"; exit 1; }
    if grep -q "verdict: BELOW" "$FIX/wgpu_rep$rep.out"; then echo "race: FAIL: k1_bench rep $rep verdict is BELOW the ash trigger"; exit 1; fi
  fi
  if [ "$ARM" = "both" ] || [ "$ARM" = "mojo" ]; then
    echo "--- rep $rep mojo ---"
    ( cd ~/mojo-probe/probe && ./k1_gemv "$FIX" --iters "$ITERS" --warmup "$WARMUP" --out "$FIX/mojo_out_rep$rep.bin" > "$FIX/mojo_rep$rep.out" 2>&1 ) || { echo "race: FAIL: k1_gemv rep $rep"; exit 1; }
    python3 "$(cd "$(dirname "$0")" && pwd)/compare.py" "$FIX" "$FIX/mojo_out_rep$rep.bin" || { echo "race: FAIL: mojo rep $rep compare"; exit 1; }
    if grep -q "REFUSAL" "$FIX/mojo_rep$rep.out"; then echo "race: FAIL: k1_gemv rep $rep refused"; exit 1; fi
    grep -E "MOJO_TIMING" "$FIX/mojo_rep$rep.out" || { echo "race: FAIL: k1_gemv rep $rep produced no timing lines"; exit 1; }
  fi
done
echo "race: done"
