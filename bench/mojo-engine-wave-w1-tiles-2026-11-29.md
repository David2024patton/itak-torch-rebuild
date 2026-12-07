# Mojo engine Wave W1: wide-tile WMMA prefill (VM landing; card execution pending)

Date: 2026-11-29. Branch `lane/w1-wmma-tiles` (worktree
off `mojo-max-engine` at 88602db), engine version 1.07
(unchanged; the wave adds one flag-gated kernel variant,
no contract change). Landed one feature per commit; NO
push from this lane (the coordinator pushes). Baseline
on the untouched tree: 288 tests green at 88602db (the
GPU-SPEC filing's count, rechecked on a pristine
worktree in this lane; see the final-suite line below).

## Scope, and where the spec lives

The F2 wave note's harvested design note (a), written
at F2's landing and confirmed by its card window: the
F2 kernels stage one 16-row batch tile per wavefront
with no cross-tile reuse beyond LDS, and "if the card
window shows the path winning, the next step is a wider
tile (multiple output tiles per workgroup sharing the
staged A tile), not a rewrite." The card window did
show the path winning (prefill +1.9% at 512 tokens,
+8.3% at 1,022, device proof PASS), and named the wider
tile as the follow-up. This wave is that follow-up.

## The wide shape, and the LDS math

One workgroup of FOUR wavefronts (128 threads) owns a
32x32 output tile: 32 batch rows against 32 output
rows. Per K-step the workgroup stages the 32x16
activation block once and the 16x32 weight block once
(the weights dequantized in-kernel with the F2 element
helpers), held as four 16x16 f16 LDS tiles: two A
halves (batch rows 0-15 / 16-31) and two B halves
(output rows 0-15 / 16-31, stored [k][out] as the WMMA
B operand requires). Wavefront w computes the 16x16
sub-tile (wm, wn) = (w // 2, w % 2).

LDS budget per workgroup: 4 tiles x 16 x 16 elements x
2 bytes (f16) = 2,048 bytes, against the RDNA3 LDS of
64 KiB per compute unit; LDS is not the occupancy
limiter at this shape, and the accumulator cost is
unchanged from F2 (8 f32 per thread). The host test
pins the figure (wmma_wide_lds_bytes() == 2048).

Why four separate LDS tiles instead of one 32-wide
tile plus loader offsets: every fragment load keeps
F2's exact proven call form (a pointer to one 16x16
tile, tile_row 0, tile_col 0, ldm 16). The
(tile_row, tile_col) offset semantics of the MAX 26.7
RDNA loaders are not recorded in this repo's compiler
probes (the 2026-11-08 probe verified the signatures,
not offset addressing), and this wave rests no
correctness claim on an unrecorded semantic: each
wavefront selects the A and B tile pointers of its
sub-tile.

Expected gain mechanism (REASONING, not a measured
claim): in F2, the workgroup at the next 16 output
rows re-stages the same activation rows, and the
workgroup at the next batch tile re-dequantizes the
same weight tile. In the wide shape every staged A
element feeds two WMMA ops (both output halves) and
every staged B element feeds two (both batch halves),
so staging and dequant work per output element halves,
and the launch count per GEMM drops 4x (one workgroup
per 32x32 tile instead of four per four 16x16 tiles).
Whether that converts to wall-clock speed on the card
is the card window's question; NO speed claim is made
by this wave.

## The five landings (local SHAs; coordinator pushes)

| item | commit | what landed | proof at landing |
| --- | --- | --- | --- |
| 0 | 57fbce1 | Config foundation: EngineConfig flag prefill_wmma_wide appended AFTER the PL-SPEC knobs, env MOJO_ENGINE_PREFILL_WMMA_WIDE, the shared strict parser, load() cross-knob refusal (wide without WMMA refuses mojo_engine_config by name), config_probe print | test_config 19/19 (was 17: +2 W1 tests); probe at process level: default "prefill_wmma_wide False", override with PREFILL_WMMA=1 prints True, WIDE=1 alone refuses by name at exit 2, bad value "yes" refused naming the env var |
| 1 | 9715408 | Wide WMMA GEMM module (kernels/gemm_wmma_wide.mojo): 32x32 tile, 4 wavefronts, split LDS tiles, in-kernel dequant via the F2 element helpers, CPU mirrors that validate the wide shape rules then run the F2 mirrors (the arithmetic is shared; only the device tiling differs), pure helpers + named refusal gemm_wmma_wide_bad_shape; run_tests.sh gains the wide test file and the W1 probe assertions | host tests 6/6: tile/grid arithmetic, wave map, LDS budget pinned at 2,048 B, mirrors EXACT vs the F2 mirrors (rel == 0 asserted) and inside the fp16 bar vs the Wave D f32 GEMM twins at batch 16/17/32/33/64 for all three shapes, named refusals; a scratch gfx1100 compile of the three wide kernels counts 1 v_wmma_f32_16x16x16_f16 per kernel |
| 2 | b6bcdd0 | THE TRAP 2 GATE, extended: tests/wmma_gate_probe.mojo enqueues all six WMMA kernels; tests/wmma_disasm_gate.sh counts v_wmma_* per kernel sidecar for all six (the narrow matcher excludes wide sidecars) | gate PASS: q4k 1, q6k 1, q5k 1, q4k_wide 1, q6k_wide 1, q5k_wide 1, total 6 v_wmma_f32_16x16x16_f16 |
| 3 | 311e4bd | Wiring: gpu_layer_check_prefill_wmma_wide validator (the F2 checks plus batch >= WMMA_WIDE_MIN_BATCH = 32, refusing gpu_layer_prefill_wmma_unsupported by name); wide dispatch branch in _gemm_u8_buf_batch ahead of the F2 branch; prefill_wmma_wide threaded through _proj_layer_buf_batch, gpu_layer_step_batch_cfg, GpuGlimmerModel (plus a gpu_model_bad_shape guard: wide requires wmma), generate_main (all phases and the spec construction), serve_main | gpu_prefill_vm 5/5 (was 4, +1 validator test: coverage at batch 32/33/64/1022, refusals for F32, off-step cols, zero batch, and batches 16 and 31); generate_main and serve_main build clean for gfx1100 |
| 4 | (see git log) | Card proof file: tests/server_proof_wmma_wide.mojo, the F2 proof's two-gate structure at wide-tile batches 32/33/64 | builds clean for gfx1100; runs only in the card window (below) |

FINAL SUITE LINE: NO full-suite run was taken on this lane tree; the per-landing lines above are the only host evidence, and the integrated-tree suite at 3e796ab (host suite 464/464) is recorded in bench/mojo-engine-wave-p2-draftspeed-2026-11-29.md.

Correctness bar, stated once for the whole wave (the
F2 qualification, unchanged): the wide WMMA path
consumes f16-rounded operands, so it is NOT
bit-identical to the f32 GEMM path and does not claim
the GEMV family's rel <= 1e-4 class against the f32
twins. Its bar is two-level: (a) host mirrors vs the
Wave D GEMM CPU twins at the fp16 class, rel <= 5e-3
(measured inside the bar at batch 16/17/32/33/64 for
all three shapes), and vs the F2 mirrors EXACTLY (the
tiling changes no arithmetic, so any drift is a defect
by construction); (b) on the card, device kernels vs
the mirrors at rel <= 1e-4 / cosine >= 0.999999, with
the device-vs-f32-twin figure printed for the record
(server_proof_wmma_wide, PENDING). With either flag
off, prefill is launch-for-launch the pre-W1 tree
(trailing defaulted parameters everywhere; the wide
branch is consulted only when both flags are on).

One behavioral rule worth stating plainly: under
MOJO_ENGINE_PREFILL_WMMA_WIDE, a prefill batch below
32 tokens refuses BY NAME at the first projection
(gpu_layer_prefill_wmma_unsupported) instead of
silently running the F2 kernels. The batched prefill
route admits prompts from 16 tokens, so an operator
who enables both flags accepts that 16-31 token
prompts refuse; the error text names the remedy (drop
WIDE). This is the engine's no-silent-fallback law
applied to a variant selector.

## Card execution: PENDING (stated plainly)

No card window was taken for this wave; card proof is
a separate later window, scripted below. Consequences,
all explicit:

- No speed numbers exist for the wide path. Nothing in
  this wave is claimed faster than anything.
- tests/server_proof_wmma_wide.mojo has NOT run on the
  card: device-vs-mirror agreement (gate M) and the
  printed f32-twin figures (gate F) are unverified on
  device. The sub-tile store map is proven on host only
  by the shared F2 fragment map (wmma_c_row / wmma_c_col
  are F2's, reused unchanged) and the mirror identity;
  its numeric verdict on device is the card proof's.
- The end-to-end prefill check (production prefill()
  seam, wide vs F2 vs flags-off token streams on the
  fixture model) has NOT run; it belongs to the same
  window.
- The golden check did NOT run (it only runs on the
  card).
- The flags stay OFF by default. Promotion waits on
  the card window under the phase-lock discipline.

### Card window script (for the coordinator's window)

Under the standard window discipline (phase lock,
restart policy pinned during drain, tenants restored
and verified after, port 8080 left as found), staged
from the integrated commit:

1. Baseline gate on the staged tree, flags off:
   teacher-forced 8/8, runner golden PASS, timing
   verdict OK (the F1-A strict standard).
2. Device proof: `mojo run -I src
   tests/server_proof_wmma_wide.mojo` must print
   WMMA_WIDE_PROOF PASS (gate M rel <= 1e-4 / cosine
   >= 0.999999 at batches 32/33/64, all three shapes;
   gate F printed, expected at the fp16 class).
3. Prefill identity at the fp16 class: runner prefill
   with MOJO_ENGINE_PREFILL_WMMA=1
   MOJO_ENGINE_PREFILL_WMMA_WIDE=1; the final hidden
   row's argmax must match the F2 run and the flags-off
   run at 512 and 1,022 tokens, every rep (the F2
   window's values were 101305 at 512 and 108158 at
   1,022); hidden-row sums may differ by the declared
   f16 rounding only.
4. A/B timings, same session, interleaved arms, median
   of the timing proof's reps: flags off vs F2
   (PREFILL_WMMA=1) vs wide (both flags), prefill at
   512 and 1,022 tokens; decode loop median recorded
   for each arm (must be unchanged; the batched route
   is prefill-only). The comparison that matters is
   wide vs F2: F2 measured 30.74 tok/s at 512 and
   31.85 tok/s at 1,022 in its window; same-session F2
   numbers rule, not the filed ones.
5. Small-batch refusal spot check: a 16-token prompt
   under both flags must refuse by name
   (gpu_layer_prefill_wmma_unsupported) and a 16-token
   prompt under PREFILL_WMMA alone must run.
6. Golden gate under the wide flags, then restore and
   verify tenants as usual.

## Closeout

Defaults unchanged everywhere; the tree with the flags
off is launch-for-launch the pre-W1 tree. Relational
map refreshed in this same landing (PL-W1 added:
INVENTORY / NODES / WIRES W101 / DIAGRAM / MAP).
Remaining for this wave, in order: the card window
(server_proof_wmma_wide, the three-arm prefill A/B at
512 and 1,022 tokens, the small-batch refusal spot
check, the golden gate), then any default promotion
decision, recorded in DECISIONS.md if taken. A 64-row
tile (8 wavefronts, 4,096 B LDS) is the named next
widening if the 32-row tile wins on the card; it is
NOT built here.

## Card window: W1 tile A/B (2026-11-30)

VERIFIED_GPU_EXECUTION on the RX 7900 XTX (gfx1100),
integrated tree at 3e796ab, staged by git archive with
the archive sha256 verified before building; runbook
discipline as in the other 2026-11-30 windows (restore
verified: 8091 / 18098 / 8095 all 200, 8080 left down,
VRAM 25,707,089,920 B, lock free). Raw logs:
~/gpu-windows-2026-11-30/out4/ on the server. Timings
are the per-phase-process timing proof (see the
2026-11-30 card windows note), median of 3 reps per
shape, all three arms in this one session.

Baseline gate: teacher-forced 8/8, runner golden PASS
(the runner's prefill phase then hit the known MAX
allocator fragmentation refusal after printing its
golden verdict; recorded in the card windows note).

1. Device proof (tests/server_proof_wmma_wide.mojo):
   WMMA_WIDE_PROOF PASS. Gate M (wide vs its CPU
   mirrors) rel at or below 7.6e-08 at batches 32, 33,
   64 for Q4_K, Q5_K, Q6_K (bar 1e-4); gate F (wide vs
   the f32 twin) rel at or below 3.1e-4, cosine at or
   above 0.99999998 (fp16 class, bar 5e-3).
2. Three-arm prefill A/B, same session:
   - flags off: 512 tokens 16,943 ms (30.22 tok/s);
     1,022 tokens 34,736 ms (29.42 tok/s); decode
     loop median 27,623 us.
   - F2 (MOJO_ENGINE_PREFILL_WMMA=1): 512 in
     16,657 ms (30.74 tok/s, +1.7 percent vs off);
     1,022 in 32,103 ms (31.84 tok/s, +8.2 percent);
     loop 27,673 us. Reproduces the filed F2 window
     numbers (30.74 / 31.85) almost exactly.
   - WIDE (both flags): 512 in 7,669 ms
     (66.76 tok/s, 2.17x the F2 arm); 1,022 in
     16,124 ms (63.38 tok/s, 1.99x the F2 arm); loop
     27,736 us (decode unchanged, as designed).
   Identity at the declared fp16 class: the final-row
   argmax is identical across all three arms at both
   shapes (301 at 512, 302 at 1,022); hidden_sum for
   the F2 and wide arms is identical to the last bit
   at both shapes and differs from the flags-off arm
   by 7.9e-5 relative at 512 and 6.5e-5 at 1,022,
   the f16 operand rounding the class declares.
3. Small-batch spot check: a 16-token prefill under
   BOTH flags refuses by name:
   gpu_layer_prefill_wmma_unsupported (batch 16 below
   the wide tile's 32 rows, naming the F2-only remedy);
   under MOJO_ENGINE_PREFILL_WMMA alone it runs
   (16 tokens in 1,410 ms, argmax 50147).
4. Golden gate under the wide flags: runner
   GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1.

Verdict: the 32-row wide tile roughly DOUBLES prefill
throughput over the F2 tile at both measured shapes
on the production file, at the declared fp16 identity
class, with decode untouched and the small-batch
boundary refusing by name. It is the strongest
default-on candidate the prefill path has produced;
no default was flipped by this window. Correction of record (2026-12-03, group L10, appended below): the scripted step-3 argmax leg was NOT RUN and is UNVERIFIED; this window proved cross-arm argmax identity under the timing proof's prompt (301 @512 / 302 @1,022), not agreement with the F2 window's recorded 101305 @512 / 108158 @1,022. The PASS above covers the device proof, timings, refusal spot check, and golden gate only. The 64-row
tile named above is now a live question for a future
wave, still not built.

## CORRECTION (2026-12-03, critic cycle 1, group L10): the scripted argmax leg was NOT RUN

The card window script in this filing (step 3) prescribed
that the final hidden row's argmax match the F2 window's
recorded values: 101305 at 512 tokens and 108158 at
1,022. The 2026-11-30 card window section above records
argmax 301 at 512 and 302 at 1,022 and files an overall
PASS, with no reconciliation of the discrepancy against
the scripted values. That silence is corrected here.

The argmax leg AS SCRIPTED was not run: the window never
checked its argmax against 101305 / 108158. What the
window did prove is a different check - cross-arm
identity under the timing proof's prompt (argmax
identical across the flags-off, F2, and wide arms at
both shapes, and the F2 and wide arms' hidden sums
bit-identical). That check stands on its own numbers;
it is not the scripted leg and does not discharge it.

The scripted argmax leg is therefore marked NOT RUN and
UNVERIFIED. It is owed to the next card window, under
the script's bar, before any W1 claim cites the argmax
leg. The window's other legs (device proof gate M/F,
the three-arm timings, the small-batch refusal spot
check, the golden gate) are unaffected by this
correction. The original text above stays as written;
this note is the correction of record.
