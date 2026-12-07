# Wave P2 - draft-path speed: block projections + argmax finishes

Date: 2026-11-29. Branch: lane/p2-draft-speed, based on
mojo-max-engine at 88602db (the GPU-SPEC filing). Host-side
build only: no server contact, no GPU execution, no pushes.
Every device claim below is compile-gated for gfx1100 and
host-proven where a host proof exists; the speed numbers
are ESTIMATES with reasoning, and the re-measure window
that replaces them is specified at the end.

## Why

The GPU-SPEC wave landed the device speculative path
correct but slow: ~17x slower than plain decode on the
card (GENERATE_MS 12,209 / 12,452 / 14,548 vs plain 720 /
762 for the same 16 tokens). Its wave note named the
cause: launch chains and host round trips in the draft's
per-row GEMV path, not math. This wave executes the two
named follow-ups in expected-value order: (1) batch the
draft's per-row projections into block GEMM calls; (2)
cut per-round host downloads to what the walk consumes.

## Baseline and suite accounting

Baseline: 288 host tests green at 88602db (the GPU-SPEC
lane's filed result: 285 main-phase + 3 diag-phase).
This lane's pre-work re-run at that tree confirmed both
compile gates PASS and 50 tests across the first 9
files green before the run was stood down (five-plus
sibling lanes were running suites concurrently on the
shared VM; load average peaked at 22-28 on 1.5 shared
CPUs). Per-commit gates below are the affected-surface
runs; the load-bearing check is the full suite over the
final lane tree, assembled from two runs after a
runtime restart killed the first mid-flight: the suite
run proper (both compile gates PASS - WMMA 3,
GPU_SPEC 9 kernels + runner build - and 184 main-phase
tests across 28 files, 0 failed) plus a remainder run
of exactly the 20 unfinished files (116 tests, 0
failed), the diag phase (test_diag with the seam on,
3/3), the config-probe defaults case (all P2-relevant
defaults verified False/unchanged), and the engine
hello (mojo-engine 1.07). FINAL: 303 tests green
(300 main + 3 diag), 0 failed, 0 skipped - baseline
288 + 15 new (9 block-projection + 6 argmax); grows,
never shrinks.

## What changed, per commit

### P2-1 (d712d39) - the block projection route + host twin (pure internal restructure)

New module src/spec/dflash_block_proj.mojo: the pure
route contract for projecting a whole resident block
through one draft slot.

- dflash_block_route(name, type_id, rows, cols): "gemm"
  for Q4_K / Q5_K / Q6_K / F32 when cols % 256 == 0 (the
  batch GEMM family's own validator shape), except Q4_K
  with odd rows (the K1 GEMM's workgroup geometry needs
  even rows); "verify" for F16 (the batch GEMM refuses
  F16 by name - the verify class is its only batched
  path), F32 off the 256 step, and Q4_K odd rows.
  Refusals: spec_dflash_block_shape (K-quant cols off
  the 256 step - no route can run it; the old per-row
  GEMV would have silently truncated the row - and
  non-positive shapes), spec_dflash_unsupported_dtype
  (mirrors the CPU draft_proj name set),
  spec_dflash_bad_shape (input length mismatch).
- dflash_block_chunks(batch): the verify route's split
  into chunks of at most VERIFY_T_CAP (8) rows - the
  draft block is 16 rows, wider than the verify class's
  compiled register capacity, so the GEMM route is
  primary and verify is the chunked fallback.
- dflash_block_proj_cpu: the host twin. GEMM route calls
  the GEMM CPU twins; verify route calls
  verify_gemv_cpu_typed per chunk.

Identity evidence: tests/test_dflash_block_proj.mojo,
9/9 green standalone. The GEMM twins and the verify twin
both delegate per row to the same GEMV CPU twins the
per-row path (draft_proj) calls, so the twin is
BIT-IDENTICAL to the per-row chain by construction -
stronger than this wave's fp16-class bar. The tests pin
it per dtype (Q4_K even and odd rows, Q5_K, Q6_K, F32 on
both routes, F16) at batches 1 / 3 / 8 / 9 / 16, plus
the route table and the named refusals. The device
kernels behind the twins carry the family's own parity
bars, compile-gated here and card-proven in the
re-measure window.

### P2-2 (bf3789a) - the draft forward goes block on device (pure internal restructure)

src/spec/gpu_dflash_model.mojo: _proj_rows and its
per-row _proj/_gemv_u8/_gemv_f32 chain are replaced by
_proj_block, which dispatches on the CPU slot's storage
to _block_proj_u8 / _block_proj_f32 - the device form of
the P2-1 route:

- GEMM route: model/gpu_layer_batch's own batch GEMM
  launchers (_gemm_u8_buf_batch / _gemm_f32_buf_batch)
  at the engine's configured tiled threshold
  (DEFAULT_GEMM_TILED_MIN_BATCH). One launch per
  projection instead of rows x (slice copy + GEMV +
  place copy).
- Verify route: the small-T verify class in chunks of
  at most VERIFY_T_CAP rows, staged through range
  copies (kv_row_copy_kernel at explicit offsets - a
  multi-row range is the same kernel call with a larger
  count); pooled chunk outputs are released after the
  copy out.

Every call site moved: forward Q / K / V / out / gate /
up / down per layer, inject K / V per layer, the fc
conditioning projection in _fuse_device, and the output
head. The WMMA arm of the GEMM route is threaded from
the runner's EXISTING prefill WMMA flag
(MOJO_ENGINE_PREFILL_WMMA, default OFF, unchanged):
DeviceDflashModel.build and
DeviceDflashSpeculator.open_device gain a wmma
parameter (default False) and generate_main's GPU+spec
arm passes config.prefill_wmma. No new flag; no default
flipped. F32 slots always take the scalar GEMM (the
WMMA family has no F32 kernel - the batch layer's own
rule).

What did NOT move: the embedding row gather and
inject's per-position cache assembly still copy per row
(they assemble from per-token / per-layer pieces, not
projections); the draft cache insert copies are bounded
by committed rows per round. Named here as the
remaining copy chains.

Gate evidence: full runner build for gfx1100 green
(0 errors); test_gpu_dflash_vm 5/5; test_spec_session
5/5 (the speculative token-identity host proof passes
unchanged - the draft's math is the same math; only its
launch shape changed).

### P2-3 (e56f7f9) - the device row argmax (new kernel, compile-gated)

New module src/spec/gpu_argmax.mojo: one workgroup per
row reduces a resident [rows][row_len] block to one
Int32 index per row.

- argmax_better(av, ai, bv, bi) is the combine, built to
  be a TOTAL ORDER with spec_argmax_row's exact rules:
  greater value wins; ties go to the smaller index; a
  NaN at index 0 is absorbing (it wins against
  everything - the host scan's poison behavior, where a
  leading NaN makes every later comparison false and
  the answer stays 0); a NaN anywhere else never wins.
  Because the combine is a total order, any reduction
  grouping - the kernel's strided fold plus shared-
  memory tree, or the host fold at any stride - returns
  the scan's winner. Index -1 is the empty sentinel and
  loses to every real candidate.
- row_argmax_kernel: ARGMAX_THREADS (256) threads fold
  the row strided, then a shared-memory tree reduces;
  the sentinel guard keeps empty lanes out of real
  slots. row_argmax_device launches it and downloads
  one Int32 per row. Refusal: spec_argmax_bad_shape.

Identity evidence: tests/test_gpu_argmax_vm.mojo, 6/6
green: the host fold equals spec_argmax_row at strides
1 / 3 / 32 / 256 on LCG rows at awkward lengths,
planted ties (lowest id wins), NaN at 0 (answer 0), NaN
mid-row (never wins), all-NaN, -inf heads,
single-element rows, and the named refusals. The
kernel is added to the GPU-SPEC compile gate's probe:
sidecars 8 -> 9, GPU_SPEC_GATE PASS (9 kernels,
gfx1100, runner build included).

### P2-4 (d235743) - the draft propose finishes on device (behavior-preserving finish swap)

DeviceDflashModel's forward is split at the logits
buffer: _forward_block_logits_buf is the resident core;
forward_block_device keeps its exact GPU-SPEC behavior
(core + full download); forward_block_argmax_device is
core + row_argmax_device. DeviceDflashSpeculator.
propose_block now takes the argmax finish (row k + 1 is
the draft token for block position k + 1 - the same row
semantics the host argmax read). propose_sampled keeps
the full-logits path through _forward_logits: sampling
consumes whole distributions. The DraftSource trait is
untouched; Medusa and other sources are unaffected.

Transfer removed: the draft logits download,
[16][vocab] f32 = 12,931,072 bytes (vocab 202,048) plus
its queue synchronize, per propose_block call. Now: 16
Int32 = 64 bytes. Safe because greedy propose consumed
only the per-row argmax of those logits, and the device
argmax is proven equal to the host scan (P2-3).

### P2-5 (ccf4107) - the verify finish + greedy session go argmax (behavior-preserving finish swap)

spec/gpu_verify.mojo: verify_logits_device is factored
into _verify_logits_buf_device (the resident chain:
final norm, verify-class head, scale/softcap finish)
plus the two finishes - the original full download
(unchanged) and verify_logits_argmax_device (device
argmax). model/gpu_model.mojo: forward_block_
capturing_device is factored the same way (shared core
_forward_block_capturing_device_core) with
forward_block_capturing_argmax_device beside it.
spec/gpu_session.mojo: greedy begin() and round() use
the argmax finish - begin's pending draw is the last
chunk's last-row device argmax; round's targets come
from the device argmax directly into correct_greedy.
Sampled begin/round keep the full-logits path.

Transfer removed: the verify logits download,
[T][vocab] f32 = 4.04 MB at T=5 to 6.47 MB at T=8, plus
its queue synchronize, per greedy round (and per begin
chunk). Now: T Int32 = 20-28 bytes. Safe because the
greedy walk consumed only the per-row target argmaxes
of those logits.

Kept, with reasons: the captures download
([layers][T][hidden], ~0.7-1.1 MB per round) -
note_captures' staging contract consumes all T rows
before the walk runs; splitting it into a deferred
capture API is a named follow-up, not this wave. The
verify forward's per-layer host crossings (inside
gpu_layer_step_verify) - a fully resident verify
forward is its own wave. cache_position_device is a
host-side counter, no transfer.

Documented divergence: the device session's greedy
shape now differs from the CPU session's (which reads
targets off downloaded logits). Token identity is
preserved by the argmax equality proof; the session
header names it.

Gate evidence (P2-4 + P2-5): test_gpu_dflash_vm 5/5,
test_gpu_verify_vm 4/4, test_gpu_spec_session_vm 6/6
over the final tree. One standalone runner build
attempt over the final tree died mid-compile with no
error record under peak sibling-lane contention; the
compile gate inside the final full suite re-ran that
build and PASSED (GPU_SPEC_GATE PASS, 9 kernels +
runner build, over the final tree).

### P2-6 - this note + the relational map refresh

PL-SPEC's inventory entry and wire W93 record the P2
restructure; PL-SPEC stays LIVE (the device path was
already live; this wave changes its speed shape, not
its status).

## Transfers removed - the round, before and after

Per greedy round at depth 4 (T=5), draft block 16:

| transfer | before | after |
| --- | --- | --- |
| draft logits download (propose) | 12.94 MB + sync | 64 B |
| verify logits download (round) | 4.04 MB + sync | 20 B |
| draft slice/place copies | ~1,120 launches per forward | 0 (GEMM route) |
| draft projection launches | ~430 GEMVs + ~430 allocs | ~37 GEMMs (7 x 5 layers + fc + head) |

(Launch counts: 35 layer projections + fc + head per
16-row forward; the per-row form ran rows x (1 GEMV +
2 copies) plus a fresh output allocation per row.)

## Expected gain - ESTIMATE, not a measurement

Reasoning: the GPU-SPEC window measured ~12.2-14.5 s
per 16-token spec generate against ~0.72 s plain. The
draft forward ran ~16x more launches than the verify
forward's per-layer chain and moved ~13 MB through a
synchronizing download per round; the verify added its
own ~4-6.5 MB synchronizing download. This wave removes
essentially all draft-side launch overhead (about 37
launches per forward, no per-row copies or allocations
on the GEMM route) and both synchronizing downloads.
What remains per round: the verify forward's 52
per-layer host crossings (each layer step uploads and
downloads hidden rows), the captures download, and the
draft's remaining fixed launches.

Estimate: speculative decode improves from ~17x slower
than plain to roughly 3-6x slower than plain on the
same fixture - a 3-5x cut in round time - with the
verify forward's host crossings becoming the dominant
remaining cost. Whether speculation goes net-positive
depends on acceptance at depth (0.4286 measured) and
that remaining verify cost; the re-measure window
below replaces this estimate with numbers.

## Card re-measure window (the script for the later run)

Mirror GPU-SPEC window 5 exactly; only the staged tree
and the comparison baseline change.

1. Stage from the INTEGRATED mojo-max-engine commit
   carrying this wave (after the parent integrates the
   lane): git archive the commit, sha256-verify the
   staged tree against the archive before any build.
2. RUNBOOK discipline: phase lock held for the whole
   window; deploy-glimmer-llama-1 restart policy pinned
   to `no` BEFORE any drain and restored to
   unless-stopped after; cortex core containers
   (cortex-cortex-1, cortex-cortex-surrealdb-1) never
   stopped; tenant health baseline is the containers
   (cortex-embed 8091, cortex-chat 18098, container
   Glimmer 8095, all 200); port 8080 stays DOWN as found.
3. Env: MOJO_ENGINE_CONTEXT_LEN=4096,
   MOJO_ENGINE_SPEC_DFLASH=1,
   MOJO_ENGINE_SPEC_VERIFY_MIN_T=1 (the window-5 tail
   band setting), draft path and fixture identical to
   window 5.
4. Legs: plain baseline first (golden first-8 +
   the exact 16-token stream), then spec x3.
5. Success: GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1,
   spec TOKENS identical to the plain stream (lossless),
   SPEC_ROUNDS / SPEC_PROPOSED / SPEC_ACCEPTED recorded,
   GENERATE_MS compared against window 5's spec legs
   (12,209 / 12,452 / 14,548) and plain (720 / 762).
   Also record one leg with MOJO_ENGINE_PREFILL_WMMA=1
   to price the WMMA arm of the draft's GEMM route.
6. Restore verified before lock release: tenant health
   200s, 8080 = 000/down, VRAM back to ~25.16 GB,
   restart policy restored, phase lock free. File the
   results as a new section in this note.

## Named follow-ups (not this wave)

- Deferred-capture split: stage only the accepted
  prefix's captures instead of downloading all T rows.
- A fully resident verify forward (kills the 52
  per-layer host crossings; the biggest remaining cost).
- The batch path's shared rope span race (sibling lane
  owns it; this wave did not touch the batch rope path -
  the verify path already uses private position buffers).
- VERIFY_T_CAP vs the 16-row draft block: if a wider
  verify class is ever compiled, the verify route's
  chunking shrinks; the GEMM route already covers the
  production shapes.

## Card window: P2 re-measure (2026-11-30)

VERIFIED_GPU_EXECUTION on the RX 7900 XTX (gfx1100),
integrated tree at 3e796ab (ten-lane integration, host
suite 464/464), staged by git archive with the archive
sha256 verified before building. The window ran under
the runbook: phase lock held, deploy-glimmer-llama-1
restart policy pinned to no before the drain and
restored after, Cortex core containers untouched, host
production Glimmer on 8080 left down as found. Restore
verified after the window: 8091 / 18098 / container
8095 all 200, restart policy unless-stopped, VRAM back
to 25,707,040,768 B used, phase lock free. Raw logs:
~/gpu-windows-2026-11-30/out2/ on the server. Method
mirrors GPU-SPEC window 5 exactly (context 4096,
SPEC_VERIFY_MIN_T=1, the same 16-token golden fixture,
plain leg then spec legs).

Baseline gate: teacher-forced 8/8, runner golden PASS.

- Plain leg: GENERATE_MS 777, PREFILL_MS 180,
  GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1 (window 5
  plain: 720 / 762; consistent).
- Spec legs x3 (scalar GEMM draft route):
  GENERATE_MS 5,341 / 5,350 / 6,182; SPEC_ROUNDS 11,
  SPEC_PROPOSED 22, SPEC_ACCEPTED 4, acceptance rate
  0.1818 on every leg; GOLDEN_FIRST8_MATCH 1,
  TEXT_STRICT_OK 1, token stream identical to the
  plain leg on every leg.
- Spec leg with MOJO_ENGINE_PREFILL_WMMA=1 (the WMMA
  draft route): GENERATE_MS 1,988; SPEC_ROUNDS 6,
  SPEC_PROPOSED 21, SPEC_ACCEPTED 9, acceptance rate
  0.4286; golden PASS, token stream identical.

Against window 5's spec legs (12,209 / 12,452 /
14,548 ms, rounds 6, proposed 21, accepted 9, rate
0.4286): the WMMA-arm leg reproduces window 5's
acceptance walk exactly and cuts generate time 6.1x
to 7.3x. The scalar-route legs cut it 2.3x but walk a
different acceptance path (11 rounds, 4 accepted):
the two draft routes' numerics diverge enough on this
fixture to change which draft rows the target accepts,
while the verified output stays lossless-identical on
every leg. Verdict: P2's restructure is correct and
lossless on the card, and with the WMMA draft route
the spec path is now about 2.6x slower than plain
(1,988 ms vs 777 ms for 16 tokens), better than the
wave's estimated 3-6x band (2.6x against a 3x
optimistic edge); the
scalar route at about 7x slower sits outside it.
Speculation is still NOT net-positive on this fixture;
the remaining cost is the verify forward's per-layer
host crossings, as this note's follow-up list already
names. No flag defaults changed.
