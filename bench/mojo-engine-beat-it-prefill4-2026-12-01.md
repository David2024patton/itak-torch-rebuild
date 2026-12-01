# Mojo engine: Beat-It Wave 4, the double-buffered GEMM (2026-12-01)

Status: COMPLETE (diagnosis, build, A/B window,
promotion, confirmation window, full suite green;
landed - see the landing record in the handback).

Parent filings: bench/mojo-engine-beat-it-prefill-
2026-12-01.md (Wave 1: the dequantize-once route;
prefill 66 -> 136 tok/s), bench/mojo-engine-beat-
it-prefill2-2026-12-01.md (Wave 2: the big-tile GEMM;
prefill 136 -> 210 tok/s @512, 188 @1,022) and
bench/mojo-engine-beat-it-prefill3-2026-12-01.md
(Wave 3: the vectorized dequant pass; prefill 210 ->
235.62 tok/s @512, 197.41 @1,022). Wave 3's re-ranked
suspect list put the big GEMM's staging path first:
about 30 ms of the roughly 42 ms layer at 512 tokens,
against the wave-2 stub evidence (staging hoisted out
of the K loop, the same WMMA schedule runs at about
117 TFLOP/s). This wave attacks the staging schedule
itself: while the WMMA math works on one K step's
staged tiles, the next K step's tiles load into an
alternate LDS buffer (double buffering, or
ping-pong). The schedule shape was read from
upstream's AMD matmul family (modular/modular at
0308bd2, max/kernels/src/linalg/matmul/gpu/amd/) to
learn how it is supposed to work, per the project's
open-source law; no upstream text is in this tree,
and upstream's tuning tables are mi355-only and do
not transfer to gfx1100.

Base: mojo-max-engine d56b7ee (the Wave 3 landing).
Host suite at base: green (Wave 3 filing).

## 1. Diagnosis (card microbench, lane tree)

Standalone microbench of the big GEMM at the real
FFN gate shape (rows 26,624, cols 6,656, batch 512)
and the Q-projection shape (rows 4,096), fixtures
and timing shape identical to the Wave 2 microbench
(3 warmup launches, 20 launches under one
synchronize, per-launch ms; checksum = sum of the
first 8 output elements). Arms: the production
wave-2 big kernel, the wave-4 double-buffered
kernel, and a staging-stub ceiling arm (the big
geometry with staging hoisted out of the K loop:
the step-0 tiles are staged once and reused; timing
only, wrong product by construction).

| arm | gate 26,624 ms | gate TFLOP/s | Q 4,096 ms | Q TFLOP/s | checksum |
| --- | --- | --- | --- | --- | --- |
| big (wave 2) | 6.577 | 27.59 | 1.358 | 20.56 | 28.06396484375 |
| dbuf (wave 4) | 4.167 | 43.54 | 0.725 | 38.53 | 28.06396484375 |
| stub (no staging) | 1.670 | 108.65 | 0.275 | 101.35 | 3980.4375 (wrong) |

Reading: at the gate shape the big kernel spends
6.58 - 1.67 = 4.91 ms of its 6.58 ms on staging
exposure (about 75 percent). The double-buffered
kernel leaves 4.17 - 1.67 = 2.50 ms exposed: about
half of the staging cost is hidden behind the math.
The honest arms' checksums are bit-identical (and
equal to the Wave 2 fixture's recorded checksum):
the schedule change did not move a single output
bit at this shape. Kernel-level gains: 1.58x at the
gate shape, 1.87x at the Q shape (the Q shape's
tiles are staging-bound harder, so it gains more).

## 2. What was built

Five commits on lane/beat-it-prefill4:

- C1 (kernels): f16_gemm_wmma_big_dbuf_kernel in
  src/kernels/gemm_f16_wmma.mojo. The big kernel's
  geometry (128x64 output tile, K-tile 16, one
  128-thread workgroup, each wavefront a 64x32
  quadrant, 8 WMMA per K step), its operands, its
  staging values, its fragment map, its store
  epilogue, and its K-order f32 accumulation are
  unchanged. What changes is only the schedule:
  the two operand buffers become two LDS buffer
  sets in ONE allocation each (A 2 x 2,048 F16,
  B 2 x 1,024 F16, 12 KB total); the prologue
  stages K step 0 into set 0; each step issues the
  NEXT step's global loads into registers first
  (the staging groups are fixed by thread id: A
  groups tid, tid+128, tid+256, tid+384; B groups
  tid, tid+128), runs the current step's WMMA out
  of the current set, stores the held loads into
  the alternate set, and crosses ONE barrier (the
  big kernel crosses two per step). Host mirror
  f16_gemm_wmma_big_dbuf_cpu delegates to the
  shared accumulation (there is one accumulation
  to mirror); host tests hold it EXACTLY against
  the F2 mirrors at the big test's shapes plus the
  dbuf LDS shape rule (24 tiles, 12,288 bytes).
  The Trap 2 gate enqueues nine WMMA kernels and
  requires three F16 sidecars; the dbuf sidecar
  carries 8 v_wmma (gate total 23).
- C2 (config): MOJO_ENGINE_PREFILL_DEQUANT_F16_
  DBUF, off by default, strict 0/1 spellings, _set
  record; settings registry 66 -> 67 knobs
  (43 behavior / 24 memory; the flag steers future
  launches and sizes nothing).
- C3 (wiring): gpu_layer_check_prefill_dequant_
  f16_dbuf (the big kernel's coverage under its
  own refusal name, gpu_layer_prefill_dequant_
  f16_dbuf_unsupported); the layer launches the
  dbuf kernel ahead of the big launch when the
  flag stands, composing with either dequant pass
  (route diag line "gemm resident dequant f16
  wmma big dbuf"); model and both runners thread
  the flag from EffectiveFlags. Dispatch:
  VARIANT_DEQUANT_F16_DBUF is asked BY NAME ahead
  of dequant_f16_fast and dequant_f16_big at both
  prefill shapes, only when no opt-out stands; an
  explicit DEQUANT_F16=0 or DEQUANT_F16_BIG=0
  vetoes it (it never engages without its route
  or its kernel), and an operator-set dbuf stands
  with both. No seeded rows yet at C3: a default
  config's two dbuf asks stood as loud misses,
  pinned by test.
- C4 (proof): tests/server_proof_wmma_f16.mojo
  gains check_shape_dbuf - Gate D (wave-1 and
  fast dequant buffers bit-exact vs the CPU
  mirrors) and Gate M (mirror rel <= 1e-4, cosine
  >= 0.999999, f32-twin rel <= 5e-3) at the big
  kernel's batch set {32, 33, 64, 128, 129} rows
  32 for all three types, plus rows 96 x batch
  130, ANDed into the WMMA_F16_PROOF verdict.
- C5 (promotion): the seeded rows, the DECISIONS
  entry, and the dispatch/pairing test flips (see
  section 3).

CPU-then-GPU order was kept throughout: host
mirror and config/dispatch tests first, the
disassembly gate second, device gates third, the
full-model windows last.

## 3. Card windows

All windows in ~/gpu-beatit4-window-2026-12-01/ on
the RX 7900 XTX, RUNBOOK discipline (phase lock,
git-archive staging with sha256 verification -
stamp plus five file hashes - the Glimmer
container's restart policy pinned to no before the
drain and restored after, entry baseline healthy
before any drain, restore after the lock is
released after every window; the tenant health
signal is /health 200 on 8091/18098/8095, 8080
down as found under David's keep-down order, the
niced CPU translator probe never touched). The
golden gate (TEACHER_FORCED_GPU 8/8 on
tests/server_proof_gpu_generate.mojo) passed on
every tree timed; every timing set's warm phase
also read golden_first8_match 1 with verdict OK.

Diagnosis window (lane tree at C4, c8152f0):
section 1, plus WMMA_F16_PROOF PASS with all 16
dbuf lines (Gate M mirror rel 4.5e-08 to 6.6e-08
across the three types at batch 32 - the same
values the big kernel's own lines print against
the shared mirror, i.e. the two kernels' device
outputs agree with the mirror identically) and
Gate D exact on every line (dequant_exact and
fast_dequant_exact True throughout, False on
none).

A/B window (same tree; medians of 3 per-rep
processes, phase-split invocation, one model
build per process):

| arm | @512 reps ms | @512 tok/s | @1,022 reps ms | @1,022 tok/s |
| --- | --- | --- | --- | --- |
| default (wave-3 route) | 2152/2158/2166 | 237.26 | 5128/5154/5172 | 198.29 |
| DBUF=1 | 1743/1745/1745 | 293.41 | 4490/4506/4510 | 226.81 |

The dbuf arm is 1.24x at 512 and 1.14x at 1,022
over the wave-3 default in the same window (the
default arm re-read 237.26/198.29 against the
wave-3 confirmation's 235.62/197.41, so the
window is calibrated). Route lines in the dbuf
arm: 416 of 416 projections on the dbuf kernel,
all 416 carrying dqfast=1 - the fast pass and the
dbuf kernel composed on every projection, no
silent fallback. The correctness bar this wave
claims is the STRONG one: double-buffering
preserves accumulation order, and the proof is
the whole-prefill hidden fingerprint IDENTICAL
across arms at both shapes (369.1010090652853 at
512, 99.85849310085177 at 1,022 - the wave-3
default's own values), plus token-identical
golden output. Batch-vs-step route proof PASS
(WAVE_E_ROUTE_VERDICT). Decode spots: 36.75
(default) vs 36.77 (dbuf) tok/s, identical token
streams - no decode regression; decode does not
take this route.

Promotion (C5, d3293b0): DECISIONS.md records the
call. The seeded table carries dequant_f16_dbuf
at both prefill shapes for all three K-quant
types; MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF=0 is
the named opt-out back to the wave-3 resolution
exactly, and BIG=0 / DEQUANT_F16=0 block the
variant. The pairing test walks the new rows
against the dbuf mirror (composed path exactly
equal to the F2 mirror; f32 twins at the fp16
bar).

Confirmation window (promoted tree, binaries
rebuilt from it; medians of 3):

| arm | @512 reps ms | @512 tok/s | @1,022 reps ms | @1,022 tok/s |
| --- | --- | --- | --- | --- |
| default (no env) | 1739/1740/1741 | 294.25 | 4494/4498/4502 | 227.21 |
| DBUF=0 opt-out | 2160/2160/2160 | 237.04 | 5124/5135/5138 | 199.03 |

The promoted default reads the dbuf route on all
416 projections and reproduces the A/B arm within
noise; the opt-out reads the wave-3 route back
exactly (dbuf route lines 0, big 416, dqfast
416). Fingerprints identical in both arms.
WMMA_F16_PROOF PASS and WAVE_E_ROUTE_VERDICT PASS
on the promoted tree; decode spot at the promoted
default 36.96 tok/s.

Host suite: full run on the C4 tree PASS
(run_tests: PASS; 550 TestSuite tests, 0 failed;
the wave's tests were added inside existing
files, so the executed set is the base's), and
the final tree's suite result is recorded with
the landing.

Landing mechanics, recorded: the first replay
push failed at commit creation (HTTP 422, "Tree
SHA does not exist") after 26 minutes in the
321-commit range walk, because the MAX adoption
program's sampler lane was running its own replay
push to the same branch at the same time (the two
runs also share push-state.json). The sampler
lane landed first (remote head d56b7ee ->
4c73c33); this lane then rebased onto 4c73c33.
The rebase touched no code: C1-C5 applied clean,
every card-proven file (the GEMM kernel, the
prefill and settings config, the dispatch table,
the layer and model wiring, DECISIONS.md) is
byte-identical to the trees the windows measured,
and the only conflicts were clerical, in the
relational map (both lanes had independently
taken the next node and wire numbers; the sampler
delegation wire keeps W115, this wave's wires are
W116/W117, and the combined totals are 82 nodes /
117 wires). The sampler lane's own changes are
sampler-side (upstream nn.sampling delegation and
a min_p knob) and do not intersect the prefill
route this filing measures. The rebased tree's
full suite result is recorded with the landing.

Incidents, disclosed:
- The baseline suite run for this lane was killed
  mid-run by a service restart on the authoring
  VM; it was re-run to completion (PASS above).
  Separately, the adoption program's suites shared
  the VM throughout this wave and slowed every
  host run; no result depended on their state.
- The diagnosis window's first timing set used
  the all-in-one timing invocation (several model
  builds in one process): two of three n=512 reps
  died to the known MAX caching-allocator
  fragmentation refusal (HIP out-of-memory with
  most of the cache free in fragments) and the set
  produced no usable medians. The remedy is the
  recorded one - the phase-split invocation, one
  build per process - and the driver was switched
  to it for every later set; all later sets ran
  fail=0. One datum survived the broken set: the
  dbuf arm's 1,022 hidden_sum already read
  99.85849310085177, the fingerprint the A/B
  window later confirmed.
- The first confirmation window ran with the
  window directory's cached pre-promotion timing
  binary (the build cache is keyed on the binary
  file existing), so its "default" arm silently
  read the wave-3 route. The route-line count
  caught it (dbuf=0 at the promoted default); the
  binaries were rebuilt from the promoted tree
  and the window re-run - the confirmation table
  above is the re-run. The build-cache keying is
  the window driver's, unchanged from earlier
  waves; the lesson is recorded here: after a
  promotion, clear the window's bin dir before
  the confirmation window.
- The confirmation re-run's restore verification
  snapshot raced the MAX adoption program's
  sampler window: that window lawfully acquired
  the phase lock after this window released it
  and drained the tenants seconds after this
  window's restore started them, so the snapshot
  shows the containers mid-drain and the lock
  HELD by the sampler window. This window's
  restore itself executed in full (the diag and
  A/B windows' restores verified clean: /health
  200 on 8091/18098/8095, 8080 down, VRAM as
  found, lock free); the sampler window's own
  restore owns the tenant state that follows.

## 4. Remaining gap and next suspect

Prefill at the promoted default: 294.25 tok/s at
512 tokens, 227.21 at 1,022. Against llama's
735-932 at 512 (the head-to-head baseline), the
gap is now about 2.5-3.2x, down from 3.1-4.0x at
the wave's start.

Re-ranked suspects:
1. The non-GEMM share of the layer. At 512 the
   layer costs about 33.5 ms end to end; the
   GEMM's staging exposure is down to about
   2.5 ms of the gate GEMM's 4.17, and the wave-3
   accounting put host round trips near 6 percent
   and attention near 5.6 percent at 512 (growing
   with context). The next wave should re-price
   the whole layer before picking a lever: the
   GEMM is no longer obviously first.
2. Deeper GEMM pipelining, if the re-price keeps
   the GEMM first: three or more buffer sets, a
   K-tile of 32 under double buffering, or a
   128x128 tile - the stub ceiling (about
   109 TFLOP/s against roughly 123 peak) says at
   most about 2.5 ms per gate GEMM remains on
   this lever.
3. Decode GEMV tuning (plain decode 37.51 vs
   llama plain 43.62 in the baseline) and the
   resident verify forward for the draft path
   remain the campaign's queued waves after the
   prefill re-price.
