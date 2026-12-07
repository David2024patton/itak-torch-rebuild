# Mojo engine: Beat-It Wave 3, the dequantize-once pass (2026-12-01)

Status: COMPLETE (diagnosis, build, A/B window,
promotion, confirmation window, full suite green;
landed - see the landing record in the handback).

Parent filings: bench/mojo-engine-beat-it-prefill-
2026-12-01.md (Wave 1: the dequantize-once route;
prefill 66 -> 136 tok/s) and bench/mojo-engine-beat-
it-prefill2-2026-12-01.md (Wave 2: the big-tile GEMM;
prefill 136 -> 210 tok/s @512, 188 @1,022). Wave 2's
re-ranked suspect list put the dequantize-once pass
itself first: 3.28 ms per FFN gate slot at ~138 GB/s,
roughly 11 ms per layer, against a card whose
streaming rate is ~960 GB/s peak. This wave attacks
that pass. The two levers the Wave 2 filing named:
(a) vectorize the pass toward the card's bandwidth,
or (b) fuse dequantization into the big kernel's B
staging so the F16 scratch round trip disappears.

Base: mojo-max-engine 0e1f40e (the Wave 2 landing).
Host suite at base: 528/528 test files (the settings
probe section of the base run failed on the known
launch-shape issue - the launching shell lacked pixi
on PATH, the exact pre-existing note in the Wave 2
filing; the probe passes under the pixi-on-PATH
shape, re-verified this wave on the landed tree).

## 1. Diagnosis (card microbench, base tree)

Method: a window-local microbench in the Wave 2
construction (3 warmups, 20 back-to-back launches
under one synchronize, host-side millisecond timing,
full-buffer FNV-1a hash readback on every honest
dequant arm), at the FFN gate slot shape (rows
26,624, cols 6,656; 692,224 super-blocks; 177.2M
elements). Traffic accounting counts packed bytes
read + F16 bytes written: 454 MB for Q4_K, 500 MB
for Q6_K, 476 MB for Q5_K. Card window
~/gpu-beatit3-window-2026-12-01/ (diag mode), golden
gate PASS before the legs, restore verified after.
In-window base default re-measure: prefill 211.13
tok/s @512, 188.53 @1,022 (the Wave 2 filed band).

| arm | ms | GB/s | output |
| --- | --- | --- | --- |
| dq_base_q4k (production kernel) | 3.169 | 143 | hash A |
| dq_lds_q4k (header hoist only) | 2.803 | 162 | hash A |
| dq_vec4_q4k (vec4 loads/stores) | 1.478 | 307 | hash A |
| dq_vec8_q4k (8 elems/thread) | 0.864 | 525 | hash A |
| dq_stream_q4k (trivial math, scalar pattern) | 1.678 | 271 | n/a |
| dq_base_q6k | 2.536 | 197 | hash B |
| dq_vec4_q6k | 1.282 | 390 | hash B |
| dq_base_q5k | 3.132 | 152 | hash C |
| dq_vec4_q5k | 1.368 | 348 | hash C |
| f16_copy (708 MB round trip) | 0.864 | 820 | n/a |
| big_alone (Wave 2 GEMM) | 6.544 | n/a | y |
| pair_base (dequant + GEMM) | 9.314 | n/a | y |
| pair_vec4 (vec4 dequant + GEMM) | 7.121 | n/a | y |
| fused_q4k (dequant in B staging) | 8.985 | n/a | y |

Reading:

- Where the base pass's time goes: NOT primarily
  the header re-reads. Hoisting the (d, dmin, scale)
  work into LDS (dq_lds) buys only 1.13x - the
  software f16 conversion loop and the per-element
  scale recompute are real but second-order. The
  first-order cost is the access pattern itself:
  one element per thread per load/store caps the
  pass at ~271 GB/s even with trivial math
  (dq_stream), and the honest scalar kernel sits
  below that at 143-197 GB/s. Widening the per-
  thread work is the lever: vec4 loads/stores reach
  307-390 GB/s, and 8 elements per thread (two vec4
  groups) reaches 525 GB/s on Q4_K - the same wall
  time as copying 708 MB at 820 GB/s, i.e. the pass
  becomes a streaming pass.
- Every honest restructured arm is BIT-IDENTICAL
  to the production kernel over the full slot (the
  FNV hashes match per type). The restructure is a
  pure scheduling change: the (d*scale, dmin*min)
  pair is the head of the element helper's own
  expression, computed once per scale group instead
  of once per element, same f32 multiplies in the
  same order.
- Fusion (lever b) is bit-identical too (the fused
  GEMM's output sample matches to every printed
  digit) and LOSES: 8.985 ms against pair_vec4's
  7.121 ms. The dequant math lands on the B staging
  path the Wave 2 diagnosis already convicted as
  the big kernel's bottleneck (~74% of its time is
  staging rounds), and it is re-paid once per batch
  tile (4x at batch 512) instead of once per slot.
  The scratch round trip it eliminates costs only
  ~0.86 ms at streaming rate. Fusion does not ship;
  the numbers convict it.
- Verdict: lever (a), a vectorized standalone pass,
  in the vec8 shape for all three types (Q6_K keeps
  scalar byte loads for its packed streams - its
  210-byte super-block stride breaks 4-byte
  alignment on odd blocks - with vec4 F16 stores;
  the Q6_K vec4 arm already measures 390 GB/s in
  that shape, and the shipped kernel applies the
  same 8-elements-per-thread grouping).

## 2. What was built

Five commits on lane/beat-it-prefill3 over base
0e1f40e, one feature each:

- C1 (a8fd53a) kernels: the fast kernel family in
  kernels/dequant_f16.mojo (q4k/q6k/q5k_dequant_
  f16_fast_kernel, DEQUANT_F16_FAST_THREADS = 32,
  the per-thread maps as pure functions). Host
  tests hold each type's map to exact 256-element
  coverage (tests/test_dequant_f16_cpu.mojo).
- C2 (1623f1b) config: MOJO_ENGINE_PREFILL_
  DEQUANT_F16_FAST (default off, strict 0/1, _set
  record) in config/prefill.mojo; settings registry
  65 -> 66 knobs (42 behavior / 24 memory; the
  registry docstring's stale count corrected in the
  same pass).
- C3 (fbe3744) route wiring: gpu_layer_check_
  prefill_dequant_f16_fast (the route's coverage
  under its own refusal name), the fast launch
  branch in _gemm_u8_buf_batch composing with
  either GEMM kernel, dqfast=1 on the route's diag
  lines when the fast pass ran; the flag threaded
  through the model and both runners from
  EffectiveFlags; dispatch asks dequant_f16_fast BY
  NAME ahead of big at both shapes, vetoed by the
  dequant opt-out, operator-set fast standing with
  its route. No seeded rows yet (a default config's
  two fast asks stand as loud misses, pinned by
  test).
- C4 (65c184b) device proof: Gate D fast arms in
  tests/server_proof_wmma_f16.mojo - both check
  functions (wide and big GEMM) run the shipped
  fast kernels over the same fixtures and require
  the readback to equal the CPU mirror element for
  element (fast_dequant_exact, ANDed into the
  verdict).
- C5 (8d916f7) promotion: the seeded rows (section
  3 is their evidence), the pairing walker's fast
  branch, the DECISIONS.md entry. Named opt-out:
  MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0 falls back
  to the wave-2 resolution; MOJO_ENGINE_PREFILL_
  DEQUANT_F16=0 blocks the variant with its route.

## 3. Card windows

All windows in ~/gpu-beatit3-window-2026-12-01/ on
the RX 7900 XTX, RUNBOOK discipline (phase lock,
git-archive staging with sha256 verification, the
Glimmer container's restart policy pinned to no
before the drain and restored after, restore
verified after every window: tenants' /health 200
on 8091/18098/8095 - a bare GET / on those services
answers 415 in steady state, their gzip demand, so
/health is the recorded signal - 8080 down as
found, VRAM as found, lock free; the niced CPU
translator probe was never touched). The golden
gate (teacher-forced 8/8 on tests/server_proof_
gpu_generate.mojo) passed on every tree timed.

Diagnosis window (base tree, 2026-12-01): section 1.
Its in-window base default re-measure: 211.13 tok/s
@512, 188.53 @1,022.

A/B window (lane tree at C4, 65c184b; the base
reference re-run in the same window on the base
tree's timing7):

| arm | @512 ms (3 medians) | @512 tok/s | @1,022 ms | @1,022 tok/s |
| --- | --- | --- | --- | --- |
| base tree (timing7) | 2461/2460/2444 | 208.13 | 5463/5477/5484 | 186.60 |
| lane default (wave-2 route) | 2441/2454/2452 | 208.81 | 5463/5471/5449 | 187.08 |
| lane FAST=1 | 2167/2178/2181 | 235.08 | 5141/5132/5167 | 198.79 |

(tok/s from the median of the three invocation
medians.) The fast arm is 1.13x at 512 and 1.06x at
1,022 over the wave-2 default in the same window.
Route lines in the fast arm: 2,496 dequant launches,
2,496 carrying dqfast=1 - the fast pass ran on every
dequantized projection, no silent fallback.

Correctness in the same window:
- Gate D fast arms: WMMA_F16_PROOF PASS with
  fast_dequant_exact True on all 25 proof lines,
  False on none (all three types, both GEMM check
  functions, batches {32, 33, 64, 128, 129} plus
  the 96x130 shape).
- Whole-prefill fingerprint: the timing harness's
  hidden_sum is IDENTICAL across all three arms at
  both shapes (369.1010090652853 at 512,
  99.85849310085177 at 1,022) - the fast arm's
  prefill output matches the wave-2 default's bit
  for bit at the whole-model level, not only at the
  dequant buffer.
- Batch-vs-step route proof (Wave E harness, lane
  tree): WAVE_E_ROUTE_VERDICT PASS.
- Decode no-regression (dedicated spot runs, same
  window): loop median 27,158 us (36.82 tok/s)
  default vs 27,334 us (36.58 tok/s) fast; the
  10-sample lists overlap throughout, both
  harnesses' verdicts are OK, and the generated
  token lists are identical (the golden stream) -
  decode unchanged within the harness's noise (the
  wave-2 filing's band discussion applies: the
  untouched path reads 36.5-37.6 across windows).

Incidents, disclosed: the A/B driver's first two
launches aborted on staging-name errors in the
driver itself (a golden-gate source filename and a
route-proof filename that do not exist in the tree;
both fixed to the tree's real harnesses,
server_proof_gpu_generate.mojo and server_proof_
wave_e_prefill_route.mojo, and the golden gate's
hard check aligned to the teacher-forced 8/8 line
that harness prints). A third launch's timing legs
failed instantly on a driver bug (the rep loop's
`set --` clobbered the env-argument list; the runs
never started) and a fourth, superseded launch was
stopped mid-flight once the bug was understood;
tenants were restored and verified after every
abort. The timing sets were then re-run clean in a
timing-only window (mode ab2) whose driver carries
both fixes; the numbers above are from that window
and the same day's route/decode legs. The driver's
summary extraction also greps a verdict-line shape
the harness does not print, so the window status
shows empty median fields; every number above was
extracted from the harness logs themselves
(W123_PREFILL lines), which are complete.

Confirmation window (promoted tree, 8d916f7,
fresh binaries built from the staged tree - the
stale-binary trap avoided by deleting the previous
window's build directory before staging):
- Golden gate PASS on the promoted tree.
- No-env default: 2,174/2,180/2,167 ms at 512
  (median 2,174 ms, 235.51 tok/s) and
  5,172/5,177/5,178 ms at 1,022 (median 5,177 ms,
  197.41 tok/s); resolved dq=1 big=1 fast=1 with
  dqfast on all 2,496 dequant launches. The
  promotion reproduces the A/B fast arm (235.08 /
  198.79) as the plain default.
- Named opt-out (FAST=0): resolved dq=1 big=1
  fast=0; 1,022 reads 5,497/5,471/5,458 ms (median
  5,471 ms, 186.80 tok/s - the wave-2 band); at 512
  the first rep died on a transient HIP out-of-
  memory (the previous process's VRAM not yet
  released when the next launched; the run's own
  log shows 15.96 GB free but fragmented) and the
  surviving reps read 2,457 and 2,809 ms - the
  clean rep sits on the wave-2 default's number
  (208.81 tok/s = 2,452 ms), the second is a noisy
  high rep; the opt-out's identity is not in doubt
  (its resolved flags and the 1,022 set both read
  exactly the wave-2 route).
- Batch-vs-step route proof on the promoted tree:
  WAVE_E_ROUTE_VERDICT PASS.
- Decode spot at the promoted default: verdict OK;
  step median 25,490 us with logits 1,508 us and
  argmax 276 us itemized separately by this
  harness, a full-loop equivalent of ~27.3 ms per
  token (~36.7 tok/s), inside the filed band.
- Restore verified: /health 200 on 8091, 18098 and
  8095 (the Glimmer container's model loaded and
  listening; its bare / answers 415 as in steady
  state), 8080 down as found, restart policy back
  to unless-stopped, lock free. VRAM after restore
  25,155,059,712 B against 25,706,885,120 B as
  found: all tenants healthy with models loaded;
  the ~0.55 GB delta is the tenants' lazy
  allocations not yet re-taken (the chat and embed
  services allocate on demand), recorded as read,
  not explained away.

## 4. Remaining gap and next suspect

Side by side, the campaign so far (prefill tok/s,
RX 7900 XTX, Glimmer Q4_K_M):

| state | @512 | @1,022 |
| --- | --- | --- |
| pre-Beat-It default (2026-11-30) | 66.34 | 62.51 |
| wave 1 (dequantize-once) | 135.56 | 116.83 |
| wave 2 (big tile) | 210.18 | 188.18 |
| wave 3 (fast dequant), confirmed default | 235.51 | 197.41 |
| llama.cpp bar (2026-12-01 head-to-head, neutral shape) | 840 | not measured at 1,022 in that filing |
| fork bar (same filing) | 931.92 | not measured at 1,022 in that filing |

The gap to llama.cpp's pp512 bar is ~4.2x at 512 (995.99 / 235.51, llama-bench pp512, bench/baseline-session-2026-11-06.md leg 1(a)); the head-to-head's 840 figure is a 433-token server timing, not a 512 bar. The gap to the fork's 931.92 (@433-token prompt, server timings) is ~4.0x at unmatched shape. What
wave 3 changed in the per-layer budget at 512: the
layer now costs ~41.8 ms; the dequant share fell
from ~11 ms to roughly ~4 ms blended (0.86 ms at
the Q4 gate slot shape, up to ~1.3 ms at the slower
types' shapes), and the pair measurement says the
dequant pass is no longer the first-order term.

Next suspects, re-ranked by the same arithmetic:
1. The big GEMM's staging path. Wave 2 measured
   ~74 percent of the big kernel's time in staging
   even after the tile grew; the kernel is the
   largest single block left (~30 ms of the ~42 ms
   layer at 512 by subtraction). Double-buffered
   staging (prefetch the next K-tile while the
   current one multiplies) is the named lever, with
   the wave-2 stub experiment (116.9 TFLOP/s with
   staging hoisted out) as the ceiling evidence.
2. Host round trips (~6 percent at 512 in wave 2's
   accounting) and attention (5.6 percent at 512,
   growing with context) - second-order at 512,
   first-order at long context; the 1,022 gain this
   wave (1.06x against 1.13x at 512) already hints
   the balance shifting toward them as prompts
   grow.
3. The dequant pass once more, only if the GEMM
   work lands: at 525 GB/s (Q4_K vec8) against the
   820 GB/s copy ceiling there is ~1.6x left in the
   pass itself, worth ~1-2 ms per layer after
   suspect 1 - not before.

Status: LANDED (see the landing record in the
handback; remote head and suite counts there).
