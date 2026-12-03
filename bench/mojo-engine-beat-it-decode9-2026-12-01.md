# Beat-It Wave 9: plain decode, priced; the gate/up pair re-routed (2026-12-01)

Waves 1-8 took prefill from 65.28 to 468.86 tok/s at
512 tokens. This wave changes target, per the marching
order: plain decode, where the filed head-to-head
(bench/mojo-engine-head-to-head-2026-12-01.md) put the
engine at 37.51 tok/s against llama's plain 43.62 on
the same Glimmer Q4_K_M file and card, a gap of about
14 percent. Decode is a memory race: each token reads
the full weight set once (16.76 GB against the card's
~960 GB/s), so the ceiling for any engine on this file
is ~57 tok/s and the gap lives in how close the step
gets to the wire.

## The order for this wave

1. Re-price one full decode step on the card at the
   promoted defaults: a per-stage cost table for a
   single token, reconciled to the measured step
   total, with an achieved-bandwidth figure per GEMV
   class against the ~960 GB/s wire.
2. Attack the measured leader with one modular
   change, in the wave pattern: one module, a knob,
   a named dispatch variant, a named opt-out that
   reads back the wave-8 route.
3. The correctness bar: golden gate PASS on every
   timed tree, and generated tokens identical across
   arms. A variant that cannot hold token identity is
   a numerics change and belongs on David's desk.

## The diagnosis: one decode step, priced

New instrument: tests/server_proof_decode_price9.mojo
(committed with this wave). It builds the model
exactly as the campaign timing harness does, at the
resolved production flags (gemv_vdr=1, fuse_gate_up=1,
fuse_qkv=1, fuse_qkv_mixed_v=1, gemv_wave32=0), then
prices the resident production loop's wall split and
every stage of one step at the production helpers in
model/gpu_layer.mojo. Stage prices are amortized
medians (back-to-back enqueues between two syncs);
whole-layer prices are single enqueue+sync shots and
read high against the pipelined step, as filed below.
Diagnosis window: pristine archive of the wave-8 head
(ce11c7b) plus the pricing harness, hash-verified;
golden gate PASS before any leg.

The wall, on the pricing harness's own resident loop:
26,772 us per token (37.35 tok/s), of which the host
enqueue of one step is 1,378 us and the host argmax
183 us. The campaign surface (timing13, same window)
read step 24,975 + logits 1,498 + argmax 183 = 26,667
us per token, 37.50 tok/s, golden first-8 match. The
two surfaces agree; the harness's step/logits split
differs from timing13's because step_device is
asynchronous (its wall is enqueue; the completion
lands in the logits download), which the harness
prints under those names.

Per-layer stage table (us, amortized medians; layer 0
is a sliding layer, layer 3 a global NoPE layer):

| stage | layer 0 | layer 3 |
| --- | ---: | ---: |
| input RMSNorm | 10 | 10 |
| QKV (fused launch) | 28 | 25 |
| Q norm / K norm | 4 / 4 | 5 / 5 |
| rope Q / K | 4 / 4 | 0 / 0 |
| KV append (enqueue) | 1 | 1 |
| attention at 18 stored | 18 | 17 |
| attention gate | 4 | 4 |
| out projection (Q4_K) | 19 | 16 |
| post-attention norm | 9 | 10 |
| residual adds (x2) | 8 | 8 |
| FFN norm | 10 | 10 |
| gate/up (fused launch) | 189 | 192 |
| gate/up (separate VDR pair) | 173 | 161 |
| SwiGLU | 4 | 4 |
| down projection (Q6_K) | 151 | 156 |
| stage sum (fused route) | 467 | 463 |
| whole layer, single-shot | 558 | 563 |

Step accounting at the fused route: embed 15 us +
39 sliding x 467 + 13 global x 463 = 24,247 us of
stage time against 26,589 us of measured step+logits
(about 91 percent); the residual is inter-kernel gaps
and sync tails (the single-shot whole-layer reads,
558-563 us against stage sums of 463-467, bracket the
same gap from the other side). The head, whole, is
1,414 us: norm 10, the Q5_K GEMV 1,374, final logit 5,
plus the 142 us logits download in the logits surface.
Crossings: hidden download 23 us, logits download
142 us, hidden upload 27 us, a bare sync at the
median's rounding floor. The host is not the wall:
1,378 us of enqueue against a 26.6 ms step.

GEMV bandwidth (amortized, per launch class):

| GEMV | bytes | GB/s | of wire |
| --- | ---: | ---: | ---: |
| gate (Q4_K, separate) | 74,760,192 | 850-912 | 88-95% |
| up (Q4_K, separate) | 74,760,192 | 850-946 | 88-99% |
| Q (Q4_K) | 15,335,424 | 807 | 84% |
| out (Q4_K) | 15,335,424 | 807-959 | 84-100% |
| down (Q6_K) | 109,025,280 | 699-722 | 73-75% |
| head (Q5_K) | 924,571,648 | 673 | 70% |
| head, base kernel | 924,571,648 | 650 | 68% |
| K (Q4_K, 256 rows) | 958,464 | 160 | launch-bound |
| V (Q6_K, 256 rows) | 1,397,760 | 200-233 | launch-bound |

Three facts chose the lever:

1. The big Q4_K GEMVs already run at the wire
   (850-946 GB/s). There is nothing left in them.
2. The F1-B fused gate/up launch, priced against the
   VDR kernels it predates, LOSES to the two separate
   launches it replaced: 189-192 us per layer against
   161-173 us for the separate pair. The fusion's
   evidence (Wave F1-B, +3.8/+2.8 percent) was measured
   against the pre-VDR base kernels; against VDR the
   sign flipped. Deficit: 16-31 us per layer, about
   0.8-1.6 ms per step at stage prices.
3. The two remaining bandwidth laggards are the Q6_K
   down projection (699-722 GB/s on the largest slot,
   109 MB per layer) and the Q5_K head (673 GB/s on
   924.6 MB, once per token). Both kernels are the
   tuning wave's VDR variants already; why they sit
   below the Q4_K line is a hypothesis, not a
   measurement, and a kernel-variant exploration is a
   wave of its own (see Follow-ons).

Attention's depth curve, priced on a scratch cache at
the production split settings (span 512, max 8
splits): 17-18 us per layer at 18 stored positions,
322-348 us at 512, 340-349 us at 2,048. The race
shape (the golden prompt, ~18 stored) is the shallow
end; at serving depths attention grows into a second
FFN block per layer. That is a named follow-on below,
not this wave's lever: at the filed race shape it is
3.9 percent of the layer, and every restructure of it
touches the summation-order question that is already
on David's desk from wave 7.

CPU side of the pair (the CPU-then-GPU law): the
stage class with CPU twins is the GEMV family. The
twins are sequential correctness mirrors, timed by
tests/host_timing_decode_cpu9.mojo on this VM (a
shared cell; read the figures as the twins' scalar
floor, not a tuned CPU number): Q4_K at the Q shape
(4,096 x 6,656) 899,649 us (0.017 GB/s); Q4_K at the
gate shape (19,968 x 6,656) 4,584,133 us (0.016 GB/s);
Q6_K at the K/V shape (256 x 6,656) 4,557 us
(0.31 GB/s, a launch-scale slot); Q5_K at the head
shape (202,048 x 6,656, one rep) 4,298,768 us
(0.22 GB/s). Against the card's 673-946 GB/s on the
same shapes, the pair is five orders of magnitude
wide; that is the expected shape for scalar
correctness twins against a tuned GPU kernel, and it
is why the twins' role in this repo is proof, not
serving. A full CPU step is not re-measured: the
translator
floor study's ~230-250 s per CPU forward step on this
file, built on these same twins, stands as the filed
whole-step CPU side. Stages without CPU twins
(norms, rope, attention, the sampler, crossings) are
named here as having no CPU timing pair; the dispatch
change itself is host logic, proven by the host suite.

## The lever taken: the pair, re-routed by evidence

The change is a route selection, not a kernel: no
kernel's arithmetic changed, and both routes were
already in the tree and golden-clean.

- C1 (81fda8d): the pricing instruments above.
- C2 (1d504dd): config/kernels.mojo's KernelsKnobs
  gains fuse_gate_up_set, recorded by load_kernels
  when either layer (env or settings file) supplies
  MOJO_ENGINE_FUSE_GATE_UP - the prefill module's _set
  pattern carried to this flag, so dispatch can tell
  an operator's explicit choice from the default. The
  knob was already in the settings registry; the
  registry count is unchanged at 70.
- C3 (801a3d9): dispatch/table.mojo gains the variant
  gate_up_separate_vdr at decode.ffn_pair, seeded with
  this wave's pricing citation; apply_dispatch asks
  for it BY NAME before the plain pair ask, and a hit
  turns fuse_gate_up off. An operator who explicitly
  set MOJO_ENGINE_FUSE_GATE_UP=1 has opted out by
  name: the variant is never asked and the pair
  resolves exactly as before this wave. The F1-B fused
  row stays in the table as the fallback story an
  operator table without the new row reproduces.
- C3b (bf3ffc9): the pairing walker
  (tests/test_dispatch_pairing.mojo) switches on every
  seeded variant by name; it learned the new variant
  in its card-only class (identity False: the variant
  selects between two device routes, so its proof is
  the card window's golden gate and token stream), and
  the row's tolerance text names that proof. Caught by
  the walker's own gate during this wave's first suite
  run; the fix is host-side only.
- C1b (7a556e1): the CPU timing program's FFN shape
  corrected to the file's real width (19,968, from the
  diagnosis byte counts).

## The proofs

Host suite: 592 tests run, 592 passed, 0 failed on
the final tree (the wave-8 tree's 590 plus this wave's
two new tests), with every config probe section green
including the settings probe, ending in the runner's
own PASS line (test_dispatch 54 tests including the
new opt-out test; test_config_kernels 3 including the
_set record test; test_dispatch_pairing 2 including
the new variant's walker branch).

Card A/B window (base ce11c7b, lane 801a3d9; staging
hash-verified, golden gate PASS on both trees, drain
and restore per the runbook; restore verified:
8091/18098/8095 health 200, 8080 down as found and
left down, phase lock free). Decode arms, timing13,
fresh process per arm:

| arm | step us | logits us | loop us | tok/s |
| --- | ---: | ---: | ---: | ---: |
| base default r1 | 25,053 | 1,495 | 26,800 | 37.31 |
| base default r2 | 25,195 | 1,495 | 26,942 | 37.12 |
| lane default r1 | 24,985 | 1,490 | 26,680 | 37.48 |
| lane default r2 | 25,012 | 1,474 | 26,675 | 37.49 |
| lane opt-out (FUSE_GATE_UP=1) | 25,208 | 1,511 | 26,928 | 37.14 |

Generated tokens identical on every arm:
[13796, 26, 1573, 373, 290, 2167, 26899, 1212, 6996,
310, 11698, 341], golden first-8 match on every arm.
The opt-out arm sits with the base arms (37.14
against 37.12-37.31), which attributes the lane's
delta to the route and nothing else. The A/B staged
801a3d9; C3b changed only the row's tolerance string
(read by no code path) and a test file, so the arms
cover the final tree's behavior exactly.

The lane tree's own pricing read in the same window
(flags fuse_gate_up=0, as resolved): the pair now
prices as the separate route, 174 us (layer 0) and
165 us (layer 3) against the fused 189/192 in the
diagnosis, and the stage sums fall to 449/436 us.

The realized win is +0.27 tok/s, about +0.7 percent -
smaller than the stage price promised, and filed as
small, the wave-8 shape: most of the fused launch's
stage deficit is absorbed by the step's inter-kernel
gaps in the real chain, and the separate pair pays
one extra launch per layer back into the same gaps.
What survives is consistent across both reps, with
no rep overlapping the fused cluster. Promoted
default after wave 9: plain decode 37.48 tok/s on
this harness (wave-8 default: 37.21 same-window;
filed baseline 37.51).

Prefill no-regression spots, same window, both trees
at their defaults: base 471.45 at 512 and 410.77 at
1,022; lane 468.86 at 512 and 408.80 at 1,022; the
hidden fingerprints are bit-identical between trees
at both shapes (369.1010090652853 at 512,
99.85849310085177 at 1,022), as they must be - the
lever has no prefill path. Against the standing
468.86 / 409.46: the lane reads the 512 figure
exactly and the 1,022 figure 0.16 percent under,
inside the window's own spread (the base tree read
0.32 percent over standing in the same window).

## Follow-ons the pricing named (not built)

- The Q6_K down projection at 699-722 GB/s: the
  largest single stage in the step (151-156 us per
  layer, 109 MB). A variant exploration in the
  wave-8 microbench idiom (prefetch scheduling inside
  the block loop is the bit-identical candidate;
  anything that regroups the per-row sum is a
  numerics change for David's desk).
- The Q5_K head at 673 GB/s (1,374 us per token).
  Same shape of question, once per token.
- Decode attention at depth: 322-348 us per layer at
  512 stored against 17-18 at the race shape. The
  split settings (span 512, max 8) leave the card
  nearly idle at moderate depths (32 blocks at 512
  stored); a decode-attention dispatch site, or a
  split-span default change, is a defaults decision
  beyond this wave's grant, and the partials
  restructure remains David's wave-7 question.
- The small stages sum to roughly 65 us per layer
  (about 3.4 ms per step) of launch-latency-bound
  work. The fused-residual norm that would cut into
  it is already on David's desk from the MAX adoption
  program (the gate-exception decision).

## Caveats and standing gaps

- The pricing harness's first run carried two
  instrument bugs (a ns/us factor in the pricer
  formulas, and the whole-layer pricer's KV position,
  refused by name gpu_kv_out_of_order_position);
  both were fixed in the lane and the diagnosis
  re-run clean before any number here was read. The
  first run's timing13 baseline (37.50, golden match)
  stands as a second baseline rep.
- The pricing harness's wall split is a single
  process's medians; its lane-tree wall spot in the
  A/B window (27,021 us) reads noisier than the
  timing13 arms and is not used for the verdict.
- Telemetry: the standing named gap carries forward
  unchanged - the engine has no OpenTelemetry
  exporter; this wave's modules route their verdicts
  through src/diag.mojo and the dispatch decision
  record, as waves 7 and 8 did. No new module was
  added; the lever lives in the existing config and
  dispatch modules.
- The translator CPU probe (PID 1451579 in the
  brief) had completed on its own before the
  diagnosis window (its results_256.txt and dumps
  present in ~/tf-floor-run/); it was never touched,
  and no tenant outside the runbook drain list was
  touched in either window.
- One environmental note for the host suite: it must
  run with the pixi bin directory on PATH under
  `pixi run` (two of its gates shell out to bare
  `mojo` and `pixi` respectively). Run the other way,
  the settings config probe fails leg A in about a
  second on tool resolution, not on the tree; the
  base tree read 590/590 on the TestSuite tally under
  the first invocation and the settings probe passes
  standalone under the correct one.

## Where decode stands

Plain decode at the promoted default: 37.48 tok/s on
the campaign harness (shallow-depth shape), against
llama plain's 43.62 at its filed shape. The remaining
gap, at this shape, is no longer in the Q4_K GEMVs
(they are at the wire) or in host crossings (1.4 ms of
enqueue in a 26.6 ms step): it is the Q6_K and Q5_K
bandwidth classes, the small-stage launch gaps, and -
at real serving depths - the attention curve above.
Prefill stands where wave 8 left it: 468.86 at 512,
409.46 at 1,022.

## CORRECTION (2026-12-03, critic cycle 1, group L47): the 37.48 margin carries two provenances and is provisional

This filing's headline and promotion text measure the
promoted decode figure, 37.48 tok/s, against the filed
baseline of 37.51 tok/s. That baseline did not come from
this wave's window: 37.51 is the plain-decode figure
from the 2026-12-01 head-to-head baseline window
(bench/mojo-engine-head-to-head-2026-12-01.md), a
different session. This window's own base arms, in the
A/B table above, read 37.31 and 37.12 tok/s and never
reproduced 37.51.

Both provenances, carried side by side from here on:
baseline of record 37.51 tok/s (head-to-head window,
2026-12-01); this window's base arms 37.31 / 37.12
tok/s; this window's lane arms 37.48 / 37.49 tok/s.
The same-window margin is +0.17 to +0.37 tok/s across
the rep pairings (the filed +0.27 sits inside that
range, computed against the base arms' mean).

The promotion margin is marked PROVISIONAL until a
same-window pair - base and lane arms in one window,
at the production shape, with the margin computed only
from that window's numbers - is filed. The route
attribution itself is unaffected: the opt-out arm sat
with the base cluster in this window, and tokens were
identical on every arm. The original text above stays
as written; this note is the correction of record.
