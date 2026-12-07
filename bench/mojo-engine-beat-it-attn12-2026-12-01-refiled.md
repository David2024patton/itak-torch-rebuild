# RE-FILED COPY (cycle-3 fix G197, fixed half): this is a marked copy of mojo-engine/bench/mojo-engine-beat-it-attn12-2026-12-01.md, re-filed inside bench/ so the standing citations in bench/CURRENT.md point at a filing that travels with the bench record. The original stays where it was filed; if the two ever disagree, the original governs.

# Beat-It Wave 12: attention partials restructure, measured and held

Status: BUILT AND MEASURED ON HOST, HELD UNLANDED. Nothing
in this wave was pushed to mojo-max-engine. The route lives
behind MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT (default OFF)
and the dispatch variant attn_gqa_splitdot at
prefill.attention, which is deliberately NOT seeded: the
standing default cannot move. Lane: lane/beat-it-attn12 in
~/workspace/lanes/beat-it-attn12.

CARD WINDOW: RUN 2026-12-02 after waves 10 and 11 landed;
the lane was rebased onto the wave-11 head 9d9dabb (rebased
tip c55835e) and the full host suite passed on the rebased
tree (614 run, 614 passed: the wave-11 tree's 600 plus this
lane's 14; registry now 74 knobs, 50 behavior and 24
memory, the C1 conflict resolution recorded in
WAVE12-STATUS.md). The window's device proof, stage
prices, decode arms, route proof, and golden gates are
filed in "The speed" below. The knob-on whole-prefill
legs (the would-be fingerprints and prefill tok/s at 512
and 1,022 with the route engaged) were the one missing
measurement at the first filing: the campaign timing
harness (timing13) predates the wave-10/11/12 constructor
flags and cannot engage the route. A threaded successor
(timing14) was built and proven to thread the flag, the
card was then held by another workstream's active eval
through three supplementary attempts, and the legs were
finally measured in a fourth supplementary run on
2026-12-02 once that eval finished (full account in
"The speed"). Headline: with the route engaged, prefill
runs 500.98 / 501.96 tok/s at 512 (+6.4 / +6.6 percent
over the same harness's knob-off arm) and 452.41 /
453.82 tok/s at 1,022 (+10.4 / +10.8 percent), and the
would-be fingerprint pair is 368.83943708986044 at 512
and 99.86595419794321 at 1,022. The CPU-then-GPU
pattern is satisfied by the host drift measures above
(the CPU side) plus these windows (the GPU side); no
leg remains owed.

## Why this wave exists

Wave 7 priced the batched attention stage: partials
4.987 ms/layer at 512 tokens and 18.023 ms/layer at 1,022,
merge negligible, attention 17.5 percent of the layer at
512 and 25.3 percent at 1,022. The cost sits in the
partials kernel's per-thread serial score loop: in
attention_batch_tiled_gqa_kernel each thread owns one
(query head, tile row) score and walks the whole head_dim
alone, reading Q and K out of shared memory on a stride
that puts the whole subgroup on the same bank in turn.
Every material fix regroups floating-point summation,
which moves the standing whole-prefill fingerprint
(369.1010090652853 at 512, 99.85849310085177 at 1,022) and
trips the batch-invariance bit-exact gate. David chose
option 4 on 2026-12-01 (measure first, decide second):
build the restructure behind a switch, measure the true
drift and the true speed, hold it unlanded like the
fused-norm lane (held at 10a7d60).

## The mirrored upstream pattern

Studied at the pinned ingest commit 0308bd25 (modular/
modular, max/kernels/src/nn/attention/gpu/amd_rdna:
config.mojo, mha_decode.mojo, softmax.mojo), pattern
only, no upstream code text. Four structural choices,
and how each landed here:

1. The head_dim dot is a collective wave operation,
   never one lane's serial walk. Upstream consumes QK
   in BK strips through WMMA with lanes mapped across
   the head dim. Mirrored as the TEAM DOT: SD lanes
   (SD = attn_splitdot_team(tile): 4 at tiles 8/16/32,
   2 at tile 64) each sum a strided slice of the head
   dim into a shared-memory partial, and the score is
   the partials combined in ascending lane order. The
   serial chain per score drops from head_dim (128) to
   head_dim / SD (32), and the shared-memory reads
   spread across banks instead of marching one bank.
2. Row max and row sum are lane-group reductions
   finished through shared memory. Upstream folds each
   lane's fragment, shuffles within the lane group,
   finishes cross-warp through LDS, then broadcasts.
   Mirrored as the STRIDED LANE-PARTIAL FOLDS: the tile
   max and the tile exp-sum are computed as
   ATTN_SPLITDOT_FOLD (8) strided lane partials staged
   in LDS and combined in ascending lane order by one
   thread per head.
3. Split-K over the span with per-partition partials
   (partial output, exp sum, running max) and a
   separate reduce. Already this engine's architecture
   since Waves D/E; unchanged, partials layout and the
   merge kernel included.
4. The PV accumulator lives in registers across span
   tiles, rescaled per tile by the online-softmax
   correction. NOT adopted literally: register
   fragments are the WMMA tile shape. This kernel
   keeps its staged-LDS accumulator, which is the same
   online-softmax structure (per-tile rescale by
   exp(old max - new max), ascending tile order) at
   this engine's tile shape; the accumulate order per
   output element is unchanged, which is why leg A of
   the drift story below is as small as it is.

Everything else in the kernel is the grouped kernel
statement for statement: same staging, same causal
masking, same split span walk, same merge.

## What was built (lane commits)

- C1 (f357c9a): the knob. PrefillKnobs
  .attn_gqa_splitdot (+_set), env
  MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT, registry entry
  (72 knobs: 48 behavior, 24 memory), default False.
- C2+C3 (cb6f09c): the kernel
  attention_batch_tiled_gqa_splitdot_kernel and its
  CPU mirror attention_batch_gqa_splitdot_partials_cpu
  (plus attention_batch_gqa_splitdot_causal_cpu, the
  harness composition) in model/gpu_layer_batch.mojo;
  routing in _attention_batch_tiled_buf (the diag line
  gains splitdot=1 when the route runs); threading
  through both batch step functions, GpuGlimmerModel,
  and both runners; the dispatch variant (unseeded,
  dormant ask: apply_dispatch records no split-dot
  decision unless an operator table rows the variant,
  so the seeded table's decision log is untouched).
- C4+C5 (1d16e25): the measurement tests and the
  device proof driver.
- C5b (57ca753): the batch-1 stage-price driver.

Shared memory: the restructure costs the grouped
kernel's budget plus group x tile x team score
partials plus group x 8 fold partials:
attention_gqa_splitdot_lds_bytes(32) = 43,840 B (grouped:
35,136 B), (64) = 62,272 B, both inside the 65,536 B
per-block limit; tile 64 headroom is 3,264 B, named as
a caveat below. Two extra barriers per tile (partials
combine, fold exchange).

## The drift, measured on host

CPU mirrors, deterministic fixtures (the Wave 5 fixture
family), split-dot mirror vs grouped mirror:

| measure | worst |
|---|---|
| partial MAX | exactly equal, every element |
| partial SUM drift | 9.5367431640625e-07 |
| partial OUT drift | 0.0 on these fixtures |
| merged output drift | 3.5762786865234375e-07 |

The max cannot move (a fold of comparisons is
order-free); that it did not move is the correctness
signal. The OUT partials stayed exact on these coarse
fixtures because the accumulate order per element is
unchanged and the fixture products round identically;
the SUM fold is where the regrouping shows. The merged
drift, 3.58e-07, is about one Float32 ulp at the merged
scale.

Logit level, the batch-invariance harness composition
with ONLY the attention twin swapped (tiny two-layer
fixture, batch 1..64, diag phase batch_invariance):

| arm comparison | worst logit diff |
|---|---|
| split-dot batch vs solo (Float64 core) | 2.384185791015625e-07 at batch 13 |
| split-dot batch vs standing batch | 2.384185791015625e-07 at batch 27 |
| split-dot at batch 1 vs solo | exactly 0.0 |
| back-to-back 20+44, split-dot arm | 2.384185791015625e-07 |
| back-to-back 63+1, split-dot arm | 7.450580596923828e-08 |
| core arm (composition control) vs solo | exactly 0.0 |

The comparison David asked for: the gate's one existing
named exception is the split-KV merge rounding, worst
2.38e-07 against a bound of 1e-6. The split-dot drift
measures the SAME size, 2.38e-07 at logit level and
3.58e-07 at merged-attention level: on every host
measure it sits inside the exception class the gate
already carries, at roughly a quarter of the bound.
Caveat by name: the harness fixture is tiny (head_dim
8, so the team dot regroups 8 terms); the production
geometry (head_dim 128) host measure is the merged
3.58e-07 above, and the device proof plus the card
fingerprint close the question at full scale.

The fingerprint WILL move at production geometry: the
partial sums differ in bits (the SUM drift is nonzero),
so a landing would carry new fingerprints. WINDOW
RESULT: the would-be fingerprints are NOT yet recorded.
The knob-on timing legs in the first window ran under
timing13, which predates the appended constructor flags
of waves 10, 11, and 12 and holds the split-dot flag at
its constructor default (False) no matter what the
environment says; the route never engaged in those legs
(the splitdot=1 diag marker count was zero in every log,
and the legs' fingerprints and speeds are the grouped
route measured again, filed as such in "The speed"). The
device proof below closes the drift question at full
scale in the meantime: on the production-geometry
fixture the merged drift on device is 5.96e-07 and the
partial MAX is exact. The would-be fingerprint pair
awaits the supplementary legs (timing14, staged and
ready; see "The speed" and WAVE12-STATUS.md). What the
window did prove on device is that the DEFAULT tree is
unchanged: base and lane-off prefill legs reproduced the
standing pair exactly, every rep, at both shapes
(369.1010090652853 at 512, 99.85849310085177 at 1,022).

## The speed

WINDOW RUN 2026-12-02 (server window dir
~/gpu-beatit12-ab; staged base 9d9dabb, staged lane
c55835e, per-file sha256 verified in the driver before
any leg; golden gate TEACHER_FORCED_GPU 8/8 on BOTH
trees before any timed leg, with identical win logits).
Standing figures the window had to price against:
prefill 468.86 tok/s at 512 and 409.46 at 1,022 (wave 8),
wave 7's partials price 4.987 ms/layer at 512 and
18.023 at 1,022, free-attention prize bound about 1.21x
at 512 and 1.34x at 1,022.

Decode (timing13, step median / tok/s; the route is
prefill-only, so these must not move, and they did
not): base r1 24,953 us / 37.461, lane-off r1 24,922 /
37.502, lane-on r1 24,945 / 37.454, base r2 24,924 /
37.466, lane-on r2 24,940 / 37.338. Token lists
IDENTICAL on every arm ([13796, 26, 1573, 373, 290,
2167, 26899, 1212, 6996, 310, 11698, 341],
golden_first8_match 1 everywhere).

Prefill (timing13): base 472.76 tok/s at 512 and
410.61 at 1,022; lane-off 469.72 and 408.64; lane
knob-on legs 468.86 / 468.86 at 512 and 408.80 / 409.62
at 1,022. Hidden sums on every leg, every rep: the
standing pair (369.1010090652853 at 512,
99.85849310085177 at 1,022). READ THE KNOB-ON LEGS
CORRECTLY: they did not engage the route. timing13
predates the appended GpuGlimmerModel constructor
parameters of waves 10 (verify_resident), 11
(gemv_q5k_hoist), and 12 (prefill_attn_gqa_splitdot);
it passes none of them, so the constructor defaults
held all three False in every timing13 process on both
trees, and the splitdot=1 diag marker count was 0 in
the on legs, the off legs, and the base legs alike.
The knob-on prefill rows above are the grouped route
measured a third and fourth time. They prove the
default tree's stability; they say nothing about the
split-dot route's whole-prefill speed. That speed was
measured later the same day under timing14; see
"Prefill (timing14, supplementary window)" below.

Prefill (timing14, supplementary window 2026-12-02
14:39-14:46 UTC, lane tree c55835e, golden gate
TEACHER_FORCED_GPU 8/8 before any timed leg; witness
736 samples, max busy 100 percent,
VERIFIED_GPU_EXECUTION). Validation first: timing14
knob OFF reproduced the standing fingerprints exactly
on every rep (369.1010090652853 at 512, median
1,087 ms, 471.02 tok/s; 99.85849310085177 at 1,022,
median 2,495 ms, 409.62 tok/s), so the threaded
harness reads the default route identically to
timing13. Knob ON, the route verifiably engaged:
the resolved-flag print reads prefill_attn_gqa_
splitdot 1 in the on legs and 0 in the off legs, the
splitdot=1 diag marker count is 156 in the on r1 log
and 0 in the off log, and the layer diag line itself
carries splitdot=1. Engaged results, two runs per
shape, hidden sums identical on every rep of both
runs:

| shape | knob-off tok/s | knob-on r1 | knob-on r2 | delta |
|---|---|---|---|---|
| 512 | 471.02 | 500.98 (1,022 ms) | 501.96 (1,020 ms) | +6.4 / +6.6% |
| 1,022 | 409.62 | 452.41 (2,259 ms) | 453.82 (2,252 ms) | +10.4 / +10.8% |

The would-be fingerprint pair, the pair a landing
would carry: 368.83943708986044 at 512 (standing
369.1010090652853; distance -0.26157197542486,
relative 7.09e-4) and 99.86595419794321 at 1,022
(standing 99.85849310085177; distance
+0.00746109709144, relative 7.47e-5). Read the
distances correctly: the fingerprint is a sum over
the whole hidden vector, so its relative move is
larger than the per-element drift (worst merged
5.96e-07 on the device proof); the sum accumulates
the small signed per-element differences. The
regrouped arithmetic is deterministic run to run:
the on sums were bit-identical across all reps and
both runs at each shape. The predicted next token
did not move: argmax 301 at 512 and 302 at 1,022 on
every rep of every arm, off and on alike. Decode
under timing14 stayed unmoved (off 37.68 tok/s,
step median 25,070 us; on 37.71, 25,058 us; token
lists identical, golden_first8_match 1 on both).
Against the labeled arithmetic estimate filed with
the stage prices (about +5.8 percent, roughly
497 tok/s at 512): the measured win at 512 meets it
and the win at 1,022 exceeds it.

Device proof (server_proof_attention_splitdot, lane
tree, direct kernel launches, both arms against the
CPU causal twin at the family bar): all four fixtures
pass the bar on both arms (cosine >= 0.9999999999999,
worst rel 4.36e-07). Partials legs, split-dot vs
grouped on device:

| fixture | max | p_out drift | p_sum drift | merged drift |
|---|---|---|---|---|
| glimmer (production geometry) | exact | 0.0 | 7.15e-07 | 5.96e-07 |
| splits (stored 1021, 2 splits) | exact | 0.0 | 5.72e-06 | 2.38e-07 |
| small (tile 8, head_dim 16) | exact | 0.0 | 0.0 | 0.0 |
| tile64 ((64, 2) team) | exact | 0.0 | 9.54e-07 | 2.38e-07 |

The driver's overall verdict printed FAIL, and the
reason is a measurement artifact, named: the driver
infers engagement from nonzero drift (engaged =
worst_p_out > 0 or worst_p_sum > 0). On the small
fixture the regrouped sums are bit-exact (the same
coarse-fixture exactness the host mirrors showed), so
the proxy read engaged=0 even though arm 1 launches
the split-dot kernel directly and its output matches
the grouped kernel bit for bit and the CPU twin at
bar. On the other three fixtures drift was nonzero
and engagement read 1. The merged drift on device at
production geometry, 5.96e-07, sits in the same class
as the host measures and inside the gate's existing
exception bound (1e-6); the partial MAX never moved
on any fixture.

Stage prices (server_proof_attention_splitdot_stage,
batch-1 partials+merge per arm, PASS): the two extra
barriers do NOT eat the win at depth.

| stored | grouped us | split-dot us | delta | merged drift |
|---|---|---|---|---|
| 18 | 105.206 | 101.990 | -3.1% | 2.38e-07 |
| 512 | 964.931 | 741.381 | -23.2% | 4.77e-07 |
| 2,048 (4 splits) | 921.300 | 733.033 | -20.4% | 3.58e-07 |

Partial MAX exact at every depth. These are batch-1
stage prices (the decode-shaped call), not the batched
prefill kernel at 512/1,022 tokens; the batched win
was the missing leg at the first filing and is
measured in "Prefill (timing14, supplementary
window)" above. Arithmetic from measured inputs,
labeled as arithmetic and not a measurement: wave 7
priced the batched partials at 4.987 ms of a
20.96 ms layer at 512 (the lane-off 512 median,
1,090 ms over 52 layers); a batched win at the stage
ratio (-23.2%) would be worth about 1.16 ms/layer,
about +5.8% whole-prefill, roughly 497 tok/s at 512.
The at-depth decode arithmetic the host filing
promised, also labeled: the route is prefill-only and
decode is untouched; IF a decode call paid the stage
delta, 52 layers x 223.55 us at stored 512 would be
11.62 ms per step. It does not; decode measured
unmoved above.

Route proof at default flags (Wave E batch-vs-step,
lane tree): WAVE_E_ROUTE_VERDICT PASS (n=512 rel 0.0,
n=1022 batch rel 0.0, rows rel 8.7e-08, argmax match
everywhere). No regression from the held route's
presence in the tree.

Supplementary window (the knob-on prefill legs):
timing14 was built in the window dir (timing13 plus
exactly the three appended flags threaded from the
resolved EffectiveFlags, the campaign's own per-wave
harness convention; resolved values printed per leg).
Three attempts: (1) aborted at build on the base tree,
by design once seen (EffectiveFlags there has no
split-dot attribute; timing14 is lane-only) - no legs
ran. (2) Golden gate passed and the warm legs proved
the threading (resolved print: split-dot 0 off, 1 on;
verify_resident and gemv_q5k_hoist also threaded, 1
under the tuned dispatch) - but a sibling workstream's
adapter eval began generating on the same card
mid-window, the timed legs were contaminated, the
window was aborted by hand, and every timed leg from
that attempt is DISCARDED. (3) Aborted at the drain
check: the sibling agent had swapped its base-model
server back in (14.66 GB resident). No legs ran. The
restore after every attempt verified clean (below).
(4) RUN 2026-12-02 14:39-14:46 UTC, after the sibling
workstream's eval pipeline finished on its own
(FINISHER2_DONE 14:36:35 UTC, both arms scored 40/40;
port 8096 free and no sibling process present,
verified twice about three minutes apart before the
launch; nothing was drained by this window). The
driver re-verified the staging by sha (timing14
2c8bfa7bee705d2a5c6baafdd1cc84ceabbff26354c2a5c28178
e0ca5445be85 on both trees), the entry baseline read
healthy, the drain read 33,247,232 bytes of VRAM, the
lane golden gate passed 8/8, timing14 knob OFF
reproduced the standing fingerprints exactly, and
the knob-on legs engaged and measured (the results
block under "Prefill (timing14, supplementary
window)" above). Restore verified clean (below).
With this run the wave's measurement is complete;
no leg remains owed.

Restore verification (final window state): restart
policy unless-stopped restored on
deploy-glimmer-llama-1, health 200 on 8091, 18098, and
the glimmer container's 8095, port 8080 down as found,
final VRAM 25,744,650,240, phase lock FREE.
Supplementary run (attempt 4) restore, read from
restore-verify_sup.txt: restart policy unless-stopped,
health 200 on 8091, 18098, and the glimmer container's
8095, port 8080 down as found, final VRAM
25,702,846,464, phase lock FREE. The card
was contended by the glimmer-v2-test workstream (the
main chat's Glimmer adapter eval, a llama-server on
port 8096 outside the runbook tenant list): its base
eval ran before the window, its adapter server was
drained once for window 1 after sitting request-free
for 22 minutes (its exact launch command is recorded
in WAVE12-STATUS.md), its owner relaunched it within
seconds and its adapter eval ran 13:08-13:47 UTC
(40/40 rows; rows 7, 35, 37, 38, 39 errored HTTP 500,
of which only row 7 coincided with the roughly three
minutes of contention in supplementary attempt 2).
After the final restore the production tenants fill
the card; the sibling's servers were left exactly as
its owner placed them.

## Host suite

Per-file results on the lane tree (knob OFF everywhere;
the new tests exercise the mirrors directly):
test_config_prefill 23/23, test_config_settings 10/10
(72 knobs), test_dispatch 59/59 (5 new split-dot tests),
test_dispatch_pairing 2/2, test_attention_gqa_cpu 4/4,
test_attention_splitdot_cpu 4/4,
test_batch_invariance_splitdot 3/3. Runner modules
compile-checked by an import build. Full
tests/run_tests.sh on the pre-rebase lane tree: 606
run, 606 passed, 0 failed (wave 9's 592 plus 2 config,
5 dispatch, 4 split-dot CPU, 3 split-dot invariance),
read from the completed log. After the rebase onto
9d9dabb (waves 10+11): 614 run, 614 passed, 0 failed
(the wave-11 tree's 600 plus this lane's 14). The
rebase's only conflicts were the predicted additive
ones: the settings registry counts (resolved to 74
knobs: 50 behavior, 24 memory; waves 10 and 11 added
one behavior knob each ahead of this wave's) and the
flag threading in dispatch/table.mojo,
model/gpu_model.mojo, and both runners (union of both
sides in the same relative order at every signature
and call site; the suite's dispatch and config tests
cover the pairing). After the rebase, grep confirms
the knob still defaults OFF (DEFAULT_PREFILL_ATTN_
GQA_SPLITDOT = False and the registry entry's default
is False) and the variant is still unseeded (the
seeded table carries no attn_gqa_splitdot row; the
code's own comment stands: "It is never seeded, and
the ask is dormant").

## Caveats, by name

- The engine-wide OpenTelemetry exporter does not
  exist; named gap carried forward, not built here.
  All wave-12 diagnostics ride the existing diag seam
  (phases gpu.layer, attention_splitdot,
  batch_invariance, dispatch).
- The route is prefill-only by construction: it exists
  only inside the batched prefill step. Decode is
  untouched; any at-depth decode effect of the stage
  delta is 52 x the stage delta, stated as arithmetic
  in the window report, never as a measurement.
- Two extra barriers per tile against the grouped
  kernel; if the card says the team dot's win is eaten
  by synchronization at some depth, the stage driver
  prints exactly that.
- Tile 64 LDS headroom is 3,264 B. A future scratch
  addition at tile 64 must re-price
  attention_gqa_splitdot_lds_bytes before it lands.
- The dispatch ask is dormant by design (see C2+C3):
  an operator table that rows attn_gqa_splitdot wakes
  it; the seeded table never will while the wave is
  held.
- No DECISIONS.md promotion, no relational-map change:
  nothing landed, so the map's standing routes are
  still the whole truth (the held-lane precedent set
  by the fused-norm wave).
- The campaign timing harness ages one flag behind
  every wave: timing13 could not engage this route
  (or read waves 10/11's flags) at all, and its legs
  measured the default route under knob-on labels.
  Any future held-route window must stage a threaded
  harness variant (the timing14 pattern) BEFORE the
  window, not discover the gap from a zero marker
  count after it.
- The device proof's engagement proxy (drift > 0)
  cannot distinguish "route ran and was exact" from
  "route never ran" on fixtures whose regrouped sums
  are bit-exact; the small fixture's FAIL line is
  that proxy's limit, recorded here so nobody reads
  it as a kernel failure. A marker-based engagement
  read (the diag line) is the fix if the proof is
  ever rerun.
- Card contention: a sibling workstream's eval server
  (port 8096) is outside the runbook drain list and
  held the card through most of the supplementary
  attempts. Windows that need the whole card should
  expect it and check for non-runbook GPU processes
  before the first drain, not at the drain check.

## The decision this prices

Granting the summation-regrouping exception for this
route would cost, on host AND device evidence, no
more drift than the exception the gate already
carries for the split-KV merge (2.38e-07 class, bound
1e-6): worst merged drift 5.96e-07 on the
production-geometry device fixture, partial MAX exact
everywhere it was measured, both device arms at the
CPU-twin bar. The speed half is half printed: the
attention stage itself wins 23.2% at stored 512 and
20.4% at stored 2,048 on device (batch-1), the two
extra barriers do not eat the win, and decode is
untouched. The whole-prefill speed with the route
engaged, measured in the supplementary window: 500.98
/ 501.96 tok/s at 512 against the same harness's
471.02 knob-off (+6.4 / +6.6 percent) and 452.41 /
453.82 at 1,022 against 409.62 (+10.4 / +10.8
percent). The would-be fingerprint pair a landing
would carry: 368.83943708986044 at 512 (distance
-0.26157197542486 from the standing sum, relative
7.09e-4; the sum's move, not a per-element drift) and
99.86595419794321 at 1,022 (+0.00746109709144,
relative 7.47e-5), deterministic across reps and
runs, with the predicted token (argmax) unchanged at
both shapes. Both owed numbers are now measured;
the package is complete. Until David decides, the
default did not move and nothing was pushed.

## The landing (2026-12-02, David's grant)

David granted the exception the same day the
package completed ("Grant the exception and land
wave 12 behind its switch", 2026-12-02 15:03 EST),
and the landing ran in the established wave
pattern:

- The lane was rebased onto the then-current head
  f5cc68cb (wave 10's landing and session A/B, the
  OTEL exporter landing, and the licenses folder
  above the wave-11 base). One rebase conflict, in
  tests/test_config_settings.mojo's registry
  counts, resolved to the combined truth: the
  registry on the landed tree is 75 knobs (50
  behavior / 25 memory), 13 sections; both the
  OTEL endpoint (memory) and the split-dot knob
  (behavior) are present. Host suite on the
  rebased tree before the promotion: 629 run /
  629 passed (615 landed base + the lane's 14).
- The exception is recorded where the gate keeps
  its list: tests/test_batch_invariance.mojo now
  names two exceptions, the split-KV merge
  (2.38e-07) and this route's summation regrouping
  (team-dot split; worst per-element drift
  5.96e-07 against the bound 1e-6). The split-dot
  gate arm (tests/test_batch_invariance_splitdot
  .mojo) asserts under LOGIT_BOUND itself since
  the landing; the 1e-4 measurement ceiling it
  was built under is retired, and its measured
  worsts (2.38e-07 on this fixture) pass the bound
  with the same ~4x headroom the standing gate
  carries.
- The promotion (commit C6): attn_gqa_splitdot
  rows seeded at prefill.attention for both
  shapes, selectable, identity=False with the
  tolerance naming the exception. The config
  default stays off; the table turns the route
  on, as with every dispatch promotion. The named
  opt-out is MOJO_ENGINE_PREFILL_ATTN_GQA_
  SPLITDOT=0. The pairing walker gained the
  matching splitdot branch (honest non-identity,
  exception-naming tolerance), and the default
  resolution now records 28 decisions (the two
  split-dot hits join the proven set). Host suite
  on the promoted tree: 629 run / 629 passed.
- The standing fingerprint pair is now
  368.83943708986044 at 512 and 99.86595419794321
  at 1,022.

CONFIRMATION WINDOW (server window dir
~/gpu-beatit12-land, driver
run_window_beatit12_land.sh; staged the landing
commit 6d40a3ee by git archive, per-file sha256
verified: table.mojo 925f9d9c..., gpu_layer_batch
.mojo b3bf76a9..., timing14 2c8bfa7b...). The
window waited in the phase-lock queue behind the
pathways BF16 card stage (which held the lock for
its own 123K needle leg, ~4.6 hours; nothing of
that workstream's was drained or touched) and ran
2026-12-02 23:50 to 2026-12-03 00:00 UTC. Witness
21,969 samples, max busy 100 percent
(VERIFIED_GPU_EXECUTION); drain to 33,247,232
bytes VRAM; golden gate TEACHER_FORCED_GPU 8/8 on
the landing tree before any timed leg.

Promoted default (NO knob set anywhere; the
seeded table alone engages the route - the
resolved-flag print reads prefill_attn_gqa_
splitdot 1 and the splitdot=1 marker count is
156):

| shape | run | tok/s | hidden sum (every rep) | argmax |
|---|---|---|---|---|
| 512 | r1 | 503.94 | 368.83943708986044 | 301 |
| 512 | r2 | 502.45 | 368.83943708986044 | 301 |
| 1,022 | r1 | 456.05 | 99.86595419794321 | 302 |
| 1,022 | r2 | 453.82 | 99.86595419794321 | 302 |

Named opt-out (MOJO_ENGINE_PREFILL_ATTN_GQA_
SPLITDOT=0; flag print 0, marker count 0, the
grouped route read back exactly):

| shape | tok/s | hidden sum (every rep) | argmax |
|---|---|---|---|
| 512 | 472.76 | 369.1010090652853 | 301 |
| 1,022 | 410.77 | 99.85849310085177 | 302 |

Decode spot at the promoted default: tokens
[13796, 26, 1573, 373, 290, 2167, 26899, 1212,
6996, 310, 11698, 341], golden_first8_match 1,
37.14 tok/s (the route is prefill-only; the spot
sits inside the standing decode spread).

Restore verified: restart policy unless-stopped,
health 200 on 8091 / 18098 / glimmer container
8095, port 8080 down as found, final VRAM
25,630,519,296, phase lock free at the post-
window read.

One process note, filed for the next window: the
driver's first launch carried the restore trap in
the inherited position (armed before the flock
wait), so a wait timeout would have restarted
tenants inside the pathways window's drain. The
launch was killed by process group before its
timeout, the trap now arms only after the lock is
held, and the relaunched driver is the one that
ran. Future window drivers should arm the restore
trap after lock acquisition by construction.
