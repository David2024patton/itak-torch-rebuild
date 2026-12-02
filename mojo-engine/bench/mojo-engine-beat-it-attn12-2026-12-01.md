# Beat-It Wave 12: attention partials restructure, measured and held

Status: BUILT AND MEASURED ON HOST, HELD UNLANDED. Nothing
in this wave was pushed to mojo-max-engine. The route lives
behind MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT (default OFF)
and the dispatch variant attn_gqa_splitdot at
prefill.attention, which is deliberately NOT seeded: the
standing default cannot move. Lane: lane/beat-it-attn12 in
~/workspace/lanes/beat-it-attn12. The card window runs only
after waves 10 and 11 land and this lane is rebased onto
that head; the card sections below are marked AWAITING
WINDOW until then and carry no invented numbers.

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
so a landing would carry new fingerprints. AWAITING
WINDOW: the would-be fingerprints at 512 and 1,022,
recorded from the knob-on timing legs.

## The speed

AWAITING WINDOW. Prepared and staged to run the moment
waves 10 and 11 have landed and the lane is rebased:
stage script and driver in
~/workspace/lanes/beat-it-attn12-window/ (stage_ab12.sh,
run_window_beatit12_ab.sh), arms base / lane-off /
lane-on over timing13 decode and prefill phases, the
device proof (server_proof_attention_splitdot: partials
drift legs on four fixtures including tile 64, family
bar against the CPU twin), and the stage-price driver
(server_proof_attention_splitdot_stage: batch-1
partials+merge at stored 18 / 512 / 2,048 per arm).
Standing figures the window must beat or price honestly:
prefill 468.86 tok/s at 512 and 409.46 at 1,022 (wave 8,
at the pre-wave-10 head; the window's base is the
rebased head and re-measures), wave 7's partials price
4.987 ms/layer at 512 and 18.023 at 1,022, free-attention
prize bound about 1.21x at 512 and 1.34x at 1,022.

## Host suite

Per-file results on the lane tree (knob OFF everywhere;
the new tests exercise the mirrors directly):
test_config_prefill 23/23, test_config_settings 10/10
(72 knobs), test_dispatch 59/59 (5 new split-dot tests),
test_dispatch_pairing 2/2, test_attention_gqa_cpu 4/4,
test_attention_splitdot_cpu 4/4,
test_batch_invariance_splitdot 3/3. Runner modules
compile-checked by an import build. The full
tests/run_tests.sh run on the lane tree: see
WAVE12-STATUS.md for its state at filing time; the
count expectation is 606 (wave 9's 592 plus 2 config,
5 dispatch, 4 split-dot CPU, 3 split-dot invariance).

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

## The decision this prices

Granting the summation-regrouping exception for this
route would cost, on the host evidence, no more drift
than the exception the gate already carries for the
split-KV merge (2.38e-07 class, bound 1e-6), and the
fingerprint would move to the would-be values the
window records. The speed half of the trade is the
window's to print. Until David decides, the default
did not move and nothing was pushed.
