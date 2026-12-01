# Beat-It Wave 6: device-resident prefill (2026-12-01)

Question: after Wave 5 grouped the batched attention, what
is the largest remaining cost in the batched prefill, and
does removing it beat the wave-5 promoted default (334.42
tok/s at 512 tokens, 303.17 at 1,022, on the RX 7900 XTX)?

Verdict: the host crossings were the leader at 512 and the
largest pure overhead at both shapes. Wave 6 runs the
batched prefill fully device-resident: one embedding
gather launch fills the batch on device, the embedding
norm runs on device, the layer chain runs buffer to
buffer, and the finished batch downloads once, where the
host-chained route loops the embedding per token on the
host, round-trips the norm through the host, and uploads
plus synchronizing-downloads at every one of the 52
layers. Same-window A/B on the lane tree: **412.57 tok/s
at 512 tokens against the wave-5 route's 333.12 on the
same tree (1.24x), and 366.70 against 303.26 at 1,022
(1.21x)**, whole-prefill fingerprint identical across
arms at both shapes, golden gate passing on every timed
tree. The variant `prefill_resident` is promoted into
the seeded dispatch table (site `prefill.residency`);
the named opt-out `MOJO_ENGINE_PREFILL_RESIDENT=0` reads
the host-chained route back. Confirmation at the
promoted default (no env): 413.57 tok/s at 512 and
366.83 at 1,022, the flag resolved on by the table
itself; the opt-out read 334.20 / 302.55 back.

## Diagnosis: the re-price (wave-5 tree, this wave's window)

Method: the wave-5 sync-bracket profile patch, with its
two anchors adapted for the wave-5 C3 attention call
(window-local, never committed), applied to a pristine
archive of the wave-5 head (5bca19f) in the diagnosis
window (server dir gpu-beatit6-diag-2026-12-01). Stage
brackets reconcile: the stage means sum to 29.116 ms of
the 29.175 ms mean layer total at 512 (99.8 percent) and
63.905 of 63.964 ms at 1,022 (99.9 percent).
Profiled totals: 1,576 / 1,568 ms at 512 (reps 0, 1) and
3,430 / 3,413 ms at 1,022; the profile-OFF run of the
patched binary read 1,512 ms at 512 rep 0 against the
unpatched band's 1,537 ms median in the A/B window, so
the patch is timing-neutral within noise. Golden gate
passed on the patched tree (teacher-forced 8/8).

Per-layer stage means (layers 2..51, two reps):

| stage | ms/layer @512 | ms/layer @1,022 |
|---|---|---|
| attention (grouped) | 4.883 | 18.341 |
| proj_ffn_down | 4.044 | 7.504 |
| proj_ffn_up | 3.984 | 7.394 |
| proj_ffn_gate | 3.499 | 6.880 |
| download | 3.163 | 5.255 |
| kv_append | 2.880 | 5.740 |
| upload | 2.597 | 5.248 |
| proj_o | 0.860 | 1.908 |
| proj_q | 0.841 | 1.658 |
| proj_attn_gate | 0.822 | 1.764 |
| proj_k | 0.384 | 0.401 |
| proj_v | 0.385 | 0.391 |
| everything else | 0.774 | 1.421 |
| layer total | 29.175 | 63.964 |

One-time per prefill (layer -1 brackets): the per-token
embedding loop 33.07 ms at 512 (64.6 us per token) and
58.15 ms at 1,022; the embedding norm's host round trip
6.37 ms at 512 and 16.96 ms at 1,022.

Reading: at 512 the crossings (upload + download,
5.760 ms/layer, 19.7 percent of the layer) are larger
than the wave-5-fixed attention (4.883) and are pure
data motion: the batch crosses to the host and back at
every layer only so the next layer's step can upload it
again. At 1,022 attention (18.341) still leads as a
single stage, but the crossings (10.503 ms/layer) are
the largest removable block, and they tax both shapes.
The embedding loop is a third crossing of the same
kind. Wave 5's filing ranked this first among its
re-priced suspects ("cross-layer device residency +
device-resident embed gather"); this window's re-price
confirms the ranking on the post-wave-5 tree.

## The change (one lever, four commits plus a proof fix)

- C1 (eaf6a58): the two resident pieces.
  `ops/gpu_embedding.mojo`: the embedding row's
  per-element dequant factored into `embedding_element`
  (identical operations, the host kernel now a thin
  caller); `embedding_gather_batch_kernel` fills a
  whole [batch][hidden] batch in one launch from a
  device token-id buffer; `gpu_embed_batch_device`
  validates the whole batch first (named refusals
  `gpu_embedding_bad_token`,
  `gpu_embedding_unsupported_dtype`,
  `gpu_embedding_bad_shape`) and gathers with one ids
  upload and one launch. The pure launch plan
  (`embed_batch_launch`) is host-tested.
  `model/gpu_layer_batch.mojo`:
  `gpu_layer_step_batch_buf_cfg` is the batch layer
  step's body statement for statement with the host
  boundary removed (it takes and returns device
  buffers); `gpu_layer_step_batch_cfg` is now its host
  wrapper (validate, upload, delegate, download), so
  the two forms cannot drift.
- C2 (831fc27): the knob. `MOJO_ENGINE_PREFILL_RESIDENT`
  on PrefillKnobs (appended last, default off, strict
  0/1 spellings), registered in the settings registry
  (68 to 69 knobs, 45 behavior / 24 memory).
- C3 (f47b550): the wiring. Variant `prefill_resident`
  at the new dispatch site `prefill.residency` (tensor
  type "any", shapes tokens_512 / tokens_1022plus,
  batch class b12p, identity claim: copies are exact,
  arithmetic unchanged); `apply_dispatch` asks it per
  shape unless the operator opted out, and an
  operator-set flag stands. `GpuGlimmerModel` gains
  the field (appended last, default False);
  `prefill_batch` branches after its own validation to
  `prefill_batch_resident`, which runs
  `gpu_embed_batch_device`, the new
  `_plain_rms_norm_batch_device` (the host norm's own
  launch over the resident buffer, the resident ones
  row standing in for its per-call upload),
  `gpu_layer_step_batch_buf_cfg` per layer, and one
  download of the finished batch. Capture mode
  downloads the post-norm batch once for the capture
  point, as in `prefill_batch`. Runners thread
  `eff.prefill_resident` into every model construction.
- C4 (471af61) + C4b (f2bb81d): the device proof,
  `tests/server_proof_prefill_resident.mojo` (below).
  C4b aligned leg C's token stream with the timing
  harness's verbatim, so its sum is directly comparable
  to the standing fingerprint.

## Correctness: the bar, and where it was held

The bar (the wave pattern): the whole-prefill hidden
fingerprint identical across arms - the standing values
369.1010090652853 at 512 and 99.85849310085177 at 1,022 -
or a named and measured reason; golden gate PASS on
every timed tree; batch-vs-step route proof PASS.

- Device proof (C4 tree, A/B window): leg A holds
  `gpu_embed_batch_device` EXACT against the per-token
  `gpu_embed_token_device` rows over the real weights
  (exact=1). Leg B holds `gpu_layer_step_batch_buf_cfg`
  EXACT against `gpu_layer_step_batch_cfg` on identical
  inputs and identical fresh KV caches at layer 0
  (exact=1). Leg C holds `prefill_batch_resident`
  identical to `prefill_batch` over 512 tokens: same
  last-row Float64 sum and same FNV-1a hash of the
  row's Float32 bit patterns (on the C4 tree's original
  leg-C stream: sum 601.6937836706638, fnv
  5840346007045929476, both arms; C4b then aligned the
  stream with the harness's, and the confirmation
  window re-ran leg C on the final tree: both arms
  read sum 369.1010090652853 - the standing fingerprint
  itself - and fnv 1184184601415094740, identical).
- Fingerprint: identical in every rep of every arm at
  both shapes, in the diagnosis window (patched base
  tree), the A/B window, and the confirmation window:
  369.1010090652853 at 512, 99.85849310085177 at 1,022.
- Golden gate: teacher-forced 8/8 on every staged tree
  (diagnosis, A/B, confirmation); the timing harness's
  own golden verdict (golden_first8_match 1) in every
  arm's warm and decode phases.
- Batch-vs-step route proof (tests/
  server_proof_wave_e_prefill_route.mojo): PASS in the
  A/B window (per-size compares at rel 0.0 to 8.7e-08,
  cosine 1.0, argmax matching at all 8 sizes) and
  re-run on the promoted tree in the confirmation
  window: PASS (batch speedup 1.099 at 512, argmax
  matching at all 8 sizes). The proof builds its
  models with the host route; the resident route's
  equivalence to that route is leg C's bit-identity
  plus the fingerprint identity in every timing arm.
- Host suites: the base tree (5bca19f) re-run for this
  wave: 566 tests, 0 failed. The final tree (C5):
  574 tests, 0 failed (566 plus the wave's 8 new:
  2 embedding launch-plan, 2 knob, 4 dispatch).

## Card A/B (lane tree 471af61, same window, medians of 3)

| arm | 512 tok/s (ms) | 1,022 tok/s (ms) | decode spot |
|---|---|---|---|
| default (wave-5 route) | 333.12 (1,537) | 303.26 (3,370) | 36.60 |
| resident (RESIDENT=1) | 412.57 (1,241) | 366.70 (2,787) | 36.54 |

Rep spreads were tight (512: 1,536-1,543 ms default,
1,240-1,242 resident; 1,022: 3,368-3,383 default,
2,784-2,795 resident). Route evidence in the logs: the
default arm's flag line reads prefill_resident 0 with
zero "gpu prefill_batch resident" diag lines; the
resident arm reads 1 with the line present in the
prefill log. The default arm also calibrates the tree:
333.12 / 303.26 against wave 5's confirmation readings
of 334.42 / 303.17 on the wave-5 tree.

The measured saving is 296 ms at 512 and 583 ms at
1,022, against the diagnosis's priced crossings +
embedding loop of about 333 ms and about 621 ms: the
resident route keeps one gather launch, one norm
launch, and one final download, and the difference is
that residue plus bracket slack in the profile (the
profile's brackets carry their own syncs).

## Confirmation (promoted tree 26d03ad)

Same window discipline, the C5 tree staged and verified
the same way. Legs: golden gate PASS (teacher-forced
8/8); the device proof re-run on the promoted tree
(legs A/B exact=1; leg C identical at the standing
fingerprint, above); batch-vs-step route proof PASS;
then the timing set per arm, medians of 3:

| arm | 512 tok/s (ms) | 1,022 tok/s (ms) | decode spot |
|---|---|---|---|
| default (no env) | 413.57 (1,238) | 366.83 (2,786) | 36.67 |
| opt-out (RESIDENT=0) | 334.20 (1,532) | 302.55 (3,378) | 36.45 |

The default arm's flag line reads prefill_resident 1
with the route's diag line present in the prefill log:
the table alone turns the route on, and it reads the
A/B resident arm's band back (412.57 / 366.70). The
opt-out arm reads flag 0 with zero resident route lines
and reads the wave-5 host-chained band back (333.12 /
303.26 in the A/B window; 334.42 / 303.17 in wave 5's
own confirmation). Fingerprint identical in every rep
of both arms at both shapes. Decode spots sit inside
the campaign's demonstrated harness noise (~1.9
percent within-run spread) and the route is
prefill-only by construction.

## What is left, re-priced for the next wave

With the crossings gone, the resident route's layer at
512 is the wave-5 layer minus 5.760 ms of crossings
(about 23.4 ms), and the stage ranking for the next
wave reads, from this wave's diagnosis table minus the
removed stages:

1. Attention's second pass at 1,022: attention is
   18.341 ms/layer there even grouped; the merge side
   and the in-block serialization are the named
   suspects (wave-5 filing's suspect 3, still open).
2. Batched KV append: 2.880 ms/layer at 512 and 5.740
   at 1,022, two launches per row, launch-bound
   (wave-5 filing's suspect 2, still open; in the
   resident chain it is now the largest single
   non-math stage at 512 after the FFN projections).
3. The FFN projections together (11.53 ms/layer at
   512): the GEMM itself - deeper pipelining is the
   standing fallback (wave 4 priced the gate shape's
   stub ceiling at about 2.5 ms of headroom per GEMM).
4. The projection scratch arena (wave-5 filing's
   suspect 4): 416 fresh F16 scratch allocations plus
   zero-fill launches per prefill, unchanged by this
   wave.

Then plain decode GEMV tuning (36.5-36.6 tok/s here
against llama's 43.62 at the head-to-head baseline
shape), and the resident verify forward for the draft
race (the E2 gap from the same baseline).

## Caveats

- Leg C's token stream changed between the A/B window
  and the confirmation window (C4b): the A/B leg C ran
  the proof's original UInt64 LCG stream and read
  identical arms on it; the confirmation leg C runs
  the harness's stream and is held to the standing
  fingerprint as well. Both results are recorded
  above; neither is silently dropped.
- The diagnosis profile's stage brackets carry
  synchronizes of their own; stage means are pricing,
  not timings. The totals they reconcile against are
  the profiled runs' own, and the profile-OFF run
  bounds the patch's own cost (above).
- One rep of the diagnosis at 512 in the patched tree
  (1,576 ms) read slower than the unpatched default
  arm's median (1,537 ms); the profiled reps carry the
  bracket syncs, and the A/B arms - not the profile -
  are the wave's timings of record.
- The resident route's capture-mode path (the verify
  forward's embedding stage) is unchanged: the verify
  core keeps the host-chained embedding, exactly as
  Wave 5 kept the spec path on the per-head attention
  kernel. Only prefill_batch routes resident.
- Windows: diagnosis server dir
  gpu-beatit6-diag-2026-12-01, A/B and confirmation
  server dir gpu-beatit6-window-2026-12-01; lane
  worktree ~/workspace/lanes/beat-it-prefill6, window
  scripts and logs in
  ~/workspace/lanes/beat-it-prefill6-window/. Every
  window restored and verified (health 200 on 8091 /
  18098 / 8095, 8080 down as found under David's
  standing order, VRAM back at the tenant baseline,
  phase lock free, the niced translator CPU probe
  never touched).
