# Beat-It Wave 7: batched KV append (2026-12-01)

Question: after Wave 6 made the batched prefill
device-resident, what is the largest remaining cost in
the batched prefill, and does removing it beat the
wave-6 promoted default (413.57 tok/s at 512 tokens,
366.83 at 1,022, on the RX 7900 XTX)?

Verdict: the marching order's first item died on
measurement and the second item was the buildable
leader. The grouped attention's merge side, priced
separately for the first time in this wave's diagnosis,
is 0.041 ms per layer at 512 tokens and 0.080 at 1,022:
0.8 and 0.4 percent of the attention stage. The
attention cost lives in the partials kernel's serial
score loop, and every material fix for it changes
floating-point summation grouping and therefore the
standing whole-prefill fingerprint; that is a numerics
change, David's decision, filed below with its priced
options and NOT built by this wave. The batched KV
append was the largest non-math stage at 512 (3.071 ms
per layer, two launches per row) and pure launch
overhead, removable with bit-identical output. Wave 7
plans each layer's append through the cache's own slot
validation and commit and scatters the whole batch in
one launch per K/V when the planned slots are
consecutive. Same-window A/B on the lane tree:
**464.19 tok/s at 512 tokens against the wave-6
route's 413.90 on the same tree (1.12x), and 407.17
against 366.83 at 1,022 (1.11x)**, whole-prefill
fingerprint identical across arms at both shapes,
golden gate passing on every timed tree. The variant
`prefill_kv_append_batch` is promoted into the seeded
dispatch table (site `prefill.kv_append`); the named
opt-out `MOJO_ENGINE_PREFILL_KV_APPEND_BATCH=0` reads
the per-row route back. Confirmation at the promoted
default (no env): 466.30 tok/s at 512 and 408.64 at
1,022, the flag resolved on by the table itself; the
opt-out read 412.57 / 366.83 back.

## Diagnosis: the re-price (wave-6 tree, this wave's window)

Method: a wave-7 sync-bracket profile patch
(window-local, never committed) applied to a pristine
archive of the wave-6 head (6c1a414) in the diagnosis
window (server dir gpu-beatit7-diag-2026-12-01). The
patch brackets the RESIDENT step
(gpu_layer_step_batch_buf_cfg) and
prefill_batch_resident, where wave 6's patch bracketed
the host-chained step, and adds two sub-brackets inside
_attention_batch_tiled_buf separating the partials
launch (attn_partials) from the merge launch
(attn_merge) - the split the marching order's first
item turns on. Stage brackets reconcile: the stage
means sum to 23.949 ms of the 23.979 ms mean layer
total at 512 (99.9 percent) and 53.799 of 53.902 ms at
1,022 (99.8 percent). Profiled totals: 1,282 / 1,273
ms at 512 (reps 0, 1) and 2,834 / 2,825 at 1,022; the
profile-OFF run of the patched binary read 1,226 ms at
512 rep 0 against the unpatched band's 1,237 ms median
in the A/B window, so the patch is timing-neutral
within noise (the brackets' own syncs cost about 4
percent inside the profiled runs). Golden gate passed
on the patched tree (teacher-forced 8/8), and the
profiled runs reproduce the standing fingerprints
exactly (369.1010090652853 at 512, 99.85849310085177
at 1,022).

Per-layer stage means (layers 2..51, two reps):

| stage | ms/layer @512 | ms/layer @1,022 |
|---|---|---|
| attention (grouped) | 5.075 | 18.158 |
| - attn_partials | 4.987 | 18.023 |
| - attn_merge | 0.041 | 0.080 |
| - attn_other (by subtraction) | 0.048 | 0.056 |
| proj_ffn_down | 4.064 | 7.527 |
| proj_ffn_up | 3.939 | 7.439 |
| proj_ffn_gate | 3.544 | 6.997 |
| kv_append | 3.071 | 5.832 |
| proj_q | 0.922 | 1.843 |
| proj_o | 0.868 | 1.927 |
| proj_attn_gate | 0.841 | 1.767 |
| proj_k | 0.432 | 0.460 |
| proj_v | 0.434 | 0.451 |
| everything else | 0.759 | 1.398 |
| layer total | 23.979 | 53.902 |

Reading: the FFN projections together (11.547 ms/layer
at 512, 21.963 at 1,022) are the largest block but they
are GEMM math, already three waves deep (waves 2-4);
the GEMM sub-brackets show the kernel time is the
matmul itself, with dequant at 0.46-0.67 ms per FFN
call and zero_out at 0.02-0.11. Attention leads at
1,022 as a single stage. The append is third at 512
and is the only top stage that is pure overhead: at
batch 512 it issues 2 x 512 = 1,024 launches per layer
(53,248 per prefill) for what is arithmetically a
scatter of rows the batch already holds on device,
priced at about 5.9 us per row pair - the launch
floor, not data motion (the whole append moves
512 x 256 x 4 B x 2 = 1 MB per layer).

## The attention item: measured, priced, and filed for David

The marching order's item 1 named the merge side of
the wave-5 grouped attention as the suspect at 1,022.
The sub-brackets settle it: the merge launch is 0.041
ms per layer at 512 and 0.080 at 1,022. At these bench
shapes the split count is 1 at 512 and 2 at 1,022
(attn_split_count: span 512, max 8), so the merge
reads about 33.5 MB of partials per layer at 1,022 -
nothing. attn_other (the function's own head:
validation, the visible-K/V gather, three buffer
allocations, the partials zero-fill) is likewise
small. The cost is the partials kernel itself: in the
grouped kernel each thread owns one (Q head, position)
task and walks that position's causal K span serially -
the score dots run over head_dim in an ascending loop
and the softmax-weighted V accumulate runs in
ascending t - so a layer at 1,022 spends its 18.0 ms
in serial per-thread spans.

Every material fix changes the order in which
floating-point values are summed:

1. Split-dot parallel reduction: several threads
   compute partial dots over head_dim (or over the
   span) and combine them in a tree. Changes the
   grouping of every score and every output element.
2. A larger attention tile with more positions per
   block: changes which partials exist and how the
   merge combines them.
3. Merging the splits in-block instead of in the
   merge kernel: changes the combine order of the
   split partials.

Any of these moves the whole-prefill hidden
fingerprint (369.1010090652853 at 512 and
99.85849310085177 at 1,022 are the standing values
every wave since the prefill bisect has held
bit-exact) and re-opens the batch-invariance gate's
bit-exact standard - the same family of call as the
fused-residual-RMSNorm gate exception and the BF16 KV
re-platform, both already at David's desk from the
MAX adoption program. The prize is bounded: attention is 21.2 percent of the layer at 512 and 33.7 percent at 1,022 (5.075 of 23.979 ms and 18.158 of 53.902 ms in the diagnosis table above), so even a hypothetical free attention caps prefill at about 1.27x / 1.51x from here, and a real restructure buys a fraction of the stage. This wave
stops at the measurement, per its orders: the lever
below is the one that is bit-identical by
construction.

## The change (one lever, five commits)

C1 (1f86f33), the mechanism, in
src/model/gpu_layer_batch.mojo:

- `kv_batch_scatter_rows_kernel`: one launch scatters
  a whole batch of rows into consecutive slots - block
  b carries row b to slot base_slot + b, and its
  threads stride the row exactly as the per-row
  `kv_batch_scatter_kernel` strides it, so each
  element lands at the same offset from the same
  source element.
- `kv_append_slots_consecutive(slots)`: the pure plan
  gate (empty plan is not a run; a plan is consecutive
  when each slot is its predecessor plus one).
- `kv_scatter_rows_cpu`: the host mirror of the
  batched scatter, the CPU twin the host tests prove
  against the per-row semantics.
- `_kv_append_batch_device` gains a default-off
  `batched` parameter. Batched or not, it first plans
  every row through the cache's `_append_slot`
  validation and `_append_commit`, in append order -
  identical host state transitions and identical
  refusal points. On a consecutive plan with the flag
  set it launches the rows kernel once per K/V (diag:
  "kv append batched layer=... rows=... base_slot=...
  launches=2" through log_debug at gpu.layer);
  otherwise it runs the per-row launches from the same
  plan (diag: "kv append batched fallback per-row").
  `_kv_append_one_device` is launch-for-launch
  unchanged (its row body factored into
  `_kv_scatter_row_at_slot`, shared by both routes).
  One named behavioral difference: on a mid-batch
  refusal the batched route has launched nothing,
  where the per-row route has scattered the valid
  prefix; both abort the prefill and the host cache
  state is identical either way.
- Host tests (tests/test_kv_append_batch_cpu.mojo):
  the plan gate over plans built from `kv_slot_of`
  itself (global consecutive; windowed inside the
  ring consecutive; the wrap shape [2046, 2047, 0, 1]
  refused), and the mirror exactly equal to per-row
  scatter semantics over rows 512 and 1,022, row
  lengths 256 / 300 / 4, nonzero base slots, with
  sentinel preservation outside the written range.

Why the prefill plan is always consecutive:
`gpu_layer_step_batch_buf_cfg` refuses a sliding layer
whose batch would wrap the window
(gpu_kv_window_wrapped when start_position + batch - 1
>= kind.window), so in the batch step a layer's slots
are exactly start_position + i - consecutive and
distinct by construction. The wrap case reaches the
append only from the capture/verify paths, which keep
the per-row route (below).

C2 (30a0ba4), the knob: MOJO_ENGINE_PREFILL_KV_APPEND_BATCH
in src/config/prefill.mojo (PrefillKnobs.kv_append_batch
plus its _set record, strict 0/1 parse), exported from
src/config/__init__.mojo, registered in the settings
registry (src/config/settings.mojo: 69 to 70 knobs, 46
behavior / 24 memory) with its effective-record value
branch. Config tests mirror the wave-6 knob's.

C3 (78507d4), the wiring: variant
`prefill_kv_append_batch` at the new site
`prefill.kv_append` in src/dispatch/table.mojo;
EffectiveFlags.prefill_kv_append_batch; apply_dispatch
asks for the variant by name at both prefill shapes
inside the shape loop when tuned dispatch is on (an
explicit operator 0 records no decision - the opt-out
is the operator's word, not a table hit; an
operator-set flag stands on an empty table by the
floor rule). GpuGlimmerModel gains the field and
passes it at both prefill call sites; both batch step
entry points gain the appended parameter and pass it
to the append; both runners thread it. Dispatch tests
pin the resolution, the opt-out, and the floor.

C4 (d386d87), the device proof:
tests/server_proof_kv_append_batch.mojo (run
explicitly on a GPU host, not a TestSuite file).
Three legs against fresh DeviceKvCache fixtures: leg A
a global layer, batch 64 from empty (consecutive
plan); leg B a windowed(16) layer pre-filled to 14,
then batch 4 crossing the wrap (the fallback plan);
leg C a windowed layer, batch 8 inside the ring. Each
leg runs the append with the flag off and on against
separate identical caches and requires the K and V
buffers bit-identical, the stored rows equal to the
source rows, and the host state (stored_len,
next_position, the slot_position ring) identical. The
golden server proof still compiles for gfx1100 with
C1 in the tree.

C5 (7358018), the promotion: seeded rows for the
variant at both shapes (identity claim, this note as
citation, the A/B numbers as the measured strings);
the pairing walker gains the kv_append branch (two
entries, identity asserted); the seeded-resolution
tests flip the kv_append asks to hits and gain the
dedicated seeded-resolves test; DECISIONS.md records
the promotion.

Telemetry: the engine's telemetry seam is
src/diag.mojo (log_debug) plus the serve history
records; the wave's route and verdict lines go through
it like every prior wave's. The engine has no
OpenTelemetry exporter anywhere - full OTEL wiring to
the project's own collector exceeds this wave's scope
and is filed here as a named gap, not silently
skipped.

## Correctness: the bar, and where it was held

The bar is the wave-6 standard: the whole-prefill
hidden fingerprint identical across arms, or a named
and measured reason it cannot be; golden gate PASS on
every timed tree; batch-vs-step route proof PASS.

- Fingerprint: identical in every rep of every arm in
  both windows, at both shapes - 369.1010090652853 at
  512 and 99.85849310085177 at 1,022, the standing
  values. The batched route changes launch grouping
  only; each element is written once, from the same
  source, to the same offset, so there is no summation
  anywhere in the change to regroup.
- Golden gate: PASS in the diagnosis window (patched
  base tree), the A/B window, and the confirmation
  window (teacher-forced 8/8 each time).
- Batch-vs-step route proof (server_proof_wave_e_
  prefill_route): WAVE_E_ROUTE_VERDICT PASS in both
  windows.
- Device proof: KV_APPEND_BATCH_PROOF PASS in both
  windows, legs A/B/C exact=1.
- Host suite on the final tree (7358018): 583 tests,
  0 failed.
- Route evidence in the timing logs: the default arm
  of the A/B reads flag 0 with zero "kv append
  batched" lines; the batched arm reads flag 1 with
  52 batched lines per prefill log (one per layer) and
  zero fallback lines. The confirmation window's
  default arm reads flag 1 / 52 batched lines from the
  table alone; its opt-out arm reads flag 0 / zero.

## Card A/B (lane tree d386d87, same window, medians of 3)

| arm | 512 tok/s (ms) | 1,022 tok/s (ms) | decode spot |
|---|---|---|---|
| default (wave-6 route) | 413.90 (1,237) | 366.83 (2,786) | 36.83 |
| batched (KV_APPEND_BATCH=1) | 464.19 (1,103) | 407.17 (2,510) | (same process family; see confirmation) |

Rep spreads were tight (512: 1,234-1,237 ms default,
1,102-1,104 batched; 1,022: 2,780-2,788 default,
2,504-2,517 batched). The default arm also calibrates
the tree: 413.90 / 366.83 against wave 6's confirmation
readings of 413.57 / 366.83 on the wave-6 tree.

The measured saving is 134 ms at 512 and 276 ms at
1,022, against the diagnosis's priced append of about
160 ms and about 303 ms per prefill (3.071 / 5.832 ms
per layer x 52): the batched route recovers about 84
percent of the priced cost at 512 and about 91 percent
at 1,022. The residue is the two launches per layer
that remain (104 per prefill), the host plan loop, and
bracket slack in the profiled price.

## Confirmation (promoted tree 7358018)

Same window discipline, the C5 tree staged and
verified the same way. Legs: golden gate PASS
(teacher-forced 8/8); the device proof re-run on the
promoted tree (legs A/B/C exact=1, KV_APPEND_BATCH_PROOF
PASS); batch-vs-step route proof PASS; then the timing
set per arm, medians of 3:

| arm | 512 tok/s (ms) | 1,022 tok/s (ms) | decode spot |
|---|---|---|---|
| default (no env) | 466.30 (1,098) | 408.64 (2,501) | 36.66 |
| opt-out (KV_APPEND_BATCH=0) | 412.57 (1,241) | 366.83 (2,786) | 36.45 |

The default arm's flag line reads
prefill_kv_append_batch 1 with 52 batched-append lines
in the prefill log: the table alone turns the route
on, and it reads the A/B batched arm's band back
(464.19 / 407.17). The opt-out arm reads flag 0 with
zero batched lines and reads the wave-6 band back
(413.90 / 366.83 in the A/B window; 413.57 / 366.83 in
wave 6's own confirmation). Fingerprint identical in
every rep of both arms at both shapes. Decode spots
sit inside the campaign's demonstrated harness noise
(~1.9 percent within-run spread) and the route is
prefill-only by construction.

## What is left, re-priced for the next wave

From this wave's diagnosis table, with the append
stage removed (its 2 remaining launches per layer are
inside the residue of every stage's bracket):

1. The FFN projections together: 11.547 ms/layer at
   512 and 21.963 at 1,022 - now the largest block at
   both shapes. The GEMM sub-brackets price the matmul
   itself (gate GEMM 3.04 ms mean at 512 against its
   wave-4 stub ceiling of 1.67): deeper pipelining is
   the standing fallback (wave-5 filing's suspect 5),
   and wave 4 priced about 2.5 ms of headroom per gate
   GEMM at the stub.
2. Attention's partials at 1,022 (18.023 ms/layer):
   the fix is a numerics decision (above), at David's
   desk with the fused-norm gate exception and the
   BF16 KV re-platform. If he grants a named exception
   class for summation regrouping with a measured
   error bound, this becomes the largest single lever
   left in prefill.
3. The projection scratch arena (wave-5 filing's
   suspect 4): 416 fresh F16 scratch allocations plus
   zero-fill launches per prefill, unchanged again;
   the zero_out sub-brackets price the zero-fills at
   about 26 ms per prefill at 512 in aggregate -
   small, but the allocation churn itself is unbracketed
   host time inside the GEMM stage.
4. proj_q / proj_o / proj_attn_gate growth at 1,022
   (1.843 / 1.927 / 1.767 ms/layer): the same GEMM
   family as item 1, at the attention-side shapes.

Then plain decode GEMV tuning (36.5-36.8 tok/s here
against llama's 43.62 at the head-to-head baseline
shape), and the resident verify forward for the draft
race (the E2 gap from the same baseline).

## Caveats

- The mid-batch refusal difference is real and named
  in C1: on a refusal the batched route has launched
  nothing where the per-row route has scattered the
  valid prefix. Both routes abort the prefill, no
  partial result is ever read, and the host cache
  state after the refusal is identical. In the batch
  step the refusal shapes are unreachable by
  construction (the step refuses wraps before the
  append); the difference can only be observed by a
  future caller that appends a batch it has not
  pre-validated.
- The speculative verify forward's append call site
  (src/spec/gpu_verify.mojo) deliberately keeps the
  per-row route in this wave: the verify batches are
  small (2..11), wrap by design, and interleave single
  appends between attention launches; batching them is
  a different shape question and was not priced here.
- The diagnosis window's first run died at the build
  step on a scoping bug in the window-local profile
  patch (a mark variable declared inside the layer
  loop and used after it); the window restored and
  verified clean, the patch was fixed and compile-
  checked locally, and the second run produced every
  diagnosis number above. No tenant or service state
  was affected at any point; the translator CPU probe
  was never touched; port 8080 was left down as found
  in all three windows, and every window's restore
  verified health 200 on 8091 / 18098 / 8095 with VRAM
  back at the tenant baseline.
- A host suite run started before the C1 edits landed
  was contaminated by them and is not used as evidence
  anywhere in this note; the binding suite is the
  final-tree run reported above (583 tests, 0 failed).
- Decode is untouched by construction (the flag is
  read only on the prefill path); the decode spots in
  both windows sit in the established band and are
  reported as no-regression evidence, not as a decode
  measurement.
