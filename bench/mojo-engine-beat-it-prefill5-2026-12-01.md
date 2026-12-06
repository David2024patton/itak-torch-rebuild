# Mojo engine: Beat-It Wave 5, the GQA-grouped attention (2026-12-01)

Status: COMPLETE (diagnosis, build, A/B window,
promotion, confirmation window, full suite green;
landed - see the landing record in the handback).

Parent filings: bench/mojo-engine-beat-it-prefill-
2026-12-01.md (Wave 1: the dequantize-once route),
bench/mojo-engine-beat-it-prefill2-2026-12-01.md
(Wave 2: the big-tile GEMM), bench/mojo-engine-
beat-it-prefill3-2026-12-01.md (Wave 3: the
vectorized dequant pass), bench/mojo-engine-beat-
it-prefill4-2026-12-01.md (Wave 4: the double-
buffered GEMM; prefill 294.25 tok/s @512, 227.21
@1,022 at the promoted default). Wave 4's re-ranked
suspect list ordered this wave: re-price the whole
prefill layer from measurement first, because the
non-GEMM share now leads, and attack the measured
leader. The re-price convicted attention, not the
GEMM, and this wave attacks it: the batched tiled
attention kernel launches one block per (batch
element, Q head, split), so every block re-reads
its element's full causal K/V span from device
memory - for Glimmer's geometry (32 Q heads over
2 KV heads) the same span is read 16 times. The
grouped kernel launches one block per (element,
KV head, split), stages each K/V tile once into
shared memory, and runs all 16 Q heads of the
group against it.

Base: mojo-max-engine ed60faf (the Wave 4 landing).
Host suite at base: 556 tests, 0 failed (run on
this VM against the lane tree; the count matches
Wave 4's filed final-tree count exactly).

## 1. Diagnosis (card, pristine base tree)

Method: a window-local profiling patch (never
committed) added sync-bracket stage timers
(perf_counter_ns plus a context synchronize)
around every stage of gpu_layer_step_batch_cfg and
GpuGlimmerModel.prefill_batch, plus zero_out /
dequant / gemm sub-brackets inside the projection
path keyed by slot name, all gated by
MOJO_ENGINE_PREFILL_PROFILE (unset: no syncs, no
prints). The patched binary with the variable OFF
read 1,744 ms at 512 tokens, inside the pristine
calibration band (1,718-1,735 ms), so the patch is
timing-neutral when off; with it on, the brackets
add about 2-3 percent to the totals. Profiled runs:
512 tokens, reps 0 and 1; 1,022 tokens, rep 0. The
stage sums reconcile to 99.8 percent of the layer
total at 512 and 99.9 percent at 1,022.

Calibration on the pristine tree in the same
window: 295.44 tok/s at 512 and 228.38 at 1,022,
against Wave 4's promoted-default confirmation of
294.25 / 227.21 - the window is calibrated. Routes
read dbuf=416 and dqfast=416 of 416 projections.
The whole-prefill hidden fingerprint read
369.1010090652853 at 512 and 99.85849310085177 at
1,022 in every run of both windows of this wave,
pristine, profiled, and both A/B arms.

Per-stage cost at 512 (per layer, mean over layers
2..51 of the profiled runs; layer total 33.435 ms):

| stage | ms | share |
| --- | --- | --- |
| attention | 9.136 | 27.4% |
| proj_ffn_down | 4.162 | 12.5% |
| proj_ffn_up | 3.658 | 11.0% |
| proj_ffn_gate | 3.523 | 10.6% |
| download | 3.189 | 9.6% |
| kv_append | 2.888 | 8.6% |
| upload | 2.585 | 7.7% |
| proj_attn_gate | 0.914 | 2.7% |
| proj_o | 0.880 | 2.6% |
| proj_q | 0.859 | 2.6% |
| proj_k | 0.391 | 1.2% |
| proj_v | 0.390 | 1.2% |
| swiglu | 0.207 | 0.6% |
| ffn_post | 0.117 | 0.4% |
| post_attn | 0.111 | 0.3% |
| in_norm | 0.086 | 0.3% |
| qk_norm | 0.085 | 0.3% |
| rope | 0.083 | 0.2% |
| ffn_in_norm | 0.059 | 0.2% |
| attn_gate_elem | 0.045 | 0.1% |

Per-stage cost at 1,022 (layer total 85.779 ms):
attention 39.233 ms (45.8%), proj_ffn_gate 7.697
(9.0%), proj_ffn_down 7.529 (8.8%), proj_ffn_up
7.089 (8.3%), kv_append 5.774 (6.7%), upload 5.245
(6.1%), download 5.218 (6.1%), proj_attn_gate
1.921, proj_o 1.904, proj_q 1.662.

Buckets at 512: all projection stages about 44.3
percent (the GEMM kernels alone 12.40 ms per
layer, the dequant passes 2.04, zero_out about
0.24); host crossings (upload plus download) 17.3
percent; everything else about 2.6 percent (2.4 percent in the named small stages, 0.2 percent unaccounted in the stage sum).

Slot sub-stages at 512 (mean per call): ffn_down
gemm 3.455 + dequant 0.597; ffn_up gemm 3.079 +
dequant 0.514; ffn_gate gemm 2.995 + dequant 0.494;
attn_gate gemm 0.749; attn_o gemm 0.717; attn_q
gemm 0.717 + dequant 0.139; attn_k gemm 0.346;
attn_v gemm 0.342; zero_out 0.018-0.055.

Root causes, from the code behind the numbers:

- Attention: attention_batch_tiled_kernel launches
  one block per (element, Q head, split); every
  block re-reads its element's full causal K/V span
  from device memory. K+V traffic is about 4.3 GB
  per layer at 512 (about 470 GB/s effective at
  9.14 ms) - a 16x GQA redundancy, and it grows
  quadratically in the causal span (4.3x from 512
  to 1,022). This corrects the wave-2-era estimate
  (attention near 5.6 percent at 512) that Wave 4's
  re-ranking carried: the direct sync-bracket
  profile supersedes it.
- kv_append: _kv_append_batch_device loops rows on
  the host, two kv_batch_scatter_kernel launches
  per row (1,024 launches per layer at 512, about
  5.64 us per row) - launch-bound, not
  bandwidth-bound. Its total per prefill is about 144 ms at 512 and about 289 ms at 1,022 (2.888 / 5.774 ms per layer over the 50 profiled layers): exactly linear in batch.
- upload/download: prefill_batch chains layers
  through host List[Float32] - an upload at each
  layer start and a download (with synchronize) at
  each layer end, each with element-wise host fill
  loops and fresh buffer allocations. Cross-layer
  device residency is the fix shape.
- Projections internally: a create_zero_f32 (alloc
  plus zero kernel), a dequant launch, a GEMM
  launch, and a fresh rows-by-cols F16 scratch
  allocation per projection call (416 scratch
  allocations per prefill).
- Embed (one-time per prefill, outside the layer
  loop): embed_gather 30.06 ms at 512 and 62.88 ms
  at 1,022 (58.7 us per token at 512, 61.5 us per token at 1,022, prefill_batch loops
  gpu_embed_token per token, each a launch plus a
  download plus a synchronize); embed_norm 6.29 /
  11.55 ms (a host round trip in
  _plain_rms_norm_batch).

Lever chosen: the GQA-grouped batched attention
kernel. It removes the 16x K/V re-read, the single
largest priced item at both shapes, without
touching numerics: the per-head float path is
preserved operation for operation (ascending-dim
score dots, tile-max fold, the same alpha rule,
ascending-t partial sums), so each head's partials
are bit-identical and the merge kernel and partial
layout are untouched. The other leaders are named
follow-ups (section 4), not this wave: one modular
change per wave is the campaign's pattern.

## 2. What was built

Five commits on lane/beat-it-prefill5:

- C1 (43c8d00) attention_batch_tiled_gqa_kernel in
  src/model/gpu_layer_batch.mojo: one block per
  (batch element, KV head, split); the block stages
  each K/V tile once into shared memory and
  computes all group Q heads against it. LDS at
  the production tile 32 is 35,136 bytes; at tile
  64, 53,568 bytes, inside the 64 KiB device limit
  (accounted by the pure attention_gqa_lds_bytes).
  Coverage refuses by name
  (gpu_layer_attention_gqa_unsupported): Q heads
  not dividing into KV heads, group over 16
  (ATTN_GQA_MAX_GROUP), head_dim over the kernel
  family's cap. The grouped CPU mirror
  (attention_batch_gqa_partials_cpu) and the host
  tests (tests/test_attention_gqa_cpu.mojo) prove
  the grouped partials EXACTLY equal to the
  per-head twin's across group sizes 1, 2, 4, and
  16 (including Glimmer's geometry), splits that
  leave trailing splits empty for early elements,
  and tiles 8/16/32; merged rows exactly equal the
  causal twin's.
- C2 (6b5f60d) the knob: MOJO_ENGINE_PREFILL_
  ATTN_GQA in src/config/prefill.mojo (strict
  "0"/"1" spellings, off by default), registered
  in the settings file (registry 67 to 68 knobs,
  44 behavior / 24 memory), with parse and settings
  tests mirroring the Wave 4 knob's.
- C3 (5c01d96) wiring: the flag threads config ->
  dispatched_flags / apply_dispatch (new variant
  attn_gqa at the new site prefill.attention,
  asked at both bench shapes unless the operator
  opted out; an operator-set flag stands) ->
  EffectiveFlags -> both runners ->
  GpuGlimmerModel -> gpu_layer_step_batch_cfg ->
  _attention_batch_tiled_buf, whose diag line gains
  a " gqa=1" marker when the grouped launch runs.
  The spec verify path keeps the per-head kernel
  (the site is prefill.attention; the knob is
  prefill-only). Pre-promotion, the dispatch tests
  pinned the two seeded asks as loud misses. The
  GPU spec compile gate passes with the new kernel
  instantiated for gfx1100.
- C4 (a95fb3c) the device proof,
  tests/server_proof_attention_gqa.mojo: the
  per-head launch and the grouped launch over
  identical device buffers at three fixtures
  (Glimmer geometry; a splits-engaged shape; a
  small-tile shape), merged outputs required
  BIT-IDENTICAL, plus the per-head launch checked
  against the CPU causal twin at the attention
  family's bar.
- C5 (this landing) promotion: seeded attn_gqa
  rows at both shapes (identity claimed, as a
  design guarantee), the pairing walker gained the
  attn_gqa branch asserting the identity claim,
  the dispatch tests flipped from loud misses to
  hits, and the DECISIONS.md entry.

## 3. Card windows

All windows in ~/gpu-beatit5-window-2026-12-01/ on
the RX 7900 XTX, RUNBOOK discipline (phase lock,
git-archive staging with sha256 verification -
stamp plus five file hashes - the Glimmer
container's restart policy pinned to no before the
drain and restored after, entry baseline healthy
before any drain, restore verified after every
window: /health 200 on 8091/18098/8095, 8080 down
as found under David's keep-down order, the niced
CPU translator probe never touched). The golden
gate (TEACHER_FORCED_GPU 8/8 on
tests/server_proof_gpu_generate.mojo) passed on
every tree timed; every timing set's decode leg
read golden_first8_match 1 with verdict OK.

Diagnosis window (pristine ed60faf plus the
window-local profile patch on a second staged
tree): section 1.

A/B window (lane tree at C4, a95fb3c; medians of
3 per-rep processes, phase-split invocation, one
model build per process; the timing harness is
the wave-4 timing9 plus the new flag threaded
through, window-local as timing10):

| arm | @512 reps ms | @512 tok/s | @1,022 reps ms | @1,022 tok/s |
| --- | --- | --- | --- | --- |
| default (wave-4 route) | 1718/1721/1723 | 297.50 | 4473/4474/4490 | 228.43 |
| ATTN_GQA=1 | 1519/1519/1525 | 337.06 | 3363/3368/3376 | 303.44 |

The grouped arm is 1.13x at 512 and 1.33x at
1,022 over the same tree's default arm (the
default arm re-read 297.50/228.43 against the
diagnosis calibration's 295.44/228.38, so the
window is calibrated). Route lines in the grouped
arm: gqa=52 of 52 attention launches, with the
projection route untouched (dbuf=416, dqfast=416);
in the default arm gqa=0. The whole-prefill hidden
fingerprint is identical across arms at both
shapes (369.1010090652853 at 512,
99.85849310085177 at 1,022) - the wave-4 strong
bar, met exactly, as the bit-identity argument
said it must be. The C4 device proof ran first in
the same window: ATTN_GQA_PROOF PASS, exact=1 on
all three fixtures (per-head-vs-twin leg: cosine
0.9999999999999981 / 0.999999999999995 /
0.9999999999999992, rel 1.34e-07 / 4.36e-07 /
1.52e-07, all at bar). Decode spot checks:
37.27 tok/s (default) and 36.68 (grouped) - one
decode process per arm, inside the harness's
historical spot noise; the flag routes only the
prefill attention, and both legs' golden verdicts
are OK with identical first-8 matches.

Implied attention cost after the fix (arm delta
over 52 layers, not a direct profile): about
5.26 ms per layer at 512 (was 9.14) and about
17.96 ms at 1,022 (was 39.23). The grouped kernel
halves the 512 cost and better than halves the
1,022 cost, but attention remains the largest
single stage at 1,022: the per-head score and
accumulate work is still serialized inside each
block in phases, and the K/V tiles are re-staged
per element (the batch shares nothing across
elements by design - each element has its own
causal span).

Confirmation window (promoted tree at C5,
f84b3d2; same discipline, fresh staging and
builds): the no-env default arm read the grouped
route on all 52 layers (gqa=52) and reproduced
the A/B arm - 334.42 tok/s at 512 (reps
1529/1531/1531 ms) and 303.17 at 1,022
(3360/3371/3373 ms), fingerprint identical,
verdict OK. The opt-out arm
(MOJO_ENGINE_PREFILL_ATTN_GQA=0) read the Wave E
route back exactly (gqa=0): 295.78 tok/s at 512
(1729/1731/1735 ms) and 227.72 at 1,022
(4480/4488/4491 ms) - the wave-4 band - with the
same fingerprint and verdict OK. The C4 device
proof passed again on the promoted tree
(exact=1 on all three fixtures).

## 4. Remaining gap and next suspect

Prefill at the promoted default: 334.42 tok/s at
512 tokens, 303.17 at 1,022. Against llama-bench pp512
995.99 (bench/baseline-session-2026-11-06.md leg 1(a)),
the gap is ~3.0x (995.99 / 334.42); the head-to-head's
840 is a 433-token server timing, not a 512 bar. Against
the fork's 931.92 (@433-token prompt, server timings) it
is ~2.8x at unmatched shape.

Re-ranked suspects for the next wave, from this
wave's own price table:

1. Cross-layer device residency plus a
   device-resident embed gather: upload plus
   download are 17.3 percent of the layer at 512
   (5.77 ms) and 12.2 percent at 1,022, and the
   per-token embed loop costs another 58.7 us per token at 512 (61.5 at 1,022)
   before layer 0. The layer chain already
   runs on device buffers internally; the host
   round trip per layer is the seam.
2. Batched KV append: one scatter launch per K/V
   for the whole batch instead of two per row
   (2.89 ms per layer at 512, 5.77 at 1,022,
   launch-bound at about 5.64 us per row).
3. Attention, second pass: the grouped kernel's
   in-block phases still serialize the per-head
   score/accumulate work; a wider per-block
   parallelization (more of the 128 threads on the
   head-by-position task grid, or one block per
   (element, KV head) with splits merged in-block)
   is the remaining attention lever, priced at
   about 5.3 ms per layer at 512 and about 18.0 ms
   at 1,022 by this wave's arm delta.
4. Projection call overheads: a zero-fill launch
   and a fresh F16 scratch allocation per
   projection (416 of each per prefill); a
   persistent scratch arena is a small, safe win.
5. Deeper GEMM pipelining stays the fallback
   (Wave 4 priced its remaining headroom at about
   2.5 ms per gate GEMM against the stub ceiling).
   Plain decode GEMV tuning and the resident
   verify forward remain the campaign's queued
   waves after prefill.

Caveats, all named: the profile patch's sync
brackets add about 2-3 percent to the profiled
totals, so the stage shares are shares of the
profiled run, not of the pristine binary (the
arm-delta numbers above are from unpatched
binaries and are unaffected). The diagnosis ran
one profiled rep at 1,022 by design; no rep in
any window was dropped or excluded - every rep
taken is printed in the tables. The base host
suite run overlapped this lane's first edits in
wall-clock time; its 556/0 result matches Wave
4's filed count, and the final tree's full suite
run is the landing gate regardless.
