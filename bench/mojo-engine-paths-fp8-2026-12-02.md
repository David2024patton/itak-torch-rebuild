# Pathways Stage 3: the FP8 cache storage route, Tier 2 (2026-12-02)

FP8 storage for the KV cache: one byte per element plus F32
scale side data, widening to F32 at read. There is no FP8
math on gfx1100 and this route claims none: it is storage
and bandwidth only, exactly as the design's stage 3 scope
(bench/mojo-engine-precision-paths-design-2026-12-01.md,
Part 6) states in its first paragraph. The route is Tier 2
by the design's Part 4.1: token identity against the F32
reference is NOT promised. The combination carries its own
frozen golden record (defined below), publishes its drift
against the reference, and earns the fp8_economy preset
name only if David accepts the Tier 2 card evidence. No
preset is seeded by this build, and no default changes.

Lane: lane/paths-fp8, base 6440d0a08a5eb39cfbd5eabbbd5063c36db98955
(the landed tree: wave 12, Pathways Stage 1, IQ decoders,
the tuner, and the IQ real-file filing). Host build only;
the card stage is owed and its list is filed below.

## The scale-layout decision (made before the codec, per the design's open question fp8_scale_layout)

The design leaves stage 3 one open layout question: FP8
bytes carry F32 scale side data, but at what granularity -
one scale per row, or one per block? The stage's probe
(bench/mojo-engine-paths-fp8-probe-2026-12-02.py, run
2026-12-02 on this lane) simulated the exact codec this
stage builds (OCP E4M3 grid: 1 sign bit, 4 exponent bits
bias 7, 3 mantissa bits, NaN only at S.1111.111, max
normal 448, subnormals to 2^-9; per-block scale =
max_abs(block) / 448 in F32; round-to-nearest-even onto
the grid) over 4,000 synthetic rows per kind at Glimmer
row geometry (256 elements = 2 KV heads x 128): K-like
rows with per-channel lognormal gains and three fixed
~20x outlier channels per head (the documented K-cache
structure), V-like rows with milder gains and no boosted
channels. Per-row relative L2 error of the round trip
(the attention-relevant measure: reads are dot products):

| block (elements per scale) | scales per row | K relL2 median | K relL2 p99 | K relL2 worst | V relL2 median |
|---|---|---|---|---|---|
| 256 (per-row) | 1 | 0.01515 | 0.02912 | 0.03416 | 0.02548 |
| 128 (per-head) | 2 | 0.01268 | 0.02617 | 0.03115 | 0.02493 |
| 64 | 4 | 0.00940 | 0.02219 | 0.02671 | 0.02405 |
| 32 | 8 | 0.00750 | 0.01913 | 0.02448 | 0.02266 |

Scale bytes at full Glimmer context (1,783,808 stored
positions, K and V, F32 scales), against the element
line of 913,309,696 B: per-row 14,270,464 B (1.56%),
per-head 28,540,928 B (3.12%), block 64 57,081,856 B
(6.25%), block 32 114,163,712 B (12.50%). Elements above
1% of their row max never exceeded 25% own-magnitude
error under any layout (share 0.0000 in every row of the
probe): the error lives in the small elements, which is
why the L2 measure, not a per-element bound, is the
honest yardstick for this format.

DECISION: per-head blocks. One F32 scale per (position,
K-or-V, KV head); a block is exactly one head vector
(head_dim elements). Scales live in SIDE BUFFERS beside
the code buffers, never interleaved. Reasoning:

1. K is the range-bound axis and the only axis where
   layout matters much: V error is grid-bound (the 3-bit
   mantissa rounding each element against itself), moving
   only 0.0255 to 0.0227 across all four layouts, while
   per-row scaling costs K ~19% more error than per-head
   (0.01515 vs 0.01268 median) to save 1.56 points of
   overhead. Per-row is the worst trade on the table.
2. Per-head aligns the scale with the engine's own read
   seam. Every consumer reads one head vector at a time
   (key() / value() on the host cache, the visible-order
   gather's per-head consumption on device): the scale
   an element widens under is its own head's scale, the
   scale index of element i in a row is i // head_dim,
   and no arbitrary block arithmetic enters the kernels,
   the checkpoint plan, or the prefix pool.
3. Sub-head blocks (64, 32) keep buying K error down
   (0.0094, 0.0075) at 2x and 4x the scale bytes, and
   split a head's vector across scales in every consumer
   named above. That is a quality dial, not a soundness
   question: if the card stage's needle evidence argues
   the per-head error is too coarse at depth, narrowing
   the block is a change contained in the FP8 codec
   module family (the scale-index function and the scale
   accounting), argued from filed card numbers. Stage 3
   builds the layout whose accounting is simplest to
   keep honest.
4. Side buffers, not interleaved: the device seam's
   buffers are flat per-layer arrays indexed
   arithmetically (slot * row_len), and the shared
   checkpoint plan restores rows by the same arithmetic.
   Interleaving scales into the code stream would couple
   every offset in every kernel to the scale cadence.
   Side data also prices visibly: the load plan carries
   the scale bytes as their own line (kv_scale below),
   never folded silently into the element price.

The format, frozen by this decision: codes are OCP E4M3
bytes; scale = max_abs(block) / 448 in F32, over finite
magnitudes only (a NaN element takes the NaN code under
any scale; an infinite element saturates to the max
code; an all-zero or all-non-finite block stores scale 0
with zero codes, except that a block whose finite max is
so small that max/448 underflows F32 stores scale =
max_abs, so its values still round-trip proportionally);
widening is grid_value * scale, with the NaN code
widening to a quiet NaN. The codec is pure integer bit
arithmetic on both host and device (no FP8 hardware
types anywhere), so host/device agreement is the same
algorithm, not two casts that must be reconciled.

Priced totals at Glimmer geometry (context 131,072),
asserted by this stage's tests through the one
bytes-per-element definition plus the FP8 scale
accounting: elements 913,309,696 B + scales 28,540,928 B
= 941,850,624 B total reservation; 512 B elements + 16 B
scales = 528 B per position per layer.

## The Tier 2 golden record

Format (version 1), a text record of one fact per line:
header lines naming the format version, the route
(cache_fp8), the tier (2), the source of the record, the
layout line, and the stream definition; then the frozen
facts: per-layer FNV-1a hashes of the widened read-back
in visible order, and the first widened K and V values
of layer 0 position 0. The record is the FP8 route's
OWN record: it freezes what THIS route stores and reads
back, and is never compared against, or mixed with, the
F32 reference golden record. The model-level record
(the golden prompt run on the real model under this
combination) is the card stage's to generate in the
same format family; the owed list below names it.

The first record is host-generated from the host codec
path: tests/probes/probe_fp8_golden.mojo drives a
defined deterministic stream (a two-layer pattern, one
global and one windowed at 4, Glimmer head geometry,
values from a fixed integer generator) through
KvCacheFp8 - appends past the window wrap, a checkpoint
and rewind, more appends - and prints the record. The
checked-in record lives at tests/golden/cache_fp8_record.txt
(regenerate with bench/mojo-engine-paths-fp8-golden-2026-12-02.sh);
tests/test_kv_cache_fp8.mojo re-derives the stream and
refuses if the cache's read-back moves off the record.

## Correction (2026-12-02, build time)

The stage brief carried the Glimmer element line as
913,809,696 B. The design doc (Part 6) and the tree's one
accounting definition agree on 913,309,696 B (1,783,808
stored positions x 512 B); the accounting test convicted
the transposed figure during this build, and every figure
in this filing and in the code is the corrected one:
elements 913,309,696 B + scales 28,540,928 B =
941,850,624 B.

## What was built (lane/paths-fp8, base 6440d0a0, NOT pushed)

- C0 0b1d99f5: this filing's skeleton, the scale-layout
  decision above, the probe, the lane status file.
- C1 166184b4: resolution + the read-route combination
  rule (src/config/paths.mojo, src/config/__init__.mojo;
  tests/test_config_paths.mojo 21/21; the tuner self-test
  updated: the fp8 single resolves, f16 takes the unbuilt
  exemplar slot). resolve_paths takes the resolved
  attention route (default: the standing attn_f32) and
  refuses cache_fp8 paired with a route that cannot read
  widened rows by path_combo_fp8_needs_read_route, naming
  both routes; the capability table is closed (attn_f32
  and attn_upstream_bf16 read widened rows). fp8 left the
  path_route_unbuilt dtype set; f16 stays stage 2, i8
  stage 4, fp4 parked. No fp8_economy preset seeded.
- C2 c9a48e31: the host codec + cache + prefix pool
  (src/kv/cache_fp8.mojo; tests/test_kv_cache_fp8.mojo,
  registered in tests/lists/kv.txt).
- C3 8d0aa95a: the device store (src/gpu/device_kv_fp8.
  mojo), the kv_store refusal table (fp8 built), the
  checkpoint handle's fp8 arm, and the codec bit-helper
  refactor that lets the device kernels call the host
  codec's own functions (tests/test_device_kv_fp8_vm.
  mojo 5/5; six fp8 kernels compiled for gfx1100, 6
  sidecars from the enqueue probe).
- C4 6693a37c: the load plan's honest fp8 pricing
  (src/gpu/load_plan.mojo: _kv_price, LoadPlan.
  kv_scale_bytes, summary kv_scale=; tests/test_load_
  plan.mojo 18/18, tests/test_gpu_model_route_vm.mojo
  4/4).
- C6 6bad5f87: the Tier 2 golden record (probe, record,
  regeneration script, and the suite test that holds it).
- C5 b59801dd: the model wiring (src/model/gpu_model.
  mojo): three construction slots, every layer / prefill
  / verify / session branch selecting kv_fp8 on the
  route; the full runner chain compiles for gfx1100
  with the route wired (94 kernel sidecars, 5 from
  gpu/device_kv_fp8; the sixth kernel, the read-back
  gather, is proof-surface only in the runner chain and
  compiled in C3's probe). Committed after C6 because
  its compile proof ran while the golden record landed;
  the build order was C5's wiring first, C6's record
  second, in the working tree throughout.
- C7 (this landing): the relational map refreshed
  in-lane (node PL-CACHE-FP8 LIVE, wires W155-W159;
  98 nodes / 159 wires), this filing completed, the
  DECISIONS build record, the lane status closed.

## Host proof (real counts)

- tests/test_config_paths.mojo: 21/21, including the
  fp8 resolution through the standing route, the closed
  read-route capability table, and the by-name refusal.
- tests/test_kv_cache_fp8.mojo: 18/18, including the
  codec round-trip distribution (8,112 significant
  elements at Glimmer head geometry: worst relative
  error 0.0588, mean 0.0221, against the grid's 1/16
  guarantee for elements at or above 1% of block max),
  the scale-layout boundary tests (block max at a head
  boundary, zero block, subnormal-scale block, NaN/Inf
  elements, saturation), checkpoint/rewind restoring
  codes and scales, the Glimmer accounting assertions
  (913,309,696 / 28,540,928 / 941,850,624 / 528), the
  prefix pool at stored level with salt isolation and
  the dtype door in both directions, and the golden
  record test.
- tests/test_device_kv_fp8_vm.mojo: 5/5 (device totals,
  per-position 528 B, the consecutive-slot rule, the
  shared refusal surface, checkpoint snapshot byte math
  for codes + scales).
- tests/test_load_plan.mojo: 18/18 (the fp8 plan's hand
  arithmetic, and the context yield repricing the
  scales: budget-forced context 4107, scales 196,960).
- tests/test_gpu_model_route_vm.mojo: 4/4.
- Tuner self-tests (tools/tuner/run_tuner_tests.sh):
  15/15.
- Full suite (tests/run_tests.sh): 703/703 PASS
  (base tree 673; +30 tests from this stage), both
  shell gates PASS (wmma disassembly; gpu spec compile
  gate including the gfx1100 runner build), config
  probes ok, exit 0.
- gfx1100 compile proof: the six device fp8 kernels
  (enqueue probe, 6 .amdgcn sidecars) and the full
  runner chain (the suite's gpu_spec_compile_gate
  rebuilds it; also built directly at C5, exit 0).
- The default combination is untouched on host: every
  suite test that held the standing combination before
  this stage holds it now, and the only behavioral
  delta anywhere is behind CACHE_DTYPE=fp8 (whose
  opt-out is the standing f32 route itself).

## Owed to the card stage (NOT run by this build)

1. The route's own golden gate on the real model: the
   golden prompt under the cache_fp8 combination,
   checked against a model-level Tier 2 record in the
   same format family as tests/golden/cache_fp8_
   record.txt (the host record freezes the codec path;
   the card record freezes the model path).
2. The fingerprint pair under cache_fp8 (prefill at
   512 and 1,022) PLUS its distance from the reference
   pair (368.83943708986044 / 99.86595419794321),
   reported, never hidden: Tier 2 publishes its drift.
3. The drift bound: worst logit diff against the f32
   route at the filed shapes, measured, then frozen as
   this route's bound (the bf16 route's 0.02 is that
   route's number, not this one's).
4. Needles at 56K and 123K under the route.
5. Wrap legs: resident-verify wrap streams at
   histories 2,100 and 4,300 under the route
   (checkpoint/rewind over code+scale snapshots on
   device).
6. Load-plan read-back on card: a build one byte under
   the fp8 plan total refuses gpu_budget_exceeded with
   the full accounting, scales named; a build at the
   plan total stands.
7. Host/device codec agreement on real rows: device
   read-backs against the host codec's widening of the
   same rows (one algorithm by construction; the card
   proves it on real data, including the scatter's
   shared-memory max reduction against the host's
   serial block max).
8. Speeds: decode at 18 / 512 / 2,048 stored and
   prefill at 512 / 1,022 under the route, against the
   standing f32 figures, reported as measured.

Only after this evidence exists does the fp8_economy
preset question reach David; nothing in this build
seeds it or moves any default.

## Landing note (2026-12-03, merged tree)

Landed by rebase onto 58328583 (the IQ4_XS follow-on
landing, over Half B over Stage 2 over the relational-map
package); the eight build commits above stand as the
build record, with these reconciliations made at the
rebase and recorded here:

- Combination law: ONE upstream-attention law on the
  merged tree (check_upstream_attn_combination raising
  upstream_attn_combo_error verbatim, resolve_attn_route
  delegating, enforced at resolution on both dispatch
  branches, at model construction, and at the batch
  pre-append gate). This stage's rule
  (path_combo_fp8_needs_read_route, closed table in
  attention_route_fp8_read) lands alongside it. The law
  admits cache_fp8 by name, so fp8 + upstream now
  RESOLVES at dispatched_flags; the route's store gate
  still refuses the pairing at serve time because the
  route's operand feed is BF16-built - the FP8 operand
  feed is the unbuilt piece (asserted in
  tests/test_attention_upstream.mojo).
- Seam: DeviceKvCacheFp8 satisfies the current
  DeviceKvStore trait, including Half B's
  gather_visible_bf16, refusing by its own name
  (gpu_kv_store_no_stored_bf16: its rows are E4M3 codes,
  not stored BF16). The checkpoint handle carries four
  slots (f32, bf16, f16, fp8); the model builds exactly
  the named store across four slots.
- Map: wires W155-W159 above are W162-W166 on the merged
  tree (renumbered at the rebase). Validator recount:
  99 nodes (83 LIVE incl. 24 paused, 12 PLANNED,
  4 ABSENT) / 166 wires (149 live, 13 planned, 4 absent),
  validator clean; visuals regenerated.
- Registry: no knob added; the merged tree counts 83
  knobs (53 behavior / 30 memory), 84 effective lines.
- Two stale-base test examples were moved to the
  still-unbuilt route of the merged tree (cache_i8):
  test_dispatched_flags_refuse_illegal_combinations and
  the tuner referee's unbuilt leg; the f16 legs now
  assert the built Stage 2 route resolves.
- Merged-tree host proof: full suite under
  tests/run_tests.sh PASS, exit 0: 734 TestSuite tests
  (95 files; 704 at the base head + 30 from this stage)
  plus the 3-test diag phase, 737 run / 737 passed /
  0 failed, both shell gates and the config probes
  green; tuner self-tests 15/15.

The card stage list above remains owed in full; the
fp8_economy preset question reaches David only after
that evidence exists.
