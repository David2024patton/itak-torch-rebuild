# Pathways Stage 2: the FP16 cache storage route and the matmul operand slot (2026-12-02)

Lane: lane/paths-f16, built on the landed head 6440d0a0
(the autotune harness landing plus the IQ real-file
filing). Host stage only: everything below is built and
proved on the VM; the card stage is named as owed at the
end and was NOT run by this lane. No push; the landing
rebase is the parent's step, as with every lane.

Stage 2 of the pathways program (design:
bench/mojo-engine-precision-paths-design-2026-12-01.md,
Part 6) named two deliverables: the cache_f16 storage
route - the comparison half of the 16-bit cache pair,
whose whole point is the measured comparison against
cache_bf16 (finer mantissa, narrower range, same price) -
and the matmul operand slot formalized, with the
dequant_bf16 route priced at the real FFN shapes. The
first is built in full below. The second is landed as far
as a host lane honestly takes it: the slot is a real,
tested constraint on the prefill.gemm selection today,
and the dequant_bf16 kernel itself is the named, priced
follow-on (see "The matmul operand slot" - it does NOT
resolve-and-silently-run-f32; it refuses by name until
its kernel exists).

## What was built

### The host FP16 cache: src/kv/cache_f16.mojo (new module)

KvCacheBf16's twin in the second 16-bit format, mirroring
its shape section for section: LayerCacheF16 /
KvCacheF16 / KvCheckpointF16 / PrefixPoolF16 over
List[UInt16] bit-pattern storage, narrowing at append,
widening at every read (cast-on-read at the cache seam),
checkpoint/rewind, the prefix pool under the shared
salted-identity machinery with the dtype door
(path_combo_prefix_dtype_mismatch) shared with the f32
and BF16 pools, and the refusal family mirrored from
kv/cache.mojo by name. Size accounting runs through the
paths module's one bytes-per-element definition at
"f16", so the Glimmer line reprices to exactly
1,826,619,392 B at context 131,072 - asserted in the
tests, and IDENTICAL to the BF16 route's line (see the
repricing note below).

The part that is this stage's own work is the codec
(f32_to_f16_bits / f16_bits_to_f32), because FP16's
shape differs from BF16's in exactly the way the design
warns about (Part 1.2): the range is narrow. The codec's
contract, all of it deliberate and documented in the
module header:

- In range: round-to-nearest-even over the FP16
  representable set, normals and subnormals alike
  (subnormal outputs keep precision down to 2^-24;
  below half of that the result is a signed zero).
- Overflow SATURATES. A finite input whose rounded
  magnitude would pass 65504 (the largest finite
  FP16), and any infinite input, narrows to +-65504;
  the codec never stores an infinity. The alternative
  (refuse by name) was rejected: a cache codec runs
  mid-generate, and one large K value would kill a
  real run; and a stored infinity is worse than a
  saturated value downstream - it poisons every
  softmax that reads it (inf - inf = NaN), where a
  saturated 65504 stays finite and merely large.
- NaN inputs narrow to a quiet NaN pattern, sign kept.
- Widening is exact and total: every FP16 pattern
  widens to the f32 of the same value, subnormals
  normalize, the (never stored) infinity pattern
  widens to f32 infinity, NaN patterns widen to a
  quiet f32 NaN carrying the payload.

Proof: the codec is checked against an INDEPENDENT
reference, not against itself. tests/gen_f16_vectors.py
computes the expected patterns from first principles
with exact rational arithmetic (fractions.Fraction),
implementing the documented contract in value space
rather than transliterating the Mojo bit fields; inside
the generator, every non-saturating finite case is ALSO
checked against CPython's own IEEE half conversion
(struct format 'e') - 6,145 of the 7,364 vectors carry
that second opinion, with zero disagreements, and a
disagreement aborts the generation loudly. The Mojo
test (test_codec_matches_independent_reference) then
requires bit-exact agreement on every vector, narrowing
and widening: narrow mismatches 0, widen mismatches 0,
worst widened-value diff 0.0. The vector set is
adversarial on purpose: both zeros, f32 subnormals, the
2^-25 tie and its neighbors, the subnormal/normal seam
midpoint, ties at several binades, 65504 exact, the
65520 saturation midpoint and one ulp either side,
65536 and beyond, both infinities, NaN payloads, plus
seeded random patterns in three families. The boundary
values are additionally asserted BY NAME in
test_codec_boundary_values_named, so the contract reads
in the test file without the fixture.

### The device FP16 cache: src/gpu/device_kv_f16.mojo (new module)

DeviceKvCacheBf16's twin: DeviceKvCacheF16 conforming
to the gpu.kv_store.DeviceKvStore seam, one K and one V
DeviceBuffer[DType.float16] per layer, the same slot /
ring / checkpoint semantics over device_kv's shared
plan functions and refusal family, its reservation
priced through kv_total_bytes at "f16", and the
grow-only widening pair inherited from the BF16 store's
card-stage fix (so this store does not repeat the
pool-drawn gather OOM the BF16 route's first window
hit). Conversion at the two boundaries only:

- WRITE: the scatter kernels (host append, device-
  resident append, batched append - the standing
  shapes) clamp each element to the FP16 finite range
  first (f16_saturate: +-65504; NaN passes through,
  since both comparisons are false for NaN) and then
  narrow with the hardware cast. The clamp is what
  makes the device narrowing agree with the host codec
  on overflow inputs: the raw cast would produce the
  infinity the codec never stores. Host/device
  agreement over the adversarial set, overflow rows
  included, is a named card proof below.
- READ: cast-on-read, as on the BF16 route:
  gather_visible always materializes widened f32 in
  visible order; attention consumes f32 on this route.

### The construction switch and the model

- gpu/kv_store.mojo: cache_store_route_refusal passes
  "f16" as a built route; the unbuilt text now reads
  "(built routes: f32, bf16, f16)". The trait doc lists
  the third store.
- gpu/kv_checkpoint_route.mojo: the route-blind session
  checkpoint handle gains the FP16 slot (is_f16,
  f16_cp, from_f16); is_bf16 keeps its exact meaning,
  so the landed BF16 session behavior cannot move.
- model/gpu_model.mojo: the kv_f16 field; the
  construction switch builds exactly the resolved
  route's store (the other two park their empty()
  placeholders); kv_total_bytes / kv_next_position /
  kv_checkpoint_session gain the f16 arm; rewind and
  release branch on the handle's is_f16; release_
  reservations gains the arm; and all five layer-step
  branch sites (resident step, batch step, batch step
  with config, verify, verify with buffers) hand the
  layer machinery the FP16 store under cache_dtype
  "f16". On the f32 and bf16 routes every branch reads
  exactly as before.
- The runners needed no change: they already thread
  eff.cache_dtype into construction (the Stage 1
  wiring), so MOJO_ENGINE_CACHE_DTYPE=f16 reaches the
  switch through the standing path.

### The switchboard: f16 resolves (src/config/paths.mojo)

resolve_paths no longer refuses cache_dtype f16:
path_route_unbuilt now names fp8 (stage 3), i8
(stage 4), and fp4 (parked) only. No new knobs: the
registry stays at 82 (52 behavior / 30 memory), 14
sections; the [paths] section is unchanged. No preset
was added: f16_cache earns its place in the preset
table only from the card stage's proofs (the design's
rule, the same door bf16_cache went through), and this
lane ran no card stage, so the table still holds
reference and bf16_cache only.

One combination law landed ahead of its selector:
check_upstream_attn_combination(attn_route,
cache_dtype) in config/paths.mojo raises
path_combo_upstream_attn_needs_bf16_or_fp8_cache when
attn_upstream_bf16 pairs with a cache dtype outside
{bf16, fp8}, emitting the paths.combo diag line before
the raise, in the resolution pattern. The
attention-route selector itself lands with Half B; the
law is landed now because cache_f16 is the route that
makes the refusal matter, and it is unit-proved
directly (see Host proof). To be plain about the fact
it encodes: AN FP16 CACHE DOES NOT UNLOCK UPSTREAM
ATTENTION. The upstream kernel's dtype gate accepts
BF16 or FP8; FP16's finer mantissa does not change the
gate. cache_f16 is served by the engine's own kernels
through cast-on-read, exactly like cache_bf16 in
Half A.

### The matmul operand slot

What the slot is after this stage, exactly:

- The slot FORMALIZED as a constraint (built, tested):
  MOJO_ENGINE_MATMUL_OPERAND was, since Stage 1,
  recorded on EffectiveFlags and emitted in the
  telemetry path.combination event, but nothing
  consumed it. dispatched_flags now applies it on BOTH
  dispatch branches, in the fuse_gate_up_set pattern
  (an explicitly set knob binds; an unset knob
  constrains nothing):
  - operand=f32: the dequant_f16 family flags AND the
    prefill_wmma / prefill_wmma_wide flags are vetoed
    (both families stage 16-bit operands for the
    tensor cores), so prefill resolves to the
    reference F32 GEMM route. A paths.operand diag
    line records the veto.
  - operand=f16: the base prefill_dequant_f16 flag is
    stood on (an operator-set True stands as set);
    the family's variant flags keep the resolution
    they earned from the table / config.
  - unset: no constraint; the default combination is
    bit-identical (proved by the contrast pairs in
    test_matmul_operand_constraint_binds_prefill).
- The dequant_bf16 route (operand=bf16): STILL
  REFUSES path_route_unbuilt, and the refusal text now
  names the owed follow-on precisely - the dequant_
  bf16 kernel pair (the BF16 dequant pass plus its
  BF16-operand WMMA GEMM) and its card pricing window.
  Nothing resolves to dequant_bf16 while silently
  running f32 operands; that was the failure mode the
  brief for this stage named, and the slot stays
  honest by refusing.

The priced design note for that follow-on (the
design's instruction: price the route before building
it, and let a priced no stand as a result):

- The dequant pass is bandwidth-bound and writes
  2-byte values either way: the same bytes move for
  F16 and BF16 operands, so the pass itself cannot
  run faster in BF16.
- On gfx1100 the WMMA instructions run F16 and BF16
  operands at the same rate; there is no tensor-core
  throughput prize for BF16 on this card.
- The values being dequantized are K-quant weights
  carrying roughly 4-5 bits of real precision per
  value. F16's 10-bit mantissa already holds them
  near-exactly (the standing dequant_f16 route is
  bit-exact against its f32 reference at the operand
  level by construction of the comparison); BF16's
  8-bit mantissa would round them FURTHER - a real
  precision loss bought with the two items above
  priced at zero gain.
- Expected verdict when priced on the card: dequant_
  bf16 wins nowhere on this hardware and files as a
  measured loser (selectable=False, the wave-32
  precedent). The kernel build is owed only if a
  future measurement contradicts this price model;
  the card pricing leg is named in the owed list so
  the model gets its chance to be wrong in public.

## Knob, route, and refusal names as built

- Knobs: none added. MOJO_ENGINE_CACHE_DTYPE=f16 now
  resolves instead of refusing; MOJO_ENGINE_MATMUL_
  OPERAND gains its constraint semantics (f32 veto /
  f16 stand-on / bf16 refusal, all pre-existing names).
- Routes: cache_f16 (kv.storage). Presets: unchanged
  (reference, bf16_cache); f16_cache NOT seeded - it
  has no proof yet.
- Refusals: path_combo_upstream_attn_needs_bf16_or_
  fp8_cache (new, the combination law);
  path_route_unbuilt for cache fp8 / i8 / fp4 and for
  matmul route dequant_bf16 (text updated to name the
  owed kernel pair); the construction switch's
  path_route_unbuilt text now lists the built routes
  as f32, bf16, f16. The kv_* / gpu_kv_* families are
  shared with the other stores unchanged.
- Diag lines (phase kv.cache / gpu / model, the
  stores' standing shapes): "kv cache built
  route=cache_f16 ...", "device kv built
  route=cache_f16 ...", the append / gather / widen-
  pair / checkpoint lines under route=cache_f16, and
  (phase paths) "paths.operand constraint=f32
  vetoed=dequant_f16_family,wmma_family" /
  "paths.operand constraint=f16 route=dequant_f16".
  The telemetry path.combination event already carries
  path.matmul_operand and path.cache_dtype from
  EffectiveFlags; no exporter change was needed.

## The Stage 2 boundary, stated plainly

- Defaults did not move. The default combination is
  the reference combination; CACHE_DTYPE defaults to
  f32, and the operand constraint is inert unless the
  knob is explicitly set. The suite's default-
  combination tests (golden records, standing facts)
  are the regression proof, and they pass unchanged.
- The two 16-bit cache formats price IDENTICALLY
  (2 bytes per element through the one definition):
  1,826,619,392 B at Glimmer geometry and context
  131,072, 1,024 B per position per layer. Choosing
  between cache_bf16 and cache_f16 is purely a
  rounding question - BF16 keeps f32's range with a
  7-bit mantissa; FP16 keeps a 10-bit mantissa inside
  a narrow range with saturation at the edge. Which
  one Glimmer's cache prefers is a measurement, and
  it belongs to the card stage.
- FP16 does not unlock upstream attention (above).
- The host cache and the switchboard are fully
  proved on host. The device store is built and its
  pure surface is proved on host; its kernels have
  never run. Nothing in this filing claims a device
  result.

## Host proof

Suite: tests/run_tests.sh under pixi run, every step
in its own order: the wave_c and test-list self-tests
(passed silently, as designed), WMMA_GATE PASS,
GPU_SPEC_GATE PASS (including the full runner build,
which compiles the model's new branch sites and the
FP16 store's host chain), all 92 TestSuite files, the
diag suite with the seam on (3/3), the twelve config
probe sections, and the engine hello (mojo-engine
1.07). Summed from the run logs: 692 tests across the
92 files, 0 failed (22 new over the base's 670: the
two f16 test files' 18, three new paths tests, one
new route test), 695 with the diag run - against 673
summed at the base. One environment note, recorded
plainly: the single-process run was killed twice by
the VM (a /tmp wipe, then a SIGTERM at ~110 minutes
under multi-lane contention) with zero failures in
everything that had run; the suite was completed as
that run's first 46 files plus two continuation
chunks over files 47-92 plus the tail, each chunk
running run_tests.sh's own commands in its order.
The tuner self-tests (tools/tuner/run_tuner_tests.sh,
outside the engine suite) also pass unchanged, 15/15:
the operand constraint did not move the referee's
recorded expectations.

Per-file results from this lane's own runs:
- tests/test_kv_cache_f16.mojo (new, in lists/kv.txt):
  12/12 - the codec against the independent reference
  (7,364 vectors, 0 narrow mismatches, 0 widen
  mismatches, worst widened diff 0.0), the boundary
  values by name, exact-row round trips, narrowed
  read-back (a 70000.0 element reads back at exactly
  65504.0 through the cache seam), window wrap and
  eviction, the mirrored refusal family, checkpoint /
  rewind at bit level with snapshot bytes at the f16
  price, the Glimmer size accounting (1,826,619,392 B,
  1,024 B/position), the prefix round trip at bit
  level, salt isolation, and the dtype door in both
  directions across the new route.
- tests/test_device_kv_f16_vm.mojo (new, in
  lists/gpu.txt): 6/6 - bytes per position (1,024 at
  row 256), f16_saturate as the codec's device half
  (in-range untouched including the boundary, overflow
  clamped, NaN passed through), total bytes at
  Glimmer geometry (1,826,619,392, half of f32, equal
  to bf16), the consecutive-slot rule, the shared
  refusal surface, checkpoint snapshot byte pricing.
- tests/test_config_paths.mojo: 20/20 (17 at base) -
  f16 resolution (own knob and as an override over
  the bf16_cache preset), the unbuilt list without
  f16, the repricing read-back extended to f16
  (total equal to bf16's, asserted), the operand
  constraint (veto and stand-on, each with its
  unset-contrast pair), and the upstream combination
  law (f16 / f32 / i8 refuse by name; bf16 / fp8
  pass; attn_f32 passes over every dtype).
- tests/test_gpu_model_route_vm.mojo: 4/4 - the
  construction validation table with f16 built, the
  third store's empty() placeholder and pricing, and
  the f16 load plan pricing like bf16's.

## Card measurements owed (the Stage 2 window's list)

One window on the RX 7900 XTX, under the standing
card-window discipline, on a tree where this lane has
landed. The window owes, in order:

1. The construction leg: build the model under
   MOJO_ENGINE_CACHE_DTYPE=f16; the load plan's KV
   line reads back 1,826,619,392 B (from
   3,653,238,784 B at f32); the model's own diag line
   reports route=f16 with the same figure; the f32
   and bf16 constructions still build their own
   stores on the same tree.
2. The golden gate on cache_f16: the teacher-forced
   first-8 tokens against the standing golden
   [13796, 26, 1573, 373, 290, 2167, 26899, 1212].
   The Tier question is the stage's headline: does
   FP16 also hold Tier 1 (token-identical), as BF16
   did?
3. The route's own fingerprint pair at 512 and 1,022
   stored, with its DISTANCE from the reference pair
   (368.83943708986044 / 99.86595419794321) reported,
   never hidden - and the same pair under the
   bf16_cache preset for the three-way read.
4. The drift bound, measured then frozen: worst
   absolute logit difference of the FP16 route
   against the f32 reference over the battery,
   compared in the open against BF16's frozen 0.02.
   This is the comparison the whole stage exists for:
   if FP16's finer mantissa buys a smaller bound at
   the same price, the numbers say so; if the narrow
   range costs more than the mantissa buys, they say
   that instead.
5. Decode at 18 / 512 / 2,048 stored and prefill at
   512 / 1,022, against the BF16 route's filed costs
   (decode ~8% under f32 at short depth, ~2% at 512,
   level at 2,048) - the FP16 scatter clamp is one
   extra instruction per element over BF16's raw
   cast; whether it shows in the timings is measured,
   not assumed.
6. Host/device codec agreement ON DEVICE: rows of
   the adversarial set (overflow values, subnormal
   producers, NaNs) appended through the device
   scatter kernels and read back raw; the stored
   patterns must equal the host codec's patterns bit
   for bit, overflow rows included.
7. Needles at 56K and 123K under cache_f16, and the
   verify wrap legs at 2,100 / 4,300 stored (the
   speculative session over the FP16 checkpoint
   handle).
8. The dequant_bf16 price check (the priced note
   above): IF the window's time allows, a minimal
   BF16-operand WMMA measurement at the real FFN
   shapes to confirm or contradict the model - the
   kernel pair itself is built only on a contradiction.
9. The preset question, for David: if legs 2-7 pass,
   f16_cache is seeded in the preset table as data
   (never the default) with its proofs recorded, the
   same door bf16_cache went through. Until then the
   route is reachable by its knob only.
