# Pathways Stage 1, Half A: the BF16 cache storage path stands behind its switch (2026-12-02)

The design is bench/mojo-engine-precision-paths-design-2026-12-01.md.
Its ruling: precision is a set of switches, never a one-way
re-platform; every viable path is built as its own module with
its own named dispatch route, selected by settings flags, each
with its own golden gate and fingerprint against the Float32
reference. This lane builds Stage 1, Half A: the cache_bf16
STORAGE path, host-side build only. No card window ran in this
lane; the card measurements are a separate, later dispatch and
are listed as owed at the end of this note. No default changed,
no preset was promoted, nothing was pushed.

Base: mojo-max-engine 14cf990 (the OTEL exporter landing).
Lane: lane/paths-bf16.

## What was built

### The switchboard: src/config/paths.mojo (new module)

One file, one job: the paths module owns the selectors, the
preset table, the one bytes-per-element definition, and the
combination resolution.

- PathsKnobs: MOJO_ENGINE_PATH_PRESET, MOJO_ENGINE_CACHE_DTYPE,
  MOJO_ENGINE_CACHE_LAYOUT, MOJO_ENGINE_MATMUL_OPERAND,
  MOJO_ENGINE_ACTIVATION_DTYPE, each slot knob with its *_set
  record (the prefill modules' pattern), plus the preset's
  source layer.
- The preset table as data (path_presets()): today it holds
  exactly ONE row, reference (every slot on its standing
  route). Reading of design Part 3.3, recorded here so it is
  not re-litigated: a preset name is added to the table only
  after its combination has been tested as a combination in a
  filed window and a DECISIONS.md entry records it. bf16_cache
  is therefore NOT in the table in Half A; selecting it (or
  any other unearned name) refuses paths_bad_preset as an
  unknown preset name. The resolution machinery is fully
  exercised through the reference base plus explicit slot
  overrides.
- cache_bytes_per_element(cache_dtype): THE definition
  (f32 = 4, bf16 = 2, f16 = 2, fp8 = 1, i8 = 1; fp4 refuses
  path_route_unbuilt, a half-byte parked route has no honest
  integer price; an unknown dtype refuses
  paths_bad_cache_dtype).
- resolve_paths(knobs): preset values as the base layer, each
  explicitly set slot knob overriding its slot, then legality
  refused by name (below). Emits the selection record through
  the diag seam (phase "paths") and returns it: one
  paths.select line (preset + source) and one paths.slot line
  per slot (slot, route, source in preset / knob / default).

### Resolution wired into dispatch (src/dispatch/table.mojo)

EffectiveFlags gains the design's recorded text fields: the
preset name plus the nine slot values (cache_dtype,
cache_layout, matmul_operand, activation_dtype, rope_recipe,
weight_format, device_path, sample_path, attn_state_layers),
each defaulted to its standing value.
dispatched_flags runs resolve_paths AFTER the standing variant
resolutions, on BOTH branches, so an illegal combination
refuses by name even with tuned dispatch off (the paths are
not part of the tuned table), and stamps the four paths-owned
fields from the resolution. The other fields keep their
standing values until their axes land (rope native, weights
gguf, device gpu, sampler host, no state layers).

### The repricing: one definition, four sites

The 4-bytes-per-element literal is gone from all four sites
the design named; each now consumes cache_bytes_per_element:

- kv/cache.mojo: kv_size_accounting (gains a defaulted
  cache_dtype parameter) and KvCheckpoint.snapshot_bytes.
- gpu/device_kv.mojo: kv_buffer_bytes (same parameter) and
  DeviceKvCheckpoint.snapshot_bytes.

kv_total_bytes and gpu/load_plan's plan_load /
plan_for_gpu_model thread the same parameter, and the three
runner plan calls that have a resolved combination in scope
(two in generate_main, one in serve_main) pass
eff.cache_dtype. The two lower-level prefill helper call
sites, which take raw figures and have no config in scope,
keep the f32 default. The draft cache's per-position price
stays the caller's figure (design Part 7.1 leaves the draft's
repricing to the draft axis's own stage).

Read-back at Glimmer geometry (52 layers, 13 global + 39
windowed at 2048, 2 KV heads, head dim 128, context 131,072),
asserted by tests on both the host accounting and the device
total:

- f32: 3,653,238,784 B total; 2,048 B per position.
- bf16: 1,826,619,392 B total; 1,024 B per position. Exactly
  half, as the definition requires.

### The host BF16 cache: src/kv/cache_bf16.mojo (new module)

- The codec: f32_to_bf16_bits with explicit
  round-to-nearest-even on the dropped half (ties go to the
  even pattern; NaN narrows to a quiet NaN, never to an
  infinity; infinities pass through), and bf16_bits_to_f32
  via the tree's proven high-half copy (kernels/dequant).
  Storage is BF16 bit patterns (List[UInt16]) so the host
  store and the device store agree bit for bit.
- KvCacheBf16: KvCache's surface and refusal family
  (kv_zero_dimension, kv_invalid_window, kv_shape_mismatch,
  kv_out_of_order_position, kv_position_evicted,
  kv_position_not_written, kv_invalid_kv_head,
  kv_invalid_layer, the kv_checkpoint_* family). Append
  takes f32 rows (already rotated, per design Part 1.1) and
  narrows at write; every read widens back to f32. That
  widening is the host cast-on-read boundary: the CPU
  attention twin consumes the same key / value / key_row /
  value_row seam and runs unchanged. Checkpoints snapshot
  BF16 bits; snapshot_bytes prices through the definition
  at bf16. Size accounting runs kv_size_accounting at
  "bf16".
- PrefixPoolBf16: PrefixPool's contract over BF16 bit rows
  (store reads the stored bits through key_row_bits /
  value_row_bits, never a widen-and-renarrow round trip;
  materialize widens into the append seam, which re-narrows
  exactly). The salted identity machinery is kv/prefix's own
  (same chained hashes, same isolation refusal counted and
  emitted, same stats shape, same LRU and pool-full rules).
- The dtype record: PrefixPool gains a cache_dtype field
  ("f32" from new(); new_typed stamps a validated record),
  KvCache gains cache_dtype() answering "f32", and
  kv.prefix.check_prefix_cache_dtype(pool_dtype, cache_dtype)
  is the one door: on a mismatch it emits the paths.combo
  line (phase "paths") and raises
  path_combo_prefix_dtype_mismatch naming both dtypes.
  PrefixPool.store / materialize check it against the
  cache's answer; PrefixPoolBf16 checks it the same way.

### The device BF16 cache: src/gpu/device_kv_bf16.mojo (new module)

DeviceKvCacheBf16: DeviceKvCache's twin with
DeviceBuffer[DType.bfloat16] storage, built on device_kv's
shared pure surface (kv_append_refusal, kv_slot_of,
kv_capacity_positions, device_kv_checkpoint_plan,
device_kv_checkpoint_restore_indices, kv_total_bytes at
"bf16" for the reservation).

- Write boundary (narrowing scatter kernels, hardware cast):
  append (host rows via one-row f32 staging, synchronizes
  like the f32 host append), append_device (resident f32
  buffers, NO synchronize, wave 10's append structure and
  the Wave F rule), append_batch_device (wave 7's plan
  shape: validate and commit every slot in append order,
  then one kv_scatter_rows_bf16_kernel launch per K/V for a
  consecutive slot run, per-row launches otherwise;
  bit-identical under either shape).
- Read boundary (cast-on-read): gather_visible ALWAYS
  materializes an f32 buffer in visible order through the
  widening gather kernel, even when the raw slot order
  already matches, because attention consumes f32 in every
  Half A route; the raw BF16 buffer is never handed to an
  f32 consumer. read_key_row / read_value_row widen through
  the same kernel into f32 staging. The scratch-pool
  ownership contract matches the f32 gather's materialized
  path.
- Checkpoints: BF16 snapshot buffers over the shared plan;
  snapshot_bytes prices through the definition at bf16.
- Build emits the route's first-use line (route, layer
  count, reserved bytes, bytes per position) on the diag
  seam; appends, gathers, checkpoints, and rewinds all log
  with route=cache_bf16.

### Settings, telemetry, probes

- Registry: the five paths knobs join knob_specs() under
  the new [paths] section. PATH_PRESET, CACHE_DTYPE,
  CACHE_LAYOUT, ACTIVATION_DTYPE are MEMORY class (a live
  change refuses by name as settings_reload_restart_required
  through plan_reload, whose merged config keeps the running
  values); MATMUL_OPERAND is BEHAVIOR class. Registry totals:
  79 knobs (50 behavior, 29 memory), 14 sections, 80
  effective-record lines. tests/test_config_settings.mojo's
  count assertions were updated by exactly the new knobs'
  contribution (74 to 79, 13 to 14 sections, 49/25 to 50/29,
  from_default 72 to 77 in the two-from-file test).
- Telemetry: the dispatch.resolve span now carries a
  path.combination event with the resolved route per slot
  (path.preset, path.cache_dtype, path.cache_layout,
  path.matmul_operand, path.activation_dtype,
  path.rope_recipe, path.weight_format, path.device,
  path.sampler_route), per the design's Part 5.2 contract.
  The span's existing attributes are unchanged.
- Probe: tests/config_probe.mojo prints the five paths
  values; tests/probes/probe_config_paths.sh (wired into
  run_tests.sh beside the other per-module probes) asserts
  the defaults, the bf16 override, that unbuilt values load
  as config (legality is resolution's job), and the five
  paths_bad_* refusals naming their env vars.

## Knob, route, and refusal names as built

Knobs (settings section [paths]): MOJO_ENGINE_PATH_PRESET
(memory, default reference), MOJO_ENGINE_CACHE_DTYPE
(memory, default f32), MOJO_ENGINE_CACHE_LAYOUT (memory,
default contiguous), MOJO_ENGINE_MATMUL_OPERAND (behavior,
default f32), MOJO_ENGINE_ACTIVATION_DTYPE (memory, default
f32).

Routes: cache_f32 (standing), cache_bf16 (built here),
cache_f16 / cache_fp8 / cache_i8 / cache_fp4 (named,
unbuilt), layout_contiguous (standing), layout_paged
(named, trigger-gated), act_f32 (standing), act_bf16 /
act_f16 (named, parked), matmul operands f32 (standing),
f16 (legal, stage 2 prices it), bf16 via route name
dequant_bf16 (named, unbuilt).

Refusals, all named and all emitted on the diag seam before
the raise where the design asks for it:

- Parse: paths_bad_preset, paths_bad_cache_dtype,
  paths_bad_cache_layout, paths_bad_matmul_operand,
  paths_bad_activation_dtype.
- Resolution: path_route_unbuilt (slot + route + the stage
  that builds it) for cache_f16 (stage 2), cache_fp8
  (stage 3), cache_i8 (stage 4), cache_fp4 (parked),
  act_bf16 / act_f16 (parked, stage 5), and the bf16 matmul
  operand (route dequant_bf16, stage 2).
  path_combo_paged_needs_trigger for layout_paged. Choice
  recorded: design Part 2.4 groups the paged route with the
  unbuilt set, but Parts 3.2 and 7.3 give it this dedicated
  combination name; resolution raises the dedicated name.
  For fp8, path_route_unbuilt fires in Half A; the design's
  path_combo_fp8_needs_read_route takes over in stage 3,
  when the storage route exists and only the read route is
  missing.
- Prefix: path_combo_prefix_dtype_mismatch.
- The remaining combination refusals the design names
  (path_combo_upstream_attn_needs_bf16_or_fp8_cache,
  path_combo_state_needs_budget,
  path_combo_state_needs_fitted,
  path_combo_safetensors_dtype) belong to the
  upstream-attention, state, and weight-format axes, whose
  selectors do not exist yet; no combination Half A's
  resolution can form reaches them. They land with their
  stages.

Diag (phase "paths"): paths.select, paths.slot (one per
slot per resolution), paths.combo before every resolution
refusal. Route first-use lines on kv.cache / gpu phases
carry route=cache_bf16.

## The Half A boundary, stated plainly

Model construction still builds the f32 caches. Selecting
CACHE_DTYPE=bf16 today resolves the route, records it on the
effective flags and the telemetry span, reprices the load
plan, and stands on two complete BF16 stores (host and
device) behind the slot; it does not yet swap the model's
cache construction, because the layer machinery consumes
DeviceKvCache's raw f32 buffers concretely (key_buffer /
value_buffer feed the attention launches), so the
construction switch is a layer-machinery change, not a cache
swap. That wiring belongs to the card-window stage that
exercises the route end to end (and Half B's
decode.attention site is where route wiring of this kind
lands). Nothing about the boundary is silent: an over-budget
bf16 plan still meets construction's own f32 reservation,
which refuses by name if it does not fit.

Two smaller scopings in the same spirit: the matmul operand
knob is parsed, resolved, recorded, and reload-classed here;
its enforcement on the prefill.gemm selection is stage 2
work (the design prices the operand slot in stage 2). The
draft cache follows the combination's dtype by the design's
default (Part 7.1) only as a recorded decision; its
repricing and its BF16 acceptance are measurements owed
below.

## Host proof

Full suite on the lane tree (pixi run bash
tests/run_tests.sh): run_tests: PASS, 649 tests run, 649
passed, 0 failed, against the landed base's 615. The 34 new
tests:

- tests/test_config_paths.mojo (16): defaults are the
  reference combination; parser accepts and named refusals;
  the preset table holds only earned presets; resolution
  lines and per-slot override; unbuilt-route, paged,
  activation, and matmul refusals by name; the
  bytes-per-element definition incl. fp4's refusal; the
  Glimmer repricing read-back (3,653,238,784 vs
  1,826,619,392); the settings-file layer and
  settings_unknown_key under [paths]; the reload classes
  (cache dtype refused by name, matmul operand applied);
  dispatched_flags recording and refusing.
- tests/test_kv_cache_bf16.mojo (13): codec exactness,
  round-to-nearest-even ties both ways, NaN and infinity,
  round-trip drift bound and fixed point; cache parity with
  the f32 cache for representable rows; reads are the
  codec's widening for non-representable values; windowed
  wrap eviction; append refusals mirroring f32; checkpoint
  / rewind restoring bits with halved snapshot bytes; size
  accounting at Glimmer geometry; BF16 prefix round trip at
  bit level; salt isolation; the dtype door in both
  directions.
- tests/test_device_kv_bf16_vm.mojo (5): the device total
  halved at Glimmer geometry through kv_total_bytes; buffer
  bytes and per-position price; the consecutive-slot plan
  rule; the shared append refusal surface; checkpoint plan
  snapshot byte arithmetic at bf16.

Default-combination bit-identity: the standing suite is the
proof. Every standing host harness (the prefill fingerprint
pair 369.1010090652853 at 512 and 99.85849310085177 at
1,022, the golden first-8 fixtures, the dispatch, KV,
prefix, spec, and serve suites) passes unchanged on the
lane tree; the only standing test file edited is
test_config_settings.mojo, and only its registry counts.
With no paths knob set, resolution yields the standing
route in every slot and the four byte sites compute the
identical figures through the definition at f32.

## Card measurements owed (the Stage 1 window's list)

Filed here so the window dispatch carries them verbatim:

1. The Tier 1 golden question, golden_bf16_token_identity:
   the teacher-forced golden gate under cache_bf16 (first-8
   [13796, 26, 1573, 373, 290, 2167, 26899, 1212]).
2. The fingerprint pair at 512 and 1,022 under cache_bf16,
   and its distance from the reference pair
   (369.1010090652853 at 512, 99.85849310085177 at 1,022).
3. The drift harness run for the route: worst logit diff
   against the reference combination, and the bound frozen
   from that measurement.
4. Decode tok/s at 18, 512, and 2,048 stored (against the
   wave-9 attention curve at the same depths).
5. Prefill tok/s at 512 and 1,022.
6. Needle proofs at 56K and 123K claimed depths.
7. The load-plan KV line read back from the card build:
   3,653,238,784 B at f32 to 1,826,619,392 B at bf16,
   context 131,072.
8. The verify wrap legs on the resident verify with the
   BF16 cache: histories 2,100 (one wrap) and 4,300 (two
   wraps), identical verdicts required.
9. The draft-cache BF16 acceptance measurement (design
   open question draft_cache_dtype): DFlash acceptance with
   its cache at the combination's dtype against its f32
   record.
10. Host/device codec agreement: the host codec's explicit
    round-to-nearest-even against the hardware cast in
    device_kv_bf16's scatter kernels, row for row.
11. The session-level construction wiring itself: the
    model's cache construction switched to the BF16 stores
    behind the resolved route (the Half A boundary above),
    proven by the legs in this list running end to end.

Until that window files, cache_bf16 is held to Tier 1 and
the bf16_cache preset stays out of the preset table.

## Card stage: the construction switch and the Stage 1 window (2026-12-02)

Half A stopped at the construction boundary: the layer
machinery consumed DeviceKvCache's raw f32 buffers
concretely, so construction built the f32 caches whatever
the resolution said. The card stage removes that boundary
and runs the owed list. Lane commits over the Half A head
(e413ad3, itself rebased onto 28e060618, the wave 10 A/B
filing head):

- C1 (a093dbb): the device KV store seam.
  src/gpu/kv_store.mojo declares DeviceKvStore, the exact
  surface the layer machinery consumes (position state,
  the append slot/commit pair, the planned-batch scatter,
  the visible-order gather, the row read-back), plus
  cache_store_route_refusal, the construction switch's
  validation table (f32 and bf16 built; f16/fp8/i8/fp4
  refuse path_route_unbuilt; anything else
  paths_bad_cache_dtype). src/gpu/kv_checkpoint_route.mojo
  is the route-blind session checkpoint handle (the two
  stores snapshot into different checkpoint types; the
  speculative session holds the handle, the model's
  wrappers are its only producers and consumers).
- C2 (5ca7d61): both stores conform. DeviceKvCache and
  DeviceKvCacheBf16 gain cache_dtype(), empty() (the
  unbuilt placeholder for the model's unused-route slot),
  and gather_is_owned(); the batch scatter kernels and
  the consecutive-slot rule move from
  model/gpu_layer_batch.mojo into gpu/device_kv.mojo as
  the f32 store's own scatter_row_at_slot /
  scatter_batch_planned (pure copies, moved verbatim;
  gpu_layer_batch re-exports the names for its standing
  importers), and the BF16 store's planned-batch scatter
  is extracted into the same two methods (launch shapes
  unchanged).
- C3 (910cab6): the layer machinery goes generic over
  the seam: gpu_layer_step (hostchain, buf, cfg,
  resident), gpu_layer_step_batch (buf, cfg),
  gpu_layer_step_verify (host, buf), the resident and
  verify attention entries, and the batch append helpers
  all take [Store: DeviceKvStore]. The host-chained
  attention now reads its K/V through the store's
  visible-order gather (at first_vis == 0 the f32 gather
  returns the raw buffers themselves, so the standing
  launch is buffer-for-buffer); ownership is the store's
  own predicate.
- C4 (4e73ab2): the construction switch itself (item
  11). GpuGlimmerModel gains cache_dtype (last
  constructor parameter, default "f32") and a second
  store slot. __init__ validates the route through
  cache_store_route_refusal BEFORE any device work, then
  builds exactly one store at its own repriced
  reservation and parks the other route's empty()
  placeholder. Every forward branches per layer loop and
  hands the generic machinery the built store; on the
  f32 route the branch always takes the standing side.
  kv_total_bytes() / kv_next_position() read the built
  store; the session checkpoint, rewind, and release
  wrappers (kv_checkpoint_session / kv_rewind_session /
  kv_release_session_checkpoint) route through the
  handle, and spec/gpu_session.mojo calls only those.
  Construction emits its route line on the diag seam
  (gpu model cache route=<dtype> kv_bytes=<built
  store's total>).
- C5 (83fc48b): the runners thread the resolved route:
  generate_main's phases and serve_main pass
  eff.cache_dtype into plan calls and construction;
  serve reads the built store's bytes via
  kv_total_bytes().
- C6 (0548c63): host proof and the card harness.
  tests/test_gpu_model_route_vm.mojo (the route
  validation table, both stores' placeholders and
  halved pricing, the bf16 plan fitting where the f32
  plan refuses load_plan_over_budget) joins the model
  test list; tests/server_proof_paths_bf16.mojo is the
  card harness (one leg per process per item);
  bench/paths-bf16/window_driver.sh is the window
  driver. Host suite on the C6 tree: run_tests PASS,
  652 summed tests, 0 failed (649 Half A + 3 new).

### Window 1 (tree 0548c63, 2026-12-02 16:57-17:17Z)

Full RUNBOOK discipline: phase lock, git-archive staging
with sha256 spot-verification, tenants drained (VRAM
33,247,232 B), witness sampling throughout, restore
verified after (8091 and 18098 health 200, glimmer
container up, 8080 down, lock free). The port-8096
adapter-eval server was not active; nothing of it was
drained.

What window 1 proved before it hurt itself:

- Item 1, golden_bf16_token_identity: PASS, 8/8 under
  cache_bf16 ([13796, 26, 1573, 373, 290, 2167, 26899,
  1212]), win logits within ~2e-4 of the f32 arm's.
  The f32 arm in the same window: 8/8.
- Item 2, fingerprints: the f32 arm reproduced the
  standing pair EXACTLY (369.1010090652853 at 512,
  99.85849310085177 at 1,022), so the default
  combination is bit-identical on the card with the
  wiring in. The bf16 pair: 370.1548028867692 at 512
  (distance +1.0537938214839, relative 2.86e-3) and
  100.05427617952228 at 1,022 (distance
  +0.19578307867051, relative 1.96e-3). These are
  whole-vector sums over the 6,656-wide last row; the
  per-element scale is item 3's drift.
- Item 3, drift: worst logit diff 0.016389608 (at
  index 9588), worst hidden-element diff 0.08312988,
  argmax identical (301 on both arms) at the 512-token
  prefill. PROVISIONAL THRESHOLD for the route
  (single-shape observation), from this measurement:
  worst logit diff at the filed shape <= 0.02 with
  argmax identity and the golden gate at 8/8; a future
  window past the threshold has moved.
- Item 10, codec agreement: PASS, 0 mismatches on all
  four checks (append + append_device, K and V;
  append_batch_device, K and V), over adversarial rows
  carrying exact BF16 halfway ties at several scales,
  subnormal-scale tinies, large magnitudes, and both
  infinities. The host round-to-nearest-even codec and
  the device scatter kernels' hardware cast agree row
  for row.
- Item 8, wrap legs: PASS at both histories. At 2,100
  (one wrap) and 4,300 (two wraps): BF16 resident
  verify == BF16 host-chained (identical), the BF16
  token stream == the f32 resident stream, and
  proposed=12 / accepted=12 on every arm.
- Items 4 and 5 (partial): prefill level with the
  reference (below, window 2's complete table); decode
  f32 36.84 at 18 stored and 26.51 at 512; bf16 34.09
  at 18, 26.02 at 512, 21.25 at 2,048.

Window 1's three failures, all diagnosed from its own
logs:

1. The combined construct leg OOM'd on its SECOND
   in-process full-context build (the MAX allocator's
   cached 21.55 GB chunk fragments; largest free block
   3.39 GB against a 71.30 MB request). The leg broke
   the RUNBOOK's one-model-build-per-process rule.
   Split into construct (plan lines only),
   construct_one <dtype>, and construct_refusal in C8.
   The plan lines themselves printed fine and are
   item 7's read-back (below).
2. The combined decode leg OOM'd the same way on its
   THIRD in-process build (f32 at 2,048 stored). Split
   per depth in C8.
3. BOTH needle legs OOM'd at ~2,400 steps with 21.54
   GB in use. This one is an ENGINE defect the wiring
   introduced, not a harness fault: the BF16
   gather_visible drew an exact-size buffer from the
   runtime scratch pool on every call (stored x row
   elements). The pool parks buffers by EXACT size
   (gpu/scratch.mojo), so a decode whose stored count
   grows every step pinned a fresh size class per step
   and memory grew quadratically until the card filled.
   The f32 route never materializes on the common path,
   which is why only the BF16 legs died. Fixed in C7:
   the BF16 store owns a grow-only WIDENING PAIR (one K
   buffer, one V buffer, 1.5x growth steps; peak
   <= ~402 MB for the pair at full context, inside the
   scratch envelope's accounting), gather_visible
   materializes into it, and gather_is_owned is False
   on the BF16 route (store-owned, never released;
   reuse is safe on the context's single in-order
   queue, the wave-8 arena's argument). The same fix
   covers the batched-prefill attention site, which
   gathers per layer and never released the pool draw.
   Values are unchanged: the widening kernel writes the
   same widened rows; window 2's golden win logits are
   bit-identical to window 1's.
   Also in window 1: both DFlash runner legs refused
   spec_dflash_device_budget (the draft's device ledger
   is 8,667,880,448 B at the default context 131,072,
   over the 3,762,384,896 B remainder after the
   target's reservation). The legs now pin
   MOJO_ENGINE_CONTEXT_LEN=8192, which shrinks both the
   target reservation and the draft capacity (C8).

### Window 2 (tree 8c0be23, 2026-12-02 17:33-23:50Z)

Same discipline, staged and verified the same way;
host suite on the tree: run_tests PASS, 652 summed,
0 failed. Every leg of window 1 re-ran on the fixed
tree; the record below is window 2's unless a line says
window 1.

- Item 7, load-plan read-back: plan kv_bytes
  3,653,238,784 (f32) -> 1,826,619,392 (bf16) at
  context 131,072, weights 16,743,567,360 both, totals
  20,933,677,056 -> 19,107,057,664. Read back from the
  BUILT models (construct_one): f32 kv_total_bytes
  3,653,238,784 with 52 f32 layers and the bf16 slot
  empty; bf16 kv_total_bytes 1,826,619,392 with 52
  bf16 layers and the f32 slot empty. Item 11's
  construction switch is thereby proven end to end:
  construction builds exactly the store the resolved
  route names, at its repriced reservation.
- Item 11's refusal side: a bf16 build at one byte
  under its plan total refuses at construction's own
  reservation: "gpu_budget_exceeded: resident total
  19107057664 B (weights 16743567360 + kv 1826619392 +
  scratch 536870912) exceeds the cap 19107057663 B".
- Item 1: golden 8/8 under bf16 again, win logits
  bit-identical to window 1 (the C7 fix moved no
  values). Item 2: window 2 reproduced window 1
  exactly: the f32 arm at the standing pair, the bf16
  pair at 370.1548028867692 / 100.05427617952228 with
  the same FNV hashes (14226644033721898876 at 512,
  2616772786465081156 at 1,022). Item 3: drift
  identical (worst logit diff 0.016389608 at 9588,
  worst hidden 0.08312988, argmax 301 both). Item 10:
  PASS again. Item 8: PASS again (2,100 and 4,300,
  identical verdicts, 12/12 on every arm).
- Item 4, decode tok/s (this harness's shape: logits +
  step per token, host argmax; medians of 12 after 3
  warmups):
    stored   f32     bf16
    18       36.86   34.01
    512      26.56   26.14
    2,048    21.18   21.29
  The BF16 route costs ~8% at 18 stored and ~1.6% at
  512 (the widening gather's work), and is level at
  2,048 stored where attention dominates. Against
  wave 9's attention curve the shape is the same: the
  cache route is not the decode wall at depth.
- Item 5, prefill tok/s (prefill_batch, steady reps):
  f32 468.62 / 467.46 at 512 and ~408 at 1,022; bf16
  466.07 / 465.15 at 512 and ~408 at 1,022. Both f32 reps read below the standing default's 468.86 at 512 (468.62 / 467.46, mean 468.04, -0.18%); this window does not re-confirm 468.86, it reads 0.05% to 0.30% under it, and no noise band for this harness is on file to call that level.
- Item 9, draft acceptance: window 2's DFlash legs
  cleared the budget refusal at CONTEXT_LEN=8192 and
  then hit spec_verify_t_out_of_range at the compiled
  SPEC_VERIFY_MIN_T default of 2 (the runner's T=1
  verify), identically on both routes; that boundary
  is wave 10's filed contract question, not a cache
  defect, and no default was changed for it. The
  supplementary window (2026-12-03 00:00-00:02Z,
  queued behind another lane's window on the phase
  lock; driver change C9 pins
  MOJO_ENGINE_SPEC_VERIFY_MIN_T=1, wave 10's proven
  value) ran both legs clean: DFlash with the target
  cache at f32: 11 rounds, 22 proposed, 4 accepted
  (0.1818); with the target cache at bf16: 11 rounds,
  22 proposed, 4 accepted (0.1818). Identical counts:
  the BF16 target cache does not move DFlash
  acceptance in this run. The lookup draft source's
  acceptance under the BF16 target cache is the wrap
  legs': 12/12 proposed and accepted, streams
  identical to f32. The DFlash draft cache itself has
  NO dtype route in this build: the speculator's
  cache is its own f32 store, untouched by the
  combination, so draft_cache_dtype files as: the
  draft cache stays f32 in Stage 1; its repricing
  under a combination is unbuilt and unmeasured, a
  named follow-on, not a silent default.
- Item 6, needles under cache_bf16: depth 56,000
  PASS (pass=1, generated " 73914. The quick",
  prefill 4,559 s) and depth 123,000 PASS (pass=1,
  same generated text, prefill 16,863 s). The vault
  code buried at the claimed depth is recalled
  correctly at both depths through BF16 storage, and
  the witness log shows VRAM flat at 23,412,707,328 B
  across both legs (the C7 fix's signature: no
  per-step growth at any depth).
- Restore, window 2: verified after the window (8091
  and 18098 health 200, 8080 down, lock free), with
  one incident owned here: during the 6.3-hour window
  another workstream removed the
  deploy-glimmer-llama-1 container and its locally
  built image (deploy-critics-llama:local) and
  recreated cortex-cortex-1 and
  cortex-cortex-surrealdb-1. The wrapper's restore
  start therefore failed on the missing container.
  The tenant was restored by hand from its own stack
  definition: the image rebuilt from
  critic-workbench/deploy/Dockerfile.llama and the
  service recreated with docker compose up -d
  glimmer-llama; verified Up with restart policy
  unless-stopped, model loaded, listening on 8095,
  /health ok, and a live completion answered as
  glimmer-30b. The supplementary window's own restore
  then cycled it normally.

### Verdict

TIER 1 HOLDS for cache_bf16. The golden gate is 8/8
token-identical in both windows, the speculative
streams are token-identical to the reference at both
wrap histories, the drift leg's argmax is identical,
and the route's own record is frozen: fingerprint pair
370.1548028867692 at 512 / 100.05427617952228 at
1,022, drift threshold worst-logit-diff <= 0.02 at the
filed shape. Threshold basis, stated plainly: Provisional threshold: worst-logit-diff <= 0.02 at the filed shape (one 512-token prefill, one prompt); this is a single-point observation with 1.22x headroom, not a measured bound; it becomes a bound only after the drift harness runs at least 8 distinct prompts at 512 and 1,022 and the threshold is set at or above the observed maximum across prompts. The 0.02 threshold is frozen from a single distinct measurement (worst logit diff 0.016389608 at index 9588, 512-token prefill, window 1); window 2 reproduced that measurement bit-identically, which proves determinism, not variance, the threshold carries 1.22x headroom over one point and no prompt-to-prompt spread stands behind it. Per design Part 3.3 the bf16_cache preset
is therefore EARNED AS DATA and seeded in the preset
table (C10: cache_dtype bf16, every other slot on its
standing route; resolution-as-base-layer and the slot
override proven in test_config_paths, 17/17, and the
process probe's unearned case now names fp8_economy).
The preset is NOT the default: the reference
combination remains the default, the fallback, and the
referee, and promoting bf16_cache is David's call.

Final host suite on the landed tree (C10): run_tests
PASS, 653 summed tests, 0 failed. The lane was rebased
onto f5cc68cb (the licenses landing) before push; the
rebase renumbered this stage's map wires W135-W142 to
W137-W144 (the licenses wires hold W135-W136) and the
card stage adds W145, for merged totals of 94 nodes
and 145 wires.

Named follow-ons from this stage: the DFlash draft
cache's own dtype route (item 9's unbuilt half);
Half B (attn_upstream_bf16 at the attention sites) is
the next stage; the verify forward's T=1 boundary
refusal at the compiled SPEC_VERIFY_MIN_T default
(wave 10's filed contract question) fired in window
2's DFlash legs at the default and is recorded there,
not fixed here.

Reference note (added by reconciliation): the distances in items 2 of both windows are measured from the then-standing pair 369.1010090652853 / 99.85849310085177. Against the current standing pair 368.83943708986044 / 99.86595419794321, this route's frozen pair stands at +1.3153657969087 (rel 3.57e-3) at 512 and +0.18832198157907 (rel 1.89e-3) at 1,022. The route's own pair and its drift threshold are unchanged.

## Landing note: rebased onto the Wave 12 head (2026-12-03)

The lane (12 commits: Half A, card stage C1-C10, and the
filing commit) was rebased from f5cc68cb onto 75b41694,
the Beat-It Wave 12 landing, and pushed. Rebase
conflicts and their resolutions: DECISIONS.md (both
2026-12-02 entries kept, Wave 12 first, then this
stage's card-stage and Half A records); dispatch/
table.mojo (the split-dot arguments stay in
apply_dispatch and the path resolution runs after it
on both branches, as each side designed); model/
gpu_layer_batch.mojo (Wave 12's split-dot section
kept whole, and the card stage's scatter-kernel move
into gpu/device_kv.mojo applied beside it); model/
gpu_model.mojo and both runners (the constructor and
call lists carry BOTH new trailing arguments, in the
order prefill_attn_gqa_splitdot then cache_dtype);
tests/test_config_settings.mojo (count assertions
updated per the reconciliation below).

Registry reconciliation, verified against the merged
registry itself (the knob_specs list in src/config/
settings.mojo, counted entry by entry): 80 knobs,
51 behavior / 29 memory, 14 sections: the 74-knob
base plus this stage's 5 paths knobs plus Wave 12's
split-dot knob. The test's assertions now read the
merged numbers (80 specs, 81 effective lines,
knobs=80 with from_default=78 at the test's two file
values, behavior 51, memory 29).

Map reconciliation: the merged map totals 94 nodes
and 147 wires (129 live, 14 planned, 4 absent,
recounted from the merged WIRES.md Kind column).
Wave 12 holds W137/W138 (PL-BEAT12); this stage's
wires renumber from W137-W145 to W139-W147 on the
merged tree (W147 is the construction switch), the
two in-text citations of the old numbers were updated
to match, and the totals in NODES.md, WIRES.md, and
MAP.md were recomputed on the merged tree. This
supersedes the wire numbers and totals quoted
earlier in this filing (94 nodes / 145 wires,
W137-W144 plus W145), which described the lane tree
before the rebase; every card measurement above is
unchanged.

Fingerprint references: the default combination's
standing pair on the merged tree is Wave 12's
368.83943708986044 at 512 / 99.86595419794321 at
1,022. This stage's BF16 card numbers were measured
on the pre-Wave-12 tree and stay as measured. The
only test-code reference to the old pair is a
comment in tests/server_proof_prefill_resident.mojo:
that harness never threads eff.prefill_attn_gqa_
splitdot (its model keeps the constructor default,
split-dot off), so its leg-C sum still compares
against the grouped route's pair, which is the route
it exercises; left unchanged.

Host suite on the rebased tree: run_tests PASS, 667
summed tests, 0 failed (653 from this stage's tree
plus Wave 12's 14; the config probes cover the paths
knobs and the earned preset load). No card window
ran for this landing, and no default changed:
bf16_cache remains seeded data in the preset table,
not the default.
