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
