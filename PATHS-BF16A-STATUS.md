# PATHS-BF16A-STATUS: Pathways Stage 1, Half A (BF16 cache storage)

State at the end of the Half A build, 2026-12-02. Lane:
lane/paths-bf16, worktree ~/workspace/lanes/paths-bf16, base
14cf990fff437a7c1b463b666f68ace12db97d9c (mojo-max-engine,
the OTEL exporter landing). NOT PUSHED. No card window ran.
No default changed; no preset promoted.

## Done and proven on host

- src/config/paths.mojo: PathsKnobs (5 knobs), parsers with
  paths_bad_* refusals, preset table as data (reference
  only), cache_bytes_per_element (the one definition),
  resolve_paths (preset base + slot overrides, legality by
  name, paths.select / paths.slot / paths.combo diag lines,
  phase "paths").
- dispatched_flags resolves the combination on both
  branches and records it on EffectiveFlags as text fields;
  the dispatch.resolve telemetry span carries the
  path.combination event.
- The four byte sites consume the definition
  (kv_size_accounting, KvCheckpoint.snapshot_bytes,
  kv_buffer_bytes, DeviceKvCheckpoint.snapshot_bytes);
  kv_total_bytes, plan_load, plan_for_gpu_model thread it;
  the three eff-scoped runner plan calls pass
  eff.cache_dtype. Repricing read back by tests at Glimmer
  geometry: 3,653,238,784 B (f32) to 1,826,619,392 B (bf16)
  at context 131,072; 2,048 to 1,024 B per position.
- src/kv/cache_bf16.mojo: RNE codec, KvCacheBf16
  (cast-on-read at the read seam), KvCheckpointBf16,
  PrefixPoolBf16. src/kv/prefix.mojo: cache_dtype record,
  new_typed, check_prefix_cache_dtype
  (path_combo_prefix_dtype_mismatch). KvCache.cache_dtype()
  answers "f32".
- src/gpu/device_kv_bf16.mojo: DeviceKvCacheBf16 with
  narrowing scatter (host / resident / batched appends),
  widening visible gather (always materializes f32),
  widening row read-back, BF16 checkpoints over the shared
  plan. Compile-verified on the VM through the suite's gpu
  list; executed nowhere (no card in this task).
- Settings registry: 79 knobs (50 behavior, 29 memory), 14
  sections, [paths] section added; cache dtype and its
  sibling sizing knobs refuse live reload by name
  (settings_reload_restart_required), matmul operand
  applies. test_config_settings.mojo counts updated by
  exactly the new knobs.
- Tests: 34 new (test_config_paths 16, test_kv_cache_bf16
  13, test_device_kv_bf16_vm 5) plus probe_config_paths.sh
  wired into run_tests.sh. FULL SUITE: run_tests: PASS,
  649/649 (615 landed base + 34 new). Standing fingerprint
  pair (369.1010090652853 at 512, 99.85849310085177 at
  1,022) and golden harnesses green unchanged: the default
  combination is bit-identical to the landed tree.
- Filing: bench/mojo-engine-paths-bf16a-2026-12-02.md.
  DECISIONS.md: build record only. Relational map
  refreshed: PL-PATHS and PL-CACHE-BF16 LIVE, PL-ATTN-
  UPSTREAM PLANNED (Half B), wires W135 to W142; totals
  93 nodes / 142 wires.

## Interpretation calls recorded (design readings)

1. Preset table holds ONLY reference. Part 3.3 ties a
   table row to a tested combination plus a DECISIONS
   entry, so bf16_cache is not seeded as data in Half A;
   selecting it refuses paths_bad_preset (unknown name).
   The Stage 1 window plus a DECISIONS entry adds the row.
2. layout_paged at resolution raises the dedicated
   path_combo_paged_needs_trigger (Parts 3.2 / 7.3),
   not the generic path_route_unbuilt Part 2.4 groups it
   under.
3. cache fp8 raises path_route_unbuilt in Half A;
   path_combo_fp8_needs_read_route takes over in stage 3
   when storage exists and only the read route is missing.

## Stopped / not built in Half A (named, per the brief)

- MODEL CONSTRUCTION SWITCH: GpuGlimmerModel and the layer
  machinery consume DeviceKvCache's raw f32 buffers
  concretely (key_buffer / value_buffer feed attention),
  so swapping construction to DeviceKvCacheBf16 is a
  layer-machinery change, not a cache swap; the design did
  not foresee a drop-in here. Half A therefore resolves,
  records, and reprices the route and stands the BF16
  stores complete behind the slot, but construction still
  builds the f32 caches. The wiring is item 11 of the
  owed card list in the filing and belongs to the window
  stage (with Half B's decode.attention site as the route
  wiring point). Nothing is silent: an over-budget bf16
  plan still meets construction's f32 reservation, which
  refuses by name.
- Matmul operand enforcement on the prefill.gemm
  selection: knob parsed, resolved, recorded,
  reload-classed; enforcement is stage 2 (the design
  prices the operand slot there).
- The two prefill helper plan calls in generate_main
  (raw-figure helpers, no config in scope) keep the f32
  default; the draft cache's per-position price stays the
  caller's figure (draft repricing is the draft axis's
  stage).
- Combination refusals for axes with no selector yet
  (upstream-attention, state, safetensors combos) are not
  reachable from Half A's resolution; they land with
  their stages.

## Owed (card window, separate dispatch)

The 11-item list filed in
bench/mojo-engine-paths-bf16a-2026-12-02.md: Tier 1 golden
question golden_bf16_token_identity; fingerprint pair and
distance; drift bound; decode at 18/512/2,048 stored;
prefill at 512/1,022; needles at 56K/123K; load-plan KV
line read-back; resident-verify wrap legs at 2,100/4,300;
draft-cache BF16 acceptance; host/device codec agreement;
the construction wiring itself, proven end to end.
