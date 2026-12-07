# Pathways Stage 3 (cache_fp8) - lane status

Lane: ~/workspace/lanes/paths-fp8, branch lane/paths-fp8.
Base: 6440d0a08a5eb39cfbd5eabbbd5063c36db98955 (remote
mojo-max-engine head at lane creation, 2026-12-02).

State: LANDED (2026-12-03). The lane's 8 commits were
rebased onto 58328583 (the IQ4_XS follow-on landing, over
Half B over Stage 2 over the relational-map package) and
pushed to mojo-max-engine; main did not move. Card stage
still owed (see the filing's owed list).

Landing reconciliations, by name:
- Combination law: the merged tree keeps ONE
  upstream-attention law (check_upstream_attn_combination
  raising upstream_attn_combo_error verbatim;
  resolve_attn_route delegates; enforced at resolution on
  both dispatch branches, at model construction, and at
  the batch pre-append gate). Stage 3's own rule
  (path_combo_fp8_needs_read_route, with the closed
  capability table attention_route_fp8_read) lands
  alongside it. The law admits cache_fp8 by name, so the
  fp8 + upstream combination now RESOLVES at
  dispatched_flags (asserted in test_attention_upstream);
  the route's store gate still refuses the pairing at
  serve time because the route's operand feed is
  BF16-built - the FP8 operand feed is the unbuilt piece,
  named in the gate's test leg.
- KV store seam: DeviceKvCacheFp8 satisfies the current
  DeviceKvStore trait, including Half B's
  gather_visible_bf16 requirement: it refuses by its own
  name (gpu_kv_store_no_stored_bf16), because its rows are
  E4M3 codes, not stored BF16 - mirroring the f32/f16
  stores' pattern, with the fp8 facts stated as they are.
  cache_store_route_refusal now passes f32, bf16, f16,
  and fp8 as built; i8 and fp4 still refuse
  path_route_unbuilt.
- Checkpoint handle: DeviceKvCheckpointRoute carries four
  slots (f32, bf16, f16, fp8) with is_bf16 / is_f16 /
  is_fp8; from_fp8 added beside from_f16.
- Model wiring: GpuGlimmerModel carries four store slots
  (kv, kv_bf16, kv_f16, kv_fp8); construction builds
  exactly the named store, the other three empty()
  placeholders, on every route branch.
- Map: node PL-CACHE-FP8 LIVE; the lane's wires W155-W159
  renumbered to W162-W166 at the rebase (W155-W161 belong
  to Stage 2, Half B, and IQ4_XS on the merged tree).
  Validator recount from the merged rows: 99 nodes
  (83 LIVE incl. 24 paused, 12 PLANNED, 4 ABSENT) / 166
  wires (149 live, 13 planned, 4 absent); visuals and
  tree-data regenerated, validator clean.
- Registry: no knob added; the merged tree counts 83
  knobs (53 behavior / 30 memory), 84 effective lines,
  asserted in the merged tree's settings tests.
- Byte accounting: the corrected figures stand everywhere
  on the merged tree (elements 913,309,696 B + scales
  28,540,928 B = 941,850,624 B at full context, 528 B per
  position per layer); the transposed 913,809,696 figure
  survives only inside the filing's correction note, as
  the record of the error the build caught.

Build record (on the lane's base, 2026-12-02):
- [x] Scale-layout decision made and filed BEFORE the
  codec (per-head blocks, F32 scales in side buffers;
  probe bench/mojo-engine-paths-fp8-probe-2026-12-02.py,
  decision in bench/mojo-engine-paths-fp8-2026-12-02.md).
- [x] paths.mojo: cache_fp8 built; the read-route rule
  (path_combo_fp8_needs_read_route) wired.
- [x] kv/cache_fp8.mojo: E4M3 codec, scale accounting,
  KvCacheFp8, KvCheckpointFp8, PrefixPoolFp8.
- [x] gpu/device_kv_fp8.mojo: DeviceKvCacheFp8 on the
  DeviceKvStore seam; kv_store refusal table updated.
- [x] gpu/kv_checkpoint_route.mojo: FP8 checkpoint arm.
- [x] gpu/load_plan.mojo: scale bytes priced and read
  back as their own line.
- [x] model/gpu_model.mojo: construction switch builds
  the FP8 store behind cache_dtype=fp8.
- [x] Tier 2 self-consistency record (host-generated;
  independent E4M3 cross-check owed): format defined,
  first record host-generated, suite verifies against it.
- [x] Map refreshed in-lane (PL-CACHE-FP8, wires
  W155-W159 on the build tree; 98 nodes / 159 wires on
  the lane's base); DECISIONS entry; filing completed.
- [x] Full suite green on the lane's base: 703/703 PASS
  (tests/run_tests.sh, exit 0; base tree 673, +30 from
  this stage). Merged-tree suite result is recorded in
  the filing's landing note.

Rules in force: no default changes, no preset seeded
(Tier 2 presets earn seeding from card proof, which is
owed; the fp8_economy preset question is David's, after
the card evidence); switches keep their named opt-outs
(the FP8 route's opt-out is CACHE_DTYPE=f32, the standing
route).
