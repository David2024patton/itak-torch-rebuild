# Pathways Stage 3 (cache_fp8) - lane status

Lane: ~/workspace/lanes/paths-fp8, branch lane/paths-fp8.
Base: 6440d0a08a5eb39cfbd5eabbbd5063c36db98955 (remote
mojo-max-engine head at lane creation, 2026-12-02).
NOT PUSHED. NO CARD WORK (the card stage is owed; its
list is in the filing).

State: IN PROGRESS.
- [x] Scale-layout decision made and filed BEFORE the
  codec (per-head blocks, F32 scales in side buffers;
  probe bench/mojo-engine-paths-fp8-probe-2026-12-02.py,
  decision in bench/mojo-engine-paths-fp8-2026-12-02.md).
- [ ] paths.mojo: cache_fp8 built; the read-route rule
  (path_combo_fp8_needs_read_route) wired.
- [ ] kv/cache_fp8.mojo: E4M3 codec, scale accounting,
  KvCacheFp8, KvCheckpointFp8, PrefixPoolFp8.
- [ ] gpu/device_kv_fp8.mojo: DeviceKvCacheFp8 on the
  DeviceKvStore seam; kv_store refusal table updated.
- [ ] gpu/kv_checkpoint_route.mojo: FP8 checkpoint arm.
- [ ] gpu/load_plan.mojo: scale bytes priced and read
  back as their own line.
- [ ] model/gpu_model.mojo: construction switch builds
  the FP8 store behind cache_dtype=fp8.
- [ ] Tier 2 golden record: format defined, first
  record host-generated, suite verifies against it.
- [ ] Tests green; map refreshed; DECISIONS entry;
  filing completed.

Rules in force: no default changes, no preset seeded
(Tier 2 presets earn seeding from card proof, which is
owed); switches keep their named opt-outs (the FP8
route's opt-out is CACHE_DTYPE=f32, the standing route).
