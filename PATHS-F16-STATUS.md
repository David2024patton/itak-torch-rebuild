# Pathways Stage 2 (FP16 cache + matmul operand slot): STATUS, 2026-12-02

State: LANDED (2026-12-03). Stage 2's HOST stage was
built in lane/paths-f16, rebased onto the relational-
map visual landing 522c521d, and pushed on
mojo-max-engine in the parent's serial landing. The
landing commit is the commit that carries this file's
landed-state update. The card stage is OWED and named;
it has not run.

Verified at landing:
- Rebase: lane head e32d22da (3 commits over base
  6440d0a0) replayed onto 522c521d; the only conflict
  was docs/relational-map/DIAGRAM.md, reconciled to
  the merged truth - the relmap corrections stand
  (W151/W152 drawn MJ-TUNER outward per WIRES.md, the
  13 restored nodes, the sorted wires table, the
  673-test MJ-TESTS figure, the UPSTREAM-NN-SAMPLING
  inventory row, the updated stamps) and the lane's
  additions stand (PL-CACHE-F16, wires W155-W160).
  One stale count the merge exposed was corrected:
  docs/MAP.md's wire-table line now reads 160 wires.
- Map on the merged tree, counted by the repo's own
  validator (tools/relmap/relmap.py): VALIDATION
  clean, 98 nodes (81 LIVE incl. 24 paused, 13
  PLANNED, 4 ABSENT), 160 wires (141 live, 15
  planned, 4 absent); visuals regenerated from the
  merged data by render.sh, zero hand edits.
- Registry on the merged tree: 82 knobs (52
  behavior / 30 memory), 14 sections - the lane
  added none, asserted in tests/test_config_
  settings.mojo (knobs=82).
- Full host suite on the rebased tree under
  `pixi run`: run_tests: PASS, exit 0; 695 tests
  summed (692 TestSuite + 3 diag seam-on), 0 failed -
  the lane's own count exactly; the two filing
  commits between base and landing head (tuner sweep
  50be30c6, relmap visual 522c521d) carry no suite
  delta.

- Lane: lane/paths-f16 over base 6440d0a0 (the
  autotune harness landing c9049a11 plus the IQ
  real-file filing). Remote main unchanged at b416987.
- Built: route cache_f16 in full - the host cache
  (src/kv/cache_f16.mojo: KvCacheF16, KvCheckpointF16,
  PrefixPoolF16, and the saturating FP16 codec), the
  device store (src/gpu/device_kv_f16.mojo:
  DeviceKvCacheF16 behind the DeviceKvStore seam,
  scatter kernels clamping to +-65504 before the
  hardware cast), the construction switch extended
  (kv_store refusal passes f16; kv_checkpoint_route
  gains the FP16 slot; GpuGlimmerModel builds the
  store behind the route, all five layer-step branch
  sites gain the f16 arm), and the switchboard
  (CACHE_DTYPE=f16 resolves; no new knobs, registry
  stays 82).
- The codec contract: round-to-nearest-even in range
  (subnormals to 2^-24), overflow and infinities
  SATURATE to +-65504 (no infinity is ever stored),
  NaN to a quiet NaN with sign kept. Proved against an
  independent exact-arithmetic reference
  (tests/gen_f16_vectors.py -> tests/fixtures/
  f16_vectors.bin, 7,364 vectors, 6,145 of them also
  cross-checked against CPython's IEEE conversion):
  0 narrow mismatches, 0 widen mismatches, worst
  widened diff 0.0.
- Byte price: identical to BF16 by construction (the
  one bytes-per-element definition at 2 B): Glimmer
  KV line 1,826,619,392 B at context 131,072, 1,024 B
  per position per layer - asserted in the tests. The
  BF16-vs-FP16 question is rounding only (range vs
  mantissa), and it is the card stage's to answer.
- Matmul operand slot: FORMALIZED as a constraint in
  dispatched_flags (explicit f32 vetoes the
  dequant_f16 and WMMA families; explicit f16 stands
  the dequant_f16 route on; unset constrains nothing,
  default combination bit-identical). operand=bf16
  still refuses path_route_unbuilt: the dequant_bf16
  kernel pair is the named, priced follow-on (the
  filing's price model says it wins nowhere on
  gfx1100 - same bytes moved, same WMMA rate, fewer
  mantissa bits over ~4-5-bit values - and stands as
  a priced no unless a card measurement contradicts
  it). No route resolves while silently running f32.
- Combination law landed ahead of its selector:
  check_upstream_attn_combination refuses
  attn_upstream_bf16 over cache_f32 / f16 / i8 as
  path_combo_upstream_attn_needs_bf16_or_fp8_cache.
  Plainly: an FP16 cache does NOT unlock upstream
  attention (BF16/FP8 only).
- No preset: f16_cache is NOT seeded. It earns only
  from the card stage. Defaults unchanged everywhere.
- Host proof: the full suite's every step green -
  both compile gates, all 92 TestSuite files (692
  tests summed, 0 failed; 695 with the diag seam-on
  run, against 673 at base), the twelve config
  probes, the engine hello; completed in chunks after
  the environment killed the single-process run
  twice (zero failures in everything that had run -
  the filing records it plainly). Tuner self-tests
  15/15 unchanged. Per-file: test_kv_cache_f16 12/12,
  test_device_kv_f16_vm 6/6, test_config_paths 20/20,
  test_gpu_model_route_vm 4/4.
- Card stage OWED (the filing's list): construction
  read-back, the golden gate and the Tier 1 question
  for FP16, the route fingerprint pair with its
  distance from the reference pair, the drift bound
  measured and frozen against BF16's 0.02, decode /
  prefill timings against the BF16 route's filed
  costs, on-device host/device codec agreement
  (overflow rows included), needles at 56K / 123K,
  verify wrap legs, the dequant_bf16 price check,
  and the f16_cache preset question for David.
- Filing: bench/mojo-engine-paths-f16-2026-12-02.md.
  Map: 98 nodes / 160 wires (PL-CACHE-F16 LIVE,
  wires W155-W160), refreshed in-lane.
