# Pathways Stage 1 Half B - status

State: LANDED. Built host-side on lane/paths-halfb,
base 6440d0a08a5eb39cfbd5eabbbd5063c36db98955;
rebased onto the Stage 2 landing ea403d04 and pushed
as the mojo-max-engine head containing this commit
(main untouched at b416987a). NO card work run: the
card stage is owed and named in the filing.

Landing record (rebase ea403d04, reconciliations):

- Registry: 83 knobs (53 behavior / 30 memory), 84
  effective lines on the merged tree - Stage 2 added
  none; MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16
  present; count assertions updated to the counted
  truth in the lane and proved by the merged suite.
- Combination law: ONE law on the merged tree.
  Stage 2 had landed check_upstream_attn_combination
  with its own inline refusal text and no production
  caller; Half B had landed resolve_attn_route with
  its own refuse diag and upstream_attn_combo_error.
  Merged: the check raises upstream_attn_combo_error
  verbatim, resolve_attn_route delegates to the
  check, the paths.combo diag is emitted once
  (slot=cache_dtype, the landed Stage 2 shape), and
  test_config_paths now asserts the check's refusal
  equals upstream_attn_combo_error (f16 and f32).
  Stricter coverage kept: resolution on both dispatch
  branches, model construction, batch pre-append
  gate - every door raises the one text.
- Trait answer: Half B's gather_visible_bf16
  requirement on DeviceKvStore postdates Stage 2's
  DeviceKvCacheF16, which had no such method; it now
  refuses by the combination's name, mirroring the
  f32 store (an FP16 cache can never serve upstream
  attention). The GPU_SPEC gate caught the gap; the
  merged suite proves the conformance.
- Test premise updated to the merged truth:
  test_combination_cache_legality_speaks_first used
  cache_f16 as its unbuilt example; Stage 2 built
  cache_f16, so the legality-first example is now
  cache_fp8 (still unbuilt), and a second leg asserts
  cache_f16 reaches the combination check and
  refuses by the combo's name.
- Map: PL-ATTN-UPSTREAM LIVE, W146 LIVE, and W160
  (whose PL-ATTN-UPSTREAM endpoint went LIVE with
  it) - totals recounted by the repo validator:
  98 nodes (82 LIVE, 12 PLANNED, 4 ABSENT), 160
  wires (143 live, 13 planned, 4 absent); visuals
  regenerated from the merged data.
- Suite on the merged tree (pixi run, run_tests.sh,
  exit 0, run_tests: PASS): 704 TestSuite tests run /
  704 passed in the seam-off phase (692 on the merged
  base + the lane's 12), test_diag seam-on 3/3 PASS,
  12/12 config probes PASS, engine hello PASS, WMMA
  and GPU_SPEC compile gates PASS.

What stands:

- Route attn_upstream_bf16 at prefill.attention:
  src/attention/upstream_bf16.mojo calls Modular's
  compiled RDNA flash_attention over the BF16 store's
  stored rows (new kv_store seam read
  gather_visible_bf16; grow-only native pair on the
  BF16 store; the f32 store refuses by the
  combination's name).
- Selector MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16
  (behavior class, default off, defaults unchanged);
  registry 83 knobs (53 behavior / 30 memory), 84
  effective lines.
- Combination law in config/paths.mojo
  (check_upstream_attn_combination, called by
  resolve_attn_route; refusal
  path_combo_upstream_attn_needs_bf16_or_fp8_cache,
  text upstream_attn_combo_error - one law after the
  landing merge, see the landing record above),
  enforced at resolution (both dispatch branches), at
  model construction, and at the batch step's
  pre-append gate. EffectiveFlags gains
  prefill_attn_upstream_bf16 + attn_route; the
  telemetry path.combination event gains
  path.attn_route.
- decode.attention site CREATED, deliberately
  unseeded and unwired: decode resolves to the
  standing route (open question
  upstream_attn_decode_shape; the card stage prices
  the decode shape). Reason filed.
- NO seeded dispatch rows and NO preset for the
  route (the seeding law: rows and presets are earned
  by filed card windows). No DECISIONS.md entry:
  nothing promoted, no default moved.
- Host proof: tests/test_attention_upstream.mojo
  (12 tests: knob, combination matrix, table honesty,
  gates, drift study). Drift class measured at
  Glimmer geometry, spans 18 / 512 / 2,048: worst abs
  0.00408 / 0.00423 / 0.00443 (0.22 - 0.26 percent of
  peak magnitude) - Tier 2, NOT bit-identity, frozen
  in the test at 0.01 abs / 0.005 scale-relative.
- Device harness tests/server_proof_attention_
  upstream.mojo compile-verified for gfx1100, as was
  the full runner build. Host suite on the build
  tree: 685/685 PASS (673 base + 12 new); on the
  merged tree: 704/704 PASS - see the landing record
  above for the full merged counts.
- Map: PL-ATTN-UPSTREAM LIVE, W146 LIVE on the
  build tree (97 nodes / 154 wires there); on the
  merged tree 98 nodes / 160 wires with W160 live
  as well - see the landing record above.

Owed (named, not run): the card stage in the filing
(golden gate under the combination, fingerprint pair
+ distance, drift re-measure + bound freeze, decode
at 18 / 512 / 2,048 stored including the
decode-shape price that answers
upstream_attn_decode_shape, prefill at 512 / 1,022,
needles at 56K / 123K, load-plan KV line read-back,
verify wrap legs at 2,100 / 4,300), then the pairing
entries, seeded rows, and the bf16_upstream preset
decision that filing can earn.

Filing: bench/mojo-engine-paths-halfb-2026-12-02.md
