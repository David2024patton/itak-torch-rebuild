# Pathways Stage 1 Half B - status

State: BUILT host-side on lane/paths-halfb, base
6440d0a08a5eb39cfbd5eabbbd5063c36db98955. NOT pushed
(the parent lands lanes serially). NO card work run:
the card stage is owed and named in the filing.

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
  (resolve_attn_route; refusal
  path_combo_upstream_attn_needs_bf16_or_fp8_cache),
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
  the full runner build. Full host suite:
  685/685 PASS - all 91 TestSuite files (673 on the base tree plus the 12 new tests in tests/test_attention_upstream.mojo), 0 failed; test_diag seam-on PASS; 12/12 config probe scripts PASS; engine hello PASS; the WMMA and GPU_SPEC compile gates PASS (the GPU_SPEC gate's second step is the full runner build for gfx1100); tuner self-tests 15/15 PASS. The suite ran under `pixi run` with the pixi bin on PATH; on this VM it was executed file-by-file in the assembled list's own order across restarts, every file's summary recorded.
- Map: PL-ATTN-UPSTREAM LIVE, W146 LIVE; totals
  unchanged (97 nodes / 154 wires), live counts +1
  each side.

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
