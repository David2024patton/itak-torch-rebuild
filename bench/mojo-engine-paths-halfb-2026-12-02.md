# Pathways Stage 1 Half B: the upstream RDNA attention route (2026-12-02)

Lane: lane/paths-halfb, built on the remote head
6440d0a08a5eb39cfbd5eabbbd5063c36db98955 (the IQ real-file leg
filing). Host-side build only: NO card work was run for this
stage. The card stage is owed and its proof list is named in
full at the end of this filing. NO PUSH: the parent lands
lanes serially.

## What was built

Dispatch route `attn_upstream_bf16` at the existing
`prefill.attention` site: Modular's compiled RDNA flash
attention (nn.attention.gpu.mha `flash_attention`, masks from
nn.attention.mha_mask) running over this engine's own
buffers, fed by the BF16 cache store's rows in their stored
form. The standing routes stay exactly as they were:
`attn_f32` (the engine's own tiled kernels, the grouped and
split-dot variants included) remains the named fallback, the
config defaults are unchanged, and
`MOJO_ENGINE_CACHE_DTYPE=f32` remains the full opt-out back
to the standing combination.

The pieces, one module per job:

- `src/attention/upstream_bf16.mojo` (new, the
  PL-ATTN-UPSTREAM module): the route itself. Narrowing and
  widening kernels (f32 queries to BF16 on entry, BF16
  outputs back to f32, the shape and dtype every consumer
  of the batch attention contract already reads); the
  geometry gate `gpu_layer_check_attention_upstream`
  (head_dim in {64, 128, 256, 512}, heads dividing, refusal
  `attention_upstream_bad_shape`); the store gate
  `attention_upstream_check_store`; the device entry
  `attention_upstream_bf16_buf` (CausalMask for global
  layers, SlidingWindowCausalMask[2048] for window layers -
  upstream's mask keeps keys in [q - window + 1, q], the
  engine's window rule exactly; a window other than 2048
  refuses `attention_upstream_window_unbuilt`, because the
  mask is a compile-time parameter upstream and this route
  is compiled for Glimmer's window); and
  `attention_upstream_bf16_cpu`, the CPU twin of the
  route's MATH CLASS (BF16 operands, f32 scores and
  accumulation, BF16 probabilities, BF16 output - not a
  bit-mirror of upstream's kernel). Diag lines ride the
  `attention.upstream` phase, per the design's Part 5.1.
- The selector: `MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16`
  in `src/config/prefill.mojo` (house pattern of the
  grouped and split-dot knobs: value + `*_set` record,
  parsed by parse_flag, BEHAVIOR class, [prefill]
  section). Registry: 82 to 83 knobs (53 behavior / 30
  memory), 84 effective lines. The design's knob table
  gives the attention axis no [paths] knob; its selectors
  live with their sites, like attn_gqa and
  attn_gqa_splitdot before it.
- The combination law: `src/config/paths.mojo` gains
  `resolve_attn_route` (plus `attn_route_name`,
  `attn_slot_line`, and `upstream_attn_combo_error`, the
  one definition of the refusal text). `dispatched_flags`
  calls it after `resolve_paths` on BOTH dispatch
  branches, emits the attention slot's `paths.slot` line,
  and refuses the illegal combination by name:
  `path_combo_upstream_attn_needs_bf16_or_fp8_cache`
  (design Part 3.2). The resolved route name lands on
  `EffectiveFlags.attn_route` (new text field, default
  "attn_f32") and the flag on
  `EffectiveFlags.prefill_attn_upstream_bf16` (new Bool
  field, defaulted after `decisions` so existing
  positional constructions are undisturbed). The same
  check re-fires at model construction
  (`GpuGlimmerModel`, before any device work) and at the
  batch step's pre-append gate, so no door serves the
  illegal combination and no batch mutates the cache
  before refusing.
- The store seam: `src/gpu/kv_store.mojo`'s
  DeviceKvStore gains `gather_visible_bf16` - the
  visible rows in their STORED BF16 form, visible order,
  store-owned. The BF16 store implements it with a new
  bit-exact copy kernel into a store-owned grow-only
  NATIVE pair (the widening pair's growth law, the C7
  lesson applied: never an exact-size pooled draw per
  step; about 201 MB at full context, half the widening
  pair). The f32 store's implementation raises the
  combination's own name: asking it for BF16 operands IS
  the illegal combination arriving at the seam.
- Wiring: `_attention_batch_tiled_buf` gains a trailing
  `attn_upstream` flag; after the shared guards it
  delegates to the route (the route takes precedence over
  the grouped routes when it stands - the flags are
  alternatives at one site, and the upstream route is the
  explicit operator selection). Both batch step forms
  thread the flag and run the route's gates in their
  pre-append gate block. `GpuGlimmerModel` carries the
  field and passes it at all four batch call sites; both
  runners thread `eff.prefill_attn_upstream_bf16` beside
  every splitdot thread into construction.
- Telemetry: the dispatch.resolve span's
  path.combination event gains `path.attn_route`, read
  from the same EffectiveFlags the resolution stamps
  (the landed exporter pattern; no new event kind).

## decode.attention: the site exists; the route does not serve it (named, with the reason)

`SITE_DECODE_ATTENTION = "decode.attention"` is created in
`src/dispatch/table.mojo` (the design's Part 6 has Half B
create the site). NO variant is seeded at it and NO flag
resolves there: decode keeps resolving to the standing
route in this stage. The reason is the design's own open
question, `upstream_attn_decode_shape`: upstream's decode
call (query length 1) was compile-proven at Glimmer
geometry during this build's probes, but its per-token
operand service at decode shapes (the batch-1 operand
materialization against decode's 17-18 / 322-348 / ~340-349
us-per-layer attention curve from wave 9) is unmeasured,
and wiring decode would double this stage's wiring surface
(the decode step and the verify path) for an unmeasured
route. The card stage prices the decode shape; a decode
wiring lands behind its own switch when the price says it
earns one. This is the brief's "if so" branch, taken
deliberately and recorded here rather than silently.

## No seeded dispatch rows (the seeding law)

The table seeds NO rows for `attn_upstream_bf16` at any
site. Design Part 2.3 step 4 and Part 4.2: dispatch
entries are seeded only from stage filings that measured
the route; upstream attention has never been measured
inside this engine (the adoption spike compiled it
standalone). Selection in this stage is the explicit knob
only - exactly wave 12's pre-landing posture.
`apply_dispatch` performs no ask for the variant, so no
table, seeded or operator, can wake the route; the flag
out is exactly the operator's knob. The card stage's
filing is what earns rows. For the same reason there is
NO preset row: design Part 3.3 earns presets by filed
card windows only, and `bf16_upstream` has had none.
There is no DECISIONS.md entry: nothing was promoted and
no default moved.

## Upstream call shape, probe-verified against the pinned compiler

The installed MAX 26.7 compiler is the referee (the txt
archive's modular text is HEAD, ahead of 26.7; it was
studied for shape only). Probes run on this VM before the
build: the four imports (CausalMask,
SlidingWindowCausalMask, flash_attention,
TileTensorMHAOperand) resolve from the compiled packages;
the dense `flash_attention` overload compiles for gfx1100
at Glimmer geometry (batch 1, 32 Q / 2 KV heads, depth
128, BF16) with runtime-shaped TileTensor layouts, taking
plain TileTensors for K/V (not operand wrappers);
SlidingWindowCausalMask[2048] instantiates and a
decode-shaped call (q_len 1, kv span 2048) compiles. The
dense path's convention is right-aligned causal
(start_pos = num_keys - seq_len): query row i sits at
absolute position start_position + i, which is the batch
contract's causal rule verbatim, so the prefix case is
native, not adapted. The wired route and the full runner
were compile-verified for gfx1100 in this lane (runner
build and the proof harness build both clean).

## Host proof

- New tests `tests/test_attention_upstream.mojo` (12
  tests, in tests/lists/attention.txt): knob default,
  parse, `*_set` record, settings load, registry
  read-back; the combination matrix through
  dispatched_flags (default resolves attn_f32; knob over
  f32 refuses by the design's name; knob over bf16 by
  slot and by the earned bf16_cache preset resolves
  attn_upstream_bf16; cache legality speaks first on an
  unbuilt cache route; the tuned-off branch resolves the
  same legality); seeded-table honesty (no upstream
  rows, no decode.attention rows); apply_dispatch cannot
  wake the route; the route gates' refusals by name,
  with the store gate's text asserted byte-identical to
  the combination law's one definition; the drift study.
- The drift study (the honest class): the route's CPU
  twin against the f32 reference twin
  (attention_batch_causal_cpu) over deterministic
  fixtures at Glimmer geometry (32/2/128), spans 18 /
  512 / 2,048. Measured on this host at the build:
  worst abs diff 0.00408 / 0.00423 / 0.00443; worst abs
  as a share of the outputs' peak magnitude 0.00218 /
  0.00244 / 0.00255. That is the BF16 operand-rounding
  class, about a quarter of one percent of full scale,
  growing very slowly with span. It is NOT bit-identity
  and this filing does not claim Tier 1: the
  combination's tier is Tier 2 (design Part 4.2), its
  token identity is the card stage's golden gate to
  answer. Per-element relative diff is deliberately not
  the metric (attention outputs cross zero; the measured
  worst per-element rel, 0.53 - 0.98, sits on near-zero
  elements). The test freezes the class at worst abs
  0.01 and scale-relative 0.005 (about 2x the measured
  figures, the LOGIT_BOUND pattern) and asserts the twin
  differs from the reference (a twin that agreed exactly
  would not be modeling BF16 at all).
- Device proof harness `tests/server_proof_attention_upstream.mojo`
  (compile-verified for gfx1100 in this lane; runs only
  in the card stage): legs at spans 18 / 512 / 300
  (global, global, windowed) through the real seam over
  a real BF16 store, compared against the CPU twin
  (class bar abs 0.05) and the f32 reference twin (the
  drift reading), a route-to-route leg against the
  grouped route over an f32 store, and a negative leg
  (the route over the f32 store must refuse by the
  combination's name).
- Settings count assertions updated to the counted
  truth (83 knobs, 53 behavior / 30 memory, 84
  effective lines) in tests/test_config_settings.mojo.
- Full host suite: 685/685 PASS - all 91 TestSuite files (673 on the base tree plus the 12 new tests in tests/test_attention_upstream.mojo), 0 failed; test_diag seam-on PASS; 12/12 config probe scripts PASS; engine hello PASS; the WMMA and GPU_SPEC compile gates PASS (the GPU_SPEC gate's second step is the full runner build for gfx1100); tuner self-tests 15/15 PASS. The suite ran under `pixi run` with the pixi bin on PATH; on this VM it was executed file-by-file in the assembled list's own order across restarts, every file's summary recorded.
- CPU pair: the drift study above IS this stage's CPU
  pair (the twin figures beside the reference twin at
  three spans). Production-shape CPU timing is not
  applicable to this route (it is a device route; its
  CPU arm is the numerics twin, as with the other
  device routes).

## Map

PL-ATTN-UPSTREAM flips PLANNED to LIVE and W146 with it
(the Half A precedent: a module node goes LIVE at its
host build). Node and wire totals unchanged (97 nodes /
154 wires); live counts move by one each (nodes 80 to 81
LIVE, 13 to 12 PLANNED; wires 136 to 137 live, 14 to 13
planned), recounted from the rows. The INVENTORY row is
rewritten to the built state, the DIAGRAM edge is solid,
and docs/MAP.md records the build at the head of its
landing history.

## The owed card stage (verbatim from the design, Part 4.2 and Part 6 Stage 1)

The per-combination proof set for the combination
(cache_bf16 + attn_upstream_bf16), run in a card window
under the RUNBOOK discipline, one model build per
process, golden gate before any timed leg:

1. Golden gate on the BF16 tree (the Tier 1 question):
   the teacher-forced first-8 [13796, 26, 1573, 373,
   290, 2167, 26899, 1212] under the combination, with
   the standing f32 combination's gate in the same
   window as the control.
2. Fingerprint pair and distance from the reference
   pair: the whole-prefill hidden fingerprint at 512
   and 1,022 under the combination (stability gated;
   the distance from the standing pair - currently
   368.83943708986044 / 99.86595419794321 at the
   wave-12 default - reported, never hidden).
3. Drift harness worst diff and its frozen bound: the
   device route against the CPU twins
   (tests/server_proof_attention_upstream.mojo legs A /
   B / C and the route-to-route leg), re-measuring the
   host-frozen class (worst abs 0.01, scale-relative
   0.005) against the real kernel; the bound freezes
   from the card figures in the card filing.
4. Decode tok/s at 18, 512, and 2,048 stored (the
   wave-9 attention curve baseline: 17-18, 322-348,
   ~340-349 us per layer) - under this combination
   decode still runs the standing attention route (the
   upstream route serves prefill only in this stage);
   the leg prices the combination's decode as built,
   and separately prices the upstream call at the
   decode shape (query length 1) to answer the design's
   open question upstream_attn_decode_shape.
5. Prefill at 512 and 1,022 against the standing
   figures of the day (at this build: about 503 tok/s
   at 512 and about 454 at 1,022 at the wave-12
   default), the combination's arm and the standing
   combination's arm in the same window.
6. Needles at 56K and 123K under the combination.
7. The load plan's repriced KV line read back
   (3,653,238,784 to 1,826,619,392 bytes at context
   131,072) - inherited from Half A's card stage; the
   read-back repeats here because the combination is
   new even though the storage route is not.
8. Verify wrap legs identical at 2,100 and 4,300
   under the combination (the resident verify stream
   against the reference stream, proposed and accepted
   counts recorded), inherited from the Stage 1 list.

Plus the stage's own additions: the codec-agreement
premise the route stands on is Half A's item 10
(already proven: the host codec and the device scatter
cast agree); the native-pair growth behaves at depth
(the widening pair's C7 lesson: watch VRAM flatness
across the needle legs, where a per-step size-class
pin would show); and the dispatch pairing entries for
the route are written from the card filing's figures
(identity=False, the frozen drift class as the declared
tolerance), which is also the filing that can seed the
route's first dispatch rows and the bf16_upstream
preset's earning record.
