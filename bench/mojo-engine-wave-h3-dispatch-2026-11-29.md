# Wave H3: tuned dispatch with a named-miss alarm (2026-11-29)

Lane: lane/h3-tuned-dispatch, based on mojo-max-engine at
88602db. Host-side build only: no card window, no server
contact, no pushes. All new behavior sits behind
MOJO_ENGINE_TUNED_DISPATCH, default OFF; no existing flag
default was flipped.

## What was built

`src/dispatch/table.mojo` (new module, package
`src/dispatch/`): the kernel-variant dispatch table.

- **Key** = (call site, tensor type, shape class, arch,
  batch class). Batch class is a first-class dimension:
  `b1` (decode), `b2_11` (the speculative verify band
  2..8 lives here, under the batch-12 kernel-family switch
  the RAD source study documented: RAD runs its integer
  dot-product path below batch 12 and WMMA at 12 and up),
  `b12p` (the batched class; this engine's prefill route
  starts at 16 by the Wave E crossover knob). RAD's lesson
  for this lane, from its study (section "Lane H3"): batch
  width class and layer kind are first-class key dimensions,
  and silent conditional dispatch with no record of which
  path a run took is the failure mode to avoid. The call
  site field is this engine's layer-kind dimension.
- **A miss is loud.** Resolution returns a decision; a miss
  carries `dispatch_miss: no tuned entry for <key>;
  fallback=reference` and a measured-loser key carries the
  `dispatch_loser:` line. `resolve_and_log` emits the line
  through the diag seam (phase `dispatch`); a hit logs its
  selection and citation. This is the AITER lesson: PR
  #3911 documents a tuned-key miss silently costing about
  8 percent (every-engine teardown report, "Kernels and
  tuning tables"). Here a missing key can still cost speed,
  but it can never cost it silently.
- **The table is data.** `seeded_table()` builds the seed
  as a list; an operator table arrives as text through
  MOJO_ENGINE_DISPATCH_TABLE and is parsed by
  `parse_dispatch_table` (one entry per line,
  `site|type|shape|arch|batch|variant|selectable|identity`,
  named refusal `dispatch_table_bad_entry` on any malformed
  line). Operator rows are cited as "operator table" and
  carry no measured text: an instruction is never dressed
  as evidence. A test proves an edited table changes
  dispatch with no recompile.
- **Flag seam.** `apply_dispatch` maps the table onto the
  six existing kernel-variant knobs; `dispatched_flags(
  config)` is the runners' one wiring point. Feature off:
  the config flags return untouched and zero resolutions
  run (proven by test). Feature on: the table can turn ON
  only what filed measurements prove; a miss never clears
  or sets an operator flag; an operator-set wave32 is
  forced back off by the loser verdict, with the decision
  recorded.

Config (commit H3-2): MOJO_ENGINE_TUNED_DISPATCH (strict
0/1, default off), MOJO_ENGINE_DISPATCH_TABLE (empty =
seeded), MOJO_ENGINE_DISPATCH_ARCH (operator fact, default
gfx1100, never probed, same discipline as
serve_backend_target). Wiring (commit H3-3): generate_main
(plain and GPU spec routes) and serve_main construct their
models from the effective flags.

## The seeded table (every row measured on the RX 7900 XTX)

| Key (site, type, shape, arch, batch) | Variant | Measured | Citation |
| :--- | :--- | :--- | :--- |
| decode.gemv, Q4_K/Q5_K/Q6_K, row, gfx1100, b1 | vdr | 37.25 tok/s vs 36.14 baseline (+3.0%), golden PASS | bench/mojo-engine-wave-tuning-2026-11-29.md |
| decode.gemv, Q4_K/Q5_K/Q6_K, row, gfx1100, b1 | wave32 (LOSER, selectable=0) | 29.46 vs 36.16 (18.5% slower), golden PASS | bench/mojo-engine-wave-f1b-2026-11-29.md |
| decode.ffn_pair, any, any, gfx1100, b1 | fuse_gate_up | 37.55 (+3.8%, session 1), 37.33 (+2.8%, session 2), golden PASS | bench/mojo-engine-wave-f1b-2026-11-29.md |
| decode.qkv, Q6_K, row, gfx1100, b1 | fuse_qkv | F1-B fusion leg; its V-type refusal on the production file is what the mixed-V rows answer | bench/mojo-engine-wave-f1b-2026-11-29.md |
| decode.qkv, Q4_K/Q6_K, row, gfx1100, b1 | fuse_qkv_mixed_v | 36.64 (+1.4%), golden PASS; with VDR 37.78 (+4.5%), best decode measured | bench/mojo-engine-wave-tuning-2026-11-29.md |
| prefill.gemm, Q4_K/Q5_K/Q6_K, tokens_512, gfx1100, b12p | wmma | 30.74 vs 30.18 (+1.9%), golden PASS, argmax identical | bench/mojo-engine-wave-f2-2026-11-29.md |
| prefill.gemm, Q4_K/Q5_K/Q6_K, tokens_1022plus, gfx1100, b12p | wmma | 31.85 vs 29.41 (+8.3%), golden PASS, argmax identical | bench/mojo-engine-wave-f2-2026-11-29.md |
| spec.verify, Q4_K/Q5_K/Q6_K, row, gfx1100, b2_11 | verify_gemv | verify class built for T=2..8; host twin bit-identical to per-row decode GEMV | bench/mojo-engine-wave-spec-2026-11-29.md |

Seeding law held: no row exists without a filed
measurement. F32/F16 decode keys, Q8_0, other archs, and
the prefill tokens between classes all miss loudly by
design.

## Correctness pairing (test mode)

`tests/test_dispatch_pairing.mojo` walks every seeded
entry and checks it under exactly the claim it makes:

- WMMA rows (identity=False, fp16-class): CPU mirrors vs
  the f32 GEMM twins at rel <= 5e-3 for all three types,
  plus a per-row KL check (KL <= 1e-2) between softmaxed
  outputs.
- verify_gemv rows (identity=True): the Q4_K twin proven
  byte-identical to per-row reference GEMV in this suite;
  the Q5_K/Q6_K typed twins carry the same proof in
  tests/test_verify_gemv_typed.mojo.
- VDR and fusion rows (identity=False, no host twin):
  asserted honestly card-only (golden tolerance text plus
  filed citation). No host check is claimed for them.

## Tests

Baseline at 88602db: 288 tests. This lane adds:
test_dispatch.mojo 13 tests, test_dispatch_pairing.mojo 2
tests, test_config.mojo +2 tests (19 in that file now),
plus run_tests.sh probe legs for the new knobs. Expected
total at the next full run: 305.

Verification actually run in this session (all read back
from the logs, not assumed):
- tests/test_dispatch.mojo: 13/13 PASS.
- tests/test_dispatch_pairing.mojo: 2/2 PASS.
- tests/test_config.mojo: 19/19 PASS.
- Every other TestSuite file that imports config (the
  only pre-existing surface this lane's changes can
  reach): test_ops_rms_norm 4/4, test_ops_rope 3/3,
  test_ops_softmax_logit 4/4, test_serve 27/27,
  test_wave_e_batch_vm 5/5, all PASS.
- tests/gpu_spec_compile_gate.sh: PASS standalone (the
  full runner chain, including both edited runners,
  builds for gfx1100), and the WMMA disassembly gate
  passed inside the full-suite attempt (3 v_wmma kernels).
- Config probe legs, run standalone: defaults print
  tuned_dispatch False / dispatch_arch gfx1100; the
  override prints True / gfx1201; the bad value refuses
  with "mojo_engine_config: MOJO_ENGINE_TUNED_DISPATCH
  must be 0 or 1". Engine hello runs.

NOT completed in this session: a full run_tests.sh run to
the end. It was started; both compile gates passed and
the first TestSuite files passed, but the run was stopped
because the shared VM was carrying all five H lanes at
once and single files take minutes to compile (the
test_serve file alone accounts for about 1,496 s of test
time). The remaining unrun files import neither config
nor dispatch and no kernel or model file was modified by
this lane; the integration job should still take the full
suite's verdict before merging, as always.

Note on suite cost: the pairing walk's WMMA fixtures take
about 600 s of test time on the shared VM; the kernels
themselves are unchanged.

## Call sites deliberately left out

- **Per-layer decode GEMV dispatch inside gpu_layer**: the
  table resolves at model construction (the flag seam),
  not per launch. Per-launch resolution would put a table
  walk and string keys inside the token loop, against the
  repo's no-allocation-in-the-token-loop law; the measured
  variants are model-wide flags today, so construction
  time resolution loses nothing the measurements support.
  A per-layer table (for example V-type-dependent QKV at
  layer granularity) is the named follow-up if a future
  measurement is layer-shaped.
- **Attention and KV sites**: no filed measurement ranks
  attention kernel variants by (type, shape, arch) in this
  repo, so no rows were seeded; those keys miss loudly if
  asked.
- **The CPU model path**: dispatch advises the GPU
  kernel-variant flags only; the CPU twins are the
  reference, not a dispatch target.

## Remaining gaps

- No card window ran for this lane: the table changes
  which flags a run carries, and its on-card effect is
  exactly the already-filed per-flag measurements. A
  confirmation window (tuned dispatch on vs the manual
  flag set, same session) is the natural first card job
  after integration.
- The seeded table is code-built data (a list literal in
  seeded_table), not a file: the config seam accepts a
  full operator table as text, but there is no table FILE
  loader yet. Named follow-up if operators need one.
- apply_dispatch resolves the prefill WMMA question at
  the 1,022-token shape only; per-shape prefill resolution
  at launch time waits on the per-launch seam above.

## CORRECTION (2026-12-03, critic cycle 1, group L48): one seeded row was not measured

This filing's seeded-table section is headed "every row
measured on the RX 7900 XTX", and the table's seeding law
admits a row only where a bench note measures it. One
row did not meet that law: the plain fuse_qkv row at
decode.qkv / Q6_K, seeded citing the F1-B filing
(bench/mojo-engine-wave-f1b-2026-11-29.md). That filing
records every QKV-fusion configuration as REJECTED by
named refusal, with no timing taken - a rejection is
not a measurement, and the row should never have been
seeded.

The row has been removed from seeded_table() in
src/dispatch/table.mojo. The plain fused QKV launch
remains reachable through the operator knob
(MOJO_ENGINE_FUSE_QKV) only, until a filed measurement
earns it a row. The measured mixed-V pair rows (the
tuning wave's 36.64 tok/s, golden PASS) are unaffected,
and both QKV keys now resolve to that pair. The
heading's claim stands for the remaining rows. The
original text above stays as written; this note is
the correction of record.
