# Wave DISPATCH-DEFAULT: the proven speed set, on by default through the dispatch table (2026-11-30)

Lane: lane/dispatch-default, based on mojo-max-engine at
73b9f97. Host-side build only: no card window, no server
contact, no pushes. This wave is the one deliberate
exception to the off-by-default law in this repo, and the
exception covers exactly what David approved, quoted:

> "Turn on the proven speed set through the dispatch table"
> (David, 2026-11-30 14:10 EST, options-widget tap plus text)

DECISIONS.md records the promotion the same day, per the
repo's earn-a-default law (an experiment earns a default
only with hardware proof recorded in this repo).

## What changed

1. **The enabling default flipped.**
   `DEFAULT_TUNED_DISPATCH` is now True
   (src/config.mojo). With no operator table text
   supplied, the seeded table resolves at model
   construction by default. Named companion changes: the
   config probe's default line expects `tuned_dispatch
   True` and gains an explicit-off probe leg
   (MOJO_ENGINE_TUNED_DISPATCH=0 reads False);
   test_config's H3 defaults test asserts the promoted
   default; test_dispatch's off-path identity test now
   sets the flag off explicitly. No other default in the
   file moved: SPEC_VERIFY_MIN_T, the wide flag itself,
   and every other experiment flag are untouched.

2. **The wide tile joined the table.** The H3 table had
   no wide row: EffectiveFlags carried no
   prefill_wmma_wide field and the runners read the wide
   flag from config directly, so the table could not
   reach it. Now:
   - The seeded prefill keys carry two selectable rows
     each: the wide tile first (variant `wmma_wide`,
     citing the W1 note), the F2 row second under the
     same key as the named fallback.
   - EffectiveFlags carries `prefill_wmma_wide`;
     `dispatched_flags` remains the one wiring point,
     and both runners take the wide flag from `eff` at
     all four model-construction sites.
   - **Precedence rule** (stated in apply_dispatch and
     proven by test): plain resolution selects wide. An
     operator who explicitly set
     MOJO_ENGINE_PREFILL_WMMA_WIDE=0 opts out by name:
     the seam asks for the F2 variant specifically and
     wide stays off, so the opt-out falls back to the F2
     resolution. An operator-set wide=1 stands and keeps
     prefill_wmma on with it. An operator table with no
     wide rows resolves prefill to its F2 row exactly as
     before this wave.
   - Telling an explicit 0 from the unset default needed
     one new config fact: `prefill_wmma_wide_set`,
     recorded by load() when the env var is present at
     all, printed by the config probe (probe expectations
     added for both the unset and set states). The wide
     flag's own default stays False; wide arrives
     through the table only.

3. **Proofs** (below): default-on identity, the
   reversal, and the alarms, all on host.

## What the new defaults resolve to, key by key

Proven by tests/test_dispatch.mojo
(test_default_config_resolves_exactly_the_proven_set and
the seeded-resolution tests) against a config carrying
no operator choices, arch gfx1100:

| Key | Resolves to | Effective flag |
| --- | --- | --- |
| decode.gemv, Q4_K / Q5_K / Q6_K, row, b1 | vdr | gemv_vdr = on |
| decode.gemv, wave32 (any of the three types) | recorded loser, never selected (selectable=0) | gemv_wave32 stays off |
| decode.ffn_pair, any, b1 | fuse_gate_up | fuse_gate_up = on |
| decode.qkv, Q6_K, row, b1 | fuse_qkv and fuse_qkv_mixed_v | both on |
| decode.qkv, Q4_K, row, b1 | fuse_qkv_mixed_v | fuse_qkv = on, fuse_qkv_mixed_v = on |
| prefill.gemm, Q4_K / Q5_K / Q6_K, tokens_512, b12p | wmma_wide (66.76 tok/s card) | prefill_wmma = on, prefill_wmma_wide = on |
| prefill.gemm, Q4_K / Q5_K / Q6_K, tokens_1022plus, b12p | wmma_wide (63.38 tok/s card) | prefill_wmma = on, prefill_wmma_wide = on |
| spec.verify, Q4_K / Q5_K / Q6_K, row, b2_11 | verify_gemv (byte-identical claim) | structural; no flag |

The flag seam asks 8 of these per construction (3 GEMV,
1 FFN pair, 2 QKV, 2 prefill); on the default config all
8 decisions are hits with zero alarms. The F2 rows
remain in the table under the prefill keys and resolve
by name (variant_decision) for the explicit opt-out.

## The reversal

One setting restores the pre-promotion behavior exactly:
`MOJO_ENGINE_TUNED_DISPATCH=0`. The off path returns the
config flags untouched (the wide flag included) and runs
zero resolutions, so construction is launch-for-launch
the pre-H3 tree. Proven by
test_default_on_reversal_restores_prior_behavior and
test_dispatched_flags_off_is_identity.

## Host proofs (results, read from the run logs)

- Baseline full suite on the untouched base tree:
  480 run / 480 passed / 0 failed, `run_tests: PASS`
  (WMMA gate and GPU_SPEC gate PASS inside it).
- Commit 1: test_config 27/27, test_dispatch 13/13;
  probe output read directly: default `tuned_dispatch
  True`, explicit 0 `tuned_dispatch False`,
  `prefill_wmma_wide False` (its default unmoved).
- Commit 2: test_dispatch 15/15, test_dispatch_pairing
  2/2 (the walk now pairs the wide rows through the
  wide CPU mirrors at the fp16 bar plus per-row KL, 3
  types, F2 rows unchanged at 3 types), test_config
  27/27, test_serve 27/27, GPU_SPEC_GATE PASS (kernels
  9, runner build included).
- Commit 3: test_dispatch 19/19. The new proofs:
  - default config resolves exactly the proven set
    (table above), 8/8 seam decisions hits, zero alarms;
  - the reversal restores prior behavior flag for flag,
    zero resolutions;
  - the alarms still fire under default-on: an operator
    table lacking the exercised keys misses loudly by
    name (dispatch_miss) and sets nothing, and a loser
    row forces an operator-set wave32 off by name
    (dispatch_loser);
  - all 3 seeded wave32 rows remain selectable=0.
- Final full suite on the lane's final tree (log read
  directly): **486 run / 486 passed / 0 failed / 0
  skipped, `run_tests: PASS`** - exactly the total
  computed before the run (480 baseline + 6 new tests:
  2 in commit 2, 4 in commit 3). WMMA_GATE PASS (total
  v_wmma count 6), GPU_SPEC_GATE PASS (kernels 9,
  runner build included).

## The pair (David's CPU-then-GPU rule)

CPU side: the host proofs above. GPU side: OWED, the
card script below. Until it runs:

**The flip is not fully proven. Its GPU side is named
here as owed, and no other default changes.**

## The card window script (exact)

Staging and discipline are the standing RUNBOOK's
(docs/RUNBOOK.md): git archive of the integrated head
carrying this lane, sha256 verified before building;
phase lock held; deploy-glimmer-llama-1 restart policy
pinned to no before drains and restored after; Cortex
core containers never stopped; tenant baseline is the
containers (8091 / 18098 / 8095 = 200); port 8080 stays
down as found. One model build per process (the MAX
allocator lesson). Build the runner and the timing
proof from the staged tree.

1. Golden gate first, dispatch at its new default (no
   MOJO_ENGINE_TUNED_DISPATCH in the environment):
   teacher-forced 8/8, runner GOLDEN_FIRST8_MATCH 1,
   TEXT_STRICT_OK 1 on the production Glimmer Q4_K_M
   file.
2. Arm A (default-on): the timing proof with no
   dispatch env set. Record the decode loop median and
   prefill at 512 and 1,022 tokens, plus the run's
   dispatch diag lines.
3. Arm B (explicitly off): the same proof with
   MOJO_ENGINE_TUNED_DISPATCH=0 and the manual proven
   flag set (MOJO_ENGINE_GEMV_VDR=1,
   MOJO_ENGINE_FUSE_GATE_UP=1, MOJO_ENGINE_FUSE_QKV=1,
   MOJO_ENGINE_FUSE_QKV_MIXED_V=1,
   MOJO_ENGINE_PREFILL_WMMA=1,
   MOJO_ENGINE_PREFILL_WMMA_WIDE=1) - the set arm A is
   expected to reproduce through the table. Same
   shapes, same session.
4. Bars: golden PASS on both arms; arm A's decode loop
   median and both prefill shapes at or better than arm
   B's within noise (the window 5(e) precedent measured
   0.24 percent); the exercised keys show
   dispatch_miss = 0 and dispatch_loser = 0 in arm A's
   diag record.
5. File the results as a new section in this note: the
   pair completed (host numbers from the proofs above,
   card numbers from the window, side by side), restore
   verified per the RUNBOOK before the filing commit.

## Remaining gaps, by name

- Device execution of the default-on path: owed, the
  window scripted above. Everything in this note about
  the flip is host proof and compile proof until then.
- The card window 5(e) equivalence was measured with
  dispatch explicitly on (MOJO_ENGINE_TUNED_DISPATCH=1)
  and without the wide rows; the scripted window is
  what promotes that evidence to the default-on,
  wide-carrying path.
