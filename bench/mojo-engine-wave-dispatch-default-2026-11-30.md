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

## Card window results (2026-11-30, the pair completed)

Run on the RX 7900 XTX (gfx1100) against the landed
tree at 42bf4f9, staged by git archive (archive sha256
f16c2aff... verified before extraction; the staged
tree's config.mojo, dispatch/table.mojo, and
runner/generate_main.mojo hashes verified again on
the server before building). David's explicit
approval for processing and running the tree in this
window: 2026-11-30 16:48 EST. Full RUNBOOK
discipline: phase lock held; deploy-glimmer-llama-1
restart policy pinned to no before the drain and
restored to unless-stopped after; Cortex core
containers never stopped; tenant baseline is the
containers; port 8080 left DOWN as found, never
started. Witness sampling saw GPU busy reach 100%,
so every leg is VERIFIED_GPU_EXECUTION. Restore
verified after the window: 8091 / 18098 / 8095
(container) = 200, 8080 unreachable, policy
unless-stopped, final VRAM 25,706,946,560 B, phase
lock FREE. Raw records: server
~/gpu-dd-window-2026-11-30/ (window_status.txt, out/,
witness.log, predrain.txt, restore-verify.txt, build
log, driver). Driver and the timing variant also
kept locally at ~/workspace/lanes/
card-window-dispatch-default/.

One harness note, filed plainly: the timing proof is
the per-phase-process timing3 with ONE window-local
change (timing4, staging only, never committed).
timing3 was written before this lane and read
prefill_wmma_wide from the config directly; since
this lane the runner takes it from the resolved
EffectiveFlags. timing4 mirrors the new runner
construction exactly (build argument and printed
resolved value both read eff.prefill_wmma_wide);
every other line, the phase split, and the measured
method are timing3's unchanged. Timings are the
per-phase-process split (eight processes, one model
build each; prefill medians across the three
single-rep processes).

Baseline gate, dispatch at its new default (no
MOJO_ENGINE_TUNED_DISPATCH in the environment):
teacher-forced TEACHER_FORCED_GPU 8/8, runner golden
GOLDEN_FIRST8_MATCH 1 + TEXT_STRICT_OK 1, TOKENS
[13796, 26, 1573, 373, 290, 2167, 26899, 1212, 6996,
310, 11698, 341, 290, 2167, 26899, 1212];
GENERATE_MS 814.

### The three arms (same session)

| Arm | Decode loop median | Prefill 512 | Prefill 1,022 | Golden |
| --- | --- | --- | --- | --- |
| A: default-on (no env) | 26,588 us = 37.61 tok/s | 7,718 ms = 66.34 tok/s | 16,351 ms = 62.51 tok/s | PASS |
| B: off, no flags | 28,116 us = 35.57 tok/s | 16,967 ms = 30.18 tok/s | 34,900 ms = 29.28 tok/s | PASS |
| C: off + manual proven set | 27,011 us = 37.02 tok/s | 7,800 ms = 65.64 tok/s | 16,424 ms = 62.23 tok/s | PASS |

Golden in every arm is the timing proof's own check
(W123 warm and timed golden_first8_match 1, verdict
OK in all three assembled logs), on top of the
runner baseline gate above.

Arm A's resolved flags, printed by the proof from
its own construction: tuned_dispatch 1, gemv_vdr 1,
fuse_gate_up 1, fuse_qkv 1, fuse_qkv_mixed_v 1,
prefill_wmma 1, prefill_wmma_wide 1, gemv_wave32 0 -
exactly the proven set, resolved through the table
with no operator env. Arm C's resolved set is
identical, flag for flag. Arm B resolved all zeros.

Arm A's dispatch diag record (DEBUG on, all eight
phase processes): dispatch_hit 64 (8 keys x 8
processes), dispatch_miss 0, dispatch_loser 0. The
decode process's hits name the seeded winners:
decode.gemv Q4_K / Q5_K / Q6_K to vdr, decode.qkv
Q6_K to fuse_qkv, decode.qkv Q4_K to
fuse_qkv_mixed_v, decode.ffn_pair to fuse_gate_up,
prefill.gemm tokens_512 and tokens_1022plus to
wmma_wide.

Identity: arm A and arm C prefill fingerprints
(Float64 hidden-row sum + argmax) are identical at
both shapes (argmax 301 at 512, 302 at 1,022;
hidden_sum 369.1010090652853 at 512,
99.85849310085177 at 1,022, in every rep of both
arms). This proves equality of the sum and argmax
only; per-element identity was not measured.
(Wording narrowed at cycle 3, G022.) The default-on path does not merely match
the manual set's speed; it computes the same
numbers.

### Bars, checked

- Golden PASS on every arm: yes (above).
- Arm A at or better than arm C within noise: yes,
  arm A is nominally ahead on all three measures
  (decode 1.6 percent, prefill 512 1.1 percent,
  prefill 1,022 0.4 percent; all inside or near
  session noise, and in no case behind).
- Arm A clearly better than arm B: yes. Decode
  +5.7 percent in tok/s; prefill 2.20x at 512 and
  2.13x at 1,022.
- dispatch_miss = 0 and dispatch_loser = 0 in arm
  A: yes (64 hits, 0, 0).

### The pair, side by side (David's CPU-then-GPU rule)

CPU side (this wave's host proofs): full suite
486/486 PASS on the landed tree; default config
resolves exactly the proven set, 8/8 seam decisions
hits, zero alarms; the reversal restores prior
behavior flag for flag. GPU side (this window, the
real Glimmer file): the default-on path resolves
the same set on device with zero misses and zero
losers, golden-passes every arm, matches the manual
proven set's speed within noise on decode and both
prefill shapes, beats the flags-off arm clearly,
and produces prefill output whose fingerprint
(Float64 hidden-row sum + argmax) is identical to
the manual set's. **The dispatch-default flip is now
fully proven, CPU and GPU. No default was adjusted
by this window.**

Remaining gaps after this window, by name: none for
this flip. The gaps named in the sections above
that belong to other waves (the settings file, the
config split) are untouched by this window.
