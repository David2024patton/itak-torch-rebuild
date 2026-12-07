# Wave 12 status: LANDED 2026-12-02

David granted the exception ("Grant the exception and land wave 12
behind its switch", 2026-12-02 15:03 EST) and the wave landed the
same day in the established wave pattern:

- Lane rebased onto the OTEL/licenses head f5cc68cb (one conflict,
  settings counts, resolved to the combined truth: 75 knobs, 50
  behavior / 25 memory, 13 sections). Host suite on the rebased
  tree and again on the promoted tree: 629 run / 629 passed.
- The gate's SECOND named exception is recorded in
  tests/test_batch_invariance.mojo: attention partials summation
  regrouping (team-dot split), worst per-element drift 5.96e-07
  against the bound 1e-6 (first exception: split-KV merge,
  2.38e-07). The split-dot gate arm asserts under LOGIT_BOUND.
- Promotion: attn_gqa_splitdot rows seeded at prefill.attention
  for both shapes, selectable, identity=False; named opt-out
  MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT=0 reads the grouped route
  back exactly. DECISIONS.md carries the entry with the grant.
- Standing fingerprint pair is now 368.83943708986044 at 512 and
  99.86595419794321 at 1,022.
- Confirmation window on the landed tree (2026-12-02 23:50 to
  2026-12-03 00:00 UTC, staged by git archive with sha256
  verification, witness 21,969 samples max busy 100 percent):
  golden gate PASS; promoted default (no knob set) 503.94 /
  502.45 tok/s at 512 and 456.05 / 453.82 at 1,022 with the new
  fingerprint pair on every rep, flag print 1, marker count 156;
  opt-out 472.76 / 410.77 with the old pair on every rep, flag 0,
  markers 0; decode spot token-identical (golden_first8_match 1).
  Restore verified (8091 / 18098 / 8095 health 200, 8080 down as
  found, lock free at the post-window read).
- Filing: mojo-engine/bench/mojo-engine-beat-it-attn12-2026-12-01.md carries
  the measurement package and the landing section. Map:
  PL-BEAT12 LIVE, wires W137 / W138 (91 nodes / 138 wires).

The record below is the pre-landing measurement package state,
kept as filed.

# Wave 12 status, 2026-12-02 (MEASUREMENT COMPLETE; held unlanded, David's call pending)

## Exact state

- Lane: ~/workspace/lanes/beat-it-attn12, branch
  lane/beat-it-attn12, REBASED onto the wave-11 head
  9d9dabbdd5ae82243fc9cdeeed7973c501e062db. Rebased
  commits: C1 50f26f9, C2+C3 ce0469f, C4+C5 b28c821,
  C5b a72bc80, filing c55835e, window filing 9c2ead8,
  plus the supplementary-window filing commit that
  carries this status update. NOTHING PUSHED. Main
  untouched at b416987. (Remote mojo-max-engine has
  since advanced to 14cf990 by the OTEL exporter
  lane's own landing; this lane was not rebased onto
  it and does not need to be while held.)
- The knob MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT still
  defaults OFF (grep-verified after the rebase:
  DEFAULT_PREFILL_ATTN_GQA_SPLITDOT = False, registry
  entry default False; registry now 74 knobs, 50
  behavior / 24 memory). The dispatch variant
  attn_gqa_splitdot is still UNSEEDED with a dormant
  ask. No DECISIONS.md entry, no dispatch decision
  recorded, no default change.

## Done

- Pre-rebase full suite on the lane tree: 606/606 PASS.
  Post-rebase full suite: 614 run, 614 passed, 0
  failed.
- Card window 1 (driver run_window_beatit12_ab.sh,
  staged base 9d9dabb / lane c55835e, sha-verified):
  golden gates 8/8 on both trees; decode arms unmoved
  (37.34-37.50 tok/s, token lists identical, golden
  first-8 match everywhere); prefill legs reproduced
  the standing fingerprint pair exactly on base and
  lane-off; device proof on four fixtures (drift in
  the gate's exception class, partial MAX exact);
  stage prices PASS (split-dot wins -23.2% at stored
  512, -20.4% at 2,048, -3.1% at 18); Wave E route
  proof at default PASS. Restore verified.
- Supplementary window (driver
  run_window_beatit12_sup.sh), RUN 2026-12-02
  14:39-14:46 UTC after three aborted attempts and
  after the sibling glimmer-v2-test eval pipeline
  finished on its own (FINISHER2_DONE 14:36:35 UTC;
  port 8096 free, no sibling processes, verified
  twice before launch; nothing of the sibling's was
  drained by this window). Staging re-verified by
  sha (timing14
  2c8bfa7bee705d2a5c6baafdd1cc84ceabbff26354c2a5c28178
  e0ca5445be85 on both trees); entry baseline healthy;
  drain 33,247,232 bytes VRAM; lane golden gate
  TEACHER_FORCED_GPU 8/8; witness 736 samples, max
  busy 100 percent (VERIFIED_GPU_EXECUTION).
  - Validation, timing14 knob OFF: fingerprints
    reproduced exactly on every rep
    (369.1010090652853 at 512, 471.02 tok/s;
    99.85849310085177 at 1,022, 409.62 tok/s).
  - Knob ON, engaged (resolved flag print 1 on / 0
    off; splitdot=1 marker count 156 in the on r1
    log, 0 in the off log): prefill 500.98 / 501.96
    tok/s at 512 (+6.4 / +6.6 percent over knob OFF)
    and 452.41 / 453.82 tok/s at 1,022 (+10.4 / +10.8
    percent). Would-be fingerprint pair:
    368.83943708986044 at 512 (distance
    -0.26157197542486 from standing, relative
    7.09e-4) and 99.86595419794321 at 1,022
    (+0.00746109709144, relative 7.47e-5); sums
    bit-identical across all reps and both runs;
    argmax unchanged (301 at 512, 302 at 1,022) on
    every rep of every arm.
  - Decode under timing14 unmoved: off 37.68 tok/s,
    on 37.71 tok/s, token lists identical,
    golden_first8_match 1 on both.
  - Restore verified (restore-verify_sup.txt):
    restart policy unless-stopped, health 200 on
    8091 / 18098 / glimmer container 8095, port 8080
    down as found, final VRAM 25,702,846,464, phase
    lock FREE.
  - All numbers filed in
    mojo-engine/bench/mojo-engine-beat-it-attn12-2026-12-01.md.

## What is missing

Nothing. The wave's measurement package is complete:
host drift, device proof, stage prices, engaged
whole-prefill speeds, and the would-be fingerprint
pair are all measured and filed. What remains is
David's grant/deny decision on the
summation-regrouping exception. If he grants, the
landing is a separate step (rebase onto the then
current head, seed the variant, record the DECISIONS
entry, push). If he denies, the lane stays held as
the fused-norm lane is held.

## Sibling server record (for its owner)

The glimmer-v2-test workstream ran its own pipeline
to completion on 2026-12-02: base eval (eval-base3,
40/40) and LoRA eval (eval-v2b, 40/40) scored by its
finisher2.sh, FINISHER2_DONE at 14:36:35 UTC, its
8096 server killed by its own finisher. The
supplementary wave-12 window launched three minutes
later into the genuinely free card and left all
production tenants restored and healthy. The one
earlier drain (window 1, ~12:34 UTC) and its exact
launch command remain recorded in the previous
version of this file and in the filing.
