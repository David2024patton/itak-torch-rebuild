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
    bench/mojo-engine-beat-it-attn12-2026-12-01.md.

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
