# Wave 12 status, 2026-12-02 (card window run; two legs still owed)

## Exact state

- Lane: ~/workspace/lanes/beat-it-attn12, branch
  lane/beat-it-attn12, REBASED onto the wave-11 head
  9d9dabbdd5ae82243fc9cdeeed7973c501e062db. Rebased
  commits: C1 50f26f9, C2+C3 ce0469f, C4+C5 b28c821,
  C5b a72bc80, filing c55835e (the pre-status tip).
  NOTHING PUSHED. Main
  untouched at b416987. Remote mojo-max-engine =
  9d9dabb (verified by git ls-remote at window start).
- The knob MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT still
  defaults OFF (grep-verified after the rebase:
  DEFAULT_PREFILL_ATTN_GQA_SPLITDOT = False, registry
  entry default False; registry now 74 knobs, 50
  behavior / 24 memory). The dispatch variant
  attn_gqa_splitdot is still UNSEEDED with a dormant
  ask. No DECISIONS.md entry, no dispatch decision
  recorded, no default change.

## Done

- Pre-rebase full suite on the lane tree: 606/606 PASS
  (log /tmp/wave12_suite_prerebase.log on the VM).
- Rebase onto 9d9dabb. Conflicts only where predicted:
  tests/test_config_settings.mojo counts (resolved to
  74 knobs / 50 behavior / from_default=72) and the
  additive flag threading in src/dispatch/table.mojo,
  src/model/gpu_model.mojo, src/runner/generate_main.mojo,
  src/runner/serve_main.mojo (union of both
  sides, same relative order everywhere:
  verify_resident, gemv_q5k_hoist, then
  prefill_attn_gqa_splitdot).
- Post-rebase full suite: 614 run, 614 passed, 0
  failed (log /tmp/wave12_suite_rebased.log on the VM).
- Card window 1 (driver run_window_beatit12_ab.sh,
  staged base 9d9dabb / lane c55835e, sha-verified):
  golden gates 8/8 on both trees; decode arms unmoved
  (37.34-37.50 tok/s, token lists identical, golden
  first-8 match everywhere); prefill legs reproduced
  the standing fingerprint pair exactly on base and
  lane-off; device proof ran on four fixtures (drift
  in the gate's exception class, partial MAX exact;
  the printed FAIL is the small fixture's engagement
  proxy reading 0 on a bit-exact fixture - analysis in
  the filing); stage prices PASS (split-dot wins
  -23.2% at stored 512, -20.4% at 2,048, -3.1% at 18);
  Wave E route proof at default PASS. Restore
  verified: 8091/18098/8095 health 200, 8080 down,
  restart policy unless-stopped, VRAM 25,708,744,704,
  phase lock FREE. All numbers filed in
  bench/mojo-engine-beat-it-attn12-2026-12-01.md.

## What is missing (the only missing legs)

The knob-on whole-prefill measurement: prefill tok/s
at 512 and 1,022 with the split-dot route ENGAGED,
and the would-be hidden fingerprint pair at both
shapes. Window 1's knob-on legs ran under timing13,
which predates the wave-10/11/12 constructor flags
and held the flag False (marker count 0 in every
log); they measured the grouped route again. A
threaded harness, timing14 (window dir
server_proof_windows_timing14.mojo: timing13 plus
eff.verify_resident, eff.gemv_q5k_hoist,
eff.prefill_attn_gqa_splitdot passed in constructor
order and printed per leg), was built, staged onto
both server trees (sha256
2c8bfa7bee705d2a5c6baafdd1cc84ceabbff26354c2a5c28178e0ca5445be85),
and proven to thread the flag (warm legs print
split-dot 0 off / 1 on). Its timed legs never
completed: supplementary attempt 1 aborted on the
base-tree build (timing14 is lane-only by design),
attempt 2 was aborted by hand when a sibling
workstream's eval began generating on the card
mid-window (its legs are discarded as contaminated),
attempt 3 aborted at the drain check (sibling's
base-model server resident, 14.66 GB). Restore
verified after every attempt.

## Resume recipe for the missing legs

1. Confirm the card is free of the glimmer-v2-test
   workstream: `ss -tln | grep 8096` on the server
   must show nothing, and no llama-server process
   outside the runbook tenants. (That workstream is
   the main chat's Glimmer adapter eval; it swaps
   base/adapter servers on port 8096 per phase and
   holds ~16.5 GB while resident. Do not drain it
   mid-eval; its base eval ran 10:14-12:11 UTC and
   its adapter eval 13:08-13:47 UTC on 2026-12-02.)
2. Confirm the phase lock is free and the staged
   trees are still on the server at
   ~/gpu-beatit12-ab (base 9d9dabb, lane c55835e,
   expected.env and expected_sup.env in place;
   restage with stage_ab12.sh 9d9dabb c55835e plus
   the timing14 scp from stage_ab12's pattern if
   anything drifted).
3. Run ~/gpu-beatit12-ab/run_window_beatit12_sup.sh
   on the server. It re-verifies staging by sha,
   re-runs the lane golden gate, validates timing14
   knob OFF against the standing fingerprints
   (369.1010090652853 at 512, 99.85849310085177 at
   1,022) before trusting the on legs, then runs
   prefill512/1022 knob-on x2 and a decode pair. The
   on logs must show W123_TIMING
   prefill_attn_gqa_splitdot 1 and splitdot=1 marker
   count > 0; if the marker is 0 again, the legs did
   not engage and the numbers are void.
4. Fill the filing's two gaps (would-be fingerprints,
   knob-on prefill tok/s) from window_status_sup.txt,
   read directly from the log. Still no push, no
   promotion: the landing decision is David's.

## Sibling server record (for its owner)

The glimmer-v2-test adapter server drained once for
window 1 (2026-12-02 ~12:34 UTC, after 22 request-free
minutes) was launched as:
  cd ~/glimmer-v2-test && setsid
  /home/server/llama.cpp/build-vulkan2/bin/llama-server
  -m /mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf
  --lora /home/server/glimmer-v2-test/glimmer-v2-lora-bf16.gguf
  --host 127.0.0.1 --port 8096 -ngl 999 -c 8192 -np 1
Its owner relaunched it at 12:34:15 UTC (nohup form,
log server-v2.log) and drove the adapter eval to
DONE at ~13:47 UTC; the wave-12 windows left its
servers exactly as its owner placed them from then
on. Production restore state after the final wave-12
window: all runbook tenants healthy, 8080 down, lock
free.
