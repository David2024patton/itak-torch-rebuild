# Wave 12 status, 2026-12-02 (host-side phase complete, card window waiting on sequencing)

## Exact state

- Lane: ~/workspace/lanes/beat-it-attn12, branch
  lane/beat-it-attn12, tip 57ca753 plus the filing
  commit that carries this file. Base: 192cafa
  (mojo-max-engine, wave 9). NOTHING PUSHED. Main
  untouched at b416987.
- Remote mojo-max-engine at last check: still
  192cafab155afba85a949d671c0ea5e0bf1d3e36. Neither
  wave 10 nor wave 11 has landed.
- Wave 10 lane (~/workspace/lanes/beat-it-verify10):
  tip 54ca6bd (C6) plus untracked WAVE10-STATUS.md;
  its card window and landing are still ahead of it.
- Wave 11 lane (~/workspace/lanes/beat-it-head11):
  tip b22ea94 (C3c); host work still in flight.

## Done (host side, all committed in the lane)

- Study: upstream amd_rdna attention read at the
  pinned ingest commit; mirrored pattern written into
  bench/mojo-engine-beat-it-attn12-2026-12-01.md.
- C1 f357c9a: knob MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT,
  default OFF, registry 72 knobs.
- C2+C3 cb6f09c: split-dot kernel + CPU mirror, routing
  (splitdot=1 diag marker), step/model/runner threading,
  dispatch variant attn_gqa_splitdot (unseeded, dormant
  ask, opt-outs by name).
- C4+C5 1d16e25: drift tests + device proof driver.
- C5b 57ca753: batch-1 stage-price driver.
- Filing: bench/mojo-engine-beat-it-attn12-2026-12-01.md
  (host sections complete; card sections marked
  AWAITING WINDOW, no invented numbers).

## Host measurements (the decision data so far)

- Partials (CPU mirrors, production geometry included):
  MAX exactly equal; worst SUM drift 9.54e-07; worst
  merged drift 3.58e-07.
- Logits (invariance harness, split-dot twin swapped
  in): worst vs solo 2.384185791015625e-07 (batch 13),
  worst vs standing batch 2.384185791015625e-07
  (batch 27), batch 1 exact, core arm exact. Same size
  as the gate's standing split-KV exception (worst
  2.38e-07, bound 1e-6).
- Per-file tests: config_prefill 23/23, config_settings
  10/10, dispatch 59/59, dispatch_pairing 2/2,
  attention_gqa_cpu 4/4, attention_splitdot_cpu 4/4,
  batch_invariance_splitdot 3/3. Runner modules
  compile-checked by import build.
- Full suite: tests/run_tests.sh launched 2026-12-02
  under `pixi run` on the lane tree, log at
  /tmp/wave12_suite2.log (first launch without pixi
  run failed at the WMMA gate on a missing bare `mojo`
  and was relaunched correctly; that failure is a
  launch error, not a tree failure). Expected count
  606. CHECK THE LOG before citing the suite as green;
  if the process died with the session, relaunch:
  cd ~/workspace/lanes/beat-it-attn12/mojo-engine &&
  PATH=$HOME/mojo-probe/bin:$PATH pixi run bash
  tests/run_tests.sh.

## What remains, in order (the resume recipe)

1. Confirm the full suite green on the lane tree
   (above). If it is red, fix in the lane; do not
   rebase onto a red tree.
2. Wait for waves 10 and 11 to land on mojo-max-engine
   (git ls-remote; wave 10 first, then wave 11).
3. Rebase lane/beat-it-attn12 onto the landed head.
   Expected friction: src/config/settings.mojo knob
   counts (wave 11 adds its own knob), tests'
   settings/dispatch counts, gpu_model.mojo and
   generate_main.mojo flag threading (wave 11 touches
   the same lists), DECISIONS/map conflicts avoided
   (this wave adds neither).
4. Re-run the full suite on the rebased tree.
5. Confirm the phase lock is free, then stage and run
   the window:
   ~/workspace/lanes/beat-it-attn12-window/stage_ab12.sh
   <landed-head> <rebased-lane-tip>, then on the server
   ~/gpu-beatit12-ab/run_window_beatit12_ab.sh.
   Arms: base / lane-off / lane-on over timing13 decode
   and prefill; device proof; stage price at stored
   18 / 512 / 2,048; route proof at default. Port 8080
   stays DOWN (the driver restores it down as found).
6. Fill the filing's AWAITING WINDOW sections: would-be
   fingerprints at 512 / 1,022 (hidden_sum on the
   knob-on prefill legs), prefill tok/s per arm,
   stage prices per depth, decode step medians
   (expected unmoved), token identity across arms,
   splitdot=1 marker counts, golden gates, restore
   verification. State the at-depth decode effect as
   52 x stage delta arithmetic, named as arithmetic.
7. Report to David. Still no push, no promotion: the
   landing decision is his, priced by the completed
   filing.
