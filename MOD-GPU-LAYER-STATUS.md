# MOD-GPU-LAYER-STATUS

Task: modularity step 4 — split src/model/gpu_layer.mojo and
src/model/gpu_layer_batch.mojo into per-feature packages.
Zero behavior change. Host-only lane. NO PUSH (landing is a
later serialized push by the parent).

## State: DONE (host-proven), awaiting landing

- Base: mojo-max-engine 6440d0a08a5eb39cfbd5eabbbd5063c36db98955
  (IQ real-file filing on top of the tuner landing c9049a11).
- Branch: lane/mod-gpu-layer (worktree ~/workspace/lanes/mod-gpu-layer).

## What landed in the lane

- src/model/gpu_layer/ package: helpers (303), gate (58),
  hostchain (496), resident (859), fusions (284), step (697),
  __init__ facade (215).
- src/model/gpu_layer_batch/ package: helpers (462),
  attn_wave_e (316), attn_gqa (588), attn_splitdot (749),
  resident (1,152), step (405), __init__ facade (207).
- Both __init__ facades re-export every public name of the
  original files (plus the DT_* re-exports and, for batch,
  the gpu.device_kv scatter names); no caller was edited.
- Relational map refreshed in-lane (INVENTORY MJ-MODEL note +
  PL-F1B / PL-BEAT1-8 / PL-BEAT11 / PL-BEAT12 source
  citations; WIRES W118 / W120 / W122 / W124 / W126 / W131 /
  W137 prose). No node or wire added or removed: 97 nodes /
  154 wires stand.
- Filing: mojo-engine/bench/mojo-engine-mod-gpu-layer-2026-12-02.md.

## Proof

- Byte fidelity: all 94 top-level def/struct bodies
  byte-identical before/after; every original comment line
  survives.
- Suite: base 673 run / 673 passed / 0 failed; split tree
  673 run / 673 passed / 0 failed. Identical counts. (Both
  full runs were killed at file 60 of 90 by an agent runtime
  restart and completed piecewise with the suite's own
  remaining phases verbatim; per-file summaries logged in
  ~/workspace/lanes/mod-gpu-layer-{base,split}-suite*.log and
  mod-gpu-layer-{base,split}-completion.log.)
- Settings printout identical before/after (plain dump and
  the MOJO_ENGINE_DEBUG=1 effective record).
- probe_config_settings PASS on the split tree (run on the
  transplanted lane under pixi; its env -i legs cannot run
  under bare mojo, proven identical on the pristine base).
- Card implication: none run. These are device-path files;
  the next card window on the merged tree must re-run its
  baseline and timing legs (golden gate first) before any
  speed claim stands on the split tree.

## Seams

- No seam proved unsplittable. Every section split clean.
- One honest size note: gpu_layer_batch/resident.mojo stays
  at 1,152 lines (one coherent banner section of the
  original); subdividing it is a later pass, named in the
  filing.
