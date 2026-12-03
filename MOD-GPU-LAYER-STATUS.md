# MOD-GPU-LAYER-STATUS

Task: modularity step 4 — split src/model/gpu_layer.mojo and
src/model/gpu_layer_batch.mojo into per-feature packages.
Zero behavior change.

## State: LANDED on mojo-max-engine

- Landed on top of 1c6cc3ed (Stage 3 on IQ4_XS on Half B on
  Stage 2 on the relational-map package). The lane's three
  commits were rebased from base 6440d0a0 onto 1c6cc3ed, plus
  one reconciliation commit and this close-out.
- Branch: lane/mod-gpu-layer (worktree
  ~/workspace/lanes/mod-gpu-layer).

## What landed

- src/model/gpu_layer/ package: helpers (303), gate (58),
  hostchain (496), resident (859), fusions (284), step (697),
  __init__ facade (215).
- src/model/gpu_layer_batch/ package: helpers (462),
  attn_wave_e (316), attn_gqa (588), attn_splitdot (749),
  resident (1,169 after reconciliation), step (431 after
  reconciliation), __init__ facade (207).
- Both __init__ facades re-export every public name of the
  original files (plus the DT_* re-exports and, for batch,
  the gpu.device_kv scatter names); no caller was edited.

## Reconciliation against the merged tree

The split was derived from base 6440d0a0; the merged tree
has since edited the giants in place:

- gpu_layer.mojo: byte-identical between 6440d0a0 and
  1c6cc3ed. Its package needed no reconciliation.
- gpu_layer_batch.mojo: Pathways Stage 1 Half B edited
  three bodies in place (upstream attention route) and
  added one import block. The reconciliation commit
  re-derived those three bodies from the giant at 1c6cc3ed,
  byte-identical: _attention_batch_tiled_buf
  (gpu_layer_batch/resident.mojo), gpu_layer_step_batch_buf_cfg
  and gpu_layer_step_batch_cfg (gpu_layer_batch/step.mojo),
  plus their attention.upstream_bf16 imports in the
  package's per-file import style. No new top-level body
  exists on the merged tree (span sets equal, 46 + 48), so
  no placement calls were needed.
- Map citations: the lane's citation rows (INVENTORY
  MJ-MODEL, PL-F1B, PL-BEAT1-8, PL-BEAT11, PL-BEAT12;
  WIRES W118, W120, W122, W124, W126, W131, W137) were
  applied onto the merged map's current rows; the Half B
  row PL-ATTN-UPSTREAM now cites gpu_layer_batch/step.mojo
  and gpu_layer_batch/resident.mojo for the batch layer.
  Counts unchanged: 99 nodes / 166 wires (149 live),
  validator clean; visuals regenerated because the
  citations flow into the rendered data.

## Proof on the merged tree

- Byte fidelity: all 94 top-level def/struct bodies in the
  two packages are byte-identical to the giants at
  1c6cc3ed, span by span; every comment line in the giants
  survives in the packages.
- Settings printout identical before/after on the merged
  tree (tests/config_probe.mojo: plain dump 55 lines and
  the MOJO_ENGINE_DEBUG=1 effective record 139 lines,
  byte-identical; summary knobs=83).
- Registry unchanged: 83 knobs (53 behavior / 30 memory),
  84 effective lines, asserted by the suite.
- Suite: full host suite under pixi run on the landed
  tree: 737 tests run / 737 passed / 0 failed (734
  TestSuite + 3 diag), run_tests: PASS.
- Card implication: none run. These are device-path files;
  the next card window on the merged tree must re-run its
  baseline and timing legs (golden gate first) before any
  speed claim stands on the split tree.

## Seams

- No seam proved unsplittable. Every section split clean.
- One honest size note: gpu_layer_batch/resident.mojo
  stays the largest package file (1,169 lines after the
  Half B reconciliation; one coherent banner section of
  the original); subdividing it is a later pass, named in
  the filing.
- Filing: mojo-engine/bench/mojo-engine-mod-gpu-layer-2026-12-02.md
  (lane-era record, 673/673 on its base); this status file
  carries the landed-state numbers.
