# Modularity step 4: the gpu_layer pair split (2026-12-02)

David's order (2026-11-30): one core pulling modules in; every
section its own module, so an edit touches the little file.
Step 4 of the sequence in bench/mojo-engine-modularity-audit-
2026-11-30.md (giants 2 and 7): src/model/gpu_layer.mojo and
src/model/gpu_layer_batch.mojo become packages. Pure code
motion: no numerics change, no route change, no knob change,
no default change.

## Base and head

- Base: mojo-max-engine 6440d0a0 (the IQ real-file filing on
  top of the tuner landing c9049a11).
- Lane: lane/mod-gpu-layer.
- Sizes at base, re-measured: gpu_layer.mojo 2,609 lines
  (audit said 2,536 at its base), gpu_layer_batch.mojo 3,605
  lines (audit said 1,626; waves 5-8, the pathways kv_store
  seam threading, and the wave-12 split-dot section landed
  in it since).

## The split

Both files are now packages behind thin __init__ facades
that re-export every name the single files exposed, so
every standing import path (from model.gpu_layer import
..., from model.gpu_layer_batch import ...) is unchanged
and no caller was edited. The cut follows each file's own
section banners:

model/gpu_layer/ (from gpu_layer.mojo):
- helpers.mojo (303 lines): GATE_THREADS and the pure shape
  helpers (gpu_layer_check_proj / _fuse_gate_up / _fuse_qkv
  / _norm, rope_launch_shape). Bottom of the import graph.
- gate.mojo (58): the sigmoid gate assembly (_sigmoid,
  attn_gate_kernel, attn_gate_cpu).
- hostchain.mojo (496): the Wave C host-chained launch
  helpers, including _check_view and _norm_buffer, which
  the resident slices also consume.
- resident.mojo (859): the Wave D device-resident launch
  helpers and attention_device_resident(_cfg).
- fusions.mojo (284): the F1-B/tuning fused pairs
  (_GateUpPair + _proj_gate_up_buf, _QkvTriple +
  _proj_qkv_buf).
- step.mojo (697): the public surface (gpu_logits(_buf),
  gpu_layer_step, _cfg, _buf, _resident, _hostchain,
  _ffn_width), names and signatures frozen.
- __init__.mojo (215): the original module doc verbatim
  plus the facade re-exports (including the DT_* names
  importers take from here).

model/gpu_layer_batch/ (from gpu_layer_batch.mojo):
- helpers.mojo (462): the pure shape helpers, row helpers,
  and CPU twins (attention_batch_causal_cpu,
  kv_scatter_rows_cpu).
- attn_wave_e.mojo (316): the Wave E batched tiled pair
  (attention_batch_tiled_kernel, attention_batch_merge_
  kernel) and their launcher _launch_batch_tiled.
- attn_gqa.mojo (588): the Beat-It Wave 5 GQA-grouped
  attention, intact.
- attn_splitdot.mojo (749): the Beat-It Wave 12 split-dot
  grouped attention, intact and in the same call order.
- resident.mojo (1,152): the device-resident launch
  helpers, the KV append trio over the DeviceKvStore seam
  (_kv_scatter_row_at_slot, _kv_append_one_device,
  _kv_append_batch_device), and the attention coordinator
  _attention_batch_tiled_buf. Named honestly: at 1,152
  lines this is the one slice that stays large; it is one
  coherent banner section of the original (the resident
  launch helpers), and subdividing it further is a later
  pass, not this one.
- step.mojo (405): the public surface
  (gpu_layer_step_batch(_cfg / _buf_cfg)).
- __init__.mojo (207): the original module doc verbatim
  plus the facade re-exports (including the device_kv
  scatter names the file re-exported for standing
  importers).

Two placement calls, named: _launch_batch_tiled sat inside
the batch file's resident section but is the Wave E
attention launcher (it launches attention_batch_tiled_
kernel), so it lives in attn_wave_e.mojo with its kernels;
kv_scatter_rows_cpu sat between the split-dot section and
the resident section but is a pure CPU twin, so it lives
in helpers.mojo with the other twins. Both moves are
import-graph neutral (their callers reach them through
the facade or through siblings that already import the
receiving file's layer).

The pathways-era seams survive intact by construction:
the kv_store generic threading ([Store: DeviceKvStore])
rides inside the moved bodies, and the wave-12 split-dot
section is a whole file of its own, byte-identical, in
the same call order (resident's _attention_batch_tiled_buf
reaches _launch_batch_tiled_gqa_splitdot exactly as
before).

Historical prose was left as written: comments, docstrings,
dispatch-row evidence text, bench filings, and DECISIONS
entries that name the old file paths are records of the
tree as it was. The relational map is the living document
and carries the current locations (below).

## Proof (host)

- Byte fidelity: all 94 top-level def/struct bodies across
  both files compare byte-identical before/after (span-by-
  span check), and every original comment line survives.
- Compile: the heaviest importers type-check through both
  packages (gpu_model, gpu_verify, gpu_dflash_model clean;
  the runner chain builds inside the suite's GPU spec
  compile gate).
- Suite: base tree 673 run / 673 passed / 0 failed; split
  tree 673 run / 673 passed / 0 failed. Identical counts,
  matching the landed record at the tuner landing (the
  base commit added no tests). Method, stated plainly:
  both full runs were killed at file 60 of 90 by an agent
  runtime restart; each was then completed piecewise with
  the suite's own remaining phases verbatim (files 61-90
  under the suite's env discipline, the diag pass, the
  config probes, the engine hello), every per-file summary
  logged, and the totals summed from those summaries. One
  environment note: probe_config_settings.sh runs its legs
  under env -i and takes the pixi branch; a bare-mojo
  invocation under env -i cannot locate the std library
  (proven identical on the pristine base tree), so that
  one probe ran for the split tree on the transplanted
  lane tree under pixi, after a diff proved the
  transplanted src/ and tests/ byte-identical to the
  scratch tree the rest of the split suite ran on.
  Result: probe_config_settings PASS on the split tree
  (file layer, sources, precedence, refusals, absent-file
  identity), and the telemetry and paths probes plus the
  engine hello PASS in the scratch tree.
- Settings printout: tests/config_probe.mojo output
  (plain dump, and the MOJO_ENGINE_DEBUG=1 effective
  record) byte-identical before/after.
- Golden/fingerprint host fixtures: unchanged (the suite's
  batch-invariance and golden fixtures run green on both
  trees; no fixture file was touched).
- Map: MJ-MODEL's inventory row records the split;
  PL-F1B, PL-BEAT1-8, PL-BEAT11, PL-BEAT12 source citations
  and wires W118, W120, W122, W124, W126, W131, W137 now
  name the submodule files. No node or wire was added or
  removed (a pure move): totals stand at 97 nodes / 154
  wires.

## Card implication

None run in this lane. These ARE device-path files: per
the audit's step-4 note, the next card window on the merged
tree must re-run its baseline and timing legs (the standing
window construction: golden gate first) before any speed
claim stands on the split tree. Until that window runs, the
split tree is host-proven only, and this filing claims
nothing on device.
