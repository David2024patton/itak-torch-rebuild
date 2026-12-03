# Relational map verification and the visual tree renderer

Date: 2026-12-03 (filed under the brief's 2026-12-02 name).
Base: mojo-max-engine 6440d0a08a5eb39cfbd5eabbbd5063c36db98955
(the IQ real-file leg), verified by git ls-remote at dispatch.
Lane: lane/mod-relmap-visual. No engine source changes; the
work is docs/relational-map/, docs/MAP.md, and the new tool
under tools/relmap/.

## What was asked

Verify the relational map's claim (97 nodes, 154 wires after
the tuner landing) against the code, fix any drift in the map
data itself, and build a data-driven renderer that turns the
map into a visual tree (interactive HTML plus a static sheet),
so the picture regenerates on demand and never goes stale.

## Verification result

The headline claim is TRUE. The three tables were parsed and
cross-checked mechanically (tools/relmap/relmap.py), and the
code tree was read module by module:

- NODES.md: 97 rows; stated totals recompute exactly from the
  rows (80 LIVE including 24 on the paused Go and Rust lines,
  13 PLANNED, 4 ABSENT).
- WIRES.md: 154 rows, ids W01 to W154 complete, no
  duplicates; every endpoint is a real node; class totals
  recompute exactly under the file's own convention
  (136 live, 14 planned, 4 absent).
- Coverage: every directory and file under mojo-engine/src/
  (attention, config, dispatch, generate, gguf, gpu, kernels
  including kernels/iq with its 8 table files and manifest,
  kv, model, ops, runner, sampler, serve, spec, telemetry,
  tokenizer, diag.mojo, main.mojo) maps to at least one node;
  mojo-engine/tools/ holds only the tuner (MJ-TUNER); the 13
  Rust crates and the 8 Go platform packages each have their
  node; platform/cmd has GO-TORCHD. No module is missing.

## Drift found and fixed (five items, all in the map data)

1. INVENTORY.md had no row for UPSTREAM-NN-SAMPLING (96
   inventory rows against 97 nodes; the node is an endpoint
   of W115 and W135). Row added to the External table,
   sourced from the sampler adoption record.
2. DIAGRAM.md was missing 13 nodes from every picture
   (UPSTREAM-NN-SAMPLING, PL-BEAT3 to PL-BEAT12, PL-H2,
   PL-H4) against its own header claim, and drew wires W151
   and W152 backwards (into MJ-TUNER; the table runs them
   out of it). Nodes and arrows restored to match WIRES.md.
   The durable fix is the renderer: pictures are now drawn
   from the tables, so they cannot fall behind them again.
3. WIRES.md: the "Planned and absent wires" section held
   three fragments out of numeric order (W128 to W131, W137,
   W138, W151 to W154 appended after W150 by later
   landings). Rebuilt as one table sorted by wire id; no row
   text changed.
4. All four map files still carried the stamp "Built from
   the code at branch head b5522f2, 2026-11-18" after ten
   landings had amended them. Stamps now record the first
   build and this verification against 6440d0a0.
5. INVENTORY.md, MJ-TESTS row: "200 tests passing at this
   head" corrected to the 673 the suite runs on this line.

After the fixes the validator reports the map clean: 97
nodes, 97 inventory rows, 154 wires, totals matching.

## The renderer

tools/relmap/, Python 3 standard library only:

- relmap.py parses NODES.md, WIRES.md, and INVENTORY.md and
  cross-checks them (unique ids, sequential wire ids,
  endpoints exist, inventory coverage both ways, stated
  totals recomputed). Findings are printed by name, never
  hidden; the parser was itself negative-controlled during
  the build (a lexicographic wire-id sort produced a false
  finding, which was caught and fixed before any result was
  trusted). It emits a JSON intermediate for the renderer.
- render.py draws the tree: one column per module family in
  data-flow order, grouped into zones (external, the paused
  Go and Rust lines, the live Mojo engine, support, planned,
  absent). Node color is the node's state (green LIVE,
  indigo LIVE-paused, amber PLANNED, red dashed ABSENT);
  wire color follows the map's own class convention. No
  emojis anywhere; shapes, colors, and text only.
- render.sh runs both steps. Outputs land in
  docs/relational-map/visual/: index.html (interactive:
  pan, zoom, node search, family isolate, click a node for
  its full record and wire list, opens on a readable slice
  with a Fit-all button), tree.svg (the full static tree,
  5356 by 904 units), and print.html (bare page for the PDF
  sheet). docs/MAP.md gains a "Visual version" section
  saying how to regenerate. Re-running after any map update
  redraws the picture with no hand edits; the packaged tool
  was proven standalone in a scratch tree (validation clean,
  same canvas).

## Visual proof

Rendered from the corrected map and inspected at three
sizes with headless Chromium screenshots (the local
playwright recipe): desktop 1440 by 900, tablet 768 by
1024, phone 390 by 844, plus the full static sheet and a
one-page PDF at full canvas size. First pass caught the
whole tree letterboxed into a thin band on every size;
the explorer now opens on a readable slice (about three
columns on a phone) with Fit all for the overview. Click
proof: the MJ-MODEL panel opens with its record and all 15
wires out; search proof: PL-BEAT12 centers with its outline
flash and record. No page errors. Node labels truncate
long names with an ellipsis by design; the full name is on
the box tooltip and in the click panel.

## Landing state

Prepared as a package mirroring the repo paths (tools/relmap/,
docs/relational-map/, docs/MAP.md, this filing, and
RELMAP-VISUAL-STATUS.md at the repo root), with an apply.sh
that copies it into a worktree. The rendered outputs were
also copied to ~/workspace/your_files/engine-relational-tree/
for David: engine-relational-tree.html (interactive),
engine-relational-tree.svg, engine-relational-tree.pdf,
engine-relational-tree.png.
