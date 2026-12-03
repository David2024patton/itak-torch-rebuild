# RELMAP-VISUAL-STATUS

Task: verify the engine relational map and build the
data-driven visual tree renderer (David's order, 2026-12-03;
standing approval 2026-11-30 18:15 EST quoted in the brief).

State: LANDED. The package was applied to lane
lane/mod-relmap-visual, rebased onto the tuner-sweep head
50be30c6 (the remote moved past the original base 6440d0a0
while the landing ran; the sweep commit touched no map or
docs files, so the rebase was clean), rendered in-tree, and
pushed on mojo-max-engine in the parent's serial landing.
The landing commit is the commit that carries this file's
landed-state update.

Verified at landing:
- Map verified against the code: the 97 nodes / 154 wires
  claim is true (80 LIVE incl. 24 paused, 13 PLANNED,
  4 ABSENT; wires 136 live / 14 planned / 4 absent); every
  src/, tools/, crate, and Go package maps to a node.
- Five drift items found and fixed in the four map files
  (missing UPSTREAM-NN-SAMPLING inventory row; DIAGRAM.md
  missing 13 nodes and two reversed arrows; WIRES.md
  planned/absent section out of order; stale b5522f2
  provenance stamps; stale 200-test figure). The full
  drift record is in ~/workspace/relmap-visual-tool/FIXES.md
  (outside the tree) and summarized in the bench filing.
- Renderer in tools/relmap/ (relmap.py, render.py,
  render.sh, README.md), data-driven, stdlib Python only.
  Ran in-tree on the landed base: validator reports the
  corrected map clean (97 nodes / 154 wires) and
  docs/relational-map/visual/ is generated from the data
  (index.html, tree.svg, print.html) with zero hand edits.
- Full host suite on the landed tree under `pixi run`:
  run_tests: PASS, exit 0; 673 run / 673 passed / 0 failed,
  identical to the base count. (Three earlier suite attempts
  were killed by the environment, not the tree: an OOM kill
  under five-lane contention, a service restart, and a
  runtime restart at 287/673 all-green; the completed run
  was made on the rebased tree after a reboot emptied the
  box.)
- Rendered outputs were visually inspected at desktop
  1440x900, tablet 768x1024, phone 390x844, plus the full
  static sheet and a one-page PDF; click and search
  interactions proven; no page errors. Copies for David in
  ~/workspace/your_files/engine-relational-tree/.
