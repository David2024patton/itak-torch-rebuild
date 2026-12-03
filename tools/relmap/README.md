# tools/relmap: the relational tree renderer

Draws the visual relational tree of this repo from the map data
in docs/relational-map/ (NODES.md, WIRES.md, INVENTORY.md). The
picture is generated, never hand-drawn: after any landing that
changes the map, re-run the renderer and the picture matches the
new data. This replaces the hand-kept Mermaid pictures in
DIAGRAM.md, which had silently fallen behind the tables (at the
2026-12-03 verification they were missing 13 nodes).

## Regenerate

```bash
bash tools/relmap/render.sh
```

Outputs land in docs/relational-map/visual/:

- index.html: the interactive explorer. Pan by dragging, zoom
  with the scroll wheel or the buttons, search for a node by id
  or name, isolate one family, and click any box to read its
  full record (what it owns, its source files, and every wire
  in and out). Opens on a readable slice; "Fit all" shows the
  whole tree at once.
- tree.svg: the full static tree as vector art, for the PDF
  sheet and for embedding in documents.
- print.html: the same tree on a bare page, for printing or
  PDF export at full size.

## How it works

- relmap.py parses the three map tables and cross-checks them:
  unique ids, sequential wire ids, every wire endpoint is a
  node, every node has an inventory row, and the totals the
  files state about themselves are recomputed from the rows.
  Any disagreement is printed as a validation finding, never
  hidden. It emits tools/relmap/tree-data.json (a generated
  intermediate; safe to delete, render.sh rebuilds it).
- render.py lays the tree out deterministically: one column
  per module family in data-flow order, grouped into zones
  (external, the paused Go and Rust lines, the live Mojo
  engine, support, planned, absent). Node color is the node's
  state: green LIVE, indigo LIVE-paused, amber PLANNED, red
  dashed ABSENT. Wire color follows the map's own convention:
  gray live, amber dashed planned, red dashed absent. The
  family a node sits in is the renderer's presentation table
  at the top of relmap.py; the nodes and wires themselves
  come only from the map files.

Python 3 standard library only. No dependencies, no network.
