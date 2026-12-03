#!/usr/bin/env bash
# Regenerate the engine relational tree visuals from the map data.
#
# Run from anywhere inside the repo. Reads docs/relational-map/
# (NODES.md, WIRES.md, INVENTORY.md), validates them against each
# other, and redraws the pictures into docs/relational-map/visual/.
# No hand edits: if the map data changes, re-run this and the
# picture matches the new data.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 tools/relmap/relmap.py docs/relational-map tools/relmap/tree-data.json
python3 tools/relmap/render.py tools/relmap/tree-data.json docs/relational-map/visual
echo "Visuals regenerated in docs/relational-map/visual/ (index.html, tree.svg, print.html)"
