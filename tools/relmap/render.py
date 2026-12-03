#!/usr/bin/env python3
"""render: draw the relational map as a visual tree.

Consumes data.json (from relmap.py) and emits, into the output
directory:
  tree.svg   - the full static tree (vector, for the PDF sheet)
  index.html - the interactive explorer (pan, zoom, search,
               family isolate, click a node for its record)
  print.html - a bare page wrapping the same SVG, for PDF export

Layout: one column per family, families in data-flow order and
grouped into zones (external, the paused Go and Rust lines, the
live Mojo engine, support, planned, absent). Nodes stack inside
their family column sorted by id, so the picture is deterministic
and re-running after any map update redraws it with no hand edits.
Node color is the node's state: green LIVE, indigo LIVE-paused,
amber PLANNED, red ABSENT. Wire color is the wire class from the
map's own convention: gray live, amber dashed planned, red
dashed absent. No emojis anywhere; shapes, colors and text only.
"""

import json
import os
import sys

BOX_W = 184
BOX_H = 42
ROW_PITCH = 50
COL_PITCH = 214
LEFT = 18
TOP_TITLE = 64
TOP_ZONE = 30
TOP_FAM = 24
HEADER = TOP_TITLE + TOP_ZONE + TOP_FAM + 10
BOTTOM = 26

STATE_STYLE = {
    "LIVE": ("#dcfce7", "#15803d", "#14532d", ""),
    "PAUSED": ("#e0e7ff", "#4f46e5", "#312e81", ""),
    "PLANNED": ("#fef3c7", "#d97706", "#78350f", ""),
    "ABSENT": ("#fee2e2", "#dc2626", "#7f1d1d", ' stroke-dasharray="5 3"'),
}
STATE_LABEL = {"LIVE": "LIVE", "PAUSED": "LIVE, paused",
               "PLANNED": "PLANNED", "ABSENT": "ABSENT"}
WIRE_STYLE = {
    "live": ("#64748b", ""),
    "planned": ("#d97706", ' stroke-dasharray="6 4"'),
    "absent": ("#dc2626", ' stroke-dasharray="6 4"'),
}
ZONE_FILL = ["#f8fafc", "#f1f5f9"]


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def trunc(s, n):
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def layout(data):
    """Assign every node an (x, y) box position; return geometry."""
    fams = [f for f in data["family_order"]
            if any(n["family"] == f for n in data["nodes"])]
    col_x = {}
    x = LEFT
    for f in fams:
        col_x[f] = x
        x += COL_PITCH
    width = x - COL_PITCH + BOX_W + LEFT
    by_fam = {}
    for n in data["nodes"]:
        by_fam.setdefault(n["family"], []).append(n)
    pos = {}
    max_rows = 0
    for f, ns in by_fam.items():
        ns.sort(key=lambda n: n["id"])
        max_rows = max(max_rows, len(ns))
        for i, n in enumerate(ns):
            pos[n["id"]] = (col_x[f], HEADER + i * ROW_PITCH)
    height = HEADER + max_rows * ROW_PITCH + BOTTOM
    return fams, col_x, pos, width, height


def edge_path(a, b):
    """Cubic path between two node boxes (centers on the sides)."""
    ax, ay = a
    bx, by = b
    acy, bcy = ay + BOX_H / 2, by + BOX_H / 2
    if bx > ax:  # forward: right side to left side
        x1, x2 = ax + BOX_W, bx
        c = max(30, (x2 - x1) / 2)
        return "M %d %d C %d %d, %d %d, %d %d" % (
            x1, acy, x1 + c, acy, x2 - c, bcy, x2, bcy)
    if bx < ax:  # backward: left side to right side
        x1, x2 = ax, bx + BOX_W
        c = max(30, (x1 - x2) / 2)
        return "M %d %d C %d %d, %d %d, %d %d" % (
            x1, acy, x1 - c, acy, x2 + c, bcy, x2, bcy)
    # same column: bow out to the right
    x1 = ax + BOX_W
    bow = 44
    return "M %d %d C %d %d, %d %d, %d %d" % (
        x1, acy, x1 + bow, acy, x1 + bow, bcy, x1, bcy)


def build_svg(data, interactive=False):
    fams, col_x, pos, width, height = layout(data)
    node_by_id = {n["id"]: n for n in data["nodes"]}
    c = data["counts"]
    wc = data["wire_counts"]
    parts = []
    parts.append(
        '<svg id="tree" xmlns="http://www.w3.org/2000/svg" '
        'viewBox="0 0 %d %d" width="%d" height="%d" '
        'font-family="Segoe UI, Roboto, Helvetica, Arial, sans-serif">'
        % (width, height, width, height))
    # defs: arrow markers per wire class
    parts.append("<defs>")
    for cls, (color, _dash) in WIRE_STYLE.items():
        parts.append(
            '<marker id="arr-%s" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="%s"/></marker>'
            % (cls, color))
    parts.append("</defs>")
    parts.append('<rect x="0" y="0" width="%d" height="%d" fill="#ffffff"/>'
                 % (width, height))
    # title block
    parts.append(
        '<text x="%d" y="30" font-size="21" font-weight="700" '
        'fill="#0f172a">iTaK Torch Rebuild - engine relational tree</text>'
        % LEFT)
    parts.append(
        '<text x="%d" y="52" font-size="12.5" fill="#475569">'
        '%d nodes (%d live, %d live-paused, %d planned, %d absent) - '
        '%d wires (%d live, %d planned, %d absent) - generated from '
        'docs/relational-map/ at mojo-max-engine head 6440d0a0 - '
        'regenerate with tools/relmap/render.sh</text>'
        % (LEFT, c["total"], c["LIVE"], c["PAUSED"], c["PLANNED"],
           c["ABSENT"], wc["total"], wc["live"], wc["planned"],
           wc["absent"]))
    # zone bands + labels
    fam_zone = {}
    for zi, (zlabel, zfams) in enumerate(data["zones"]):
        present = [f for f in zfams if f in col_x]
        for f in present:
            fam_zone[f] = zlabel
        if not present:
            continue
        x0 = col_x[present[0]] - 8
        x1 = col_x[present[-1]] + BOX_W + 8
        parts.append(
            '<rect x="%d" y="%d" width="%d" height="%d" fill="%s"/>'
            % (x0, TOP_TITLE, x1 - x0, height - TOP_TITLE - 6,
               ZONE_FILL[zi % 2]))
        parts.append(
            '<text x="%d" y="%d" font-size="13.5" font-weight="700" '
            'fill="#334155">%s</text>'
            % (x0 + 4, TOP_TITLE + 20, esc(zlabel)))
    # family labels
    for f in fams:
        parts.append(
            '<text x="%d" y="%d" font-size="11.5" font-weight="600" '
            'fill="#64748b">%s</text>'
            % (col_x[f] + 2, TOP_TITLE + TOP_ZONE + 17,
               esc(data["family_label"][f])))
    # wires
    parts.append('<g id="wires">')
    for w in data["wires"]:
        if w["from"] not in pos or w["to"] not in pos:
            continue
        color, dash = WIRE_STYLE[w["class"]]
        d = edge_path(pos[w["from"]], pos[w["to"]])
        parts.append(
            '<path class="wire" data-id="%s" data-from="%s" data-to="%s" '
            'd="%s" fill="none" stroke="%s" stroke-width="1.1" '
            'opacity="0.5"%s marker-end="url(#arr-%s)">'
            '<title>%s: %s -&gt; %s (%s)</title></path>'
            % (w["id"], w["from"], w["to"], d, color, dash, w["class"],
               w["id"], w["from"], w["to"], esc(w["kind"])))
    parts.append("</g>")
    # nodes
    parts.append('<g id="nodes">')
    for n in data["nodes"]:
        x, y = pos[n["id"]]
        fill, stroke, tcol, dash = STATE_STYLE[n["state"]]
        parts.append(
            '<g class="node" data-id="%s" data-family="%s" '
            'transform="translate(%d,%d)">'
            '<rect width="%d" height="%d" rx="6" fill="%s" stroke="%s" '
            'stroke-width="1.4"%s/>'
            '<text x="8" y="17" font-size="11.5" font-weight="700" '
            'fill="%s">%s</text>'
            '<text x="%d" y="17" font-size="7.5" font-weight="700" '
            'fill="%s" text-anchor="end">%s</text>'
            '<text x="8" y="33" font-size="9.5" fill="%s">%s</text>'
            '<title>%s - %s (%s)</title></g>'
            % (n["id"], n["family"], x, y, BOX_W, BOX_H, fill, stroke,
               dash, tcol, esc(n["id"]), BOX_W - 8, tcol,
               STATE_LABEL[n["state"]], tcol,
               esc(trunc(n["name"], 33)), n["id"], esc(n["name"]),
               STATE_LABEL[n["state"]]))
    parts.append("</g>")
    parts.append('<g id="flash"></g>')
    # legend
    lx = LEFT
    ly = height - 8
    for state in ("LIVE", "PAUSED", "PLANNED", "ABSENT"):
        fill, stroke, tcol, dash = STATE_STYLE[state]
        parts.append(
            '<rect x="%d" y="%d" width="14" height="9" fill="%s" '
            'stroke="%s"%s/><text x="%d" y="%d" font-size="10" '
            'fill="#334155">%s</text>'
            % (lx, ly - 9, fill, stroke, dash, lx + 19, ly,
               STATE_LABEL[state]))
        lx += 19 + len(STATE_LABEL[state]) * 6 + 26
    parts.append("</svg>")
    return "".join(parts), width, height


INTERACTIVE_JS = """
const DATA = __DATA__;
const byId = {}; DATA.nodes.forEach(n => byId[n.id] = n);
const svg = document.getElementById('tree');
const NS = 'http://www.w3.org/2000/svg';
const full = {x:0, y:0, w:__W__, h:__H__};
function initialView(){
  const iw = window.innerWidth || __W__;
  const w = iw <= 480 ? 620 : (iw <= 900 ? 1100 : 1750);
  const r = svg.getBoundingClientRect();
  const h = Math.min(full.h, w * (r.height / Math.max(1, r.width)));
  return {x:0, y:0, w:w, h:h};
}
let vb = initialView();
function apply(){ svg.setAttribute('viewBox', `${vb.x} ${vb.y} ${vb.w} ${vb.h}`); }
function zoom(f, cx, cy){
  const nw = Math.min(full.w, Math.max(120, vb.w * f));
  const s = nw / vb.w; vb.w = nw; vb.h *= s;
  if (cx !== undefined){ vb.x = cx - (cx - vb.x) * s; vb.y = cy - (cy - vb.y) * s; }
  apply();
}
function toSvg(evt){
  const r = svg.getBoundingClientRect();
  return { x: vb.x + (evt.clientX - r.left) / r.width * vb.w,
           y: vb.y + (evt.clientY - r.top) / r.height * vb.h };
}
let drag = null;
svg.addEventListener('pointerdown', e => { drag = {...toSvg(e), vx: vb.x, vy: vb.y}; svg.setPointerCapture(e.pointerId); });
svg.addEventListener('pointermove', e => {
  if (!drag) return; const p = toSvg(e);
  vb.x = drag.vx - (p.x - drag.x); vb.y = drag.vy - (p.y - drag.y); apply();
});
svg.addEventListener('pointerup', () => drag = null);
svg.addEventListener('wheel', e => { e.preventDefault(); const p = toSvg(e); zoom(e.deltaY > 0 ? 1.15 : 0.87, p.x, p.y); }, {passive:false});
document.getElementById('zin').onclick = () => zoom(0.75, vb.x + vb.w/2, vb.y + vb.h/2);
document.getElementById('zout').onclick = () => zoom(1.33, vb.x + vb.w/2, vb.y + vb.h/2);
document.getElementById('zreset').onclick = () => { vb = initialView(); apply(); };
document.getElementById('zfit').onclick = () => { vb = {...full}; apply(); };
const flash = document.getElementById('flash');
function centerNode(id){
  const g = svg.querySelector(`.node[data-id="${id}"]`);
  if (!g) return;
  const t = g.getAttribute('transform').match(/translate\\(([\\d.]+),([\\d.]+)\\)/);
  const nx = +t[1], ny = +t[2];
  vb.w = Math.min(full.w, 1500); vb.h = vb.w * full.h / full.w;
  vb.x = nx - vb.w/2 + 92; vb.y = ny - vb.h/2 + 21; apply();
  const r = document.createElementNS(NS, 'rect');
  r.setAttribute('x', nx - 5); r.setAttribute('y', ny - 5);
  r.setAttribute('width', 194); r.setAttribute('height', 52);
  r.setAttribute('rx', 9); r.setAttribute('fill', 'none');
  r.setAttribute('stroke', '#b45309'); r.setAttribute('stroke-width', '3');
  flash.appendChild(r); setTimeout(() => r.remove(), 2600);
}
const search = document.getElementById('search');
const dl = document.getElementById('nodes-list');
DATA.nodes.forEach(n => { const o = document.createElement('option'); o.value = n.id; o.label = n.id + ' - ' + n.name; dl.appendChild(o); });
search.addEventListener('change', () => { if (byId[search.value]) { centerNode(search.value); showNode(search.value); } });
const famSel = document.getElementById('fam');
famSel.addEventListener('change', () => {
  const f = famSel.value;
  svg.querySelectorAll('.node').forEach(g => { g.style.opacity = (!f || g.dataset.family === f) ? 1 : 0.07; });
  svg.querySelectorAll('.wire').forEach(p => {
    const a = byId[p.dataset.from], b = byId[p.dataset.to];
    p.style.opacity = (!f || (a && a.family === f) || (b && b.family === f)) ? 0.5 : 0.03;
  });
});
const panel = document.getElementById('panel');
function wireList(title, wires){
  if (!wires.length) return '';
  return '<h4>' + title + '</h4>' + wires.map(w =>
    `<div class="wrow" data-other="${w.other}"><b>${w.id}</b> ${w.dir} <button data-goto="${w.other}">${w.other}</button><br><span>${w.kind}</span></div>`).join('');
}
function showNode(id){
  const n = byId[id]; if (!n) return;
  const out = DATA.wires.filter(w => w.from === id).map(w => ({id: w.id, dir: 'to', other: w.to, kind: w.kind}));
  const inc = DATA.wires.filter(w => w.to === id).map(w => ({id: w.id, dir: 'from', other: w.from, kind: w.kind}));
  panel.innerHTML = `<h3>${n.id}</h3><div class="sub">${n.name}</div>` +
    `<div class="kv"><b>State:</b> ${n.state} &nbsp; <b>Kind:</b> ${n.kind} &nbsp; <b>Family:</b> ${n.family}</div>` +
    `<h4>Owns</h4><p>${n.owns || ''}</p><h4>Source</h4><p class="src">${n.source || ''}</p>` +
    wireList('Wires out (' + out.length + ')', out) + wireList('Wires in (' + inc.length + ')', inc);
  panel.querySelectorAll('[data-goto]').forEach(b => b.onclick = () => { centerNode(b.dataset.goto); showNode(b.dataset.goto); });
  panel.classList.add('open');
}
svg.querySelectorAll('.node').forEach(g => {
  g.addEventListener('click', () => showNode(g.dataset.id));
  g.addEventListener('mouseenter', () => {
    const id = g.dataset.id;
    svg.querySelectorAll('.wire').forEach(p => {
      const on = p.dataset.from === id || p.dataset.to === id;
      p.style.opacity = on ? 1 : 0.05; p.style.strokeWidth = on ? 2.4 : 1.1;
    });
  });
  g.addEventListener('mouseleave', () => {
    svg.querySelectorAll('.wire').forEach(p => { p.style.opacity = 0.5; p.style.strokeWidth = 1.1; });
    famSel.dispatchEvent(new Event('change'));
  });
});
apply();
"""


def build_html(data, svg, width, height):
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    js = INTERACTIVE_JS.replace("__DATA__", payload) \
        .replace("__W__", str(width)).replace("__H__", str(height))
    fam_options = "".join(
        '<option value="%s">%s</option>' % (f, data["family_label"][f])
        for f in data["family_order"])
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Engine relational tree - iTaK Torch Rebuild</title>
<style>
  body { margin:0; font-family: Segoe UI, Roboto, Helvetica, Arial, sans-serif; color:#0f172a; }
  header { padding:10px 14px; border-bottom:1px solid #cbd5e1; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  header h1 { font-size:17px; margin:0 10px 0 0; }
  header .hint { color:#64748b; font-size:12px; }
  input, select, button { font-size:13px; padding:5px 8px; border:1px solid #94a3b8; border-radius:6px; background:#fff; }
  button { cursor:pointer; }
  #stage { position:relative; overflow:hidden; }
  svg { display:block; width:100%; height:calc(100vh - 58px); cursor:grab; touch-action:none; }
  svg:active { cursor:grabbing; }
  .node { cursor:pointer; }
  #panel { position:fixed; top:58px; right:0; width:min(430px, 94vw); max-height:calc(100vh - 58px);
           overflow:auto; background:#fff; border-left:2px solid #94a3b8; padding:12px 16px;
           box-shadow:-6px 0 18px rgba(15,23,42,.15); display:none; z-index:5; }
  #panel.open { display:block; }
  #panel h3 { margin:2px 0; font-size:16px; }
  #panel .sub { color:#475569; margin-bottom:8px; }
  #panel h4 { margin:12px 0 4px; font-size:13px; }
  #panel p { margin:0; font-size:12.5px; line-height:1.45; }
  #panel .src { font-family:Consolas, monospace; font-size:11.5px; word-break:break-word; }
  #panel .kv { font-size:12.5px; }
  .wrow { font-size:12px; margin:6px 0; } .wrow span { color:#475569; }
  .wrow button { border:none; color:#1d4ed8; padding:0; font-size:12px; text-decoration:underline; }
</style></head><body>
<header>
  <h1>Engine relational tree</h1>
  <input id="search" list="nodes-list" placeholder="Search node id or name" size="26">
  <datalist id="nodes-list"></datalist>
  <select id="fam"><option value="">All families</option>__FAMOPTIONS__</select>
  <button id="zin">Zoom in</button><button id="zout">Zoom out</button><button id="zreset">Reset view</button><button id="zfit">Fit all</button>
  <span class="hint">Drag to pan, scroll to zoom, click a box for its record. Green live, indigo live-paused, amber planned, red absent.</span>
</header>
<div id="stage">__SVG__</div>
<aside id="panel"></aside>
<script>__JS__</script>
</body></html>""".replace("__FAMOPTIONS__", fam_options) \
        .replace("__SVG__", svg).replace("__JS__", js)


def build_print_html(svg):
    return """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Engine relational tree (static)</title>
<style>body{margin:0} svg{display:block}</style></head>
<body>%s</body></html>""" % svg


def main():
    data_path, out_dir = sys.argv[1], sys.argv[2]
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    if data["validation"]:
        print("WARNING: rendering a map with validation findings:")
        for f_ in data["validation"]:
            print("  - " + f_)
    state_kind = [f_ for f_ in data["validation"]
                  if "is a state word, not a relation kind" in f_]
    if state_kind:
        print("REFUSING to render: %s" % "; ".join(state_kind))
        sys.exit(1)
    os.makedirs(out_dir, exist_ok=True)
    svg, width, height = build_svg(data)
    with open(os.path.join(out_dir, "tree.svg"), "w", encoding="utf-8") as f:
        f.write(svg)
    with open(os.path.join(out_dir, "index.html"), "w",
              encoding="utf-8") as f:
        f.write(build_html(data, svg, width, height))
    with open(os.path.join(out_dir, "print.html"), "w",
              encoding="utf-8") as f:
        f.write(build_print_html(svg))
    print("canvas %dx%d; wrote tree.svg, index.html, print.html to %s"
          % (width, height, out_dir))


if __name__ == "__main__":
    main()
