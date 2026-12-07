#!/usr/bin/env python3
"""relmap: parse and validate the engine relational map.

Reads the three map data files (NODES.md, WIRES.md, INVENTORY.md)
from docs/relational-map/ as plain text, cross-checks them against
each other, and emits a single JSON document the renderer consumes.

Validation performed (every failure is reported, never hidden):
  - node ids unique; wire ids unique and sequential W01..Wnn
  - every wire endpoint is a known node id
  - every node has an INVENTORY row (owns + source) and vice versa
  - node/wire totals recomputed from the rows and compared with
    the totals the files state about themselves
  - wire class counts (live / planned / absent) recomputed under
    the map's own convention: a wire with a PLANNED or ABSENT
    endpoint, or a PLANNED-marked relation, counts as that class
  - every INVENTORY source path stats on disk (cycle-3 Batch A,
    G196): a source citation that names no file or directory in
    the tree is a validation finding, so a LIVE row can no longer
    point at a file that does not exist

Usage:
  python3 relmap.py <map_dir> <out.json>
Exit code 0 means the map parsed; validation findings are listed
in the JSON under "validation" either way.
"""

import json
import os
import re
import sys

# ---------------------------------------------------------------------------
# Family grouping: the renderer's presentation table. Node and wire
# data come from the map files; this table only decides which
# column of the picture a node sits in.
# ---------------------------------------------------------------------------
FAMILY_ORDER = [
    "external",
    "go-platform",
    "rust-workspace",
    "entry",
    "config",
    "paths",
    "dispatch",
    "loader",
    "kv",
    "model",
    "attention",
    "ops",
    "kernels",
    "gpu",
    "generate",
    "sampler",
    "spec",
    "serve",
    "telemetry",
    "waves",
    "tuner",
    "tests",
    "support",
    "planned-platform",
    "absent",
]

FAMILY_LABEL = {
    "external": "External",
    "go-platform": "Go platform",
    "rust-workspace": "Rust workspace",
    "entry": "Entry points",
    "config": "Config",
    "paths": "Precision paths",
    "dispatch": "Dispatch",
    "loader": "Loader + tokenizer",
    "kv": "KV cache",
    "model": "Model forward",
    "attention": "Attention",
    "ops": "Ops",
    "kernels": "Kernels",
    "gpu": "GPU runtime",
    "generate": "Generate",
    "sampler": "Sampler",
    "spec": "Speculative",
    "serve": "Serve API",
    "telemetry": "Diag + telemetry",
    "waves": "Speed waves",
    "tuner": "Autotune harness",
    "tests": "Tests",
    "support": "Support records",
    "planned-platform": "Planned platform",
    "absent": "Absent",
}

ZONES = [
    ("External", ["external"]),
    ("Go platform (paused)", ["go-platform"]),
    ("Rust workspace (paused)", ["rust-workspace"]),
    (
        "Mojo engine (live line)",
        [
            "entry", "config", "paths", "dispatch", "loader", "kv",
            "model", "attention", "ops", "kernels", "gpu", "generate",
            "sampler", "spec", "serve", "telemetry", "waves", "tuner",
            "tests",
        ],
    ),
    ("Support", ["support"]),
    ("Planned", ["planned-platform"]),
    ("Absent", ["absent"]),
]

NODE_FAMILY = {
    # external
    "EXT-CLIENT": "external", "EXT-SERVER": "external",
    "EXT-MODELS": "external", "EXT-REG": "external",
    "EXT-LLAMA": "external", "EXT-ORIG": "external",
    "EXT-GOAGENT": "external", "UPSTREAM-NN-SAMPLING": "external",
    # entry
    "MJ-MAIN": "entry", "MJ-RUNNER": "entry",
    # config / paths / dispatch
    "MJ-CONFIG": "config",
    "PL-PATHS": "paths", "PL-CACHE-BF16": "paths",
    "PL-ATTN-UPSTREAM": "paths",
    "PL-H3": "dispatch",
    # loader + tokenizer
    "MJ-GGUF": "loader", "MJ-TOK": "loader",
    # kv
    "MJ-KV": "kv", "PL-PREFIX": "kv",
    # model
    "MJ-MODEL": "model", "PL-QWEN": "model",
    # attention / ops / kernels / gpu
    "MJ-ATTN": "attention",
    "MJ-OPS": "ops",
    "MJ-KERNELS": "kernels", "PL-IQ": "kernels", "PL-H4": "kernels",
    "MJ-GPU": "gpu", "PL-H2": "gpu",
    # generate / sampler / spec
    "MJ-GEN": "generate",
    "PL-SAMPLER": "sampler",
    "PL-SPEC": "spec",
    # serve
    "MJ-SERVE": "serve", "MJ-DASH": "serve", "MJ-FACT": "serve",
    "MJ-HIST": "serve", "PL-VISION": "serve", "PL-STREAM": "serve",
    # diag + telemetry
    "MJ-DIAG": "telemetry", "MJ-TELEM": "telemetry",
    # speed waves
    "PL-F1B": "waves", "PL-F2": "waves", "PL-W1": "waves",
    # tuner / tests
    "MJ-TUNER": "tuner",
    "MJ-TESTS": "tests",
    # support
    "SUP-BENCH": "support", "SUP-GOLDEN": "support",
    "SUP-DOCS": "support", "SUP-LICENSES": "support",
    # planned platform
    "PL-CORE": "planned-platform", "PL-TYPES": "planned-platform",
    "PL-SSM": "planned-platform", "PL-MOE": "planned-platform",
    "PL-TRAIN": "planned-platform", "PL-DISSECT": "planned-platform",
    "PL-KVT": "planned-platform", "PL-BACKENDS": "planned-platform",
    "PL-GOPHASE6": "planned-platform",
    # absent
    "AB-CI": "absent", "AB-FUZZ": "absent", "AB-DB": "absent",
    "AB-SHMEM": "absent",
}
for _i in range(1, 13):
    NODE_FAMILY["PL-BEAT%d" % _i] = "waves"


def family_of(node_id, section):
    if node_id in NODE_FAMILY:
        return NODE_FAMILY[node_id]
    if node_id.startswith("RS-"):
        return "rust-workspace"
    if node_id.startswith("GO-"):
        return "go-platform"
    if node_id.startswith("AB-"):
        return "absent"
    return "support"


def norm_state(raw):
    raw = raw.strip()
    if raw == "LIVE, paused":
        return "PAUSED"
    return raw.upper()


def split_row(line):
    """Split a markdown table row into trimmed cells."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_separator(cells):
    return all(re.fullmatch(r":?-{3,}:?", c or "---") for c in cells)


def parse_nodes(text):
    nodes = []
    section = ""
    problems = []
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.strip().startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) != 4 or cells[0] == "ID" or is_separator(cells):
            continue
        nid, name, kind, state = cells
        if not re.fullmatch(r"[A-Z][A-Z0-9-]*", nid):
            continue
        nodes.append(
            {
                "id": nid,
                "name": name,
                "kind": kind,
                "state": norm_state(state),
                "state_raw": state,
                "section": section,
            }
        )
    return nodes, problems


def parse_wires(text):
    wires = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) != 5 or not re.fullmatch(r"W\d+", cells[0]):
            continue
        wid, frm, to, kind, backlink = cells
        wires.append(
            {"id": wid, "from": frm, "to": to, "kind": kind,
             "backlink": backlink}
        )
    return wires


def parse_inventory(text):
    inv = {}
    problems = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = split_row(line)
        if len(cells) < 6 or cells[0] == "ID" or is_separator(cells[:6]):
            if cells and re.fullmatch(r"[A-Z][A-Z0-9-]*", cells[0]) \
                    and len(cells) != 6 and cells[0] != "ID":
                problems.append(
                    "inventory row %s has %d cells, expected 6"
                    % (cells[0], len(cells))
                )
            continue
        nid = cells[0]
        if not re.fullmatch(r"[A-Z][A-Z0-9-]*", nid):
            continue
        inv[nid] = {
            "name": cells[1],
            "kind": cells[2],
            "state": norm_state(cells[3]),
            "owns": cells[4],
            "source": cells[5],
        }
    return inv, problems


SOURCE_EXTS = (".md", ".toml", ".rs", ".mojo", ".go", ".py", ".sh",
               ".json", ".txt")


def source_paths(source, repo_root):
    """Yield the path citations in an INVENTORY source cell.

    The cell is a comma list; each item's first token is the path
    when the item leads with one. A token counts as a path when it
    ends in a source-file extension, or when it contains a slash
    and its first segment is a directory at the repo root. Prose
    tokens, section references, "n/a", and absolute paths outside
    the repo are not citations and are skipped.
    """
    out = []
    for part in source.split(","):
        tok = part.strip().split(" ")[0].rstrip(".") if part.strip() else ""
        if not tok or tok == "n/a" or tok.startswith("/") \
                or tok.startswith("http"):
            continue
        if tok.endswith(SOURCE_EXTS):
            out.append(tok)
        elif "/" in tok and os.path.isdir(
                os.path.join(repo_root, tok.split("/")[0])):
            out.append(tok)
    return out


def wire_class(wire, node_state):
    frm = node_state.get(wire["from"], "")
    to = node_state.get(wire["to"], "")
    if frm == "ABSENT" or to == "ABSENT":
        return "absent"
    if frm == "PLANNED" or to == "PLANNED" or "PLANNED" in wire["kind"]:
        return "planned"
    return "live"


def stated_totals(nodes_text, wires_text):
    """Pull the totals the files state about themselves, if present."""
    out = {}
    m = re.search(r"(\d+) nodes: (\d+) LIVE .*?(\d+) PLANNED, (\d+) ABSENT",
                  nodes_text, re.S)
    if m:
        out["nodes_stated"] = {
            "total": int(m.group(1)), "live_incl_paused": int(m.group(2)),
            "planned": int(m.group(3)), "absent": int(m.group(4)),
        }
    m = re.search(r"(\d+) wires: (\d+) live wires .*?(\d+) planned wires,"
                  r"\s*(\d+) absent wires", wires_text, re.S)
    if m:
        out["wires_stated"] = {
            "total": int(m.group(1)), "live": int(m.group(2)),
            "planned": int(m.group(3)), "absent": int(m.group(4)),
        }
    return out


def main():
    map_dir, out_path = sys.argv[1], sys.argv[2]
    with open(map_dir + "/NODES.md", encoding="utf-8") as f:
        nodes_text = f.read()
    with open(map_dir + "/WIRES.md", encoding="utf-8") as f:
        wires_text = f.read()
    with open(map_dir + "/INVENTORY.md", encoding="utf-8") as f:
        inv_text = f.read()

    nodes, _ = parse_nodes(nodes_text)
    wires = parse_wires(wires_text)
    inv, inv_problems = parse_inventory(inv_text)

    findings = list(inv_problems)

    ids = [n["id"] for n in nodes]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        findings.append("duplicate node ids: %s" % ", ".join(dup))
    node_state = {n["id"]: n["state"] for n in nodes}

    wids = [w["id"] for w in wires]
    if len(wids) != len(set(wids)):
        dup = sorted({i for i in wids if wids.count(i) > 1})
        findings.append("duplicate wire ids: %s" % ", ".join(dup))
    expect = ["W%02d" % i for i in range(1, len(wires) + 1)]
    if sorted(wids, key=lambda s: int(s[1:])) != expect:
        missing = sorted(set(expect) - set(wids))
        extra = sorted(set(wids) - set(expect))
        findings.append("wire ids not sequential: missing=%s extra=%s"
                        % (missing, extra))

    for w in wires:
        for end in ("from", "to"):
            if w[end] not in node_state:
                findings.append("wire %s endpoint %s=%s is not a node"
                                % (w["id"], end, w[end]))
        if w["kind"].strip() in ("LIVE", "PLANNED", "ABSENT", "PAUSED"):
            findings.append(
                "wire %s kind %r is a state word, not a relation kind"
                % (w["id"], w["kind"].strip()))
        w["class"] = wire_class(w, node_state)

    for n in nodes:
        if n["id"] not in inv:
            findings.append("node %s has no INVENTORY row" % n["id"])
        else:
            n["owns"] = inv[n["id"]]["owns"]
            n["source"] = inv[n["id"]]["source"]
            if inv[n["id"]]["state"] != n["state"]:
                findings.append(
                    "node %s state mismatch: NODES=%s INVENTORY=%s"
                    % (n["id"], n["state"], inv[n["id"]]["state"]))
        n["family"] = family_of(n["id"], n["section"])
    for nid in inv:
        if nid not in node_state:
            findings.append("INVENTORY row %s has no NODES row" % nid)

    repo_root = os.path.dirname(os.path.dirname(
        os.path.abspath(map_dir)))
    for nid in sorted(inv):
        for path in source_paths(inv[nid]["source"], repo_root):
            if not os.path.exists(os.path.join(repo_root, path)):
                findings.append(
                    "INVENTORY row %s source path %s does not exist"
                    % (nid, path))

    counts = {"total": len(nodes), "LIVE": 0, "PAUSED": 0,
              "PLANNED": 0, "ABSENT": 0}
    for n in nodes:
        counts[n["state"]] = counts.get(n["state"], 0) + 1
    wcounts = {"total": len(wires), "live": 0, "planned": 0, "absent": 0}
    for w in wires:
        wcounts[w["class"]] += 1

    stated = stated_totals(nodes_text, wires_text)
    if "nodes_stated" in stated:
        s = stated["nodes_stated"]
        mine = counts["LIVE"] + counts["PAUSED"]
        if s["total"] != counts["total"] or s["live_incl_paused"] != mine \
                or s["planned"] != counts["PLANNED"] \
                or s["absent"] != counts["ABSENT"]:
            findings.append(
                "NODES totals line disagrees with rows: stated %s, "
                "counted total=%d live+paused=%d planned=%d absent=%d"
                % (s, counts["total"], mine, counts["PLANNED"],
                   counts["ABSENT"]))
    if "wires_stated" in stated:
        s = stated["wires_stated"]
        if s != wcounts:
            findings.append(
                "WIRES totals line disagrees with rows: stated %s, "
                "counted %s" % (s, wcounts))

    # Present-tense count statements (cycle-3 fix G063): the
    # summary copies of the map's own numbers (MAP.md's newest
    # totals line and its Links wire count) and the present-tense
    # registry figures in INVENTORY.md and MAP.md must equal the
    # counted truth, so the numbers cannot drift silently again.
    # Dated landing records (a count scoped to its landing tree,
    # fix lane, or merge) are history and are not matched by the
    # present-tense patterns below.
    map_md_path = os.path.join(repo_root, "docs", "MAP.md")
    map_md_text = ""
    if os.path.exists(map_md_path):
        with open(map_md_path, encoding="utf-8") as f:
            map_md_text = f.read()
        m = re.search(r"(\d+) nodes and (\d+) wires", map_md_text)
        if m and (int(m.group(1)) != counts["total"]
                  or int(m.group(2)) != wcounts["total"]):
            findings.append(
                "MAP.md newest totals line states %s nodes and %s "
                "wires, counted %d nodes and %d wires"
                % (m.group(1), m.group(2), counts["total"],
                   wcounts["total"]))
        m = re.search(r"The full wire table \((\d+) wires", map_md_text)
        if m and int(m.group(1)) != wcounts["total"]:
            findings.append(
                "MAP.md Links summary states %s wires, counted %d"
                % (m.group(1), wcounts["total"]))
    settings_path = os.path.join(
        repo_root, "mojo-engine", "src", "config", "settings.mojo")
    if os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            registry_count = f.read().count("specs.append(")
        claim_patterns = [
            r"(\d+) knobs at the current tree",
            r"registry stays at (\d+) knobs",
            r"registry's (\d+) knobs",
            r"registry is (\d+) knobs",
        ]
        scope_markers = ("on the landed tree", "on the combined tree",
                         "on the merged tree", "on the fix lane",
                         "on its landing tree", "at that merge",
                         "at that landing")
        for label, text in (("INVENTORY.md", inv_text),
                            ("MAP.md", map_md_text)):
            for pat in claim_patterns:
                for m in re.finditer(pat, text):
                    window = text[m.end():m.end() + 60]
                    if any(s in window for s in scope_markers):
                        continue
                    if int(m.group(1)) != registry_count:
                        findings.append(
                            "%s present-tense registry claim %r states "
                            "%s knobs, registry counts %d"
                            % (label, m.group(0), m.group(1),
                               registry_count))
            for line in text.splitlines():
                if "registr" in line or "knob" in line:
                    for m in re.finditer(r"(\d+) at the current tree",
                                         line):
                        if int(m.group(1)) != registry_count:
                            findings.append(
                                "%s present-tense registry claim %r "
                                "states %s, registry counts %d"
                                % (label, m.group(0), m.group(1),
                                   registry_count))

    doc = {
        "nodes": nodes,
        "wires": wires,
        "counts": counts,
        "wire_counts": wcounts,
        "stated": stated,
        "family_order": FAMILY_ORDER,
        "family_label": FAMILY_LABEL,
        "zones": ZONES,
        "validation": findings,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print("nodes=%d wires=%d" % (len(nodes), len(wires)))
    print("node states: %s" % counts)
    print("wire classes: %s" % wcounts)
    if findings:
        print("VALIDATION FINDINGS (%d):" % len(findings))
        for f_ in findings:
            print("  - " + f_)
    else:
        print("VALIDATION: clean")


if __name__ == "__main__":
    main()
