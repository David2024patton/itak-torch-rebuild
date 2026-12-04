#!/usr/bin/env python3
"""extract_tables.py - build the grid IQ codebook data files.

The grid IQ GGUF types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S, IQ1_S, IQ1_M) decode through codebook grid tables,
and IQ4_XS decodes through the 16-level kvalues_iq4nl
scalar codebook (the same table IQ4_NL selects from).
Those tables are format data, not code: this script reads
them out of the ggml source text held in David's txt
archive (ggml/src/ggml-common.h, the GGML_TABLE blocks) and
writes one raw binary file per table, bytes exactly as the
C array lies in memory on a little-endian machine (the
dequantizers index the packed words byte-wise, so memory
layout IS the format). A manifest.tsv records, per table:
file name, entry type, entry count, byte size, sha256, and
the source table name. The engine's table loader
(tables.mojo) validates every file against the manifest
and the format's fixed sizes before any decode runs.
Signed tables (int8_t) extract with their sign: the
tokenizer accepts a leading minus, which the unsigned
tables' bodies never contain.

Provenance: ggml (the llama.cpp project's ggml library),
file src/ggml-common.h in the txt archive copy at
~/workspace/txt-archive/ggml-txt. Re-run this script
against a newer archive copy to refresh the tables; the
outputs are committed data files, this script is the
record of how they were made.

Usage: python3 extract_tables.py [ggml-common.h.txt path]
Output: tables/*.bin and tables/manifest.tsv next to this
script.
"""

import hashlib
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "tables")
DEFAULT_SOURCE = os.path.expanduser(
    "~/workspace/txt-archive/ggml-txt/src/ggml-common.h.txt"
)

# name -> (C element type, entry count, output file)
TABLES = {
    "kmask_iq2xs": ("uint8_t", 8, "kmask_iq2xs.bin"),
    "ksigns_iq2xs": ("uint8_t", 128, "ksigns_iq2xs.bin"),
    "iq2xxs_grid": ("uint64_t", 256, "iq2xxs_grid.bin"),
    "iq2xs_grid": ("uint64_t", 512, "iq2xs_grid.bin"),
    "iq2s_grid": ("uint64_t", 1024, "iq2s_grid.bin"),
    "iq3xxs_grid": ("uint32_t", 256, "iq3xxs_grid.bin"),
    "iq3s_grid": ("uint32_t", 512, "iq3s_grid.bin"),
    "iq1s_grid": ("uint64_t", 2048, "iq1s_grid.bin"),
    "kvalues_iq4nl": ("int8_t", 16, "kvalues_iq4nl.bin"),
}

FMT = {
    "uint8_t": ("B", 1),
    "int8_t": ("b", 1),
    "uint32_t": ("I", 4),
    "uint64_t": ("Q", 8),
}


def extract_table(text, elem_type, name):
    """The literal list inside one GGML_TABLE block."""
    pat = re.compile(
        r"GGML_TABLE_BEGIN\(" + elem_type + r",\s*" + name + r",[^)]*\)"
        r"(.*?)GGML_TABLE_END\(\)",
        re.S,
    )
    m = pat.search(text)
    if not m:
        raise SystemExit("table not found in source: " + name)
    body = m.group(1)
    values = []
    for tok in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", body):
        values.append(int(tok, 0))
    return values


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOURCE
    with open(source, "r", encoding="utf-8") as f:
        text = f.read()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for name, (elem_type, count, fname) in TABLES.items():
        values = extract_table(text, elem_type, name)
        if len(values) != count:
            raise SystemExit(
                "%s: expected %d entries, found %d" % (name, count, len(values))
            )
        code, _size = FMT[elem_type]
        blob = struct.pack("<%d%s" % (count, code), *values)
        path = os.path.join(OUT_DIR, fname)
        with open(path, "wb") as f:
            f.write(blob)
        digest = hashlib.sha256(blob).hexdigest()
        rows.append((name, fname, elem_type, count, len(blob), digest))
        print("%s: %d entries, %d bytes, sha256 %s" % (name, count, len(blob), digest))
    with open(os.path.join(OUT_DIR, "manifest.tsv"), "w", encoding="utf-8") as f:
        f.write("# grid IQ codebook tables: one row per table file.\n")
        f.write("# source: ggml src/ggml-common.h (txt archive copy),\n")
        f.write("# extracted by src/kernels/iq/extract_tables.py.\n")
        f.write("# name\tfile\telem\tentries\tbytes\tsha256\n")
        f.write("format_version\t1\n")
        for name, fname, elem_type, count, nbytes, digest in rows:
            f.write(
                "%s\t%s\t%s\t%d\t%d\t%s\n"
                % (name, fname, elem_type, count, nbytes, digest)
            )
    total = sum(r[4] for r in rows)
    print("total table bytes: %d" % total)


if __name__ == "__main__":
    main()
