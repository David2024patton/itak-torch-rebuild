#!/usr/bin/env python3
"""gen_fp8_golden.py - independent regeneration of the FP8
cache route's Tier 2 golden record
(tests/golden/cache_fp8_record.txt).

This generator is the record's independent half, written
for critic cycle 1 (L41/M34): the record was originally
produced by driving the product codec itself
(tests/probes/probe_fp8_golden.mojo over kv/cache_fp8),
so an encoder defect would have been baked into the
record the gate checks against. Here every expected
fact is computed WITHOUT the Mojo codec:

  - The E4M3 grid is transcribed in value space from the
    OCP FP8 specification exactly as ggml's conversion
    table defines it (ggml's fp8 e4m3 table: sign, 4-bit
    exponent with bias 7, 3-bit mantissa; exponent 0 =
    subnormals with step 2^-9; exponent 15 with mantissa
    7 = NaN; largest finite 448). All grid values are
    exact fractions.Fraction values.
  - Encoding a ratio picks the nearest grid value in
    value space with round-to-nearest-even on the code
    (ties go to the even code), saturating at 448: the
    documented contract of the route, computed with
    exact rational arithmetic rather than the codec's
    bit-field shifts.
  - The per-head block scale (max finite magnitude / 448)
    and the widening multiply are F32 operations; they
    are performed in float32 (struct round-trip) so the
    arithmetic rounding matches the host path exactly.
  - The stream, the layer pattern, and the visible
    ranges are the record's own filed description:
    pattern [global, windowed(4)], kv_heads 2, head_dim
    128, the LCG stream below, appends 0..5, checkpoint,
    appends 6..7, rewind to 7, append 7, release. A
    windowed layer's visible range is its last `window`
    appended positions; a global layer's is all of them.

Output: the record text on stdout, same format v1.
Run with --check to diff against the committed record
and exit nonzero on any difference.

Regenerate after any codec semantics change:
  python3 tests/gen_fp8_golden.py > tests/golden/cache_fp8_record.txt
then copy the frozen facts into
test_fp8_golden_record_holds in tests/test_kv_cache_fp8.mojo
in the same pass, or not at all.
"""

import struct
import sys
from fractions import Fraction

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1

KV_HEADS = 2
HEAD_DIM = 128
ROW = KV_HEADS * HEAD_DIM
WINDOW = 4
K_SALT = 0x2545F491
V_SALT = 0x9E3779B9


def f32(x: float) -> float:
    """Round a Python float to the nearest float32 value."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


# -- the E4M3 grid, transcribed in value space ---------------------------
#
# code (low 7 bits) -> exact magnitude as a Fraction.
# e = exponent field (0..15), m = mantissa field (0..7):
#   e == 0:  value m * 2^-9            (subnormals; m == 0 is zero)
#   e >= 1:  value (1 + m/8) * 2^(e-7)
# e == 15 and m == 7 is the NaN code and is excluded from
# the finite grid. Largest finite value: (1 + 6/8) * 2^8 = 448.

GRID = {}
for e in range(16):
    for m in range(8):
        if e == 15 and m == 7:
            continue
        if e == 0:
            GRID[e * 8 + m] = Fraction(m, 512)
        else:
            GRID[e * 8 + m] = Fraction(8 + m, 8) * Fraction(2) ** (e - 7)
GRID_MAX = GRID[15 * 8 + 6]  # 448


def encode_ratio(y: float) -> int:
    """The E4M3 code for a scaled value y = x / scale:
    nearest grid value, ties to the even code, saturating
    at the max code; NaN keeps its sign on the NaN code.
    Returns the full byte (sign in bit 7)."""
    if y != y:  # NaN
        sign = 0x80 if struct.pack("<f", y)[3] & 0x80 else 0
        return 0x7F | sign
    sign = 0x80 if f32_bits(y) >> 31 else 0
    mag = Fraction(abs(y))
    if mag >= GRID_MAX:
        return (15 * 8 + 6) | sign
    # Nearest grid code; the grid is monotonic in the code.
    codes = sorted(GRID)
    best = codes[0]
    for c in codes[1:]:
        d = abs(GRID[c] - mag)
        db = abs(GRID[best] - mag)
        if d < db or (d == db and c % 2 == 0):
            best = c
    return best | sign


def decode_grid(code: int) -> Fraction:
    """The exact grid value a code stands for (no scale)."""
    sign = -1 if code & 0x80 else 1
    return sign * GRID[code & 0x7F]


# -- the filed stream ------------------------------------------------------


def gen(salt: int, p: int, i: int) -> float:
    s = (salt + p * 4096 + i) & 0xFFFFFFFF
    s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
    s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
    q = ((s >> 9) % 2001) - 1000
    return f32(q / 64.0)


def row(salt: int, p: int) -> list:
    return [gen(salt, p, i) for i in range(ROW)]


def narrow_widen(r: list) -> list:
    """One row through the route's documented storage
    contract: per head block, scale = max finite magnitude
    / 448 in f32 (0 for an all-zero block); each element
    narrows to its E4M3 code under the scale and widens
    back as grid value x scale in f32."""
    out = []
    for h in range(KV_HEADS):
        block = r[h * HEAD_DIM:(h + 1) * HEAD_DIM]
        max_abs = 0.0
        for x in block:
            if x == x and abs(x) != float("inf"):
                max_abs = max(max_abs, abs(x))
        if max_abs == 0.0:
            scale = 0.0
        else:
            scale = f32(max_abs / 448.0)
            if scale == 0.0:
                scale = max_abs
        for x in block:
            if x != x:
                code = encode_ratio(x)
                out.append(f32(float(decode_grid(code))))
            elif scale == 0.0:
                out.append(x if x == 0 else f32(float(GRID_MAX)))
            else:
                code = encode_ratio(f32(x / scale))
                out.append(f32(float(decode_grid(code)) * scale))
    return out


def fnv(rows: list) -> int:
    h = FNV_OFFSET
    for r in rows:
        for x in r:
            b = f32_bits(x)
            for k in range(4):
                h = ((h ^ ((b >> (8 * k)) & 0xFF)) * FNV_PRIME) & MASK64
    return h


def main() -> int:
    # Final cache state after the filed stream: positions
    # 0..7 appended on both layers (position 7 written,
    # rewound, and written again with identical values).
    positions = list(range(8))
    k_rows = {p: narrow_widen(row(K_SALT, p)) for p in positions}
    v_rows = {p: narrow_widen(row(V_SALT, p)) for p in positions}
    facts = {}
    for layer, first in ((0, 0), (1, 8 - WINDOW)):
        vis = [p for p in positions if p >= first]
        facts[f"layer {layer} key_hash"] = fnv([k_rows[p] for p in vis])
        facts[f"layer {layer} value_hash"] = fnv([v_rows[p] for p in vis])
    k0 = [f"{f32_bits(x):08x}" for x in k_rows[0][:4]]
    v0 = [f"{f32_bits(x):08x}" for x in v_rows[0][:4]]
    lines = [
        "format: cache-golden-record v1",
        "route: cache_fp8",
        "tier: 2",
        "source: independent E4M3 transcription (tests/gen_fp8_golden.py,"
        " ggml-table value space, exact rational rounding); the product"
        " codec is not consulted",
        "layout: per-head blocks; one f32 scale per (position, k-or-v,"
        " kv head); side buffers",
        "stream: pattern [global, windowed(4)]; kv_heads 2; head_dim 128;"
        " generator lcg x2 over salt + p*4096 + i, value ((s>>9) mod 2001"
        " - 1000) / 64, k salt 0x2545F491, v salt 0x9E3779B9; appends"
        " 0..5; checkpoint(2); appends 6..7; rewind_to 7; append 7; release",
        f"layer 0 key_hash: {facts['layer 0 key_hash']}",
        f"layer 0 value_hash: {facts['layer 0 value_hash']}",
        f"layer 1 key_hash: {facts['layer 1 key_hash']}",
        f"layer 1 value_hash: {facts['layer 1 value_hash']}",
        "layer 0 position 0 first key bits: " + " ".join(k0),
        "layer 0 position 0 first value bits: " + " ".join(v0),
    ]
    text = "\n".join(lines) + "\n"
    if "--check" in sys.argv:
        with open("tests/golden/cache_fp8_record.txt") as fh:
            committed = fh.read()
        # Full-text comparison: every line of the record is part
        # of what the gate certifies, provenance lines included.
        # A partial comparison certifies lines it never read.
        if committed == text:
            print("gen_fp8_golden: committed record matches the"
                  " independent transcription in full")
            return 0
        print("gen_fp8_golden: MISMATCH against committed record")
        committed_lines = committed.splitlines()
        derived_lines = text.splitlines()
        for i in range(max(len(committed_lines), len(derived_lines))):
            a = committed_lines[i] if i < len(committed_lines) else "<absent>"
            b = derived_lines[i] if i < len(derived_lines) else "<absent>"
            if a != b:
                print(f"  line {i + 1} committed: {a}")
                print(f"  line {i + 1} derived:   {b}")
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
