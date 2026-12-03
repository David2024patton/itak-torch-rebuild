#!/usr/bin/env python3
"""Scale-layout probe for Pathways Stage 3 (cache_fp8).

Question (design open question fp8_scale_layout, Part 6
stage 3): for E4M3 FP8 storage of KV rows, how many
elements should share one F32 scale - a whole row (256
elements at Glimmer geometry), one KV head (128), or a
smaller block (64 / 32)?

Method: simulate the exact codec the stage builds
(OCP E4M3 'FN' grid: 1 sign, 4 exponent bits bias 7,
3 mantissa bits, NaN only at S.1111.111, max normal
448, subnormals to 2^-9; per-block scale =
max_abs(block)/448 in f32; round-to-nearest-even onto
the grid; widen = grid value * scale) over synthetic
rows shaped like Glimmer KV rows (2 KV heads x 128):

- K-like rows: per-channel gains, lognormal spread,
  with 3 fixed outlier channels per head at ~20x gain
  (the documented K-cache structure: outlier CHANNELS,
  stable across positions), elements Gaussian.
- V-like rows: milder per-channel gains, no boosted
  channels, elements Gaussian.

Metrics per layout: per-element error relative to the
ROW max (the scale-free measure), per-row relative L2
error (the attention-relevant measure: reads are dot
products), and the share of elements whose own-magnitude
relative error exceeds 25% among elements above 1% of
the row max. Scale bytes are priced at Glimmer full
context (1,783,808 stored positions x K and V).

This probe informs the layout decision recorded in
bench/mojo-engine-paths-fp8-2026-12-02.md; it is not
the codec proof (that is the Mojo test suite's, against
this same grid definition).
"""

import numpy as np

rng = np.random.default_rng(20261202)

E4M3_MAX = 448.0


def e4m3_grid_values():
    """All 127 non-negative E4M3 magnitudes, ascending."""
    vals = []
    # subnormals: exponent field 0, mantissa m/8 * 2^-6
    for m in range(8):
        vals.append(m * 2.0**-9)
    # normals: exponent field 1..15, value (1 + m/8) * 2^(e-7);
    # exponent 15 mantissa 7 is NaN, excluded.
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append((1.0 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(sorted(set(vals)), dtype=np.float64)


GRID = e4m3_grid_values()
assert GRID[-1] == E4M3_MAX and len(GRID) == 127


def quantize_block(x, scale):
    """RNE-quantize float64 block x onto the E4M3 grid
    under the given f32 scale; returns dequantized values."""
    if scale == 0.0:
        return np.zeros_like(x)
    y = x / scale
    ay = np.abs(y)
    # nearest grid point; ties to even grid INDEX parity
    # (grid is not uniform, so index parity is the RNE
    # rule on the code, matching the integer codec).
    idx = np.searchsorted(GRID, ay)
    idx = np.clip(idx, 1, len(GRID) - 1)
    lo = GRID[idx - 1]
    hi = GRID[idx]
    d_lo = ay - lo
    d_hi = hi - ay
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx % 2) == 1))
    mag = np.where(pick_hi, hi, lo)
    mag = np.where(ay > E4M3_MAX, E4M3_MAX, mag)
    return np.sign(y) * mag * scale


def make_rows(kind, n_rows, row_len=256, heads=2, head_dim=128):
    if kind == "K":
        gains = np.exp(rng.normal(0.0, 0.9, size=(heads, head_dim)))
        for h in range(heads):
            out_idx = rng.choice(head_dim, size=3, replace=False)
            gains[h, out_idx] *= 20.0
    else:
        gains = np.exp(rng.normal(0.0, 0.35, size=(heads, head_dim)))
    gains = gains.reshape(row_len).astype(np.float64)
    rows = rng.normal(0.0, 1.0, size=(n_rows, row_len)) * gains
    # a few positions carry a global magnitude lift
    # (sink-like rows), still channel-shaped
    rows[: max(1, n_rows // 100)] *= 3.0
    return rows.astype(np.float32)


def run(kind, block_sizes, n_rows=4000):
    rows = make_rows(kind, n_rows)
    row_max = np.max(np.abs(rows), axis=1)
    print(f"== {kind}-like rows: {n_rows} rows of {rows.shape[1]} "
          f"(row max: median {np.median(row_max):.2f}, "
          f"p99 {np.percentile(row_max, 99):.2f})")
    print(f"{'block':>6} {'scales/row':>10} {'relL2 med':>10} "
          f"{'relL2 p99':>10} {'relL2 worst':>11} "
          f"{'elem>25% own-err':>16}")
    for b in block_sizes:
        rel_l2 = []
        bad_share = []
        for r in range(n_rows):
            row = rows[r].astype(np.float64)
            out = np.empty_like(row)
            for s in range(0, len(row), b):
                blk = row[s:s + b]
                m = np.max(np.abs(blk))
                scale = np.float32(m / E4M3_MAX) if m > 0 else np.float32(0)
                out[s:s + b] = quantize_block(blk, float(scale))
            denom = np.linalg.norm(row)
            rel_l2.append(np.linalg.norm(out - row) / denom if denom else 0.0)
            sig = np.abs(row) > 0.01 * row_max[r]
            if np.any(sig):
                own = np.abs(out - row)[sig] / np.abs(row)[sig]
                bad_share.append(np.mean(own > 0.25))
        rel_l2 = np.array(rel_l2)
        bad_share = np.array(bad_share)
        print(f"{b:>6} {256 // b:>10} {np.median(rel_l2):>10.5f} "
              f"{np.percentile(rel_l2, 99):>10.5f} {rel_l2.max():>11.5f} "
              f"{np.median(bad_share):>16.4f}")


POSITIONS = 13 * 131072 + 39 * 2048  # Glimmer stored positions, full context
print(f"stored positions at full context: {POSITIONS}")
print("scale bytes (K and V, f32 scales) and share of the "
      "913,809,696 B element line:")
for b in [256, 128, 64, 32]:
    scales_per_row = 256 // b
    total = POSITIONS * 2 * scales_per_row * 4
    print(f"  block {b:>4}: {total:>13,} B  ({100.0 * total / 913809696:.2f}%)")
print()
run("K", [256, 128, 64, 32])
print()
run("V", [256, 128, 64, 32])
