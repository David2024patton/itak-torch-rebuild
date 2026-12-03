# Pathways Stage 3: the FP8 cache storage route, Tier 2 (2026-12-02)

FP8 storage for the KV cache: one byte per element plus F32
scale side data, widening to F32 at read. There is no FP8
math on gfx1100 and this route claims none: it is storage
and bandwidth only, exactly as the design's stage 3 scope
(bench/mojo-engine-precision-paths-design-2026-12-01.md,
Part 6) states in its first paragraph. The route is Tier 2
by the design's Part 4.1: token identity against the F32
reference is NOT promised. The combination carries its own
frozen golden record (defined below), publishes its drift
against the reference, and earns the fp8_economy preset
name only if David accepts the Tier 2 card evidence. No
preset is seeded by this build, and no default changes.

Lane: lane/paths-fp8, base 6440d0a08a5eb39cfbd5eabbbd5063c36db98955
(the landed tree: wave 12, Pathways Stage 1, IQ decoders,
the tuner, and the IQ real-file filing). Host build only;
the card stage is owed and its list is filed below.

## The scale-layout decision (made before the codec, per the design's open question fp8_scale_layout)

The design leaves stage 3 one open layout question: FP8
bytes carry F32 scale side data, but at what granularity -
one scale per row, or one per block? The stage's probe
(bench/mojo-engine-paths-fp8-probe-2026-12-02.py, run
2026-12-02 on this lane) simulated the exact codec this
stage builds (OCP E4M3 grid: 1 sign bit, 4 exponent bits
bias 7, 3 mantissa bits, NaN only at S.1111.111, max
normal 448, subnormals to 2^-9; per-block scale =
max_abs(block) / 448 in F32; round-to-nearest-even onto
the grid) over 4,000 synthetic rows per kind at Glimmer
row geometry (256 elements = 2 KV heads x 128): K-like
rows with per-channel lognormal gains and three fixed
~20x outlier channels per head (the documented K-cache
structure), V-like rows with milder gains and no boosted
channels. Per-row relative L2 error of the round trip
(the attention-relevant measure: reads are dot products):

| block (elements per scale) | scales per row | K relL2 median | K relL2 p99 | K relL2 worst | V relL2 median |
|---|---|---|---|---|---|
| 256 (per-row) | 1 | 0.01515 | 0.02912 | 0.03416 | 0.02548 |
| 128 (per-head) | 2 | 0.01268 | 0.02617 | 0.03115 | 0.02493 |
| 64 | 4 | 0.00940 | 0.02219 | 0.02671 | 0.02405 |
| 32 | 8 | 0.00750 | 0.01913 | 0.02448 | 0.02266 |

Scale bytes at full Glimmer context (1,783,808 stored
positions, K and V, F32 scales), against the element
line of 913,809,696 B: per-row 14,270,464 B (1.56%),
per-head 28,540,928 B (3.12%), block 64 57,081,856 B
(6.25%), block 32 114,163,712 B (12.49%). Elements above
1% of their row max never exceeded 25% own-magnitude
error under any layout (share 0.0000 in every row of the
probe): the error lives in the small elements, which is
why the L2 measure, not a per-element bound, is the
honest yardstick for this format.

DECISION: per-head blocks. One F32 scale per (position,
K-or-V, KV head); a block is exactly one head vector
(head_dim elements). Scales live in SIDE BUFFERS beside
the code buffers, never interleaved. Reasoning:

1. K is the range-bound axis and the only axis where
   layout matters much: V error is grid-bound (the 3-bit
   mantissa rounding each element against itself), moving
   only 0.0255 to 0.0227 across all four layouts, while
   per-row scaling costs K ~19% more error than per-head
   (0.01515 vs 0.01268 median) to save 1.56 points of
   overhead. Per-row is the worst trade on the table.
2. Per-head aligns the scale with the engine's own read
   seam. Every consumer reads one head vector at a time
   (key() / value() on the host cache, the visible-order
   gather's per-head consumption on device): the scale
   an element widens under is its own head's scale, the
   scale index of element i in a row is i // head_dim,
   and no arbitrary block arithmetic enters the kernels,
   the checkpoint plan, or the prefix pool.
3. Sub-head blocks (64, 32) keep buying K error down
   (0.0094, 0.0075) at 2x and 4x the scale bytes, and
   split a head's vector across scales in every consumer
   named above. That is a quality dial, not a soundness
   question: if the card stage's needle evidence argues
   the per-head error is too coarse at depth, narrowing
   the block is a change contained in the FP8 codec
   module family (the scale-index function and the scale
   accounting), argued from filed card numbers. Stage 3
   builds the layout whose accounting is simplest to
   keep honest.
4. Side buffers, not interleaved: the device seam's
   buffers are flat per-layer arrays indexed
   arithmetically (slot * row_len), and the shared
   checkpoint plan restores rows by the same arithmetic.
   Interleaving scales into the code stream would couple
   every offset in every kernel to the scale cadence.
   Side data also prices visibly: the load plan carries
   the scale bytes as their own line (kv_scale below),
   never folded silently into the element price.

The format, frozen by this decision: codes are OCP E4M3
bytes; scale = max_abs(block) / 448 in F32, over finite
magnitudes only (a NaN element takes the NaN code under
any scale; an infinite element saturates to the max
code; an all-zero or all-non-finite block stores scale 0
with zero codes, except that a block whose finite max is
so small that max/448 underflows F32 stores scale =
max_abs, so its values still round-trip proportionally);
widening is grid_value * scale, with the NaN code
widening to a quiet NaN. The codec is pure integer bit
arithmetic on both host and device (no FP8 hardware
types anywhere), so host/device agreement is the same
algorithm, not two casts that must be reconciled.

Priced totals at Glimmer geometry (context 131,072),
asserted by this stage's tests through the one
bytes-per-element definition plus the FP8 scale
accounting: elements 913,809,696 B + scales 28,540,928 B
= 942,350,624 B total reservation; 512 B elements + 16 B
scales = 528 B per position per layer.

## The Tier 2 golden record

Format (version 1), a text record of one fact per line:
header lines naming the format version, the route
(cache_fp8), the tier (2), the source of the record, the
layout line, and the stream definition; then the frozen
facts: per-layer FNV-1a hashes of the widened read-back
in visible order, and the first widened K and V values
of layer 0 position 0. The record is the FP8 route's
OWN record: it freezes what THIS route stores and reads
back, and is never compared against, or mixed with, the
F32 reference golden record. The model-level record
(the golden prompt run on the real model under this
combination) is the card stage's to generate in the
same format family; the owed list below names it.

The first record is host-generated from the host codec
path: tests/probes/probe_fp8_golden.mojo drives a
defined deterministic stream (a two-layer pattern, one
global and one windowed at 4, Glimmer head geometry,
values from a fixed integer generator) through
KvCacheFp8 - appends past the window wrap, a checkpoint
and rewind, more appends - and prints the record. The
checked-in record lives at tests/golden/cache_fp8_record.txt
(regenerate with bench/mojo-engine-paths-fp8-golden-2026-12-02.sh);
tests/test_kv_cache_fp8.mojo re-derives the stream and
refuses if the cache's read-back moves off the record.
