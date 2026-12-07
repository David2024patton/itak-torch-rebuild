# Beat-It Wave 8: the dequant route's scratch arena (2026-12-01)

Eighth wave of the beat-it campaign (David's order, 2026-11-30: keep
optimizing the Mojo engine's prefill until it beats the big engines or
runs out of road; standing approval 2026-11-30 18:15 EST). Base: wave
7's head, 946b84e. Lane: lane/beat-it-prefill8. All card numbers are
from two windows on ubuntu-server's RX 7900 XTX (gfx1100) run under
the inference-lab runbook on 2026-12-01, read back from the windows'
own status files: the A/B window (tree c77086f, the C1-C4 tree) and
the confirmation window (tree 6ee0be6, the final tree). The model is
Glimmer (Muse-Glimmer-30B Q4_K_M) in both.

## The order for this wave

Wave 7's filing re-ranked what was left, in this order:

1. FFN projections: deeper GEMM pipelining. The FFN projections
   together were 11.547 ms of the layer at 512 tokens and 21.963 ms
   at 1,022, the largest block left.
2. The projection scratch arena: wave 7 priced 416 F16 scratch
   allocations plus 416 output zero-fill launches per 512-token
   prefill, the zero-fills alone at roughly 26 ms per prefill.
3. Attention partials (4.987 ms per layer at 512, 18.023 at 1,022)
   are OFF the table: every material fix regroups floating-point
   summation and moves the standing fingerprint, a numerics
   exception David has not granted. Not built, not priced further.

## Marching-order item 1: deeper pipelining, measured and closed

Before choosing a mechanism, the remaining staging headroom was
priced at the real FFN shapes with a window-local microbench
(server_proof_gemm_microbench8, batch 512, milliseconds per launch,
each arm's checksum bit-identical to the standing kernel's at every
shape: 28.06396484375 on the gate and Q shapes, 412.66845703125 on
the down shape). Arms: the wave-2 big-tile kernel (big), the standing
wave-4 double-buffered kernel (dbuf), a 32-wide K-step double-buffered
variant (k32), a triple-buffered variant (tbuf), and the
arithmetic-free stub that prices pure operand traffic (stub).

| shape (rows x cols) | big | dbuf | k32 | tbuf | stub |
| --- | --- | --- | --- | --- | --- |
| gate 26624 x 6656 | 6.509 | 4.171 | 4.425 | 4.007 | 1.613 |
| down 6656 x 26624 | 6.914 | 4.441 | 4.316 | 4.821 | 1.554 |
| q 4096 x 6656 | 1.299 | 0.673 | 0.905 | 0.668 | 0.260 |

The FFN set per layer is two gate-shaped GEMMs and one down-shaped
GEMM. Summed: dbuf 12.783 ms, k32 13.166 ms (3.0 percent WORSE), tbuf
12.835 ms (a wash, +0.4 percent). Per shape, tbuf wins the gate
(+4.1 percent) and Q (+0.8 percent) and loses the down shape
(-7.9 percent); k32 loses everywhere except a small down-shape win
that its gate and Q losses erase. Verdict: neither pipelining variant
earns a build. The staging headroom against the stub is real (dbuf
runs 2.6x the stub on the gate shape and 2.9x on the down shape) but
these two mechanisms do not capture it; what is left there is
kernel-level staging work (load width, LDS budget per workgroup), not
another buffer in the rotation. The tbuf shape split (triple-buffer
the gate and Q shapes, keep double-buffering on the down shape) is
filed as a candidate for a future wave, with its caveat: it was
measured at batch 512 only. Neither candidate kernel entered src;
the microbench stayed window-local.

## The lever taken: the scratch arena (item 2)

The dequantize-once route allocated its F16 scratch fresh on every
GEMM call (416 allocations per 512-token prefill) and zero-filled
every output buffer before launching a kernel that writes all of it.
The wave's one modular change removes both, and nothing else:

- gpu/context.mojo: GpuRuntime gains one grow-only F16 arena,
  dequant_f16_scratch(n), on the rope-position buffer's
  one-element-list pattern. A request above the standing capacity
  replaces the buffer and raises the recorded capacity; a request at
  or below it returns the standing buffer. A non-positive request
  refuses by name (gpu_scratch_bad_size) and every growth emits a
  diag line. The arena holds the largest scratch ever requested for
  the life of the process (at a 1,022-token prefill, the gate
  scratch, about 54 MB).
- model/gpu_layer_batch.mojo: on the dequant route only, the GEMM
  helper takes its scratch from the arena, and the output buffer is
  created uninitialized instead of zero-filled. The skip is safe by
  audit, recorded at the call: the route's three F16 WMMA kernels
  (big, fast, dbuf) launch grids covering every output tile and
  their epilogues store every in-range element, the same full-write
  contract gpu/scratch.mojo's ScratchPool law already states for
  arena-style reuse. Operands, kernels, launch order, and
  accumulation order are unchanged, so the route's output is
  bit-identical by construction.

Wiring follows the wave pattern exactly: the knob
MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA (config/prefill.mojo, settings
registry 70 to 71 knobs, strict 0/1 parse, source-tracked), the
dispatch variant dequant_f16_arena asked by name at the prefill.gemm
site at both shapes independently of the route's kernel variant, the
model and step threading, both runners, and the named opt-out
(MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA=0 reads back the per-call
provisioning exactly; MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the
variant with its route). Commits: db8a6e3 (C1, the arena and the
route), 5bcd7de (C2, the knob), 3f5eb2f (C3, wiring), c77086f (C4,
device proof), 6ee0be6 (C5, promotion).

## The proofs

- Device proof (tests/server_proof_prefill_arena.mojo, run in both
  windows): leg A, the first acquire builds the arena at the
  requested capacity; leg B, a smaller acquire returns the same
  buffer (a pattern written through the first handle reads back
  intact through the second; the capacity record does not move);
  leg C, a larger acquire grows the capacity to exactly the request
  and a later smaller acquire keeps it; leg D, a zero acquire
  refuses by name. PREFILL_ARENA_PROOF PASS in both windows.
- Golden gate: PASS on every timed tree (both windows).
- Batch-vs-step route proof (server_proof_wave_e_prefill_route):
  WAVE_E_ROUTE_VERDICT PASS in both windows.
- Fingerprint: the whole-prefill hidden sum is the standing value in
  every rep of every arm at both shapes: 369.1010090652853 at 512
  tokens, 99.85849310085177 at 1,022. The arena route is
  bit-identical to the per-call route, as constructed.
- Host suite on the final tree: 590 tests run, 590 passed, 0 failed
  (run_tests: PASS). Wave 8 adds seven: five dispatch (the arena
  resolution, opt-out, route veto, operator-set, and seeded-resolves
  tests), and two config (the prefill knob's parse and settings
  record legs). One launch note: the suite's settings probe script
  needs pixi itself on PATH (it re-invokes `pixi run mojo` inside
  `env -i`); a suite launched without it fails that one probe for
  launch reasons, not code reasons. The green run above used the
  corrected launch.

## The A/B (window 1, tree c77086f)

Same tree, same window, medians of 3 reps (all reps inside 4 ms at
512 and 8 ms at 1,022):

| arm | 512 tok/s (median ms) | 1,022 tok/s (median ms) | decode spot |
| --- | --- | --- | --- |
| wave-7 default (per-call) | 466.73 (1097) | 407.98 (2505) | 36.81 |
| arena (ARENA=1) | 467.58 (1095) | 408.96 (2499) | 36.55 |

Route evidence in the logs: the default arm resolves
prefill_dequant_f16_arena 0 with zero arena markers; the arena arm
resolves 1 with 416 arena markers, one on every dequant GEMM line
(416 dbuf and 416 fast lines in both arms, 52 tiled-attention, 52
GQA, and 52 batched-append lines in both). The win is +0.18 percent
at 512 and +0.24 percent at 1,022: real, consistent (the 512 rep sets
do not overlap), and small. It is filed as small. The wave-7 price of
the zero-fill stream (~26 ms per prefill) proved to be mostly hidden
under the GEMM stream's own execution; the measured saving is the
part that serialized. The variant still removes 832 stream
operations per prefill and adds none, which is why it was promoted
rather than filed as a wash: the dispatch process promotes a proven
bit-identical win, and the arena is now the standing provisioning
any future dequant variant inherits.

## The promotion and the read-back (window 2, tree 6ee0be6)

C5 seeded the rows (dequant_f16_arena at prefill.gemm, per tensor
type Q4_K/Q5_K/Q6_K, both shapes, identity claimed, this filing as
citation) and DECISIONS.md records the promotion. The confirmation
window re-read both directions on the final tree:

| arm | 512 tok/s | 1,022 tok/s | decode spot |
| --- | --- | --- | --- |
| promoted default (no env) | 468.86 | 409.46 | 36.92 |
| opt-out (ARENA=0) | 464.61 | 407.66 | 36.57 |

The default arm resolves the arena by name (flag line 1, 416 arena
markers); the opt-out reads the wave-7 route back exactly (flag line
0, zero markers). Fingerprints identical in both arms; golden gate
PASS; route proof PASS; arena proof PASS. Decode spots across the
wave's four arm readings run 36.55 to 36.92 tok/s with identical
tokens; the variant has no decode code path, and the spread is the
spot noise these single readings carry.

## Where prefill stands

Promoted defaults at 512 tokens, across the campaign: 65.28 (wave 1
eve) to 135.56 (W1) to 209.58 (W2) to 235.51 (W3) to 293.41 (W4) to
334.42 (W5) to 412.57 (W6) to 466.30 (W7) to 468.86 (W8). At
1,022: 408.64 (W7) to 409.46 (W8). Llama's bar at the baseline shape
(735 to 932 at the 433-token prompt, server timings) is still ahead. What is priced and left, in the
order this wave leaves it:

1. FFN GEMM staging: the dbuf kernel runs 2.6x to 2.9x its operand
   stub at the FFN shapes; the two pipelining mechanisms measured
   here do not capture the gap. Kernel-level staging work (load
   width, LDS budget) is the unpriced remainder, plus the filed
   tbuf shape split (gate and Q only) as a small candidate.
2. Attention partials: 4.987 ms per layer at 512 and 18.023 at
   1,022, the largest single block at 1,022, and still behind the
   numerics decision only David can grant.
3. The OTEL gap, carried from wave 7 unchanged: the engine has no
   OpenTelemetry exporter anywhere; waves route diagnostics through
   src/diag.mojo. This lane added no new module (the arena lives in
   the runtime's existing context module and emits through the diag
   seam on every growth and refusal), so no new telemetry surface
   was created; the exporter remains a named gap for its own lane,
   per David's 2026-12-01 telemetry rule (OpenTelemetry to our own
   collector, never a vendor cloud; the windows ran with
   MODULAR_TELEMETRY_ENABLED=0).

## Window discipline

Both windows: phase lock held across drain and legs; trees staged by
git archive of the exact commit and verified by stamp plus per-file
sha256; entry baselines healthy before any drain (8091, 18098, and
the container's 8095 answering /health 200); drains verified (VRAM
at the floor, 8080 unreachable); restores verified after (8091,
18098, 8095 at 200, restart policy back to unless-stopped, VRAM back
to about 25.71 GB, phase lock free). Port 8080 was down as found
under David's standing keep-down order, was never started, and was
left down. The translator CPU probe was never touched. No noisy or
dead reps: every rep in both windows produced its fingerprint and is
reported above.

CORRECTION (cycle 3): the bit-identical claim in this filing is superseded at the sweep head; see the arena flag in bench/mojo-engine-tuner-sweep1-2026-12-02.md. The claim stands only for the wave-8 shape and landing tree.
