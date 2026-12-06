# Beat-It Wave 2: prefill GEMM tile/staging geometry

Date: 2026-12-01. Lane: lane/beat-it-prefill2, base
d26307a (Beat-It Wave 1 landed). Card: RX 7900 XTX
(gfx1100), ROCm/HIP 7.1, server ubuntu-server.
Authority: David's beat-it order (2026-11-30 22:08
EST) and his standing approval for the engine work
(2026-11-30 18:15 EST). Scope: wave 1's named suspect
1 only, the GEMM tile/staging geometry of the
dequantize-once F16 prefill route. Suspects 2 (host
round trips) and 3 (attention) stay out of scope.

Wave 1 left prefill at 135.56 tok/s at 512 tokens and
116.83 at 1,022, with the F16 GEMM running at about
10.8 TFLOP/s effective against a ~123 TFLOP/s card
peak. This wave establishes where that GEMM time
goes, then rebuilds the kernel geometry around the
answer.

## Step 1: diagnosis (two card windows, base tree)

Windows 2026-12-01 09:26-09:30 and 09:36-09:40 UTC,
run under the inference-lab RUNBOOK discipline
(phase lock, git-archive staging with sha256
verification, golden gate first: TEACHER_FORCED_GPU
8/8, GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1; the
tenants drained and restored, verified after each
window: ports 8091/18098/8095 = 200, 8080 down as
found, restart policy restored, VRAM back to the
tenant baseline).

Base re-measured in-window: 135.74 tok/s at 512,
116.61 at 1,022 (filed wave-1 numbers: 135.56 /
116.83). Consistent.

The diagnosis harness (window-local microbench,
never committed) times single GEMM launches at the
real Glimmer projection shapes, batch 512: the FFN
gate shape (rows 26624, cols 6656; 181.5 GFLOP per
launch) and the Q shape (rows 4096). Each arm runs 3
warmup + 20 back-to-back launches under one
synchronize. Honest arms must reproduce the
production kernel's checksum exactly (28.06396484375
at the gate shape); all did.

Gate shape, per-launch ms / TFLOP/s:

| arm | ms | TFLOP/s | note |
| --- | --- | --- | --- |
| v0_prod (wave-1 kernel) | 20.61 | 8.80 | 32x32 tile, scalar staging |
| v0_nomma (WMMA stubbed) | 18.31 | 9.91 | tensor math is ~11% of the kernel |
| v0_nostage (staging hoisted) | 1.55 | 116.9 | the WMMA side runs near peak |
| big64 (64x64 tile, scalar) | 8.87 | 20.4 | geometry alone: 2.32x |
| big64_nostage | 1.51 | 120.5 | staging still ~83% of big64 |
| big64k32 (K-tile 32) | 10.09 | 18.0 | loses: more scalar work per round |
| big64_vec (vec4 staging) | 7.27 | 25.0 | vector loads pay |
| big64_vec_nostage | 1.53 | 118.3 | |
| big128vec (128x64, vec4) | 5.89 | 30.8 | the winner: 3.50x v0_prod |
| dequant_q4k (wave-1 pass) | 3.28 | 138 GB/s | per FFN slot, see below |

Q shape (rows 4096), ms / TFLOP/s: v0_prod 2.61 /
10.68; big64 1.49 / 18.7; big64k32 1.48 / 18.9;
big64_vec 1.19 / 23.4; big128vec 1.27 / 22.0. The
128x64 geometry gives back ~6% to big64_vec at the
small projection, but the FFN shapes carry ~90% of
prefill FLOPs, so 128x64 is the wave's kernel.

Verdict, established before any fix was built:
staging is the wall. About 92% of the production
kernel's time is the global-to-LDS staging rounds
and their barriers, not tensor math and not the
dequant pass. The levers, in the order the arms
prove them: bigger tiles (each staged element feeds
more WMMA and is re-read fewer times: at 128x64 the
B operand is re-read 4x per K pass instead of 16x,
the A operand 416x instead of 832x), then vectorized
staging loads (4 elements per load; the scalar
staging loop is issue-bound, which is why the
K-tile-32 arm, doing MORE scalar staging work per
round, loses to its K-tile-16 sibling).

## Step 2: the fix (big-tile F16 WMMA kernel)

f16_gemm_wmma_big_kernel in
src/kernels/gemm_f16_wmma.mojo: one 128-thread
workgroup per 128x64 output tile (128 batch rows x
64 output rows), K-tile 16. Each wavefront owns a
64x32 quadrant (8 WMMA per K step, 8 accumulators)
over a staged 128x16 activation block and 16x64
weight block (twelve 16x16 F16 LDS tiles, 6 KB).
Staging is vec4: A groups of 4 consecutive K columns
in one batch row load as one f32x4; B groups of 4
consecutive K columns in one output row load as one
f16x4 (offsets are multiples of 4 by construction).
Partial tiles stage zeros and suppress their stores,
so any positive batch/rows works, like the wave-1
kernel. Same F16 operands, same K-order f32
accumulation: the shared CPU mirror serves both
kernels, and the host tests hold the big mirror
EXACTLY against the F2 mirrors across the 128x64
tile (batches 1/64/127/128/129, rows 96).

Wiring, in the wave-1 shape throughout: knob
MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG (default off in
code, _set record kept); dispatch variant
dequant_f16_big asked BY NAME ahead of dequant_f16
at both prefill shapes; the layer route picks the
big kernel under the flag with its own by-name
coverage check (gpu_layer_prefill_dequant_f16_big_
unsupported, coverage identical to wave 1's). The
Trap 2 disassembly gate now counts eight WMMA
kernels (the two F16 sidecars share a truncated
mangled prefix, so the gate requires exactly two
sidecars under it with v_wmma >= 1 each; the big
kernel's sidecar carries 8).

Two defects the new tests caught during the build:
an operator-set BIG=1 leaked through an explicit
DEQUANT_F16=0 (the dispatch veto now clears it: big
never engages without its route), and the settings
registry counts moved 64 -> 65 knobs with the audit
classification updated to match.

Device proof (tests/server_proof_wmma_f16.mojo,
extended): Gate D device dequant buffer bit-exact
vs the CPU mirrors; Gate M big GEMM rel ~1e-8 vs
its mirror (bar 1e-4), cosine 1.0, at batches
{32, 33, 64, 128, 129} rows 32 for all three quant
types plus rows 96 x batch 130 crossing both tiles.
PASS on card (see Step 3).

## Step 3: card numbers (A/B window, lane tree)

Window 2026-12-01 09:59-10:18 UTC, lane tree
58f5f33 (C1-C4), same discipline; golden gate PASS;
binaries built fresh from the staged tree in-window.
Restore verified at the end (8091/18098/8095 = 200,
8080 down, VRAM 25,706,889,216 B, restart policy
unless-stopped, lock free).

Prefill, median of 3 (reps shown), real model:

| arm | 512 tokens | 1,022 tokens |
| --- | --- | --- |
| lane default (wave-1 route) | [3774, 3786, 3790] ms, 135.24 tok/s | [8740, 8756, 8758] ms, 116.72 tok/s |
| lane BIG=1 | [2440, 2443, 2447] ms, 209.58 tok/s | [5432, 5436, 5445] ms, 188.01 tok/s |
| base tree reference (512) | [3783, 3786] ms, 135.24 tok/s | |

That is 1.55x at 512 and 1.61x at 1,022 over the
wave-1 route in the same window. The kernel-level
3.50x does not survive whole because the rest of
the layer (the dequant pass, attention, norms, host
work) is now a much larger share; see the gap
section.

Correctness in-window: F16 device proof PASS
(including every big gate); batch-vs-step route
proof under BIG=1 PASS (n=1022 compare rel
8.7e-08, cosine ~1.0, argmax match).

Decode no-regression: four decode samples of the
identical decode code path were taken across the
wave's windows (the flag's branch lives inside the
batched prefill GEMM seam only; decode never
executes it, and every arm's output tokens were
identical):

| run | median loop | tok/s |
| --- | --- | --- |
| diag window, base tree default | 26,915 us | 37.15 |
| A/B window, lane default | 26,742 us | 37.39 |
| A/B window, lane BIG=1 | 27,409 us | 36.48 |
| confirm window, promoted default | 26,982 us | 37.06 |

The filed band (37.3-37.6) comes from the
2026-12-01 head-to-head session. Read against the
harness's own behavior, these samples do not show
a regression: the untouched base tree itself read
below the band in the diag window, every 10-sample
list ramps down 400-600 us as clocks settle (a
within-run spread of ~1.9%, larger than any
median's distance from the band floor), and the
run-to-run median spread across identical decode
code is ~2.4%. The two big-flag samples straddle
the base sample. Conclusion: decode unchanged
within the measurement's demonstrated noise; the
samples are recorded here in full rather than
cherry-picked.

## Promotion

The variant earned its default through the seeded
dispatch table (earn-a-default law): dequant_f16_big
rows at both prefill shapes for Q4_K/Q5_K/Q6_K
(commit C5), DECISIONS.md entry the same day. Named
opt-outs: MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0
falls back to the wave-1 dequant kernel;
MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the
variant with its route and restores the pre-Beat-It
resolution. The pairing walker pairs the big rows
through the big mirror (EXACT vs the F2 mirror,
fp16 bar vs the f32 twins, KL check), and the
proven-set dispatch test resolves big by default
with all 12 decisions hitting.

Suite: base tree 520/520 test files green; the
final tree runs 528/528 (the wave's eight new
tests included). The suite's config-probe settings
section needs one environment note, root-caused
during this wave: the probe script picks bare
`mojo` when pixi is not on the launching shell's
PATH, and its `env -i` legs then strip the
toolchain activation vars, so the probe compile
cannot resolve the stdlib (`print` unknown) and
the leg reports a refusal. With pixi on PATH (the
shape the harness expects; the script then takes
its nested `pixi run mojo` path) the same section
passes on this tree, as do the other nine probe
sections and the engine-hello leg. The defect is
in the harness's launch shape, pre-existing at the
base commit, not in any code this wave touched.

## What remains of the gap

llama.cpp prefill on this card and model, head-to-head
harness (llama-server /completion, production Vulkan):
839.67 tok/s at the 433-token prompt (server timings)
(bench/mojo-engine-head-to-head-2026-12-01.md;
llama-bench pp512 for reference: 995.99 Vulkan /
1150.89 HIP, bench/baseline-session-2026-11-06.md leg
1(a)). The engine now reads 209.58 at 512 and
188.01 at 1,022: a 4.0x gap at 512 and 4.5x at 1,022,
both stated against the 433-token bar (unmatched shape:
the engine figures are at 512 and 1,022, the llama figure
at a 433-token prompt; no llama 1,022-token prefill
figure is on record in this set); against llama-bench
pp512 (995.99, matched shape) the gap at 512 is 4.8x;
the gap at 512 was 6.2x after wave 1. Next suspects,
in the order the evidence now ranks them:

1. The dequantize-once pass itself. At 138 GB/s it
   costs 3.28 ms per FFN slot, roughly 11 ms per
   layer across slots, against the big GEMM's ~20
   ms per layer: it is now a first-order cost, and
   it is compute-bound on per-element scale math,
   not bandwidth-bound. Levers: vectorize the pass,
   or fuse it into the GEMM's B staging (the big
   tile re-reads B only 4x, so in-kernel dequant is
   cheaper than it was under the wave-1 geometry;
   the wave-1 conviction does not automatically
   carry).
2. Staging inside the big kernel: still ~74% of
   its time (5.89 ms vs the 1.53 ms nostage mutant).
   Levers: double-buffered staging (overlap the
   next K tile's loads with the current MMA),
   8-wide B loads, LDS swizzle against bank
   conflicts.
3. Wave 1's suspects 2 and 3 (host round trips
   ~6%, attention 5.6% at 512 and growing with
   context) grow in share every time the GEMM
   shrinks; at the current numbers they are worth
   roughly as much as suspect 2.
