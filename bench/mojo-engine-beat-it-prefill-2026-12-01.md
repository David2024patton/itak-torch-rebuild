# Beat-It Wave 1: prefill diagnosis and the dequantize-once F16 route

Date: 2026-12-01. Lane: lane/beat-it-prefill, base 43748ac (remote
mojo-max-engine; code 3f05575 plus docs filings). Order: David,
2026-11-30 22:08 EST ("Yes let's do it. And then we need to tweak
it until we beat it"), after the fair head-to-head baseline
(inference-lab, gpu/rx-7900-xtx-gfx1100/models/glimmer-30b/
head-to-head-baseline-2026-12-01.md): engine prefill 60.32 tok/s
at 512 tokens against every llama build at 735 to 932. Plain
decode was close (engine 37.51, llama plain 43.62) and is this
wave's no-regression check only. CPU-then-GPU pattern: the fix's
CPU side (host mirrors, exactness proofs, the pairing walker) ran
first; the GPU side (device proof, A/B windows, the confirmation
window) ran after, on the RX 7900 XTX.

## Step 1: diagnosis (card window, 2026-12-01 07:01-07:09 UTC)

Harnesses: the timing5 construction from the head-to-head window,
plus a phase profiler (window-local, modeled on
tests/server_proof_decode_profile.mojo; fresh KV per arm, batch
512, LCG tokens). Server artifacts: ~/gpu-beatit1-window-2026-12-01/
(out_diag/). Golden gate passed before any measurement.

Whole-prefill arms (median of 3):

| Arm | 512 tokens | 1,022 tokens |
| :--- | ---: | ---: |
| wide WMMA (production default) | 7,760 ms = 65.98 tok/s | 16,451 ms = 62.12 tok/s |
| F2 WMMA | 16,781 ms = 30.51 tok/s | not run |
| scalar | 16,997 ms = 30.12 tok/s | not run |

Decode loop median in the same window: 26,694 us = 37.46 tok/s.

Reconciliation note (cycle 3): Baseline readings of the pre-wave-1 default @512: 60.32 [56.8..66.0] (head-to-head window, timing5), 65.98 (wave-1 diagnosis window), 65.28 (wave-1 A/B window, flag OFF), 66.34 (2026-11-30 dispatch-default window). The campaign chain uses 65.28, the same-window A/B control; cross-window spread on this route is ~10%.

Per-phase profile, one sliding layer (layer 0) at batch 512,
wide path; whole layer 160.1 ms (global layer 3: 154.2 ms):

| Phase | ms | Share |
| :--- | ---: | ---: |
| GEMM ffn_gate | 35.31 | |
| GEMM ffn_up | 35.20 | |
| GEMM ffn_down | 28.84 | |
| GEMM q | 7.51 | |
| GEMM out | 6.49 | |
| GEMM gate | 6.43 | |
| GEMM k | 1.74 | |
| GEMM v | 0.86 | |
| **all GEMMs** | **122.4** | **76%** |
| attention | 8.97 | 5.6% |
| kv_append | 3.21 | 2.0% |
| upload + download | 6.13 | 3.8% |
| swiglu | 2.20 | 1.4% |
| norms, residuals, rope, gates | ~1.9 | ~1% |

The embedding stage costs 34.4 ms per 512 tokens (0.4% of the
step). Layer sums reproduce the whole-prefill medians within 6%
(wide) and 0.3% (F2). The scalar arm's layer sum (25.4 s) does
not match its measured whole-prefill time (17.0 s); that arm ran
last in a long-lived profiling process and the mismatch is filed
as an unexplained profiling artifact, not used anywhere.

Effective GEMM rate: about 5.2 TFLOP/s (FFN gate 5.14) against
the card's ~123 TFLOP/s FP16 tensor peak and llama's ~50.

**Conviction: the GEMM kernels' in-kernel dequantization.** In
kernels/gemm_wmma.mojo (and its wide clone), every staged weight
element is dequantized inside the GEMM: q4k_element_ptr re-reads
the super-block d/dmin and recomputes scale_min_k4 for EVERY
element, and each weight element is re-dequantized once per
batch tile - 16 times at batch 512. Attention (5.6%) is not the
problem; host round trips (~6%) are the next suspect after GEMM.

## Step 2: the fix (dequantize once, then a pure F16 GEMM)

Design: dequantize each weight slot ONCE per GEMM call into an
F16 scratch buffer (a streaming pass through the proven element
helpers), then run a pure-F16 wide WMMA GEMM over it. The staged
values are bit-identical to the wide path's operands (same
helpers, same f16 rounding), so results stay in the same fp16
class. Scratch is per-call (largest slot, the FFN gate, about
354 MB at Glimmer shapes).

Commits (one feature each, host suite green at each):

- C1 520d7c8 - kernels/dequant_f16.mojo: one workgroup per
  256-element super-block dequantizes into F16 via the Q4_K /
  Q5_K / Q6_K element helpers; CPU mirrors return the
  f16-rounded values; refusal dequant_f16_bad_shape.
- C2 00092c1 - kernels/gemm_f16_wmma.mojo: the wide-tile WMMA
  GEMM over plain F16 buffers (one deliberate staging change:
  consecutive threads take consecutive K columns of one output
  row, so B loads coalesce; the LDS layout is unchanged). Its
  mirror is EXACTLY the F2 mirrors composed through the C1
  mirrors. The WMMA disassembly gate now counts 7 kernels.
- C3 a702981 - config knob MOJO_ENGINE_PREFILL_DEQUANT_F16
  (default off; settings registry 63 to 64 knobs).
- C4 f62bb93 - wiring: the dequant branch sits first in the
  batched projection route behind
  gpu_layer_check_prefill_dequant_f16 (refusal
  gpu_layer_prefill_dequant_f16_unsupported); the model gains
  the flag as an appended constructor parameter; EffectiveFlags
  carries it; both runners thread it.
- C5 57cedd4 - tests/server_proof_wmma_f16.mojo: the device
  proof (below).
- C6 86dcc6d - the dispatch promotion (below) + DECISIONS.md.
- C6b d7471b1 - pairing coverage for the new seeded rows.

Correctness proofs, CPU side first: the C1 mirrors are exact
against the element helpers; the C2 mirror is exact against the
composed F2 path; the dispatch pairing walker
(tests/test_dispatch_pairing.mojo) now pairs the dequant rows
the same way - composed path EXACTLY equal to the F2 mirror per
quant type, and inside the fp16 bar (rel <= 5e-3, KL <= 1e-2)
against the f32 twins. (The walker initially refused the new
variant by name - unknown seeded variant: dequant_f16 - which is
the check doing its job; C6b is the coverage fix.)

GPU side, card window 2026-12-01 07:42-08:01 UTC (out_ab/):
WMMA_F16_PROOF PASS - the device dequant buffer is bit-exact
against the CPU mirrors on all 9 checks; the device GEMM sits
at rel ~3e-8 to 7.6e-8 against its mirror and <= 3.07e-4
against the f32 twins (fp16 class). The batch-vs-step route
proof PASSes on the lane tree (at 1,022: rel 0.0, cosine 1.0,
argmax match). Golden gate PASS.

## Step 3: card numbers

Same-window A/B (window 2, 08:02-08:09 UTC, out_ab2/), harness
timing6 = timing5 plus the new flag threaded into the model
constructor:

| Arm | 512 tokens | 1,022 tokens |
| :--- | ---: | ---: |
| flag ON (dequant route) | 3,795 ms = **134.91 tok/s** | 8,753 ms = **116.76 tok/s** |
| flag OFF (wide, same window) | 7,843 ms = 65.28 tok/s | 16,555 ms = 61.73 tok/s |

Disclosure: the first A/B attempt (out_ab/, timing5) read the
flag-ON arm at 65.41 tok/s because timing5 constructs the model
without the new parameter, so the flag never engaged (zero
dequant route lines in its log). That arm is not a measurement
of the route; timing6 fixed the harness and the ab2 numbers
above are the valid A/B (416 dequant route lines = every
projection in every layer).

Promotion (C6): the seeded dispatch table carries dequant_f16
rows at both prefill shape classes for all three K-quant types;
apply_dispatch asks for the variant ahead of the wide/F2 story.
MOJO_ENGINE_PREFILL_DEQUANT_F16=0 is the named opt-out (the
variant is never asked; wide resolution stands exactly as
before). The config default stays off; the table turns it on,
the same shape as the wide promotion. DECISIONS.md records it.

Confirmation window (08:37-08:44 UTC, out_ab3/), final tree
d7471b1, binaries rebuilt fresh (see the incident note below),
golden gate PASS:

| Arm | 512 tokens | 1,022 tokens |
| :--- | ---: | ---: |
| DEFAULT (table-resolved, no env) | 3,777 ms median [3770/3777/5660] = **135.56 tok/s** | 8,748 ms = **116.83 tok/s** |
| opt-out (=0) | 7,860 ms = 65.14 tok/s | not run |

The default arm's timing printout reads prefill_dequant_f16 1
with 416 dequant route lines; the opt-out arm reads 0 with zero
route lines and wide-class speed - the named fallback works.

Decode no-regression: loop medians across the day's windows -
37.46 (diag), 37.44 (ab), 36.75 (ab2), 37.33 (ab3, promoted
tree) against the filed 37.51-37.61 band. This lane touches no
decode code; the ~2% spread is cross-window card clock state,
and the promoted tree reads inside the band.

Window incident, recorded honestly: the first confirmation
launch reused a cached timing6 binary built against the
pre-promotion tree (the driver caches binaries by path), which
would have measured the old resolution while labeling it the
default. The run was killed during its first leg, tenants were
restored manually and verified (8091/18098/8095 = 200 on their
/health probes, 8080 down, VRAM as found, restart policy
unless-stopped, lock free), the stale binaries were deleted,
and the window was re-run clean. Every window's own restore
verified the same end state.

## What remains of the gap

Prefill moved 65.98 -> 135.56 tok/s at 512 (2.05x) and 62.12 ->
116.83 at 1,022 (1.88x). Effective GEMM rate is now about
10.8 TFLOP/s. Llama still prefills at 735-932, so a ~5.4-6.9x
gap remains. Next named suspects, in order:

1. GEMM tile and staging geometry: ~11 of ~123 TFLOP/s peak.
   Bigger tiles, double-buffered staging, more WMMA work per
   stage - the pure-F16 kernel now has the same shape problem
   the dequant kernels had, minus the dequant cost.
2. Host round trips: upload + download + kv_append ~6% at 512.
3. Attention at 5.6% at 512 tokens; its share grows with
   context. (The b12857 verify-token/GQA fold does not engage
   for Glimmer's geometry - head-to-head baseline verdict.)

Suite: base 505 -> 519 after C1-C5 -> **520 run / 520 passed**
on the final tree (C6 net +1 test; the pairing test extended,
not added). WMMA gate PASS (7 kernels), settings probe PASS.
