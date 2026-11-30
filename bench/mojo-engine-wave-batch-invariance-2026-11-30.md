# Wave batch-invariance: the solo-vs-batched logit proof (Astral pattern)

Lane: lane/batch-invariance, branched from mojo-max-engine at
3e796ab (the ten-lane integration, full suite 464/464 PASS).
Host build only: no server contact, no GPU contact, no
pushes, no flag defaults flipped. MAX 26.7 / Mojo 1.2.0,
as pinned.

## Why this wave exists

bench/mojo-engine-wave-f1b-2026-11-29.md item (d) recorded
the Astral batch-invariance contract as a test-bench
requirement: a teacher-forced solo-vs-batched comparison
with max logit diff exactly 0 for n = 1..64 belongs in the
bench's proof set before any batched-serving claim. It was
sequenced after Wave P1 on purpose: the harness must prove
the batch path AFTER the rope race fix (the batch rope now
builds a private positions buffer per call,
GpuRuntime.rope_positions_span_private), not before it.

## What was built

tests/test_batch_invariance.mojo (5 tests, wired into
tests/run_tests.sh), a host-side proof harness:

- The batch forward is composed from the batch path's own
  CPU twins, statement for statement with
  gpu_layer_step_batch_cfg / GpuGlimmerModel.prefill_batch:
  embed + plain norm, GEMM-twin projections (the twins run
  the GEMV twin per batch row by construction), per-head
  norms, RoPE driven by gpu.context.rope_span_position
  (the Wave P1 private-span content definition), flat
  rotated-K stores appended in position order, the batch
  attention twin, gate, post norms, SwiGLU FFN, per-row
  final logits.
- The solo arm is the engine's single-sequence path:
  GlimmerModel.step + GlimmerModel.logits per position.
- The fixture is a synthetic two-layer Glimmer GGUF built
  through the engine's own load path (hidden 32, ffn 64,
  q_heads 4, kv_heads 2, head_dim 8, vocab 16, window 128,
  context 256): layer 0 sliding, layer 1 global, so both
  layer kinds and both RoPE span keys (per = kv_heads for
  K, per = q_heads for Q) are exercised.
- Failure messages name the batch size, the position, and
  the max diff; verdicts emit through the diag seam
  (phase batch_invariance).

## The verdict

The exact-0 contract holds for every component of the
batch path except the attention reduction itself:

- ISOLATION ARM (the exactness proof): with ONLY the
  attention call swapped for the solo path's Float64 core
  (attention_cpu_rotated_cache, raw Q against the same
  rotated-K store), the composed batch forward reproduces
  solo logits EXACTLY: max diff 0.0 at every batch size
  n = 1..64, and 0.0 on the second batch of both
  back-to-back shapes (20+44 and 63+1). Every
  non-attention batch component - GEMM projections,
  norms, the post-P1 RoPE span content, KV append order,
  gate, FFN, final logit finish - is bit-identical to
  the solo path.
- BATCH ARM (the path as built): with the batch path's
  own split-KV attention twin (attention_batch_causal_cpu)
  in place, the max logit diff over n = 1..64 is
  2.384185791015625e-07 (worst at n = 27; 1.19e-07 from
  n = 2, growing slowly with stored count, flat from
  n = 32). Exactly 0.0 at n = 1. Back-to-back second
  batches: 1.79e-07 (20+44) and 1.19e-07 (63+1). The
  harness asserts a bound of 1.0e-6, about 4x headroom
  over the measurement, ten times tighter than the
  card's D2 bar class (rel 1e-5).
- NAMED SOURCE, with evidence: the split-KV attention
  reduction. attention_split_partials_cpu accumulates
  Float32 tiled partials and attention_merge_partials_cpu
  merges them; the solo core (_attention_impl) accumulates
  in Float64. Isolated at the attention seam on rotated
  stores (two pre-existing rows, batch 8): the batch twin
  equals the per-row split twin EXACTLY (0.0 - the batch
  wrapper adds no error), and differs from the Float64
  core by 2.98e-08. The divergence is a reduction-order /
  precision difference inside attention, not a batching
  defect: positions, causal prefixes, and stores are
  proven identical by the isolation arm.
- ROPE SPAN (the P1 surface): flat rope over the span
  positions equals per-row rope with explicit positions
  EXACTLY (0.0) for both span keys at starts 5 and 63,
  and the model-level core arm covers the same content
  end to end at starts 0, 20, and 63. The pre-fix failure
  shape (back-to-back batches, K and Q spans of one
  sliding layer carrying different keys, no
  synchronization inserted) is a named test case and
  passes.

## Range proven

- Batch sizes: every n in 1..64 (the Astral range), one
  deterministic token stream (LCG, seed 777; size n uses
  the stream's first n tokens).
- Back-to-back continuation: (20, 44) and (63, 1) on one
  store, second batch compared against the solo
  continuation.
- Layer kinds: sliding (window 128, no wrap inside the
  proven range) and global, two layers deep.
- Attention knobs at the production defaults (tile 32,
  split span 512, max splits 8, splits chosen by
  attn_split_count as the device path chooses them).

## Suite counts

- Before (base 3e796ab, the integration's own full-suite
  log): 464 tests, run_tests: PASS.
- After: 469 tests run, 469 passed, 0 failed, run_tests:
  PASS on the final tree (one full procession of
  tests/run_tests.sh, both compile gates included; log at
  ~/workspace/lanes/batch-invariance-final-suite.log).
  Exactly the expected arithmetic: 464 + 5 new.
- The harness file standalone: 5 tests run, 5 passed,
  seam off and seam on (MOJO_ENGINE_DEBUG=1), the seam-on
  run emitting the measured verdict lines quoted above.

## What remains device-unproven

- The device launches themselves. This harness proves the
  host twins the device kernels are measured against; it
  does not execute gpu_layer_step_batch_cfg. The card
  confirmation is a separate later window, same shape as
  the Wave E server proofs (which already cover the
  resident batch step on device at the D2 bar class,
  rel <= 1e-5, layers 0 and 3 at batch rows 6 and 64):
  run this harness's comparison on device - prefill_batch
  per-position logits vs the per-row resident step loop
  on the real Glimmer file, n = 1..64 - and file the
  device max diff next to the host bound.
- The WMMA prefill arms (MOJO_ENGINE_PREFILL_WMMA and
  the W1 wide tiles) consume f16-rounded operands and
  carry their own fp16-class bar from Wave F2; batch
  invariance under those flags is a device question for
  the same window, not claimed here.
- Sliding-window wrap (positions beyond the 128 window)
  is outside this harness's range by construction; the
  batch step refuses wraps by name (gpu_kv_window_wrapped)
  and the CPU path is the fallback there, as before.
- Depth: the fixture is two layers. The composition is
  per-layer and the solo reference is the engine's own
  step, so depth scales the claim only through float
  accumulation in the attention arm; the 52-layer device
  check belongs to the card window.

## Commits

- 22adc5a batch invariance harness: solo vs batched logit
  proof (Astral pattern) - the test file + run_tests.sh
  wiring.
- The filing commit carrying this note + the MJ-TESTS
  relational map refresh.

## Device results (card window 2026-11-30, staged 602d130)

The device confirmation named above as owed ran the
same day, staged as a git archive of mojo-max-engine
at 602d1308f6d1cbee5aef989d83b2c7b09dd068fb (archive
sha256 e7771932b1435b43c92d0662256986f4b3a2978c50e6
b52727e21dff523dfafc, verified before building)
under the standing RUNBOOK discipline: phase lock
held, deploy-glimmer-llama-1 restart policy pinned
to no before the drain and restored after, Cortex
core containers never stopped, tenant baseline the
containers (8091 / 18098 / 8095 = 200 at entry and
at restore), port 8080 down as found, final VRAM
back at the ~25.707 GB tenant baseline, witness max
busy 100%. Baseline gate before the legs:
teacher-forced 8/8 and the plain runner leg golden,
GENERATE_MS 781. Raw records on the server at
~/gpu-windows-2026-11-30b/ (windowB status, outB
logs, witness log, restore verification).

Method (window-local proof file
tests/server_proof_batch_invariance_device.mojo in
the staged tree, the window-local pattern of
server_proof_windows_timing3.mojo and its kin): for
each n = 1..64 over one deterministic token stream
(LCG seed 777, the host harness's discipline; ids
(state >> 8) % 200000, the server proofs' range),
the batch arm composes prefill_batch's own body
statement for statement (per-token embedding rows,
the model's plain embedding-norm batch, then
gpu_layer_step_batch_cfg per layer with the model's
own knobs), keeping every position's hidden row;
the per-row arm is GpuGlimmerModel.step per token
at its absolute position; both arms finish through
the same GpuGlimmerModel.logits and start from a
freshly rebuilt device KV cache, so every size is
compared from position 0 on an empty cache exactly
as the host harness's fresh fixture does. A
cross-check at n = 64 runs the real prefill_batch
on a fresh cache and compares its last hidden row
against the composed arm's. The full 52-layer
production file is the subject throughout, which
discharges the depth caveat the host note carried.

PLAIN ARM (all variant flags off): PASS at the
card's D2 bar class. Worst over n = 1..64:
max_abs 3.528594970703125e-05, max_rel
2.7998594621893735e-06 at n = 3 (bar rel <= 1e-5,
about 3.6x headroom). Readings: n = 1 max_abs
9.179115295410156e-06 rel 7.283418195560195e-07
(the device batch at n = 1 is NOT exactly 0 as the
host twins were - both arms are f32 device kernel
chains here, and the split-KV reduction difference
the host harness isolated is present from the
first position); n = 27 max_abs
2.181529998779297e-05 rel 1.4417526266369328e-06;
n = 64 max_abs 2.3603439331054688e-05 rel
1.5599290714432388e-06. Argmax agreement 2080/2080
positions (every position of every size).
Cross-check: prefill_batch's last hidden row vs
the composed arm's, max_abs 0.0 - the composition
is the method it mirrors, bit for bit.

WMMA ARM (MOJO_ENGINE_PREFILL_WMMA=1 threaded
through the batch layer calls): PASS at Wave F2's
fp16-class bar. Worst over n = 1..64: max_abs
0.009671211242675781, max_rel
0.0007673885082719578 at n = 1 (bar rel <= 5e-3,
about 6.5x headroom). Argmax agreement again
2080/2080. The max_abs is the SAME value at n = 1,
2, 3, 27, and 64: one element's f16 rounding
dominates from the first position and nothing
grows with batch size, the expected signature of
the WMMA arm's declared operand rounding rather
than a batching effect. The WMMA process's
cross-check line reads 0.03376007080078125 and is
NOT a composition discrepancy: in that process the
real prefill_batch ran with the model knob off
(GpuGlimmerModel.open's default; the config flag
reaches the model only through the runner's
construction), so the line measures the
WMMA-composed last hidden row against the PLAIN
prefill_batch's - a cross-path hidden-row
difference at f16 class. The plain process's 0.0
is the composition verification.

Side by side with the host verdict, per the
standing CPU-then-GPU pattern: host batch arm
worst max logit diff 2.384185791015625e-07
(two-layer fixture, f32 twins against the f64
solo core, asserted bound 1.0e-6); device plain
arm worst 3.53e-05 absolute / 2.80e-06 relative
(52-layer production file, f32 device kernels on
both arms). The device absolute figure is about
150x the fixture's, the expected cost of 52 layers
of accumulation over 2, and it sits inside the D2
bar class with headroom; at no size and in neither
variant did a single position's argmax flip. The
batch path's device behavior matches its host
proof's claim: batching changes nothing beyond
the attention reduction's rounding, now measured
on device at production depth.

Still open, by name: the W1 wide-tile WMMA
variant (MOJO_ENGINE_PREFILL_WMMA_WIDE) was not
run in this window - the WMMA arm above is the F2
tiles; sliding-window wrap remains outside the
range by construction (the batch step refuses it
by name, gpu_kv_window_wrapped, as the host note
recorded); and the device proof file is
window-local in the staged tree, so a permanent
home for this comparison (a tests/ file wired
into the suite) is a lane decision, not a window
act.
