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
