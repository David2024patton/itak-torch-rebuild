# Wave P1: the shared RoPE span race, fixed in the batch path

Lane: lane/p1-rope-race, branched from mojo-max-engine at
88602db. Host build only: no server contact, no GPU contact,
no pushes. MAX 26.7 / Mojo 1.2.0, as pinned.

## The finding this wave closes

GPU-SPEC defect 3a, filed in bench/mojo-engine-wave-gpu-spec-
2026-11-29.md: the runtime's SHARED RoPE span
(GpuRuntime.rope_positions_span) can be read stale by a rope
kernel whose refill copy has not landed. The verify path hit
it during the GPU-SPEC card windows and was fixed there with
private per-call positions buffers (_rope_verify, GPU-SPEC 9,
ec49d1f; device proof: verify run-vs-run maxdiff 0.0,
verify-vs-batch layer 0 maxdiff 7.6e-06). The same note filed
the batch path as carrying the same latent race, proven in
the diagnostic probes (the batch step's second back-to-back
call read the stale span; a queue synchronize between the
calls made both paths exact), never fired at production
cadence. This wave is that follow-up fix.

## The mechanism, as proven

The shared span is one host buffer + one device buffer,
refilled in place whenever its key (start, vectors,
vectors-per-batch) changes. In the batch step
(gpu_layer_step_batch_cfg, sliding layers), the K rope and
the Q rope of ONE layer carry different keys: K asks for
per = kv_heads with batch*kv_heads vectors, Q for
per = q_heads with batch*q_heads vectors. So the "one fill
per prefill" the Wave F policy test described never engaged
on this path: the span refilled on EVERY rope call,
alternating K-shaped and Q-shaped fills, each refill
rewriting the shared host buffer and enqueueing a copy to
the shared device buffer while rope kernels from the
previous call could still be queued against it. The two
keys' contents agree only on the first row (both name
position start at v = 0 and v = 1 for these shapes); from
v = 2 they name different positions, so a stale read rotates
rows by the wrong positions instead of benignly repeating
the last fill. That divergence is pinned by a host test
(test_rope_span_alternating_keys_diverge).

## The fix (three commits)

1. 353a366 (runtime): rope_span_position(start, v, per) is
   now the ONE pure definition of a span's contents; the
   shared span's fill was refactored to delegate to it, and
   GpuRuntime.rope_positions_span_private was added beside
   it: fresh host + device buffers per call, written once,
   never refilled, ownership to the caller, the shared
   method's gpu_copy_shape refusals kept, a diag line per
   call (phase gpu). Host tests pin the content sequence at
   both batch keys and the K/Q divergence.
2. 81f60f8 (batch path): _rope_buf_batch now calls
   rope_positions_span_private. That was the shared span's
   only caller. Nothing else in the batch step changed:
   the rope kernel, the launch geometry
   (rope_launch_shape), and the positions content are
   untouched; only the buffer's ownership changed.
3. 98b0676 (runtime): the shared span is REMOVED (method,
   rope_span_* runtime state, rope_span_needs_fill, and
   its sharing-policy test), so the refill-in-place
   pattern cannot be re-adopted by accident. GpuRuntime's
   constructor loses the six span parameters; create() is
   the only construction site.

Cost honesty: the private path pays one small host fill +
one copy per rope call, which is what the shared path was
already paying on this path (it refilled every call). The
added cost over the old code is buffer CREATION per call
(two allocations of vectors int32 entries each, tens of KB
at Glimmer shapes). Whether that moves prefill wall time is
a device measurement, owed to the card window below.

## What did not change

- Positions content: entry-for-entry identical by
  construction (both fills delegate to rope_span_position)
  and pinned by test_rope_span_position_content.
- Numerics of every consumer: the rope kernel reads an
  int32 positions buffer of the same values; no math path
  was touched.
- The decode step's shared single-position buffer
  (rope_positions): untouched. Its key is the step's one
  position, constant across all 52 layers of a step, and a
  step boundary crosses a host download before the next
  step's first rope, so no refill can be in flight against
  a queued launch. That argument is recorded in the
  context.mojo header. It is host-side reasoning, not a
  device proof; if a probe ever shows a stale read there,
  the same private pattern applies.
- The spec/verify modules: untouched, per the lane split.
  One stale doc mention remains there by design of the
  split: spec/gpu_verify.mojo's _rope_verify docstring
  describes the shared span in the present tense. It is a
  historical explanation of why the verify path went
  private; the sibling lane owns refreshing it.

## Host proof

Baseline at 88602db, reproduced on this VM before any edit:
288 tests (285 across the 46 TestSuite files + the diag
file's 3 under MOJO_ENGINE_DEBUG=1), both compile gates
PASS, config probes and hello exact.

Per commit: item 1, plumbing 12 -> 14 (two new tests), gates
PASS, batch/prefill/layer VM files green. Item 2, compile
gate PASS (full runner build), batch 5, prefill 4, verify
VM 4, spec-session VM 6, layer VM 8, all green. Item 3,
plumbing 14 -> 13 (the removed cache's own policy test went
with it), gates PASS, batch/prefill/layer/verify VM files
green.

Full suite after item 3 (the whole run_tests.sh surface:
the 46 TestSuite files in chunks, the diag file again under
MOJO_ENGINE_DEBUG=1, both compile gates, the Wave C
extraction self-test, config probes in all modes, engine
hello): 289 tests, 0 failed, 0 skipped, gates PASS.

Net count: 289 (288 baseline + 2 content/mechanism tests
- 1 removed-cache policy test).

## Device-unproven: the card window still owed

Everything above is host proof and code-structure argument,
plus the GPU-SPEC windows' device evidence for the race and
for the verify path's private fix. The batch fix itself has
never run on the card. The owed window, exactly:

1. Stage the integrated tree (git archive, hash-verified),
   standard RUNBOOK discipline (phase lock, container
   tenant baseline 8091/18098/8095 = 200, 8080 down).
2. Run the batch proof at production cadence with NO queue
   synchronize inserted between a sliding layer's K and Q
   ropes: back-to-back batch steps on the real Glimmer file
   (tests/server_proof_wave_e_batch_layer.mojo shape, plus
   a repeated-step loop in the GPU-SPEC probe's shape),
   comparing the second step's rotated K/Q rows against
   the CPU twin / the step-path rotation fingerprint.
   Pass bar: maxdiff at the fp32 class the verify proof
   set (run-vs-run 0.0; cross-path at or below ~1e-5),
   where the pre-fix shared span demonstrably failed this
   same probe shape in the GPU-SPEC diagnostics.
3. Golden leg: prefill + generate on the production file,
   GOLDEN_FIRST8_MATCH 1 and TEXT_STRICT_OK 1, token stream
   identical to the plain path (the fix must be invisible
   to output).
4. Prefill timing, same session, flags-off baseline vs the
   fixed tree at the 512 and 1,022 token shapes, against
   the filed Wave E / F2 numbers, to price the per-call
   buffer creation. Any regression beyond noise is reported
   as measured, not argued away.

## Card window: P1 confirmation (2026-11-30)

VERIFIED_GPU_EXECUTION on the RX 7900 XTX (gfx1100),
integrated tree at 3e796ab, staged by git archive with
the archive sha256 verified before building; runbook
discipline as in the P2 window record of the same day
(lock, restart pin, cores untouched, 8080 left down;
restore verified: 8091 / 18098 / 8095 all 200, VRAM
25,707,044,864 B, lock free). Raw logs:
~/gpu-windows-2026-11-30/out3/ on the server.

Baseline gate: teacher-forced 8/8, runner golden PASS.

1. The back-to-back rope check (staging probe
   probe_p1_rope.mojo, written for this window): a
   K-shaped batch rope (batch 6, 2 vectors per row,
   head_dim 128, base 500000) immediately followed by
   a Q-shaped one (batch 6, 32 vectors per row) on the
   layer's private queue with NO synchronize between,
   three trials. Result: K maxdiff vs the host
   rotation 5.9604645e-07, Q maxdiff 6.556511e-07,
   identical on every trial; run-vs-run K and Q
   exactly 0.0. P1ROPE verdict PASS, inside the fp32
   bar (cross-path at or below 1e-5) with room to
   spare. The shape that produced stale-row output
   before the fix is now exact.
2. Batch layer proof on the real file
   (tests/server_proof_wave_e_batch_layer.mojo):
   WAVE_E_BATCH_LAYER_PROOF PASS. Layer 0 (sliding)
   batch 6 rel 2.49e-07, batch 64 rel 4.76e-07;
   layer 3 (global) batch 6 rel 1.65e-07, batch 64
   rel 3.42e-07; cosine at or above 0.9999999997
   everywhere, stored KV rows equal on both paths.
3. Golden prefill+generate leg: the window's baseline
   runner leg, GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK
   1, stream identical to the plain path.
4. Prefill pricing of the per-call buffer creation,
   same day, flags off (per-phase-process timing; see
   the 2026-11-30 card windows note for why): decode
   loop median 27,763 us vs the window-1 baseline's
   27,366 us (+1.4 percent, inside session noise);
   prefill 512 median 16,920 ms vs 16,990 ms; prefill
   1,022 in the same band. The private-buffer cost is
   not measurable at these shapes; no regression
   beyond noise. Verdict: the fix is confirmed on the
   card at fp32 class, output-invisible, and free at
   the measured shapes.
