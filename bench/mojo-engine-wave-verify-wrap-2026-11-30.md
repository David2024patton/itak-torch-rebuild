# Wave VERIFY-WRAP: the device verify forward crosses window wraps (2026-11-30)

## Why this wave exists

The L1-GPU card window (bench/mojo-engine-wave-l1-gpu-
2026-11-30.md, Window A leg 3B) hit a hard engine
boundary on the real Glimmer file: a speculative verify
block at positions 2048..2055 on layer 0 (sliding
window 2048) refused by name, gpu_kv_window_wrapped.
The session's begin() chunks the prompt through the
verify forward in verify-band chunks, so a 2,100-token
history dies inside begin() at the chunk that reaches
the window, before any round runs. A 2,000-token
substitute leg passed; the 2,100-token leg stays owed
until the verify forward crosses wraps. The DFlash
device arm shares the boundary: both sources drive the
same GpuSpecSession, the same capturing device forward,
and the same verify layer step.

This wave removes the boundary from the verify
forward. The diagnosis below was written from the code
before any change; the mechanism and proof sections
follow it.

## Diagnosis (from the code, before the fix)

### Where the name is raised

Three sites raise gpu_kv_window_wrapped on the paths
that matter here:

1. src/spec/gpu_verify.mojo, gpu_layer_step_verify:
   an up-front check, `sliding and start_position +
   batch - 1 >= kind.window`, refusing before any KV
   append. This is the site that fired on leg 3B: its
   message ("verify block positions 2048..2055 would
   wrap its window 2048") is the filed one.
2. src/model/gpu_layer_batch.mojo,
   _attention_batch_tiled_buf: `first_vis != 0`
   refuses with the same name. This is the operative
   guard inside the shared batch attention the verify
   step calls.
3. src/model/gpu_layer_batch.mojo,
   gpu_layer_step_batch_cfg: the same up-front shape
   for the prefill batch step. NOT this wave's target;
   it stays (see "What remains refused, and where").

(A fourth site, gpu_layer.mojo's _attention_device,
is the legacy host-chained step's direct-buffer
launch; it is not on the verify path either.)

### The invariant the refusal protects

The batch attention's contract is: append the WHOLE
block first, then run one attention launch in which
element i reads rows [0, start_position + i + 1) of
the visible-order gather (batch_attention_stored;
_launch_batch_tiled's first_stored argument). The
step loop's semantics are different in one respect:
each position is appended before ITS attention runs,
so position p attends exactly [max(0, p + 1 - W), p]
on a sliding layer with window W.

The two coincide only while no position any block
element attends to has been evicted by the block's
own appends. Appending block [s, s+T) evicts
positions [s - W, s + T - W). Element i attends down
to s + i + 1 - W, so it loses rows exactly when
s + i + 1 - W <= s + T - W - 1, i.e. i <= T - 2:
once the block's appends pass the window, EVERY
element except the last attends to at least one row
the block itself overwrote. Before the wrap
(s + T <= W) nothing is evicted, first_visible stays
0, and the layouts coincide; that is why the Wave D
batch proofs pass and why the guard's condition is
exactly s + T - 1 >= W.

Worked counterexample to the obvious patch (relative
counts against the post-append gather): W = 2048,
s = 2050, T = 2. The step loop gives position 2050
the set [3, 2050] and 2051 the set [4, 2051]. Append
both, and the gather holds [4, 2051]: position 3's
row was overwritten by 2051's append (slot 3).
Relative counts (2050 - 4 + 1 = 2047 rows for element
0) silently drop position 3 from element 0's softmax.
The refusal is not a "the flat store must start at
position 0" layout quirk; it protects the causal
sets themselves.

### Why the brief's candidate (a) cannot compose exactly

Splitting the block into two sub-blocks at the wrap
boundary does not fix it. A sub-block [a, b) attended
after its own appends is exact only if no element's
attended rows are evicted by those appends; past the
wrap that condition reads b <= a + 1 (the last
element is the only one whose full set survives).
The second sub-block of any two-way split has the
same disease as the whole block, one boundary later.
The exact decomposition of a wrapped block under
append-then-attend is per-row. This is a disagreement
with the brief's candidate list, filed with the
derivation above as its evidence; candidate (b)
(extend the verify attention to read wrapped
positions correctly) is the shape that survives, in
the form below.

### What is NOT a barrier

- The KV append itself. DeviceKvCache has wrapped
  its ring since Wave D (slot = position % window,
  slot_position tracks the holder); _kv_append_batch_
  device appends a wrapped block's rows without
  complaint. The refusal fires before the append is
  ever reached.
- Checkpoint / rewind. device_kv_checkpoint_plan
  snapshots, for every windowed layer, the ring slots
  positions [base, base + rows) will overwrite,
  recording each slot's prior holder, and the restore
  indices return exactly the guarded positions at or
  after the keep point. It refuses only when rows
  exceed a layer's window (a slot overwritten twice
  could not be restored from one snapshot). Pinned
  host-side by tests/test_device_kv_checkpoint.mojo
  (test_plan_past_ring_wrap, test_restore_indices_
  span). A verify span is depth + 1 <= 8 against a
  production window of 2048, so rewind accounting is
  exact across a wrap by construction, before and
  after this wave.
- RoPE. Positions are absolute and per-row; the
  verify step's private positions buffer already
  carries start_position + i per row.

## The mechanism

In gpu_layer_step_verify only, a pure predicate
(verify_block_wraps: sliding and start_position +
batch > window) chooses between the two attention
shapes the engine already has:

- Not wrapping (and every global layer): the current
  path, launch for launch - the whole-block append
  (_kv_append_batch_device) and the one batched
  tiled attention (_attention_batch_tiled_buf).
- Wrapping: the step loop's own interleave at the
  append/attention pair. For each row i: append that
  row alone (the batch append's per-element body,
  factored out as _kv_append_one_device), then run
  the resident step's single-row attention
  (attention_device_resident_cfg from
  model/gpu_layer.mojo - the exact launch
  gpu_layer_step_buf uses, over the cache's
  visible-order gather), and place the row into the
  block's attention output. Every other stage of the
  layer step (norms, the verify GEMV projections,
  RoPE, the attention gate, the FFN) stays batched
  over the whole block, unchanged, before and after
  the pair.

Why this is a pure correctness extension, no flag:
the new branch serves only inputs the old code
refused by name; every previously served input takes
the identical code path and produces identical
numbers. The branch's attention numerics are the
reference path's own (the resident step is the
device step loop; its wraparound behavior is already
device-proven element-exact by tests/server_proof_
gpu_kv_wrap.mojo), so token identity against the
step loop is the construction, not an approximation
to be tuned. The sampled and greedy walks consume
the layer step's output unchanged; the session,
the checkpoint discipline, and the burst rule are
untouched.

The honest cost, stated now: past the window, every
spec round's sliding layers take the rows branch, so
deep-position rounds pay step-path attention cost
(per-row launches plus a visible-order gather per
row) instead of one batched launch. They previously
did not run at all. A wrapped BATCH attention kernel
(per-element window offsets over a composed source)
is the performance follow-up; it is not this wave,
and no speed claim is made here.

## What remains refused, and where

- The verify forward raises gpu_kv_window_wrapped
  nowhere after this wave. No case the device cache
  itself accepts (in-order append, inside global
  capacity) remains impossible there, so no new
  refusal name was needed; the brief's narrower-
  refusal clause has nothing to attach to.
- gpu_kv_window_wrapped survives in the batch /
  prefill step (gpu_layer_step_batch_cfg's up-front
  check and _attention_batch_tiled_buf's first_vis
  guard, which the verify path no longer reaches
  for wrapped blocks) and in the legacy host-chained
  _attention_device. Prefill past a window keeps its
  documented fallbacks: the per-row device route
  (MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH raised above
  the prompt length, per gpu_model.forward_rows) and
  the CPU path. Widening prefill is a separate wave's
  question; leg 3B's plain side is run through the
  per-row route in the card script below for exactly
  this reason.
- The session-level span bound is unchanged: a
  verify span wider than the smallest sliding window
  still refuses gpu_kv_checkpoint_bound_exceeds_
  window at checkpoint time. On the production file
  the span is at most 8 against 2048; on a fixture
  whose window is smaller than the span, that
  refusal fires first, by design, on both the CPU
  and device sessions.

## Host proofs (results, read from the run logs)

All in tests/test_verify_wrap.mojo (4 tests, 4 passed,
0 failed, 0 skipped; log read directly):

- test_route_table: PASS. The route boundary is exact
  at start + batch == window (batch) vs window + 1
  (rows), leg 3B's 2048..2055 shape included, global
  layers never wrap.
- test_batch_attention_wrap_signature: PASS. Pre-wrap,
  the batch twin's rows equal the step rows (< 1e-6;
  the construction makes them the same calls). Past
  the wrap, the batch shape's last element still
  equals the step row (< 1e-6) and its first element
  diverges (> 0.1; the uniform-attention expectation
  is exactly 0.5) - the eviction signature, pinned.
- test_session_crossings_greedy: PASS. Prompts of 6,
  9, and 13 tokens, 32 generated (position 44 from the
  longest prompt: wraps at 8, 16, 24, 32, 40 on both
  sliding layers), depths 1, 2, 3, and 4: every stream
  token-identical to the plain step-loop reference,
  the draft proposed in every run, and rewind
  accounting exact after every run (cache position ==
  source committed length == prompt + generated - 1).
- test_session_crossings_sampled: PASS. Depths 2 and
  4 at temperature 0.7: same-seed runs identical,
  accounting exact across the same crossings.

Neighboring files on the modified tree, each run
individually under the suite's own invocation:
test_gpu_verify_vm 4/4 PASS, test_wave_e_batch_vm 5/5
PASS, test_batch_invariance 5/5 PASS,
test_device_kv_checkpoint 6/6 PASS, test_spec_session
5/5 PASS.

Compile gates on the modified tree: GPU_SPEC gate
PASS (9 kernels, target gfx1100, runner build - the
changed verify code compiles for the card); WMMA
disassembly gate PASS (total v_wmma count 6,
unchanged, as expected: this wave touches no WMMA
kernel).

Suite counts. Before: 476 at the base head cf0563e,
by filed arithmetic - the ten-lane integration's full
run (464/464 PASS) plus the L1-GPU lane's 7 (its
note's full run: 471) plus the batch-invariance
lane's 5 (its note's full run at its own base: 469 =
464 + 5); both lanes' test files are in cf0563e's
run_tests.sh list. A baseline full run launched from
this worktree died with its launcher session ten
minutes in, before any verdict; the filed arithmetic
stands as the before-count, labeled as such. After:
480 expected (476 + this file's 4). The full-suite
run on the final tree was launched detached at
filing; its log is ~/workspace/lanes/verify-wrap/
final-suite.log on this machine, and its verdict
belongs to the landing pass, the same settlement the
earlier lanes used when this VM's contention cut
full runs.

## The pair (David's CPU-then-GPU rule)

CPU side: the fixture session proofs in this wave
(the CPU SpecSession IS the step-loop interleave the
device branch mirrors) plus the checkpoint plan's
existing wrap proofs. GPU side: OWED, the card script
below. Until it runs:

**The verify-wrap fix is not fully proven. Its GPU
side is named here as owed, and no flag default
changes.**

## The card window script (exact)

Staging and discipline are the standing RUNBOOK's
(docs/RUNBOOK.md): git archive of the integrated head
carrying this lane, sha256 verified before building;
phase lock held; deploy-glimmer-llama-1 restart
policy pinned to no before drains and restored after;
Cortex core containers never stopped; tenant baseline
is the containers (8091 / 18098 / 8095 = 200); port
8080 stays down as found. Every leg golden-gated
where a golden exists (teacher-forced 8/8,
GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1 on the
production Glimmer Q4_K_M file). Build all binaries
from the staged tree, including the runner and
tests/server_proof_gpu_lookup.mojo.

1. Baseline: plain GPU generate leg on the staged
   tree (the standing window-1 construction),
   GENERATE_MS and TOKENS recorded; teacher-forced
   8/8 first. This is the same-session plain side.
2. Leg 3B as originally scripted: build and run
   tests/server_proof_gpu_lookup.mojo with
   MOJO_ENGINE_DEBUG=1, with ONE change to the
   original script, forced by the batch step's
   surviving wrap refusal (see above): the proof's
   plain side must take the per-row prefill route,
   so run with MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH
   set above 2100 (e.g. 8192). Bars: exit 0 and
   GPU_LOOKUP_PROOF PASS - leg A identical=1 with
   proposed > 0, leg B (2,100-token history)
   identical=1, with per-leg spec_ms / plain_ms,
   proposed, accepted, and the spec.lookup.propose
   diag lines recorded. Leg B's spec side is the
   discharge of the owed leg: its begin() chunks
   cross layer 0's 2,048 window inside the verify
   forward (chunks at 2048..2055 and beyond take the
   rows branch), and its rounds run at committed
   positions past the wrap.
3. Two-wrap leg: the same proof construction at
   4,300 history tokens (a window-local variant of
   the proof with the leg-B prompt length changed to
   4300, labeled as such in its output): begin()
   crosses the window twice (positions 2048 and
   4096), rounds run past the second wrap. Bars:
   identical=1 against the plain side run under the
   same per-row prefill route (MOJO_ENGINE_PREFILL_
   GEMM_MIN_BATCH above 4300). Record the same
   figures as leg 2.
4. DFlash arm spot check (the shared boundary): one
   runner GPU spec leg with MOJO_ENGINE_GPU=1
   MOJO_ENGINE_SPEC_DFLASH=1
   MOJO_ENGINE_SPEC_VERIFY_MIN_T=1 at a prompt long
   enough that begin() crosses the window (the
   runner's golden prompt does not; use the leg-2
   proof's cycle prompt through the runner if its
   construction allows, else record this leg as
   still owed with the reason). Bar: exit 0, stream
   token-identical to the same-session plain leg.
5. File the results as a new section in this note:
   the pair completed (CPU numbers from the host
   proofs, GPU numbers from the window, side by
   side), restore verified per the RUNBOOK before
   the filing commit.

## Remaining gaps, by name

- Device execution of the rows branch: owed, the
  window scripted above. Everything in this note
  about the branch is host proof and compile proof
  until then.
- Prefill / batch path past a window: still refused
  by name in gpu_layer_step_batch_cfg, with the
  per-row and CPU fallbacks documented. Not this
  wave.
- A wrapped batch attention kernel (the performance
  shape for deep-position rounds): not built; the
  rows branch is correctness-first and priced as
  such above.

## Card window results (2026-11-30, the pair completed)

Two passes on the RX 7900 XTX (gfx1100), staged tree =
git archive of the integrated head 73b9f97 (archive
sha256 c6b1ed1c... verified before extraction; the
staged tree's gpu_layer.mojo, gemm_wmma.mojo, and
gpu_verify.mojo hashes verified again on the server
before building). Full RUNBOOK discipline in both
passes: phase lock held; deploy-glimmer-llama-1
restart policy pinned to no before the drain and
restored to unless-stopped after; Cortex core
containers never stopped; tenant baseline is the
containers; port 8080 left DOWN as found, never
started. Witness sampling in both passes saw GPU busy
reach 100%, so every leg is VERIFIED_GPU_EXECUTION.
Restore verified after both passes: 8091 / 18098 /
8095 (container) = 200, 8080 unreachable, policy
unless-stopped, final VRAM 25,707,057,152 B (pass 1)
and 25,706,979,328 B (pass 2), phase lock FREE.

Baseline gate, both passes: teacher-forced
TEACHER_FORCED_GPU 8/8, runner golden
GOLDEN_FIRST8_MATCH 1 + TEXT_STRICT_OK 1, TOKENS
[13796, 26, 1573, 373, 290, 2167, 26899, 1212, 6996,
310, 11698, 341, 290, 2167, 26899, 1212]; GENERATE_MS
780 (pass 1) and 816 (pass 2).

### Script leg 2 (leg 3B): the script's env knob does not reach the proof - filed disagreement, then discharged

As scripted (MOJO_ENGINE_DEBUG=1,
MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH=8192), leg A
passed: identical=1, proposed=12, accepted=12,
spec_ms=15682, plain_ms=12317. Leg B's SPEC side then
did the thing this wave exists for: begin() ingested
the 2,100-token prompt through the verify forward
(the diag record shows begin prompt=2100 completing,
where the pre-fix tree refused the chunk at
2048..2055), and three rounds ran at committed
positions past the wrap (round bases 2100 / 2105 /
2111; spec.lookup.propose match=8 in every round;
proposed 4 + 5 + 3 = 12). The proof then died on its
PLAIN side: generate_device's prefill took the batch
route and gpu_layer_step_batch_cfg refused by name,
"gpu_kv_window_wrapped: layer 0 batch positions
0..2099 would wrap its window 2048; the CPU path is
the fallback beyond the window (Wave C limit)" -
proof exit 2, leg B's verdict line never printed.

Root cause, read from the staged code: the proof
builds both of its models through
GpuGlimmerModel.open(path, context_len, budget),
whose routing knobs (prefill_gemm_min_batch and
friends) take their compiled defaults (2 / 16); the
docstring on open() says the runner hands in
EngineConfig's values, but the proof's 3-argument
form cannot. So the script's instruction "run with
MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH set above 2100"
changes nothing inside this proof: its plain model
routes 2,100 >= 2 and >= 16 into prefill_batch. The
script's INTENT is unambiguous (the plain side takes
the per-row route), so pass 2 executed it through a
window-local variant of the proof whose plain model
is built through the explicit constructor with
prefill_gemm_min_batch=1000000 - the bisect
step-arm's value, the same construction the
fingerprint proof uses. The variant's spec side is
byte-identical to the repo proof; the variant lives
only in the window staging.

Pass 2 verdict: GPU_LOOKUP_PROOF PASS. Leg A
identical=1, proposed=12, accepted=12, spec_ms=16369,
plain_ms=12395. Leg B (2,100-token history)
identical=1, proposed=12, accepted=12, spec_ms=49914,
plain_ms=99337. Leg 3B is DISCHARGED: the verify
forward crosses layer 0's 2,048 window on the real
file, the speculative stream is token-identical to
the per-row plain stream, and the lookup proposes
and accepts at the long history (match=8, the cap,
in every round). The spec side's 49.9 s against the
per-row plain side's 99.3 s is recorded as the filed
pair figure; both include one model build each, so
it is a session figure, not a decode-rate claim.

### Script leg 3 (two-wrap, 4,300 history tokens): PASS

The RR variant at 4,300 history tokens (context
8,192, labeled in its output): GPU_LOOKUP_PROOF
PASS. Leg A identical=1, proposed=12, accepted=12,
spec_ms=15839, plain_ms=12595. Leg B identical=1,
proposed=12, accepted=12, spec_ms=125659,
plain_ms=205992. begin() crossed the window twice
(positions 2048 and 4096) and rounds ran past the
second wrap, token-identical to the plain side
throughout.

### Script leg 4 (DFlash arm spot check): STILL OWED

Per the script's own bar. The runner's prompt is the
compile-time fixed golden prompt (PROMPT_TEXT in
src/runner/generate_main.mojo, "The capital of
France is"); the runner has no env or CLI prompt
input, so a prompt long enough for begin() to cross
the window cannot be driven through the runner as
built, and the leg-2 proof's cycle prompt cannot be
substituted without changing the runner itself -
outside a window-local proof. The shared boundary is
exercised on device by legs 2 and 3 above through
the lookup source (both sources drive the same
GpuSpecSession and the same verify forward); the
DFlash source's own pass over the wrap stays owed
until the runner can take a long prompt or a
DFlash-shaped proof exists.

### The pair, side by side (David's CPU-then-GPU rule)

CPU side (this wave's host proofs): route boundary
exact at the window; the eviction signature pinned;
fixture sessions token-identical to the step-loop
reference across five wraps at depths 1-4, greedy
and sampled; rewind accounting exact. GPU side (this
window, the real Glimmer file): begin() and rounds
cross the 2,048 window at 2,100 history and twice at
4,300 history, streams token-identical to the plain
device generate, 12 of 12 proposed tokens accepted
at both depths. **The verify-wrap fix is now fully
proven, CPU and GPU. No flag default changes** (the
fix has no flag; it is a pure correctness extension,
as designed).

Remaining gaps after this window, by name: the
DFlash arm spot check past the window (above);
prefill / batch path past a window still refused by
name in gpu_layer_step_batch_cfg - this window's leg
B plain side is the refusal's latest device record,
and the per-row route remains its documented
fallback; a wrapped batch attention kernel (the
performance shape for deep-position rounds) still
not built.

Raw records: server ~/gpu-wrap-window-2026-11-30/
(window_status.txt, window2_status.txt, out/,
out2/, witness.log, witness2.log, predrain*.txt,
restore-verify*.txt, build logs, drivers, and the
window-local proof variants). Drivers and variants
also kept locally at ~/workspace/lanes/
card-window-verify-wrap/.
