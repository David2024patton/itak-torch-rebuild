# Deep-prefill fingerprint bisect (2026-11-30)

VERDICT: the fingerprint move filed in
bench/mojo-engine-card-windows-2026-11-30.md is a
CORRECTNESS FIX, not a regression. The pre-integration
batch prefill was silently wrong at deep shapes. Lane
P1's rope fix made it right.

Convicted commit: 399aec8395b4c46a2891692742def331d9800b54
("P1 item 2 (batch path): _rope_buf_batch ropes through
the private span"), lane P1 (rope race fix), the second
of its four commits. One functional line: in
src/model/gpu_layer_batch.mojo, _rope_buf_batch took
its RoPE positions buffer from
GpuRuntime.rope_positions_span_private instead of the
runtime's shared span, GpuRuntime.rope_positions_span.

## Method

Two card sessions on the RX 7900 XTX (gfx1100), full
runbook discipline (phase lock, deploy-glimmer-llama-1
restart pinned to no before the drain and restored to
unless-stopped after, Cortex core containers never
stopped, tenant baseline 8091/18098/8095 = 200, port
8080 left DOWN as found, restore verified after each
session: 8091/18098/8095 = 200, 8080 unreachable,
policy unless-stopped, final VRAM 25,707,053,056 B
(session 1) and 25,707,065,344 B (session 2), phase
lock FREE; witness sampling saw GPU busy reach 100%
in both sessions, so every leg is
VERIFIED_GPU_EXECUTION).

Each tree was staged by git archive of the
mojo-engine subtree with its sha256 verified on the
server before extraction. The fingerprint harness is
a bisect-local proof
(tests/server_proof_bisect_fingerprint.mojo in the
bisect staging only): it mirrors the windows'
timing3 _build and _prefill_once exactly (LCG tokens,
seed 987654321; model.prefill over the batch; logits
over the final hidden row; greedy argmax; Float64 sum
over the final hidden row; context 4096; the six
experiment flags literal False), one model build per
process, phase from MOJO_ENGINE_TIMING_PHASE
(prefill512 | prefill1022). It exists because the
windows' timing proofs import the H3 dispatch table
and cannot compile on pre-H3 trees. Cross-check: at
the H3 boundary tree (3e796ab) this harness reproduced
the windows' filed fingerprint bit-for-bit (below),
so the harness substitution does not move the number.

Every staged tree passed the golden gate before its
fingerprint was trusted: teacher-forced
TEACHER_FORCED_GPU 8/8 and the runner's
GOLDEN_FIRST8_MATCH 1 + TEXT_STRICT_OK 1 (14 of 14
trees, both sessions). All builds clean
(tf/runner/fp exit 0, 14 of 14).

## Boundary results (batch route, flags off)

OLD = argmax 101305 / 108158, hidden_sum
-390.30575854331255 / +150.06540643796325 (512 / 1022).
NEW = argmax 301 / 302, hidden_sum
+369.1299783010036 / +99.85199800506234.

| tree | commit | fingerprint |
| --- | --- | --- |
| pre-ten-lane base | 88602db803a0bab5d7bfe54bc9693b6a905cc92d | OLD |
| H1 boundary | 873fcde8b1e0baf4948f0fddf7174e52c5c86eab | OLD |
| H4 boundary | 29180ca822b754f2f36297be2edfca373170394b | OLD |
| H2 boundary | f6a27c4e3b05aad19a4d657163babf9684a837ab | OLD |
| H5 boundary (incl. repair e55064a) | e55064a2388cdee98ce82be982714894206ff0c7 | OLD |
| P1 item 1 | 1c61fff0d498697428ca0369bf3ad2a7f7f0342f | OLD |
| P1 item 2 | 399aec8395b4c46a2891692742def331d9800b54 | NEW |
| P1 boundary | 4827397b721bbee97502a69addf492ca61d34954 | NEW |
| P2 boundary | 6ad71f978768ca644a9b61d887a7172d2744b37c | NEW |
| L1 boundary | 658bcf098f0ca32190936b0f26d26eee3ec89c9e | NEW |
| W1 boundary (incl. repair e3ca628) | e3ca628fd6888a88d397e34f6dfd0a74b4e1cd72 | NEW |
| S1 boundary (incl. repair 3197ca6) | 3197ca671de32ea745c51947a275b4ec87d9ea14 | NEW |
| H3 boundary (ten-lane head) | 3e796ab6c3453a22af83b3cee68d9fec82c1ba43 | NEW |

The H4 boundary reading OLD clears the filed prime
suspect (src/kernels/dequant.mojo) by direct
execution: H4's dequant append, loader sizing, and
decode-at-load wiring do not move the fingerprint on
this file. (Host analysis agreed: the dequant change
is append-only after line 214, and H4's
decode-at-load set does not include Q4_K, Q5_K, Q6_K,
F32, or F16, the only types in the Glimmer file.)

Session note: in session 1 the B0BASE and H1 legs
were skipped by an archive-upload race (the driver
started while their archives were still copying;
sha256 verification caught both and refused to run
them). Both were run properly in session 2 and read
OLD, completing the table.

## Mechanism tests

Swap test (the direct test): the 399aec8 tree with
the single call in _rope_buf_batch reverted to
rt.rope_positions_span (the shared span still exists
at that commit; nothing else changed) reproduced the
OLD fingerprint bit-for-bit at both shapes. The
buffer source is the sole trigger.

Step-arm reference (which side is correct): the same
proof with MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH=1000000,
which routes prefill() to the per-row resident step
loop (the golden-proven decode machinery;
src/model/gpu_layer.mojo is byte-identical between
the old and new trees):

- H5 tree step arm: argmax 301 / 302, hidden_sum
  +369.1259663347155 / +99.85270554199815.
- P1 tree step arm: identical, bit-for-bit.

The NEW batch fingerprint agrees with the step
reference to rounding class: argmax equal at both
shapes, hidden_sum within 0.0040 (512) and 0.0007
(1022), the same class as the host batch-invariance
bound. The OLD batch fingerprint disagrees with its
own tree's step reference by 759.43 (512) and 50.21
(1022) of hidden_sum and in argmax at both shapes.

## Mechanism (evidence, then inference)

Evidence:

1. The two span fills write the identical sequence.
   P1 item 1 factored the shared fill's inline
   expression into the pure rope_span_position
   (start + v // per) and made both fills delegate
   to it; item 1's tree still reads OLD. Content
   definition is not the difference.
2. The only difference at the convicted commit is
   which device buffer the batch rope kernels read:
   one shared buffer refilled in place before every
   rope call, versus a fresh private buffer per call,
   written once and never refilled.
3. The shared span's design premise never held in
   the batch step: its docs claim one fill per
   prefill because "every layer's two rope launches
   share one key", but the K call's key carries
   per = kv_heads and the Q call's per = q_heads
   (call sites in gpu_layer_step_batch_cfg), so the
   key alternated on every call and the buffer was
   refilled back to back for the whole prefill.
4. The stale-read hazard of exactly this sharing was
   already device-proven in the GPU-SPEC windows
   (defect 3a in bench/mojo-engine-wave-gpu-spec-
   2026-11-29.md): a rope kernel read the shared
   span's PREVIOUS fill when its refill copy had not
   landed, and a queue synchronize between the calls
   made the path exact. The verify path was moved to
   private buffers there; the batch path was left on
   the shared span under the recorded assumption that
   its cadence had never lost the race. That
   assumption is what this bisect falsifies at deep
   prefill shapes.
5. The wrong result is deterministic: the OLD
   fingerprint is bit-identical across the windows'
   timing3 harness (three windows), this bisect's
   harness, the swap tree, and two separate days.

Inference (labeled, not measured): at 512/1022-token
batch cadence the refill copy apparently lands after
the queued rope kernel systematically, so each kernel
consistently consumed the preceding fill (for the
alternating K/Q pattern, positions laid out with the
other call's per, or the previous layer's fill). The
exact fill each kernel read was not instrumented;
the verdict does not depend on it.

## Why no gate caught it

Golden decode runs the per-row step path, not the
batch span. The host batch-invariance harness
compares CPU twins, where span fills are synchronous
host writes and the defect cannot exist. No device
gate compared deep batch prefill against the step
reference until the step-arm legs above. The
windows' batch-vs-row device check compared the two
integrated-tree arms against each other (both
post-P1), never against the pre-P1 batch path.

## Correctness verdict

The integrated tree's deep-prefill output is the
correct one (agrees with the step reference). The
pre-P1 batch prefill, which includes every tree up
to and including the GPU draft/verify port
(88602db), computed deep prefill with stale RoPE
positions and was silently wrong at these shapes;
its filed timing numbers stand (timing is unaffected
by which positions were read), but any deep-prefill
hidden-state or logits evidence gathered on the
batch route before P1 should be re-read with this
note attached. Decode (step route) evidence is
unaffected: the step path never used the shared
span, and its fingerprint is bit-identical across
the boundary.

Follow-up owed (not run here): a device regression
leg that pins batch prefill against the step
reference at a deep shape, so a future span or
positions change cannot silently move the batch
route again. The host suite cannot hold this gate;
it belongs with the card-window proof set.

Raw records: server ~/gpu-bisect-2026-11-30/
(status.txt, status2.txt, out/, out2/, witness.log,
witness2.log, restore-verify.txt,
restore-verify2.txt). Bisect staging, proof source,
and drivers: ~/workspace/lanes/
prefill-bisect-2026-11-30/ (local).

## Regression leg: first recorded run (2026-11-30)

The follow-up owed above is now a standing leg, and
its first run is recorded here. Construction: the
bisect's own fingerprint proof
(server_proof_bisect_fingerprint.mojo, staged into
the tree for the window), one model build per
process, on the integrated tree at 73b9f97 (the
VERIFY-WRAP landing; the wrap lane touched no
prefill code). Batch route = the proof's default
routing; step reference = the same proof with
MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH=1000000. Run
inside the VERIFY-WRAP card window (full runbook
discipline; restore verified: 8091 / 18098 / 8095 =
200, 8080 down as found, policy unless-stopped,
final VRAM 25,707,057,152 B, phase lock FREE;
witness GPU busy reached 100%, so
VERIFIED_GPU_EXECUTION). Baseline gate for the
window: teacher-forced 8/8 and runner golden PASS
before any leg was trusted.

Results, read from the leg logs:

| shape | route | argmax | hidden_sum |
| --- | --- | --- | --- |
| 512 | batch | 301 | +369.1299783010036 |
| 512 | step | 301 | +369.1259663347155 |
| 1022 | batch | 302 | +99.85199800506234 |
| 1022 | step | 302 | +99.85270554199815 |

Argmax equal at both shapes. hidden_sum differences:
0.004012 at 512 and 0.000708 at 1022 - inside the
recorded rounding class (bars set at 0.0041 / 0.0008
from this note's own step-arm readings). Verdict:
PASS. Both arms reproduce this note's boundary
readings bit-for-bit (the batch arm the NEW
fingerprint, the step arm the H5/P1 step reference),
so the leg pins the batch route to the step
reference exactly where the pre-P1 defect lived.

Standing status: this leg joins the card-proof set
for future trees. Any future span, positions, or
prefill-routing change runs it at both shapes before
its window's other legs are trusted; a failure is a
stop, not a footnote. Raw records: server
~/gpu-wrap-window-2026-11-30/ (out/fp512_batch.log,
fp512_rows.log, fp1022_batch.log, fp1022_rows.log,
window_status.txt, witness.log, restore-verify.txt).
