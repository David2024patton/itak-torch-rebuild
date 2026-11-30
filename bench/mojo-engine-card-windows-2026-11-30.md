# Mojo engine card windows, 2026-11-30

Post-integration proof windows for the ten-lane build,
run on the RX 7900 XTX (gfx1100) against the integrated
tree at 3e796ab6c3453a22af83b3cee68d9fec82c1ba43 (host
suite 464/464 PASS). VERIFIED_GPU_EXECUTION for every
GPU leg. The tree was staged by git archive of that
exact commit; the archive sha256
(45f3b59380d97b4c4251998645c3a9a13923e10962450dca9a8818abc3525a27)
and two in-tree file hashes were verified on the server
before any build. Raw logs: ~/gpu-windows-2026-11-30/
on the server (out1/ to out5/ per window, witness logs,
status and restore-verify files).

Every window ran under the runbook: phase lock held
(flock /tmp/itak-phase.lock), deploy-glimmer-llama-1's
restart policy pinned to no before the drain and
restored to unless-stopped after, Cortex core
containers never stopped, tenants drained to about
33 MB VRAM before legs. Host production Glimmer on
port 8080 is down under David's standing order: it was
never started and never gated on, and every window's
restore verified it still down. Every window's restore
verified the same end state: cortex-embed 8091 = 200,
cortex-chat 18098 = 200, container Glimmer 8095 = 200,
restart policy unless-stopped, VRAM back to about
25.71 GB used, phase lock free. The per-lane windows
(P2 re-measure, P1 confirmation, W1 tile A/B) are filed
in their own wave notes; this note carries window 1,
window 5, and two findings that span windows.

## Window 1: baseline re-confirm

Baseline gate: teacher-forced 8/8, runner golden PASS
(GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1), on the
fourth attempt; the first three attempts are the
allocator finding below. Final baseline numbers
(per-phase-process timing, median of 3 reps):

- Decode loop median 27,366 us = 36.54 tok/s (the
  2026-11-29 windows' baseline: 27,549 us, 36.30
  tok/s; consistent).
- Prefill 512 tokens: median 16,990 ms = 30.14 tok/s.
- Prefill 1,022 tokens: median 34,707 ms = 29.45
  tok/s.
- Warm and timed decode phases both golden-matched,
  poison check behaved (flipped token 8 does not
  match).

## Finding: the MAX allocator fragmentation failure is back, and the recorded remedy works

The 2026-11-29 diagnosis (a MAX caching-allocator
placement failure when a process builds a second
model; engine clean, harness at fault; passed on
rerun) fired again, harder: the in-process timing
proof failed at its second model build in three
consecutive window-1 attempts (hipErrorOutOfMemory
from the caching allocator: 21.55 GB chunk, 5.59 GB
in use, largest free block 1.68 GB, a 14.62 MB driver
allocation refused), and the runner's prefill phase
(the second model in its process) hit the same
refusal in two later windows, in each case AFTER the
generate phase had printed its golden verdict, so no
verdict was lost. Single-model processes (teacher
proof, every spec leg, every timing phase after the
split) never failed: 30+ clean runs.

Remedy applied, the one the 2026-11-29 diagnosis
recorded for exactly this case: the timing proof now
runs one phase per process (warm, decode, and one
prefill rep per process at 512 and 1,022; eight
processes, one model build each), and the window
driver assembles the combined log, computing the
prefill medians across the three single-rep processes
(the same median-of-3 statistic). The measured method
inside each phase is unchanged (fresh model per phase
was already the proof's design; the decode phase
keeps its own in-phase warm-up discards). All timing
numbers in the 2026-11-30 windows after window 1's
attempts 1-3 use the split harness and say so. The
runner is product code and was NOT restructured; its
two-phase shape keeps the residual risk, recorded
here: a runner leg can lose its prefill phase to this
failure after reporting its generate verdict.

## Finding: the deep-prefill fingerprint moved between trees; the cause is isolated to the tree, lane bisect owed

The flags-off prefill fingerprint (final-row argmax
and hidden_sum over the timing proof's fixed LCG
bodies) differs between the 2026-11-29 tree (208685a)
and the integrated tree (3e796ab):

- 208685a: argmax 101305 at 512, 108158 at 1,022;
  hidden_sum -390.30575854331255 / +150.06540643796325.
- 3e796ab: argmax 301 at 512, 302 at 1,022;
  hidden_sum +369.1299783010036 / +99.85199800506234,
  identical across windows 1, 3, and 4 and across
  reps.

A discriminator leg in window 5 ran the OLD tree's
own staged timing binary on the same day and card: it
reproduced 101305 / 108158 and the old hidden_sums
bit-for-bit, with matching timings. The difference
therefore lives in the integrated tree's code, not in
the card, the session, or the harness. What did NOT
change: the golden decode stream is bit-identical,
teacher-forced is 8/8, the batch-vs-per-row proof on
the integrated tree agrees at 2.5e-07 class, and all
464 host tests pass. Ruled out by direct checks: the
production file's tensors are only Q4_K (365), F32
(313), Q6_K (52), Q5_K (1), all in the loader's
EXECUTED set whose handling the H4 lane did not
change, so H4's decode-at-load additions cannot be
the cause for this file; src/model/gpu_layer.mojo and
src/kernels/gemm_wmma.mojo are byte-identical between
the two staged trees. Files that DID change and touch
the prefill path: src/gguf/loader.mojo,
src/kernels/dequant.mojo, src/model/gpu_model.mojo,
src/model/gpu_layer_batch.mojo (P1's call sites),
src/gpu/context.mojo (P1's private span). Prime
suspect, unproven: the dequant rework (a shared
helper's rounding would shift deep-prefill readouts
while leaving greedy decode and batch-vs-row
consistency intact, matching every observation). A
lane-boundary bisect on the card is the owed proof;
it is recorded as follow-up work, not silently
absorbed. No correctness gate that exists failed on
the integrated tree.

## Window 5: first exercises

Baseline gate: teacher-forced 8/8, runner golden PASS.

### (a) H2 load plan: PASS, priced figures exact

One generate with MOJO_ENGINE_LOAD_PLAN=1 and
MOJO_ENGINE_DEBUG=1 at the default context (131072),
golden PASS. The plan line emitted twice (generate
and prefill phases), identical both times:

    plan weights=16743567360 kv=3653238784
    prefix_pool=0 draft=0 scratch=536870912
    total=20933677056 budget=24696061952
    headroom=3762384896 context=131072
    draft_cache=0 yields=none

Every figure matches the H2 wave note's filed plan
test numbers exactly (weights 16,743,567,360; KV
3,653,238,784 at context 131,072; scratch envelope
536,870,912; total 20,933,677,056; budget
24,696,061,952; headroom 3,762,384,896).

### (b) H1 loader audit on the production files: PASS

tests/loader_server_proof.mojo with
MOJO_ENGINE_DEBUG=1 on both files. Glimmer: PROOF
DONE, file_len 16,756,683,904, 731 tensors, version
3. Qwen UD3 (UD-Q2_K_XL): PROOF DONE, file_len
12,055,750,048, 866 tensors, version 3. Chat
templates on both files were surfaced as untrusted
and never interpreted (Glimmer 9,992 bytes; Qwen
8,952 bytes). Trailing bytes: the loader emits its
gguf_trailing_bytes diag only when the count is
positive (loader.mojo: trailing_bytes =
file_len - accounted_end, emitted if > 0); neither
file produced the line, so both audit at 0 trailing
bytes under the loader's accounting. For Glimmer the
zero was cross-checked independently: a directory
sum over the file's tensor offsets and sizes totals
16,743,567,360 data bytes, and file_len minus
data_start (13,116,544) minus that sum is exactly 0.

### (c) L1 lookup draft source: NOT COMPLETED on CPU time

The runner's CPU lookup leg (MOJO_ENGINE_SPEC_LOOKUP=1,
MOJO_ENGINE_DEBUG=1) ran the full 60-minute leg
timeout without finishing its 16-token generate: the
CPU forward on this host costs minutes per position
at the production file's size, and the session never
reached a proposal round (zero spec.lookup.propose
lines in the partial log). The repeated-passage
staging proof was stopped minutes in for the same
reason so the window could restore, then rerun
standalone outside the window (CPU-only work needs no
drain) WITHOUT the debug flag, so the measurement is
pure compute: it loaded the model in 14.2 s, printed
its 20-token prompt, and then did not finish the
begin-plus-generate inside a second full 3,600 s
budget either. Two independent hour-class budgets,
with and without diagnostics, were not enough for a
20-token begin plus a 16-token lookup generate at
30B on this host; the CPU forward costs on the order
of minutes per position. The lookup source's
host-side identity proofs from its lane stand; what
remains owed is any acceptance or timing number for
it at production size, and the honest headline is
that the CPU path cannot produce one in an
hour-class budget on this host. The runner's GPU
path refuses lookup by name
(spec_lookup_device_unsupported), so there is no GPU
leg to substitute.

### (d) S1 sampled determinism: PASS

Two generate_device_sampled runs at
MOJO_ENGINE_SAMPLE_TEMPERATURE=0.8,
MOJO_ENGINE_SAMPLE_SEED=424242: SAMPLER_MODE sampled
printed in both, TEXT_STRICT_OK 1, and the two
16-token streams are identical to each other (and
diverge from greedy from position 4, as sampling
should). Seeded determinism holds on device.

### (e) H3 tuned dispatch: PASS, no measurable cost

Timing proof with MOJO_ENGINE_TUNED_DISPATCH=1 and
MOJO_ENGINE_DEBUG=1 vs the same-session manual arm
(MOJO_ENGINE_FUSE_QKV=1 + MOJO_ENGINE_FUSE_QKV_MIXED_V=1
+ MOJO_ENGINE_GEMV_VDR=1):

- Decode loop median: dispatch 26,555 us (37.66
  tok/s); manual 26,490 us (37.75 tok/s). The 65 us
  gap (0.24 percent) is inside session noise: the
  dispatch layer costs nothing measurable.
- The table resolved every exercised key to its
  seeded winner, one hit per process per key:
  decode.qkv Q6_K to fuse_qkv, decode.qkv Q4_K to
  fuse_qkv_mixed_v, decode.gemv Q4_K / Q5_K / Q6_K to
  vdr, decode.ffn_pair to fuse_gate_up,
  prefill.gemm at the 1,022-plus class to wmma.
  dispatch_miss lines: 0. dispatch_loser lines: 0.
- Prefill side effect, reported as designed: the
  table also resolves prefill.gemm to wmma, so the
  dispatch arm's prefill ran the F2 WMMA route
  (16,679 ms at 512; 32,103 ms at 1,022) while the
  manual arm's ran scalar (16,920 / 34,751 ms). The
  decode comparison above is the like-for-like one;
  the prefill difference is the table working as
  seeded, not a hidden change.
- Both arms golden-passed their decode phases
  (verdict OK in both assembled logs).

### Cross-tree discriminator (supports the fingerprint finding)

Filed here because window 5 hosted the leg: the
2026-11-29 tree's staged timing proof, run flags-off
in this window, completed in-process on the first
attempt (verdict OK): decode loop median 27,880 us,
prefill 512 median 16,907 ms, 1,022 median 34,767 ms,
fingerprints 101305 / 108158 with the old hidden_sums,
bit-for-bit as filed on 2026-11-29.

## What these windows did not change

No flag defaults were flipped. The default-on
candidates now holding card evidence are: the W1 wide
tile (about 2x F2 prefill), the QKV pair + VDR decode
combination, FUSE_GATE_UP, PREFILL_WMMA (F2), and the
H3 dispatch table as the delivery mechanism for all
of them at zero measured cost. Those decisions are
David's and are recorded as pending in the handback,
not taken here.
