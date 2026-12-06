# Beat-It Wave 11: the Q5_K head GEMV, re-mapped (2026-12-01)

Standing numbers this wave started from: promoted plain
decode 37.48 tok/s (wave 9), prefill 468.86 at 512 and
409.46 at 1,022 (wave 8, confirmed by waves 9 and 10),
llama's bars at 43.62 plain decode and 839.67 prefill
at the 433-token prompt (head-to-head harness, llama-server /completion,
production Vulkan build; the head-to-head baseline,
bench/mojo-engine-head-to-head-2026-12-01.md; the fork
build's 931.92 at the same 433-token shape is a separate bar, and
llama-bench pp512 for reference reads 995.99 Vulkan /
1150.89 HIP, bench/baseline-session-2026-11-06.md leg
1(a)). Wave 10
landed between this wave's start and its finish; the
lane is rebased on wave 10's head bd2d3c2, and every
number below is measured on the combined tree.

## The order for this wave

Wave 9's decode pricing (bench/mojo-engine-beat-it-
decode9-2026-12-01.md) found the Q5_K head GEMV (the
output projection, 202,048 rows by 6,656, run once per
token) at 673 GB/s, about 70 percent of the card's
roughly 960 GB/s wire, 1,374 us per token, while the
big Q4_K GEMVs run 850 to 946 GB/s. David approved
this wave personally (item 2 of the wave-9 leftover
list, 2026-12-01 23:24 EST): price the head shape,
convict the cause, fix it with one modular change
behind a settings knob and a named dispatch variant,
prove it bit-identical or do not promote it.

## State the wave was found in (finishing pass)

The first builder ended without a report. Its C1
(dc08f9d: the Q5_K VDR variant kernels and the host
proof) and C2 (98acc0a: the head pricing instrument)
were committed and read clean. Its wiring sat
UNCOMMITTED (260 insertions, 12 files) and carried a
defect: generate_main's plain GPU path was never
plumbed, so the runner did not compile (the suite's
gpu_spec_gate failure, read directly from the log).
The finishing pass committed the wiring as C3,
fixed the plumbing as C3b, reconciled the settings
test counts as C3c, rebased the lane onto wave 10's
landed head, and repaired one rebase mishap as C3d
(a scripted conflict heuristic dropped C3b's
generate_main plumbing in the rebase; restored as a
separate commit and grep-audited across the tree).
Wave 10's own push, which its builder left as a
documented remaining step when GitHub egress failed,
was executed by this wave's builder through the
serialized replay path (366 of 366 commits SHA
verified, remote read back at bd2d3c2 by both the
API and git ls-remote; main untouched at b416987).

## The diagnosis: the head shape, priced in isolation

New instrument: tests/server_proof_head_price11.mojo
prices the head shape (202,048 by 6,656, 924,571,648
weight bytes) on synthetic bytes at the real geometry,
with stub arms that separate causes: stream (the wire
ceiling), loads and loads_hoist (the VDR load pattern
with the arithmetic stubbed out, without and with the
header hoist), the production kernels, a Q4_K control
at the same byte count (k1_big), and a small-shape
control (19,968 rows). HEAD_CMP compares every arm's
output bitwise against the VDR kernel's. Run in the
diagnosis window on the lane tree (golden gate PASS
first: TEACHER_FORCED_GPU 8/8), 2026-12-02:

HEAD_PRICE (amortized medians, GB/s at 924,571,648
bytes unless noted):

- stream: 913.34 (1,012.3 us per launch)
- loads: 869.53 (1,063.3 us)
- loads_hoist: 870.84 (1,061.7 us)
- k1_big (Q4_K control, 924,438,528 bytes): 860.42
- hoist_r2: 786.74 (1,175.2 us)
- r2: 779.11 (1,186.7 us)
- vdr (production): 666.21 (1,387.8 us)
- hoist: 666.50 (1,387.2 us)
- base (tuned kernel): 663.20 (1,394.1 us)
- g16: 620.06 (1,491.1 us)
- w32: 487.00 (1,898.5 us)
- vdr_small (19,968 rows, 91,373,568 bytes): 789.88
- hoist_small (same shape): 789.06

HEAD_CMP (mismatches against the VDR reference):

- hoist: 0, maxdiff 0.0
- r2: 0, maxdiff 0.0
- hoist_r2: 0, maxdiff 0.0
- base: 59,959, maxdiff 0.001220703125
- w32: 146,039, maxdiff 0.001220703125
- g16: 155,538, maxdiff 0.00146484375

The convicted cause: the wave was chartered on the
theory that the Q5_K kernel's per-half reload of each
super-block's header and qh word was the cost. The
instrument refutes it twice: the load stubs price the
reload at 0.15 percent (869.53 against 870.84), and
the full hoist kernel, which removes exactly those
reloads, matches the VDR kernel to 0.04 percent
(666.50 against 666.21). The load pattern alone
reaches 869.53 GB/s, so the roughly 200 GB/s between
the loads stub and the full kernel is lost on the
compute and issue side of the VDR kernel's per-row
thread mapping: one row per workgroup, eight groups,
each thread's dot chain too short on independent work
to keep the wavefront fed at this shape. The Q4_K
control at the same byte count runs 860.42, so the
925 MB stream is not the wall; the Q5_K mapping was.
The deficit is also shape-dependent: at 19,968 rows
the VDR kernel already runs 789.88 and the hoist
changes nothing (789.06).

The fix the numbers point at is the 2-row tile (the
K1 family's mapping): each workgroup takes a row
pair, the input-vector loads are shared across the
pair, and every thread carries two independent dot
chains. r2 runs 779.11 GB/s; composing it with the
(now proven free) header hoist gives hoist_r2 at
786.74 GB/s, 90.5 percent of the loads ceiling and
18.1 percent over the production kernel, bit
identical (HEAD_CMP 0). g16 (16 groups) is slower
than production and not bit-identical; it stays an
unpromoted exploration arm in the kernel file, and
its promotion would be a numerics question, not a
wave decision. The residual gap from 786.74 to the
869.53 loads ceiling is named here and not chased:
the remaining suspects are the shuffle reduction and
the group partial merge, both inside the per-row
arithmetic whose order the bit-identity bar freezes.

## The lever taken: hoist_r2, promoted; one wiring defect fixed

- Variant q5k_vdr_hoist (config knob
  MOJO_ENGINE_GEMV_Q5K_HOIST, registry 73 knobs on
  the combined tree) is seeded in the dispatch table
  at decode.gemv / Q5_K / row / b1, identity claimed,
  asked by name only when the VDR route stands. An
  operator who explicitly sets
  MOJO_ENGINE_GEMV_Q5K_HOIST=0 vetoes the promotion
  by name (the _set record in config/kernels.mojo);
  an operator table without the row resolves the
  head exactly as before.
- The launch site (gpu_layer._gemv_u8_buf, reached
  only from the output projection) selects
  q5k_gemv_kernel_vdr_hoist_r2 at even row counts
  and the per-row hoist kernel at odd counts: the
  r2 kernels read and write row pairs
  unconditionally, and both kernels are bit
  identical to the VDR kernel, so the fallback is
  numerically invisible. The head's 202,048 rows
  are even.
- C5, a defect this wave's A/B exposed: the
  host-row logits surface dropped every route flag.
  GpuGlimmerModel.logits called gpu_logits with no
  flags and gpu_logits called gpu_logits_buf with
  none, so the generate loop's and serve path's
  per-token logits ran the head GEMV on the
  unflagged (tuned-kernel) route whatever the
  dispatch resolved, for wave32 and VDR as much as
  for this wave's variant. The resident surface
  (logits_device) already passed them. gpu_logits
  now takes the flags (defaulted, mirroring
  gpu_logits_buf) and GpuGlimmerModel.logits passes
  the model's fields. The first A/B window is the
  evidence: with the dispatch resolved and the
  model field set (the harness prints both), the
  lane arms' logits stage did not move (medians
  1,493 and 1,477 us against the base tree's 1,455
  and 1,453) until C5 landed.

## The proofs

Host suite: green on the rebased tree before the
windows (600 run, 600 passed, run_tests: PASS, both
diag seam passes plus the config probe; log read
directly) and green again on the final tree (600
run, 600 passed, run_tests: PASS, read directly
from the completed log). The final tree's first
suite run caught a real miss of this finishing
pass: the promotion commit had not given the
dispatch pairing walker its q5k_vdr_hoist branch,
and the suite stopped there (unknown seeded
variant) until C6 added it, the same branch every
prior promotion wave carries. One environment incident
is recorded in the wave's status file: a concurrent
lane's suite rewrote the shared fixture
/tmp/tiny_lookup_target.gguf mid-read and failed
one test on the first rebased run; the file passes
6 of 6 standalone on the same tree, and the clean
full run followed.

CPU pair (David's CPU-then-GPU law): the CPU-side
evidence for the promoted arithmetic is the host
proof in tests/test_q5k_gpu_helpers.mojo
(test_block_dot2_matches_block_dot_pair, 9 of 9):
the hoisted dot evaluates exactly the VDR dot's
expression per half, and the r2 mapping reuses the
same per-row dots. A production-shape CPU timing of
the head GEMV alone is not instrumented in the
tree; it is named unpaired here, the same treatment
wave 9 gave its unpaired stages. The GPU pair is
the instrument table above.

Card A/B (second window; base bd2d3c2 against lane
fa7deef, the C5 tree; C6 afterward is test-only):
golden gate PASS on both trees (TEACHER_FORCED_GPU
8/8). Timing13 arms, fresh processes, tokens
identical on every arm ([13796, 26, 1573, 373, 290,
2167, 26899, 1212, 6996, 310, 11698, 341],
golden_first8_match 1 throughout):

- base decode rep 1: 37.42 tok/s (logits median
  1,475 us, step median 25,041 us)
- base decode rep 2: 37.38 tok/s (1,494, 25,045)
- lane decode rep 1: 37.81 tok/s (1,250, 25,033)
- lane decode rep 2: 37.71 tok/s (1,253, 25,029)
- lane opt-out (MOJO_ENGINE_GEMV_Q5K_HOIST=0):
  37.30 tok/s (1,584, 25,011)

End-to-end decode in this window: lane 37.71/37.81
vs base 37.42/37.38 (2 reps per arm), a difference
inside the ~2.4% run-to-run spread prefill2 measured
on identical decode code; the promotion rests on the
instrument table (666.21 to 786.74 GB/s, HEAD_CMP 0)
and the logits-stage medians (1,485 to 1,251 us),
not on the end-to-end delta. The opt-out arm
decomposes the gain honestly: through the host-row
surface the fixed wiring plus the plain VDR kernel
reads 1,584 us, slower than the base tree's
unflagged tuned kernel (about 1,485), so the
wiring fix alone would have cost about 100 us on
this surface; the hoist_r2 kernel pays it back
334 us over. On the resident surface, which was
already flagged, the wave's isolated effect is
the instrument's 666.21 to 786.74 GB/s.

Prefill no-regression spots, both trees at default:
base 470.59 at 512 and 409.62 at 1,022; lane 468.44
and 409.13. Whole-prefill hidden fingerprints (Float64
hidden-row sum + argmax) identical on both trees
at both shapes (369.1010090652853 at 512,
99.85849310085177 at 1,022, every rep). This
proves equality of the sum and argmax only;
per-element identity was not measured. (Wording
narrowed at cycle 3, G022.)

Restore verified after both windows (8091, 18098,
and the glimmer container's 8095 health 200, the
glimmer container up, restart policy restored,
port 8080 down as found and left down, phase lock
free).

## Follow-ons the pricing named (not built)

- The residual head gap: 786.74 GB/s against the
  869.53 loads ceiling. The shuffle reduction and
  the group partial merge are the named suspects;
  both sit inside the bit-frozen per-row arithmetic,
  so any attack there is a new wave with its own
  identity proof, not a tweak.
- The Q6_K down projection's bandwidth class
  (699 to 722 GB/s in wave 9's pricing) is still
  the largest single decode stage and still
  unqueued; it is David's pick.
- On the host-row surface the tuned Q5_K kernel
  beats the plain VDR kernel by about 100 us at
  the head (1,485 against 1,584 medians in this
  window). A tuned-kernel r2 composition is a
  possible successor lever; it would need its own
  identity proof, since the tuned kernel is not
  bit-identical to the VDR kernel (HEAD_CMP base:
  59,959 mismatches).

## Caveats and standing gaps

- The engine-wide OpenTelemetry exporter still
  does not exist; the wave's diagnostics ride
  src/diag.mojo like every wave's. Named gap,
  carried forward, not built here.
- Wave 10's session-level draft rate A/B (its
  spec_time10 leg) remains owed by the wave-10
  lane; it does not block this wave and is not
  discharged here.
- The diagnosis instrument prices synthetic bytes
  at the real geometry, not the model's own
  tensor; HEAD_CMP therefore proves the kernels
  against each other on identical inputs, and the
  end-to-end identity rests on the golden gates
  and the token-identical A/B arms, which passed.
- Both windows ran on 2026-12-02 (UTC) after wave
  10's push landed; the wave's commits are dated
  2026-12-01 in the bench note's name by the
  campaign's convention (the wave was chartered
  and its C1 to C3 written on 2026-12-01 EST).

## Where decode stands

Plain decode at the promoted defaults: 37.71 to
37.81 tok/s (this window), against wave 9's standing
37.48 and 37.51 at the head-to-head baseline; llama's
plain bar stands at 43.62. The head GEMV no longer
runs at 70 percent of the wire: 786.74 GB/s in
isolation, 1,250 us in situ. The remaining named
decode costs are the Q6_K class, the small-stage
launch gaps and the fused-residual norm (the last
is built, CPU-proved, and waiting on David's gate
exception call), and attention at serving depths.
Prefill stands at 468.86 at 512 (wave 8's confirmed
read; this window's spots 468.44 lane, 470.59 base)
against llama's 839.67 (head-to-head harness, 433-token prompt, server timings).
