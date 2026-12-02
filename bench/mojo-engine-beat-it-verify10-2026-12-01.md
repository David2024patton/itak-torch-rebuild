# Beat-It Wave 10: the resident verify forward (2026-12-01)

## The order

David's beat-it order (2026-11-30): price the leader, take it with
one modular change behind the settings file and the dispatch
table, prove it on the card, file it. Wave 6 made the batched
prefill device-resident and deliberately left the speculative
verify forward host-chained; wave 7 batched the prefill's KV
append and deliberately left the verify forward's append call
site on the per-row route. The head-to-head baseline
(bench/mojo-engine-head-to-head-2026-12-01.md) priced what that
cost: the engine's draft path ran 2.89 tok/s effective on its
proof shape against plain decode's 19.2 tok/s on the same shape,
because the verify forward crossed between host and device layer
by layer. Wave 10 removes both scopings: the verify forward is
resident end to end.

## The re-price (before building)

New instrument tests/server_proof_verify_price10.mojo prices one
full verify round on the real Glimmer file (T=5 verify rows at a
1,024-token prefilled base, promoted defaults) and the stages
inside it, on the production entry points, so the same file
prices both trees and both routes. Two card windows (below)
agree within noise; the figures here are the second window's.

Whole-round wall, one verify forward:

| arm | wall (us) |
| --- | --- |
| base tree (wave 9 head, host-chained) | 102,631 |
| lane tree, resident (promoted default) | 99,249 |
| lane tree, named opt-out (host-chained) | 102,510 |

Stage table (lane tree; the host-route stages and their device
counterparts are both priced):

| stage | host route (us) | device route (us) |
| --- | --- | --- |
| verify embedding, 5 rows | 200 (per-token host loop) | 17 (one gather launch) |
| embedding norm | 111 | 11 |
| one hidden upload + download pair | 55 | n/a (no crossing) |
| one layer step, layer 0 (sliding) | 1,953 | (the step itself) |
| one layer step, layer 3 (global) | 1,929 | (the step itself) |
| KV append, 5 rows, one layer | 30 (per-row) | 7 (batched) |
| verify attention inside the step, layer 0 | 777 | (same kernel) |
| verify attention inside the step, layer 3 | 564 | (same kernel) |
| Q projection GEMV, layer 0 | 11 | (same kernel) |
| gate projection GEMV, layer 3 | 274 | (same kernel) |
| logits finish + argmax (host wrapper) | 3,399 | (buffer form priced by the wall) |

CPU twins (the CPU-then-GPU law; the twins are correctness
references and run five orders below the card, as filed in every
wave): Q projection twin 76,683 us against the device's 11; gate
projection twin 6,118,440 us against the device's 274. Unpaired
stages, named: the resident step's internal device phases have
no CPU twins of their own (the CPU verify forward is the pairing
reference for the whole step, exercised by the resident proof's
leg A against the host step, not priced stage by stage), and the
logits finish's CPU counterpart (the host sampler path) is not
separately priced by this instrument.

Reconciliation: embedding 200 + norm 111 + 52 layer steps at the
two measured steps' average (~1,941) + logits 3,399 comes to
~104.6 ms against the measured 102.6 ms host wall, within about
2 percent (the steps are priced on a warmed scratch cache; the
wall runs the production caches).

The price's verdict, stated plainly: the host crossings cost
about 55 us per layer, about 2.9 ms per round, and residency
removes almost exactly that (3.4 ms measured between the lane
arms). The round's dominant cost was never the crossings; it is
the layer compute itself, about 1.94 ms per layer step at T=5,
of which the verify attention over the stored span is 0.56 to
0.78 ms per layer at 1,024 stored. Wave 10 pays the structural
debt waves 6 and 7 named, and it is worth its measured ~3
percent of the round; the draft path's remaining distance lives
in the verify attention at depth and the T-row projection
prices, the same family wave 9 filed for plain decode. Anyone
quoting this wave as the draft path's arrival should read the
session-timing section below first.

## The lever

Three commits, then the instruments, then two fixes the
instruments forced (all on lane/beat-it-verify10):

- C1 (aea3313): the knob. MOJO_ENGINE_SPEC_VERIFY_RESIDENT joins
  src/config/spec.mojo (SpecKnobs.verify_resident with the
  verify_resident_set record, the established _set pattern) and
  the settings registry (71 to 72 knobs; 48 behavior, 24
  memory), so the settings file and the effective record carry
  it like every other knob.
- C2 (0f42d75): the dispatch row. Variant verify_resident at the
  new site spec.verify_residency (tensor type any, shape any,
  batch class b2_11), seeded selectable with the bit-identity
  claim cited to this note; EffectiveFlags.verify_resident;
  apply_dispatch asks for the variant BY NAME once unless an
  explicit MOJO_ENGINE_SPEC_VERIFY_RESIDENT=0 stands, which is
  the named opt-out and reads the host-chained route back
  exactly. The proven-set test gains the flag and its 25th
  decision.
- C3 (7ea3b25): the residency. spec/gpu_verify.mojo's layer step
  is factored into gpu_layer_step_verify_buf (device buffers in
  and out, statement-for-statement the host step's launches)
  with the original host step kept as a wrapper of identical
  signature and validation order; on the no-wrap branch the
  buffer step passes wave 7's batched append through
  (append_batched), and the wrap rows route is unchanged. The
  logits finish is factored the same way. The model's resident
  capturing core mirrors wave 6's prefill residency: one device
  gather for the verify embeddings, the device-side embedding
  norm, the layer chain on buffers, captures staged on device
  with one download, buffer finishes throughout. Both public
  capturing forwards branch on the model's verify_resident
  field; the host branch is the pre-wave code untouched.
  Runners thread the resolved flag through every construction.
- C4 (f064a77): the two instruments,
  tests/server_proof_verify_price10.mojo and
  tests/server_proof_verify_resident.mojo. Disclosure: the
  wave's first builder left both files uncommitted and never
  compiled; the finishing pass found and fixed four compile
  defects in them (a bitcast spelling this toolchain does not
  have, a tuple taken as a bare list, a tuple-element transfer,
  and a missing batch argument), each fixed to the tree's own
  idioms and disclosed in the commit.
- C5 (8d4cf91): a pre-existing engine defect the instruments
  exposed, in src/gpu/scratch.mojo (in the tree since Wave F,
  untouched by C1 to C4). ScratchPool.release grew its free
  lists to the class table's length BEFORE booking the release;
  booking a release for a size the pool never acquired (the
  module header's documented foreign-buffer case) registers a
  new class whose index the not-yet-grown free lists cannot
  hold, and the release traps (index 6 out of bounds, valid 0
  to 5). Plain decode never releases a seventh distinct size
  class foreign-first, so it slept until the verify chains' row
  sizes hit it; on the card it trapped every verify diagnosis
  run on BOTH trees. The fix moves the growth inside the
  booking's success branch; no counter, class, or reuse
  behavior changes on any path that worked before, and acquire
  is unchanged and provably safe. The host suite covers only the
  pool's host state, not the device wrapper, so the regression
  proof is the card window itself: the same runs that trapped
  before complete after, on both trees. The base tree received
  the fixed scratch.mojo as a disclosed window overlay
  (sha-checked on both staged trees) so its diagnosis legs
  could run at all.
- C6 (54ca6bd): the resident proof's plain reference steps per
  row. The first full proof run passed legs A and B exactly and
  leg C's 20-token leg, then died in the 2,100-token leg: the
  plain reference ran generate_device at its default prefill
  routing, and the batched prefill route refuses any prompt
  past the 2,048 sliding window by design
  (gpu_kv_window_wrapped from gpu_layer_step_batch_cfg), on
  both trees. That refusal is a pre-existing engine boundary,
  not a wave-10 defect; the reference now opens its model with
  both batch minimums unreachable, so its prefill takes the
  per-row step loop, plain serving's own route, which steps
  past the window through the resident step. The batch-vs-step
  regression leg in the standing proof set covers the two
  routes' agreement inside the window.

## The proofs

Host suite: 596 run, 596 passed, 0 failed on the final tree
(54ca6bd), run under the wave-9 invocation (the pixi bin
directory on PATH under pixi run); the same count passed on the
C5 tree before C6 (C6 touches only the proof harness, which the
suite does not compile).

Card windows (RX 7900 XTX, RUNBOOK discipline: phase lock,
git-archive staging with sha256 verification of every staged
file, drain of the runbook tenants only, golden gate before any
leg is trusted, restore verified after every window: 8091,
18098, and the glimmer container's 8095 answering 200, port
8080 down as found and left down, VRAM back in the as-found
band, phase lock free; the translator probe was never touched).
Four windows ran: the first aborted before any drain on a
staging defect of the window itself (the base tree predates the
knob, so the base price overlay referenced a field it does not
have; fixed by a base overlay identical to the lane harness
except the two verify_resident references, compile-verified
against the extracted base tree); the second exposed the C5
scratch defect on both trees; the third ran the price legs and
the resident proof through leg C's first wrap attempt (the C6
finding); the fourth is the proof window of record:

- Golden gate PASS on both trees (TEACHER_FORCED_GPU 8/8).
- Resident proof PASS (tests/server_proof_verify_resident
  .mojo): leg A, the buffer step against the host step on
  identical inputs and scratch caches at layers 0 and 3, two
  chained steps each, all exact, the batched append engaged;
  leg B, the whole capturing forward in both modes after a
  1,024-token prefill: identical=1, logits FNV-1a
  12441504458598297106 and captures FNV-1a 1274263417256625840
  in both modes (and the same hashes in the third window: the
  forward is deterministic across windows); leg C, the
  speculative session end to end in both modes against the
  plain reference at three histories: 20 tokens identical=1,
  2,100 tokens (one window wrap) identical=1, 4,300 tokens
  (two wraps, context 8192) identical=1, proposed and accepted
  counts matching across modes on every leg (12 proposed, 12
  accepted on each).
- Price legs: the re-price table above; the lane opt-out arm's
  wall (102,510) reads the base tree's route back (102,631)
  within noise, attributing the resident delta to the route
  alone.
- Plain decode spots (timing13): lane 37.32 and 37.23 tok/s,
  base 37.27, against the standing 37.48; inside the wave-9
  window's own spread (its base read 37.31 and 37.12), tokens
  identical on every arm, golden first-8 match everywhere. The
  wave touches no plain decode path; no regression is claimed
  or hidden.
- Prefill spots: lane 467.15 tok/s at 512 and 409.62 at 1,022
  against the standing 468.86 and 409.46; whole-prefill hidden
  fingerprints bit-identical at both shapes (369.1010090652853
  at 512, 99.85849310085177 at 1,022) on both trees.

## Session timing: the owed leg, named

The brief for this wave asked for the draft path's effective
rate before and after, resident against opt-out, on the proof
shape. That A/B is NOT in this filing, and the reason is filed
here rather than smoothed over. The first timing overlay drove
one session with repeated generate() calls; the first call
completed (lane tree, history 20: 16 tokens in 209,563 us, 12
proposed and 12 accepted), and the second call opened a round
whose draft proposed nothing, whose verify block is therefore
one token, and which the session refused BY NAME
(spec_verify_t_out_of_range: verify T 1 is outside the
configured range [2, 8]). The refusal is the session's own
contract working as designed; the proven drive pattern, in the
lookup proof, the resident proof, and the serve runner, is one
generate() per session. The rewritten overlay (a fresh session
per rep, rep 1 warmup and rep 2 timed under the Wave C timing
protocol, arms resolved exactly as production resolves them) is
written and compile-verified against both trees, and its window
was staged and ready when the Tailscale tunnel to the server
went down (connection timeouts on every attempt from about
05:15 UTC onward; the server itself had been verified healthy,
tenants restored, minutes earlier at the fourth window's
restore). The one figure in hand, 76.4 tok/s effective for that
single warmup-tainted first call at history 20, is recorded as
an anecdote, not a result: no base arm, no opt-out arm, no
median. This filing will be amended with the session A/B when
the follow-up window runs; the wave's correctness landing does
not depend on it, and its price table above already bounds what
residency alone can give the draft path (about 3 percent of the
verify round at this shape).

## Follow-ons named by this wave's pricing

- The verify attention at depth: 0.56 to 0.78 ms per layer at
  1,024 stored and T=5, inside a 1.94 ms layer step. It is the
  draft path's largest single stage and the plain decode
  attention's sibling (wave 9 filed 322 to 348 us per layer at
  512 stored for T=1). Any restructure that regroups its
  summation is the numerics question already on David's desk
  from wave 7; this wave priced it again and built nothing.
- The session's T=1 refusal at a repeated-generate boundary is
  a serve-layer contract question (whether a zero-proposal
  round should verify its single pending token under a lowered
  minimum or step plainly), not a wave-10 defect; it is named
  here for the serve work, not fixed here.
- The batched prefill's window refusal past 2,048 tokens is
  pre-existing on both trees: plain generate_device cannot
  serve a prompt longer than the sliding window at the default
  routing. Whether prefill() should fall back to the step loop
  for such prompts is a product question for David, surfaced by
  this wave's proof, not decided by it.
- The engine-wide OpenTelemetry exporter still does not exist;
  like waves 7 to 9, this wave routes its diagnostics through
  src/diag.mojo and carries the gap by name.

## Process caveats

- The wave's first builder ended without filing a report. The
  finishing pass verified C1 to C3 by reading them in full
  (they were correct as designed), found the two instruments
  uncommitted and never compiled, and finished the wave from
  there. Every number in this filing was read from the server
  window logs by the finishing pass, not taken from any
  handback.
- The C5 scratch fix is an engine change outside the wave's
  lever, landed inside the wave because the wave's instruments
  cannot run without it and the defect blocks every verify
  diagnosis on the shipping tree. It is disclosed here and in
  its commit, and the base tree's window overlay of the same
  fix is disclosed above.
