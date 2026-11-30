# Wave L1-GPU: the lookup source drives the device session (2026-11-30)

## Why this wave exists

Wave L1 built the history lookup DraftSource host-only:
the runner's GPU arm refused it by name
(spec_lookup_device_unsupported) because the device
session's only construction was the device DFlash
speculator. The 2026-11-30 card windows then showed
what that refusal costs: the L1 leg had to run on the
CPU runner arm against the production Glimmer file,
and the CPU forward at 30B on that host costs minutes
per position, so two independent hour-class budgets
(one inside window 5, one standalone rerun) never
reached a single proposal round (filed in
bench/mojo-engine-card-windows-2026-11-30.md, window 5
leg (c)). The lookup had a CPU side and no GPU side,
and at production size the CPU side cannot even
produce a timing number.

On 2026-11-30 David ordered both fixes: make CPU
first, then GPU the standing test pattern, and wire
the lookup onto the GPU. This wave is those two
orders.

## The standing rule (commit a2a83f7)

docs/RULES.md, Verification section, gains David's
standing test pattern dated 2026-11-30: every feature
is proven on the CPU path first, then on the GPU path,
and the pair of numbers is recorded side by side in
the feature's bench note; a feature with only one side
of the pair is not fully proven, and the missing side
is named as owed in the note until its run lands. The
rule also records why the pair matters beyond honesty:
the CPU side is what a model too big for the card
falls back to, so both sides stay measured. This note
is written under that rule, and its verdict section
below is the rule applied to L1 itself.

## What was wired (commit ae71d70)

The seam finding, stated plainly because the wave was
briefed expecting surgery: GpuSpecSession was already
generic over DraftSource. Its round logic (propose,
device KV checkpoint, one capturing verify forward,
the correction walk, rewind, commit) never names
DFlash; the device DFlash speculator was simply the
only source the runner ever constructed for it. The
hard binding was the runner's construction arm, and
only the runner changed:

- spec/gpu_session.mojo: lookup_spec_route, the pure
  arm choice beside gpu_spec_route (gpu_lookup /
  cpu_lookup / plain), and a header note recording
  that the lookup is the session's second source and
  why no generalization was needed.
- runner/generate_main.mojo: _run_gpu_lookup builds
  GpuSpecSession over LookupDraftSource with an empty
  capture list. The source conditions on tokens only,
  so there is nothing to capture for it; its
  note_captures keeps the trait-default ignore. The
  source itself stays on the host by design: its
  search is cheap text work over the committed
  history, and it holds no device state and runs no
  forward. What runs on the card is everything heavy:
  the target, the verify forward through the verify
  GEMV class, the device KV checkpoint/rewind, and
  (greedy) the device argmax finish from Wave P2.
- spec_lookup_device_unsupported is REMOVED. No code
  path raises it any more; the name survives only in
  the historical notes.
- Sampled composition: WIRED. The arm passes
  temperature / top_p / seed through
  GpuSpecSession.from_engine_config exactly as the
  DFlash device arm does; the source's sampled arm
  (one-hot proposal rows, the L1 design) feeds the
  shared rejection walk unchanged. Spec + sampled +
  top_k refuses by the existing shared name
  spec_sampler_top_k_unsupported, applied in the
  lookup branch under the same condition as the
  DFlash branch.
- Load-plan composition: with MOJO_ENGINE_LOAD_PLAN
  on, the arm prices the target through
  plan_for_gpu_model with zero draft figures (the
  source owns no device bytes) and builds at the
  plan's effective context, the plain GPU phases'
  own pattern.
- The CPU lookup arm is byte-identical to L1's
  (greedy, no sampler prints; its session-level
  sampled proof is L1's seed-determinism test).
  Serve is unchanged: serve + either spec flag still
  refuses spec_serve_unsupported at startup. Wiring
  serve was not attempted; the generate runner was
  the brief, and serve's per-request contract is a
  separate surface.

## Host proofs (commit edf8304, plus the card proof in 6e8ed54)

tests/test_gpu_lookup_session_vm.mojo, 7 tests, in
the GPU-SPEC VM style (the device session itself is
card work; these pin everything decidable without a
card):

- the route arms;
- the device creation surface fed the lookup source's
  own facts: every depth the identity proofs run at
  (1 to 4) accepted with the source's max_depth and
  the runner's empty capture list; a depth past
  max_proposals refuses spec_depth_out_of_range
  naming the lookup;
- token identity on the device twins: GpuSpecSession
  is SpecSession with every target call swapped for
  its device twin (statement for statement, per its
  module header), and the source, the walk, and the
  burst rule are the same code on both sessions, so
  the CPU session's stream identity over the tiny
  fixture is the identity the device session
  reproduces. Three prompt shapes token-identical to
  a plain step-loop reference at depths 1 to 4; the
  cycle case engaging (proposed > 0, accepted > 0);
  the guaranteed-silent case at exactly zero
  proposals; sampled seed determinism.

The gfx1100 compile gate passes with the arm in the
runner build: GPU_SPEC_GATE PASS, sidecars unchanged
at 9 (this wave adds no kernels; the gate's runner
build now instantiates the device session over the
lookup source, which is the compile proof the arm
exists for the target).

tests/server_proof_gpu_lookup.mojo (commit 6e8ed54)
is the card proof the window below runs: the runner's
own construction on the two prompts the fixed-prompt
runner cannot express, each leg token-compared
against a phased plain device generate. It compiles
for gfx1100 on this VM and refuses by name there
(gguf_io_error on the server-side path; gpu_no_device
where the file exists but no card does).

Touched surfaces after the wiring commit:
test_gpu_spec_session_vm 6/6, test_spec_lookup_session
6/6, test_serve 27/27, test_config 27/27, new file
7/7. Full suite on the final tree (run_tests.sh, one
procession, log read directly): 471 tests run, 471
passed, 0 failed, run_tests: PASS - exactly the
pre-stated expectation of 464 (the integrated base)
+ 7 (this wave's new file), with WMMA_GATE PASS
(v_wmma count 6) and GPU_SPEC_GATE PASS (kernels 9)
in the same run.

## The pair, side by side (the standing rule applied to L1)

CPU side (from Wave L1's note and the 2026-11-30
card windows filing):

- Identity: token-identical to plain greedy on the
  fixture at depths 1, 2, 3 and the engine-default 4;
  cycle-engagement with proposals and acceptances
  both > 0; guaranteed-silent case at exactly zero
  proposals; sampled sessions seed-deterministic.
- Source-level acceptance on a repeating stream:
  > 0.9 in L1's lockstep unit simulation.
- Production-size timing: NO NUMBER EXISTS, and the
  window record says why: two 3,600 s budgets on the
  real Glimmer file (window 5 leg (c) and its
  standalone rerun) never reached a proposal round;
  the CPU forward costs minutes per position at 30B
  on that host. The CPU side of the pair at
  production size is "cannot be produced in an
  hour-class budget", filed, not estimated.

GPU side: OWED. The window script is the next
section. Until it runs, per the standing rule:

**L1 is not fully proven. The GPU side of its pair
is named here as owed, and the lookup flag stays off
by default.**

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
production Glimmer Q4_K_M file).

1. Baseline: plain GPU generate leg on the integrated
   tree (the window-1 construction), GENERATE_MS and
   TOKENS recorded; this is the same-session plain
   side of every comparison below.
2. Runner lookup leg: MOJO_ENGINE_GPU=1
   MOJO_ENGINE_SPEC_LOOKUP=1 MOJO_ENGINE_DEBUG=1,
   the runner's golden prompt. Bars: exit 0,
   SPEC_DEVICE 1 printed, GOLDEN_FIRST8_MATCH 1,
   TEXT_STRICT_OK 1, TOKENS identical to leg 1's.
   Record SPEC_ROUNDS / SPEC_PROPOSED / SPEC_ACCEPTED
   / SPEC_ACCEPTANCE_RATE (the golden prompt is not
   repetitive; a low or zero proposal count here is
   the honest expectation, not a failure).
3. Proof legs: build and run
   tests/server_proof_gpu_lookup.mojo with
   MOJO_ENGINE_DEBUG=1. Bars: GPU_LOOKUP_PROOF PASS
   (both legs token-identical to their phased plain
   generates; leg A proposed > 0). Record per leg:
   spec_ms vs plain_ms, proposed, accepted, and the
   spec.lookup.propose diag lines (match lengths =
   the hit-rate surface; leg B at 2,100 history
   tokens is the long-history search-cost leg: its
   spec_ms minus its plain_ms prices the host search
   at the default 65,536-token window).
4. Sampled determinism leg: the runner lookup leg of
   step 2 repeated twice at
   MOJO_ENGINE_SAMPLE_TEMPERATURE=0.8
   MOJO_ENGINE_SAMPLE_SEED=424242 (the window-5 S1
   method). Bar: the two 16-token streams identical
   to each other.
5. File the results as a new section in this note:
   the pair completed (CPU numbers from above, GPU
   numbers from the window, side by side), the
   acceptance and hit-rate figures, and the
   search-cost reading; restore verified per the
   RUNBOOK before the filing commit.

## Named refusals after this wave

- spec_lookup_device_unsupported: REMOVED (was L1's
  GPU-arm refusal; the arm now exists).
- spec_lookup_config, spec_lookup_vocab: unchanged
  (the source's own build and sampled-arm refusals).
- spec_serve_unsupported: unchanged, still covers
  serve with the lookup flag (deliberate; see above).
- spec_sampler_top_k_unsupported: now raised by the
  lookup GPU arm as well, same condition and wording
  family as the DFlash arms.
- The session set (spec_depth_out_of_range,
  spec_verify_t_out_of_range, spec_session_state,
  spec_verify_refused, spec_cache_out_of_sync, the
  device cache's gpu_kv_* names) applies to the
  lookup device session unchanged, propagated
  untouched.

## Remaining gaps, by name

- Device execution of the GPU lookup arm: owed, the
  window scripted above. Everything in this note
  about the arm is host proof and compile proof.
- Serve + lookup: still refused by name. Serve's
  per-request session contract is a separate design
  question, not attempted here.
- The CPU runner arm remains greedy-only at the
  runner level (the sampler knobs are honored on the
  GPU arm; the CPU session's sampled composition is
  proven at session level by L1). Wiring the knobs
  into _run_lookup is a small separate change if
  David wants the arms symmetric.
- The long-history search cost on device sessions is
  measured by window leg B; whether the 65,536-token
  window default wants lowering for latency stays a
  measurement question until that leg reads.
