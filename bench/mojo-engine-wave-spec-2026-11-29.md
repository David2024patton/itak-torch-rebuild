# Mojo engine Wave PL-SPEC: speculative decoding, DFlash
# first build (VM landing; card execution pending)

Date: 2026-11-29. Branch `lane/spec-dflash` off
`mojo-max-engine` at ddd2255, engine version 1.07
(unchanged; the wave adds a flag-gated speculative path,
default OFF, no contract change). Landed one feature per
commit, no pushes (the coordinator integrates). Suite:
217 run / 217 passed before the wave; the per-item counts
below are the additions. Final full-suite count is
recorded at the end of this note.

## Scope, and where the spec lives (disagreements, named)

There is no dedicated PL-SPEC wave spec document in the
repo (the same situation the F1-B note named). The scope
is the one line at node PL-SPEC in
docs/relational-map/INVENTORY.md ("Draft based decoding
in the Mojo engine. First build stays DFlash..."),
executed against the PROVEN Rust design in this repo:
crates/itak-spec (the DraftSource seam, SpecSession, the
correction walk, the session-owned RNG) and crates/dflash
(the draft architecture). Every DFlash fact in the wave
brief was verified against that code before building on
it; all checked out: 5 layers, hidden 6656, FFN 19968,
32 Q / 8 KV heads, key/value length 128, RoPE base
500000, RMS eps 1e-5, block size 16 (15 draft tokens),
target layers [2, 14, 26, 38, 50], conditioning width
33,280 = 5 x 6656 read off fc.weight's shape, sliding
window 2048 all-true pattern, mask token 201818, vocab
202048, context 131072, causal absent = NON-causal block
attention, hidden_act absent = silu, 58 tensors (3
globals + 11 per layer), embeddings and output head
borrowed from the target, draft RoPE NEOX pairing while
the target's is NORM. Two facts rest on the brief's
record only, not on code in this tree: the draft file's
1.51 GiB size (no file access from this VM) - nothing in
the build depends on it.

Named disagreements and stale surfaces, none silently
resolved:

1. INVENTORY sequencing vs the order actually given.
   The PL-SPEC row said the drafting-method decision
   "comes due when the wave is scheduled, after F1-B and
   F2". David ordered the three lanes in parallel with
   DFlash first. Recorded here as a scheduling fact, not
   a blocker; the row's text is updated in this wave's
   map refresh.
2. Brief wording on the verify forward. The brief
   described the target verify forward as "causal to the
   committed prefix, non-causal inside the candidate
   block". In the proven itak-spec design the target
   block forward (forward_block_capturing in
   muse-glimmer) is the per-position step loop - causal
   at every position - and the NON-causal block
   attention is the DRAFT's. Implemented per the Rust
   design; the Mojo forward_block_capturing documents
   the same semantics, and a future device verify
   forward must reproduce the causal block result.
3. DESIGN.md's status header still reads engine 1.6 /
   Waves A-E. Already named in the F1-B note; not
   rewritten here.
4. A design constraint the fixture exposed: the KV
   checkpoint span (depth + 1 positions) cannot exceed
   the smallest sliding-window layer's window, or one
   snapshot per ring slot could not restore a wrapped
   slot. The cache refuses by name
   (kv_checkpoint_bound_exceeds_window). On the real
   target (window 2048-class) the default depth 4 is far
   inside the bound; the session fixture's window-4
   target refused depth 4 by name until its window was
   raised to 8.

## The seven landings (local SHAs; coordinator integrates)

0. 95964ff - config foundation. EngineConfig knobs
   appended AFTER the F1-B flags (positional safety):
   spec_dflash (MOJO_ENGINE_SPEC_DFLASH, strict "0"/"1"
   parse via the shared parse_flag), spec_draft_path,
   spec_depth 4, spec_burst_min 2, spec_burst_max 6,
   spec_verify_min_t 2, spec_verify_max_t 8; cross-knob
   validation in load() refuses by name
   (mojo_engine_config + the env vars); config_probe
   prints all seven; run_tests.sh asserts the off
   defaults, the env override, and the named refusals.
   Tests: test_config 13 -> 15.
1. e15d276 - KV checkpoint/rewind (src/kv/cache.mojo).
   KvCheckpoint snapshots only the windowed ring slots
   for the checkpoint span (global layers truncate on
   rewind); rewind restores snapshotted slots only for
   positions at or after the keep point, so the
   committed prefix keeps its verify rows. One live
   checkpoint at a time. Refusals named:
   kv_checkpoint_bad_bound, kv_checkpoint_busy,
   kv_checkpoint_bound_exceeds_window,
   kv_checkpoint_not_live, kv_checkpoint_layer_drift,
   kv_rewind_out_of_range. Diag: kv.checkpoint events
   with base/rows/snapshot bytes. Tests: test_kv_cache
   9 -> 11.
2. bdef999 - the correction walk (src/spec/
   sampler_walk.mojo). SpecRng (xorshift64*, session
   owned; greedy draws nothing), spec_argmax_row
   (lowest-id ties), spec_distribution (Float64 stable
   softmax + nucleus), correct_greedy (longest prefix
   match, replacement, bonus), correct_sampled
   (rejection sampling, residual at rejection, the
   Rust draw accounting). Refusal:
   spec_sampler_contract. Tests: test_spec_sampler 8
   (new).
3. 7e642af - small-T verify GEMV kernel class
   (src/kernels/verify_gemv.mojo), its own module per
   the F1-B harvested note (a): verify is T = 2..8
   tokens per weight read, never the prefill kernels.
   verify_check_t validates T against the CONFIG range
   and the compiled capacity (refusal
   spec_verify_t_out_of_range); token-major output
   layout; the GPU kernel loads each weight row once
   for all T; the CPU twin delegates per row to
   k1_gemv_cpu, bit-identical by construction.
   Standalone-compiles clean for gfx1100. Tests:
   test_verify_gemv_cpu 3 (new): bit-identity at
   T = 2/4/8, validator refusals, layout.
4. 08adb18 - the DraftSource seam + DFlash config
   (src/spec/draft_source.mojo, src/spec/
   dflash_config.mojo). The trait: mode_name,
   max_depth, propose_block, propose_sampled,
   note_captures (DEFAULT body: a token-only source
   ignores conditioning), commit, committed_len.
   DflashConfig mirrors crates/dflash config.rs over
   the engine's GGUF loader; refusals
   spec_dflash_missing_metadata / arch_mismatch /
   bad_metadata / unsupported_feature. Tests:
   test_spec_dflash_config 3 (new), including a
   token-only mock source driven through trait-generic
   code - the second-source plug shape, proved.
5. e1d77c3 - the DFlash draft module (CPU).
   src/spec/rope_neox.mojo (NEOX half-split twin; the
   target's NORM rope is never called here),
   src/spec/dflash_cache.mojo (the draft's own KV,
   inject-only writes), src/spec/dflash_model.mojo
   (fc + enc.output_norm fusion inject with per-head K
   norm and NEOX RoPE at target positions; non-causal
   block forward with the sliding mask; borrowed
   embedding/head; NO logit scale or softcap; variant
   gates d2t / markov_w1 / selector_hidden refuse as
   spec_dflash_unsupported_feature),
   src/spec/dflash_speculator.mojo (the DraftSource
   implementation: capture staging keyed by absolute
   position, commit injects exactly the committed
   prefix). Tests: test_spec_dflash_model 2 (new):
   forward + inject parity against an independent
   Float64 reference (both passes, NEOX, masks) inside
   max rel 2e-4, plus named refusals.
6. 91509d5 - session, target verify wiring, runners.
   GlimmerModel.forward_block_capturing (the step-loop
   block forward + multi-layer layer-INPUT capture;
   capture set empty outside it, plain path unchanged)
   and cache_position. src/spec/session.mojo:
   SpecSession over any DraftSource - begin, the
   draft/verify round (checkpoint, one-pass verify,
   staged captures, correction walk, rewind, exact
   commit), the burst rule as the pure burst_next
   function (harvested note (b): +1 after a fully
   accepted round, -1 after an early reject, clamped
   to the config range), the inclusive stop rule,
   SpecStats, diag events under the Rust names.
   generate_main runs the CPU speculative session when
   the flag is set (GPU + spec refuses
   spec_device_unavailable); serve_main refuses
   spec_serve_unsupported at startup rather than
   ignoring the flag. Tests: test_spec_session 5 (new).

## The DraftSource seam, and how Medusa plugs in

The session, the correction walk, the KV checkpoint,
and the burst rule are all source-agnostic: they talk
to a DraftSource only through the trait in
src/spec/draft_source.mojo. A Medusa-heads source
(heads trained separately, riding the target's own
final hidden state instead of a separate draft file)
plugs in with exactly three additions and no edits to
the loop:

1. One new struct implementing DraftSource (its
   propose path reads the target's final hidden rows
   through one new DEFAULTED trait method,
   note_hidden, which DFlash ignores - the same
   defaulting pattern note_captures already uses in
   reverse: DFlash consumes captures, Medusa consumes
   final hiddens, each default-ignores the other's
   feed).
2. One new arm in the runner's session construction
   choosing the source from config.
3. Its own refusal names, reserved in the trait
   header: spec_medusa_* (the itak-spec error set
   already reserves the matching Medusa names
   ArtifactVersionUnsupported / ZeroInitializedHeads).

The token-only mock in test_spec_dflash_config already
proves the plug shape: a source with no conditioning
at all drives through the same trait-generic code.

## Host proof (what was actually verified on this VM)

- Baseline before the wave: 217 run / 217 passed.
- TOKEN IDENTITY (the shipping law): on the fixture
  pair (tiny 4-layer target, tiny 2-layer DFlash draft
  borrowing the target's embedding/head),
  test_spec_session compares the speculative greedy
  stream against a plain step-loop reference built
  from model primitives only: IDENTICAL token for
  token at depths 1, 2, 3 and the engine-default 4,
  across three prompts, 24 tokens each. Rewind
  accounting exact after every run: target cache
  position and draft committed length both equal
  prompt + emitted - 1. The draft really proposed
  (stats.proposed > 0; acceptance is low on random
  fixture weights, which is expected - identity does
  not depend on acceptance).
- Draft parity: forward + inject vs an independent
  Float64 reference inside max rel 2e-4 (the family
  bar class).
- Verify GEMV: CPU twin bit-identical to the per-row
  decode GEMV at T = 2/4/8 by construction and by
  test; the GPU kernel standalone-compiles clean for
  gfx1100 (device parity is card work, below).
- Sampled sessions are seed-deterministic; the stop
  rule is inclusive and ends the session; every
  refusal named in the items above is exercised by a
  test.
- With the flag OFF, the target path is unchanged:
  the capture set is empty outside
  forward_block_capturing, the config defaults are
  asserted off in run_tests.sh, and the full suite
  stays green (final count below).

## Card execution: PENDING (stated plainly)

No card window was taken for this wave; the lane was
forbidden card contact and the coordinator owns window
4. Nothing in this wave is claimed faster than
anything. What awaits the card window, exactly:

- Real-file token identity: the speculative session
  over the real Glimmer target + the real 1.51 GiB
  DFlash draft file (58/58 tensors) on the card,
  stream-compared against plain generation - the
  production form of the host proof above.
- Decode timings for the speculative path (none exist;
  no speed claim is made or implied).
- Verify GEMV kernel parity on device (the kernel
  compiles for gfx1100; it has never run).
- GPU draft forward and GPU verify forward:
  GpuGlimmerModel carries NO spec fields in this wave
  by design - the runner refuses GPU + spec by name
  (spec_device_unavailable). Device residency for the
  draft (the CPU speculator borrows the target's
  embedding/head as host TensorSlot copies, one deep
  copy at open) is part of that same future work.
- All spec flags stay OFF by default. Promotion waits
  on the card window.

## Closeout

Commits on lane/spec-dflash: 95964ff, e15d276, bdef999,
7e642af, 08adb18, e1d77c3, 91509d5, plus this note and
the PL-SPEC relational-map refresh. Final full-suite
count, run on this VM after item 6 landed: 242 run /
242 passed, 0 failed, run_tests: PASS (217 baseline +
25 added across the wave's test files - config +2, kv
cache +2, sampler 8, verify GEMV 3, DFlash config 3,
DFlash model 2, session 5).
