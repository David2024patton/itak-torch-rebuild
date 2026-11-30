# Mojo engine Wave L1: the history lookup DraftSource
# (VM landing; card execution pending)

Date: 2026-11-29/30. Lane branch: lane/l1-lookup-source,
based on mojo-max-engine at 88602db (the GPU-SPEC filing).
Scope: ONE feature, the second DraftSource behind the
PL-SPEC seam: a history lookup (prompt lookup / ngram
lookup) that proposes tokens from the sequence's own
committed history. No DFlash source change, no walk or
session change, no flag default flipped, nothing pushed;
the coordinator integrates.

## Why this source, and the design it ports

Two pieces of evidence say a history lookup is a
first-class draft source, not a toy:

1. The RAD source study (research_notes/rad-study-
   2026-11-29, section 4): RAD tries a longest-prefix
   history lookup BEFORE its draft model every round,
   widening the proposal cap on successful streaks. Its
   headline hybrid number is mostly this lookup on
   repetition-heavy work.
2. The engine family's own mainline bench
   (inference-lab, mainline-features-bench-2026-11-29)
   measured llama.cpp's ngram-mod drafting at 2.24x on
   edit-like work.

The implementation is a Mojo port of the engine's own
proven Rust proposer, crates/itak-spec/src/ngram.rs
(NgramProposer), reimplemented from its semantics, not
translated line by line. The Rust test cases were ported
alongside and pass with identical expectations.

## The match algorithm and its bounds

The searched sequence is the committed history plus the
pending token, indexed virtually (never copied). For a
match length L from longest to shortest:

- L starts at min(config max_match_len, seq_len - 1) and
  walks down to config min_match_len. The first L that
  matches anywhere wins: longest match wins, full stop.
- At a given L, occurrence starts scan from the most
  recent legal start (seq_len - L - 1) backward to the
  search-window floor: among equal lengths, the most
  recent occurrence wins.
- The proposal is what followed that occurrence, capped
  by the round's ask, by config max_proposals, and by
  the sequence end. The continuation may include the
  pending token's own position: the match can end at the
  last committed token.
- No match at any length is an empty proposal, never a
  guess.

Bounds are all config, never compiled constants
(LookupConfig, mirrored as engine knobs in landing 1):
max_match_len 8, min_match_len 2, max_proposals 16,
search_window_tokens 65536 (0 = whole history),
max_history_tokens 1048576 (0 = retain everything;
commit trims the oldest tokens past the bound). These
are the Rust defaults, carried over unchanged.

Two RAD behaviors were considered and NOT copied, with
reasons:

- Streak widening (RAD raises its cap 128 toward 512
  after consecutive full accepts): this engine already
  has the same mechanism one level up. The session's
  burst rule adapts the draft depth after every round
  (+1 after a fully accepted round, -1 after an early
  reject, clamped to the config burst range), and the
  session clamps the ask to its depth and verify-T
  ranges before the source is consulted. A second,
  source-internal cap could never bind. The lookup
  source therefore stays stateless about streaks.
- RAD's floor of at least 8 continuation tokens before
  a match counts: that floor is tuned to RAD's
  128-to-512-wide verification buckets. This engine
  verifies at T in [2, 8], where even a 1-token proposal
  saves a target step. The Rust design has no such floor
  and none was added.

## The seam fit

No seam extension was needed. The PL-SPEC DraftSource
trait carried the lookup source exactly as built:

- propose_block(pending, n) is the whole greedy story:
  the source searches history + [pending] and returns
  the continuation.
- propose_sampled returns the same tokens plus one-hot
  distribution rows. The correct-sampled walk treats a
  one-hot row as certain (q_t = 1 for the proposed
  token, ratio = p_t), and the residual sampler covers
  rejection, so the sampled path is exact without the
  source ever consuming the temperature or the rng. The
  unit tests prove the rng state is untouched.
- note_captures keeps the trait's default ignore: the
  source conditions on tokens only and needs no hidden
  states.
- commit(tokens) is where the history grows; the
  session's commit discipline (accepted tokens plus the
  correction or bonus token) means the searched history
  is always exactly the true prefix.

The session, the walk, and the DFlash source are
untouched. Medusa heads, when they exist, still plug in
as a third DraftSource the same way.

## Diagnostics

Every proposal emits through the diagnostic channel:
spec.lookup.propose carries match length, proposal size,
and committed length (pure builder lookup_propose_message,
unit-tested for exact shape); spec.lookup.commit and the
open line emit under spec.lookup. The source also records
last_match_len() and last_match_start() after every
proposal (0 and -1 on a miss), which is the surface the
unit tests assert and the surface a card window can use
to build an honest match-length histogram.

## The five landings (local SHAs; coordinator integrates)

1. a45119f, config. EngineConfig gains the L1 knobs,
   appended after the PL-SPEC knobs under the
   positional-safety rule, all inert by default:
   spec_lookup (MOJO_ENGINE_SPEC_LOOKUP) plus
   max_match / min_match / max_proposals / window /
   history. Window and history accept 0 as unbounded
   (new _parse_nonnegative helper; the positive parser
   refuses 0). load() refuses by name when min match
   exceeds max match, and when SPEC_LOOKUP and
   SPEC_DFLASH are both set (mutually exclusive sources,
   the Rust SpecMode enum rule). config_probe prints the
   knobs; run_tests.sh gains the default, override,
   bad-value, min-over-max, and both-sources probe
   checks; test_config 17 -> 19 tests.
2. 7b0ebeb, the source. src/spec/lookup_source.mojo
   (LookupConfig with named validation, LookupDraftSource
   implementing DraftSource) plus
   tests/test_spec_lookup.mojo, 13 tests: the ported Rust
   cases (no match, longest wins, recency among equals,
   caps, min-match floor, window bound, history trim),
   the one-hot sampled arm with an untouched rng, the
   out-of-vocab sampled refusal, the diag message shape,
   EngineConfig wiring, and a lockstep simulation
   (> 0.9 source-level acceptance on a repeating stream,
   exactly zero proposals on a novel stream).
3. 647b3dc, the session proof.
   tests/test_spec_lookup_session.mojo, 6 tests, in the
   PL-SPEC wave's established style on the same tiny
   4-layer fixture: token identity against the plain
   step-loop reference at depths 1-3 across three prompt
   shapes plus default depth 4, with cache-position and
   committed-length accounting; a cycle-engagement case
   (plain streams from several seeds searched for a real
   greedy cycle; seed plus two cycles as the prompt;
   stream identical while proposals and acceptances both
   land); a guaranteed-silent case (min match pinned at
   the 12-token distinct prompt length, which cannot
   repeat inside the run: exactly zero proposals,
   identical stream); sampled seed determinism; the
   named creation refusal when depth exceeds the
   source's proposal bound.
4. 63ef777, the runner arm. generate_main gains
   _run_lookup beside _run_spec with the same result
   prints; run() routes spec_lookup before the DFlash
   branch; GPU + lookup refuses by name
   (spec_lookup_device_unsupported: the device session's
   only source this wave is the device DFlash).
   serve_main's startup refusal covers the lookup flag
   under the existing name spec_serve_unsupported,
   naming both flags. Gates: the GPU spec compile gate
   passes with the arm in the runner build; test_serve
   passes (27 tests).
5. This note and the relational map refresh.

Suite counts: 288 at the base (88602db, as filed by the
GPU-SPEC wave; the base tree's two compile gates and
first files were re-verified green in this lane's
environment before the work started) growing to 309:
+2 config, +13 lookup unit, +6 lookup session. Per-commit
verification ran the touched surfaces after every
landing (test_config, the config probe scenarios,
test_spec_lookup, test_spec_lookup_session, test_serve,
the GPU spec compile gate), and the full run_tests.sh
runs on the final tree as the binding gate; its result
is recorded in the lane report to the coordinator.
This box runs many lanes on four cores under a hard CPU
throttle, so full-suite runs are hour-scale; nothing in
this note claims a full-suite result that was not read
off the final tree's own log.

## Named refusals (the L1 set)

- spec_lookup_config: LookupConfig built with a bound
  below its floor (max_match < 1, min_match < 1,
  min_match > max_match, max_proposals < 1) or a target
  with vocab < 1 at open.
- spec_lookup_vocab: a proposal token outside the
  one-hot vocabulary width, sampled arm only (the greedy
  arm carries no rows and passes tokens through).
- spec_lookup_device_unsupported: SPEC_LOOKUP on the
  GPU runner path.
- spec_serve_unsupported: serve with either speculative
  flag set (extended, same name).
- Config load refusals in the shared
  mojo_engine_config style: the strict flag parse, the
  per-knob range parses, min match over max match, and
  both draft sources selected at once.
- The session's existing refusals apply unchanged; the
  creation check (depth above max_depth) refuses a
  lookup session whose depth exceeds max_proposals by
  the existing spec_depth_out_of_range name.

## Card execution: PENDING (stated plainly)

No card window has run for this source, and no speed is
claimed for it. What a card window still owes, in order:

1. Hit rate on real workloads: the match-length
   histogram and proposals per round on the real Glimmer
   file, on edit-like text (the workload the 2.24x
   ngram-mod measurement came from) and on ordinary
   prose, from the spec.lookup.propose diagnostics.
2. Acceptance: SPEC_ACCEPTED / SPEC_PROPOSED from the
   runner arm on the same workloads, and the end-to-end
   decode comparison, spec-lookup on versus plain,
   same-session, the way the earlier waves measured.
3. The long-history cost: the search is linear in the
   searched window per length per round. At the default
   65536-token window that is fine on CPU; whether the
   window default wants lowering for latency is a
   measurement question, not a guess.

## Closeout

The lookup source is the cheapest draft source the
engine has: no weights, no forward, no captures, and a
proposal cost bounded by config. It is expected to win
exactly where history repeats (edits, code, structured
output, agent loops) and to cost a bounded search where
it does not. The card window decides whether that
expectation is true on this hardware; until then the
flag stays off by default and the plain and DFlash paths
are byte-identical to before, which the suite's
defaults-inert tests prove.
