# session.mojo - Wave PL-SPEC: the speculative decoding
# session, the Mojo counterpart of crates/itak-spec
# session.rs, written in the engine's idiom.
#
# The session owns the target GlimmerModel and a DraftSource
# and runs the draft-verify loop:
#
#   1. propose a block from the pending token,
#   2. CHECKPOINT the target KV over the verify span,
#   3. verify the block in ONE forward_block_capturing pass
#      (the step-loop block: each position attends causally
#      to the committed prefix plus earlier block rows),
#   4. stage the verify captures into the draft,
#   5. correct the proposal (greedy prefix match or
#      rejection sampling, sampler_walk),
#   6. REWIND the cache to the accepted end and COMMIT
#      exactly the accepted tokens into the draft.
#
# Invariants, all proved on host by test_spec_session:
#   - stream = committed tokens + pending token, always;
#   - the draft cache holds exactly the committed tokens;
#   - the target cache position equals the accepted end of
#     the last verify block (rewind keeps the prefix);
#   - at temperature 0 the emitted stream is token-identical
#     to plain greedy generation.
#
# Round mechanics mirror the Rust session, including its
# stop rule: a stop token that appears in the stream is
# EMITTED (inclusive) and ends the session - the engine's
# plain generate() excludes EOS instead; the identity proof
# therefore compares full streams with no stop in them and
# checks the stop case against an inclusive-stop reference.
# Adaptive depth is the burst rule harvested in the F1-B
# note: +1 after a fully accepted round, -1 after an early
# reject (the first draft token), clamped to the configured
# burst range - a config knob, never a constant.
#
# Refusals are named: spec_depth_out_of_range,
# spec_verify_t_out_of_range (the verify kernel class's own
# validator), spec_dflash_target_mismatch (capture layer),
# spec_session_state, spec_verify_refused,
# spec_cache_out_of_sync. The diag seam carries
# spec.session.begin, spec.round.begin, spec.propose.end,
# spec.verify.end, spec.cache.rewind, spec.cache.commit,
# spec.round.accept - the Rust diag event names.

from std.math import isinf, isnan

from config import EngineConfig
from diag import log_debug
from telemetry import emit_span_oneshot
from model.model import GlimmerModel
from spec.draft_source import DraftSource
from spec.sampler_walk import (
    SpecRng,
    correct_greedy,
    correct_sampled,
    spec_argmax_row,
    spec_distribution,
    spec_sample_from,
)
from kernels.verify_gemv.verify_gemv import verify_check_t


def burst_next(
    current: Int,
    fully_accepted: Bool,
    first_rejection: Int,
    burst_min: Int,
    burst_max: Int,
) -> Int:
    """The burst rule as a pure function: +1 after a fully
    accepted round, -1 after an early reject (rejection at
    the first draft token), otherwise unchanged, clamped to
    [burst_min, burst_max]."""
    var next = current
    if fully_accepted:
        next = current + 1
    elif first_rejection == 1:
        next = current - 1
    if next < burst_min:
        next = burst_min
    if next > burst_max:
        next = burst_max
    return next


struct SpecStats(Copyable, Movable):
    """Counters across the session, the Rust SpecStats
    shape plus the burst depth trail."""

    var rounds: Int
    var proposed: Int
    var accepted: Int
    var rejections: Int
    var rollbacks: Int
    var tokens_emitted: Int

    def __init__(out self):
        self.rounds = 0
        self.proposed = 0
        self.accepted = 0
        self.rejections = 0
        self.rollbacks = 0
        self.tokens_emitted = 0

    def acceptance_rate(self) -> Float64:
        if self.proposed == 0:
            return Float64(0.0)
        return Float64(self.accepted) / Float64(self.proposed)


struct RoundOutcome(Copyable, Movable):
    """One round's report: what it emitted, how much of the
    proposal survived, and where the caches landed."""

    var emitted: List[Int]
    var proposed: Int
    var accepted: Int
    var first_rejection: Int
    var cache_position: Int
    var stopped: Bool

    def __init__(
        out self,
        var emitted: List[Int],
        proposed: Int,
        accepted: Int,
        first_rejection: Int,
        cache_position: Int,
        stopped: Bool,
    ):
        self.emitted = emitted^
        self.proposed = proposed
        self.accepted = accepted
        self.first_rejection = first_rejection
        self.cache_position = cache_position
        self.stopped = stopped


struct SpecSession[S: DraftSource](Movable):
    var target: GlimmerModel
    var source: Self.S
    var capture_layers: List[Int]
    var depth: Int
    var burst_min: Int
    var burst_max: Int
    var verify_min_t: Int
    var verify_max_t: Int
    var temperature: Float32
    var top_p: Float32
    var rng: SpecRng
    var pending: Int
    var begun: Bool
    var ended: Bool
    var stats: SpecStats

    def __init__(
        out self,
        var target: GlimmerModel,
        var source: Self.S,
        capture_layers: List[Int],
        depth: Int,
        burst_min: Int,
        burst_max: Int,
        verify_min_t: Int,
        verify_max_t: Int,
        temperature: Float32,
        top_p: Float32,
        seed: UInt64,
    ) raises:
        """Creation validation, the Rust refusal set: depth
        inside the burst range and the source's own depth,
        the verify block (depth + 1) inside the small-T
        kernel class range, capture layers inside the
        target stack."""
        if depth < burst_min or depth > burst_max:
            raise Error(
                "spec_depth_out_of_range: depth "
                + String(depth)
                + " outside the burst range ["
                + String(burst_min)
                + ", "
                + String(burst_max)
                + "]"
            )
        if depth > source.max_depth():
            raise Error(
                "spec_depth_out_of_range: depth "
                + String(depth)
                + " exceeds the "
                + source.mode_name()
                + " source's maximum "
                + String(source.max_depth())
            )
        _ = verify_check_t(depth + 1, verify_min_t, verify_max_t)
        for i in range(len(capture_layers)):
            if capture_layers[i] < 0 or capture_layers[i] >= target.cfg.layers:
                raise Error(
                    "spec_dflash_target_mismatch: capture layer "
                    + String(capture_layers[i])
                    + " outside the target stack of "
                    + String(target.cfg.layers)
                )
        # Cycle-2 fix G104: temperature / top_p arrive as
        # parameters, so the config layer's finite-checked
        # parsers never see them; validate here, before the
        # field assignments, by the shared contract name.
        if (
            isnan(Float64(temperature))
            or isinf(Float64(temperature))
            or temperature < Float32(0.0)
        ):
            raise Error(
                "spec_sampler_contract: session temperature "
                + String(temperature)
                + " is not a finite value >= 0"
            )
        if (
            isnan(Float64(top_p))
            or isinf(Float64(top_p))
            or top_p <= Float32(0.0)
            or top_p > Float32(1.0)
        ):
            raise Error(
                "spec_sampler_contract: session top_p "
                + String(top_p)
                + " is outside (0, 1]"
            )
        self.target = target^
        self.source = source^
        self.capture_layers = capture_layers.copy()
        self.depth = depth
        self.burst_min = burst_min
        self.burst_max = burst_max
        self.verify_min_t = verify_min_t
        self.verify_max_t = verify_max_t
        self.temperature = temperature
        self.top_p = top_p
        self.rng = SpecRng(seed)
        self.pending = 0
        self.begun = False
        self.ended = False
        self.stats = SpecStats()

    @staticmethod
    def from_engine_config(
        var target: GlimmerModel,
        var source: Self.S,
        capture_layers: List[Int],
        engine: EngineConfig,
        temperature: Float32 = 0.0,
        top_p: Float32 = 1.0,
        seed: UInt64 = 0,
    ) raises -> Self:
        """Wire the session knobs from EngineConfig (the
        PL-SPEC flags): depth, burst clamps, verify T range.
        Temperature, top-p, and seed are per-run choices, not
        engine config, and arrive as parameters."""
        return Self(
            target^,
            source^,
            capture_layers,
            engine.spec.depth,
            engine.spec.burst_min,
            engine.spec.burst_max,
            engine.spec.verify_min_t,
            engine.spec.verify_max_t,
            temperature,
            top_p,
            seed,
        )

    def _greedy(self) -> Bool:
        return self.temperature <= Float32(0.0)

    def _draw(mut self, logits: List[Float32], start: Int) raises -> Int:
        """Draw the next pending token from one logits row:
        argmax when greedy, a distribution sample otherwise.
        Greedy rounds draw nothing from the rng."""
        if self._greedy():
            return spec_argmax_row(logits, start, self.target.cfg.vocab)
        var dist = spec_distribution(
            logits, start, self.target.cfg.vocab, self.temperature, self.top_p
        )
        return spec_sample_from(dist, self.rng.next_f64())

    def begin(mut self, prompt: List[Int]) raises:
        """Prefill the prompt through the capturing forward,
        stage + commit it into the draft, and draw the first
        pending token. After begin, the stream invariant
        holds: committed = prompt, pending = its likely
        continuation."""
        if self.begun:
            raise Error("spec_session_state: begin called twice")
        if len(prompt) == 0:
            raise Error("spec_session_state: begin with an empty prompt")
        var got = self.target.forward_block_capturing(
            prompt, self.capture_layers
        )
        var logits = got[0].copy()
        var captures = got[1].copy()
        var vocab = self.target.cfg.vocab
        var first_pending = self._draw(logits, (len(prompt) - 1) * vocab)
        self.source.note_captures(0, captures, len(prompt))
        self.source.commit(prompt)
        self.pending = first_pending
        self.begun = True
        _ = emit_span_oneshot("begin")
        _ = emit_span_oneshot("burst_next")
        _ = log_debug(
            "spec.session.begin",
            "prompt=" + String(len(prompt)) + " pending=" + String(self.pending),
        )

    def round(
        mut self, cap: Int, stop_tokens: List[Int]
    ) raises -> RoundOutcome:
        """One draft-verify round. `cap` bounds the extra
        tokens this round may add beyond the pending token
        (-1 for none), the max_new_tokens accounting from
        the Rust session; stop tokens truncate the emitted
        list INCLUSIVELY and end the session."""
        if not self.begun or self.ended:
            raise Error("spec_session_state: round outside a live session")
        var base = self.target.cache_position()
        var n = self.depth
        if n > self.source.max_depth():
            n = self.source.max_depth()
        if cap >= 0 and n > cap:
            n = cap
        _ = emit_span_oneshot("round")
        _ = log_debug(
            "spec.round.begin",
            "base=" + String(base) + " depth=" + String(n),
        )
        # 1. Propose.
        var proposal: List[Int]
        var proposal_dists: List[Float32]
        if self._greedy():
            proposal = self.source.propose_block(self.pending, n)
            proposal_dists = List[Float32]()
        else:
            var got = self.source.propose_sampled(
                self.pending, n, self.temperature, self.rng
            )
            proposal = got[0].copy()
            proposal_dists = got[1].copy()
        _ = log_debug(
            "spec.propose.end",
            "proposed=" + String(len(proposal)),
        )
        # 2. Checkpoint the verify span.
        var cp = self.target.cache.checkpoint(len(proposal) + 1)
        # 3. Verify in one block.
        var verify_tokens = List[Int]()
        verify_tokens.append(self.pending)
        for i in range(len(proposal)):
            verify_tokens.append(proposal[i])
        var logits: List[Float32]
        var captures: List[Float32]
        try:
            var got = self.target.forward_block_capturing(
                verify_tokens, self.capture_layers
            )
            logits = got[0].copy()
            captures = got[1].copy()
        except e:
            self.target.cache.rewind_to(cp, base)
            self.target.cache.release_checkpoint(cp)
            raise Error("spec_verify_refused: " + String(e))
        _ = log_debug(
            "spec.verify.end",
            "tokens=" + String(len(verify_tokens)),
        )
        # 4. Stage the captures for exactly these tokens.
        try:
            self.source.note_captures(base, captures, len(verify_tokens))
        except e:
            self.target.cache.rewind_to(cp, base)
            self.target.cache.release_checkpoint(cp)
            raise Error("spec_verify_refused: " + String(e))
        # 5. Correct the proposal against the target rows.
        var walk_token: Int
        var accepted: Int
        var first_rejection: Int
        try:
            var vocab = self.target.cfg.vocab
            if self._greedy():
                var targets = List[Int]()
                for i in range(len(verify_tokens)):
                    targets.append(spec_argmax_row(logits, i * vocab, vocab))
                var walk = correct_greedy(targets, proposal)
                accepted = walk.accepted
                first_rejection = walk.first_rejection
                walk_token = walk.token
            else:
                var target_dists = List[Float32]()
                for i in range(len(verify_tokens)):
                    var row = spec_distribution(
                        logits, i * vocab, vocab, self.temperature, self.top_p
                    )
                    for j in range(len(row)):
                        target_dists.append(row[j])
                var walk = correct_sampled(
                    target_dists, proposal_dists, vocab, proposal, self.rng
                )
                accepted = walk.accepted
                first_rejection = walk.first_rejection
                walk_token = walk.token
        except e:
            self.target.cache.rewind_to(cp, base)
            self.target.cache.release_checkpoint(cp)
            self.source.discard_staged()
            raise e
        # Cycle-2 fix G165 (site 1): the grown-depth verify
        # check runs BEFORE the rewind and commit below,
        # not after them (the cycle-1 fix L23 placement ran
        # it at the tail, after the session had advanced):
        # a refusal here - reachable when
        # burst_max == verify_max_t - restores the cache to
        # the round's base, releases the checkpoint, and
        # propagates, leaving the draft, the stats, and the
        # depth exactly as the round found them.
        var next_depth = burst_next(
            self.depth,
            first_rejection < 0,
            first_rejection,
            self.burst_min,
            self.burst_max,
        )
        try:
            _ = verify_check_t(
                next_depth + 1, self.verify_min_t, self.verify_max_t
            )
        except e:
            self.target.cache.rewind_to(cp, base)
            self.target.cache.release_checkpoint(cp)
            self.source.discard_staged()
            raise e
        # 6. Rewind to the accepted end, then commit exactly
        # the accepted tokens into the draft.
        var keep = base + 1 + accepted
        self.target.cache.rewind_to(cp, keep)
        self.target.cache.release_checkpoint(cp)
        _ = log_debug(
            "spec.cache.rewind",
            "from="
            + String(base + len(verify_tokens))
            + " to="
            + String(keep),
        )
        if self.target.cache_position() != keep:
            raise Error(
                "spec_cache_out_of_sync: cache at "
                + String(self.target.cache_position())
                + " after rewind, expected "
                + String(keep)
            )
        var committed = List[Int]()
        for i in range(1 + accepted):
            committed.append(verify_tokens[i])
        self.source.commit(committed)
        _ = log_debug(
            "spec.cache.commit",
            "tokens=" + String(len(committed)),
        )
        # 7. Emit: accepted draft tokens, then the walk
        # token; stops truncate inclusively.
        var emitted = List[Int]()
        for i in range(accepted):
            emitted.append(proposal[i])
        emitted.append(walk_token)
        var stopped = False
        var cut = len(emitted)
        for i in range(len(emitted)):
            for s in range(len(stop_tokens)):
                if emitted[i] == stop_tokens[s]:
                    cut = i + 1
                    stopped = True
                    break
            if stopped:
                break
        if stopped:
            var trimmed = List[Int]()
            for i in range(cut):
                trimmed.append(emitted[i])
            emitted = trimmed^
            self.ended = True
        self.pending = walk_token
        # Stats + the burst rule.
        self.stats.rounds += 1
        self.stats.proposed += len(proposal)
        self.stats.accepted += accepted
        if first_rejection >= 0:
            self.stats.rejections += 1
        if accepted < len(proposal):
            self.stats.rollbacks += 1
        self.stats.tokens_emitted += len(emitted)
        # Cycle-1 fix L23: creation checks the verify
        # band for the initial depth; the grown depth was
        # never re-checked, so a burst could push the
        # verify width past the priced band mid-session.
        # The same check (verify_check_t, refusing
        # spec_verify_t_out_of_range) runs on the
        # candidate depth before it is committed - since
        # cycle-2 fix G165 (site 1) it runs before the
        # rewind, above; only the assignment remains here.
        self.depth = next_depth
        _ = log_debug(
            "spec.round.accept",
            "accepted="
            + String(accepted)
            + "/"
            + String(len(proposal))
            + " next_depth="
            + String(self.depth),
        )
        return RoundOutcome(
            emitted^,
            len(proposal),
            accepted,
            first_rejection,
            keep,
            stopped,
        )

    def generate(
        mut self, max_new_tokens: Int, stop_tokens: List[Int]
    ) raises -> List[Int]:
        """Drive rounds until the token budget is spent or a
        stop token lands. The stream starts with the pending
        token; a stop token is included (see header)."""
        if not self.begun:
            raise Error("spec_session_state: generate before begin")
        var stream = List[Int]()
        if max_new_tokens <= 0:
            return stream^
        stream.append(self.pending)
        self.stats.tokens_emitted += 1
        for s in range(len(stop_tokens)):
            if self.pending == stop_tokens[s]:
                self.ended = True
                return stream^
        while len(stream) < max_new_tokens and not self.ended:
            var cap = max_new_tokens - len(stream) - 1
            var outcome = self.round(cap, stop_tokens)
            for i in range(len(outcome.emitted)):
                stream.append(outcome.emitted[i])
        return stream^
