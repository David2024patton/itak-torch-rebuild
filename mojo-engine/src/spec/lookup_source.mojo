# lookup_source.mojo - the history lookup DraftSource
# (Wave L1).
#
# The second implementation behind the DraftSource seam
# (spec/draft_source), after the DFlash speculator: the
# Mojo counterpart of crates/itak-spec's NgramProposer,
# with the widen-on-success economics of RAD's history
# lookup (rad-study section 4) carried by the session's
# burst rule instead of a second mechanism inside the
# source (see the wave note for the reasoning).
#
# The source holds no model and runs no forward. It keeps
# the committed token history and, at propose time, looks
# up the sequence's own suffix: find the most recent prior
# occurrence of the longest suffix that occurs at all
# (walking down from a configured maximum match length to
# a configured floor) and propose the tokens that followed
# that occurrence. Repetitive text (code, logs, templated
# prose, lists, the model's own earlier output) repeats
# itself, so the continuation is often exactly what the
# target is about to emit; the session's verifier accepts
# the prefix it agrees with and corrects the rest, so a
# wrong guess costs a round, never a token. On
# non-repetitive text the lookup finds nothing and the
# source stays silent: an empty proposal, never a guess.
#
# Ranking, when several occurrences of a suffix exist: the
# longest match wins; among occurrences of that match, the
# most recent wins. Recency is the standard prompt-lookup
# choice: later text is the better predictor of what the
# sequence does next, and it makes the scan a first-hit
# search instead of a census. The scan is a backward walk
# from the most recent end, bounded by a configured search
# window so a no-match round cannot scan an unbounded
# history.
#
# The sampled arm's distributions are one-hot rows at the
# proposed tokens. That is not an approximation: a one-hot
# is a genuine distribution, drawing from it yields the
# proposed token with probability 1 (so the rng is
# accepted for signature parity and never consumed, and
# temperature never enters), and the rejection-sampling
# walk (spec/sampler_walk.correct_sampled) divides the
# target row by it exactly. The greedy arm carries no
# distributions, like the DFlash greedy arm.
#
# Every operational limit is configuration with a default
# (LookupConfig), per the build law; nothing is compiled
# in. The defaults recorded in config/lookup.mojo mirror the
# proven Rust NgramConfig.
#
# Diagnostics: every proposal emits through the diag seam
# (spec.lookup.propose) carrying the winning match length
# and this source's name, so a card window can measure hit
# rates honestly; the same facts are readable after the
# fact through last_match_len() / last_match_start().
#
# Named refusals: spec_lookup_config (a configuration the
# lookup cannot honor, or a vocabulary width below 1, at
# build), spec_lookup_vocab (a proposed token outside the
# vocabulary the one-hot rows are built at, on the sampled
# arm; the greedy arm carries no rows and never refuses
# it). note_captures keeps the trait default: this source
# conditions on tokens only, so captured layer rows are
# ignored by design.

from config import (
    DEFAULT_SPEC_LOOKUP_HISTORY,
    DEFAULT_SPEC_LOOKUP_MAX_MATCH,
    DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
    DEFAULT_SPEC_LOOKUP_MIN_MATCH,
    DEFAULT_SPEC_LOOKUP_WINDOW,
    EngineConfig,
)
from diag import log_debug
from telemetry import emit_span_oneshot
from model.model import GlimmerModel
from spec.draft_source import DraftSource
from spec.sampler_walk import SpecRng


def lookup_propose_message(
    match_len: Int, proposed: Int, committed: Int
) -> String:
    """The diag message every proposal emits, built by one
    pure function so the host tests pin its exact content
    (match length and source name included) without the
    seam having to be on."""
    return (
        "source=lookup match="
        + String(match_len)
        + " proposed="
        + String(proposed)
        + " committed="
        + String(committed)
    )


struct LookupConfig(Copyable, Movable):
    """The lookup's limits, all configuration: the longest
    suffix tried first, the shortest suffix allowed to
    propose, the most tokens one proposal can carry (the
    source's max_depth), how far back an occurrence's start
    may sit (0 = the whole history), and how much committed
    history is retained (0 = everything)."""

    var max_match_len: Int
    var min_match_len: Int
    var max_proposals: Int
    var search_window_tokens: Int
    var max_history_tokens: Int

    def __init__(
        out self,
        max_match_len: Int,
        min_match_len: Int,
        max_proposals: Int,
        search_window_tokens: Int,
        max_history_tokens: Int,
    ) raises:
        """Build and validate: a configuration the lookup
        cannot honor refuses by name (spec_lookup_config),
        never silently clamps."""
        if max_proposals < 1:
            raise Error(
                "spec_lookup_config: max_proposals must be"
                " at least 1, got "
                + String(max_proposals)
            )
        if min_match_len < 1:
            raise Error(
                "spec_lookup_config: min_match_len must be"
                " at least 1, got "
                + String(min_match_len)
            )
        if max_match_len < min_match_len:
            raise Error(
                "spec_lookup_config: max_match_len "
                + String(max_match_len)
                + " is below min_match_len "
                + String(min_match_len)
            )
        if search_window_tokens < 0:
            raise Error(
                "spec_lookup_config: search_window_tokens"
                " must be at least 0 (0 searches the whole"
                " history), got "
                + String(search_window_tokens)
            )
        if max_history_tokens < 0:
            raise Error(
                "spec_lookup_config: max_history_tokens must"
                " be at least 0 (0 retains everything), got "
                + String(max_history_tokens)
            )
        self.max_match_len = max_match_len
        self.min_match_len = min_match_len
        self.max_proposals = max_proposals
        self.search_window_tokens = search_window_tokens
        self.max_history_tokens = max_history_tokens

    @staticmethod
    def defaults() raises -> LookupConfig:
        """The recorded defaults from config/lookup.mojo (the
        proven Rust NgramConfig values)."""
        return LookupConfig(
            DEFAULT_SPEC_LOOKUP_MAX_MATCH,
            DEFAULT_SPEC_LOOKUP_MIN_MATCH,
            DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
            DEFAULT_SPEC_LOOKUP_WINDOW,
            DEFAULT_SPEC_LOOKUP_HISTORY,
        )

    @staticmethod
    def from_engine_config(engine: EngineConfig) raises -> LookupConfig:
        """Wire the source's knobs from EngineConfig (the
        MOJO_ENGINE_SPEC_LOOKUP_* values load() parsed and
        cross-validated)."""
        return LookupConfig(
            engine.lookup.max_match,
            engine.lookup.min_match,
            engine.lookup.max_proposals,
            engine.lookup.window,
            engine.lookup.history,
        )


struct LookupDraftSource(DraftSource, Movable):
    var cfg: LookupConfig
    var vocab_size: Int
    var history: List[Int]
    var _last_match_len: Int
    var _last_match_start: Int

    def __init__(
        out self, cfg: LookupConfig, vocab_size: Int
    ) raises:
        """Build a source over an already-validated config
        for a target with vocab_size tokens (the width the
        sampled arm's one-hot rows are built at)."""
        if vocab_size < 1:
            raise Error(
                "spec_lookup_config: vocab_size must be at"
                " least 1, got "
                + String(vocab_size)
            )
        self.cfg = cfg.copy()
        self.vocab_size = vocab_size
        self.history = List[Int]()
        self._last_match_len = 0
        self._last_match_start = -1

    @staticmethod
    def open(
        target: GlimmerModel, cfg: LookupConfig
    ) raises -> LookupDraftSource:
        """Build a source paired with a target, the
        DflashSpeculator.open discipline: the one pairing
        fact this source needs is the target's vocabulary
        width, read from the target itself."""
        var source = LookupDraftSource(cfg, target.cfg.vocab)
        _ = emit_span_oneshot("lookup_propose_message")
        _ = emit_span_oneshot("open")
        _ = log_debug(
            "spec.lookup",
            "source built: max_match="
            + String(cfg.max_match_len)
            + " min_match="
            + String(cfg.min_match_len)
            + " max_proposals="
            + String(cfg.max_proposals)
            + " vocab="
            + String(target.cfg.vocab),
        )
        return source^

    def mode_name(self) -> String:
        return String("lookup")

    def max_depth(self) -> Int:
        return self.cfg.max_proposals

    def committed_len(self) -> Int:
        return len(self.history)

    def last_match_len(self) -> Int:
        """The winning match length of the most recent
        proposal (0 = the lookup missed)."""
        return self._last_match_len

    def last_match_start(self) -> Int:
        """Where the winning occurrence starts, as an index
        into the searched sequence (committed history plus
        the pending token); -1 when the lookup missed."""
        return self._last_match_start

    def _at(self, i: Int, pending: Int) -> Int:
        """The searched sequence, indexed virtually so a
        long history is never copied per proposal: history
        plus the pending token at the end."""
        if i < len(self.history):
            return self.history[i]
        return pending

    def _lookup(mut self, pending: Int, n: Int) -> List[Int]:
        """The lookup, shared by both proposal arms.
        Records the winning match in _last_match_* (0 / -1
        on a miss) and returns the continuation tokens,
        capped by the ask, by max_proposals, and by what
        actually followed the occurrence."""
        var want = n
        if want > self.cfg.max_proposals:
            want = self.cfg.max_proposals
        if want < 0:
            want = 0
        self._last_match_len = 0
        self._last_match_start = -1
        var out = List[Int]()
        if want == 0:
            return out^
        var seq_len = len(self.history) + 1
        # A match needs at least one continuation token
        # after the occurrence, so the suffix itself can
        # span at most seq_len - 1 tokens.
        var longest = self.cfg.max_match_len
        if longest > seq_len - 1:
            longest = seq_len - 1
        if longest < self.cfg.min_match_len:
            return out^
        var length = longest
        while length >= self.cfg.min_match_len:
            var suffix_start = seq_len - length
            # The latest start that still has a continuation
            # token after the occurrence.
            var start = seq_len - length - 1
            var floor = 0
            if self.cfg.search_window_tokens > 0:
                floor = start - (self.cfg.search_window_tokens - 1)
                if floor < 0:
                    floor = 0
            while True:
                var equal = True
                for k in range(length):
                    if self._at(
                        start + k, pending
                    ) != self._at(suffix_start + k, pending):
                        equal = False
                        break
                if equal:
                    self._last_match_len = length
                    self._last_match_start = start
                    var cont_start = start + length
                    var cont_end = cont_start + want
                    if cont_end > seq_len:
                        cont_end = seq_len
                    for i in range(cont_start, cont_end):
                        out.append(self._at(i, pending))
                    return out^
                if start == floor:
                    break
                start -= 1
            length -= 1
        return out^

    def propose_block(
        mut self, pending: Int, n: Int
    ) raises -> List[Int]:
        var tokens = self._lookup(pending, n)
        _ = emit_span_oneshot("propose_block")
        _ = log_debug(
            "spec.lookup.propose",
            lookup_propose_message(
                self._last_match_len, len(tokens), len(self.history)
            ),
        )
        return tokens^

    def propose_sampled(
        mut self, pending: Int, n: Int, temperature: Float32, mut rng: SpecRng
    ) raises -> Tuple[List[Int], List[Float32]]:
        """The sampled arm: the same tokens as the greedy
        arm, plus one-hot rows. Temperature never enters
        and the rng is never consumed: drawing from a
        one-hot yields its token with probability 1 at any
        temperature, so the proposal is deterministic on
        both arms (the Rust proposer's parity rule)."""
        _ = temperature
        var tokens = self._lookup(pending, n)
        _ = emit_span_oneshot("propose_sampled")
        _ = log_debug(
            "spec.lookup.propose",
            lookup_propose_message(
                self._last_match_len, len(tokens), len(self.history)
            ),
        )
        var dists = List[Float32]()
        for k in range(len(tokens)):
            var token = tokens[k]
            if token < 0 or token >= self.vocab_size:
                raise Error(
                    "spec_lookup_vocab: token "
                    + String(token)
                    + " is outside the vocabulary of "
                    + String(self.vocab_size)
                    + " the one-hot distributions are built at"
                )
            for i in range(self.vocab_size):
                dists.append(Float32(1.0) if i == token else Float32(0.0))
        return (tokens^, dists^)

    def commit(mut self, tokens: List[Int]) raises:
        """Append exactly the committed tokens, in order,
        then enforce the retention bound from the front:
        dropped history can no longer be matched against,
        which is the honest cost of the bound."""
        for i in range(len(tokens)):
            self.history.append(tokens[i])
        if (
            self.cfg.max_history_tokens > 0
            and len(self.history) > self.cfg.max_history_tokens
        ):
            var excess = len(self.history) - self.cfg.max_history_tokens
            var kept = List[Int](capacity=len(self.history) - excess)
            for i in range(excess, len(self.history)):
                kept.append(self.history[i])
            self.history = kept^
        _ = emit_span_oneshot("commit")
        _ = log_debug(
            "spec.lookup.commit",
            "committed="
            + String(len(tokens))
            + " history="
            + String(len(self.history)),
        )
