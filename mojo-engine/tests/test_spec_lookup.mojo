# test_spec_lookup.mojo - Wave L1: the history lookup
# DraftSource, unit level.
#
# The cases mirror the proven Rust proposer's tests
# (crates/itak-spec/src/ngram.rs) one for one where the
# design is shared - longest match wins, recency among
# equals, the min-match floor, the search window, the
# retention bound, one-hot sampled rows - plus the Mojo
# wave's own obligations: the diag message carries the
# match length and the source name, the engine-config
# wiring maps every knob, and a lockstep simulation
# against a recorded stream (the session's greedy rule
# replayed at the proposer level) accepts repetition and
# stays quiet on novelty.

from std.testing import TestSuite, assert_true, assert_equal

from config import EngineConfig, LookupKnobs, ModelKnobs
from spec.lookup_source import (
    LookupConfig,
    LookupDraftSource,
    lookup_propose_message,
)
from spec.sampler_walk import SpecRng

comptime VOCAB = 128


def _cfg(
    max_match: Int = 8,
    min_match: Int = 2,
    max_proposals: Int = 16,
    window: Int = 65536,
    history: Int = 1048576,
) raises -> LookupConfig:
    return LookupConfig(
        max_match, min_match, max_proposals, window, history
    )


def _source(cfg: LookupConfig) raises -> LookupDraftSource:
    return LookupDraftSource(cfg, VOCAB)


def _l(*vals: Int) -> List[Int]:
    var out = List[Int](capacity=len(vals))
    for i in range(len(vals)):
        out.append(vals[i])
    return out^


def test_config_validation_refuses_by_name() raises:
    # max_proposals below 1.
    try:
        _ = _cfg(max_proposals=0)
        assert_true(False, "max_proposals 0 must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    # min_match_len below 1.
    try:
        _ = _cfg(min_match=0)
        assert_true(False, "min_match_len 0 must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    # max below min.
    try:
        _ = _cfg(max_match=1, min_match=3)
        assert_true(False, "max below min must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    # Negative window / history bounds.
    try:
        _ = _cfg(window=-1)
        assert_true(False, "negative window must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    try:
        _ = _cfg(history=-5)
        assert_true(False, "negative history must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    # A vocabulary width below 1 refuses at source build.
    try:
        _ = LookupDraftSource(_cfg(), 0)
        assert_true(False, "vocab 0 must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_config") != -1,
            "refusal names itself",
        )
    # The recorded defaults build clean.
    var d = LookupConfig.defaults()
    assert_equal(d.max_match_len, 8)
    assert_equal(d.min_match_len, 2)
    assert_equal(d.max_proposals, 16)
    assert_equal(d.search_window_tokens, 65536)
    assert_equal(d.max_history_tokens, 1048576)


def test_no_match_returns_empty() raises:
    # Every token distinct: no suffix of length >= 2 can
    # occur twice, so the source stays silent.
    var s = _source(_cfg())
    s.commit(_l(10, 20, 30, 40, 50))
    var got = s.propose_block(60, 4)
    assert_equal(len(got), 0)
    assert_equal(s.last_match_len(), 0)
    assert_equal(s.last_match_start(), -1)
    # A sequence too short to hold a match plus a
    # continuation is silent too.
    var s2 = _source(_cfg())
    s2.commit(_l(7))
    assert_equal(len(s2.propose_block(7, 4)), 0)
    # And n = 0 proposes nothing by construction.
    var s3 = _source(_cfg())
    s3.commit(_l(1, 2, 1))
    assert_equal(len(s3.propose_block(2, 0)), 0)


def test_longest_match_wins_over_shorter() raises:
    # Sequence (history + pending): [1, 2, 3, 4, 9, 8, 3, 4,
    # 7, 1, 2, 3, 4]. The 4-gram suffix [1, 2, 3, 4] occurs
    # at index 0, followed by 9. The shorter 2-gram suffix
    # [3, 4] occurs more recently (index 6), followed by 7.
    # The longest match wins: the proposal follows the
    # 4-gram's continuation, not the fresher 2-gram's.
    var s = _source(_cfg())
    s.commit(_l(1, 2, 3, 4, 9, 8, 3, 4, 7, 1, 2, 3))
    var got = s.propose_block(4, 4)
    assert_equal(len(got), 4)
    assert_equal(got[0], 9)
    assert_equal(got[1], 8)
    assert_equal(got[2], 3)
    assert_equal(got[3], 4)
    assert_equal(s.last_match_len(), 4)
    assert_equal(s.last_match_start(), 0)


def test_most_recent_occurrence_wins_among_equal_matches() raises:
    # The 2-gram [1, 2] occurs followed by 5 (older, index
    # 0) and by 6 (most recent, index 4); no longer suffix
    # matches, so recency decides and 6 leads the proposal.
    var s = _source(_cfg())
    s.commit(_l(1, 2, 5, 8, 1, 2, 6, 7, 1))
    var got = s.propose_block(2, 4)
    assert_equal(len(got), 4)
    assert_equal(got[0], 6)
    assert_equal(got[1], 7)
    assert_equal(got[2], 1)
    assert_equal(got[3], 2)
    assert_equal(s.last_match_len(), 2)
    assert_equal(s.last_match_start(), 4)


def test_continuation_is_capped_by_depth_and_by_what_follows() raises:
    var s = _source(_cfg())
    s.commit(_l(1, 2, 3, 4, 5, 6, 7, 8, 1))
    # Depth caps the proposal.
    var got = s.propose_block(2, 3)
    assert_equal(len(got), 3)
    assert_equal(got[0], 3)
    assert_equal(got[1], 4)
    assert_equal(got[2], 5)
    # A deeper ask returns the whole recorded continuation,
    # which runs to the end of the sequence (the pending
    # token's own position included: it is a recorded
    # token).
    var deep = s.propose_block(2, 16)
    assert_equal(len(deep), 8)
    assert_equal(deep[0], 3)
    assert_equal(deep[5], 8)
    assert_equal(deep[6], 1)
    assert_equal(deep[7], 2)
    # max_proposals caps below the ask.
    var capped = _source(_cfg(max_proposals=2))
    capped.commit(_l(1, 2, 3, 4, 5, 6, 1))
    var two = capped.propose_block(2, 16)
    assert_equal(len(two), 2)
    assert_equal(two[0], 3)
    assert_equal(two[1], 4)
    assert_equal(capped.max_depth(), 2)


def test_min_match_len_is_a_floor_not_a_ranking() raises:
    # Only a 1-token repeat exists ([2] occurs, followed by
    # different tokens); the default floor of 2 refuses it.
    var s = _source(_cfg())
    s.commit(_l(1, 2, 3, 2, 4, 2))
    assert_equal(len(s.propose_block(5, 4)), 0)
    # Lowering the floor to 1 lets the most recent [2]
    # speak: followed by 4.
    var s1 = _source(_cfg(min_match=1))
    s1.commit(_l(1, 2, 3, 2))
    assert_equal(len(s1.propose_block(4, 1)), 0)
    s1.commit(_l(4))
    # Sequence is now [1, 2, 3, 2, 4] + pending 2: the most
    # recent prior [2] was followed by 4.
    var got = s1.propose_block(2, 1)
    assert_equal(len(got), 1)
    assert_equal(got[0], 4)


def test_search_window_bounds_how_far_back_a_match_may_sit() raises:
    # The only occurrence of [1, 2] sits at the very start;
    # a window of 4 tokens back from the end cannot see it.
    var s = _source(_cfg(window=4))
    s.commit(_l(1, 2, 3, 10, 11, 12, 13, 14, 15, 1))
    assert_equal(len(s.propose_block(2, 4)), 0)
    # The same history with the window open finds it.
    var open_s = _source(_cfg())
    open_s.commit(_l(1, 2, 3, 10, 11, 12, 13, 14, 15, 1))
    var got = open_s.propose_block(2, 4)
    assert_equal(len(got), 4)
    assert_equal(got[0], 3)
    assert_equal(got[1], 10)
    assert_equal(got[2], 11)
    assert_equal(got[3], 12)


def test_commit_appends_and_history_bound_trims_oldest() raises:
    var s = _source(_cfg(history=5))
    s.commit(_l(1, 2, 3))
    assert_equal(s.committed_len(), 3)
    s.commit(_l(4, 5, 6, 7))
    assert_equal(s.committed_len(), 5)
    # The retained history is the newest five: [3, 4, 5, 6,
    # 7]. A match against the trimmed-away [1, 2] prefix is
    # gone.
    assert_equal(len(s.propose_block(2, 4)), 0)
    # An empty commit changes nothing.
    s.commit(List[Int]())
    assert_equal(s.committed_len(), 5)


def test_sampled_arm_carries_one_hot_dists_and_the_same_tokens() raises:
    var s = _source(_cfg())
    s.commit(_l(4, 5, 6, 4, 5))
    var rng = SpecRng(UInt64(42))
    var got = s.propose_sampled(6, 3, Float32(0.7), rng)
    var tokens = got[0].copy()
    var dists = got[1].copy()
    assert_equal(len(tokens), 3)
    assert_equal(tokens[0], 4)
    assert_equal(tokens[1], 5)
    assert_equal(tokens[2], 6)
    assert_equal(len(dists), 3 * VOCAB)
    for k in range(3):
        var total = Float32(0.0)
        for i in range(VOCAB):
            total += dists[k * VOCAB + i]
        assert_equal(total, Float32(1.0))
        assert_equal(dists[k * VOCAB + tokens[k]], Float32(1.0))
    # The greedy arm proposes the same tokens and carries
    # no distributions (the walk never reads them there).
    var greedy = s.propose_block(6, 3)
    assert_equal(len(greedy), 3)
    assert_equal(greedy[0], tokens[0])
    assert_equal(greedy[1], tokens[1])
    assert_equal(greedy[2], tokens[2])
    # The rng was never consumed: a one-hot draw is certain,
    # so the next draw equals a fresh rng's first draw.
    var fresh = SpecRng(UInt64(42))
    assert_equal(rng.next_u64(), fresh.next_u64())


def test_out_of_vocab_proposal_refuses_on_the_sampled_arm_by_name() raises:
    # A token outside the distribution width can only
    # arrive from a caller lying about the vocabulary; the
    # sampled arm refuses by name instead of indexing past
    # the row. The greedy arm carries no rows and returns
    # the token untouched.
    var s = _source(_cfg())
    s.commit(_l(1, 2, 900, 1))
    var greedy = s.propose_block(2, 2)
    assert_equal(len(greedy), 2)
    assert_equal(greedy[0], 900)
    var rng = SpecRng(UInt64(1))
    try:
        _ = s.propose_sampled(2, 2, Float32(1.0), rng)
        assert_true(False, "out-of-vocab token must refuse")
    except e:
        assert_true(
            String(e).find("spec_lookup_vocab") != -1,
            "refusal names itself",
        )


def test_diag_message_names_match_and_source() raises:
    # The line every proposal emits through the diag seam,
    # pinned exactly: match length and source name on hits
    # and misses alike, so a card window can read hit rates
    # off the log.
    assert_equal(
        lookup_propose_message(4, 3, 12),
        String("source=lookup match=4 proposed=3 committed=12"),
    )
    assert_equal(
        lookup_propose_message(0, 0, 5),
        String("source=lookup match=0 proposed=0 committed=5"),
    )


def test_mode_depth_and_engine_config_wiring() raises:
    var s = _source(_cfg())
    assert_equal(s.mode_name(), String("lookup"))
    assert_equal(s.max_depth(), 16)
    # LookupConfig.from_engine_config maps every knob the
    # runner will hand it.
    var engine = EngineConfig(
        ModelKnobs(String("/tmp/m.gguf"), 1024, 1024),
        lookup=LookupKnobs(
            enabled=True,
            max_match=5,
            min_match=3,
            max_proposals=7,
            window=0,
            history=0,
        ),
    )
    var cfg = LookupConfig.from_engine_config(engine)
    assert_equal(cfg.max_match_len, 5)
    assert_equal(cfg.min_match_len, 3)
    assert_equal(cfg.max_proposals, 7)
    assert_equal(cfg.search_window_tokens, 0)
    assert_equal(cfg.max_history_tokens, 0)
    var wired = LookupDraftSource(cfg, VOCAB)
    assert_equal(wired.max_depth(), 7)


def _simulate(
    stream: List[Int], prompt_len: Int, depth: Int
) raises -> Tuple[Int, Int]:
    """Lockstep acceptance simulation against a recorded
    stream: the session's greedy rule replayed at the
    proposer level. History starts as the stream's prompt;
    each round proposes after pending, the oracle stream
    accepts the matching prefix, and the round commits
    [pending, accepted...] and emits one further oracle
    token (the correction), exactly the session's
    accounting. Returns (proposed, accepted)."""
    var prop = LookupDraftSource(LookupConfig.defaults(), 256)
    var prompt = List[Int]()
    for i in range(prompt_len):
        prompt.append(stream[i])
    prop.commit(prompt)
    var pending = stream[prompt_len]
    var pos = prompt_len + 1
    var proposed = 0
    var accepted_total = 0
    while pos < len(stream):
        var tokens = prop.propose_block(pending, depth)
        proposed += len(tokens)
        var accepted = 0
        while (
            accepted < len(tokens)
            and pos + accepted < len(stream)
            and tokens[accepted] == stream[pos + accepted]
        ):
            accepted += 1
        accepted_total += accepted
        var committed = List[Int]()
        committed.append(pending)
        for i in range(accepted):
            committed.append(stream[pos + i])
        prop.commit(committed)
        if pos + accepted >= len(stream):
            break
        pending = stream[pos + accepted]
        pos += accepted + 1
    return (proposed, accepted_total)


def test_lockstep_simulation_accepts_repetition_and_stays_quiet_on_novelty() raises:
    # A stream built from a repeating sentence accepts
    # almost everything after the first cycle.
    var sentence = List[Int]()
    for i in range(12):
        sentence.append(10 + i)
    var repetitive = List[Int]()
    for _ in range(8):
        for i in range(len(sentence)):
            repetitive.append(sentence[i])
    var rep = _simulate(repetitive, 12, 6)
    assert_true(rep[0] > 0, "repetitive stream must propose")
    assert_true(
        rep[1] * 10 > rep[0] * 9,
        "repetitive acceptance "
        + String(rep[1])
        + "/"
        + String(rep[0]),
    )
    # A stream of distinct tokens never repeats a 2-gram,
    # so nothing is proposed and nothing can be accepted
    # wrongly.
    var novel = List[Int]()
    for i in range(96):
        novel.append(i)
    var nov = _simulate(novel, 16, 6)
    assert_equal(nov[0], 0)
    assert_equal(nov[1], 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
