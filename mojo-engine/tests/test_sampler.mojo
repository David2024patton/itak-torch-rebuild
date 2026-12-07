# test_sampler.mojo - Wave S1 proof for the sampler family
# (src/sampler/): greedy identity, top-k / top-p filter
# exactness, temperature extremes, seeded determinism, the
# per-pick stats record, and the named refusals.
#
# Every expected distribution below is worked out from the
# softmax definition in the test's comment before it is
# asserted; nothing is asserted from the implementation's
# own output.

from std.testing import TestSuite, assert_equal, assert_true

from config import (
    EngineConfig,
    ModelKnobs,
    parse_sample_distribution,
    parse_sample_min_p,
    parse_sample_seed,
    parse_sample_temperature,
    parse_sample_top_k,
    parse_sample_top_p,
)
from generate.sampler import greedy_argmax
from sampler.sampler import (
    Sampler,
    SamplerConfig,
    sampler_distribution,
    sampler_kept_topk,
    sampler_minp_filter,
    sampler_topk_indices_exactk,
)


def _row(values: List[Float32]) -> List[Float32]:
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):
        out.append(values[i])
    return out^


def _close(a: Float32, b: Float32, tol: Float32) -> Bool:
    var d = a - b
    if d < Float32(0.0):
        d = -d
    return d <= tol


def _nonzero(probs: List[Float32]) -> Int:
    var count = 0
    for i in range(len(probs)):
        if probs[i] > Float32(0.0):
            count += 1
    return count


def test_config_defaults_are_the_greedy_point() raises:
    var cfg = SamplerConfig()
    assert_true(cfg.is_greedy(), "default config is greedy")
    assert_equal(cfg.temperature, Float32(0.0), "default temperature")
    assert_equal(cfg.top_k, 0, "default top_k")
    assert_equal(cfg.top_p, Float32(1.0), "default top_p")
    assert_equal(cfg.seed, UInt64(0), "default seed")


def test_greedy_pick_is_greedy_argmax() raises:
    # The temperature-0 pick must be the golden rule itself,
    # on plain rows, tied rows, and all-negative rows.
    var sampler = Sampler(SamplerConfig())
    var rows = List[List[Float32]]()
    rows.append(_row([Float32(1.0), Float32(3.0), Float32(3.0), Float32(2.0)]))
    rows.append(_row([Float32(-5.0), Float32(-9.0), Float32(-5.0)]))
    rows.append(_row([Float32(0.0)]))
    rows.append(_row([Float32(2.5), Float32(-1.0), Float32(2.5), Float32(2.4)]))
    for r in range(len(rows)):
        var expected = greedy_argmax(rows[r])
        var got = sampler.pick(rows[r])
        assert_equal(got, expected, "greedy pick row " + String(r))
        assert_true(sampler.last.greedy, "stats record the greedy mode")
        assert_equal(sampler.last.kept_final, 1, "greedy keeps one")
        assert_equal(
            sampler.last.chosen_prob,
            Float32(1.0),
            "greedy chosen prob is 1",
        )


def test_greedy_pick_draws_nothing() raises:
    # The spec session's accounting rule: greedy rounds draw
    # nothing, so a greedy prefix never shifts the stream a
    # later sampled pick would see.
    var sampler = Sampler(SamplerConfig(seed=UInt64(42)))
    var before = sampler.rng.state
    _ = sampler.pick(_row([Float32(1.0), Float32(0.0)]))
    _ = sampler.pick(_row([Float32(0.0), Float32(1.0)]))
    assert_equal(sampler.rng.state, before, "greedy picks draw nothing")


def test_greedy_distribution_is_one_hot() raises:
    var cfg = SamplerConfig()
    var probs = sampler_distribution(
        _row([Float32(0.5), Float32(2.0), Float32(2.0), Float32(-1.0)]), cfg
    )
    assert_equal(_nonzero(probs), 1, "one-hot support")
    assert_equal(probs[1], Float32(1.0), "mass on the lowest-id max")
    assert_equal(probs[2], Float32(0.0), "the tied twin gets nothing")


def test_topk_indices_exact() raises:
    # Logits [0.1, 2.0, 0.5, 2.0, -1.0]: descending order is
    # 1 (2.0), 3 (2.0, tie to lower id second), 2 (0.5),
    # 0 (0.1), 4 (-1.0).
    var logits = _row(
        [Float32(0.1), Float32(2.0), Float32(0.5), Float32(2.0), Float32(-1.0)]
    )
    var kept2 = sampler_topk_indices_exactk(logits, 2)
    assert_equal(len(kept2), 2, "top-2 keeps exactly 2")
    assert_equal(kept2[0], 1, "top-2 first")
    assert_equal(kept2[1], 3, "top-2 second (tie, lower id first)")
    var kept3 = sampler_topk_indices_exactk(logits, 3)
    assert_equal(len(kept3), 3, "top-3 keeps exactly 3")
    assert_equal(kept3[2], 2, "top-3 third")
    var off = sampler_topk_indices_exactk(logits, 0)
    assert_equal(len(off), 5, "top_k 0 disables the filter")
    for i in range(5):
        assert_equal(off[i], i, "disabled filter keeps id order")
    var wide = sampler_topk_indices_exactk(logits, 99)
    assert_equal(len(wide), 5, "top_k past the width keeps the row")
    assert_equal(sampler_kept_topk(5, 2), 2, "kept count, k < width")
    assert_equal(sampler_kept_topk(5, 0), 5, "kept count, filter off")
    assert_equal(sampler_kept_topk(5, 9), 5, "kept count, k > width")


def test_topk_tie_group_distribution_support() raises:
    # Cycle-2 fix G318: the distribution's top-k is the
    # upstream tie-group semantics - on logits [2,1,1,1]
    # with top_k=2 the tie group at weight e^1 straddles
    # the boundary and survives whole, so the support is
    # the full row of 4, NOT 2. The renamed exactly-k
    # helper answers 2 by design; the two semantics are
    # different tools and the names now say so.
    var logits = _row(
        [Float32(2.0), Float32(1.0), Float32(1.0), Float32(1.0)]
    )
    var cfg = SamplerConfig(temperature=Float32(1.0), top_k=2)
    var probs = sampler_distribution(logits, cfg)
    assert_equal(_nonzero(probs), 4, "tie group survives whole: support 4")
    var exact = sampler_topk_indices_exactk(logits, 2)
    assert_equal(len(exact), 2, "exactly-k helper answers exactly 2")


def test_truncated_distribution_matches_full_sort() raises:
    # Cycle-2 fix G079 proof: the truncated route produces
    # the identical distribution as full_sort on the
    # corpus rows - same picks, same chosen probabilities
    # (bit-exact Float32), same kept counts, same seed.
    # Rows cover: a tie group straddling top_k, a top_p
    # boundary, min_p active, the plain-temperature arm
    # (no truncation at all), and a combined arm.
    var rows = List[List[Float32]]()
    rows.append(
        _row([Float32(2.0), Float32(1.0), Float32(1.0), Float32(1.0)])
    )
    rows.append(
        _row(
            [
                Float32(0.5),
                Float32(2.0),
                Float32(2.0),
                Float32(-1.0),
                Float32(0.25),
            ]
        )
    )
    rows.append(
        _row(
            [
                Float32(3.0),
                Float32(1.0),
                Float32(0.0),
                Float32(-2.0),
                Float32(1.0),
                Float32(0.5),
            ]
        )
    )
    var cfgs = List[SamplerConfig]()
    cfgs.append(
        SamplerConfig(
            temperature=Float32(1.0), top_k=2, seed=UInt64(7)
        )
    )
    cfgs.append(
        SamplerConfig(
            temperature=Float32(0.7), top_p=Float32(0.9), seed=UInt64(7)
        )
    )
    cfgs.append(
        SamplerConfig(
            temperature=Float32(1.0), min_p=Float32(0.2), seed=UInt64(7)
        )
    )
    cfgs.append(
        SamplerConfig(temperature=Float32(1.3), seed=UInt64(7))
    )
    cfgs.append(
        SamplerConfig(
            temperature=Float32(0.5),
            top_k=3,
            top_p=Float32(0.95),
            min_p=Float32(0.05),
            seed=UInt64(7),
        )
    )
    for ci in range(len(cfgs)):
        var base = cfgs[ci].copy()
        var full_cfg = SamplerConfig(
            base.temperature,
            base.top_k,
            base.top_p,
            base.seed,
            base.min_p,
            "full_sort",
        )
        var trunc_cfg = SamplerConfig(
            base.temperature,
            base.top_k,
            base.top_p,
            base.seed,
            base.min_p,
            "truncated",
        )
        for ri in range(len(rows)):
            var a = Sampler(full_cfg)
            var b = Sampler(trunc_cfg)
            for _ in range(6):
                var ta = a.pick(rows[ri])
                var tb = b.pick(rows[ri])
                assert_equal(ta, tb, "truncated pick matches full_sort")
                assert_equal(
                    a.last.chosen_prob,
                    b.last.chosen_prob,
                    "truncated chosen prob bit-matches full_sort",
                )
                assert_equal(
                    a.last.kept_final,
                    b.last.kept_final,
                    "truncated kept count matches full_sort",
                )
    # The knob parser: legal values pass, an illegal one
    # refuses naming the env var (mojo_engine_config).
    assert_equal(
        parse_sample_distribution("full_sort"), "full_sort", "parse full_sort"
    )
    assert_equal(
        parse_sample_distribution("truncated"),
        "truncated",
        "parse truncated",
    )
    var refused = False
    try:
        _ = parse_sample_distribution("partial")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_DISTRIBUTION") != -1
    assert_true(refused, "illegal variant refuses naming the env var")
    # A bad variant on a direct construction refuses by
    # the module's own name too.
    refused = False
    try:
        _ = SamplerConfig(
            temperature=Float32(1.0), distribution="partial"
        )
    except e:
        refused = String(e).find("sampler_bad_distribution") != -1
    assert_true(refused, "bad variant refuses sampler_bad_distribution")


def test_distribution_nan_element_refuses_by_name() raises:
    # Cycle-2 fix G032: a NaN at a non-max position
    # refuses spec_sampler_contract; the [NaN, ...] case
    # still refuses through the max gate as before.
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var cfg = SamplerConfig(temperature=Float32(1.0))
    var refused = False
    try:
        _ = sampler_distribution(
            _row([Float32(1.0), nan_val, Float32(0.5)]), cfg
        )
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "NaN at a non-max position must refuse by name")
    refused = False
    try:
        _ = sampler_distribution(
            _row([nan_val, Float32(1.0), Float32(0.5)]), cfg
        )
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "NaN at index 0 must refuse by name")


def test_topk_distribution_support() raises:
    # Logits [3, 2, 1, 0, -1, -2] at T=1 with k=2: support is
    # exactly {0, 1} and the masses are the two-way softmax
    # e^3/(e^3+e^2) = 0.731059, e^2/(e^3+e^2) = 0.268941.
    var cfg = SamplerConfig(temperature=Float32(1.0), top_k=2)
    var probs = sampler_distribution(
        _row(
            [
                Float32(3.0),
                Float32(2.0),
                Float32(1.0),
                Float32(0.0),
                Float32(-1.0),
                Float32(-2.0),
            ]
        ),
        cfg,
    )
    assert_equal(_nonzero(probs), 2, "top-2 support size")
    assert_true(_close(probs[0], Float32(0.731059), Float32(1.0e-5)), "p0")
    assert_true(_close(probs[1], Float32(0.268941), Float32(1.0e-5)), "p1")
    for i in range(2, 6):
        assert_equal(probs[i], Float32(0.0), "dropped ids carry no mass")


def test_topp_keeps_smallest_reaching_set() raises:
    # Logits [2, 1, 0, -1] at T=1: full softmax masses are
    # [0.643914, 0.236883, 0.087144, 0.032059] (e^2, e^1, e^0,
    # e^-1 over their sum 11.475217).
    var logits = _row([Float32(2.0), Float32(1.0), Float32(0.0), Float32(-1.0)])
    # p = 0.7: 0.643914 < 0.7, + 0.236883 = 0.880797 >= 0.7,
    # so the nucleus is exactly {0, 1}, renormalized to
    # [0.731059, 0.268941].
    var cfg = SamplerConfig(temperature=Float32(1.0), top_p=Float32(0.7))
    var probs = sampler_distribution(logits, cfg)
    assert_equal(_nonzero(probs), 2, "nucleus at p=0.7 keeps 2")
    assert_true(_close(probs[0], Float32(0.731059), Float32(1.0e-5)), "np0")
    assert_true(_close(probs[1], Float32(0.268941), Float32(1.0e-5)), "np1")
    assert_equal(probs[2], Float32(0.0), "outside the nucleus: 0")
    assert_equal(probs[3], Float32(0.0), "outside the nucleus: 0")
    # p = 0.5: the first mass already reaches it, nucleus {0}.
    var cfg_half = SamplerConfig(temperature=Float32(1.0), top_p=Float32(0.5))
    var probs_half = sampler_distribution(logits, cfg_half)
    assert_equal(_nonzero(probs_half), 1, "nucleus at p=0.5 keeps 1")
    assert_equal(probs_half[0], Float32(1.0), "sole survivor takes all")
    # p = 1.0 disables truncation: full support.
    var cfg_full = SamplerConfig(temperature=Float32(1.0), top_p=Float32(1.0))
    var probs_full = sampler_distribution(logits, cfg_full)
    assert_equal(_nonzero(probs_full), 4, "p=1 keeps the whole row")
    assert_true(
        _close(probs_full[0], Float32(0.643914), Float32(1.0e-5)), "full p0"
    )
    assert_true(
        _close(probs_full[3], Float32(0.032059), Float32(1.0e-5)), "full p3"
    )


def test_temperature_extremes() raises:
    var logits = _row([Float32(1.0), Float32(0.0), Float32(-1.0)])
    # T -> 0+: the distribution collapses onto the argmax.
    var cold = SamplerConfig(temperature=Float32(0.001))
    var probs_cold = sampler_distribution(logits, cold)
    assert_true(
        probs_cold[0] > Float32(0.999), "cold temperature is near one-hot"
    )
    # T huge over a narrow logit range: near uniform (each
    # mass within 0.01 of 1/3).
    var hot = SamplerConfig(temperature=Float32(10000.0))
    var probs_hot = sampler_distribution(logits, hot)
    for i in range(3):
        assert_true(
            _close(probs_hot[i], Float32(1.0 / 3.0), Float32(0.01)),
            "hot temperature is near uniform at " + String(i),
        )


def test_seeded_determinism() raises:
    # Same seed, same rows: the same stream, token for token.
    var row = _row(
        [
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
        ]
    )
    var cfg = SamplerConfig(temperature=Float32(1.0), seed=UInt64(12345))
    var a = Sampler(cfg)
    var b = Sampler(cfg)
    var stream_a = List[Int]()
    var stream_b = List[Int]()
    for _ in range(64):
        stream_a.append(a.pick(row))
        stream_b.append(b.pick(row))
    for i in range(64):
        assert_equal(
            stream_a[i], stream_b[i], "same-seed stream at " + String(i)
        )
    # A different seed over a uniform row gives a different
    # stream (64 uniform 8-way draws; an identical stream
    # from a different draw sequence is not a real risk).
    var c = Sampler(SamplerConfig(temperature=Float32(1.0), seed=UInt64(999)))
    var differs = False
    for i in range(64):
        if c.pick(row) != stream_a[i]:
            differs = True
    assert_true(differs, "different seed, different stream")


def test_sampled_picks_stay_in_the_kept_set() raises:
    var cfg = SamplerConfig(temperature=Float32(1.0), top_k=2, seed=UInt64(7))
    var sampler = Sampler(cfg)
    var row = _row(
        [
            Float32(3.0),
            Float32(2.0),
            Float32(1.0),
            Float32(0.0),
            Float32(-1.0),
            Float32(-2.0),
        ]
    )
    for _ in range(32):
        var token = sampler.pick(row)
        assert_true(token == 0 or token == 1, "pick inside the top-2 kept set")
        assert_true(not sampler.last.greedy, "stats: sampled mode")
        assert_equal(sampler.last.kept_topk, 2, "stats: kept_k")
        assert_equal(sampler.last.kept_final, 2, "stats: kept_final")
        assert_equal(sampler.last.chosen, token, "stats: chosen")
        assert_true(
            sampler.last.chosen_prob > Float32(0.0)
            and sampler.last.chosen_prob < Float32(1.0),
            "stats: chosen prob is a real mass",
        )


def test_config_refusals_by_name() raises:
    var refused = False
    try:
        _ = SamplerConfig(temperature=Float32(-0.5))
    except e:
        refused = String(e).find("sampler_bad_temperature") != -1
    assert_true(refused, "negative temperature refuses by name")

    refused = False
    try:
        _ = SamplerConfig(top_k=-1)
    except e:
        refused = String(e).find("sampler_bad_top_k") != -1
    assert_true(refused, "negative top_k refuses by name")

    refused = False
    try:
        _ = SamplerConfig(top_p=Float32(0.0))
    except e:
        refused = String(e).find("sampler_bad_top_p") != -1
    assert_true(refused, "top_p 0 refuses by name")

    refused = False
    try:
        _ = SamplerConfig(top_p=Float32(1.5))
    except e:
        refused = String(e).find("sampler_bad_top_p") != -1
    assert_true(refused, "top_p past 1 refuses by name")

    refused = False
    try:
        _ = sampler_topk_indices_exactk(_row([Float32(1.0)]), -2)
    except e:
        refused = String(e).find("sampler_bad_top_k") != -1
    assert_true(refused, "top-k helper refuses a negative k by name")


def test_empty_row_refuses_by_name() raises:
    var empty = List[Float32]()
    var refused = False
    try:
        _ = sampler_distribution(empty, SamplerConfig())
    except e:
        refused = String(e).find("sampler_empty_logits") != -1
    assert_true(refused, "empty distribution refuses by name")

    refused = False
    var sampler = Sampler(
        SamplerConfig(temperature=Float32(1.0), seed=UInt64(1))
    )
    try:
        _ = sampler.pick(empty)
    except e:
        refused = String(e).find("sampler_empty_logits") != -1
    assert_true(refused, "empty pick refuses by name")


def test_minp_defaults_off_and_config() raises:
    # Adoption lane (2026-12-01): min_p defaults to 0
    # (filter off) everywhere, so today's behavior is
    # unchanged unless the knob is set.
    var cfg = SamplerConfig()
    assert_equal(cfg.min_p, Float32(0.0), "default min_p is off")
    var cfg2 = SamplerConfig(temperature=Float32(1.0), min_p=Float32(0.1))
    assert_equal(cfg2.min_p, Float32(0.1), "min_p is carried")
    var refused = False
    try:
        _ = SamplerConfig(min_p=Float32(-0.1))
    except e:
        refused = String(e).find("sampler_bad_min_p") != -1
    assert_true(refused, "negative min_p refuses by name")
    refused = False
    try:
        _ = SamplerConfig(min_p=Float32(1.5))
    except e:
        refused = String(e).find("sampler_bad_min_p") != -1
    assert_true(refused, "min_p past 1 refuses by name")
    refused = False
    try:
        _ = sampler_minp_filter(
            _row([Float32(0.5), Float32(0.5)]), Float32(2.0)
        )
    except e:
        refused = String(e).find("sampler_bad_min_p") != -1
    assert_true(refused, "min-p filter refuses a bad threshold by name")


def test_minp_filter_bad_probs_refuse_by_name() raises:
    # Cycle-2 fix G428: a NaN or negative probability in
    # the row itself refuses sampler_bad_probs.
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var refused = False
    try:
        _ = sampler_minp_filter(
            _row([Float32(0.5), nan_val, Float32(0.5)]), Float32(0.1)
        )
    except e:
        refused = String(e).find("sampler_bad_probs") != -1
    assert_true(refused, "NaN probability must refuse by name")
    refused = False
    try:
        _ = sampler_minp_filter(
            _row([Float32(0.5), Float32(-0.1), Float32(0.6)]),
            Float32(0.1),
        )
    except e:
        refused = String(e).find("sampler_bad_probs") != -1
    assert_true(refused, "negative probability must refuse by name")


def test_minp_filter_zero_mass_refuses() raises:
    # Cycle-3 fix G146 (S1-28): a zero-mass row refuses
    # sampler_bad_probs, on both the filtering path and
    # the filter-off (min_p 0) path.
    var refused = False
    try:
        _ = sampler_minp_filter(
            _row([Float32(0.0), Float32(0.0), Float32(0.0)]), Float32(0.5)
        )
    except e:
        refused = String(e).find("sampler_bad_probs") != -1
    assert_true(refused, "zero-mass row must refuse by name")
    refused = False
    try:
        _ = sampler_minp_filter(
            _row([Float32(0.0), Float32(0.0), Float32(0.0)]), Float32(0.0)
        )
    except e:
        refused = String(e).find("sampler_bad_probs") != -1
    assert_true(refused, "zero-mass row refuses even with the filter off")


def test_minp_filter_exact() raises:
    # Probs [0.5, 0.3, 0.15, 0.05], min_p 0.4: threshold is
    # 0.4 * 0.5 = 0.2, so {0, 1} survive and renormalize by
    # their kept mass 0.8 to [0.625, 0.375].
    var out = sampler_minp_filter(
        _row([Float32(0.5), Float32(0.3), Float32(0.15), Float32(0.05)]),
        Float32(0.4),
    )
    assert_true(_close(out[0], Float32(0.625), Float32(1.0e-5)), "minp p0")
    assert_true(_close(out[1], Float32(0.375), Float32(1.0e-5)), "minp p1")
    assert_equal(out[2], Float32(0.0), "minp drops below threshold")
    assert_equal(out[3], Float32(0.0), "minp drops below threshold")
    # min_p 0 is the identity.
    var same = sampler_minp_filter(
        _row([Float32(0.5), Float32(0.3), Float32(0.2)]), Float32(0.0)
    )
    assert_true(_close(same[1], Float32(0.3), Float32(1e-6)), "minp 0 identity")


def test_minp_distribution_corpus_shapes() raises:
    # Distribution agreement against the upstream fuzz
    # corpus shapes (max/kernels/test/gpu/fuzz/corpus/
    # topk_topp_sampling_dist/): the corpus pins (d, k,
    # top_p, temperature, min_p) tuples; the expected rows
    # below are worked from the softmax definition at
    # those exact parameters.
    #
    # Corpus shape 1: d=3, k=0, temp_milli=500,
    # min_p_milli=149, top_p_milli=951. Logits [2, 1, 0]
    # at T=0.5: softmax over [4, 2, 0] is
    # [0.866813, 0.117310, 0.015876]. Min-p threshold
    # 0.149 * 0.866813 = 0.129155 drops both tail entries,
    # so the row collapses to the one-hot at 0.
    var cfg1 = SamplerConfig(
        temperature=Float32(0.5),
        top_p=Float32(0.951),
        min_p=Float32(0.149),
    )
    var p1 = sampler_distribution(
        _row([Float32(2.0), Float32(1.0), Float32(0.0)]), cfg1
    )
    assert_equal(_nonzero(p1), 1, "corpus shape 1 support")
    assert_equal(p1[0], Float32(1.0), "corpus shape 1 collapses to argmax")
    # Corpus shape 2 (the min-p/top-p interaction the
    # upstream fuzz target caught): temp 1.0, min_p 0.2,
    # top_p 0.9 over logits [2, 1, 0]. Softmax is
    # [0.665241, 0.244728, 0.090031]; min-p threshold
    # 0.2 * 0.665241 = 0.133048 keeps {0, 1}, renormalized
    # by the masked kept mass 0.909969 to
    # [0.731059, 0.268941]; top_p 0.9 then keeps both
    # (0.731059 < 0.9, cumulative reaches 1.0).
    var cfg2 = SamplerConfig(
        temperature=Float32(1.0),
        top_p=Float32(0.9),
        min_p=Float32(0.2),
    )
    var p2 = sampler_distribution(
        _row([Float32(2.0), Float32(1.0), Float32(0.0)]), cfg2
    )
    assert_equal(_nonzero(p2), 2, "corpus shape 2 support")
    assert_true(_close(p2[0], Float32(0.731059), Float32(0.001)), "cs2 p0")
    assert_true(_close(p2[1], Float32(0.268941), Float32(0.001)), "cs2 p1")
    assert_equal(p2[2], Float32(0.0), "cs2 tail masked by min-p")
    # Corpus shape 3: temp 1.0, min_p 0.1, top_p 1.0 over
    # logits [2, 1, 0, -1]: softmax
    # [0.643914, 0.236883, 0.087144, 0.032059]; threshold
    # 0.064391 keeps {0, 1, 2}, renormalized by 0.967941 to
    # [0.665241, 0.244728, 0.090031].
    var cfg3 = SamplerConfig(temperature=Float32(1.0), min_p=Float32(0.1))
    var p3 = sampler_distribution(
        _row([Float32(2.0), Float32(1.0), Float32(0.0), Float32(-1.0)]),
        cfg3,
    )
    assert_equal(_nonzero(p3), 3, "corpus shape 3 support")
    assert_true(_close(p3[0], Float32(0.665241), Float32(0.001)), "cs3 p0")
    assert_true(_close(p3[1], Float32(0.244728), Float32(0.001)), "cs3 p1")
    assert_true(_close(p3[2], Float32(0.090031), Float32(0.001)), "cs3 p2")
    assert_equal(p3[3], Float32(0.0), "cs3 tail masked by min-p")
    # Min-p composes with top-k: k=2 over [3, 2, 1, 0] at
    # T=1 gives the two-way softmax [0.731059, 0.268941];
    # min_p 0.5 threshold 0.365530 drops the second, so
    # the row is the one-hot at 0.
    var cfg4 = SamplerConfig(
        temperature=Float32(1.0), top_k=2, min_p=Float32(0.5)
    )
    var p4 = sampler_distribution(
        _row([Float32(3.0), Float32(2.0), Float32(1.0), Float32(0.0)]),
        cfg4,
    )
    assert_equal(_nonzero(p4), 1, "min-p after top-k support")
    assert_equal(p4[0], Float32(1.0), "min-p after top-k collapses")


def test_combined_topk_topp_is_conjunctive() raises:
    # Adoption lane: the upstream cutoff semantics are
    # conjunctive over the full row (no renormalization
    # between stages). Logits are ln of
    # [0.5, 0.3, 0.15, 0.05], so the T=1 weights are those
    # masses over a total of 1. With k=3 and p=0.8: the
    # third token's strictly-greater mass is exactly 0.8,
    # which passes (at most top_p * total), so the support
    # is {0, 1, 2} renormalized by 0.95. The pre-adoption
    # composition (top-k compact, then nucleus over the
    # compacted row) gave {0, 1} at [0.625, 0.375] here;
    # this test pins the upstream answer.
    var cfg = SamplerConfig(
        temperature=Float32(1.0), top_k=3, top_p=Float32(0.8)
    )
    var probs = sampler_distribution(
        _row(
            [
                Float32(-0.693147),
                Float32(-1.203973),
                Float32(-1.897120),
                Float32(-2.995732),
            ]
        ),
        cfg,
    )
    assert_equal(_nonzero(probs), 3, "conjunctive support keeps 3")
    assert_true(_close(probs[0], Float32(0.526316), Float32(0.002)), "cc p0")
    assert_true(_close(probs[1], Float32(0.315789), Float32(0.002)), "cc p1")
    assert_true(_close(probs[2], Float32(0.157895), Float32(0.002)), "cc p2")
    assert_equal(probs[3], Float32(0.0), "cc tail dropped by top-k")


def test_topk_tie_group_survives_whole() raises:
    # Upstream cutoff rule: ties are decided per tie
    # group. Three equal logits at k=2 all survive
    # (no weight is strictly greater than another), each
    # with mass 1/3.
    var cfg = SamplerConfig(temperature=Float32(1.0), top_k=2)
    var probs = sampler_distribution(
        _row([Float32(1.0), Float32(1.0), Float32(1.0)]), cfg
    )
    assert_equal(_nonzero(probs), 3, "tie group survives whole")
    for i in range(3):
        assert_true(
            _close(probs[i], Float32(1.0 / 3.0), Float32(0.001)),
            "tie group mass at " + String(i),
        )


def test_minp_config_parser() raises:
    assert_true(
        _close(parse_sample_min_p("0.1"), Float32(0.1), Float32(1e-6)),
        "min_p parses",
    )
    assert_equal(parse_sample_min_p("0"), Float32(0.0), "min_p 0 is legal")
    assert_equal(parse_sample_min_p("1"), Float32(1.0), "min_p 1 is legal")
    var refused = False
    try:
        _ = parse_sample_min_p("1.5")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_MIN_P") != -1
    assert_true(refused, "min_p past 1 refuses naming the env var")
    refused = False
    try:
        _ = parse_sample_min_p("-0.1")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_MIN_P") != -1
    assert_true(refused, "negative min_p refuses naming the env var")


def test_engine_config_sampler_defaults() raises:
    # The EngineConfig fields default to the greedy point, so
    # a launch that sets no sampler env var is the pre-S1
    # engine (process-level proof is the config probe block
    # in tests/run_tests.sh).
    var cfg = EngineConfig(ModelKnobs("m.gguf", 1024, 1))
    assert_equal(cfg.sampler.temperature, Float32(0.0), "cfg temperature")
    assert_equal(cfg.sampler.top_k, 0, "cfg top_k")
    assert_equal(cfg.sampler.top_p, Float32(1.0), "cfg top_p")
    assert_equal(cfg.sampler.seed, UInt64(0), "cfg seed")
    assert_equal(cfg.sampler.min_p, Float32(0.0), "cfg min_p")


def test_config_parsers_accept_and_refuse() raises:
    assert_true(
        _close(parse_sample_temperature("0.7"), Float32(0.7), Float32(1e-6)),
        "temperature parses",
    )
    assert_equal(parse_sample_temperature("0"), Float32(0.0), "temp 0")
    assert_equal(parse_sample_top_k("40"), 40, "top_k parses")
    assert_equal(parse_sample_top_k("0"), 0, "top_k 0 is legal (off)")
    assert_true(
        _close(parse_sample_top_p("0.9"), Float32(0.9), Float32(1e-6)),
        "top_p parses",
    )
    assert_equal(parse_sample_top_p("1"), Float32(1.0), "top_p 1 is legal")
    assert_equal(parse_sample_seed("42"), UInt64(42), "seed parses")
    assert_equal(parse_sample_seed("0"), UInt64(0), "seed 0 is legal")

    var refused = False
    try:
        _ = parse_sample_temperature("-1")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_TEMPERATURE") != -1
    assert_true(refused, "negative temperature refuses naming the env var")

    refused = False
    try:
        _ = parse_sample_temperature("nan")
    except e:
        refused = String(e).find("mojo_engine_config") != -1
    assert_true(refused, "NaN temperature refuses as mojo_engine_config")

    refused = False
    try:
        _ = parse_sample_top_k("-3")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_TOP_K") != -1
    assert_true(refused, "negative top_k refuses naming the env var")

    refused = False
    try:
        _ = parse_sample_top_p("0")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_TOP_P") != -1
    assert_true(refused, "top_p 0 refuses naming the env var")

    refused = False
    try:
        _ = parse_sample_top_p("1.5")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_TOP_P") != -1
    assert_true(refused, "top_p past 1 refuses naming the env var")

    refused = False
    try:
        _ = parse_sample_seed("-1")
    except e:
        refused = String(e).find("MOJO_ENGINE_SAMPLE_SEED") != -1
    assert_true(refused, "negative seed refuses naming the env var")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
