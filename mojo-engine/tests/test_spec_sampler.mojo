# test_spec_sampler.mojo - Wave PL-SPEC: the correction walk
# and distribution construction, proven against hand math and
# the Rust sampler's recorded cases (crates/itak-spec
# sampler.rs tests, re-derived here independently).

from std.testing import TestSuite, assert_true, assert_equal
from std.math import exp

from spec.sampler_walk import (
    SpecRng,
    correct_greedy,
    correct_sampled,
    spec_argmax_row,
    spec_distribution,
    spec_sample_from,
    spec_sample_residual,
)


def _close(a: Float32, b: Float32, tol: Float32) -> Bool:
    var d = a - b
    if d < Float32(0.0):
        d = -d
    return d < tol


def test_argmax_ties_break_low() raises:
    var row = List[Float32]()
    for v in [Float32(1.0), Float32(3.0), Float32(3.0), Float32(2.0)]:
        row.append(v)
    assert_equal(spec_argmax_row(row, 0, 4), 1)
    # Flat-row offsets: the same row embedded at offset 2.
    var flat = List[Float32]()
    flat.append(Float32(9.0))
    flat.append(Float32(9.0))
    for i in range(len(row)):
        flat.append(row[i])
    assert_equal(spec_argmax_row(flat, 2, 4), 1)


def test_distribution_zero_temperature_is_one_hot() raises:
    var row = List[Float32]()
    for v in [Float32(0.0), Float32(2.0), Float32(1.0)]:
        row.append(v)
    var d = spec_distribution(row, 0, 3, Float32(0.0), Float32(1.0))
    assert_equal(len(d), 3)
    assert_true(d[0] == Float32(0.0) and d[1] == Float32(1.0))
    assert_true(d[2] == Float32(0.0))


def test_distribution_softmax_matches_hand_math() raises:
    # logits [0, ln 2] at T=1: [1/3, 2/3]. At T=2: [1, sqrt2]
    # normalized.
    var row = List[Float32]()
    row.append(Float32(0.0))
    row.append(Float32(0.6931471805599453))
    var d = spec_distribution(row, 0, 2, Float32(1.0), Float32(1.0))
    assert_true(_close(d[0], Float32(1.0 / 3.0), Float32(1.0e-6)))
    assert_true(_close(d[1], Float32(2.0 / 3.0), Float32(1.0e-6)))
    var d2 = spec_distribution(row, 0, 2, Float32(2.0), Float32(1.0))
    var expect0 = Float32(1.0 / (1.0 + 1.4142135623730951))
    assert_true(_close(d2[0], expect0, Float32(1.0e-6)))


def test_distribution_nucleus_truncates() raises:
    # Probs [0.5, 0.3, 0.2] via log-prob logits; top_p 0.6
    # keeps {0, 1} (0.5 < 0.6, 0.8 >= 0.6) renormalized to
    # [0.625, 0.375, 0].
    var row = List[Float32]()
    row.append(Float32(-0.6931471805599453))
    row.append(Float32(-1.2039728043259361))
    row.append(Float32(-1.6094379124341003))
    var d = spec_distribution(row, 0, 3, Float32(1.0), Float32(0.6))
    assert_true(_close(d[0], Float32(0.625), Float32(1.0e-5)))
    assert_true(_close(d[1], Float32(0.375), Float32(1.0e-5)))
    assert_true(d[2] == Float32(0.0))


def _dist_refuses(vals: List[Float32]) -> Bool:
    try:
        _ = spec_distribution(vals, 0, len(vals), Float32(1.0), Float32(1.0))
        return False
    except e:
        return String(e).find("spec_sampler_contract") != -1


def test_distribution_nonfinite_elements_refuse_by_name() raises:
    # Cycle-2 fix G106: a NaN or +Inf at ANY position
    # refuses spec_sampler_contract; a -Inf-only row is
    # accepted with probability 0 at that index.
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var r1 = List[Float32]()
    for v in [Float32(0.0), nan_val, Float32(1.0)]:
        r1.append(v)
    assert_true(_dist_refuses(r1), "[0, NaN, 1] must refuse")
    var r2 = List[Float32]()
    for v in [nan_val, Float32(0.0)]:
        r2.append(v)
    assert_true(_dist_refuses(r2), "[NaN, 0] must refuse")
    var r3 = List[Float32]()
    for v in [Float32(0.0), inf, Float32(1.0)]:
        r3.append(v)
    assert_true(_dist_refuses(r3), "[0, +Inf, 1] must refuse")
    var r4 = List[Float32]()
    for v in [inf, nan_val]:
        r4.append(v)
    assert_true(_dist_refuses(r4), "[+Inf, NaN] must refuse")
    var r5 = List[Float32]()
    for v in [Float32(0.0), -inf, Float32(1.0)]:
        r5.append(v)
    var d = spec_distribution(r5, 0, 3, Float32(1.0), Float32(1.0))
    assert_true(d[1] == Float32(0.0), "-Inf keeps probability 0")
    assert_true(
        _close(d[0] + d[2], Float32(1.0), Float32(1.0e-6)),
        "-Inf row still normalizes",
    )


def test_sample_from_and_residual_refuse_bad_rows_by_name() raises:
    # Cycle-2 fix G278: empty / mismatched rows refuse
    # spec_sampler_contract instead of panicking.
    var empty = List[Float32]()
    var refused = False
    try:
        _ = spec_sample_from(empty, Float64(0.5))
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "sample_from([]) must refuse by name")
    refused = False
    try:
        _ = spec_sample_residual(empty, empty, Float64(0.5))
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "residual([], []) must refuse by name")
    var p = List[Float32]()
    p.append(Float32(0.5))
    p.append(Float32(0.5))
    var q = List[Float32]()
    q.append(Float32(1.0))
    refused = False
    try:
        _ = spec_sample_residual(p, q, Float64(0.5))
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "mismatched residual rows must refuse by name")


def test_correct_sampled_nonfinite_refuses_by_name() raises:
    # Cycle-2 fix G049: NaN at the proposed token in p or
    # q refuses before any draw is consumed; a +Inf in p
    # off the proposed token refuses in the residual arm.
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var proposal = List[Int]()
    proposal.append(0)
    # p rows: n+1 = 2 rows of width 2; q rows: 1 row.
    var p_nan = List[Float32]()
    for v in [nan_val, Float32(0.5), Float32(0.5), Float32(0.5)]:
        p_nan.append(v)
    var q_ok = List[Float32]()
    for v in [Float32(0.5), Float32(0.5)]:
        q_ok.append(v)
    var rng = SpecRng(UInt64(7))
    var state_before = rng.state
    var refused = False
    try:
        _ = correct_sampled(p_nan, q_ok, 2, proposal, rng)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "NaN p at proposed token must refuse")
    assert_equal(
        rng.state, state_before, "refusal consumes zero RNG draws"
    )
    var p_ok = List[Float32]()
    for v in [Float32(0.5), Float32(0.5), Float32(0.5), Float32(0.5)]:
        p_ok.append(v)
    var q_nan = List[Float32]()
    for v in [nan_val, Float32(0.5)]:
        q_nan.append(v)
    refused = False
    try:
        _ = correct_sampled(p_ok, q_nan, 2, proposal, rng)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "NaN q at proposed token must refuse")
    # p_t = 0 against q_t = 1 always rejects, so the walk
    # reaches the residual, where the +Inf at index 1
    # refuses by name.
    var p_inf = List[Float32]()
    for v in [Float32(0.0), inf, Float32(0.5), Float32(0.5)]:
        p_inf.append(v)
    var q_one = List[Float32]()
    for v in [Float32(1.0), Float32(0.0)]:
        q_one.append(v)
    refused = False
    try:
        _ = correct_sampled(p_inf, q_one, 2, proposal, rng)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "+Inf in p off the proposed token must refuse")


def test_correct_sampled_bonus_and_negative_refuse_by_name() raises:
    # Cycle-3 fix G065: (S1-33) a NaN or +Inf in the
    # bonus row refuses instead of silently minting
    # token 0 through spec_sample_from; (S2C-F2) a
    # negative q at the proposed token refuses before
    # consuming a draw, and the residual refuses a
    # negative p or q entry by name.
    var inf = Float32(1.0) / Float32(0.0)
    var nan_val = Float32(0.0) * inf
    var proposal = List[Int]()
    proposal.append(0)
    var q_ok = List[Float32]()
    for v in [Float32(0.5), Float32(0.5)]:
        q_ok.append(v)
    # p = q on row 0 accepts with certainty, so the
    # walk reaches the bonus row (row 1).
    var p_bonus_nan = List[Float32]()
    for v in [Float32(0.5), Float32(0.5), nan_val, Float32(0.5)]:
        p_bonus_nan.append(v)
    var rng = SpecRng(UInt64(11))
    var refused = False
    try:
        _ = correct_sampled(p_bonus_nan, q_ok, 2, proposal, rng)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "NaN bonus row must refuse by name")
    var p_bonus_inf = List[Float32]()
    for v in [Float32(0.5), Float32(0.5), Float32(0.5), inf]:
        p_bonus_inf.append(v)
    refused = False
    try:
        _ = correct_sampled(p_bonus_inf, q_ok, 2, proposal, rng)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "+Inf bonus row must refuse by name")
    # Negative q at the proposed token: refuse before
    # any draw is consumed.
    var p_ok = List[Float32]()
    for v in [Float32(0.5), Float32(0.5), Float32(0.5), Float32(0.5)]:
        p_ok.append(v)
    var q_neg = List[Float32]()
    for v in [Float32(-0.5), Float32(0.5)]:
        q_neg.append(v)
    var rng2 = SpecRng(UInt64(13))
    var state_before = rng2.state
    refused = False
    try:
        _ = correct_sampled(p_ok, q_neg, 2, proposal, rng2)
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "negative q at proposed token must refuse")
    assert_equal(
        rng2.state, state_before, "sign refusal consumes zero draws"
    )
    # The residual refuses a negative entry by name.
    var p_neg = List[Float32]()
    for v in [Float32(0.5), Float32(-0.25)]:
        p_neg.append(v)
    var q_half = List[Float32]()
    for v in [Float32(0.5), Float32(0.5)]:
        q_half.append(v)
    refused = False
    try:
        _ = spec_sample_residual(p_neg, q_half, Float64(0.5))
    except e:
        refused = String(e).find("spec_sampler_contract") != -1
    assert_true(refused, "negative residual entry must refuse")


def test_greedy_walk_prefix_bonus_and_refusals() raises:
    var p = List[Int]()
    for v in [10, 20, 30, 40]:
        p.append(v)
    var prop = List[Int]()
    for v in [10, 20, 99]:
        prop.append(v)
    var out = correct_greedy(p, prop)
    assert_equal(out.accepted, 2)
    assert_equal(out.token, 30)
    assert_equal(out.first_rejection, 3)
    var prop2 = List[Int]()
    for v in [10, 20, 30]:
        prop2.append(v)
    var out2 = correct_greedy(p, prop2)
    assert_equal(out2.accepted, 3)
    assert_equal(out2.token, 40)
    assert_equal(out2.first_rejection, -1)
    # Missing bonus row refuses by name.
    var short = List[Int]()
    short.append(10)
    short.append(20)
    try:
        _ = correct_greedy(short, prop2)
        assert_true(False, "short rows must refuse")
    except e:
        assert_true(
            String(e).find("spec_sampler_contract") != -1,
            "refusal names spec_sampler_contract",
        )


def test_sampled_walk_accept_and_residual_reject() raises:
    # p0 = [0.5, 0.5], q0 = [0.25, 0.75], proposal token 1:
    # ratio 2/3. A seeded RNG is not scriptable to exact draws
    # here, so drive the two arms through the primitives the
    # walk composes: sample_from / sample_residual against the
    # recorded Rust expectations, plus a full correct_sampled
    # run whose verdict must be one of the two legal shapes.
    var p = List[Float32]()
    p.append(Float32(0.5))
    p.append(Float32(0.5))
    var q = List[Float32]()
    q.append(Float32(0.25))
    q.append(Float32(0.75))
    # Residual [0.25, 0] normalized [1, 0]: any draw picks 0.
    assert_equal(spec_sample_residual(p, q, Float64(0.99)), 0)
    assert_equal(spec_sample_residual(p, q, Float64(0.0)), 1 - 1)
    # sample_from cumulative order: [0.25, 0.25, 0.5].
    var probs = List[Float32]()
    probs.append(Float32(0.25))
    probs.append(Float32(0.25))
    probs.append(Float32(0.5))
    assert_equal(spec_sample_from(probs, Float64(0.0)), 0)
    assert_equal(spec_sample_from(probs, Float64(0.3)), 1)
    assert_equal(spec_sample_from(probs, Float64(0.9)), 2)
    # Full walk: p rows [p0, p1], q rows [q0], proposal [1].
    var p_rows = List[Float32]()
    for v in [
        Float32(0.5),
        Float32(0.5),
        Float32(0.1),
        Float32(0.9),
    ]:
        p_rows.append(v)
    var q_rows = List[Float32]()
    q_rows.append(Float32(0.25))
    q_rows.append(Float32(0.75))
    var proposal = List[Int]()
    proposal.append(1)
    var rng = SpecRng(UInt64(1234))
    var out = correct_sampled(p_rows, q_rows, 2, proposal, rng)
    assert_true(out.accepted == 0 or out.accepted == 1)
    if out.accepted == 1:
        assert_equal(out.first_rejection, -1)
    else:
        assert_equal(out.first_rejection, 1)
        assert_equal(out.token, 0)


def test_sampled_walk_identical_distributions_always_accept() raises:
    # Deterministic pin (critic cycle 1, L110): when the
    # target row equals the draft row at the proposal
    # position, the acceptance ratio min(1, p/q) is exactly
    # 1, so the walk accepts for ANY seed: accepted == 1 and
    # first_rejection == -1, no shape disjunction.
    var p_rows = List[Float32]()
    for v in [Float32(0.25), Float32(0.75), Float32(0.25), Float32(0.75)]:
        p_rows.append(v)
    var q_rows = List[Float32]()
    q_rows.append(Float32(0.25))
    q_rows.append(Float32(0.75))
    var proposal = List[Int]()
    proposal.append(1)
    for seed in [UInt64(1), UInt64(42), UInt64(1234)]:
        var rng = SpecRng(seed)
        var out = correct_sampled(p_rows, q_rows, 2, proposal, rng)
        assert_equal(out.accepted, 1)
        assert_equal(out.first_rejection, -1)
    # The companion prescribed case (an impossible proposal,
    # q = [1.0, 0.0] against p = [0.5, 0.5], expecting a
    # rejection) is NOT pinned: it contradicts both
    # implementations this test mirrors. sampler_walk.mojo
    # and its Rust reference (crates/itak-spec sampler.rs)
    # both set the ratio to infinity when q_t == 0 and
    # p_t > 0, so the walk accepts with certainty. Recorded
    # as parked in the cycle-1 Batch B lane report for
    # re-disposition; not improvised here.


def test_rng_seed_stream_is_reproducible() raises:
    var a = SpecRng(UInt64(42))
    var b = SpecRng(UInt64(42))
    for _ in range(64):
        assert_true(a.next_u64() == b.next_u64())
    var c = SpecRng(UInt64(43))
    var d = SpecRng(UInt64(42))
    var differ = False
    for _ in range(64):
        if c.next_u64() != d.next_u64():
            differ = True
    assert_true(differ, "different seeds must differ")
    # Zero seed remaps to the golden constant, not a stuck 0.
    var z = SpecRng(UInt64(0))
    assert_true(z.next_u64() != UInt64(0))


def test_sampled_walk_refuses_short_rows_by_name() raises:
    var p_rows = List[Float32]()
    p_rows.append(Float32(0.5))
    p_rows.append(Float32(0.5))
    var q_rows = List[Float32]()
    q_rows.append(Float32(0.25))
    q_rows.append(Float32(0.75))
    var proposal = List[Int]()
    proposal.append(1)
    var rng = SpecRng(UInt64(7))
    try:
        _ = correct_sampled(p_rows, q_rows, 2, proposal, rng)
        assert_true(False, "missing bonus row must refuse")
    except e:
        assert_true(
            String(e).find("spec_sampler_contract") != -1,
            "refusal names spec_sampler_contract",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
