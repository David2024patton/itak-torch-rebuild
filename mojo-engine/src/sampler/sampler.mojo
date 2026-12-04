# sampler.mojo - the full sampler family (Wave S1, node
# PL-SAMPLER): temperature scaling, top-k filtering, and
# top-p (nucleus) filtering over one logits row, plus the
# seeded Sampler that picks one token per row for the plain
# generation loop.
#
# What is reused, not duplicated (the lane rule):
#   - The RNG is the spec wave's SpecRng (spec.sampler_walk):
#     the seeded xorshift64* of crates/itak-spec/src/rng.rs,
#     zero seed remapped to the golden-ratio constant. A seed
#     therefore means the same draw stream here as in the
#     speculative session and in the Rust loop.
#   - The distribution construction WAS the spec wave's
#     spec_distribution until the adoption lane
#     (2026-12-01): sampler_distribution now follows the
#     upstream MAX sampler's reference semantics directly
#     (see its docstring: conjunctive top-k / top-p /
#     min-p predicates over the full row, one
#     renormalization by the kept mass). The spec walk
#     keeps spec_distribution for its own contract. What
#     carries over unchanged: temperature <= 0 is the
#     one-hot at the argmax, and the softmax is the
#     numerically stable (z - max) / T in Float64.
#   - The draw itself is spec_sample_from (inverse-CDF over
#     the row's actual mass).
#   - The greedy pick is generate.sampler's greedy_argmax
#     itself, so the temperature-0 path is not a twin of the
#     golden rule, it IS the golden rule.
#
# What this module adds on top of that shelf:
#   - Top-k: sampler_distribution applies the upstream
#     cutoff semantics over the full row (see its
#     docstring): a token survives when fewer than top_k
#     weights are strictly greater than its own, decided
#     per tie group, so a tie group straddling top_k
#     survives whole and the kept count can EXCEED top_k.
#     Nothing is compacted or rebuilt over a kept set; the
#     predicates act on the full row and the survivors
#     renormalize by their kept mass. The exactly-k helper
#     sampler_topk_indices_exactk is a separate, test-only
#     utility with the strict semantics its name says
#     (exactly min(top_k, width) indices, ties by lower
#     id); it is NOT the distribution's filter.
#   - SamplerConfig: the five knobs (temperature, top_k,
#     top_p, seed, min_p) as one validated value. The defaults
#     (0.0, 0, 1.0, 0) are greedy: temperature 0 selects the
#     greedy path, which calls greedy_argmax and draws
#     NOTHING from the RNG (the spec session's accounting
#     rule), so a default-configured run is bit-identical to
#     the pre-S1 engine.
#   - Per-pick filter stats on the diag seam: every pick
#     emits its mode, the kept counts after the top-k and
#     final filter stages, the chosen token, and its
#     probability, under the phase "sampler.sample".
#
# Named refusals (every bad value refuses by name, never a
# silent clamp): sampler_bad_temperature (negative or
# non-finite), sampler_bad_top_k (negative), sampler_bad_top_p
# (outside (0, 1] or non-finite), sampler_bad_min_p (outside
# [0, 1] or non-finite), sampler_min_p_not_finite (a non-finite
# min_p threshold), sampler_bad_probs (a negative or
# non-finite probability fed to the min-p filter),
# sampler_empty_logits (an empty row has no distribution and
# no argmax).

from std.math import exp, isinf, isnan

from diag import log_debug
from generate.sampler import greedy_argmax
from spec.sampler_walk import SpecRng, spec_sample_from


def validate_sampler_values(
    temperature: Float32,
    top_k: Int,
    top_p: Float32,
    min_p: Float32 = Float32(0.0),
) raises:
    """The sampler family's value rules, shared by
    SamplerConfig's constructor so every construction path
    refuses the same bad values by the same names. (The
    engine config layer refuses the same values earlier, as
    mojo_engine_config naming the env var; this is the
    second, module-level gate for direct constructions.)"""
    if isnan(Float64(temperature)) or isinf(Float64(temperature)):
        raise Error(
            "sampler_bad_temperature: temperature must be finite, got "
            + String(temperature)
        )
    if temperature < Float32(0.0):
        raise Error(
            "sampler_bad_temperature: temperature must be >= 0"
            " (0 is greedy), got "
            + String(temperature)
        )
    if top_k < 0:
        raise Error(
            "sampler_bad_top_k: top_k must be >= 0 (0 disables"
            " the filter), got "
            + String(top_k)
        )
    if isnan(Float64(top_p)) or isinf(Float64(top_p)):
        raise Error(
            "sampler_bad_top_p: top_p must be finite, got " + String(top_p)
        )
    if top_p <= Float32(0.0) or top_p > Float32(1.0):
        raise Error(
            "sampler_bad_top_p: top_p must be in (0, 1], got " + String(top_p)
        )
    if isnan(Float64(min_p)) or isinf(Float64(min_p)):
        raise Error(
            "sampler_bad_min_p: min_p must be finite, got " + String(min_p)
        )
    if min_p < Float32(0.0) or min_p > Float32(1.0):
        raise Error(
            "sampler_bad_min_p: min_p must be in [0, 1] (0 disables"
            " the filter), got "
            + String(min_p)
        )


struct SamplerConfig(Copyable, Movable):
    """The five sampling knobs (temperature, top_k, top_p,
    seed, min_p) as one validated value.

    Defaults are the greedy point: temperature 0.0, top_k 0
    (filter off), top_p 1.0 (no truncation), seed 0. Any run
    configured with the defaults reproduces the pre-S1
    greedy stream bit for bit (proven in tests/test_sampler
    .mojo against generate()'s own output)."""

    var temperature: Float32
    var top_k: Int
    var top_p: Float32
    var seed: UInt64
    var min_p: Float32
    """The min-p threshold in [0, 1] (adoption lane,
    2026-12-01): 0 disables the filter; a positive value
    keeps only tokens whose probability is at least
    min_p times the row's maximum probability (the
    upstream MAX sampler's semantics). Appended after
    seed so existing positional constructions are
    unchanged."""

    def __init__(
        out self,
        temperature: Float32 = Float32(0.0),
        top_k: Int = 0,
        top_p: Float32 = Float32(1.0),
        seed: UInt64 = UInt64(0),
        min_p: Float32 = Float32(0.0),
    ) raises:
        validate_sampler_values(temperature, top_k, top_p, min_p)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seed = seed
        self.min_p = min_p

    def is_greedy(self) -> Bool:
        """Temperature at or below zero is greedy (the Rust
        sampler's rule, and the spec walk's): the pick is
        the argmax and the filters and RNG play no part."""
        return self.temperature <= Float32(0.0)


def _sort_indices_by_logit(
    logits: List[Float32], var order: List[Int]
) -> List[Int]:
    """Merge sort of token indices by logit descending, ties
    by lower id first. The same ordering discipline as the
    spec walk's nucleus sort, keyed on logits instead of
    probabilities (softmax monotonicity makes the two orders
    agree wherever both are defined)."""
    if len(order) <= 1:
        return order^
    var mid = len(order) // 2
    var left = List[Int]()
    var right = List[Int]()
    for i in range(mid):
        left.append(order[i])
    for i in range(mid, len(order)):
        right.append(order[i])
    var l = _sort_indices_by_logit(logits, left^)
    var r = _sort_indices_by_logit(logits, right^)
    var out = List[Int](capacity=len(order))
    var i = 0
    var j = 0
    while i < len(l) and j < len(r):
        var a = l[i]
        var b = r[j]
        if logits[a] > logits[b] or (logits[a] == logits[b] and a < b):
            out.append(a)
            i += 1
        else:
            out.append(b)
            j += 1
    while i < len(l):
        out.append(l[i])
        i += 1
    while j < len(r):
        out.append(r[j])
        j += 1
    return out^


def sampler_topk_indices_exactk(
    logits: List[Float32], top_k: Int
) raises -> List[Int]:
    """Exactly-k index selection, best first. TEST-ONLY:
    this is not the distribution's top-k filter (that one
    keeps tie groups whole and can exceed top_k; see
    sampler_distribution).

    top_k 0 (or any top_k at or past the row width) disables
    the filter and keeps the whole row in id order. A
    positive top_k keeps exactly min(top_k, width) indices:
    the highest logits, ties by lower id."""
    if top_k < 0:
        raise Error(
            "sampler_bad_top_k: top_k must be >= 0 (0 disables"
            " the filter), got "
            + String(top_k)
        )
    var n = len(logits)
    var all = List[Int](capacity=n)
    for i in range(n):
        all.append(i)
    if top_k == 0 or top_k >= n:
        return all^
    var sorted_order = _sort_indices_by_logit(logits, all^)
    var kept = List[Int](capacity=top_k)
    for i in range(top_k):
        kept.append(sorted_order[i])
    return kept^


def sampler_kept_topk(width: Int, top_k: Int) -> Int:
    """How many entries survive the top-k stage of a row of
    the given width: the whole row when the filter is off or
    wider than the row, else exactly top_k. Pure arithmetic,
    stated once so the stats line and the tests agree."""
    if top_k <= 0 or top_k >= width:
        return width
    return top_k


def _sort_indices_by_weight(
    weights: List[Float64], var order: List[Int]
) -> List[Int]:
    """Merge sort of token indices by softmax weight
    descending, ties by lower id first (the upstream
    cutoff predicate's order: strictly-greater counts and
    masses are computed per tie group in this order)."""
    if len(order) <= 1:
        return order^
    var mid = len(order) // 2
    var left = List[Int]()
    var right = List[Int]()
    for i in range(mid):
        left.append(order[i])
    for i in range(mid, len(order)):
        right.append(order[i])
    var l = _sort_indices_by_weight(weights, left^)
    var r = _sort_indices_by_weight(weights, right^)
    var out = List[Int](capacity=len(order))
    var i = 0
    var j = 0
    while i < len(l) and j < len(r):
        var a = l[i]
        var b = r[j]
        if weights[a] > weights[b] or (weights[a] == weights[b] and a < b):
            out.append(a)
            i += 1
        else:
            out.append(b)
            j += 1
    while i < len(l):
        out.append(l[i])
        i += 1
    while j < len(r):
        out.append(r[j])
        j += 1
    return out^


def sampler_minp_filter(
    probs: List[Float32], min_p: Float32
) raises -> List[Float32]:
    """The min-p stage (adoption lane, 2026-12-01), with
    the upstream MAX sampler's semantics (nn.sampling:
    apply_min_p_mask): the threshold is min_p times the
    row's maximum probability; entries below it are zeroed
    and the survivors renormalize by their own kept mass.
    min_p 0 returns the row unchanged. The maximum entry
    always survives (its probability is the threshold's
    base), so the kept mass is positive on any row with
    positive mass."""
    # Cycle-1 fix L40: NaN passed the range check below
    # (every comparison with NaN is false) and silently
    # filtered nothing. Non-finite refuses by name.
    if isnan(Float64(min_p)) or isinf(Float64(min_p)):
        raise Error(
            "sampler_min_p_not_finite: min_p must be finite, got "
            + String(min_p)
        )
    if min_p < Float32(0.0) or min_p > Float32(1.0):
        raise Error(
            "sampler_bad_min_p: min_p must be in [0, 1] (0 disables"
            " the filter), got "
            + String(min_p)
        )
    # Cycle-2 fix G428: the probability row itself is
    # validated too - a NaN or negative entry would pass
    # through the filter unrenormalized and be sampled
    # from downstream, far from the cause.
    for i in range(len(probs)):
        if (
            isnan(Float64(probs[i]))
            or isinf(Float64(probs[i]))
            or probs[i] < Float32(0.0)
        ):
            raise Error(
                "sampler_bad_probs: probability at index "
                + String(i)
                + " is negative or not finite ("
                + String(probs[i])
                + ")"
            )
    var out = List[Float32](capacity=len(probs))
    for i in range(len(probs)):
        out.append(probs[i])
    if min_p <= Float32(0.0) or len(probs) == 0:
        return out^
    var max_prob = Float32(0.0)
    for i in range(len(probs)):
        if probs[i] > max_prob:
            max_prob = probs[i]
    var threshold = min_p * max_prob
    var kept_sum = Float64(0.0)
    for i in range(len(out)):
        if out[i] < threshold:
            out[i] = Float32(0.0)
        else:
            kept_sum += Float64(out[i])
    if kept_sum > 0.0:
        for i in range(len(out)):
            out[i] = Float32(Float64(out[i]) / kept_sum)
    return out^


def sampler_distribution(
    logits: List[Float32], cfg: SamplerConfig
) raises -> List[Float32]:
    """One full-width probability row from one logits row
    under cfg: greedy is the one-hot at greedy_argmax.

    The sampled construction follows the upstream MAX
    sampler's reference semantics (adoption lane,
    2026-12-01; the semantics its fuzz corpus pins and
    its device kernel implements), stated once here:
      - weights e_i = exp((z_i - max) / T) in Float64,
        total = sum of the UNMASKED weights;
      - min-p mask: a weight below min_p (the max weight
        is 1 after the max shift, so this is exactly
        prob_i < min_p * max_prob) is zeroed;
      - a token survives iff BOTH predicates hold on the
        full row: fewer than top_k weights are strictly
        greater than its weight (top_k 0 or past the row
        keeps the whole row), AND the strictly-greater
        weights' mass is at most top_p * total;
      - survivors renormalize by their own kept mass.
    The predicates are conjunctive over the full row: no
    stage renormalizes before the next, which is the
    point the upstream fuzz corpus caught (renormalize
    by the masked kept mass, not the unmasked budget).
    Ties are decided per tie group: a group survives or
    fails together, so a tie straddling top_k keeps the
    whole group (upstream's cutoff rule). This replaces
    the pre-adoption composition (top-k compacting, then
    the spec walk's nucleus over the compacted row),
    whose combined top-k + top-p masses disagreed with
    the upstream kernel by up to 0.0154 at d=200064 in
    the adoption window's first leg; the spec walk keeps
    its own spec_distribution for the speculative
    contract, untouched."""
    if len(logits) == 0:
        raise Error(
            "sampler_empty_logits: a distribution needs at least one logit"
        )
    var n = len(logits)
    if cfg.is_greedy():
        var one_hot = List[Float32](capacity=n)
        one_hot.resize(n, Float32(0.0))
        one_hot[greedy_argmax(logits)] = Float32(1.0)
        return one_hot^
    var t = Float64(cfg.temperature)
    var maxv = Float64(logits[0])
    var max_idx = 0
    for i in range(1, n):
        if Float64(logits[i]) > maxv:
            maxv = Float64(logits[i])
            max_idx = i
    # Cycle-1 fix L79: the spec walk twin's finiteness
    # gate (spec_distribution) - a non-finite row
    # maximum refuses by the shared contract name.
    if isnan(maxv) or isinf(maxv):
        raise Error(
            "spec_sampler_contract: distribution row maximum"
            " at index "
            + String(max_idx)
            + " is not finite ("
            + String(maxv)
            + "); refusing to sample from a non-finite row"
        )
    var weights = List[Float64](capacity=n)
    weights.resize(n, Float64(0.0))
    var total = Float64(0.0)
    for i in range(n):
        # Cycle-2 fix G032: a NaN at a non-max position
        # never trips the max gate above (NaN comparisons
        # are false) and would silently poison the row
        # into an all-zero distribution; refuse by name.
        # (+Inf at a non-max position is impossible once
        # maxv is finite, and -Inf correctly yields
        # weight 0, so NaN is the per-element check.)
        if isnan(Float64(logits[i])):
            raise Error(
                "spec_sampler_contract: distribution row element"
                " at index "
                + String(i)
                + " is NaN; refusing to sample from a non-finite row"
            )
        var e = exp((Float64(logits[i]) - maxv) / t)
        weights[i] = e
        total += e
    if cfg.min_p > Float32(0.0):
        var mp = Float64(cfg.min_p)
        for i in range(n):
            if weights[i] < mp:
                weights[i] = Float64(0.0)
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    var sorted_order = _sort_indices_by_weight(weights, order^)
    var k_eff = n
    if cfg.top_k > 0 and cfg.top_k < n:
        k_eff = cfg.top_k
    var p_budget = Float64(cfg.top_p) * total
    var keep = List[Bool](capacity=n)
    keep.resize(n, False)
    var kept_mass = Float64(0.0)
    var kept_count = 0
    var pos = 0
    while pos < len(sorted_order):
        var group_end = pos + 1
        while (
            group_end < len(sorted_order)
            and weights[sorted_order[group_end]] == weights[sorted_order[pos]]
        ):
            group_end += 1
        # count_above is the group start (every earlier
        # entry is strictly greater); mass_above is the
        # kept prefix mass, which equals the
        # strictly-greater mass because groups are
        # processed in descending order and a failing
        # group ends the walk (both predicates are
        # monotone along the order).
        var count_above = pos
        var mass_above = kept_mass
        var w = weights[sorted_order[pos]]
        if w <= Float64(0.0):
            break
        if count_above >= k_eff or mass_above > p_budget:
            break
        for gi in range(pos, group_end):
            keep[sorted_order[gi]] = True
            kept_mass += weights[sorted_order[gi]]
            kept_count += 1
        pos = group_end
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    if kept_mass > 0.0:
        for i in range(n):
            if keep[i]:
                out[i] = Float32(weights[i] / kept_mass)
    _ = log_debug(
        "sampler.sample",
        "distribution kept "
        + String(kept_count)
        + " of "
        + String(n)
        + " (temperature "
        + String(cfg.temperature)
        + ", top_k "
        + String(cfg.top_k)
        + ", top_p "
        + String(cfg.top_p)
        + ", min_p "
        + String(cfg.min_p)
        + ")",
    )
    return out^


struct SampleStats(Copyable, Movable):
    """The last pick's filter record, emitted on the diag
    seam by Sampler.pick and kept on the Sampler so callers
    (and tests) can read the verdict without the seam."""

    var greedy: Bool
    """True when the pick was the temperature-0 argmax."""
    var kept_topk: Int
    """The top-k stage's arithmetic count: min(top_k, width),
    or the full row width when greedy or when the filter is
    off. Under the upstream cutoff semantics a tie group
    straddling top_k survives whole, so kept_final can
    exceed this count on exact ties; kept_final is the
    measured support."""
    var kept_final: Int
    """Entries with nonzero probability after every filter
    (1 when greedy)."""
    var chosen: Int
    """The picked token id."""
    var chosen_prob: Float32
    """The picked token's probability (1.0 when greedy)."""

    def __init__(out self):
        self.greedy = False
        self.kept_topk = 0
        self.kept_final = 0
        self.chosen = -1
        self.chosen_prob = Float32(0.0)


struct Sampler(Copyable, Movable):
    """One seeded picking state for a generation run.

    Owns the run's SpecRng: a run is a (config, prompt)
    pair, and the same seed over the same logits rows
    reproduces the same token stream (proven in the tests).
    Greedy picks draw nothing, matching the spec session's
    draw accounting."""

    var cfg: SamplerConfig
    var rng: SpecRng
    var last: SampleStats

    def __init__(out self, cfg: SamplerConfig):
        self.cfg = cfg.copy()
        self.rng = SpecRng(cfg.seed)
        self.last = SampleStats()

    def pick(mut self, logits: List[Float32]) raises -> Int:
        """Pick one token from one logits row."""
        if len(logits) == 0:
            raise Error("sampler_empty_logits: a pick needs at least one logit")
        if self.cfg.is_greedy():
            var token = greedy_argmax(logits)
            self.last.greedy = True
            self.last.kept_topk = len(logits)
            self.last.kept_final = 1
            self.last.chosen = token
            self.last.chosen_prob = Float32(1.0)
            _ = log_debug(
                "sampler.sample",
                "greedy token "
                + String(token)
                + " (temperature 0, no rng draw)",
            )
            return token
        var probs = sampler_distribution(logits, self.cfg)
        var picked = spec_sample_from(probs, self.rng.next_f64())
        var kept_final = 0
        for i in range(len(probs)):
            if probs[i] > Float32(0.0):
                kept_final += 1
        self.last.greedy = False
        self.last.kept_topk = sampler_kept_topk(len(logits), self.cfg.top_k)
        self.last.kept_final = kept_final
        self.last.chosen = picked
        self.last.chosen_prob = probs[picked]
        _ = log_debug(
            "sampler.sample",
            "sampled token "
            + String(picked)
            + " prob "
            + String(probs[picked])
            + " kept_final "
            + String(kept_final)
            + " kept_topk_arithmetic "
            + String(self.last.kept_topk)
            + " temperature "
            + String(self.cfg.temperature)
            + " top_k "
            + String(self.cfg.top_k)
            + " top_p "
            + String(self.cfg.top_p),
        )
        return picked
