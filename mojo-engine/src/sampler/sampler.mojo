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
#   - The distribution construction is the spec wave's
#     spec_distribution: temperature <= 0 is the one-hot at
#     the argmax; positive temperatures apply a numerically
#     stable softmax over (z - max) / T computed in Float64;
#     top_p in (0, 1) nucleus-truncates (probability
#     descending, ties by lower id) and renormalizes.
#   - The draw itself is spec_sample_from (inverse-CDF over
#     the row's actual mass).
#   - The greedy pick is generate.sampler's greedy_argmax
#     itself, so the temperature-0 path is not a twin of the
#     golden rule, it IS the golden rule.
#
# What this module adds on top of that shelf:
#   - Top-k: the spec distribution has no top-k stage. The
#     filter keeps the k highest-logit indices (ties by
#     lower id, the house tie rule) and the distribution is
#     built over the kept set only, then scattered back into
#     a full-width row. Building over the kept set is exactly
#     equivalent to masking the dropped logits before the
#     softmax (softmax is monotone, and the dropped entries'
#     probability is zero either way, so the nucleus stage
#     sees the same kept mass), and it needs no magic mask
#     constant in the logits.
#   - SamplerConfig: the four knobs (temperature, top_k,
#     top_p, seed) as one validated value. The defaults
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
# (outside (0, 1] or non-finite), sampler_empty_logits (an
# empty row has no distribution and no argmax).

from std.math import isinf, isnan

from diag import log_debug
from generate.sampler import greedy_argmax
from spec.sampler_walk import SpecRng, spec_distribution, spec_sample_from


def validate_sampler_values(
    temperature: Float32, top_k: Int, top_p: Float32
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
            "sampler_bad_top_p: top_p must be in (0, 1], got "
            + String(top_p)
        )


struct SamplerConfig(Copyable, Movable):
    """The four sampling knobs as one validated value.

    Defaults are the greedy point: temperature 0.0, top_k 0
    (filter off), top_p 1.0 (no truncation), seed 0. Any run
    configured with the defaults reproduces the pre-S1
    greedy stream bit for bit (proven in tests/test_sampler
    .mojo against generate()'s own output)."""

    var temperature: Float32
    var top_k: Int
    var top_p: Float32
    var seed: UInt64

    def __init__(
        out self,
        temperature: Float32 = Float32(0.0),
        top_k: Int = 0,
        top_p: Float32 = Float32(1.0),
        seed: UInt64 = UInt64(0),
    ) raises:
        validate_sampler_values(temperature, top_k, top_p)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seed = seed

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


def sampler_topk_indices(
    logits: List[Float32], top_k: Int
) raises -> List[Int]:
    """The indices the top-k filter keeps, best first.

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


def sampler_distribution(
    logits: List[Float32], cfg: SamplerConfig
) raises -> List[Float32]:
    """One full-width probability row from one logits row
    under cfg: greedy is the one-hot at greedy_argmax;
    otherwise top-k first (over the kept set, see the module
    header), then the spec wave's temperature + nucleus
    construction, scattered back to full width with zeros
    outside the kept set."""
    if len(logits) == 0:
        raise Error(
            "sampler_empty_logits: a distribution needs at least"
            " one logit"
        )
    var n = len(logits)
    if cfg.is_greedy():
        var one_hot = List[Float32](capacity=n)
        one_hot.resize(n, Float32(0.0))
        one_hot[greedy_argmax(logits)] = Float32(1.0)
        return one_hot^
    var kept = sampler_topk_indices(logits, cfg.top_k)
    if len(kept) == n:
        return spec_distribution(logits, 0, n, cfg.temperature, cfg.top_p)
    var compact = List[Float32](capacity=len(kept))
    for j in range(len(kept)):
        compact.append(logits[kept[j]])
    var sub = spec_distribution(
        compact, 0, len(compact), cfg.temperature, cfg.top_p
    )
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    for j in range(len(kept)):
        out[kept[j]] = sub[j]
    return out^


struct SampleStats(Copyable, Movable):
    """The last pick's filter record, emitted on the diag
    seam by Sampler.pick and kept on the Sampler so callers
    (and tests) can read the verdict without the seam."""

    var greedy: Bool
    """True when the pick was the temperature-0 argmax."""
    var kept_topk: Int
    """Entries surviving the top-k stage (the full row width
    when greedy or when the filter is off)."""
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
            raise Error(
                "sampler_empty_logits: a pick needs at least one logit"
            )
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
            + " kept_k "
            + String(self.last.kept_topk)
            + " kept_final "
            + String(kept_final)
            + " temperature "
            + String(self.cfg.temperature)
            + " top_k "
            + String(self.cfg.top_k)
            + " top_p "
            + String(self.cfg.top_p),
        )
        return picked
