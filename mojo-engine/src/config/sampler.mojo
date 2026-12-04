# config/sampler.mojo - the sampler module's knobs: the
# full sampler family (Wave S1, src/sampler/).
#
# Owns: SamplerKnobs, its defaults, its parse_* defs, and
# load_sampler. No cross-knob validation: each value's
# rule is per-value, and the sampler module refuses the
# same values again at construction (sampler_bad_*).

from config.core import EnvView, _parse_float, parse_flag

# Wave S1 sampler knobs (2026-11-29): the full sampler
# family (src/sampler/, node PL-SAMPLER). The defaults are
# the greedy point (temperature 0, top_k 0 = filter off,
# top_p 1.0 = no truncation, seed 0), so a launch that sets
# none of these generates exactly the pre-S1 greedy stream.
# Temperature is a plain float knob, not a flag: 0 is
# greedy, any positive value samples. Bad values refuse by
# name at load (the parse_sample_* parsers below), and the
# sampler module refuses the same values again at
# construction (sampler_bad_*), so no path clamps silently.
comptime DEFAULT_SAMPLE_TEMPERATURE = Float32(0.0)
comptime DEFAULT_SAMPLE_TOP_K = 0
comptime DEFAULT_SAMPLE_TOP_P = Float32(1.0)
comptime DEFAULT_SAMPLE_SEED = UInt64(0)
# Adoption lane (2026-12-01): min_p joins the family with
# the upstream MAX sampler (nn.sampling). 0.0 disables the
# min-p filter, so a launch that sets nothing keeps the
# exact pre-adoption distribution.
comptime DEFAULT_SAMPLE_MIN_P = Float32(0.0)
# Cycle-2 fix G079: the distribution construction route.
# full_sort is the standing merge-sort construction
# (default, bit-identical); truncated is the opt-in
# bounded-selection construction that produces the same
# distribution without sorting the whole row.
comptime DEFAULT_SAMPLE_DISTRIBUTION = "full_sort"
# Cycle-2 fix G321: the upstream device sampler's pooled
# route. 0 (default) is the standing per-call proof
# surface; 1 selects the caller-owned UpstreamSampler
# Context whose buffers are allocated once per run.
comptime DEFAULT_SAMPLE_UPSTREAM_POOL = False


struct SamplerKnobs(Copyable, Movable):
    """The sampler module's values."""

    var temperature: Float32
    var top_k: Int
    var top_p: Float32
    var seed: UInt64
    var min_p: Float32
    var distribution: String
    var upstream_pool: Bool

    def __init__(
        out self,
        temperature: Float32 = DEFAULT_SAMPLE_TEMPERATURE,
        top_k: Int = DEFAULT_SAMPLE_TOP_K,
        top_p: Float32 = DEFAULT_SAMPLE_TOP_P,
        seed: UInt64 = DEFAULT_SAMPLE_SEED,
        min_p: Float32 = DEFAULT_SAMPLE_MIN_P,
        distribution: String = DEFAULT_SAMPLE_DISTRIBUTION,
        upstream_pool: Bool = DEFAULT_SAMPLE_UPSTREAM_POOL,
    ):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seed = seed
        self.min_p = min_p
        self.distribution = distribution
        self.upstream_pool = upstream_pool


def _parse_nonnegative_sampler(raw: String, env_name: String) raises -> Int:
    """Shared nonnegative-whole-number parse for the sampler
    knobs (zero is legal there: top_k 0 disables the filter,
    seed 0 is the default the spec RNG remaps)."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be >= 0, got "
            + String(parsed)
        )
    return parsed


def parse_sample_temperature(raw: String) raises -> Float32:
    """MOJO_ENGINE_SAMPLE_TEMPERATURE: 0 is greedy, any
    positive value samples; negative refuses (the sampler
    module's sampler_bad_temperature is the same rule one
    layer down)."""
    var v = _parse_float(raw, "MOJO_ENGINE_SAMPLE_TEMPERATURE")
    if v < Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SAMPLE_TEMPERATURE must"
            " be >= 0 (0 is greedy), got "
            + String(v)
        )
    return v


def parse_sample_top_k(raw: String) raises -> Int:
    """MOJO_ENGINE_SAMPLE_TOP_K: 0 disables the top-k filter."""
    return _parse_nonnegative_sampler(raw, "MOJO_ENGINE_SAMPLE_TOP_K")


def parse_sample_top_p(raw: String) raises -> Float32:
    """MOJO_ENGINE_SAMPLE_TOP_P: the nucleus mass in (0, 1];
    1.0 disables truncation."""
    var v = _parse_float(raw, "MOJO_ENGINE_SAMPLE_TOP_P")
    if v <= Float32(0.0) or v > Float32(1.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SAMPLE_TOP_P must be"
            " in (0, 1], got "
            + String(v)
        )
    return v


def parse_sample_seed(raw: String) raises -> UInt64:
    """MOJO_ENGINE_SAMPLE_SEED: the sampler RNG seed (the
    spec xorshift64* seed; 0 remaps to the golden-ratio
    constant inside SpecRng, as in the spec session)."""
    return UInt64(_parse_nonnegative_sampler(raw, "MOJO_ENGINE_SAMPLE_SEED"))


def parse_sample_min_p(raw: String) raises -> Float32:
    """MOJO_ENGINE_SAMPLE_MIN_P: the min-p threshold in
    [0, 1]; 0.0 disables the filter (the upstream MAX
    sampler's semantics: a token survives when its
    probability is at least min_p times the row's maximum
    probability)."""
    var v = _parse_float(raw, "MOJO_ENGINE_SAMPLE_MIN_P")
    if v < Float32(0.0) or v > Float32(1.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SAMPLE_MIN_P must be"
            " in [0, 1] (0 disables the filter), got "
            + String(v)
        )
    return v


def parse_sample_distribution(raw: String) raises -> String:
    """MOJO_ENGINE_SAMPLE_DISTRIBUTION: the distribution
    construction route (cycle-2 fix G079). full_sort is
    the standing full merge-sort construction; truncated
    selects candidates with a bounded heap walk and skips
    the sort entirely when no truncation is active. Both
    produce the same distribution; full_sort is the named
    opt-out and reproduces the standing stream bit-for-bit.
    """
    if raw == "full_sort" or raw == "truncated":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_SAMPLE_DISTRIBUTION value '"
        + raw
        + "' is not a distribution variant (legal: full_sort,"
        + " truncated)"
    )


def parse_sample_upstream_pool(raw: String) raises -> Bool:
    """MOJO_ENGINE_SAMPLE_UPSTREAM_POOL: route the
    upstream device sampler through the pooled context
    (cycle-2 fix G321)."""
    return parse_flag(raw, "MOJO_ENGINE_SAMPLE_UPSTREAM_POOL")


def load_sampler(view: EnvView) raises -> SamplerKnobs:
    """The sampler module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = SamplerKnobs()
    var raw_sample_t = view.get("MOJO_ENGINE_SAMPLE_TEMPERATURE")
    if raw_sample_t:
        knobs.temperature = parse_sample_temperature(raw_sample_t.value())
    var raw_sample_k = view.get("MOJO_ENGINE_SAMPLE_TOP_K")
    if raw_sample_k:
        knobs.top_k = parse_sample_top_k(raw_sample_k.value())
    var raw_sample_p = view.get("MOJO_ENGINE_SAMPLE_TOP_P")
    if raw_sample_p:
        knobs.top_p = parse_sample_top_p(raw_sample_p.value())
    var raw_sample_seed = view.get("MOJO_ENGINE_SAMPLE_SEED")
    if raw_sample_seed:
        knobs.seed = parse_sample_seed(raw_sample_seed.value())
    var raw_sample_min_p = view.get("MOJO_ENGINE_SAMPLE_MIN_P")
    if raw_sample_min_p:
        knobs.min_p = parse_sample_min_p(raw_sample_min_p.value())
    var raw_sample_dist = view.get("MOJO_ENGINE_SAMPLE_DISTRIBUTION")
    if raw_sample_dist:
        knobs.distribution = parse_sample_distribution(
            raw_sample_dist.value()
        )
    var raw_sample_pool = view.get("MOJO_ENGINE_SAMPLE_UPSTREAM_POOL")
    if raw_sample_pool:
        knobs.upstream_pool = parse_sample_upstream_pool(
            raw_sample_pool.value()
        )
    return knobs^
