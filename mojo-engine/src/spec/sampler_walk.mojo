# sampler_walk.mojo - distribution construction and the
# correction walk for speculative decoding (Wave PL-SPEC).
#
# Semantic reference (Rust, branch main):
# crates/itak-spec/src/sampler.rs, mirrored function for
# function in behavior (not line by line):
#   - argmax ties break to the LOWEST token id.
#   - distribution(): temperature <= 0 is the one-hot at the
#     argmax; positive temperatures apply a numerically
#     stable softmax over (z - max) / T computed in Float64;
#     top_p in (0, 1) nucleus-truncates (probability
#     descending, ties by lower id) and renormalizes; any
#     other top_p disables truncation.
#   - correct_greedy(): accept the longest proposal prefix
#     equal to the target's own argmaxes; emit the target
#     argmax at the first mismatch, or the bonus row's argmax
#     on full acceptance. This is what makes temperature-0
#     speculative output token-identical to plain greedy.
#   - correct_sampled(): rejection sampling - accept t[i]
#     iff r < min(1, p(t[i]) / q(t[i])); at the first
#     rejection emit a draw from norm(max(0, p - q)); on
#     full acceptance emit a bonus drawn from p[n].
#   - The RNG is the session-owned seeded xorshift64* of
#     crates/itak-spec/src/rng.rs (zero seed remapped to the
#     golden-ratio constant), so a seed means the same draw
#     stream here as in the Rust loop. Greedy rounds draw
#     nothing.
#
# Rows arrive FLAT: a row is (flat list, start, length).
# Every contract violation refuses BY NAME
# (spec_sampler_contract + the entry point), never a panic
# on indexing - the Rust panel-B4 rule.
#
# Diag: the walk emits its verdict (accepted count, first
# rejection) on the diag seam per call from the session; this
# module stays pure apart from its own refusal logging.

from std.math import exp, isinf, isnan

from diag import log_debug
from telemetry import emit_span_oneshot


struct SpecRng(Copyable, Movable):
    """Seeded xorshift64*, the itak-spec rng.rs twin."""

    var state: UInt64

    def __init__(out self, seed: UInt64):
        if seed == 0:
            self.state = UInt64(0x9E3779B97F4A7C15)
        else:
            self.state = seed

    def next_u64(mut self) -> UInt64:
        var x = self.state
        x ^= x >> 12
        x ^= x << 25
        x ^= x >> 27
        self.state = x
        return x * UInt64(0x2545F4914F6CDD1D)

    def next_f64(mut self) -> Float64:
        """The next draw in [0, 1) with 53 bits of precision."""
        return Float64(self.next_u64() >> 11) / Float64(1 << 53)


def spec_argmax_row(
    logits: List[Float32], start: Int, length: Int
) raises -> Int:
    """Argmax over one flat row, lowest id on ties."""
    if length <= 0:
        var _diag_msg_1 = (
"spec_sampler_contract: argmax row is empty; a"
            " distribution needs at least one token"
        )
        _ = emit_span_oneshot("spec_argmax_row")
        _ = log_debug("spec.walk", _diag_msg_1)
        raise Error(_diag_msg_1)
    if start < 0 or start + length > len(logits):
        var _diag_msg_2 = (
"spec_sampler_contract: argmax row ["
            + String(start)
            + ", "
            + String(start + length)
            + ") outside the logits list of "
            + String(len(logits))
        )
        _ = log_debug("spec.walk", _diag_msg_2)
        raise Error(_diag_msg_2)
    var best = 0
    var best_val = logits[start]
    for i in range(1, length):
        if logits[start + i] > best_val:
            best_val = logits[start + i]
            best = i
    return best


def _sort_indices_desc(
    probs: List[Float64], var order: List[Int]
) -> List[Int]:
    """Merge sort of token indices by probability descending,
    ties by lower id first (the Rust nucleus order)."""
    if len(order) <= 1:
        return order^
    var mid = len(order) // 2
    var left = List[Int]()
    var right = List[Int]()
    for i in range(mid):
        left.append(order[i])
    for i in range(mid, len(order)):
        right.append(order[i])
    var l = _sort_indices_desc(probs, left^)
    var r = _sort_indices_desc(probs, right^)
    var out = List[Int](capacity=len(order))
    var i = 0
    var j = 0
    while i < len(l) and j < len(r):
        var a = l[i]
        var b = r[j]
        if probs[a] > probs[b] or (probs[a] == probs[b] and a < b):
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


def spec_distribution(
    logits: List[Float32],
    start: Int,
    length: Int,
    temperature: Float32,
    top_p: Float32,
) raises -> List[Float32]:
    """One probability row from one flat logit row (see the
    module header for the exact construction)."""
    if length <= 0:
        var _diag_msg_3 = (
"spec_sampler_contract: distribution logit row is"
            " empty; a distribution needs at least one token"
        )
        _ = emit_span_oneshot("spec_distribution")
        _ = log_debug("spec.walk", _diag_msg_3)
        raise Error(_diag_msg_3)
    if start < 0 or start + length > len(logits):
        var _diag_msg_4 = (
"spec_sampler_contract: distribution row outside"
            " the logits list"
        )
        _ = log_debug("spec.walk", _diag_msg_4)
        raise Error(_diag_msg_4)
    var out = List[Float32](capacity=length)
    out.resize(length, Float32(0.0))
    if temperature <= Float32(0.0):
        out[spec_argmax_row(logits, start, length)] = Float32(1.0)
        return out^
    var t = Float64(temperature)
    var maxv = Float64(logits[start])
    var max_idx = 0
    for i in range(1, length):
        if Float64(logits[start + i]) > maxv:
            maxv = Float64(logits[start + i])
            max_idx = i
    # Cycle-1 fix L79: a non-finite row maximum would
    # poison every probability and silently mint
    # token 0 downstream; refuse by name.
    if isnan(maxv) or isinf(maxv):
        var _diag_msg_5 = (
"spec_sampler_contract: distribution row maximum"
            " at index "
            + String(start + max_idx)
            + " is not finite ("
            + String(maxv)
            + "); refusing to sample from a non-finite row"
        )
        _ = log_debug("spec.walk", _diag_msg_5)
        raise Error(_diag_msg_5)
    # Cycle-2 fix G106: the max check alone misses a NaN
    # at any non-max position (NaN never wins the max
    # scan's comparisons), and the exp loop would poison
    # the row silently. Scan the whole row: NaN and +Inf
    # refuse by name; -Inf alone stays legal (exp gives
    # it probability 0).
    for i in range(length):
        var v = Float64(logits[start + i])
        if isnan(v) or (isinf(v) and v > 0.0):
            raise Error(
                "spec_sampler_contract: distribution row element"
                " at index "
                + String(start + i)
                + " is not finite ("
                + String(v)
                + "); refusing to sample from a non-finite row"
            )
    var probs = List[Float64](capacity=length)
    probs.resize(length, Float64(0.0))
    var sum = Float64(0.0)
    for i in range(length):
        var p = exp((Float64(logits[start + i]) - maxv) / t)
        probs[i] = p
        sum += p
    if sum > 0.0:
        for i in range(length):
            probs[i] /= sum
    if top_p > Float32(0.0) and top_p < Float32(1.0):
        var order = List[Int](capacity=length)
        for i in range(length):
            order.append(i)
        var sorted_order = _sort_indices_desc(probs, order^)
        var cumulative = Float64(0.0)
        var keep = List[Bool](capacity=length)
        keep.resize(length, False)
        for oi in range(len(sorted_order)):
            var idx = sorted_order[oi]
            keep[idx] = True
            cumulative += probs[idx]
            if cumulative >= Float64(top_p):
                break
        var kept_sum = Float64(0.0)
        for i in range(length):
            if keep[i]:
                kept_sum += probs[i]
            else:
                probs[i] = Float64(0.0)
        if kept_sum > 0.0:
            for i in range(length):
                probs[i] /= kept_sum
    for i in range(length):
        out[i] = Float32(probs[i])
    return out^


def spec_sample_from(probs: List[Float32], r: Float64) raises -> Int:
    """Draw one token from a probability row using a uniform
    draw in [0, 1); the draw scales by the row's actual mass
    (the Rust sample_from contract)."""
    # Cycle-2 fix G278: an empty row refuses by name (the
    # module header's never-a-panic rule); the old body
    # indexed probs[0] in the zero-mass branch.
    if len(probs) == 0:
        raise Error(
            "spec_sampler_contract: sample_from row is empty;"
            " a draw needs at least one token"
        )
    var total = Float64(0.0)
    for i in range(len(probs)):
        total += Float64(probs[i])
    if total <= 0.0:
        var best = 0
        var best_val = probs[0]
        for i in range(1, len(probs)):
            if probs[i] > best_val:
                best_val = probs[i]
                best = i
        return best
    var target = r * total
    var cumulative = Float64(0.0)
    for i in range(len(probs)):
        cumulative += Float64(probs[i])
        if target < cumulative:
            return i
    for i in range(len(probs) - 1, -1, -1):
        if probs[i] > Float32(0.0):
            return i
    return 0


def spec_sample_residual(
    p: List[Float32], q: List[Float32], r: Float64
) raises -> Int:
    """Draw from norm(max(0, p - q)), the correction
    distribution at a rejection; falls back to p itself when
    the residual has no mass (a float-rounding guard, not a
    rule change - the Rust contract)."""
    # Cycle-2 fix G278: mismatched or empty rows refuse by
    # name instead of panicking on q[i] indexing.
    if len(p) == 0 or len(p) != len(q):
        raise Error(
            "spec_sampler_contract: residual rows have "
            + String(len(p))
            + " and "
            + String(len(q))
            + " entries; they must match and be non-empty"
        )
    var total = Float64(0.0)
    var residual = List[Float64](capacity=len(p))
    residual.resize(len(p), Float64(0.0))
    for i in range(len(p)):
        # Cycle-2 fix G049 (residual arm): a non-finite
        # p[i]/q[i] would silently delete that mass
        # (NaN fails d > 0.0); refuse by name like the
        # walk's proposed-token check.
        if (
            isnan(Float64(p[i]))
            or isinf(Float64(p[i]))
            or isnan(Float64(q[i]))
            or isinf(Float64(q[i]))
            or p[i] < Float32(0.0)
            or q[i] < Float32(0.0)
        ):
            raise Error(
                "spec_sampler_contract: residual row element"
                " at index "
                + String(i)
                + " is negative or not finite (p="
                + String(p[i])
                + ", q="
                + String(q[i])
                + "); refusing a non-finite correction walk"
            )
        var d = Float64(p[i]) - Float64(q[i])
        if d > 0.0:
            residual[i] = d
            total += d
    if total <= 0.0:
        return spec_sample_from(p, r)
    var target = r * total
    var cumulative = Float64(0.0)
    for i in range(len(p)):
        cumulative += residual[i]
        if target < cumulative:
            return i
    return spec_sample_from(p, r)


struct SpecWalkOutcome(Copyable, Movable):
    """The correction walk's verdict for one round."""

    var accepted: Int
    """How many leading draft tokens were accepted."""
    var token: Int
    """The token emitted after the accepted prefix: the
    replacement at the first rejection, or the bonus."""
    var first_rejection: Int
    """1-based index of the first rejected draft token, or
    -1 on full acceptance."""

    def __init__(out self, accepted: Int, token: Int, first_rejection: Int):
        self.accepted = accepted
        self.token = token
        self.first_rejection = first_rejection


def correct_greedy(
    p_argmax: List[Int], proposal: List[Int]
) raises -> SpecWalkOutcome:
    """The greedy walk over target argmax rows p[0..=n] and
    proposal tokens t[1..=n] (both 0-based lists here)."""
    var n = len(proposal)
    if len(p_argmax) < n + 1:
        var _diag_msg_6 = (
"spec_sampler_contract: correct_greedy walk over "
            + String(n)
            + " proposal tokens needs "
            + String(n + 1)
            + " target rows (one per token plus the bonus row), got "
            + String(len(p_argmax))
        )
        _ = emit_span_oneshot("correct_greedy")
        _ = log_debug("spec.walk", _diag_msg_6)
        raise Error(_diag_msg_6)
    var accepted = 0
    while accepted < n and proposal[accepted] == p_argmax[accepted]:
        accepted += 1
    if accepted == n:
        return SpecWalkOutcome(n, p_argmax[n], -1)
    return SpecWalkOutcome(accepted, p_argmax[accepted], accepted + 1)


def correct_sampled(
    p_rows: List[Float32],
    q_rows: List[Float32],
    row_len: Int,
    proposal: List[Int],
    mut rng: SpecRng,
) raises -> SpecWalkOutcome:
    """The sampled walk (rejection sampling). p_rows holds
    n+1 flat target distribution rows of row_len, q_rows the
    n flat draft rows aligned with proposal. Draw accounting
    matches the Rust walk: a full-acceptance walk consumes
    n+1 draws, a walk rejected at j consumes j+1."""
    var n = len(proposal)
    var p_row_count = 0
    if row_len > 0:
        p_row_count = len(p_rows) // row_len
    if row_len <= 0 or len(p_rows) < (n + 1) * row_len:
        var _diag_msg_7 = (
"spec_sampler_contract: correct_sampled walk over "
            + String(n)
            + " proposal tokens needs "
            + String(n + 1)
            + " target rows, got "
            + String(p_row_count)
        )
        _ = emit_span_oneshot("correct_sampled")
        _ = log_debug("spec.walk", _diag_msg_7)
        raise Error(_diag_msg_7)
    if len(q_rows) < n * row_len:
        var _diag_msg_8 = (
"spec_sampler_contract: correct_sampled walk over "
            + String(n)
            + " proposal tokens needs "
            + String(n)
            + " draft rows, got "
            + String(len(q_rows) // row_len)
        )
        _ = log_debug("spec.walk", _diag_msg_8)
        raise Error(_diag_msg_8)
    for k in range(n):
        var token = proposal[k]
        if token < 0 or token >= row_len:
            var _diag_msg_9 = (
"spec_sampler_contract: correct_sampled proposal"
                " token "
                + String(token)
                + " at position "
                + String(k)
                + " is outside its rows of "
                + String(row_len)
                + " entries"
            )
            _ = log_debug("spec.walk", _diag_msg_9)
            raise Error(_diag_msg_9)
    for k in range(n):
        var token = proposal[k]
        var p_t = Float64(p_rows[k * row_len + token])
        var q_t = Float64(q_rows[k * row_len + token])
        # Cycle-2 fix G049: a non-finite p_t/q_t would make
        # the ratio NaN, and NaN < 1.0 is false, so the walk
        # would accept with accept_below = 1.0 (certain
        # acceptance of a corrupt row). Refuse by name
        # before any draw is consumed for this token.
        if (
            isnan(p_t)
            or isinf(p_t)
            or isnan(q_t)
            or isinf(q_t)
            or p_t < 0.0
            or q_t < 0.0
        ):
            raise Error(
                "spec_sampler_contract: correct_sampled row element"
                " at position "
                + String(k)
                + " is negative or not finite (p="
                + String(p_t)
                + ", q="
                + String(q_t)
                + "); refusing a non-finite correction walk"
            )
        var ratio: Float64
        if q_t > 0.0:
            ratio = p_t / q_t
        elif p_t > 0.0:
            ratio = Float64(1.0e308)
        else:
            ratio = Float64(0.0)
        var r = rng.next_f64()
        var accept_below = ratio if ratio < 1.0 else Float64(1.0)
        if r < accept_below:
            continue
        var p_row = List[Float32](capacity=row_len)
        var q_row = List[Float32](capacity=row_len)
        for i in range(row_len):
            p_row.append(p_rows[k * row_len + i])
            q_row.append(q_rows[k * row_len + i])
        var replacement = spec_sample_residual(
            p_row, q_row, rng.next_f64()
        )
        _ = log_debug(
            "spec.walk",
            "sampled rejection at "
            + String(k + 1)
            + " replacement "
            + String(replacement),
        )
        return SpecWalkOutcome(k, replacement, k + 1)
    var bonus_row = List[Float32](capacity=row_len)
    for i in range(row_len):
        bonus_row.append(p_rows[n * row_len + i])
    # Cycle-3 fix G065 (S1-33): the bonus row gets the
    # same G049 finiteness gate as every other arm of
    # this walk; without it a NaN bonus row falls
    # through spec_sample_from and silently mints
    # token 0. The check consumes no RNG draws, so the
    # documented n+1 draw accounting on full acceptance
    # is unchanged for every valid row.
    for i in range(row_len):
        var bv = Float64(bonus_row[i])
        if isnan(bv) or isinf(bv):
            raise Error(
                "spec_sampler_contract: correct_sampled bonus row"
                " element at index "
                + String(i)
                + " is not finite ("
                + String(bv)
                + "); refusing a non-finite correction walk"
            )
    var bonus = spec_sample_from(bonus_row, rng.next_f64())
    return SpecWalkOutcome(n, bonus, -1)
