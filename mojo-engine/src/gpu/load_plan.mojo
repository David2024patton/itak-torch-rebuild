# load_plan.mojo - the priced load plan and the session
# ledger (Wave H2, 2026-11-29).
#
# One plan, computed BEFORE any device allocation, charging
# every resident pool against one budget in one ledger:
# target weights, target KV at the requested context, the
# prefix pool reservation, the draft state (weights + cache
# + its scratch envelope), and the target scratch envelope.
# The mechanism is Magnitude's single-ledger placement
# (research_notes/every-inference-engine-teardown-2026-11-29,
# move 2), reimplemented here from the description; the
# avoid list is Magnitude's own issue log (#303/#308/#310/
# #314), a catalog of planner-undercharging panics, plus the
# RAD study's warning (rad-study-2026-11-29): an engine that
# prices only some pools fails at an allocation, not at a
# plan. So this plan prices conversion/workspace too, or
# names what it cannot price:
#
#   PRICED, exact: target weights (gpu.weights'
#     weights_total_bytes over the loader's own figures),
#     target KV (gpu.device_kv's kv_total_bytes, the same
#     accounting DeviceKvCache.build reserves; on the
#     cache_fp8 route, kv.cache_fp8's kv_fp8_total_bytes:
#     the elements plus the per-head scale side data,
#     the exact figure DeviceKvCacheFp8.build reserves,
#     with the scale part carried on the plan as
#     kv_scale_bytes and named in the summary), draft
#     weights + draft cache (the speculator's own
#     dflash_device_total_bytes figures, handed in by the
#     caller as fixed bytes + bytes per cache position).
#   PRICED, as an envelope figure: all transient activation
#     and workspace memory, charged at the runtime's flat
#     scratch envelope (GPU_SCRATCH_ENVELOPE_BYTES, the
#     figure gpu/context.mojo has accounted since Wave C),
#     once for the target and once inside the draft's fixed
#     bytes for the draft's own runtime. This engine's
#     upload path creates each device buffer directly from
#     host bytes, so there is no device-side conversion
#     double buffer to price (RAD's unaccounted transient);
#     the host-side staging buffers are host RAM, not device
#     budget.
#   NOT PRICED, by name: MAX DeviceContext internals (the
#     driver context and its signal pools live below the
#     engine's accounting and no engine surface reads their
#     size), and allocator fragmentation headroom (the plan
#     prices exact bytes; whether the caching allocator can
#     place them contiguously is a placement property, not
#     a byte count - the session ledger below accounts the
#     committed totals across a process's builds, which is
#     the part of that failure class a plan can state).
#
# When the priced total exceeds the budget, the plan yields
# in ONE named order, each step applied only as far as
# needed, every figure recomputed from the pricing
# functions (never estimated):
#   1. prefix_pool: the prefix pool reservation drops to 0.
#      It is a reservation for a cache that can regrow; the
#      running model is untouched.
#   2. context: the context length shrinks toward the
#      configured floor (MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_
#      LEN), repricing KV at each candidate; the largest
#      context that fits is the plan's context.
#   3. draft_cache: the draft cache capacity shrinks toward
#      its configured floor (MOJO_ENGINE_LOAD_PLAN_MIN_
#      DRAFT_CACHE_POSITIONS), priced linearly per position.
#   4. refuse: load_plan_over_budget, carrying the fully
#      yielded priced numbers, so the refusal says exactly
#      what did not fit and by how much.
# Weights and scratch never yield: a plan that cannot hold
# the weights is not a smaller model, it is a refusal.
#
# Behavior law: when everything fits, the plan's effective
# figures ARE the requested figures, and a caller that
# builds from the plan builds exactly what it would have
# built without it. The plan only ever changes a build by
# yielding, and every yield is named in the plan and on the
# diagnostic channel (phase `load_plan`, src/diag.mojo).
#
# LoadLedger is the session half: plans are charged when a
# build starts and released when it is torn down, so the
# committed total across every live build in the process is
# one number, checked against the same budget. That is the
# accounting the 2026-11-29 harness event needed: the MAX
# caching allocator failed placing a second model's buffers
# while a first was still resident; under a ledger, that
# shape refuses at the second plan with the committed
# figures named, before any allocation is attempted.
#
# Named refusals: load_plan_bad_input (negative or
# inconsistent plan inputs), load_plan_over_budget (no
# yield makes it fit), load_plan_ledger_over_budget (a
# charge would push the session's committed total over the
# budget), load_plan_ledger_bad_release (releasing more
# than the ledger holds). The pricing functions' own
# refusals (gpu_kv_*) propagate untouched.
# Diag seam: phase `load_plan`.

from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import GPU_SCRATCH_ENVELOPE_BYTES
from gpu.device_kv import kv_total_bytes
from gpu.weights import weights_total_bytes
from kv.cache import LayerKind
from kv.cache_fp8 import kv_fp8_scale_bytes, kv_fp8_total_bytes
from model.model import GlimmerModel


def _checked_add(a: Int, b: Int, what: String) raises -> Int:
    """a + b with overflow refused by name (the budget
    arithmetic pattern from gpu/context.mojo)."""
    if a < 0 or b < 0:
        var _diag_msg_1 = (
"load_plan_bad_input: "
            + what
            + " must not be negative, got "
            + String(a)
            + " + "
            + String(b)
        )
        _ = log_debug("load_plan", _diag_msg_1)
        raise Error(_diag_msg_1)
    var total = a + b
    if total < a:
        var _diag_msg_2 = "load_plan_over_budget: " + what + " overflows"
        _ = log_debug("load_plan", _diag_msg_2)
        raise Error(_diag_msg_2)
    return total


def _plan_total(
    weights: Int, kv: Int, prefix: Int, draft: Int, scratch: Int
) raises -> Int:
    """The plan's charged total from its five pools."""
    var total = _checked_add(weights, kv, "plan total (weights + kv)")
    total = _checked_add(total, prefix, "plan total (+ prefix pool)")
    total = _checked_add(total, draft, "plan total (+ draft)")
    total = _checked_add(total, scratch, "plan total (+ scratch)")
    return total


struct LoadPlan(Copyable, Movable):
    """One priced load plan: the requested figures, the
    effective figures after any yields, and the charged
    total. Built by plan_load; a plan that exists at all
    fits its budget (plan_load refuses otherwise)."""

    var weights_bytes: Int
    var kv_bytes: Int
    # The scale side data inside kv_bytes (Pathways
    # Stage 3): the cache_fp8 route stores per-head F32
    # scales beside its codes, and the plan names that
    # figure on its own line of the read-back so the
    # reservation the builders make is the reservation
    # the plan priced. 0 on every route that stores no
    # side data (f32, bf16).
    var kv_scale_bytes: Int
    var requested_prefix_pool_bytes: Int
    var prefix_pool_bytes: Int
    var draft_bytes: Int
    var scratch_bytes: Int
    var total_bytes: Int
    var budget_bytes: Int
    var requested_context_len: Int
    var context_len: Int
    var requested_draft_cache_capacity: Int
    var draft_cache_capacity: Int
    var yields: String

    def __init__(
        out self,
        weights_bytes: Int,
        kv_bytes: Int,
        kv_scale_bytes: Int,
        requested_prefix_pool_bytes: Int,
        prefix_pool_bytes: Int,
        draft_bytes: Int,
        scratch_bytes: Int,
        total_bytes: Int,
        budget_bytes: Int,
        requested_context_len: Int,
        context_len: Int,
        requested_draft_cache_capacity: Int,
        draft_cache_capacity: Int,
        yields: String,
    ):
        self.weights_bytes = weights_bytes
        self.kv_bytes = kv_bytes
        self.kv_scale_bytes = kv_scale_bytes
        self.requested_prefix_pool_bytes = requested_prefix_pool_bytes
        self.prefix_pool_bytes = prefix_pool_bytes
        self.draft_bytes = draft_bytes
        self.scratch_bytes = scratch_bytes
        self.total_bytes = total_bytes
        self.budget_bytes = budget_bytes
        self.requested_context_len = requested_context_len
        self.context_len = context_len
        self.requested_draft_cache_capacity = requested_draft_cache_capacity
        self.draft_cache_capacity = draft_cache_capacity
        self.yields = yields

    def headroom(self) -> Int:
        """budget - total; never negative on a built plan."""
        return self.budget_bytes - self.total_bytes

    def summary(self) -> String:
        """The plan as one readable line: every pool, the
        total, the budget, the headroom, the effective
        context and draft capacity, and the yields applied.
        This is the line emit_plan puts on the diagnostic
        channel and the line tests assert on."""
        return (
            "plan weights="
            + String(self.weights_bytes)
            + " kv="
            + String(self.kv_bytes)
            + " kv_scale="
            + String(self.kv_scale_bytes)
            + " prefix_pool="
            + String(self.prefix_pool_bytes)
            + " draft="
            + String(self.draft_bytes)
            + " scratch="
            + String(self.scratch_bytes)
            + " total="
            + String(self.total_bytes)
            + " budget="
            + String(self.budget_bytes)
            + " headroom="
            + String(self.headroom())
            + " context="
            + String(self.context_len)
            + " draft_cache="
            + String(self.draft_cache_capacity)
            + " yields="
            + self.yields
        )


def _draft_bytes(
    fixed_bytes: Int, per_position_bytes: Int, capacity: Int
) raises -> Int:
    """Draft state at a cache capacity: fixed bytes (slots,
    norms, the draft runtime's scratch envelope) plus the
    cache priced linearly per position (the device cache's
    own accounting, dflash_device_cache_bytes, is linear in
    capacity)."""
    if capacity < 0 or per_position_bytes < 0:
        var _diag_msg_3 = (
"load_plan_bad_input: draft cache capacity and per-position"
            " bytes must not be negative, got capacity "
            + String(capacity)
            + " per-position "
            + String(per_position_bytes)
        )
        _ = log_debug("load_plan", _diag_msg_3)
        raise Error(_diag_msg_3)
    if capacity != 0 and per_position_bytes > (1 << 62) // capacity:
        var _diag_msg_4 = "load_plan_over_budget: draft cache bytes overflow"
        _ = log_debug("load_plan", _diag_msg_4)
        raise Error(_diag_msg_4)
    return _checked_add(
        fixed_bytes, capacity * per_position_bytes, "draft bytes"
    )


def _kv_price(
    pattern: List[LayerKind],
    kv_heads: Int,
    head_dim: Int,
    context_len: Int,
    cache_dtype: String,
) raises -> Tuple[Int, Int]:
    """(kv bytes, kv scale bytes) at a context for a
    cache route: the figure the route's builder
    reserves, and inside it the scale side data. Every
    route prices its elements through kv_total_bytes at
    the route's dtype; cache_fp8's honest reservation
    adds its per-head F32 scales (kv_fp8_total_bytes,
    the exact figure DeviceKvCacheFp8.build reserves),
    and the scale part rides along so the plan names it
    in its read-back. Every other route stores no side
    data: scale bytes 0."""
    if cache_dtype == "fp8":
        var total = kv_fp8_total_bytes(
            pattern, kv_heads, head_dim, context_len
        )
        var scales = kv_fp8_scale_bytes(
            pattern, kv_heads, head_dim, context_len
        )
        return (total, scales)
    return (
        kv_total_bytes(pattern, kv_heads, head_dim, context_len, cache_dtype),
        0,
    )


def plan_load(
    weights_bytes: Int,
    pattern: List[LayerKind],
    kv_heads: Int,
    head_dim: Int,
    requested_context_len: Int,
    min_context_len: Int,
    prefix_pool_bytes: Int,
    draft_fixed_bytes: Int,
    draft_cache_bytes_per_position: Int,
    requested_draft_cache_capacity: Int,
    min_draft_cache_positions: Int,
    scratch_bytes: Int,
    budget_bytes: Int,
    cache_dtype: String = "f32",
) raises -> LoadPlan:
    """Price one load and settle it against the budget.

    Pure (no device, no allocation): the same figures the
    builders reserve, recomputed here before anything is
    built. Returns the plan when it fits, possibly after
    the named yields; raises load_plan_over_budget with the
    fully yielded figures when nothing fits.

    draft_fixed_bytes carries the draft's weights, norms,
    and its runtime scratch envelope; with no draft, pass
    0 / 0 / 0 for the three draft inputs.

    cache_dtype is the resolved cache route (Pathways
    Stage 1): the KV lines price through the paths
    module's bytes-per-element definition. Stage 3: on
    the cache_fp8 route the KV line is the builder's
    honest reservation (elements plus the per-head
    scale side data), and the plan carries the scale
    figure separately as kv_scale_bytes, named in the
    summary read-back. The draft
    cache's per-position price stays the caller's figure:
    the draft follows the combination's dtype by the
    design's default (Part 7.1), and its repricing is
    the draft axis's own stage.
    """
    if weights_bytes < 0 or prefix_pool_bytes < 0 or scratch_bytes < 0:
        var _diag_msg_5 = (
"load_plan_bad_input: weights, prefix pool and scratch must"
            " not be negative, got weights "
            + String(weights_bytes)
            + " prefix "
            + String(prefix_pool_bytes)
            + " scratch "
            + String(scratch_bytes)
        )
        _ = emit_span_oneshot("plan_load")
        _ = log_debug("load_plan", _diag_msg_5)
        raise Error(_diag_msg_5)
    if draft_fixed_bytes < 0 or draft_cache_bytes_per_position < 0:
        var _diag_msg_6 = (
"load_plan_bad_input: draft figures must not be negative,"
            " got fixed "
            + String(draft_fixed_bytes)
            + " per-position "
            + String(draft_cache_bytes_per_position)
        )
        _ = log_debug("load_plan", _diag_msg_6)
        raise Error(_diag_msg_6)
    if requested_context_len <= 0 or min_context_len <= 0:
        var _diag_msg_7 = (
"load_plan_bad_input: context lengths must be positive, got"
            " requested "
            + String(requested_context_len)
            + " floor "
            + String(min_context_len)
        )
        _ = log_debug("load_plan", _diag_msg_7)
        raise Error(_diag_msg_7)
    if min_context_len > requested_context_len:
        var _diag_msg_8 = (
"load_plan_bad_input: context floor "
            + String(min_context_len)
            + " exceeds the requested context "
            + String(requested_context_len)
        )
        _ = log_debug("load_plan", _diag_msg_8)
        raise Error(_diag_msg_8)
    if requested_draft_cache_capacity < 0 or min_draft_cache_positions < 0:
        var _diag_msg_9 = (
"load_plan_bad_input: draft cache capacities must not be"
            " negative, got requested "
            + String(requested_draft_cache_capacity)
            + " floor "
            + String(min_draft_cache_positions)
        )
        _ = log_debug("load_plan", _diag_msg_9)
        raise Error(_diag_msg_9)
    if min_draft_cache_positions > requested_draft_cache_capacity:
        var _diag_msg_10 = (
"load_plan_bad_input: draft cache floor "
            + String(min_draft_cache_positions)
            + " exceeds the requested capacity "
            + String(requested_draft_cache_capacity)
        )
        _ = log_debug("load_plan", _diag_msg_10)
        raise Error(_diag_msg_10)
    if requested_draft_cache_capacity > 0 and draft_fixed_bytes == 0:
        var _diag_msg_11 = (
"load_plan_bad_input: a draft cache capacity of "
            + String(requested_draft_cache_capacity)
            + " with zero draft fixed bytes prices a draft that does"
            " not exist"
        )
        _ = log_debug("load_plan", _diag_msg_11)
        raise Error(_diag_msg_11)
    if budget_bytes <= 0:
        var _diag_msg_12 = (
"load_plan_bad_input: budget must be positive, got "
            + String(budget_bytes)
        )
        _ = log_debug("load_plan", _diag_msg_12)
        raise Error(_diag_msg_12)

    var priced = _kv_price(
        pattern, kv_heads, head_dim, requested_context_len, cache_dtype
    )
    var kv = priced[0]
    var kv_scales = priced[1]
    var draft = _draft_bytes(
        draft_fixed_bytes,
        draft_cache_bytes_per_position,
        requested_draft_cache_capacity,
    )
    var total = _plan_total(
        weights_bytes, kv, prefix_pool_bytes, draft, scratch_bytes
    )
    if total <= budget_bytes:
        return LoadPlan(
            weights_bytes,
            kv,
            kv_scales,
            prefix_pool_bytes,
            prefix_pool_bytes,
            draft,
            scratch_bytes,
            total,
            budget_bytes,
            requested_context_len,
            requested_context_len,
            requested_draft_cache_capacity,
            requested_draft_cache_capacity,
            String("none"),
        )

    var yields = List[String]()

    # Yield 1: the prefix pool reservation drops to zero.
    var prefix = prefix_pool_bytes
    if prefix > 0:
        prefix = 0
        yields.append(String("prefix_pool"))
        total = _plan_total(weights_bytes, kv, prefix, draft, scratch_bytes)
        if total <= budget_bytes:
            return LoadPlan(
                weights_bytes,
                kv,
                kv_scales,
                prefix_pool_bytes,
                prefix,
                draft,
                scratch_bytes,
                total,
                budget_bytes,
                requested_context_len,
                requested_context_len,
                requested_draft_cache_capacity,
                requested_draft_cache_capacity,
                _join_yields(yields),
            )

    # Yield 2: shrink the context toward its floor, repricing
    # KV at each candidate. KV price is non-decreasing in
    # context (global layers grow linearly with it, windowed
    # layers price at their full window at every context),
    # so the largest fitting context
    # is found by binary search over the pricing function
    # itself, never by a linear estimate.
    var context: Int
    var priced_floor = _kv_price(
        pattern, kv_heads, head_dim, min_context_len, cache_dtype
    )
    var kv_at_floor = priced_floor[0]
    var scales_at_floor = priced_floor[1]
    var total_at_floor = _plan_total(
        weights_bytes, kv_at_floor, prefix, draft, scratch_bytes
    )
    if total_at_floor <= budget_bytes:
        var lo = min_context_len
        var hi = requested_context_len
        # Invariant: lo fits, hi does not (hi is the state
        # that brought us here: over budget at the requested
        # context with the current prefix and draft figures).
        while hi - lo > 1:
            var mid = lo + (hi - lo) // 2
            var kv_mid = _kv_price(
                pattern, kv_heads, head_dim, mid, cache_dtype
            )[0]
            var total_mid = _plan_total(
                weights_bytes, kv_mid, prefix, draft, scratch_bytes
            )
            if total_mid <= budget_bytes:
                lo = mid
            else:
                hi = mid
        context = lo
        var priced_context = _kv_price(
            pattern, kv_heads, head_dim, context, cache_dtype
        )
        kv = priced_context[0]
        kv_scales = priced_context[1]
        total = _plan_total(weights_bytes, kv, prefix, draft, scratch_bytes)
        yields.append(String("context"))
        return LoadPlan(
            weights_bytes,
            kv,
            kv_scales,
            prefix_pool_bytes,
            prefix,
            draft,
            scratch_bytes,
            total,
            budget_bytes,
            requested_context_len,
            context,
            requested_draft_cache_capacity,
            requested_draft_cache_capacity,
            _join_yields(yields),
        )

    # The context sits at its floor from here on.
    context = min_context_len
    kv = kv_at_floor
    kv_scales = scales_at_floor
    total = total_at_floor

    # Yield 3: shrink the draft cache toward its floor,
    # priced linearly per position against what the other
    # pools leave.
    var capacity = requested_draft_cache_capacity
    if capacity > 0 and draft_cache_bytes_per_position > 0:
        var non_cache = _plan_total(
            weights_bytes, kv, prefix, draft_fixed_bytes, scratch_bytes
        )
        var room = budget_bytes - non_cache
        var fits_capacity = room // draft_cache_bytes_per_position
        if fits_capacity >= min_draft_cache_positions:
            if fits_capacity < capacity:
                capacity = fits_capacity
                draft = _draft_bytes(
                    draft_fixed_bytes,
                    draft_cache_bytes_per_position,
                    capacity,
                )
                total = _plan_total(
                    weights_bytes, kv, prefix, draft, scratch_bytes
                )
                yields.append(String("draft_cache"))
                return LoadPlan(
                    weights_bytes,
                    kv,
                    kv_scales,
                    prefix_pool_bytes,
                    prefix,
                    draft,
                    scratch_bytes,
                    total,
                    budget_bytes,
                    requested_context_len,
                    context,
                    requested_draft_cache_capacity,
                    capacity,
                    _join_yields(yields),
                )
            # No shrink: the repricing bought nothing, so
            # the draft_cache yield is NOT recorded and this
            # line does not settle the plan; the plan falls
            # through to the floor state below, unsettled
            # for this line (cycle-2 critic fix G478).
        capacity = min_draft_cache_positions
        draft = _draft_bytes(
            draft_fixed_bytes, draft_cache_bytes_per_position, capacity
        )
        total = _plan_total(weights_bytes, kv, prefix, draft, scratch_bytes)

    # The refusal state has every yield at its limit; name
    # the ones that moved so the message lists all of them.
    if context != requested_context_len:
        yields.append(String("context"))
    if capacity != requested_draft_cache_capacity:
        yields.append(String("draft_cache"))

    var _diag_msg_13 = (
"load_plan_over_budget: priced total "
        + String(total)
        + " B (weights "
        + String(weights_bytes)
        + " + kv "
        + String(kv)
        + " (scales "
        + String(kv_scales)
        + ")"
        + " + prefix_pool "
        + String(prefix)
        + " + draft "
        + String(draft)
        + " + scratch "
        + String(scratch_bytes)
        + ") exceeds the budget "
        + String(budget_bytes)
        + " B after yields ["
        + _join_yields(yields)
        + "]; context floor "
        + String(min_context_len)
        + ", draft cache floor "
        + String(min_draft_cache_positions)
    )
    _ = log_debug("load_plan", _diag_msg_13)
    raise Error(_diag_msg_13)


def _join_yields(yields: List[String]) -> String:
    if len(yields) == 0:
        return String("none")
    var out = String("")
    for i in range(len(yields)):
        if i > 0:
            out += ","
        out += yields[i]
    return out


def plan_for_gpu_model(
    model: GlimmerModel,
    context_len: Int,
    min_context_len: Int,
    prefix_pool_bytes: Int,
    draft_fixed_bytes: Int,
    draft_cache_bytes_per_position: Int,
    draft_cache_capacity: Int,
    min_draft_cache_positions: Int,
    budget_bytes: Int,
    cache_dtype: String = "f32",
) raises -> LoadPlan:
    """plan_load with the target side priced from a loaded
    CPU model: weights from weights_total_bytes (the exact
    figure DeviceWeights.build reserves), KV from the
    model's own layer pattern and geometry, scratch at the
    runtime's envelope figure. The draft figures are the
    caller's (zeros when no draft is configured). This is
    the form the runners use at load: open the CPU model
    (host only), price, emit, then build the device model
    at the plan's effective context. cache_dtype is the
    resolved cache route (Pathways Stage 1), passed
    through to plan_load's KV pricing."""
    return plan_load(
        weights_total_bytes(model),
        model.cfg.kinds.copy(),
        model.cfg.kv_heads,
        model.cfg.head_dim,
        context_len,
        min_context_len,
        prefix_pool_bytes,
        draft_fixed_bytes,
        draft_cache_bytes_per_position,
        draft_cache_capacity,
        min_draft_cache_positions,
        GPU_SCRATCH_ENVELOPE_BYTES,
        budget_bytes,
        cache_dtype,
    )


def emit_plan(plan: LoadPlan) -> String:
    """Emit a settled plan through the diagnostic channel
    (phase `load_plan`) and return the emitted line (""
    when the seam is off), exactly diag.log_debug's
    contract, so tests assert on the same value the
    operator sees."""
    return log_debug("load_plan", plan.summary())


struct LoadLedger(Copyable, Movable):
    """The session ledger: every live build's plan charged
    against one budget in one running total.

    Charge at build, release at teardown (the GpuRuntime
    reservation discipline, one level up): the committed
    total is the sum the process has promised the card,
    across ALL builds alive at once, which is the figure
    the 2026-11-29 allocator event had no way to state.
    peak_bytes remembers the high-water mark for the run
    record. Pure bookkeeping; no device."""

    var budget_bytes: Int
    var committed_bytes: Int
    var peak_bytes: Int
    var live_plans: Int
    # Cycle-1 fix L82: the multiset of live plan totals.
    # The scalar-only check let a foreign plan whose
    # total happened to fit release room it never
    # charged; release now removes exactly one matching
    # entry or refuses.
    var live_totals: List[Int]

    def __init__(out self, budget_bytes: Int):
        self.budget_bytes = budget_bytes
        self.committed_bytes = 0
        self.peak_bytes = 0
        self.live_plans = 0
        self.live_totals = List[Int]()

    @staticmethod
    def new(budget_bytes: Int) raises -> LoadLedger:
        """A ledger over a positive budget (refused by name
        otherwise, like every other budget surface)."""
        if budget_bytes <= 0:
            var _diag_msg_14 = (
"load_plan_bad_input: ledger budget must be positive,"
                " got "
                + String(budget_bytes)
            )
            _ = emit_span_oneshot("emit_plan")
            _ = emit_span_oneshot("new")
            _ = log_debug("load_plan", _diag_msg_14)
            raise Error(_diag_msg_14)
        return LoadLedger(budget_bytes)

    def headroom(self) -> Int:
        return self.budget_bytes - self.committed_bytes

    def charge(mut self, plan: LoadPlan) raises:
        """Charge one build's plan. Refuses by name when the
        charge would push the committed total over the
        budget, carrying the committed figure, the plan's
        total, and the budget."""
        var total = _checked_add(
            self.committed_bytes, plan.total_bytes, "ledger committed total"
        )
        if total > self.budget_bytes:
            var _diag_msg_15 = (
"load_plan_ledger_over_budget: charging a plan of "
                + String(plan.total_bytes)
                + " B over the committed "
                + String(self.committed_bytes)
                + " B ("
                + String(self.live_plans)
                + " live plans) exceeds the budget "
                + String(self.budget_bytes)
                + " B"
            )
            _ = emit_span_oneshot("charge")
            _ = log_debug("load_plan", _diag_msg_15)
            raise Error(_diag_msg_15)
        self.committed_bytes = total
        if total > self.peak_bytes:
            self.peak_bytes = total
        self.live_plans += 1
        self.live_totals.append(plan.total_bytes)
        _ = log_debug(
            "load_plan",
            "ledger charge plan="
            + String(plan.total_bytes)
            + " committed="
            + String(self.committed_bytes)
            + " live="
            + String(self.live_plans),
        )

    def release(mut self, plan: LoadPlan) raises:
        """Return one build's charge at teardown. Releasing
        more than the ledger holds (a double release, or a
        plan that was never charged) refuses by name instead
        of driving the committed total negative, which would
        let a later charge pass against room that does not
        exist (gpu.context's budget_release law, restated
        for plans)."""
        # Cycle-1 fix L82: membership, not magnitude -
        # the released total must be one of the live
        # entries; the scalar checks stay as the outer
        # guard for the empty/oversized cases.
        var found = -1
        for i in range(len(self.live_totals)):
            if self.live_totals[i] == plan.total_bytes:
                found = i
                break
        if (
            self.live_plans <= 0
            or plan.total_bytes > self.committed_bytes
            or found < 0
        ):
            var _diag_msg_16 = (
"load_plan_ledger_bad_release: releasing a plan of "
                + String(plan.total_bytes)
                + " B against the committed "
                + String(self.committed_bytes)
                + " B ("
                + String(self.live_plans)
                + " live plans)"
            )
            _ = emit_span_oneshot("release")
            _ = log_debug("load_plan", _diag_msg_16)
            raise Error(_diag_msg_16)
        _ = self.live_totals.pop(found)
        self.committed_bytes -= plan.total_bytes
        self.live_plans -= 1
        _ = log_debug(
            "load_plan",
            "ledger release plan="
            + String(plan.total_bytes)
            + " committed="
            + String(self.committed_bytes)
            + " live="
            + String(self.live_plans),
        )
