# config/load_plan.mojo - the load-plan module's knobs:
# the priced load plan (Wave H2, src/gpu/load_plan.mojo).
#
# Owns: LoadPlanKnobs, its defaults, its parse_* defs,
# load_load_plan, and validate_load_plan (the floor-vs-
# context rule: the floors are this module's own; the
# context length they are checked against is the model
# module's value, handed in as a plain Int).

from config.core import EnvView, _parse_positive, parse_flag

# Wave H2 knobs (2026-11-29): the priced load plan
# (src/gpu/load_plan.mojo). LOAD_PLAN is the experiment
# flag, off by default under the repo rule: with it off,
# loads are exactly what they were before the plan existed;
# with it on, every GPU load is priced before allocation
# and a load that only fits by yielding builds at the
# yielded figures. PREFIX_POOL_BYTES is the reservation
# charged for the prefix cache pool (lane H5's pool; 0 =
# no reservation, the honest figure until that cache
# exists). The two MIN_ knobs are the yield floors: the
# context yield never shrinks below
# LOAD_PLAN_MIN_CONTEXT_LEN and the draft cache yield
# never below LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS; both
# are config because how small a serving is still useful
# is an operator fact, not a compiled constant.
comptime DEFAULT_LOAD_PLAN = False
comptime DEFAULT_PREFIX_POOL_BYTES = 0
comptime DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN = 4096
comptime DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS = 1024


struct LoadPlanKnobs(Copyable, Movable):
    """The load-plan module's values."""

    var enabled: Bool
    var prefix_pool_bytes: Int
    var min_context_len: Int
    var min_draft_cache_positions: Int

    def __init__(
        out self,
        enabled: Bool = DEFAULT_LOAD_PLAN,
        prefix_pool_bytes: Int = DEFAULT_PREFIX_POOL_BYTES,
        min_context_len: Int = DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN,
        min_draft_cache_positions: Int = (
            DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS
        ),
    ):
        self.enabled = enabled
        self.prefix_pool_bytes = prefix_pool_bytes
        self.min_context_len = min_context_len
        self.min_draft_cache_positions = min_draft_cache_positions


def parse_load_plan(raw: String) raises -> Bool:
    """MOJO_ENGINE_LOAD_PLAN: price every GPU load before
    allocation (Wave H2)."""
    return parse_flag(raw, "MOJO_ENGINE_LOAD_PLAN")


def parse_prefix_pool_bytes(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_POOL_BYTES: the prefix pool
    reservation charged in the load plan."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_PREFIX_POOL_BYTES is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_PREFIX_POOL_BYTES must not"
            " be negative, got "
            + String(parsed)
        )
    return parsed


def parse_load_plan_min_context_len(raw: String) raises -> Int:
    """MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN: the context
    yield's floor."""
    return _parse_positive(raw, "MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN")


def parse_load_plan_min_draft_cache_positions(raw: String) raises -> Int:
    """MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS: the
    draft cache yield's floor."""
    return _parse_positive(
        raw, "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS"
    )


def load_load_plan(view: EnvView) raises -> LoadPlanKnobs:
    """The load-plan module's values: the recorded
    defaults, each overridden by its env value when the
    view has one."""
    var knobs = LoadPlanKnobs()
    var raw_load_plan = view.get("MOJO_ENGINE_LOAD_PLAN")
    if raw_load_plan:
        knobs.enabled = parse_load_plan(raw_load_plan.value())
    var raw_prefix = view.get("MOJO_ENGINE_PREFIX_POOL_BYTES")
    if raw_prefix:
        knobs.prefix_pool_bytes = parse_prefix_pool_bytes(raw_prefix.value())
    var raw_min_ctx = view.get("MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN")
    if raw_min_ctx:
        knobs.min_context_len = parse_load_plan_min_context_len(
            raw_min_ctx.value()
        )
    var raw_min_draft = view.get(
        "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS"
    )
    if raw_min_draft:
        knobs.min_draft_cache_positions = (
            parse_load_plan_min_draft_cache_positions(raw_min_draft.value())
        )
    return knobs^


def validate_load_plan(knobs: LoadPlanKnobs, context_len: Int) raises:
    """The load-plan module's cross-knob rule: the context
    yield floor must not exceed the context it floors."""
    if knobs.min_context_len > context_len:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN"
            " ("
            + String(knobs.min_context_len)
            + ") exceeds MOJO_ENGINE_CONTEXT_LEN ("
            + String(context_len)
            + ")"
        )
