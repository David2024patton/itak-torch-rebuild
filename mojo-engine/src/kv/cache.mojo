# cache.mojo - the KV cache (Mojo/MAX engine, Wave B lane B1).
#
# Mirror of the Rust twin crates/attention/src/cache.rs in
# semantics, layout, and error-naming spirit: every failure is a
# typed refusal BY NAME (the kv_* family below), and no path ever
# substitutes placeholder data for a position it does not hold.
#
# Storage layout is flat f32 rows: one row per position (global
# layers) or per ring slot (windowed layers), each row holding
# [num_kv_heads][head_dim] for keys and the same for values.
# Windowed rows are allocated once at construction, exactly
# `window` slots; the slot for a position is position % window,
# and slot_position tracks which absolute position each ring
# slot currently holds. Global rows grow by append.
#
# Checkpoint/rewind (Wave PL-SPEC, 2026-11-29): the E2
# pattern from crates/itak-spec + cpu-compute. checkpoint(rows)
# bounds a speculative verify block: global layers need no
# snapshot (rewind truncates their append lists), windowed
# layers snapshot exactly the ring slots the bounded block
# can overwrite (one slot per position in [base, base+rows)).
# rewind_to(cp, to) keeps the committed prefix [base, to):
# global lists truncate to `to`, and a snapshotted slot is
# restored only when its guarded position is >= `to` (a slot
# whose guarded position was committed keeps the row the
# verify block wrote). release(cp) drops the snapshot. One
# live checkpoint at a time; nesting refuses by name. Every
# event emits on the diag seam with its sizes. Named refusals:
# kv_checkpoint_bad_bound / kv_checkpoint_busy /
# kv_checkpoint_layer_drift /
# kv_checkpoint_bound_exceeds_window / kv_checkpoint_not_live /
# kv_rewind_out_of_range.
#
# Sizes are parameters everywhere (layer count and kinds from
# the pattern, num_kv_heads, head_dim, context for accounting);
# the Glimmer numbers (52 layers, window 2048) appear only in
# glimmer_layer_pattern() below.
#
# CPU-true storage (List[Float32]); the device seam is the row
# access functions (key / value / key_row / value_row), which
# are the only way readers (Wave B lane B2 attention) consume
# this cache.
#
# Named refusals: kv_zero_dimension / kv_invalid_window /
# kv_size_overflow / kv_invalid_layer / kv_shape_mismatch /
# kv_out_of_order_position / kv_position_evicted /
# kv_position_not_written / kv_invalid_kv_head.


from config.kv import env_or_file_value
from config.paths import cache_bytes_per_element
from diag import log_debug

comptime INT_MAX = 9223372036854775807

# Cycle-2 fix G072: the append diag line's modes, from
# MOJO_ENGINE_KV_APPEND_DIAG (off / sampled / every),
# resolved once per cache at construction: the standing
# code built the line (and paid log_debug's getenv) on
# every append of every layer.
comptime KV_APPEND_DIAG_OFF = 0
comptime KV_APPEND_DIAG_SAMPLED = 1
comptime KV_APPEND_DIAG_EVERY = 2


def resolve_kv_append_diag() raises -> Tuple[Int, Int]:
    """(mode, every) for MOJO_ENGINE_KV_APPEND_DIAG,
    resolved through config.kv.env_or_file_value
    (cycle-3 critic fix G011: the settings file layered
    under the environment, so a file value reaches this
    resolver and the environment still overrides it).
    Unset reads as off, the default.
    sampled requires MOJO_ENGINE_KV_APPEND_DIAG_EVERY as
    a positive integer; any other spelling refuses by
    name, here at construction, never mid-run."""
    var raw = env_or_file_value("MOJO_ENGINE_KV_APPEND_DIAG")
    if raw == "" or raw == "off":
        return (KV_APPEND_DIAG_OFF, 0)
    if raw == "every":
        return (KV_APPEND_DIAG_EVERY, 0)
    if raw == "sampled":
        var n_raw = env_or_file_value("MOJO_ENGINE_KV_APPEND_DIAG_EVERY")
        var n: Int
        try:
            n = Int(n_raw)
        except:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_KV_APPEND_DIAG"
                "=sampled needs MOJO_ENGINE_KV_APPEND_DIAG_EVERY"
                " as a positive integer, got '"
                + n_raw
                + "'"
            )
        if n <= 0:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_KV_APPEND_DIAG"
                "=sampled needs MOJO_ENGINE_KV_APPEND_DIAG_EVERY"
                " as a positive integer, got '"
                + n_raw
                + "'"
            )
        return (KV_APPEND_DIAG_SAMPLED, n)
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_APPEND_DIAG must"
        " be off, sampled, or every, got '"
        + raw
        + "'"
    )


# Cycle-2 fix G204: the two KV route knobs, resolved
# here at construction like the append diag above (the
# registry carries both in the [kv] section). Growth:
# append is the standing route (global layers start
# empty and grow per append); prealloc_context reserves
# the full context at construction. Read seam: copy is
# the standing route (every row read copies out);
# borrow hands in-process consumers a read-only span
# over the backing list.
comptime KV_READ_SEAM_COPY = 0
comptime KV_READ_SEAM_BORROW = 1


def resolve_kv_global_growth() raises -> String:
    """MOJO_ENGINE_KV_GLOBAL_GROWTH: append or
    prealloc_context; unset reads as append, the
    standing default. Any other spelling refuses by
    name at construction."""
    var raw = env_or_file_value("MOJO_ENGINE_KV_GLOBAL_GROWTH")
    if raw == "" or raw == "append":
        return String("append")
    if raw == "prealloc_context":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_GLOBAL_GROWTH must"
        " be append or prealloc_context, got '"
        + raw
        + "'"
    )


def resolve_kv_read_seam() raises -> Int:
    """MOJO_ENGINE_KV_READ_SEAM: copy or borrow; unset
    reads as copy, the standing default. Any other
    spelling refuses by name at construction."""
    var raw = env_or_file_value("MOJO_ENGINE_KV_READ_SEAM")
    if raw == "" or raw == "copy":
        return KV_READ_SEAM_COPY
    if raw == "borrow":
        return KV_READ_SEAM_BORROW
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_READ_SEAM must"
        " be copy or borrow, got '"
        + raw
        + "'"
    )


# ---------------------------------------------------------------------------
# Checked size arithmetic (Rust checked_mul spirit: a size that
# does not fit refuses by name, never wraps into a small one)
# ---------------------------------------------------------------------------


def checked_mul(a: Int, b: Int, what: String) raises -> Int:
    if a < 0 or b < 0:
        var _refusal_msg_31 = (
            "kv_zero_dimension: "
            + what
            + " must not be negative, got "
            + String(a)
            + " * "
            + String(b)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_31)
        raise Error(_refusal_msg_31)
    if a != 0 and b > INT_MAX // a:
        var _refusal_msg_30 = (
            "kv_size_overflow: "
            + what
            + " ("
            + String(a)
            + " * "
            + String(b)
            + ") overflows the addressable size"
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_30)
        raise Error(_refusal_msg_30)
    return a * b


def checked_add(a: Int, b: Int, what: String) raises -> Int:
    if b > 0 and a > INT_MAX - b:
        var _refusal_msg_29 = "kv_size_overflow: " + what + " overflows the addressable size"
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_29)
        raise Error(_refusal_msg_29)
    return a + b


# ---------------------------------------------------------------------------
# LayerKind: Global | Windowed(window)
# ---------------------------------------------------------------------------


struct LayerKind(Copyable, Equatable, Movable):
    """How one layer stores its keys and values.

    is_global selects full history; otherwise window is the
    ring capacity in positions (also the attention window) and
    must be positive. Build windowed kinds through
    make_windowed so a zero window refuses by name at the
    point of construction; KvCache.new re-checks every kind,
    so a zero window smuggled in through the raw fields is
    refused there too (the Rust twin checks both places).
    """

    var is_global: Bool
    var window: Int

    def __init__(out self, is_global: Bool, window: Int):
        self.is_global = is_global
        self.window = window

    @staticmethod
    def make_global() -> LayerKind:
        return LayerKind(True, 0)

    @staticmethod
    def make_windowed(window: Int) raises -> LayerKind:
        if window <= 0:
            var _refusal_msg_28 = (
                "kv_invalid_window: sliding window must be positive, got "
                + String(window)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_28)
            raise Error(_refusal_msg_28)
        return LayerKind(False, window)

    def window_size(self) -> Int:
        """The window for windowed layers, 0 for global layers
        (the Rust twin's Option, flattened: check is_global)."""
        if self.is_global:
            return 0
        return self.window

    def describe(self) -> String:
        if self.is_global:
            return "global"
        return "windowed(" + String(self.window) + ")"


def glimmer_layer_pattern() raises -> List[LayerKind]:
    """The layer pattern of Muse Glimmer: 52 layers, global
    attention at indices 3, 7, 11, ..., 51 (index % 4 == 3; 13
    layers) and sliding-window 2048 everywhere else (39 layers).
    Mirrors crates/attention/src/cache.rs glimmer_layer_pattern.
    The only place the Glimmer layer numbers live in src/."""
    var pattern = List[LayerKind](capacity=52)
    for i in range(52):
        if i % 4 == 3:
            pattern.append(LayerKind.make_global())
        else:
            pattern.append(LayerKind.make_windowed(2048))
    return pattern^


# ---------------------------------------------------------------------------
# Size accounting (keys and values together; the element
# price is the paths module's one definition)
# ---------------------------------------------------------------------------


struct KvSizeAccounting(Copyable, Movable):
    """Full-context size figures for a layer pattern.

    total_bytes charges what the stores actually
    allocate: global layers cost context_len rows each,
    windowed layers cost the full window rows each (the
    device stores allocate capacity = window rows even
    when the window exceeds the context; cycle-3 fix
    G014, part (b): the accounting charges the uncapped
    window so the reservation never undercounts the
    allocation). all_global_bytes is the all-global upper bound:
    every layer charged context_len rows, as if no layer were
    windowed. global_bytes / windowed_bytes are the two parts
    of total_bytes. bytes_per_position is one position's cost
    in one layer (row elements * the cache route's bytes per
    element * 2 for K and V). The element price comes from
    config.paths.cache_bytes_per_element, the one definition
    (Pathways Stage 1); f32 unless a cache dtype is given, so
    every standing figure is unchanged.
    """

    var total_bytes: Int
    var all_global_bytes: Int
    var global_bytes: Int
    var windowed_bytes: Int
    var bytes_per_position: Int

    def __init__(
        out self,
        total_bytes: Int,
        all_global_bytes: Int,
        global_bytes: Int,
        windowed_bytes: Int,
        bytes_per_position: Int,
    ):
        self.total_bytes = total_bytes
        self.all_global_bytes = all_global_bytes
        self.global_bytes = global_bytes
        self.windowed_bytes = windowed_bytes
        self.bytes_per_position = bytes_per_position


def kv_size_accounting(
    pattern: List[LayerKind],
    num_kv_heads: Int,
    head_dim: Int,
    context_len: Int,
    cache_dtype: String = "f32",
) raises -> KvSizeAccounting:
    """Compute both size figures for a pattern at a context.

    Every product and sum is checked arithmetic; an overflow
    refuses by name (kv_size_overflow) instead of wrapping.
    The element price is the paths module's definition for
    cache_dtype (default f32, the standing route).
    """
    if len(pattern) == 0:
        var _refusal_msg_27 = "kv_zero_dimension: layer pattern must not be empty"
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_27)
        raise Error(_refusal_msg_27)
    if num_kv_heads <= 0:
        var _refusal_msg_26 = (
            "kv_zero_dimension: num_kv_heads must be positive, got "
            + String(num_kv_heads)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_26)
        raise Error(_refusal_msg_26)
    if head_dim <= 0:
        var _refusal_msg_25 = (
            "kv_zero_dimension: head_dim must be positive, got "
            + String(head_dim)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_25)
        raise Error(_refusal_msg_25)
    if context_len <= 0:
        var _refusal_msg_24 = (
            "kv_zero_dimension: context_len must be positive, got "
            + String(context_len)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_24)
        raise Error(_refusal_msg_24)
    var row = checked_mul(num_kv_heads, head_dim, "kv row length")
    var per_position = checked_mul(
        checked_mul(
            row,
            cache_bytes_per_element(cache_dtype),
            "kv row byte length",
        ),
        2,
        "kv position byte length (keys and values)",
    )
    var global_bytes = 0
    var windowed_bytes = 0
    var all_global_bytes = 0
    for i in range(len(pattern)):
        var kind = pattern[i].copy()
        var every = checked_mul(
            context_len, per_position, "all-global layer byte length"
        )
        all_global_bytes = checked_add(
            all_global_bytes, every, "all-global cache byte total"
        )
        if kind.is_global:
            global_bytes = checked_add(
                global_bytes, every, "global cache byte total"
            )
        else:
            if kind.window <= 0:
                var _refusal_msg_23 = (
                    "kv_invalid_window: sliding window must be positive, got "
                    + String(kind.window)
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_23)
                raise Error(_refusal_msg_23)
            # Cycle-3 fix G014 (part (b)): charge the
            # full window, not the cycle-1 L93 cap: the
            # device stores allocate capacity = window
            # rows (kv_capacity_positions is uncapped),
            # so the reservation must charge what is
            # allocated. (Charging the capped count, the
            # L93 rule, undercounted the allocation
            # whenever window > context_len.)
            var full_window = checked_mul(
                kind.window,
                per_position,
                "windowed layer byte length",
            )
            windowed_bytes = checked_add(
                windowed_bytes, full_window, "windowed cache byte total"
            )
    var total = checked_add(global_bytes, windowed_bytes, "cache byte total")
    return KvSizeAccounting(
        total, all_global_bytes, global_bytes, windowed_bytes, per_position
    )


# ---------------------------------------------------------------------------
# One layer's storage (all validation lives in KvCache)
# ---------------------------------------------------------------------------


struct LayerCache(Copyable, Movable):
    var kind: LayerKind
    var keys: List[Float32]
    var values: List[Float32]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when the slot was never written.
    # Global layers leave this empty.
    var slot_position: List[Int]
    # Total positions appended; also the next expected position.
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        var keys: List[Float32],
        var values: List[Float32],
        var slot_position: List[Int],
    ):
        self.kind = kind.copy()
        self.keys = keys^
        self.values = values^
        self.slot_position = slot_position^
        self.appended = 0

    def stored(self) -> Int:
        """Positions currently stored and visible."""
        if self.kind.is_global:
            return self.appended
        if self.appended < self.kind.window:
            return self.appended
        return self.kind.window

    def first_visible_position(self) -> Int:
        """Absolute position of the oldest stored entry."""
        return self.appended - self.stored()

    def slot_of(self, position: Int) -> Int:
        """Storage row index for an absolute position."""
        if self.kind.is_global:
            return position
        return position % self.kind.window


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


struct KvCheckpoint(Copyable, Movable):
    """One live KV checkpoint (see the module header).

    base is the appended count every layer shared when the
    checkpoint was taken; rows is the bound (the verify block
    appends at most this many positions). The snapshot lists
    are parallel records, one per guarded windowed slot:
    (layer, slot, guarded position, slot_position before the
    block, key row before, value row before), the rows flat
    in snap_keys / snap_values at row_len stride.
    """

    var base: Int
    var rows: Int
    var active: Bool
    # The cache's generation when this checkpoint was taken
    # (cycle-1 fix L1): rewind and release refuse a
    # checkpoint whose generation is not the cache's live
    # one, so a stale copy (released, then a new checkpoint
    # taken) or another cache's checkpoint cannot pass the
    # boolean liveness checks.
    var generation: Int
    var snap_layer: List[Int]
    var snap_slot: List[Int]
    var snap_position: List[Int]
    var snap_slot_position: List[Int]
    var snap_keys: List[Float32]
    var snap_values: List[Float32]

    def __init__(
        out self,
        base: Int,
        rows: Int,
        generation: Int,
        var snap_layer: List[Int],
        var snap_slot: List[Int],
        var snap_position: List[Int],
        var snap_slot_position: List[Int],
        var snap_keys: List[Float32],
        var snap_values: List[Float32],
    ):
        self.base = base
        self.rows = rows
        self.active = True
        self.generation = generation
        self.snap_layer = snap_layer^
        self.snap_slot = snap_slot^
        self.snap_position = snap_position^
        self.snap_slot_position = snap_slot_position^
        self.snap_keys = snap_keys^
        self.snap_values = snap_values^

    def snapshot_floats(self) -> Int:
        """Floats held by the slot snapshots (keys + values)."""
        return len(self.snap_keys) + len(self.snap_values)

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes at this cache's element price:
        the paths module's definition at f32 (this cache
        is the standing route's store). Checked arithmetic
        (cycle-3 fix G290), like every other size figure
        in the KV family."""
        return checked_mul(
            self.snapshot_floats(),
            cache_bytes_per_element("f32"),
            "snapshot bytes",
        )


struct KvCache(Copyable, Movable):
    """A KV cache for one sequence: one store per layer, each
    layer global or windowed, chosen at construction from the
    layer pattern. Every layer shares the same KV head count
    and head dimension."""

    var layers: List[LayerCache]
    var num_kv_heads: Int
    var head_dim: Int
    # Wave PL-SPEC: one live checkpoint at a time (rounds
    # never nest checkpoints, the Rust CheckpointBusy rule).
    var checkpoint_active: Bool
    # Cycle-1 fix L1: bumped on every checkpoint take; the
    # live checkpoint carries the value it was taken at.
    var generation: Int
    # Cycle-2 fix G072: the append diag gate, resolved
    # once in new() (mode + sample period + the running
    # append counter the sampled mode counts on).
    var append_diag_mode: Int
    var append_diag_every: Int
    var append_diag_count: Int
    # Cycle-2 fix G204: the resolved read seam (copy or
    # borrow), set by new() from MOJO_ENGINE_KV_READ_SEAM.
    var read_seam: Int

    def __init__(
        out self, var layers: List[LayerCache], num_kv_heads: Int, head_dim: Int
    ):
        self.layers = layers^
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.checkpoint_active = False
        self.generation = 0
        self.append_diag_mode = KV_APPEND_DIAG_OFF
        self.append_diag_every = 0
        self.append_diag_count = 0
        self.read_seam = KV_READ_SEAM_COPY

    @staticmethod
    def new(
        var pattern: List[LayerKind],
        num_kv_heads: Int,
        head_dim: Int,
        context_len: Int = 0,
        budget_bytes: Int = 0,
    ) raises -> KvCache:
        """Build a cache from a layer pattern (one LayerKind
        per layer). Refuses by name: an empty pattern or a zero
        head count / head dim (kv_zero_dimension), a zero
        window anywhere in the pattern (kv_invalid_window),
        and any size whose product overflows (kv_size_overflow).

        Cycle-2 fix G204: under MOJO_ENGINE_KV_GLOBAL_GROWTH
        = prealloc_context, global layers reserve
        context_len x row_len floats per buffer at
        construction (capacity only; rows still land by
        append exactly as the standing route). The variant
        needs a context: context_len <= 0 refuses
        kv_prealloc_context_unknown, and when the caller
        supplies a memory budget (budget_bytes > 0) a
        reservation above it refuses kv_prealloc_over_budget
        before anything is allocated. Under the standing
        append variant both parameters are ignored.
        """
        if len(pattern) == 0:
            var _refusal_msg_22 = "kv_zero_dimension: layer pattern must not be empty"
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_22)
            raise Error(_refusal_msg_22)
        if num_kv_heads <= 0:
            var _refusal_msg_21 = (
                "kv_zero_dimension: num_kv_heads must be positive, got "
                + String(num_kv_heads)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_21)
            raise Error(_refusal_msg_21)
        if head_dim <= 0:
            var _refusal_msg_20 = (
                "kv_zero_dimension: head_dim must be positive, got "
                + String(head_dim)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_20)
            raise Error(_refusal_msg_20)
        var row = checked_mul(num_kv_heads, head_dim, "kv row length")
        var growth = resolve_kv_global_growth()
        var prealloc = growth == "prealloc_context"
        var reserve = 0
        if prealloc:
            if context_len <= 0:
                var _refusal_msg_g204a = (
                    "kv_prealloc_context_unknown:"
                    " MOJO_ENGINE_KV_GLOBAL_GROWTH=prealloc_context"
                    " needs the context length at construction,"
                    " got "
                    + String(context_len)
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_g204a)
                raise Error(_refusal_msg_g204a)
            reserve = checked_mul(
                context_len, row, "global layer preallocation"
            )
            if budget_bytes > 0:
                var globals = 0
                for i in range(len(pattern)):
                    if pattern[i].is_global:
                        globals += 1
                var total = checked_mul(
                    checked_mul(reserve, globals, "preallocation total"),
                    8,
                    "preallocation bytes",
                )
                if total > budget_bytes:
                    var _refusal_msg_g204b = (
                        "kv_prealloc_over_budget: reserving "
                        + String(total)
                        + " bytes for "
                        + String(globals)
                        + " global layers at context "
                        + String(context_len)
                        + " exceeds the configured budget "
                        + String(budget_bytes)
                    )
                    _ = log_debug(
                        "kv.cache", "refusing: " + _refusal_msg_g204b
                    )
                    raise Error(_refusal_msg_g204b)
        var layers = List[LayerCache](capacity=len(pattern))
        for i in range(len(pattern)):
            var kind = pattern[i].copy()
            var keys = List[Float32]()
            var values = List[Float32]()
            var slot_position = List[Int]()
            if kind.is_global and prealloc:
                keys = List[Float32](capacity=reserve)
                values = List[Float32](capacity=reserve)
            if not kind.is_global:
                if kind.window <= 0:
                    var _refusal_msg_19 = (
                        "kv_invalid_window: sliding window must be"
                        " positive, got "
                        + String(kind.window)
                    )
                    _ = log_debug("kv.cache", "refusing: " + _refusal_msg_19)
                    raise Error(_refusal_msg_19)
                var slots = checked_mul(
                    kind.window, row, "windowed layer storage"
                )
                keys.resize(slots, Float32(0.0))
                values.resize(slots, Float32(0.0))
                slot_position.resize(kind.window, -1)
            layers.append(LayerCache(kind, keys^, values^, slot_position^))
        _ = log_debug(
            "kv.cache",
            "kv cache built layers="
            + String(len(pattern))
            + " kv_heads="
            + String(num_kv_heads)
            + " head_dim="
            + String(head_dim),
        )
        var cache = KvCache(layers^, num_kv_heads, head_dim)
        var diag = resolve_kv_append_diag()
        cache.append_diag_mode = diag[0]
        cache.append_diag_every = diag[1]
        cache.read_seam = resolve_kv_read_seam()
        return cache^

    # -- inventory ----------------------------------------------------

    def layer_count(self) -> Int:
        return len(self.layers)

    def row_len(self) -> Int:
        """Floats in one position's row: num_kv_heads * head_dim."""
        return self.num_kv_heads * self.head_dim

    def cache_dtype(self) -> String:
        """The cache route this store belongs to
        (Pathways Stage 1): this cache is the standing
        route's store, "f32". KvCacheBf16 answers
        "bf16"; the prefix pools check their recorded
        dtype against this answer."""
        return "f32"

    def _check_layer(self, layer: Int) raises:
        if layer < 0 or layer >= len(self.layers):
            var _refusal_msg_18 = (
                "kv_invalid_layer: layer "
                + String(layer)
                + " out of range, cache has "
                + String(len(self.layers))
                + " layers"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_18)
            raise Error(_refusal_msg_18)

    def layer_kind(self, layer: Int) raises -> LayerKind:
        """The storage kind of one layer."""
        self._check_layer(layer)
        return self.layers[layer].kind.copy()

    def stored_len(self, layer: Int) raises -> Int:
        """Positions currently stored (visible) in one layer."""
        self._check_layer(layer)
        return self.layers[layer].stored()

    def next_position(self, layer: Int) raises -> Int:
        """The next position an append to this layer must carry
        (the layer's appended count)."""
        self._check_layer(layer)
        return self.layers[layer].appended

    def first_visible_position(self, layer: Int) raises -> Int:
        """Absolute position of the oldest stored entry in one
        layer: appended - stored_len. Reads below this position
        refuse as evicted."""
        self._check_layer(layer)
        return self.layers[layer].first_visible_position()

    def size_accounting(self, context_len: Int) raises -> KvSizeAccounting:
        """Both full-context size figures for this cache's
        pattern and geometry (see kv_size_accounting)."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_size_accounting(
            pattern, self.num_kv_heads, self.head_dim, context_len
        )

    # -- append ---------------------------------------------------------

    def append(
        mut self,
        layer: Int,
        k_row: List[Float32],
        v_row: List[Float32],
        position: Int,
    ) raises:
        """Append one position's keys and values to a layer.

        k_row and v_row are the full per-position rows,
        [num_kv_heads][head_dim] laid out flat. Appends must
        arrive in position order per layer: position must equal
        the number of positions already appended to that layer.
        On a windowed layer, appending past the window evicts
        the oldest position. Refuses by name on a row of the
        wrong length (kv_shape_mismatch), an out-of-range
        layer (kv_invalid_layer), and an out-of-order position
        (kv_out_of_order_position).
        """
        var expected_len = self.row_len()
        if len(k_row) != expected_len:
            var _refusal_msg_17 = (
                "kv_shape_mismatch: k row has "
                + String(len(k_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_17)
            raise Error(_refusal_msg_17)
        if len(v_row) != expected_len:
            var _refusal_msg_16 = (
                "kv_shape_mismatch: v row has "
                + String(len(v_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_16)
            raise Error(_refusal_msg_16)
        self._check_layer(layer)
        if position != self.layers[layer].appended:
            var _refusal_msg_15 = (
                "kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_15)
            raise Error(_refusal_msg_15)
        var row = expected_len
        if self.layers[layer].kind.is_global:
            for i in range(row):
                self.layers[layer].keys.append(k_row[i])
                self.layers[layer].values.append(v_row[i])
        else:
            var slot = position % self.layers[layer].kind.window
            var start = slot * row
            for i in range(row):
                self.layers[layer].keys[start + i] = k_row[i]
                self.layers[layer].values[start + i] = v_row[i]
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        # Cycle-2 fix G072: the diag line is gated by the
        # construction-time mode: off builds nothing,
        # sampled emits on every Nth append, every emits
        # the standing line unchanged.
        self.append_diag_count += 1
        if self.append_diag_mode == KV_APPEND_DIAG_EVERY or (
            self.append_diag_mode == KV_APPEND_DIAG_SAMPLED
            and self.append_diag_count % self.append_diag_every == 0
        ):
            _ = log_debug(
                "kv.cache",
                "append layer="
                + String(layer)
                + " position="
                + String(position)
                + " kind="
                + self.layers[layer].kind.describe()
                + " stored="
                + String(self.layers[layer].stored()),
            )

    # -- prefix bulk row transfer (cycle-2 fix G245) ------------

    def _prefix_rows_into(
        self,
        layer: Int,
        position: Int,
        mut keys: List[Float32],
        mut values: List[Float32],
    ) raises:
        """Bulk store-side transfer for kv.prefix: append
        the position's whole K and V rows to `keys` /
        `values` in single bulk copies from the backing
        lists, under key_row's visibility refusals. The
        seam route (key_row + value_row, then per-element
        appends into the block lists) stays available as
        the MOJO_ENGINE_PREFIX_ROW_MOVE=seam opt-out."""
        self._check_visible(layer, position, 0)
        var row = self.row_len()
        var slot = self.layers[layer].slot_of(position)
        var start = slot * row
        keys.extend(Span(self.layers[layer].keys)[start : start + row])
        values.extend(
            Span(self.layers[layer].values)[start : start + row]
        )

    def _prefix_put_row(
        mut self,
        layer: Int,
        position: Int,
        keys: List[Float32],
        values: List[Float32],
        offset: Int,
    ) raises:
        """Bulk materialize-side transfer for kv.prefix:
        write the row at keys[offset:offset+row] (and the
        values twin) into the layer's backing lists at
        `position`, in single bulk copies, with append's
        layer/order checks and bookkeeping. No per-append
        diag event is emitted on this route: the append
        diag knob (cycle-2 fix G072) governs the seam's
        appends, and this transfer is not one."""
        var row = self.row_len()
        if (
            offset < 0
            or offset + row > len(keys)
            or offset + row > len(values)
        ):
            raise Error(
                "kv_shape_mismatch: prefix bulk source holds "
                + String(len(keys))
                + "/"
                + String(len(values))
                + " elements, the row at offset "
                + String(offset)
                + " needs "
                + String(row)
                + " (num_kv_heads * head_dim)"
            )
        self._check_layer(layer)
        if position != self.layers[layer].appended:
            raise Error(
                "kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
        if self.layers[layer].kind.is_global:
            self.layers[layer].keys.extend(
                Span(keys)[offset : offset + row]
            )
            self.layers[layer].values.extend(
                Span(values)[offset : offset + row]
            )
        else:
            var slot = position % self.layers[layer].kind.window
            var start = slot * row
            Span(self.layers[layer].keys)[start : start + row].copy_from(
                Span(keys)[offset : offset + row]
            )
            Span(self.layers[layer].values)[
                start : start + row
            ].copy_from(Span(values)[offset : offset + row])
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1

    # -- reads (the device seam: B2 consumes only these) ----------------

    def _check_visible(self, layer: Int, position: Int, kv_head: Int) raises:
        self._check_layer(layer)
        if kv_head < 0 or kv_head >= self.num_kv_heads:
            var _refusal_msg_14 = (
                "kv_invalid_kv_head: kv head "
                + String(kv_head)
                + " out of range, layer has "
                + String(self.num_kv_heads)
                + " kv heads"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_14)
            raise Error(_refusal_msg_14)
        var first = self.layers[layer].first_visible_position()
        if position < first:
            var _refusal_msg_13 = (
                "kv_position_evicted: layer "
                + String(layer)
                + " position "
                + String(position)
                + " was evicted; first visible position is "
                + String(first)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if position >= self.layers[layer].appended:
            var _refusal_msg_12 = (
                "kv_position_not_written: layer "
                + String(layer)
                + " position "
                + String(position)
                + " has not been appended yet; next position is "
                + String(self.layers[layer].appended)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if not self.layers[layer].kind.is_global:
            var slot = position % self.layers[layer].kind.window
            if self.layers[layer].slot_position[slot] != position:
                var _refusal_msg_11 = (
                    "kv_position_evicted: layer "
                    + String(layer)
                    + " position "
                    + String(position)
                    + " was evicted; slot "
                    + String(slot)
                    + " holds"
                    + " position "
                    + String(self.layers[layer].slot_position[slot])
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_11)
                raise Error(_refusal_msg_11)

    def _head_offset(self, layer: Int, position: Int, kv_head: Int) -> Int:
        var slot = self.layers[layer].slot_of(position)
        return (slot * self.num_kv_heads + kv_head) * self.head_dim

    def key(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Keys for one KV head at one absolute position,
        [head_dim], copied out. Refuses by name for an
        out-of-range layer or head, an evicted position
        (position < first_visible_position), and a position
        not yet written."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(self.layers[layer].keys[off + j])
        return out^

    def value(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Values for one KV head at one absolute position,
        [head_dim], copied out. Same refusals as key()."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(self.layers[layer].values[off + j])
        return out^

    def key_row_borrowed(
        self, layer: Int, position: Int
    ) raises -> Span[Float32, origin_of(self.layers[0].keys)]:
        """The G204 borrow seam for keys: a read-only
        span over the backing list's row, no copy. Same
        visibility refusals as key(). The span borrows
        the cache: it must not outlive it, and a later
        append that grows the backing list invalidates
        it (the copy seam stays the route for anything
        cross-boundary)."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var whole = Span(self.layers[layer].keys)
        return whole[start : start + self.row_len()]

    def value_row_borrowed(
        self, layer: Int, position: Int
    ) raises -> Span[Float32, origin_of(self.layers[0].values)]:
        """The G204 borrow seam for values: see
        key_row_borrowed."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var whole = Span(self.layers[layer].values)
        return whole[start : start + self.row_len()]

    def key_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full key row for one absolute position,
        [num_kv_heads][head_dim] flat, copied out. Same
        visibility refusals as key(). Under the G204
        borrow seam the copy is taken from the borrowed
        span; the values are identical either way."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.key_row_borrowed(layer, position)
            var borrowed = List[Float32](capacity=len(s))
            for i in range(len(s)):
                borrowed.append(s[i])
            return borrowed^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].keys[start + i])
        return out^

    def value_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full value row for one absolute position,
        [num_kv_heads][head_dim] flat, copied out. Same
        visibility refusals as value(). Under the G204
        borrow seam the copy is taken from the borrowed
        span; the values are identical either way."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.value_row_borrowed(layer, position)
            var borrowed = List[Float32](capacity=len(s))
            for i in range(len(s)):
                borrowed.append(s[i])
            return borrowed^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].values[start + i])
        return out^

    # -- checkpoint / rewind / release (Wave PL-SPEC) -----------------

    def checkpoint(mut self, rows: Int) raises -> KvCheckpoint:
        """Snapshot the cache ahead of a speculative verify
        block of at most `rows` positions (the E2 pattern; see
        the module header). Every layer must sit at the same
        appended count (the model's step loop guarantees it);
        a disagreement refuses as kv_checkpoint_layer_drift.
        Windowed layers snapshot the ring slots positions
        [base, base+rows) will overwrite, so `rows` past a
        layer's window refuses by name instead of silently
        under-snapshotting."""
        if rows <= 0:
            var _refusal_msg_10 = (
                "kv_checkpoint_bad_bound: checkpoint bound must be"
                " positive, got "
                + String(rows)
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        if self.checkpoint_active:
            var _refusal_msg_9 = (
                "kv_checkpoint_busy: a checkpoint is already live;"
                " rounds never nest checkpoints"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)
        var base = self.layers[0].appended
        var row = self.row_len()
        var snap_layer = List[Int]()
        var snap_slot = List[Int]()
        var snap_position = List[Int]()
        var snap_slot_position = List[Int]()
        var snap_keys = List[Float32]()
        var snap_values = List[Float32]()
        for layer in range(len(self.layers)):
            if self.layers[layer].appended != base:
                var _refusal_msg_8 = (
                    "kv_checkpoint_layer_drift: layer "
                    + String(layer)
                    + " is at position "
                    + String(self.layers[layer].appended)
                    + ", layer 0 is at "
                    + String(base)
                    + "; one checkpoint cannot span drifted layers"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_8)
                raise Error(_refusal_msg_8)
            if self.layers[layer].kind.is_global:
                continue
            var window = self.layers[layer].kind.window
            if rows > window:
                var _refusal_msg_7 = (
                    "kv_checkpoint_bound_exceeds_window: bound "
                    + String(rows)
                    + " exceeds layer "
                    + String(layer)
                    + "'s window "
                    + String(window)
                    + "; the block could overwrite a slot twice and"
                    + " one snapshot per slot could not restore it"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_7)
                raise Error(_refusal_msg_7)
            for p in range(base, base + rows):
                var slot = p % window
                var start = slot * row
                snap_layer.append(layer)
                snap_slot.append(slot)
                snap_position.append(p)
                snap_slot_position.append(
                    self.layers[layer].slot_position[slot]
                )
                for i in range(row):
                    snap_keys.append(self.layers[layer].keys[start + i])
                    snap_values.append(self.layers[layer].values[start + i])
        self.generation += 1
        var cp = KvCheckpoint(
            base,
            rows,
            self.generation,
            snap_layer^,
            snap_slot^,
            snap_position^,
            snap_slot_position^,
            snap_keys^,
            snap_values^,
        )
        self.checkpoint_active = True
        _ = log_debug(
            "kv.checkpoint",
            "checkpoint base="
            + String(base)
            + " rows="
            + String(rows)
            + " snapshot_slots="
            + String(len(cp.snap_layer))
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
        return cp^

    def rewind_to(mut self, cp: KvCheckpoint, to: Int) raises:
        """Restore the cache to the committed position `to`,
        in [cp.base, cp.base + cp.rows]: positions [base, to)
        keep the rows the verify block wrote, everything past
        `to` is undone (global lists truncate; guarded windowed
        slots at positions >= `to` return to their snapshot).
        The checkpoint stays live until release()."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_6 = (
                "kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_6)
            raise Error(_refusal_msg_6)
        if cp.generation != self.generation:
            var _refusal_msg_5 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_5)
            raise Error(_refusal_msg_5)
        if to < cp.base or to > cp.base + cp.rows:
            var _refusal_msg_4 = (
                "kv_rewind_out_of_range: rewind target "
                + String(to)
                + " outside the checkpoint span ["
                + String(cp.base)
                + ", "
                + String(cp.base + cp.rows)
                + "]"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_4)
            raise Error(_refusal_msg_4)
        # Cycle-2 fix G065: the bound is per layer, checked
        # for EVERY layer before any resize or assignment:
        # a drifted layer (appended below layer 0's count)
        # must refuse here, not be raised past its written
        # rows by the mutation loop below.
        for layer in range(len(self.layers)):
            if to > self.layers[layer].appended:
                var _refusal_msg_3 = (
                    "kv_rewind_out_of_range: rewind target "
                    + String(to)
                    + " exceeds layer "
                    + String(layer)
                    + " appended count "
                    + String(self.layers[layer].appended)
                    + "; rewinding there would fabricate positions"
                    " that were never written"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_3)
                raise Error(_refusal_msg_3)
        var row = self.row_len()
        var from_pos = self.layers[0].appended
        for layer in range(len(self.layers)):
            if self.layers[layer].kind.is_global:
                self.layers[layer].keys.resize(to * row, Float32(0.0))
                self.layers[layer].values.resize(to * row, Float32(0.0))
            self.layers[layer].appended = to
        for s in range(len(cp.snap_layer)):
            if cp.snap_position[s] < to:
                # Committed: the slot keeps the verify row and
                # already names this position.
                continue
            var layer = cp.snap_layer[s]
            var slot = cp.snap_slot[s]
            var start = slot * row
            for i in range(row):
                self.layers[layer].keys[start + i] = cp.snap_keys[
                    s * row + i
                ]
                self.layers[layer].values[start + i] = cp.snap_values[
                    s * row + i
                ]
            self.layers[layer].slot_position[slot] = cp.snap_slot_position[s]
        _ = log_debug(
            "kv.checkpoint",
            "rewind from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.base)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )

    def release_checkpoint(mut self, cp: KvCheckpoint) raises:
        """Drop a live checkpoint without rewinding (the round
        committed, or a rewind already restored the state)."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_2 = (
                "kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_2)
            raise Error(_refusal_msg_2)
        if cp.generation != self.generation:
            var _refusal_msg_1 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_1)
            raise Error(_refusal_msg_1)
        self.checkpoint_active = False
        _ = log_debug(
            "kv.checkpoint",
            "release base="
            + String(cp.base)
            + " rows="
            + String(cp.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
