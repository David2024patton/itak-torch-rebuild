# device_kv_plan.mojo - The pure host-side planning half of
# the device KV cache (split from device_kv.mojo, cycle-2
# fix G061: one feature per module, no behavior change):
# layout / size arithmetic (kv_capacity_positions,
# kv_i32_checked,
# kv_slot_of, kv_buffer_bytes, kv_total_bytes), the append
# refusal / batch plan family (kv_append_refusal,
# kv_append_batch_plan, kv_visible_slot, kv_gather_needed),
# and the checkpoint plan family (DeviceKvCheckpointPlan,
# device_kv_checkpoint_plan,
# device_kv_checkpoint_restore_indices). Everything here is
# VM-testable with no device; device_kv.mojo re-exports
# every name so existing imports keep working.

from config.paths import cache_bytes_per_element
from diag import log_debug
from telemetry import emit_span_oneshot
from kv.cache import LayerKind, kv_size_accounting

comptime INT_MAX = 9223372036854775807


# ---------------------------------------------------------------------------
# Pure layout / size arithmetic (VM-testable, no device)
# ---------------------------------------------------------------------------


def kv_capacity_positions(kind: LayerKind, context_len: Int) raises -> Int:
    """Buffer capacity in positions for one layer: the window
    for windowed layers, the configured context for globals."""
    if context_len <= 0:
        var _diag_msg_1 = (
"gpu_kv_zero_dimension: context_len must be positive, got "
            + String(context_len)
        )
        _ = emit_span_oneshot("kv_capacity_positions")
        _ = log_debug("gpu", _diag_msg_1)
        raise Error(_diag_msg_1)
    if kind.is_global:
        return context_len
    if kind.window <= 0:
        var _diag_msg_2 = (
"gpu_kv_invalid_window: sliding window must be positive, got "
            + String(kind.window)
        )
        _ = log_debug("gpu", _diag_msg_2)
        raise Error(_diag_msg_2)
    return kind.window


def kv_slot_of(kind: LayerKind, position: Int) -> Int:
    """Storage row index for an absolute position (B1's rule)."""
    if kind.is_global:
        return position
    return position % kind.window


def _checked_mul(a: Int, b: Int, what: String) raises -> Int:
    if a < 0 or b < 0:
        var _diag_msg_3 = (
"gpu_kv_zero_dimension: "
            + what
            + " must not be negative, got "
            + String(a)
            + " * "
            + String(b)
        )
        _ = log_debug("gpu", _diag_msg_3)
        raise Error(_diag_msg_3)
    if a != 0 and b > INT_MAX // a:
        var _diag_msg_4 = (
"gpu_kv_size_overflow: "
            + what
            + " ("
            + String(a)
            + " * "
            + String(b)
            + ") overflows the addressable size"
        )
        _ = log_debug("gpu", _diag_msg_4)
        raise Error(_diag_msg_4)
    return a * b


def kv_i32_checked(v: Int, what: String) raises -> Int32:
    """Checked narrowing of a size / offset to the Int32
    kernel-argument width (cycle-3 fix G039, seat S1-11).
    Kernel launch arguments are Int32; an unchecked Int32(v)
    past 2^31 - 1 wraps to a negative or small value and the
    kernel silently processes nothing (or the wrong elements).
    Refuses by name instead: negative values and values past
    Int32.MAX raise gpu_kv_size_overflow. Geometry values
    (row width, head_dim, num_kv_heads, scales-per-row) are
    NOT routed through here; they are bounded by the model
    geometry checks upstream."""
    if v < 0 or v > 2147483647:
        var _diag_msg_i32 = (
"gpu_kv_size_overflow: "
            + what
            + " ("
            + String(v)
            + ") does not fit the Int32 kernel-argument width"
        )
        _ = log_debug("gpu", _diag_msg_i32)
        raise Error(_diag_msg_i32)
    return Int32(v)


def kv_buffer_bytes(
    capacity: Int, kv_heads: Int, head_dim: Int, cache_dtype: String = "f32"
) raises -> Int:
    """Bytes in ONE of a layer's two buffers (K or V):
    capacity x kv_heads x head_dim elements, priced by
    the paths module's bytes-per-element definition for
    cache_dtype (default f32, the standing route)."""
    if kv_heads <= 0 or head_dim <= 0:
        var _diag_msg_5 = (
"gpu_kv_zero_dimension: kv_heads and head_dim must be positive,"
            " got "
            + String(kv_heads)
            + " / "
            + String(head_dim)
        )
        _ = emit_span_oneshot("kv_buffer_bytes")
        _ = log_debug("gpu", _diag_msg_5)
        raise Error(_diag_msg_5)
    if capacity <= 0:
        var _diag_msg_6 = (
"gpu_kv_zero_dimension: capacity must be positive, got "
            + String(capacity)
        )
        _ = log_debug("gpu", _diag_msg_6)
        raise Error(_diag_msg_6)
    var elems = _checked_mul(
        _checked_mul(capacity, kv_heads, "kv buffer elements"),
        head_dim,
        "kv buffer elements",
    )
    return _checked_mul(
        elems, cache_bytes_per_element(cache_dtype), "kv buffer bytes"
    )


def kv_total_bytes(
    pattern: List[LayerKind],
    kv_heads: Int,
    head_dim: Int,
    context_len: Int,
    cache_dtype: String = "f32",
) raises -> Int:
    """The full device KV byte total (K and V together),
    window-capped exactly as B1's kv_size_accounting computes
    it: (13 x context + 39 x 2048) positions x 2,048 B on
    Glimmer at context 131,072 = 3,653,238,784 B under the
    standing f32 route, and exactly half that,
    1,826,619,392 B, under cache_bf16 (the element price is
    the paths module's definition, threaded through).
    Delegates to the proven B1 accounting and re-names its
    refusals with the gpu_kv_ prefix."""
    if len(pattern) == 0:
        var _diag_msg_7 = "gpu_kv_zero_dimension: layer pattern must not be empty"
        _ = emit_span_oneshot("kv_total_bytes")
        _ = log_debug("gpu", _diag_msg_7)
        raise Error(_diag_msg_7)
    if kv_heads <= 0 or head_dim <= 0 or context_len <= 0:
        var _diag_msg_8 = (
"gpu_kv_zero_dimension: kv_heads, head_dim and context_len must"
            " be positive, got "
            + String(kv_heads)
            + " / "
            + String(head_dim)
            + " / "
            + String(context_len)
        )
        _ = log_debug("gpu", _diag_msg_8)
        raise Error(_diag_msg_8)
    for i in range(len(pattern)):
        if not pattern[i].is_global and pattern[i].window <= 0:
            var _diag_msg_9 = (
"gpu_kv_invalid_window: sliding window must be positive, got "
                + String(pattern[i].window)
            )
            _ = log_debug("gpu", _diag_msg_9)
            raise Error(_diag_msg_9)
    try:
        var acct = kv_size_accounting(
            pattern, kv_heads, head_dim, context_len, cache_dtype
        )
        return acct.total_bytes
    except e:
        var msg = String(e)
        if msg.find("kv_size_overflow") != -1:
            var _diag_msg_10 = (
"gpu_kv_size_overflow: KV size overflows (from B1 accounting: "
                + msg
                + ")"
            )
            _ = log_debug("gpu", _diag_msg_10)
            raise Error(_diag_msg_10)
        var _diag_msg_11 = "gpu_kv_zero_dimension: " + msg
        _ = log_debug("gpu", _diag_msg_11)
        raise Error(_diag_msg_11)


def kv_append_refusal(
    kind: LayerKind,
    capacity: Int,
    appended: Int,
    position: Int,
    k_len: Int,
    v_len: Int,
    row_len: Int,
) -> String:
    """The refusal NAME an append with these facts earns, or
    "" when the append is legal. Pure, so the refusal surface
    is VM-testable without a device. Check order mirrors B1:
    shape, then order, then the global capacity limit.
    Windowed appends NEVER refuse for wrapping (Wave D): the
    ring evicts exactly as B1's cache does."""
    if k_len != row_len or v_len != row_len:
        return "gpu_kv_shape_mismatch"
    if position != appended:
        return "gpu_kv_out_of_order_position"
    if kind.is_global and position >= capacity:
        return "gpu_kv_capacity_exceeded"
    return ""


def kv_append_batch_plan(
    layer: Int,
    kind: LayerKind,
    capacity: Int,
    appended: Int,
    start_position: Int,
    batch: Int,
    k_len: Int,
    v_len: Int,
    row_len: Int,
) raises -> List[Int]:
    """The batched append's plan (cycle-1 fix L4): validate
    EVERY row of a batch against the projected appended
    counts (appended + i for row i) and return the rows'
    slots, raising _append_slot's refusal names and
    messages for the first bad row. Pure over host-side
    layer state, so the refusal surface is VM-testable
    without a device. The caller issues the scatter
    launches from the plan and commits the host state
    (_append_commit) only after every launch is built,
    so a refusal here or in launch construction leaves
    zero phantom stored rows."""
    if k_len != row_len or v_len != row_len:
        var _diag_msg_12 = (
"gpu_kv_shape_mismatch: k/v rows have "
            + String(k_len)
            + "/"
            + String(v_len)
            + " elements, expected "
            + String(row_len)
            + " (num_kv_heads * head_dim)"
        )
        _ = emit_span_oneshot("kv_append_batch_plan")
        _ = log_debug("gpu", _diag_msg_12)
        raise Error(_diag_msg_12)
    var slots = List[Int](capacity=batch)
    for i in range(batch):
        var position = start_position + i
        var refusal = kv_append_refusal(
            kind, capacity, appended + i, position, k_len, v_len, row_len
        )
        if refusal == "gpu_kv_out_of_order_position":
            var _diag_msg_13 = (
"gpu_kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(appended + i)
                + ", got "
                + String(position)
            )
            _ = log_debug("gpu", _diag_msg_13)
            raise Error(_diag_msg_13)
        if refusal == "gpu_kv_capacity_exceeded":
            var _diag_msg_14 = (
"gpu_kv_capacity_exceeded: layer "
                + String(layer)
                + " position "
                + String(position)
                + " is past the configured capacity "
                + String(capacity)
            )
            _ = log_debug("gpu", _diag_msg_14)
            raise Error(_diag_msg_14)
        if refusal != "":
            var _diag_msg_15 = refusal + ": layer " + String(layer)
            _ = log_debug("gpu", _diag_msg_15)
            raise Error(_diag_msg_15)
        slots.append(kv_slot_of(kind, position))
    return slots^


def kv_visible_slot(
    kind: LayerKind, first_visible: Int, visible_index: Int
) -> Int:
    """Storage slot of the visible row at `visible_index`
    (0 = the oldest visible row, absolute position
    first_visible + visible_index). B1's presentation rule:
    global rows sit at their absolute position; windowed rows
    sit at (first_visible + visible_index) % window."""
    if kind.is_global:
        return first_visible + visible_index
    return (first_visible + visible_index) % kind.window


def kv_gather_needed(kind: LayerKind, first_visible: Int) -> Bool:
    """True when the raw buffer's slot order is NOT the
    visible (absolute-position) order, so a reader must go
    through the visible-order gather. Global layers never
    wrap (first_visible is always 0); a windowed layer's raw
    order matches visible order exactly when the first
    visible position lands on slot 0."""
    if kind.is_global:
        return False
    return first_visible % kind.window != 0


# ---------------------------------------------------------------------------
# Checkpoint / rewind plan (Wave GPU-SPEC): the pure host-side
# accounting for DeviceKvCache.checkpoint / rewind_to, the
# device twin of kv/cache.mojo's KvCheckpoint machinery (the
# CPU speculative session's E2 pattern). The plan is computed
# from host-side layer state only (kinds, appended counts,
# ring slot_position lists), so the whole refusal surface and
# the slot selection are VM-testable without a device; the
# cache methods below only add the device row copies.
#
# Semantics mirror the CPU cache exactly: a checkpoint ahead
# of a verify block of at most `rows` positions snapshots,
# for every WINDOWED layer, the ring slots positions
# [base, base+rows) will overwrite (global layers snapshot
# nothing: rewind truncates their appended count, and rows
# past it are invisible). `rows` past a windowed layer's
# window refuses by name instead of under-snapshotting. One
# live checkpoint at a time (the cache enforces it). Rewind
# to `to` in [base, base+rows] keeps the verify rows for
# positions [base, to) and restores the snapshot for guarded
# positions >= to.
#
# Refusal names carry this module's gpu_kv_ prefix over the
# CPU names: gpu_kv_checkpoint_bad_bound /
# gpu_kv_checkpoint_layer_drift /
# gpu_kv_checkpoint_bound_exceeds_window /
# gpu_kv_rewind_out_of_range, plus gpu_kv_checkpoint_busy /
# gpu_kv_checkpoint_not_live from the cache methods.
# ---------------------------------------------------------------------------


struct DeviceKvCheckpointPlan(Copyable, Movable):
    """Which ring slots a checkpoint guards: parallel lists,
    one entry per guarded slot (layer, slot, the position the
    block will write there, the slot_position the slot held
    before the block)."""

    var base: Int
    var rows: Int
    var snap_layer: List[Int]
    var snap_slot: List[Int]
    var snap_position: List[Int]
    var snap_slot_position: List[Int]

    def __init__(
        out self,
        base: Int,
        rows: Int,
        var snap_layer: List[Int],
        var snap_slot: List[Int],
        var snap_position: List[Int],
        var snap_slot_position: List[Int],
    ):
        self.base = base
        self.rows = rows
        self.snap_layer = snap_layer^
        self.snap_slot = snap_slot^
        self.snap_position = snap_position^
        self.snap_slot_position = snap_slot_position^

    def entries(self) -> Int:
        return len(self.snap_layer)


def device_kv_checkpoint_plan(
    kinds: List[LayerKind],
    appended: List[Int],
    slot_positions: List[List[Int]],
    rows: Int,
) raises -> DeviceKvCheckpointPlan:
    """Compute the checkpoint plan over host-side layer
    state. `slot_positions` is parallel to `kinds` (a
    windowed layer's ring map; global layers' entries are
    ignored and may be empty). Refuses by name: a
    non-positive bound (gpu_kv_checkpoint_bad_bound), layers
    at different appended counts
    (gpu_kv_checkpoint_layer_drift), a bound past a windowed
    layer's window
    (gpu_kv_checkpoint_bound_exceeds_window)."""
    if rows <= 0:
        var _diag_msg_16 = (
"gpu_kv_checkpoint_bad_bound: checkpoint bound must be"
            " positive, got "
            + String(rows)
        )
        _ = emit_span_oneshot("device_kv_checkpoint_plan")
        _ = log_debug("gpu", _diag_msg_16)
        raise Error(_diag_msg_16)
    if len(kinds) == 0 or len(appended) != len(kinds):
        var _diag_msg_17 = (
"gpu_kv_checkpoint_layer_drift: checkpoint over "
            + String(len(kinds))
            + " layer kinds and "
            + String(len(appended))
            + " appended counts cannot agree on a base"
        )
        _ = log_debug("gpu", _diag_msg_17)
        raise Error(_diag_msg_17)
    var base = appended[0]
    var snap_layer = List[Int]()
    var snap_slot = List[Int]()
    var snap_position = List[Int]()
    var snap_slot_position = List[Int]()
    for layer in range(len(kinds)):
        if appended[layer] != base:
            var _diag_msg_18 = (
"gpu_kv_checkpoint_layer_drift: layer "
                + String(layer)
                + " is at position "
                + String(appended[layer])
                + ", layer 0 is at "
                + String(base)
                + "; one checkpoint cannot span drifted layers"
            )
            _ = log_debug("gpu", _diag_msg_18)
            raise Error(_diag_msg_18)
        if kinds[layer].is_global:
            continue
        var window = kinds[layer].window
        if rows > window:
            var _diag_msg_19 = (
"gpu_kv_checkpoint_bound_exceeds_window: bound "
                + String(rows)
                + " exceeds layer "
                + String(layer)
                + "'s window "
                + String(window)
                + "; the block could overwrite a slot twice and"
                + " one snapshot per slot could not restore it"
            )
            _ = log_debug("gpu", _diag_msg_19)
            raise Error(_diag_msg_19)
        for p in range(base, base + rows):
            var slot = p % window
            # Cycle-2 fix G176: the ring map must actually
            # hold this slot; a short map refuses by name
            # instead of trapping on the index.
            if len(slot_positions[layer]) <= slot:
                raise Error(
                    "gpu_kv_checkpoint_layer_drift: layer "
                    + String(layer)
                    + "'s ring map holds "
                    + String(len(slot_positions[layer]))
                    + " slots, the checkpoint needs slot "
                    + String(slot)
                    + "; the layer state disagrees with itself"
                )
            snap_layer.append(layer)
            snap_slot.append(slot)
            snap_position.append(p)
            snap_slot_position.append(slot_positions[layer][slot])
    return DeviceKvCheckpointPlan(
        base,
        rows,
        snap_layer^,
        snap_slot^,
        snap_position^,
        snap_slot_position^,
    )


def device_kv_checkpoint_restore_indices(
    plan: DeviceKvCheckpointPlan, to: Int
) raises -> List[Int]:
    """The plan entries a rewind to `to` must restore: the
    guarded positions at or after `to` (positions before it
    keep the rows the verify block wrote). Refuses
    gpu_kv_rewind_out_of_range for a target outside the
    checkpoint span [base, base + rows]."""
    if to < plan.base or to > plan.base + plan.rows:
        var _diag_msg_20 = (
"gpu_kv_rewind_out_of_range: rewind target "
            + String(to)
            + " outside the checkpoint span ["
            + String(plan.base)
            + ", "
            + String(plan.base + plan.rows)
            + "]"
        )
        _ = emit_span_oneshot("device_kv_checkpoint_restore_indices")
        _ = log_debug("gpu", _diag_msg_20)
        raise Error(_diag_msg_20)
    var out = List[Int]()
    for s in range(plan.entries()):
        if plan.snap_position[s] >= to:
            out.append(s)
    return out^

