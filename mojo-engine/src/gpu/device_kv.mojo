# device_kv.mojo - DeviceKvCache: B1's KV cache layout on
# device (Wave C lane C1; the seam contract is
# WAVE_C_INTERFACES.md, the CPU twin is src/kv/cache.mojo).
#
# Layout, byte for byte B1: per layer, two float32 device
# buffers (K and V), each capacity_positions x kv_heads x
# head_dim, where a row is one position's [kv_heads][head_dim]
# flat row, the slot for a position is position % window for
# windowed layers and the position itself for global layers,
# and capacity_positions is the layer's window (2,048 on
# Glimmer) for windowed layers and the configured context
# length for global layers. Host-side per-layer state
# (appended count, ring slot_position for windowed layers)
# mirrors B1's LayerCache, so stored_len and
# first_visible_position carry B1's exact meanings.
#
# Append path: the caller passes one position's K and V rows
# as host lists (already rotated for sliding layers; rotation
# is the model layer's job, exactly as in the CPU step). The
# row is staged in a small device buffer and scattered into
# its slot by kv_scatter_kernel. Whole-buffer copies on the
# append path are FORBIDDEN (they would move gigabytes per
# token). Read-back for proofs goes the other way through
# kv_gather_kernel into a one-row staging buffer.
#
# Refusals mirror B1's names with the gpu_kv_ prefix:
# gpu_kv_zero_dimension / gpu_kv_invalid_window /
# gpu_kv_size_overflow / gpu_kv_invalid_layer /
# gpu_kv_shape_mismatch / gpu_kv_out_of_order_position /
# gpu_kv_position_evicted / gpu_kv_position_not_written.
#
# WAVE GPU-SPEC: checkpoint / rewind for the speculative
# verify round (the device twin of kv/cache.mojo's PL-SPEC
# machinery): a pure plan function over host-side layer
# state (device_kv_checkpoint_plan /
# device_kv_checkpoint_restore_indices), a row-copy kernel,
# and DeviceKvCache.checkpoint / rewind_to /
# release_checkpoint carrying the snapshot rows in
# checkpoint-owned device buffers. Refusals:
# gpu_kv_checkpoint_bad_bound / gpu_kv_checkpoint_busy /
# gpu_kv_checkpoint_layer_drift /
# gpu_kv_checkpoint_bound_exceeds_window /
# gpu_kv_checkpoint_not_live / gpu_kv_rewind_out_of_range.
#
# WAVE D (Lane D4): the Wave C wrap limit is RETIRED. B1's
# windowed append wraps the ring and evicts the oldest
# position; the device cache now does exactly the same
# (slot = position % window, slot_position tracks the holder,
# stored/first_visible carry B1's meanings past the wrap).
# The Wave C problem was the READER, not the writer: the
# attention kernel consumes visible rows in absolute-position
# order, which equals raw slot order only while
# first_visible % window == 0. Past a wrap, readers go
# through kv_visible_gather_kernel (below), which materializes
# the visible rows in absolute-position order into a scratch
# buffer the attention kernel consumes unchanged; see
# DeviceKvCache.gather_visible. The retirement is proven by
# tests/server_proof_gpu_kv_wrap.mojo (B1 wraparound sequences
# replayed element-exact on device, synthetic window + the
# real 2,048 window past 2,048) - the refusal name
# gpu_kv_window_wrapped is gone from this cache because that proof passes; the name survives in every layer step that still launches attention directly on the raw buffers or gates positions against the window itself: the legacy host-chained path (gpu_layer/hostchain.mojo), the resident decode step (gpu_layer/step.mojo), the batched steps and resident chain (gpu_layer_batch/step.mojo, gpu_layer_batch/resident.mojo), and the upstream-BF16 attention path (attention/upstream_bf16.mojo). A global append past
# the configured context capacity refuses
# gpu_kv_capacity_exceeded (B1's global store grows; a device
# buffer cannot).

from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceBuffer

from diag import debug_enabled, log_debug
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from config.paths import cache_bytes_per_element
from gpu.kv_store import DeviceKvStore
from kv.cache import LayerKind, kv_size_accounting

comptime _KV_BLOCK = 256
comptime _KV_SCATTER_BLOCK = 256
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
        _ = log_debug("gpu", _diag_msg_20)
        raise Error(_diag_msg_20)
    var out = List[Int]()
    for s in range(plan.entries()):
        if plan.snap_position[s] >= to:
            out.append(s)
    return out^


# ---------------------------------------------------------------------------
# Scatter / gather kernels: one row between a staging buffer
# and its slot in a resident buffer. One block, threads stride
# the row; rows are at most kv_heads x head_dim = 256 floats
# on Glimmer.
# ---------------------------------------------------------------------------


def kv_scatter_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
):
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[unsafe_offset=i]
        i += _KV_BLOCK


def kv_gather_kernel(
    src: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    src_offset: Int32,
):
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=i] = src[unsafe_offset=Int(src_offset) + i]
        i += _KV_BLOCK


def kv_visible_gather_kernel(
    src: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather: one block per visible row.
    Block i copies storage row kv_visible_slot(first_visible,
    i) into output row i, so dst is the layer's visible rows
    in absolute-position order ([stored][row] flat), the exact
    layout attention_kernel consumes. window is the layer's
    ring size, or 0 for a global layer (slots are then the
    absolute positions themselves, first_slot = first_visible).
    Threads stride the row, as in the scatter/gather pair."""
    var vis = Int(block_idx.x)
    var slot: Int
    if Int(window) == 0:
        slot = Int(first_slot) + vis
    else:
        slot = (Int(first_slot) + vis) % Int(window)
    var src_off = slot * Int(row_len)
    var dst_off = vis * Int(row_len)
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=dst_off + i] = src[unsafe_offset=src_off + i]
        i += _KV_BLOCK


def kv_row_copy_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row between two resident buffers at explicit
    offsets (the checkpoint snapshot/restore copy; the
    scatter/gather pair above each pin one side to offset 0,
    which a snapshot buffer shared by many slots cannot).
    Threads stride the row, same shape as the pair."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_BLOCK


def kv_batch_scatter_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row between a resident batch buffer and its
    slot in a resident KV buffer, both at explicit
    offsets: the batched twin of kv_scatter_kernel (which
    carries no source offset, because the per-row path's
    K/V buffers hold exactly one row). Threads stride the
    row, same shape. (Moved here from model/
    gpu_layer_batch.mojo in the card stage of Pathways
    Stage 1: the scatter is the cache's own data movement,
    issued by DeviceKvCache.scatter_row_at_slot /
    scatter_batch_planned below; gpu_layer_batch re-exports
    the name for its remaining importers.)"""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_SCATTER_BLOCK


def kv_batch_scatter_rows_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    base_slot: Int32,
):
    """Every row of a resident batch buffer into
    consecutive slots of a resident KV buffer in ONE
    launch (Beat-It Wave 7): block b carries row b to
    slot base_slot + b, its threads striding the row
    exactly as kv_batch_scatter_kernel strides one row.
    Pure copies: each destination element is written
    once, from exactly one source element, so the
    result is bit-identical to the per-row launches it
    replaces whenever the batch's slots are the
    consecutive run base_slot .. base_slot + grid - 1.
    The host plan (kv_append_slots_consecutive over
    the cache's own _append_slot results) guarantees
    that shape before this launch is ever chosen; a
    plan of any other shape takes the per-row launches
    instead. (Moved here with kv_batch_scatter_kernel;
    see its note.)"""
    var b = Int(block_idx.x)
    var row = Int(row_len)
    var dst_offset = (Int(base_slot) + b) * row
    var src_offset = b * row
    var i = Int(thread_idx.x)
    while i < row:
        dst[unsafe_offset=dst_offset + i] = src[
            unsafe_offset=src_offset + i
        ]
        i += _KV_SCATTER_BLOCK


def kv_append_slots_consecutive(slots: List[Int]) -> Bool:
    """True when a planned batch's storage slots form
    one consecutive ascending run (slots[i] ==
    slots[0] + i for every i): the only shape the
    one-launch rows scatter may carry. Pure; host-tested.
    (Moved here with the scatter kernels.)"""
    if len(slots) == 0:
        return False
    for i in range(len(slots)):
        if slots[i] != slots[0] + i:
            return False
    return True


# ---------------------------------------------------------------------------
# One layer's device storage plus its B1 host-side state
# ---------------------------------------------------------------------------


struct DeviceKvLayer(Movable):
    var kind: LayerKind
    var capacity: Int
    var k_buf: DeviceBuffer[DType.float32]
    var v_buf: DeviceBuffer[DType.float32]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when never written (B1's field).
    var slot_position: List[Int]
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        capacity: Int,
        var k_buf: DeviceBuffer[DType.float32],
        var v_buf: DeviceBuffer[DType.float32],
        var slot_position: List[Int],
    ):
        self.kind = kind.copy()
        self.capacity = capacity
        self.k_buf = k_buf^
        self.v_buf = v_buf^
        self.slot_position = slot_position^
        self.appended = 0

    def stored(self) -> Int:
        """Positions currently stored and visible (B1's rule)."""
        if self.kind.is_global:
            return self.appended
        if self.appended < self.kind.window:
            return self.appended
        return self.kind.window

    def first_visible_position(self) -> Int:
        """Absolute position of the oldest stored entry."""
        return self.appended - self.stored()


struct DeviceKvCheckpoint(Movable):
    """One live device KV checkpoint (Wave GPU-SPEC): the
    plan (host-side slot accounting) plus the snapshot rows
    themselves, held in two flat device buffers at plan-entry
    stride ([entries][row_len], keys and values apart). The
    buffers exist even when the plan guards no slot (an
    all-global pattern), at one row, so the struct's shape
    never varies."""

    var plan: DeviceKvCheckpointPlan
    var active: Bool
    var row_len: Int
    var snap_keys: DeviceBuffer[DType.float32]
    var snap_values: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var plan: DeviceKvCheckpointPlan,
        row_len: Int,
        var snap_keys: DeviceBuffer[DType.float32],
        var snap_values: DeviceBuffer[DType.float32],
    ):
        self.plan = plan^
        self.active = True
        self.row_len = row_len
        self.snap_keys = snap_keys^
        self.snap_values = snap_values^

    def snapshot_floats(self) -> Int:
        """Floats held by the slot snapshots (keys + values)."""
        return 2 * self.plan.entries() * self.row_len

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes at this cache's element price:
        the paths module's definition at f32 (this cache
        is the standing route's store)."""
        return self.snapshot_floats() * cache_bytes_per_element("f32")


struct DeviceKvCache(Movable, DeviceKvStore):
    """A device KV cache for one sequence: one K and one V
    device buffer per layer, B1 layout and (except the stated
    the retired Wave C wrap limit) B1 semantics. Conforms to
    gpu.kv_store.DeviceKvStore (the cache_f32 route of the
    pathways switchboard), the surface the layer machinery
    consumes on either cache route."""

    var layers: List[DeviceKvLayer]
    var num_kv_heads: Int
    var head_dim: Int
    var context_len: Int
    var total_bytes: Int
    var reservation_released: Bool
    # Wave GPU-SPEC: one live checkpoint at a time (spec
    # rounds never nest checkpoints, the CPU cache's rule).
    var checkpoint_active: Bool

    def __init__(
        out self,
        var layers: List[DeviceKvLayer],
        num_kv_heads: Int,
        head_dim: Int,
        context_len: Int,
        total_bytes: Int,
    ):
        self.layers = layers^
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.context_len = context_len
        self.total_bytes = total_bytes
        self.reservation_released = False
        self.checkpoint_active = False

    @staticmethod
    def build(
        mut rt: GpuRuntime,
        pattern: List[LayerKind],
        num_kv_heads: Int,
        head_dim: Int,
        context_len: Int,
    ) raises -> DeviceKvCache:
        """Reserve the exact KV total, then allocate every
        layer's two zero-filled buffers. Raises
        gpu_budget_exceeded (via the runtime) before the first
        buffer exists when the total is over cap."""
        var total = kv_total_bytes(pattern, num_kv_heads, head_dim, context_len)
        rt.reserve_kv(total)
        # Cycle-1 fix T25: a failure after the reserve
        # returns the reservation before the original
        # error propagates (the DeviceWeights.build rule).
        try:
            var row = num_kv_heads * head_dim
            var layers = List[DeviceKvLayer](capacity=len(pattern))
            for i in range(len(pattern)):
                var kind = pattern[i].copy()
                var capacity = kv_capacity_positions(kind, context_len)
                var elems = capacity * row
                var k_buf = create_zero_f32(rt, elems)
                var v_buf = create_zero_f32(rt, elems)
                var slot_position = List[Int]()
                if not kind.is_global:
                    slot_position.resize(kind.window, -1)
                layers.append(
                    DeviceKvLayer(
                        kind, capacity, k_buf^, v_buf^, slot_position^
                    )
                )
            _ = log_debug(
                "gpu",
                "device kv built layers="
                + String(len(pattern))
                + " kv_bytes="
                + String(total),
            )
            return DeviceKvCache(
                layers^, num_kv_heads, head_dim, context_len, total
            )
        except e:
            rt.unreserve_kv(total)
            raise e

    @staticmethod
    def empty(
        num_kv_heads: Int, head_dim: Int, context_len: Int
    ) -> DeviceKvCache:
        """An unbuilt store: no layers, no buffers, no
        reservation. The model's unused-route slot (the
        construction wiring holds one store per route and
        builds exactly one); every layer access on it
        refuses gpu_kv_invalid_layer by the ordinary check,
        and it is never read on the route that built the
        other store."""
        return DeviceKvCache(
            List[DeviceKvLayer](), num_kv_heads, head_dim, context_len, 0
        )

    # -- inventory ---------------------------------------------------

    def layer_count(self) -> Int:
        return len(self.layers)

    def row_len(self) -> Int:
        """Floats in one position's row: num_kv_heads * head_dim."""
        return self.num_kv_heads * self.head_dim

    def cache_dtype(self) -> String:
        """The cache route this store belongs to: "f32"."""
        return "f32"

    def resident_bytes(self) -> Int:
        return self.total_bytes

    def release_reservation(mut self, mut rt: GpuRuntime) raises:
        """Return build()'s KV reservation to the runtime
        ledger (Wave E): call when this cache is being torn
        down, so a later cache build in the same runtime can
        reserve the same room instead of double-counting
        against the cap. Releasing twice refuses
        gpu_budget_exceeded by name (see DeviceWeights.
        release_reservation for the shape)."""
        if self.reservation_released:
            var _diag_msg_21 = (
"gpu_budget_exceeded: kv reservation of "
                + String(self.total_bytes)
                + " B was already released"
            )
            _ = log_debug("gpu", _diag_msg_21)
            raise Error(_diag_msg_21)
        rt.unreserve_kv(self.total_bytes)
        self.reservation_released = True
        _ = log_debug(
            "gpu",
            "device kv reservation released bytes="
            + String(self.total_bytes),
        )

    def _check_layer(self, layer: Int) raises:
        if layer < 0 or layer >= len(self.layers):
            var _diag_msg_22 = (
"gpu_kv_invalid_layer: layer "
                + String(layer)
                + " out of range, cache has "
                + String(len(self.layers))
                + " layers"
            )
            _ = log_debug("gpu", _diag_msg_22)
            raise Error(_diag_msg_22)

    def layer_kind(self, layer: Int) raises -> LayerKind:
        self._check_layer(layer)
        return self.layers[layer].kind.copy()

    def capacity_positions(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].capacity

    def stored_len(self, layer: Int) raises -> Int:
        """Positions currently stored (visible) in one layer."""
        self._check_layer(layer)
        return self.layers[layer].stored()

    def next_position(self, layer: Int) raises -> Int:
        """The next position an append to this layer must carry."""
        self._check_layer(layer)
        return self.layers[layer].appended

    def first_visible_position(self, layer: Int) raises -> Int:
        """Absolute position of the oldest stored entry in one
        layer: appended - stored_len (B1's meaning)."""
        self._check_layer(layer)
        return self.layers[layer].first_visible_position()

    def key_buffer(self, layer: Int) raises -> DeviceBuffer[DType.float32]:
        """The layer's raw K device buffer, for attention."""
        self._check_layer(layer)
        return self.layers[layer].k_buf.copy()

    def value_buffer(self, layer: Int) raises -> DeviceBuffer[DType.float32]:
        """The layer's raw V device buffer, for attention."""
        self._check_layer(layer)
        return self.layers[layer].v_buf.copy()

    # -- append --------------------------------------------------------

    def _append_slot(
        self, layer: Int, position: Int, k_len: Int, v_len: Int
    ) raises -> Int:
        """Validate one append (host or device-resident rows)
        and return its storage slot. Refuses by name on a wrong
        row length (gpu_kv_shape_mismatch), an out-of-range
        layer (gpu_kv_invalid_layer), an out-of-order position
        (gpu_kv_out_of_order_position), and a global append
        past capacity (gpu_kv_capacity_exceeded). Windowed
        appends wrap the ring, B1-exact (Wave D)."""
        var row = self.row_len()
        if k_len != row or v_len != row:
            var _diag_msg_23 = (
"gpu_kv_shape_mismatch: k/v rows have "
                + String(k_len)
                + "/"
                + String(v_len)
                + " elements, expected "
                + String(row)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("gpu", _diag_msg_23)
            raise Error(_diag_msg_23)
        self._check_layer(layer)
        var refusal = kv_append_refusal(
            self.layers[layer].kind,
            self.layers[layer].capacity,
            self.layers[layer].appended,
            position,
            k_len,
            v_len,
            row,
        )
        if refusal == "gpu_kv_out_of_order_position":
            var _diag_msg_24 = (
"gpu_kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
            _ = log_debug("gpu", _diag_msg_24)
            raise Error(_diag_msg_24)
        if refusal == "gpu_kv_capacity_exceeded":
            var _diag_msg_25 = (
"gpu_kv_capacity_exceeded: layer "
                + String(layer)
                + " position "
                + String(position)
                + " is past the configured capacity "
                + String(self.layers[layer].capacity)
            )
            _ = log_debug("gpu", _diag_msg_25)
            raise Error(_diag_msg_25)
        if refusal != "":
            var _diag_msg_26 = refusal + ": layer " + String(layer)
            _ = log_debug("gpu", _diag_msg_26)
            raise Error(_diag_msg_26)
        return kv_slot_of(self.layers[layer].kind, position)

    def _append_commit(mut self, layer: Int, slot: Int, position: Int):
        if not self.layers[layer].kind.is_global:
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        # Cycle-2 fix G238(i): this fires per append per
        # layer on the decode hot path; the message string
        # is built only when the diag seam is on.
        if debug_enabled():
            _ = log_debug(
                "gpu",
                "kv append layer="
                + String(layer)
                + " position="
                + String(position)
                + " slot="
                + String(slot),
            )

    def append(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_row: List[Float32],
        v_row: List[Float32],
        position: Int,
    ) raises:
        """Append one position's K and V rows to a layer via
        one-row staging + scatter. Refusals per _append_slot;
        windowed appends wrap and evict, exactly as B1."""
        var row = self.row_len()
        var slot = self._append_slot(layer, position, len(k_row), len(v_row))
        var offset = slot * row
        var k_stage = upload_f32(rt, k_row)
        rt.ctx.enqueue_function[kv_scatter_kernel](
            self.layers[layer].k_buf,
            k_stage,
            Int32(row),
            Int32(offset),
            grid_dim=1,
            block_dim=_KV_BLOCK,
        )
        var v_stage = upload_f32(rt, v_row)
        rt.ctx.enqueue_function[kv_scatter_kernel](
            self.layers[layer].v_buf,
            v_stage,
            Int32(row),
            Int32(offset),
            grid_dim=1,
            block_dim=_KV_BLOCK,
        )
        rt.ctx.synchronize()
        self._append_commit(layer, slot, position)

    def append_device(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        position: Int,
    ) raises:
        """Append one position's rows from RESIDENT device
        buffers (the residency path: the layer's K/V rows never
        cross to the host). The buffers' first row_len()
        elements are the row; the scatter is device-to-device.
        Same validation and refusals as append().

        NO SYNCHRONIZE (Wave F, Lane F1-A item 2): this append
        used to end in rt.ctx.synchronize(), which capped host
        lookahead at half a layer - the host could not enqueue
        layer N+1's work until layer N's scatters had finished
        on device. The sync bought nothing: the context's
        single queue executes in enqueue order, so the
        layer's attention launches (enqueued after these
        scatters) read the rows exactly as written, and the
        host-side commit below touches only host state. Every
        read-back path (download_f32, _read_row, the layer
        boundary download) synchronizes for itself. The host
        append() above KEEPS its sync: its callers are proofs
        and staging paths that read rows back immediately and
        are not the per-token hot path."""
        var row = self.row_len()
        var slot = self._append_slot(layer, position, row, row)
        var offset = slot * row
        rt.ctx.enqueue_function[kv_scatter_kernel](
            self.layers[layer].k_buf,
            k_buf,
            Int32(row),
            Int32(offset),
            grid_dim=1,
            block_dim=_KV_BLOCK,
        )
        rt.ctx.enqueue_function[kv_scatter_kernel](
            self.layers[layer].v_buf,
            v_buf,
            Int32(row),
            Int32(offset),
            grid_dim=1,
            block_dim=_KV_BLOCK,
        )
        # No synchronize: see the docstring (Wave F item 2).
        self._append_commit(layer, slot, position)

    # -- planned-batch data movement (the kv_store seam) ----------

    def scatter_row_at_slot(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        src_row: Int,
        slot: Int,
    ) raises:
        """Move row `src_row` of the resident batch buffers
        into a KNOWN slot of this layer: the two
        kv_batch_scatter_kernel launches the batch layer
        step's _kv_scatter_row_at_slot used to issue
        against the raw buffers, now the store's own
        movement (Pathways Stage 1 card stage). The caller
        has already validated the append with _append_slot
        and owns the commit; this is launches only, exact
        copies, no synchronize."""
        self._check_layer(layer)
        var row = self.row_len()
        var dst_offset = slot * row
        var src_offset = src_row * row
        rt.ctx.enqueue_function[kv_batch_scatter_kernel](
            self.layers[layer].k_buf,
            k_buf,
            Int32(row),
            Int32(dst_offset),
            Int32(src_offset),
            grid_dim=1,
            block_dim=_KV_SCATTER_BLOCK,
        )
        rt.ctx.enqueue_function[kv_batch_scatter_kernel](
            self.layers[layer].v_buf,
            v_buf,
            Int32(row),
            Int32(dst_offset),
            Int32(src_offset),
            grid_dim=1,
            block_dim=_KV_SCATTER_BLOCK,
        )

    def scatter_batch_planned(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        slots: List[Int],
    ) raises:
        """Move a whole planned batch into this layer:
        `slots` are the caller's kv_append_batch_plan
        results; the caller commits the host state after
        every launch here is built (cycle-1 fix L4). One
        consecutive run moves in ONE
        kv_batch_scatter_rows_kernel launch per K/V; any
        other shape issues the per-row launches from the
        same plan, in row order. The copies are exact
        under either shape, so the device result is
        bit-identical to the per-row route's. The diag
        lines are the batch step's own, unchanged."""
        self._check_layer(layer)
        var row = self.row_len()
        var batch = len(slots)
        if kv_append_slots_consecutive(slots):
            rt.ctx.enqueue_function[kv_batch_scatter_rows_kernel](
                self.layers[layer].k_buf,
                k_buf,
                Int32(row),
                Int32(slots[0]),
                grid_dim=batch,
                block_dim=_KV_SCATTER_BLOCK,
            )
            rt.ctx.enqueue_function[kv_batch_scatter_rows_kernel](
                self.layers[layer].v_buf,
                v_buf,
                Int32(row),
                Int32(slots[0]),
                grid_dim=batch,
                block_dim=_KV_SCATTER_BLOCK,
            )
            _ = log_debug(
                "gpu.layer",
                "kv append batched layer="
                + String(layer)
                + " rows="
                + String(batch)
                + " base_slot="
                + String(slots[0])
                + " launches=2",
            )
        else:
            for i in range(batch):
                self.scatter_row_at_slot(
                    rt, layer, k_buf, v_buf, i, slots[i]
                )
            _ = log_debug(
                "gpu.layer",
                "kv append batched fallback per-row layer="
                + String(layer)
                + " rows="
                + String(batch)
                + " (slots not one consecutive run)",
            )

    # -- visible-order read for attention (Wave D) ----------------

    def gather_is_owned(self, layer: Int) raises -> Bool:
        """Whether gather_visible's return for this layer
        is caller-owned scratch: True exactly when the
        visible order differs from the raw slot order and
        the gather materializes a copy (kv_gather_needed
        over the layer's kind and first visible position);
        False when the raw buffer itself is returned and
        must never be released."""
        self._check_layer(layer)
        return kv_gather_needed(
            self.layers[layer].kind,
            self.layers[layer].first_visible_position(),
        )

    def gather_visible(
        mut self, mut rt: GpuRuntime, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's visible K (or V) rows in
        absolute-position order, as one device buffer of
        stored_len x row_len floats - the layout
        attention_kernel consumes. When the raw buffer is
        already in visible order (kv_gather_needed is False:
        global layers, and windowed layers whose first visible
        position lands on slot 0) the raw buffer itself is
        returned, no copy; otherwise kv_visible_gather_kernel
        materializes the order into a scratch buffer (at most
        window x row floats, inside the runtime's scratch
        envelope). Wave F item 3: the materialized buffer is
        drawn from the runtime's scratch POOL (the gather
        kernel writes every element of every visible row, so
        the pool's undefined contents are safe) and the caller
        owns it until release_f32 with stored_len x row_len
        elements - the attention launches do exactly that once
        their reads are enqueued; the batch path lets it die
        at scope exit, which is also correct (it just misses
        the reuse). The raw-buffer return is a VIEW of the
        cache's own memory and must NEVER be released."""
        self._check_layer(layer)
        var kind = self.layers[layer].kind.copy()
        var first = self.layers[layer].first_visible_position()
        var src = (
            self.layers[layer]
            .v_buf.copy() if want_value else self.layers[layer]
            .k_buf.copy()
        )
        if not kv_gather_needed(kind, first):
            return src^
        var stored = self.layers[layer].stored()
        var row = self.row_len()
        var out = rt.acquire_f32(stored * row)
        var window = 0 if kind.is_global else kind.window
        var first_slot = kv_visible_slot(kind, first, 0)
        rt.ctx.enqueue_function[kv_visible_gather_kernel](
            src,
            out,
            Int32(row),
            Int32(first_slot),
            Int32(window),
            grid_dim=stored,
            block_dim=_KV_BLOCK,
        )
        rt.ctx.synchronize()
        _ = log_debug(
            "gpu",
            "kv gather_visible layer="
            + String(layer)
            + " stored="
            + String(stored)
            + " first_visible="
            + String(first),
        )
        return out^

    def gather_visible_bf16(
        mut self, mut rt: GpuRuntime, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.bfloat16]:
        """Refused, by the combination's own name: this
        store's rows are f32, and the only consumer of
        stored-BF16 operands is the upstream attention
        route, whose combination law (config/paths.mojo,
        design Part 3.2) requires the cache_bf16 (or
        cache_fp8) route. Resolution refuses the
        combination before construction; this is the
        same refusal at the seam, so a direct caller
        hears the one name."""
        self._check_layer(layer)
        var _diag_msg_27 = (
"path_combo_upstream_attn_needs_bf16_or_fp8_cache:"
            " route=attn_upstream_bf16 needs the cache route"
            " cache_bf16 or cache_fp8; this store is the"
            " cache_f32 store"
        )
        _ = log_debug("gpu", _diag_msg_27)
        raise Error(_diag_msg_27)

    # -- read-back (proof / debug path; attention consumes the
    #    raw buffers through key_buffer / value_buffer) --------------

    def _check_visible(self, layer: Int, position: Int) raises:
        self._check_layer(layer)
        var first = self.layers[layer].first_visible_position()
        if position < first:
            var _diag_msg_28 = (
"gpu_kv_position_evicted: layer "
                + String(layer)
                + " position "
                + String(position)
                + " was evicted; first visible position is "
                + String(first)
            )
            _ = log_debug("gpu", _diag_msg_28)
            raise Error(_diag_msg_28)
        if position >= self.layers[layer].appended:
            var _diag_msg_29 = (
"gpu_kv_position_not_written: layer "
                + String(layer)
                + " position "
                + String(position)
                + " has not been appended yet; next position is "
                + String(self.layers[layer].appended)
            )
            _ = log_debug("gpu", _diag_msg_29)
            raise Error(_diag_msg_29)
        if not self.layers[layer].kind.is_global:
            var slot = position % self.layers[layer].kind.window
            if self.layers[layer].slot_position[slot] != position:
                var _diag_msg_30 = (
"gpu_kv_position_evicted: layer "
                    + String(layer)
                    + " position "
                    + String(position)
                    + " was evicted; slot "
                    + String(slot)
                    + " holds position "
                    + String(self.layers[layer].slot_position[slot])
                )
                _ = log_debug("gpu", _diag_msg_30)
                raise Error(_diag_msg_30)

    def read_key_row(
        mut self, mut rt: GpuRuntime, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's full K row, gathered on device into a
        one-row staging buffer and downloaded. Same visibility
        refusals as B1's key_row, gpu_kv_ prefixed."""
        return self._read_row(rt, layer, position, False)

    def read_value_row(
        mut self, mut rt: GpuRuntime, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's full V row; see read_key_row."""
        return self._read_row(rt, layer, position, True)

    def _read_row(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        position: Int,
        want_value: Bool,
    ) raises -> List[Float32]:
        self._check_visible(layer, position)
        var row = self.row_len()
        var slot = kv_slot_of(self.layers[layer].kind, position)
        var stage = create_zero_f32(rt, row)
        if want_value:
            rt.ctx.enqueue_function[kv_gather_kernel](
                self.layers[layer].v_buf,
                stage,
                Int32(row),
                Int32(slot * row),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
        else:
            rt.ctx.enqueue_function[kv_gather_kernel](
                self.layers[layer].k_buf,
                stage,
                Int32(row),
                Int32(slot * row),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
        rt.ctx.synchronize()
        return download_f32(rt, stage, row)

    # -- checkpoint / rewind / release (Wave GPU-SPEC) --------------
    #
    # The device twin of kv/cache.mojo's checkpoint machinery
    # for the speculative verify round: checkpoint(rows)
    # snapshots the ring slots the verify block will
    # overwrite into checkpoint-owned device buffers;
    # rewind_to(cp, to) restores the guarded slots at
    # positions >= to and sets every layer's appended count
    # to `to` (global layers need nothing more: rows past the
    # count are invisible, exactly the CPU truncate's
    # observable effect). One live checkpoint at a time.

    def checkpoint(
        mut self, mut rt: GpuRuntime, rows: Int
    ) raises -> DeviceKvCheckpoint:
        """Snapshot the cache ahead of a speculative verify
        block of at most `rows` positions. Refusals:
        gpu_kv_checkpoint_bad_bound (non-positive bound),
        gpu_kv_checkpoint_busy (one already live), and the
        plan's gpu_kv_checkpoint_layer_drift /
        gpu_kv_checkpoint_bound_exceeds_window."""
        if rows <= 0:
            var _diag_msg_31 = (
"gpu_kv_checkpoint_bad_bound: checkpoint bound must be"
                " positive, got "
                + String(rows)
            )
            _ = log_debug("gpu", _diag_msg_31)
            raise Error(_diag_msg_31)
        if self.checkpoint_active:
            var _diag_msg_32 = (
"gpu_kv_checkpoint_busy: a checkpoint is already live;"
                " rounds never nest checkpoints"
            )
            _ = log_debug("gpu", _diag_msg_32)
            raise Error(_diag_msg_32)
        var kinds = List[LayerKind]()
        var appended = List[Int]()
        var slot_positions = List[List[Int]]()
        for i in range(len(self.layers)):
            kinds.append(self.layers[i].kind.copy())
            appended.append(self.layers[i].appended)
            slot_positions.append(self.layers[i].slot_position.copy())
        var plan = device_kv_checkpoint_plan(
            kinds, appended, slot_positions, rows
        )
        var row = self.row_len()
        var floats = plan.entries() * row
        var snap_keys = create_zero_f32(rt, max(1, floats))
        var snap_values = create_zero_f32(rt, max(1, floats))
        for s in range(plan.entries()):
            var layer = plan.snap_layer[s]
            var src_off = plan.snap_slot[s] * row
            var dst_off = s * row
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                snap_keys,
                self.layers[layer].k_buf,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                snap_values,
                self.layers[layer].v_buf,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
        rt.ctx.synchronize()
        self.checkpoint_active = True
        var cp = DeviceKvCheckpoint(plan^, row, snap_keys^, snap_values^)
        _ = log_debug(
            "gpu.kv.checkpoint",
            "checkpoint base="
            + String(cp.plan.base)
            + " rows="
            + String(cp.plan.rows)
            + " snapshot_slots="
            + String(cp.plan.entries())
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
        return cp^

    def rewind_to(
        mut self, mut rt: GpuRuntime, cp: DeviceKvCheckpoint, to: Int
    ) raises:
        """Restore the cache to the committed position `to`,
        in [cp.base, cp.base + cp.rows]: guarded slots at
        positions >= `to` return to their snapshot (device
        copy back + the host slot_position record), positions
        before `to` keep the verify rows, and every layer's
        appended count becomes `to`. The checkpoint stays
        live until release_checkpoint. Refusals:
        gpu_kv_checkpoint_not_live,
        gpu_kv_rewind_out_of_range."""
        if not cp.active or not self.checkpoint_active:
            var _diag_msg_33 = (
"gpu_kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
            _ = log_debug("gpu", _diag_msg_33)
            raise Error(_diag_msg_33)
        var restore = device_kv_checkpoint_restore_indices(cp.plan, to)
        var row = self.row_len()
        var from_pos = self.layers[0].appended
        for i in range(len(restore)):
            var s = restore[i]
            var layer = cp.plan.snap_layer[s]
            var dst_off = cp.plan.snap_slot[s] * row
            var src_off = s * row
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                self.layers[layer].k_buf,
                cp.snap_keys,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                self.layers[layer].v_buf,
                cp.snap_values,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_BLOCK,
            )
            self.layers[layer].slot_position[cp.plan.snap_slot[s]] = (
                cp.plan.snap_slot_position[s]
            )
        for layer in range(len(self.layers)):
            self.layers[layer].appended = to
        rt.ctx.synchronize()
        _ = log_debug(
            "gpu.kv.checkpoint",
            "rewind from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.plan.base)
            + " restored_slots="
            + String(len(restore)),
        )

    def release_checkpoint(
        mut self, cp: DeviceKvCheckpoint
    ) raises:
        """Drop a live checkpoint without rewinding (the
        round committed, or a rewind already restored the
        state). Refusal: gpu_kv_checkpoint_not_live."""
        if not cp.active or not self.checkpoint_active:
            var _diag_msg_34 = (
"gpu_kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
            _ = log_debug("gpu", _diag_msg_34)
            raise Error(_diag_msg_34)
        self.checkpoint_active = False
        _ = log_debug(
            "gpu.kv.checkpoint",
            "release base="
            + String(cp.plan.base)
            + " rows="
            + String(cp.plan.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
