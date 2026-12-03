# gpu/device_kv_fp8.mojo - the device FP8 cache
# storage route (Pathways Stage 3, 2026-12-02):
# route cache_fp8 at site kv.storage, device half.
#
# DeviceKvCacheBf16's twin with FP8 storage: one K and
# one V DeviceBuffer[DType.uint8] of E4M3 codes per
# layer, plus one K and one V DeviceBuffer[DType.
# float32] of per-head scales (the filed per-head
# layout: one F32 scale per position / K-or-V / KV
# head, side buffers, never interleaved), the same
# slot / ring / checkpoint semantics, and the
# reservation priced honestly through kv_fp8_total_
# bytes (elements 913,309,696 B + scales 28,540,928 B
# = 941,850,624 B on Glimmer at context 131,072).
#
# There is no FP8 math on gfx1100 and none here: this
# is storage only. Conversion lives at the two
# boundaries, nowhere else:
# - WRITE: the scatter kernels narrow f32 rows with
#   kv.cache_fp8's codec itself (fp8_block_scale over
#   the head block's finite max, f32_to_fp8_code per
#   element): the kernels call the same functions the
#   host cache calls, whose bit helpers are the
#   stack-cell form that compiles identically on both
#   sides, so host/device agreement is one algorithm
#   by construction (the card window still proves it
#   on real rows, as the stage filing names).
# - READ: widen-on-read. gather_visible ALWAYS
#   materializes an f32 buffer in visible order
#   through the widening gather kernel (grid value x
#   the element's head scale), even when the raw order
#   already matches: attention consumes f32 in every
#   route, so the raw code buffer is never handed to a
#   kernel that expects f32. read_key_row /
#   read_value_row widen through the same kernel into
#   an f32 staging buffer.
#
# The pure accounting (slot rule, append refusal
# names, checkpoint plan and restore indices) is
# gpu/device_kv.mojo's, reused unchanged: the refusal
# surface is one surface (gpu_kv_*), VM-tested there
# and through this module's own VM test for the fp8
# byte math (elements + scales).
#
# Refusals: gpu/device_kv's family by name
# (gpu_kv_shape_mismatch, gpu_kv_out_of_order_position,
# gpu_kv_capacity_exceeded, gpu_kv_invalid_layer,
# gpu_kv_position_evicted, gpu_kv_position_not_written,
# the gpu_kv_checkpoint_* family, gpu_budget_exceeded
# through the runtime).

from std.memory import stack_allocation

from max.gpu import barrier, block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from max.gpu.memory import AddressSpace

from config.paths import cache_bytes_per_element
from diag import log_debug
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from gpu.device_kv import (
    DeviceKvCheckpointPlan,
    device_kv_checkpoint_plan,
    device_kv_checkpoint_restore_indices,
    kv_append_refusal,
    kv_capacity_positions,
    kv_row_copy_kernel,
    kv_slot_of,
    kv_visible_slot,
)
from gpu.kv_store import DeviceKvStore
from kv.cache import LayerKind
from kv.cache_fp8 import (
    device_fp8_bytes_per_position,
    f32_to_fp8_code,
    fp8_block_scale,
    fp8_code_to_f32,
    fp8_scales_per_row,
    kv_fp8_total_bytes,
)

comptime _KV_FP8_BLOCK = 256
comptime _ZERO_FP8_BLOCK = 256


# ---------------------------------------------------------------------------
# Pure helpers (VM-testable, no device)
# ---------------------------------------------------------------------------


def kv_slots_consecutive_fp8(slots: List[Int]) -> Bool:
    """True when the planned slots are one consecutive
    run (slots[i] == slots[0] + i): the batched append's
    one-launch shape (the bf16 store's plan rule,
    restated per route so each store module stands
    alone)."""
    if len(slots) == 0:
        return False
    for i in range(len(slots)):
        if slots[i] != slots[0] + i:
            return False
    return True


def device_kv_fp8_bytes_per_position(row_len: Int, num_kv_heads: Int) -> Int:
    """One position's cost in one layer under cache_fp8
    (element bytes plus scale bytes): 528 B at
    Glimmer's row of 256 with 2 KV heads. The kv
    module's accounting, re-exported at the device
    seam."""
    return device_fp8_bytes_per_position(row_len, num_kv_heads)


# ---------------------------------------------------------------------------
# Kernels: conversion at the boundary. The narrowing
# scatter is one block per KV head (the scale layout's
# block): the block reduces its head's finite max
# through shared memory, thread 0 derives and stores
# the scale, and every thread encodes its elements
# with the host codec's own functions.
# ---------------------------------------------------------------------------


def _fp8_finite_mag(x: Float32) -> Float32:
    """|x| for finite x, else 0: the host codec's
    block-max rule (kv.cache_fp8.fp8_block_max_abs)
    stated on raw bits, so a NaN or an infinity never
    sets its block's scale on device either."""
    var cell = stack_allocation[
        1, Float32, address_space=AddressSpace.LOCAL
    ]()
    cell[unsafe_offset=0] = x
    var mag = cell.unsafe_bitcast[UInt32]()[unsafe_offset=0] & UInt32(
        0x7FFFFFFF
    )
    if mag >= UInt32(0x7F800000):
        return Float32(0.0)
    return x if x >= 0 else -x


def _scatter_one_head_fp8(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    head_dim: Int,
    src_base: Int,
    dst_base: Int,
    scale_idx: Int,
):
    """Narrow one head block of head_dim f32 elements
    at src_base into codes at dst_base, storing the
    block's scale at scales[scale_idx]. One thread
    block per head block; threads stride the block,
    reduce the finite max through shared memory, and
    encode with kv.cache_fp8's codec functions."""
    var tid = Int(thread_idx.x)
    var shared = stack_allocation[
        _KV_FP8_BLOCK, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = Float32(0.0)
    var j = tid
    while j < head_dim:
        var m = _fp8_finite_mag(src[unsafe_offset=src_base + j])
        if m > acc:
            acc = m
        j += _KV_FP8_BLOCK
    shared[unsafe_offset=tid] = acc
    barrier()
    var stride = _KV_FP8_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = shared[unsafe_offset=tid + stride]
            if other > shared[unsafe_offset=tid]:
                shared[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    if tid == 0:
        var scale = fp8_block_scale(shared[unsafe_offset=0])
        scales[unsafe_offset=scale_idx] = scale
        shared[unsafe_offset=0] = scale
    barrier()
    var scale = shared[unsafe_offset=0]
    j = tid
    while j < head_dim:
        codes[unsafe_offset=dst_base + j] = f32_to_fp8_code(
            src[unsafe_offset=src_base + j], scale
        )
        j += _KV_FP8_BLOCK


def kv_scatter_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    head_dim: Int32,
    dst_offset: Int32,
    dst_scale_offset: Int32,
    src_offset: Int32,
):
    """One f32 row into its FP8 slot, narrowing at
    write: block h narrows head h of the row (grid is
    one block per KV head)."""
    var head = Int(block_idx.x)
    var hd = Int(head_dim)
    _scatter_one_head_fp8(
        codes,
        scales,
        src,
        hd,
        Int(src_offset) + head * hd,
        Int(dst_offset) + head * hd,
        Int(dst_scale_offset) + head,
    )


def kv_scatter_rows_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    num_heads: Int32,
    base_slot: Int32,
):
    """Every row of a resident f32 batch buffer into
    consecutive FP8 slots in ONE launch (the wave-7
    rows shape, narrowing at write): the grid is one
    block per (row, head) pair, block b carrying head
    b % num_heads of row b // num_heads to slot
    base_slot + row. Bit-identical to the per-row
    launches it replaces whenever the batch's slots
    are the consecutive run (the host plan guarantees
    that shape before this launch is chosen)."""
    var b = Int(block_idx.x)
    var heads = Int(num_heads)
    var r = b // heads
    var head = b % heads
    var row = Int(row_len)
    var hd = Int(head_dim)
    _scatter_one_head_fp8(
        codes,
        scales,
        src,
        hd,
        r * row + head * hd,
        (Int(base_slot) + r) * row + head * hd,
        (Int(base_slot) + r) * heads + head,
    )


def kv_gather_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    src_offset: Int32,
    src_scale_offset: Int32,
):
    """One FP8 slot out into an f32 staging buffer,
    widening at read: each element widens under its
    own head's scale (element i's scale index is
    i // head_dim, the layout's read seam)."""
    var hd = Int(head_dim)
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        var scale = scales[
            unsafe_offset=Int(src_scale_offset) + i // hd
        ]
        dst[unsafe_offset=i] = fp8_code_to_f32(
            codes[unsafe_offset=Int(src_offset) + i], scale
        )
        i += _KV_FP8_BLOCK


def kv_visible_gather_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    scales_per_row: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather WITH widening: one block
    per visible row; block i widens storage row
    kv_visible_slot(first_visible, i) into f32 output
    row i, so dst is the layer's visible rows in
    absolute-position order as f32, the exact layout
    the f32 attention kernels consume. window is the
    layer's ring size, or 0 for a global layer."""
    var vis = Int(block_idx.x)
    var slot: Int
    if Int(window) == 0:
        slot = Int(first_slot) + vis
    else:
        slot = (Int(first_slot) + vis) % Int(window)
    var row = Int(row_len)
    var hd = Int(head_dim)
    var src_off = slot * row
    var src_scale_off = slot * Int(scales_per_row)
    var dst_off = vis * row
    var i = Int(thread_idx.x)
    while i < row:
        var scale = scales[unsafe_offset=src_scale_off + i // hd]
        dst[unsafe_offset=dst_off + i] = fp8_code_to_f32(
            codes[unsafe_offset=src_off + i], scale
        )
        i += _KV_FP8_BLOCK


def kv_row_copy_u8_kernel(
    dst: Pointer[UInt8, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row of FP8 codes between two resident
    buffers at explicit offsets (the checkpoint
    snapshot/restore copy: no conversion, snapshots
    hold the stored codes; the scales ride the f32
    row copy, gpu.device_kv.kv_row_copy_kernel)."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_FP8_BLOCK


def zero_u8_kernel(buf: Pointer[UInt8, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = UInt8(0)


def create_zero_u8(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.uint8]:
    """A zero-filled device uint8 buffer of n elements
    (gpu.context's create_zero_f32 shape)."""
    if n <= 0:
        raise Error(
            "gpu_copy_shape: zero uint8 buffer length must be"
            " positive, got "
            + String(n)
        )
    var dev = rt.ctx.enqueue_create_buffer[DType.uint8](n)
    var grid = (n + _ZERO_FP8_BLOCK - 1) // _ZERO_FP8_BLOCK
    rt.ctx.enqueue_function[zero_u8_kernel](
        dev, Int32(n), grid_dim=grid, block_dim=_ZERO_FP8_BLOCK
    )
    _ = log_debug("gpu", "zero_u8 elems=" + String(n))
    return dev^


# ---------------------------------------------------------------------------
# One layer's device storage plus its B1 host-side state
# ---------------------------------------------------------------------------


struct DeviceKvLayerFp8(Movable):
    var kind: LayerKind
    var capacity: Int
    var k_codes: DeviceBuffer[DType.uint8]
    var v_codes: DeviceBuffer[DType.uint8]
    var k_scales: DeviceBuffer[DType.float32]
    var v_scales: DeviceBuffer[DType.float32]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when never written.
    var slot_position: List[Int]
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        capacity: Int,
        var k_codes: DeviceBuffer[DType.uint8],
        var v_codes: DeviceBuffer[DType.uint8],
        var k_scales: DeviceBuffer[DType.float32],
        var v_scales: DeviceBuffer[DType.float32],
        var slot_position: List[Int],
    ):
        self.kind = kind.copy()
        self.capacity = capacity
        self.k_codes = k_codes^
        self.v_codes = v_codes^
        self.k_scales = k_scales^
        self.v_scales = v_scales^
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


struct DeviceKvCheckpointFp8(Movable):
    """One live device FP8 KV checkpoint: device_kv's
    plan (host-side slot accounting, shared) plus the
    snapshot rows themselves as stored - codes in two
    flat uint8 buffers and their scales in two flat
    f32 buffers, both at plan-entry stride. The buffers
    exist even when the plan guards no slot, at one
    row."""

    var plan: DeviceKvCheckpointPlan
    var active: Bool
    var row_len: Int
    var scales_per_row: Int
    var snap_key_codes: DeviceBuffer[DType.uint8]
    var snap_value_codes: DeviceBuffer[DType.uint8]
    var snap_key_scales: DeviceBuffer[DType.float32]
    var snap_value_scales: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var plan: DeviceKvCheckpointPlan,
        row_len: Int,
        scales_per_row: Int,
        var snap_key_codes: DeviceBuffer[DType.uint8],
        var snap_value_codes: DeviceBuffer[DType.uint8],
        var snap_key_scales: DeviceBuffer[DType.float32],
        var snap_value_scales: DeviceBuffer[DType.float32],
    ):
        self.plan = plan^
        self.active = True
        self.row_len = row_len
        self.scales_per_row = scales_per_row
        self.snap_key_codes = snap_key_codes^
        self.snap_value_codes = snap_value_codes^
        self.snap_key_scales = snap_key_scales^
        self.snap_value_scales = snap_value_scales^

    def snapshot_elements(self) -> Int:
        """FP8 code elements held by the slot snapshots
        (keys + values)."""
        return 2 * self.plan.entries() * self.row_len

    def snapshot_scale_count(self) -> Int:
        """F32 scales held by the slot snapshots
        (keys + values)."""
        return 2 * self.plan.entries() * self.scales_per_row

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes, honestly split: codes at the
        paths definition's fp8 element price plus the
        scales at F32 (4 B each)."""
        return self.snapshot_elements() * cache_bytes_per_element(
            "fp8"
        ) + self.snapshot_scale_count() * 4


struct DeviceKvCacheFp8(Movable, DeviceKvStore):
    """A device KV cache for one sequence storing FP8
    codes plus per-head F32 scales: DeviceKvCache's
    layout, semantics, and refusal family, with
    narrowing at the write boundary and widening at
    the read boundary and f32 at every consumer seam.
    Conforms to gpu.kv_store.DeviceKvStore (the
    cache_fp8 route of the pathways switchboard), the
    surface the layer machinery consumes on any cache
    route."""

    var layers: List[DeviceKvLayerFp8]
    var num_kv_heads: Int
    var head_dim: Int
    var context_len: Int
    var total_bytes: Int
    var reservation_released: Bool
    var checkpoint_active: Bool
    # The widen-on-read pair (the bf16 store's card
    # stage fix, carried here from birth): gather_
    # visible materializes into these two store-owned
    # f32 buffers (one K, one V), grown only (1.5x
    # steps) to the largest gather the store has
    # served, so a decode whose stored count grows
    # every step never pins a fresh scratch class per
    # step. gather_is_owned is therefore False on this
    # route: the store owns the pair and callers never
    # release it.
    var wide_k: List[DeviceBuffer[DType.float32]]
    var wide_v: List[DeviceBuffer[DType.float32]]
    var wide_capacity: Int

    def __init__(
        out self,
        var layers: List[DeviceKvLayerFp8],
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
        self.wide_k = List[DeviceBuffer[DType.float32]]()
        self.wide_v = List[DeviceBuffer[DType.float32]]()
        self.wide_capacity = 0

    @staticmethod
    def build(
        mut rt: GpuRuntime,
        pattern: List[LayerKind],
        num_kv_heads: Int,
        head_dim: Int,
        context_len: Int,
    ) raises -> DeviceKvCacheFp8:
        """Reserve the exact FP8 KV total (kv_fp8_total_
        bytes: elements through the one definition plus
        the scale side data), then allocate every
        layer's zero-filled code and scale buffers.
        Raises gpu_budget_exceeded (via the runtime)
        before the first buffer exists when the total
        is over cap. Emits the route's first-use line."""
        var total = kv_fp8_total_bytes(
            pattern, num_kv_heads, head_dim, context_len
        )
        rt.reserve_kv(total)
        # Cycle-1 fix T25: a failure after the reserve
        # returns the reservation before the original
        # error propagates (the DeviceWeights.build rule).
        try:
            var row = num_kv_heads * head_dim
            var sp = fp8_scales_per_row(num_kv_heads)
            var layers = List[DeviceKvLayerFp8](capacity=len(pattern))
            for i in range(len(pattern)):
                var kind = pattern[i].copy()
                var capacity = kv_capacity_positions(kind, context_len)
                var k_codes = create_zero_u8(rt, capacity * row)
                var v_codes = create_zero_u8(rt, capacity * row)
                var k_scales = create_zero_f32(rt, capacity * sp)
                var v_scales = create_zero_f32(rt, capacity * sp)
                var slot_position = List[Int]()
                if not kind.is_global:
                    slot_position.resize(kind.window, -1)
                layers.append(
                    DeviceKvLayerFp8(
                        kind,
                        capacity,
                        k_codes^,
                        v_codes^,
                        k_scales^,
                        v_scales^,
                        slot_position^,
                    )
                )
            _ = log_debug(
                "gpu",
                "device kv built route=cache_fp8 layers="
                + String(len(pattern))
                + " kv_bytes="
                + String(total)
                + " bytes_per_position="
                + String(device_fp8_bytes_per_position(row, num_kv_heads)),
            )
            return DeviceKvCacheFp8(
                layers^, num_kv_heads, head_dim, context_len, total
            )
        except e:
            rt.unreserve_kv(total)
            raise e

    @staticmethod
    def empty(
        num_kv_heads: Int, head_dim: Int, context_len: Int
    ) -> DeviceKvCacheFp8:
        """An unbuilt store: no layers, no buffers, no
        reservation. The model's unused-route slot (the
        construction wiring holds one store per route
        and builds exactly one); every layer access on
        it refuses gpu_kv_invalid_layer by the ordinary
        check, and it is never read on the route that
        built another store."""
        return DeviceKvCacheFp8(
            List[DeviceKvLayerFp8](),
            num_kv_heads,
            head_dim,
            context_len,
            0,
        )

    # -- inventory ---------------------------------------------------

    def layer_count(self) -> Int:
        return len(self.layers)

    def row_len(self) -> Int:
        """Elements in one position's row: num_kv_heads * head_dim."""
        return self.num_kv_heads * self.head_dim

    def scales_per_row(self) -> Int:
        """Scales in one position's K (or V) row: one per
        KV head (the per-head layout)."""
        return fp8_scales_per_row(self.num_kv_heads)

    def cache_dtype(self) -> String:
        """The cache route this store belongs to: "fp8"."""
        return "fp8"

    def resident_bytes(self) -> Int:
        return self.total_bytes

    def release_reservation(mut self, mut rt: GpuRuntime) raises:
        """Return build()'s KV reservation to the runtime
        ledger (DeviceKvCache's rule; releasing twice
        refuses gpu_budget_exceeded by name)."""
        if self.reservation_released:
            raise Error(
                "gpu_budget_exceeded: kv reservation of "
                + String(self.total_bytes)
                + " B was already released"
            )
        rt.unreserve_kv(self.total_bytes)
        self.reservation_released = True
        # Cycle-1 fix L18: free the store-owned widening
        # gather pair with the reservation (see the BF16
        # store's note); capacity resets to 0.
        self.wide_k.clear()
        self.wide_v.clear()
        self.wide_capacity = 0
        _ = log_debug(
            "gpu",
            "device kv reservation released route=cache_fp8 bytes="
            + String(self.total_bytes),
        )

    def _check_layer(self, layer: Int) raises:
        if layer < 0 or layer >= len(self.layers):
            raise Error(
                "gpu_kv_invalid_layer: layer "
                + String(layer)
                + " out of range, cache has "
                + String(len(self.layers))
                + " layers"
            )

    def layer_kind(self, layer: Int) raises -> LayerKind:
        self._check_layer(layer)
        return self.layers[layer].kind.copy()

    def capacity_positions(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].capacity

    def stored_len(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].stored()

    def next_position(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].appended

    def first_visible_position(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].first_visible_position()

    def key_codes_buffer(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.uint8]:
        """The layer's raw FP8 K code buffer. Proof and
        debug surface only: attention consumes
        gather_visible's widened f32, never this buffer."""
        self._check_layer(layer)
        return self.layers[layer].k_codes.copy()

    def value_codes_buffer(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.uint8]:
        """The layer's raw FP8 V code buffer; see
        key_codes_buffer."""
        self._check_layer(layer)
        return self.layers[layer].v_codes.copy()

    def key_scales_buffer(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's raw per-head K scale buffer
        (proof / debug surface; see key_codes_buffer)."""
        self._check_layer(layer)
        return self.layers[layer].k_scales.copy()

    def value_scales_buffer(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's raw per-head V scale buffer; see
        key_scales_buffer."""
        self._check_layer(layer)
        return self.layers[layer].v_scales.copy()

    # -- append --------------------------------------------------------

    def _append_slot(
        self, layer: Int, position: Int, k_len: Int, v_len: Int
    ) raises -> Int:
        """Validate one append and return its storage
        slot: DeviceKvCache._append_slot's refusals,
        verbatim (the shared kv_append_refusal)."""
        var row = self.row_len()
        if k_len != row or v_len != row:
            raise Error(
                "gpu_kv_shape_mismatch: k/v rows have "
                + String(k_len)
                + "/"
                + String(v_len)
                + " elements, expected "
                + String(row)
                + " (num_kv_heads * head_dim)"
            )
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
            raise Error(
                "gpu_kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
        if refusal == "gpu_kv_capacity_exceeded":
            raise Error(
                "gpu_kv_capacity_exceeded: layer "
                + String(layer)
                + " position "
                + String(position)
                + " is past the configured capacity "
                + String(self.layers[layer].capacity)
            )
        if refusal != "":
            raise Error(refusal + ": layer " + String(layer))
        return kv_slot_of(self.layers[layer].kind, position)

    def _append_commit(mut self, layer: Int, slot: Int, position: Int):
        if not self.layers[layer].kind.is_global:
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        _ = log_debug(
            "gpu",
            "kv append route=cache_fp8 layer="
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
        """Append one position's K and V rows from the
        host via one-row f32 staging + the narrowing
        scatter. Synchronizes, like the f32 host append:
        its callers read rows back immediately."""
        var row = self.row_len()
        var slot = self._append_slot(layer, position, len(k_row), len(v_row))
        var offset = slot * row
        var scale_offset = slot * self.scales_per_row()
        var k_stage = upload_f32(rt, k_row)
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].k_codes,
            self.layers[layer].k_scales,
            k_stage,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(0),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
        )
        var v_stage = upload_f32(rt, v_row)
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].v_codes,
            self.layers[layer].v_scales,
            v_stage,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(0),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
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
        """Append one position's rows from RESIDENT f32
        device buffers (the residency path): the
        narrowing scatter is device-to-device and NO
        SYNCHRONIZE follows (the single queue executes
        in enqueue order, and every read-back path
        synchronizes for itself)."""
        var row = self.row_len()
        var slot = self._append_slot(layer, position, row, row)
        var offset = slot * row
        var scale_offset = slot * self.scales_per_row()
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].k_codes,
            self.layers[layer].k_scales,
            k_buf,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(0),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
        )
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].v_codes,
            self.layers[layer].v_scales,
            v_buf,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(0),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
        )
        # No synchronize: see the docstring.
        self._append_commit(layer, slot, position)

    def append_batch_device(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        batch: Int,
        start_position: Int,
    ) raises:
        """Append a whole batch's K/V rows from the
        RESIDENT batch buffers (wave 7's plan shape):
        every row is validated by _append_slot and
        committed by _append_commit in append order,
        exactly the per-row route's host state
        transitions and refusals; then one consecutive
        slot run moves in ONE narrowing launch per K/V
        (kv_scatter_rows_fp8_kernel), and any other
        shape takes per-row narrowing launches from the
        same plan, in row order. The device result is
        bit-identical under either shape. No synchronize
        (the residency rule)."""
        var row = self.row_len()
        var slots = List[Int](capacity=batch)
        for i in range(batch):
            var slot = self._append_slot(
                layer, start_position + i, row, row
            )
            self._append_commit(layer, slot, start_position + i)
            slots.append(slot)
        self.scatter_batch_planned(rt, layer, k_buf, v_buf, slots)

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
        """Move row `src_row` of the resident f32 batch
        buffers into a KNOWN slot of this layer,
        narrowing at the boundary: the two
        kv_scatter_fp8_kernel launches. The caller has
        already validated the append with _append_slot
        and owns the commit; this is launches only, no
        synchronize."""
        self._check_layer(layer)
        var row = self.row_len()
        var offset = slot * row
        var scale_offset = slot * self.scales_per_row()
        var src_offset = src_row * row
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].k_codes,
            self.layers[layer].k_scales,
            k_buf,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(src_offset),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
        )
        rt.ctx.enqueue_function[kv_scatter_fp8_kernel](
            self.layers[layer].v_codes,
            self.layers[layer].v_scales,
            v_buf,
            Int32(self.head_dim),
            Int32(offset),
            Int32(scale_offset),
            Int32(src_offset),
            grid_dim=self.num_kv_heads,
            block_dim=_KV_FP8_BLOCK,
        )

    def scatter_batch_planned(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        slots: List[Int],
    ) raises:
        """Move a whole planned batch into this layer,
        narrowing at the boundary: `slots` are the
        caller's kv_append_batch_plan results; the caller
        commits the host state after every launch here is
        built (cycle-1 fix L4). One consecutive run moves in
        ONE kv_scatter_rows_fp8_kernel launch per K/V
        (grid: one block per row x head); any other
        shape takes per-row narrowing launches from the
        same plan, in row order. The device result is
        bit-identical under either shape. No synchronize
        (the residency rule)."""
        self._check_layer(layer)
        var row = self.row_len()
        var batch = len(slots)
        if kv_slots_consecutive_fp8(slots):
            rt.ctx.enqueue_function[kv_scatter_rows_fp8_kernel](
                self.layers[layer].k_codes,
                self.layers[layer].k_scales,
                k_buf,
                Int32(row),
                Int32(self.head_dim),
                Int32(self.num_kv_heads),
                Int32(slots[0]),
                grid_dim=batch * self.num_kv_heads,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_scatter_rows_fp8_kernel](
                self.layers[layer].v_codes,
                self.layers[layer].v_scales,
                v_buf,
                Int32(row),
                Int32(self.head_dim),
                Int32(self.num_kv_heads),
                Int32(slots[0]),
                grid_dim=batch * self.num_kv_heads,
                block_dim=_KV_FP8_BLOCK,
            )
            _ = log_debug(
                "gpu",
                "kv append batched route=cache_fp8 layer="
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
                "gpu",
                "kv append batched fallback per-row"
                " route=cache_fp8 layer="
                + String(layer)
                + " rows="
                + String(batch)
                + " (slots not one consecutive run)",
            )

    # -- visible-order read for attention (widen-on-read) ----------------

    def gather_is_owned(self, layer: Int) raises -> Bool:
        """Whether gather_visible's return for this layer
        is caller-owned scratch: never on this route. The
        FP8 gather always materializes the widened f32
        copy (widen-on-read), but into the store's own
        grow-only widening pair (see the wide_k field
        note), so the return is a view of store-owned
        memory and must NEVER be released."""
        self._check_layer(layer)
        return False

    def _widen_pair(
        mut self, mut rt: GpuRuntime, need: Int
    ) raises -> Tuple[
        DeviceBuffer[DType.float32], DeviceBuffer[DType.float32]
    ]:
        """The store's widening pair at >= need elements
        each, growing both buffers (1.5x steps) when the
        need passes the pair's capacity. Growth replaces
        the held buffers; their last readers are launches
        already enqueued on the single in-order queue."""
        if need > self.wide_capacity:
            var target = need
            var grown = self.wide_capacity + self.wide_capacity // 2
            if grown > target:
                target = grown
            var fresh_k = rt.ctx.enqueue_create_buffer[DType.float32](target)
            var fresh_v = rt.ctx.enqueue_create_buffer[DType.float32](target)
            self.wide_k.clear()
            self.wide_k.append(fresh_k^)
            self.wide_v.clear()
            self.wide_v.append(fresh_v^)
            self.wide_capacity = target
            _ = log_debug(
                "gpu",
                "kv widen pair grow route=cache_fp8 capacity="
                + String(target),
            )
        return (self.wide_k[0].copy(), self.wide_v[0].copy())

    def gather_visible(
        mut self, mut rt: GpuRuntime, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's visible K (or V) rows in
        absolute-position order, WIDENED to f32, as one
        device buffer of stored_len x row_len floats:
        the layout the f32 attention kernels consume.

        Like the BF16 gather, this ALWAYS materializes
        (widen-on-read): the raw code buffer is never
        handed to an f32 consumer, even when its slot
        order already matches visible order. The
        materialization lands in the store's own
        grow-only widening pair, so the return is
        store-owned: the caller never releases it
        (gather_is_owned is False), and the next gather
        on this store may overwrite it once the reading
        launches are enqueued, the single-queue order
        every consumer already follows."""
        self._check_layer(layer)
        var kind = self.layers[layer].kind.copy()
        var first = self.layers[layer].first_visible_position()
        var stored = self.layers[layer].stored()
        var row = self.row_len()
        var codes = (
            self.layers[layer]
            .v_codes.copy() if want_value else self.layers[layer]
            .k_codes.copy()
        )
        var scales = (
            self.layers[layer]
            .v_scales.copy() if want_value else self.layers[layer]
            .k_scales.copy()
        )
        var pair = self._widen_pair(rt, max(1, stored * row))
        var out = pair[1].copy() if want_value else pair[0].copy()
        var window = 0 if kind.is_global else kind.window
        var first_slot = kv_visible_slot(kind, first, 0)
        rt.ctx.enqueue_function[kv_visible_gather_fp8_kernel](
            codes,
            scales,
            out,
            Int32(row),
            Int32(self.head_dim),
            Int32(self.scales_per_row()),
            Int32(first_slot),
            Int32(window),
            grid_dim=max(1, stored),
            block_dim=_KV_FP8_BLOCK,
        )
        rt.ctx.synchronize()
        _ = log_debug(
            "gpu",
            "kv gather_visible route=cache_fp8 layer="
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
        """Refused, by name: this method serves rows in
        their STORED BF16 form, and this store's rows are
        E4M3 codes plus per-head scales - there is no
        stored BF16 form to hand over. The cache_fp8
        combination itself is LEGAL under the
        upstream-attention law (config/paths.mojo, design
        Part 3.2 admits cache_bf16 or cache_fp8), so this
        is not the combination refusal the f32 and f16
        stores raise: the unbuilt piece is the upstream
        route's FP8 operand feed - the route as built
        (Half B) takes its operands from the BF16 store
        only, and its store gate
        (attention_upstream_check_store) refuses this
        route before any gather is reached. This is the
        same refusal at the seam, so a direct caller
        hears it by name instead of receiving widened
        values under a stored-form contract. (The trait
        gained this requirement with Half B, after this
        store was built; the Stage 3 landing adds this
        answer - the f32 store's refusal is the pattern,
        with the fp8 facts stated as they are.)"""
        self._check_layer(layer)
        raise Error(
            "gpu_kv_store_no_stored_bf16: gather_visible_bf16"
            " serves stored BF16 rows; this store is the"
            " cache_fp8 store (E4M3 codes plus per-head"
            " scales), and the upstream route's FP8 operand"
            " feed is unbuilt - the route takes its operands"
            " from the cache_bf16 store only"
        )

    # -- read-back (proof / debug path) --------------

    def _check_visible(self, layer: Int, position: Int) raises:
        self._check_layer(layer)
        var first = self.layers[layer].first_visible_position()
        if position < first:
            raise Error(
                "gpu_kv_position_evicted: layer "
                + String(layer)
                + " position "
                + String(position)
                + " was evicted; first visible position is "
                + String(first)
            )
        if position >= self.layers[layer].appended:
            raise Error(
                "gpu_kv_position_not_written: layer "
                + String(layer)
                + " position "
                + String(position)
                + " has not been appended yet; next position is "
                + String(self.layers[layer].appended)
            )
        if not self.layers[layer].kind.is_global:
            var slot = position % self.layers[layer].kind.window
            if self.layers[layer].slot_position[slot] != position:
                raise Error(
                    "gpu_kv_position_evicted: layer "
                    + String(layer)
                    + " position "
                    + String(position)
                    + " was evicted; slot "
                    + String(slot)
                    + " holds position "
                    + String(self.layers[layer].slot_position[slot])
                )

    def read_key_row(
        mut self, mut rt: GpuRuntime, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's full K row, widened on device
        into an f32 staging buffer and downloaded. Same
        visibility refusals as the f32 cache's."""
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
            rt.ctx.enqueue_function[kv_gather_fp8_kernel](
                self.layers[layer].v_codes,
                self.layers[layer].v_scales,
                stage,
                Int32(row),
                Int32(self.head_dim),
                Int32(slot * row),
                Int32(slot * self.scales_per_row()),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
        else:
            rt.ctx.enqueue_function[kv_gather_fp8_kernel](
                self.layers[layer].k_codes,
                self.layers[layer].k_scales,
                stage,
                Int32(row),
                Int32(self.head_dim),
                Int32(slot * row),
                Int32(slot * self.scales_per_row()),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
        rt.ctx.synchronize()
        return download_f32(rt, stage, row)

    # -- checkpoint / rewind / release --------------
    #
    # DeviceKvCache's checkpoint machinery over FP8
    # snapshot buffers: the plan and restore indices are
    # device_kv's pure functions, shared unchanged; the
    # copies move the stored form exactly (codes through
    # the u8 copy, scales through device_kv's f32 row
    # copy), no conversion either way.

    def checkpoint(
        mut self, mut rt: GpuRuntime, rows: Int
    ) raises -> DeviceKvCheckpointFp8:
        """Snapshot the cache ahead of a speculative
        verify block of at most `rows` positions.
        Refusals: gpu_kv_checkpoint_bad_bound,
        gpu_kv_checkpoint_busy, and the plan's
        gpu_kv_checkpoint_layer_drift /
        gpu_kv_checkpoint_bound_exceeds_window."""
        if rows <= 0:
            raise Error(
                "gpu_kv_checkpoint_bad_bound: checkpoint bound must be"
                " positive, got "
                + String(rows)
            )
        if self.checkpoint_active:
            raise Error(
                "gpu_kv_checkpoint_busy: a checkpoint is already live;"
                " rounds never nest checkpoints"
            )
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
        var sp = self.scales_per_row()
        var code_elems = plan.entries() * row
        var scale_elems = plan.entries() * sp
        var snap_key_codes = create_zero_u8(rt, max(1, code_elems))
        var snap_value_codes = create_zero_u8(rt, max(1, code_elems))
        var snap_key_scales = create_zero_f32(rt, max(1, scale_elems))
        var snap_value_scales = create_zero_f32(rt, max(1, scale_elems))
        for s in range(plan.entries()):
            var layer = plan.snap_layer[s]
            var src_off = plan.snap_slot[s] * row
            var dst_off = s * row
            var src_scale_off = plan.snap_slot[s] * sp
            var dst_scale_off = s * sp
            rt.ctx.enqueue_function[kv_row_copy_u8_kernel](
                snap_key_codes,
                self.layers[layer].k_codes,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_u8_kernel](
                snap_value_codes,
                self.layers[layer].v_codes,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                snap_key_scales,
                self.layers[layer].k_scales,
                Int32(sp),
                Int32(dst_scale_off),
                Int32(src_scale_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                snap_value_scales,
                self.layers[layer].v_scales,
                Int32(sp),
                Int32(dst_scale_off),
                Int32(src_scale_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
        rt.ctx.synchronize()
        self.checkpoint_active = True
        var cp = DeviceKvCheckpointFp8(
            plan^,
            row,
            sp,
            snap_key_codes^,
            snap_value_codes^,
            snap_key_scales^,
            snap_value_scales^,
        )
        _ = log_debug(
            "gpu.kv.checkpoint",
            "checkpoint route=cache_fp8 base="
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
        mut self, mut rt: GpuRuntime, cp: DeviceKvCheckpointFp8, to: Int
    ) raises:
        """Restore the cache to the committed position
        `to`, in [cp.base, cp.base + cp.rows]:
        DeviceKvCache.rewind_to's contract over FP8
        snapshots (codes and scales restored exactly).
        Refusals: gpu_kv_checkpoint_not_live,
        gpu_kv_rewind_out_of_range."""
        if not cp.active or not self.checkpoint_active:
            raise Error(
                "gpu_kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
        var restore = device_kv_checkpoint_restore_indices(cp.plan, to)
        var row = self.row_len()
        var sp = self.scales_per_row()
        var from_pos = self.layers[0].appended
        for i in range(len(restore)):
            var s = restore[i]
            var layer = cp.plan.snap_layer[s]
            var dst_off = cp.plan.snap_slot[s] * row
            var src_off = s * row
            var dst_scale_off = cp.plan.snap_slot[s] * sp
            var src_scale_off = s * sp
            rt.ctx.enqueue_function[kv_row_copy_u8_kernel](
                self.layers[layer].k_codes,
                cp.snap_key_codes,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_u8_kernel](
                self.layers[layer].v_codes,
                cp.snap_value_codes,
                Int32(row),
                Int32(dst_off),
                Int32(src_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                self.layers[layer].k_scales,
                cp.snap_key_scales,
                Int32(sp),
                Int32(dst_scale_off),
                Int32(src_scale_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_kernel](
                self.layers[layer].v_scales,
                cp.snap_value_scales,
                Int32(sp),
                Int32(dst_scale_off),
                Int32(src_scale_off),
                grid_dim=1,
                block_dim=_KV_FP8_BLOCK,
            )
            self.layers[layer].slot_position[cp.plan.snap_slot[s]] = (
                cp.plan.snap_slot_position[s]
            )
        for layer in range(len(self.layers)):
            self.layers[layer].appended = to
        rt.ctx.synchronize()
        _ = log_debug(
            "gpu.kv.checkpoint",
            "rewind route=cache_fp8 from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.plan.base)
            + " restored_slots="
            + String(len(restore)),
        )

    def release_checkpoint(
        mut self, cp: DeviceKvCheckpointFp8
    ) raises:
        """Drop a live checkpoint without rewinding.
        Refusal: gpu_kv_checkpoint_not_live."""
        if not cp.active or not self.checkpoint_active:
            raise Error(
                "gpu_kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
        self.checkpoint_active = False
        _ = log_debug(
            "gpu.kv.checkpoint",
            "release route=cache_fp8 base="
            + String(cp.plan.base)
            + " rows="
            + String(cp.plan.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
