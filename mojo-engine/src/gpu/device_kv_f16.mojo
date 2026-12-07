# gpu/device_kv_f16.mojo - the device FP16 cache
# storage route (Pathways Stage 2, 2026-12-02): route
# cache_f16 at site kv.storage, device half.
#
# DeviceKvCache's twin with FP16 storage: one K and one
# V DeviceBuffer[DType.float16] per layer, B1 layout,
# the same slot / ring / checkpoint semantics, and the
# reservation priced through kv_total_bytes at "f16"
# (exactly half the f32 total: 1,826,619,392 B against
# 3,653,238,784 B on Glimmer at context 131,072 - the
# same line as the BF16 route; the formats differ in
# rounding, never in price).
#
# Conversion lives at the two boundaries, nowhere else:
# - WRITE: the scatter kernels narrow f32 rows to FP16
#   as rows land, through the host bit codec itself
#   (kv/cache_f16.mojo's f32_to_f16_bits, cycle-3
#   critic fix G021): saturation, round-to-nearest-
#   even, subnormals, and NaN canonicalization are the
#   codec's one algorithm, so this route never stores
#   an infinity and host/device agree bit for bit.
#   (f16_saturate remains re-exported from the plan
#   module for its standing test, but the kernels no
#   longer narrow through it.) The
#   append shapes are the standing ones: host append
#   (one-row f32 staging), device-resident append
#   (wave 10's append structure: no synchronize, the
#   queue orders the work), and the batched append
#   (wave 7's plan shape: validate and commit every
#   slot in append order, then one launch per K/V for
#   a consecutive slot run, per-row launches otherwise;
#   the copies are exact under either shape, so the
#   device result is bit-identical between them).
# - READ: cast-on-read. gather_visible ALWAYS
#   materializes an f32 buffer in visible order through
#   the widening gather kernel, even when the raw order
#   already matches: attention consumes f32 on this
#   route (an FP16 cache unlocks no upstream attention;
#   the upstream gate takes BF16 or FP8), so the raw
#   FP16 buffer is never handed to a kernel that
#   expects f32. read_key_row / read_value_row widen
#   through the same kernel into an f32 staging buffer.
#
# The pure accounting (slot rule, append refusal names,
# checkpoint plan and restore indices, byte totals) is
# gpu/device_kv.mojo's, reused unchanged: the refusal
# surface is one surface (gpu_kv_*), VM-tested there and
# through this module's own VM test for the f16 byte
# math. Host/device codec agreement is one algorithm
# by construction since G021 (both stores narrow
# through f32_to_f16_bits); the card-window proof
# over the adversarial vector set including overflow
# rows and the NaN payload classes remains owed and
# is named in the stage filing.
#
# Refusals: gpu/device_kv's family by name
# (gpu_kv_shape_mismatch, gpu_kv_out_of_order_position,
# gpu_kv_capacity_exceeded, gpu_kv_invalid_layer,
# gpu_kv_position_evicted, gpu_kv_position_not_written,
# the gpu_kv_checkpoint_* family, gpu_budget_exceeded
# through the runtime).


from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer

from config.paths import cache_bytes_per_element
from diag import debug_enabled, log_debug
from telemetry import emit_span_oneshot
from gpu.context import (
    GPU_SCRATCH_ENVELOPE_BYTES,
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from gpu.device_kv import (
    kv_append_batch_plan,
    DeviceKvCheckpointPlan,
    device_kv_checkpoint_plan,
    device_kv_checkpoint_restore_indices,
    kv_append_refusal,
    kv_append_slots_consecutive,
    kv_capacity_positions,
    kv_i32_checked,
    kv_slot_of,
    kv_total_bytes,
    kv_visible_slot,
    resolve_kv_gather_sync,
)
from gpu.kv_store import DeviceKvStore
from kv.cache import LayerKind, checked_mul

comptime _KV_F16_BLOCK = 256
comptime _ZERO_F16_BLOCK = 256
from gpu.device_kv_f16_plan import (
    device_kv_f16_bytes_per_position,
    f16_saturate,
)
from gpu.device_kv_f16_kernels import (
    zero_f16_kernel,
    create_zero_f16,
    kv_scatter_f16_kernel,
    kv_scatter_rows_f16_kernel,
    kv_gather_f16_kernel,
    kv_visible_gather_f16_kernel,
    kv_row_copy_f16_kernel,
)


# ---------------------------------------------------------------------------
# One layer's device storage plus its B1 host-side state
# ---------------------------------------------------------------------------


struct DeviceKvLayerF16(Movable):
    var kind: LayerKind
    var capacity: Int
    var k_buf: DeviceBuffer[DType.float16]
    var v_buf: DeviceBuffer[DType.float16]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when never written.
    var slot_position: List[Int]
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        capacity: Int,
        var k_buf: DeviceBuffer[DType.float16],
        var v_buf: DeviceBuffer[DType.float16],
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


struct DeviceKvCheckpointF16(Movable):
    """One live device FP16 KV checkpoint: device_kv's
    plan (host-side slot accounting, shared) plus the
    snapshot rows themselves as FP16, in two flat device
    buffers at plan-entry stride. The buffers exist even
    when the plan guards no slot, at one row."""

    var plan: DeviceKvCheckpointPlan
    var active: Bool
    var row_len: Int
    var snap_keys: DeviceBuffer[DType.float16]
    var snap_values: DeviceBuffer[DType.float16]

    def __init__(
        out self,
        var plan: DeviceKvCheckpointPlan,
        row_len: Int,
        var snap_keys: DeviceBuffer[DType.float16],
        var snap_values: DeviceBuffer[DType.float16],
    ):
        self.plan = plan^
        self.active = True
        self.row_len = row_len
        self.snap_keys = snap_keys^
        self.snap_values = snap_values^

    def snapshot_elements(self) -> Int:
        """FP16 elements held by the slot snapshots
        (keys + values)."""
        return 2 * self.plan.entries() * self.row_len

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes at this cache's element price:
        the paths module's definition at f16."""
        return (
            2
            * max(1, self.plan.entries())
            * self.row_len
            * cache_bytes_per_element("f16")
        )


struct DeviceKvCacheF16(Movable, DeviceKvStore):
    """A device KV cache for one sequence storing FP16:
    DeviceKvCache's layout, semantics, and refusal
    family, with conversion at the write and read
    boundaries and f32 at every consumer seam. Conforms
    to gpu.kv_store.DeviceKvStore (the cache_f16 route
    of the pathways switchboard), the surface the layer
    machinery consumes on either cache route."""

    var layers: List[DeviceKvLayerF16]
    var num_kv_heads: Int
    var head_dim: Int
    var context_len: Int
    var total_bytes: Int
    var reservation_released: Bool
    var checkpoint_active: Bool
    # Cycle-2 fix G059: the gather sync gate,
    # resolved once in build (True = queued variant).
    var gather_queued: Bool
    # The cast-on-read widening pair (the BF16 store's
    # card-stage fix, 2026-12-02, inherited by this
    # store from birth): gather_visible materializes
    # into these two store-owned f32 buffers (one K,
    # one V), grown only (1.5x steps) to the largest
    # gather the store has served. A pool-drawn gather
    # acquires an exact stored x row class from the
    # runtime scratch pool on every step; the pool parks
    # by exact size, so a decode whose stored count grows
    # every step pins a fresh class per step - the BF16
    # route's first window OOM'd its needle legs at
    # ~21.5 GB that way. The pair is bounded
    # by 1.5x the largest gather (at full context
    # 131,072 x 256 floats: <= ~402 MB for the pair,
    # inside the scratch envelope's accounting), and
    # reuse is safe on the context's single in-order
    # queue: a layer's attention launch is enqueued
    # before the next layer's gather writes, the wave-8
    # arena's argument. gather_is_owned is therefore
    # False on this route: the store owns the pair and
    # callers never release it.
    var wide_k: List[DeviceBuffer[DType.float32]]
    var wide_v: List[DeviceBuffer[DType.float32]]
    var wide_capacity: Int

    def __init__(
        out self,
        var layers: List[DeviceKvLayerF16],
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
        self.gather_queued = False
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
    ) raises -> DeviceKvCacheF16:
        """Reserve the exact FP16 KV total (kv_total_bytes
        at "f16", half the f32 figure), then allocate
        every layer's two zero-filled FP16 buffers.
        Raises gpu_budget_exceeded (via the runtime)
        before the first buffer exists when the total is
        over cap. Emits the route's first-use line."""
        var total = kv_total_bytes(
            pattern, num_kv_heads, head_dim, context_len, "f16"
        )
        rt.reserve_kv(total)
        # Cycle-1 fix T25: a failure after the reserve
        # returns the reservation before the original
        # error propagates (the DeviceWeights.build rule).
        try:
            var row = num_kv_heads * head_dim
            var layers = List[DeviceKvLayerF16](capacity=len(pattern))
            for i in range(len(pattern)):
                var kind = pattern[i].copy()
                var capacity = kv_capacity_positions(kind, context_len)
                var elems = capacity * row
                var k_buf = create_zero_f16(rt, elems)
                var v_buf = create_zero_f16(rt, elems)
                var slot_position = List[Int]()
                if not kind.is_global:
                    slot_position.resize(kind.window, -1)
                layers.append(
                    DeviceKvLayerF16(
                        kind, capacity, k_buf^, v_buf^, slot_position^
                    )
                )
            _ = emit_span_oneshot("device kv")
            _ = log_debug(
                "gpu",
                "device kv built route=cache_f16 layers="
                + String(len(pattern))
                + " kv_bytes="
                + String(total)
                + " bytes_per_position="
                + String(device_kv_f16_bytes_per_position(row)),
            )
            var cache = DeviceKvCacheF16(
                layers^, num_kv_heads, head_dim, context_len, total
            )
            cache.gather_queued = resolve_kv_gather_sync()
            return cache^
        except e:
            rt.unreserve_kv(total)
            raise e

    @staticmethod
    def empty(
        num_kv_heads: Int, head_dim: Int, context_len: Int
    ) -> DeviceKvCacheF16:
        """An unbuilt store: no layers, no buffers, no
        reservation. The model's unused-route slot (the
        construction wiring holds one store per route and
        builds exactly one); every layer access on it
        refuses gpu_kv_invalid_layer by the ordinary check,
        and it is never read on the route that built the
        other store."""
        return DeviceKvCacheF16(
            List[DeviceKvLayerF16](),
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

    def cache_dtype(self) -> String:
        """The cache route this store belongs to: "f16"."""
        return "f16"

    def widen_raw_bf16(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.bfloat16]:
        raise Error(
            "attn_widen_unavailable: the fused-widen route"
            " needs a narrowing store; this store does not"
            " serve raw BF16 rows"
        )

    def widen_raw_f16(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float16]:
        self._check_layer(layer)
        if want_value:
            return self.layers[layer].v_buf.copy()
        return self.layers[layer].k_buf.copy()

    def widen_codes_fp8(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.uint8]:
        raise Error(
            "attn_widen_unavailable: the fused-widen route"
            " needs a narrowing store; this store does not"
            " serve raw FP8 codes"
        )

    def widen_scales_fp8(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        raise Error(
            "attn_widen_unavailable: the fused-widen route"
            " needs a narrowing store; this store does not"
            " serve FP8 scales"
        )

    def ring_raw_buffer(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """The G128 ring-direct seam: this store's raw
        buffers hold f16 rows, not f32, so the
        ring route refuses by name (the gather route
        stays its attention feed)."""
        raise Error(
            "attn_ring_direct_unavailable: the "
            + "f16"
            + " store's raw buffers are not f32; the"
            + " ring-direct route needs the f32 store"
        )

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
        _ = emit_span_oneshot("device kv")
        _ = log_debug(
            "gpu",
            "device kv reservation released route=cache_f16 bytes="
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

    def key_buffer_f16(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.float16]:
        """The layer's raw FP16 K device buffer. Proof and
        debug surface only: attention consumes
        gather_visible's widened f32, never this buffer."""
        self._check_layer(layer)
        return self.layers[layer].k_buf.copy()

    def value_buffer_f16(
        self, layer: Int
    ) raises -> DeviceBuffer[DType.float16]:
        """The layer's raw FP16 V device buffer; see
        key_buffer_f16."""
        self._check_layer(layer)
        return self.layers[layer].v_buf.copy()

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
            "kv append route=cache_f16 layer="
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
        var k_stage = upload_f32(rt, k_row)
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].k_buf,
            k_stage,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            Int32(0),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
        )
        var v_stage = upload_f32(rt, v_row)
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].v_buf,
            v_stage,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            Int32(0),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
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
        device buffers (the residency path, wave 10's
        append structure): the narrowing scatter is
        device-to-device and NO SYNCHRONIZE follows (the
        Wave F rule DeviceKvCache.append_device states:
        the single queue executes in enqueue order, and
        every read-back path synchronizes for itself)."""
        var row = self.row_len()
        var slot = self._append_slot(layer, position, row, row)
        var offset = slot * row
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].k_buf,
            k_buf,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            Int32(0),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
        )
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].v_buf,
            v_buf,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            Int32(0),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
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
        plan-then-scatter-then-commit (cycle-2 fix G025):
        kv_append_batch_plan validates EVERY row first,
        the scatter launches are built, and only then does
        _append_commit land the host state, in append
        order, so a mid-batch refusal or a failed scatter
        leaves zero phantom stored rows; then one consecutive
        slot run moves in ONE narrowing launch per K/V
        (kv_scatter_rows_f16_kernel), and any other
        shape takes per-row narrowing launches from the
        same plan, in row order. The device result is
        bit-identical under either shape. No
        synchronize (the residency rule)."""
        var row = self.row_len()
        self._check_layer(layer)
        var slots = kv_append_batch_plan(
            layer,
            self.layers[layer].kind,
            self.layers[layer].capacity,
            self.layers[layer].appended,
            start_position,
            batch,
            row,
            row,
            row,
        )
        self.scatter_batch_planned(rt, layer, k_buf, v_buf, slots)
        for i in range(batch):
            self._append_commit(layer, slots[i], start_position + i)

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
        buffers into a KNOWN slot of this layer, narrowing
        at the boundary: the two kv_scatter_f16_kernel
        launches. The caller has already validated the
        append with _append_slot and owns the commit; this
        is launches only, no synchronize."""
        self._check_layer(layer)
        var row = self.row_len()
        var offset = slot * row
        var src_offset = src_row * row
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].k_buf,
            k_buf,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            kv_i32_checked(src_offset, "src_offset"),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
        )
        rt.ctx.enqueue_function[kv_scatter_f16_kernel](
            self.layers[layer].v_buf,
            v_buf,
            Int32(row),
            kv_i32_checked(offset, "offset"),
            kv_i32_checked(src_offset, "src_offset"),
            grid_dim=1,
            block_dim=_KV_F16_BLOCK,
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
        built (cycle-1 fix L4). One consecutive run moves in ONE
        kv_scatter_rows_f16_kernel launch per K/V; any
        other shape takes per-row narrowing launches from
        the same plan, in row order. The device result is
        bit-identical under either shape. No synchronize
        (the residency rule)."""
        self._check_layer(layer)
        var row = self.row_len()
        var batch = len(slots)
        if kv_append_slots_consecutive(slots):
            rt.ctx.enqueue_function[kv_scatter_rows_f16_kernel](
                self.layers[layer].k_buf,
                k_buf,
                Int32(row),
                kv_i32_checked(slots[0], "slots[0]"),
                grid_dim=batch,
                block_dim=_KV_F16_BLOCK,
            )
            rt.ctx.enqueue_function[kv_scatter_rows_f16_kernel](
                self.layers[layer].v_buf,
                v_buf,
                Int32(row),
                kv_i32_checked(slots[0], "slots[0]"),
                grid_dim=batch,
                block_dim=_KV_F16_BLOCK,
            )
            if debug_enabled():
                _ = emit_span_oneshot("kv append")
            _ = log_debug(
                "gpu",
                "kv append batched route=cache_f16 layer="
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
                " route=cache_f16 layer="
                + String(layer)
                + " rows="
                + String(batch)
                + " (slots not one consecutive run)",
            )

    # -- visible-order read for attention (cast-on-read) ----------------

    def gather_is_owned(self, layer: Int) raises -> Bool:
        """Whether gather_visible's return for this layer
        is caller-owned scratch: never on this route. The
        FP16 gather always materializes the widened f32
        copy (cast-on-read), but into the store's own
        grow-only widening pair (see the wide_k field
        note: a pool-drawn exact-size gather pins a
        fresh scratch class per decode step, the failure
        the BF16 route's first window hit), so the
        return is a view of store-owned memory and must
        NEVER be released."""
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
        already enqueued on the single in-order queue,
        the same replacement the wave-8 arena performs."""
        if need > self.wide_capacity:
            var target = need
            var grown = self.wide_capacity + self.wide_capacity // 2
            if grown > target:
                target = grown
            # Cycle-2 fix G190: the bf16 route's cycle-1
            # fix L83 envelope check, ported: the widening
            # pair grows outside the budget ledger, so its
            # post-growth bytes are charged against the
            # scratch envelope here, refusing by name past
            # it. This route holds no native pair, so the
            # widening pair is the whole charge.
            var combined = target * 4 * 2
            if combined > GPU_SCRATCH_ENVELOPE_BYTES:
                raise Error(
                    "gpu_budget_exceeded: cache_f16 gather pairs"
                    " would hold "
                    + String(combined)
                    + " B after this growth, past the scratch"
                    " envelope "
                    + String(GPU_SCRATCH_ENVELOPE_BYTES)
                    + " B"
                )
            var fresh_k = rt.ctx.enqueue_create_buffer[DType.float32](target)
            var fresh_v = rt.ctx.enqueue_create_buffer[DType.float32](target)
            self.wide_k.clear()
            self.wide_k.append(fresh_k^)
            self.wide_v.clear()
            self.wide_v.append(fresh_v^)
            self.wide_capacity = target
            _ = log_debug(
                "gpu",
                "kv widen pair grow route=cache_f16 capacity="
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

        Unlike the f32 cache's gather, this ALWAYS
        materializes (cast-on-read): the raw FP16 buffer
        is never handed to an f32 consumer, even when
        its slot order already matches visible order.
        The materialization lands in the store's own
        grow-only widening pair (the gather kernel writes
        every element of the used span), so the return
        is store-owned: the caller never releases it
        (gather_is_owned is False), and the next gather
        on this store may overwrite it once the reading
        launches are enqueued, the single-queue order
        every consumer already follows."""
        self._check_layer(layer)
        var kind = self.layers[layer].kind.copy()
        var first = self.layers[layer].first_visible_position()
        var stored = self.layers[layer].stored()
        var row = self.row_len()
        var src = (
            self.layers[layer]
            .v_buf.copy() if want_value else self.layers[layer]
            .k_buf.copy()
        )
        var pair = self._widen_pair(rt, max(1, stored * row))
        var out = pair[1].copy() if want_value else pair[0].copy()
        var window = 0 if kind.is_global else kind.window
        var first_slot = kv_visible_slot(kind, first, 0)
        rt.ctx.enqueue_function[kv_visible_gather_f16_kernel](
            src,
            out,
            Int32(row),
            kv_i32_checked(first_slot, "first_slot"),
            kv_i32_checked(window, "window"),
            grid_dim=max(1, stored),
            block_dim=_KV_F16_BLOCK,
        )
        # Cycle-2 fix G059: the queued variant
        # skips this drain; enqueue order is the
        # contract (see resolve_kv_gather_sync).
        if not self.gather_queued:
            rt.ctx.synchronize()
        _ = emit_span_oneshot("kv gather_visible")
        _ = log_debug(
            "gpu",
            "kv gather_visible route=cache_f16 layer="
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
        store's rows are FP16, and the only consumer of
        stored-BF16 operands is the upstream attention
        route, whose combination law (config/paths.mojo,
        design Part 3.2) requires the cache_bf16 (or
        cache_fp8) route - an FP16 cache can never serve
        upstream attention. Resolution refuses the
        combination before construction; this is the
        same refusal at the seam, so a direct caller
        hears the one name. (The trait gained this
        requirement with Half B, after this store was
        built; the Half B landing adds this answer -
        the f32 store's refusal is the pattern.)"""
        self._check_layer(layer)
        raise Error(
            "path_combo_upstream_attn_needs_bf16_or_fp8_cache:"
            " route=attn_upstream_bf16 needs the cache route"
            " cache_bf16 or cache_fp8; this store is the"
            " cache_f16 store"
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
            rt.ctx.enqueue_function[kv_gather_f16_kernel](
                self.layers[layer].v_buf,
                stage,
                Int32(row),
                kv_i32_checked(slot * row, "slot * row"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
        else:
            rt.ctx.enqueue_function[kv_gather_f16_kernel](
                self.layers[layer].k_buf,
                stage,
                Int32(row),
                kv_i32_checked(slot * row, "slot * row"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
        rt.ctx.synchronize()
        return download_f32(rt, stage, row)

    # -- checkpoint / rewind / release --------------
    #
    # DeviceKvCache's checkpoint machinery over FP16
    # snapshot buffers: the plan and restore indices are
    # device_kv's pure functions, shared unchanged; the
    # row copies move FP16 bits (snapshots hold the
    # stored values exactly, no conversion either way).

    def checkpoint(
        mut self, mut rt: GpuRuntime, rows: Int
    ) raises -> DeviceKvCheckpointF16:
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
        var elems = plan.entries() * row
        var snap_keys = create_zero_f16(rt, max(1, elems))
        var snap_values = create_zero_f16(rt, max(1, elems))
        for s in range(plan.entries()):
            var layer = plan.snap_layer[s]
            var src_off = plan.snap_slot[s] * row
            var dst_off = s * row
            rt.ctx.enqueue_function[kv_row_copy_f16_kernel](
                snap_keys,
                self.layers[layer].k_buf,
                Int32(row),
                kv_i32_checked(dst_off, "dst_off"),
                kv_i32_checked(src_off, "src_off"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_f16_kernel](
                snap_values,
                self.layers[layer].v_buf,
                Int32(row),
                kv_i32_checked(dst_off, "dst_off"),
                kv_i32_checked(src_off, "src_off"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
        rt.ctx.synchronize()
        self.checkpoint_active = True
        var cp = DeviceKvCheckpointF16(plan^, row, snap_keys^, snap_values^)
        _ = emit_span_oneshot("checkpoint")
        _ = log_debug(
            "gpu.kv.checkpoint",
            "checkpoint route=cache_f16 base="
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
        mut self, mut rt: GpuRuntime, cp: DeviceKvCheckpointF16, to: Int
    ) raises:
        """Restore the cache to the committed position
        `to`, in [cp.base, cp.base + cp.rows]:
        DeviceKvCache.rewind_to's contract over FP16
        snapshots. Refusals: gpu_kv_checkpoint_not_live,
        gpu_kv_rewind_out_of_range."""
        if not cp.active or not self.checkpoint_active:
            raise Error(
                "gpu_kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
        # Cycle-2 fix G164: the checkpoint must belong to
        # this store's geometry; a foreign handle refuses
        # by name instead of rewriting this cache.
        if cp.row_len != self.row_len():
            raise Error(
                "gpu_kv_checkpoint_layer_drift: checkpoint geometry"
                " (row " + String(cp.row_len) + ") does not match this"
                " cache (row " + String(self.row_len()) + ")"
            )
        for s in range(cp.plan.entries()):
            if (
                cp.plan.snap_layer[s] < 0
                or cp.plan.snap_layer[s] >= len(self.layers)
            ):
                raise Error(
                    "gpu_kv_checkpoint_layer_drift: checkpoint guards"
                    " layer " + String(cp.plan.snap_layer[s])
                    + ", cache has " + String(len(self.layers)) + " layers"
                )
        var restore = device_kv_checkpoint_restore_indices(cp.plan, to)
        var row = self.row_len()
        var from_pos = self.layers[0].appended
        # Cycle-2 fix G165 (site 4): host-side changes are
        # staged in locals while the copies launch; the
        # queue synchronizes BEFORE any of them lands, so
        # a mid-rewind failure cannot leave host state
        # claiming a completion the device never reached.
        var stage_layer = List[Int]()
        var stage_slot = List[Int]()
        var stage_position = List[Int]()
        for i in range(len(restore)):
            var s = restore[i]
            var layer = cp.plan.snap_layer[s]
            var dst_off = cp.plan.snap_slot[s] * row
            var src_off = s * row
            rt.ctx.enqueue_function[kv_row_copy_f16_kernel](
                self.layers[layer].k_buf,
                cp.snap_keys,
                Int32(row),
                kv_i32_checked(dst_off, "dst_off"),
                kv_i32_checked(src_off, "src_off"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
            rt.ctx.enqueue_function[kv_row_copy_f16_kernel](
                self.layers[layer].v_buf,
                cp.snap_values,
                Int32(row),
                kv_i32_checked(dst_off, "dst_off"),
                kv_i32_checked(src_off, "src_off"),
                grid_dim=1,
                block_dim=_KV_F16_BLOCK,
            )
            stage_layer.append(layer)
            stage_slot.append(cp.plan.snap_slot[s])
            stage_position.append(cp.plan.snap_slot_position[s])
        rt.ctx.synchronize()
        for i in range(len(stage_layer)):
            self.layers[stage_layer[i]].slot_position[stage_slot[i]] = (
                stage_position[i]
            )
        for layer in range(len(self.layers)):
            self.layers[layer].appended = to
        _ = emit_span_oneshot("rewind")
        _ = log_debug(
            "gpu.kv.checkpoint",
            "rewind route=cache_f16 from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.plan.base)
            + " restored_slots="
            + String(len(restore)),
        )

    def release_checkpoint(
        mut self, cp: DeviceKvCheckpointF16
    ) raises:
        """Drop a live checkpoint without rewinding.
        Refusal: gpu_kv_checkpoint_not_live."""
        if not cp.active or not self.checkpoint_active:
            raise Error(
                "gpu_kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
        # Cycle-2 fix G164: the checkpoint must belong to
        # this store's geometry; a foreign handle refuses
        # by name instead of rewriting this cache.
        if cp.row_len != self.row_len():
            raise Error(
                "gpu_kv_checkpoint_layer_drift: checkpoint geometry"
                " (row " + String(cp.row_len) + ") does not match this"
                " cache (row " + String(self.row_len()) + ")"
            )
        for s in range(cp.plan.entries()):
            if (
                cp.plan.snap_layer[s] < 0
                or cp.plan.snap_layer[s] >= len(self.layers)
            ):
                raise Error(
                    "gpu_kv_checkpoint_layer_drift: checkpoint guards"
                    " layer " + String(cp.plan.snap_layer[s])
                    + ", cache has " + String(len(self.layers)) + " layers"
                )
        self.checkpoint_active = False
        _ = emit_span_oneshot("release")
        _ = log_debug(
            "gpu.kv.checkpoint",
            "release route=cache_f16 base="
            + String(cp.plan.base)
            + " rows="
            + String(cp.plan.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
