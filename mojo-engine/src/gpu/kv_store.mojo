# kv_store.mojo - Pathways Stage 1, card stage (item 11):
# the device KV store seam.
#
# The layer machinery (model/gpu_layer.mojo, model/
# gpu_layer_batch.mojo, spec/gpu_verify.mojo) consumes a
# device KV cache through exactly the surface declared
# here: position state, the append slot/commit pair, the
# planned-batch scatter, the visible-order gather, and the
# row read-back. Four stores implement it today:
#
#   gpu.device_kv.DeviceKvCache        (route cache_f32)
#   gpu.device_kv_bf16.DeviceKvCacheBf16 (route cache_bf16)
#   gpu.device_kv_f16.DeviceKvCacheF16  (route cache_f16)
#   gpu.device_kv_fp8.DeviceKvCacheFp8 (route cache_fp8,
#     Pathways Stage 3: E4M3 codes plus per-head scales,
#     narrowing and widening through the host codec's
#     own functions, called from its kernels)
#
# The 16-bit stores narrow at their write boundary and
# widen at their read boundary (cast-on-read), so every
# consumer above this seam sees the same f32 rows,
# buffers, and refusal names on every route; only the
# stored bytes and their rounding differ. The seam
# exists so the model's construction can pick the store
# behind the resolved cache route (config/paths.mojo)
# without the layer files growing a second, smeared
# copy of every step.
#
# Ownership notes that are part of the surface:
# - gather_visible returns an f32 buffer of stored_len x
#   row_len floats in visible order. gather_is_owned
#   answers whether that buffer is caller-owned scratch
#   (release it with rt.release_f32 once the launches
#   reading it are enqueued) or a view of the store's own
#   memory (NEVER release it). The f32 store returns its
#   raw buffer when the slot order already is the visible
#   order and a pooled copy when a gather is needed; the
#   16-bit stores always materialize the widened copy,
#   but into their own grow-only widening pair (a pooled
#   exact-size draw per step pinned a fresh scratch
#   class per decode step and OOM'd the BF16 route's
#   first card window), so their gathers are never
#   caller-owned.
# - scatter_row_at_slot / scatter_batch_planned are the
#   data movement for appends the CALLER has already
#   planned (kv_append_batch_plan for the batch; the
#   batch caller commits the host state only after the
#   launches are built, cycle-1 fix L4): the store moves the
#   rows with its own kernels (exact copies on the f32
#   route, the narrowing cast on the BF16 route) and the
#   device result is bit-identical under either launch
#   shape the plan selects.
#
# Half B (Pathways Stage 1) adds one read to the
# surface: gather_visible_bf16, the visible rows in
# their STORED BF16 form (no widening), the operand
# feed for the upstream attention route
# (attention/upstream_bf16.mojo). Only the BF16 store
# can serve it; the f32 and f16 stores' implementations
# refuse with the combination's own name
# (path_combo_upstream_attn_needs_bf16_or_fp8_cache,
# defined in config/paths.mojo), because asking an f32
# or f16 store for BF16 operands IS that illegal
# combination arriving at the seam. The FP8 store
# refuses too, by its own name
# (gpu_kv_store_no_stored_bf16): its combination is
# legal, but its rows are E4M3 codes, not stored BF16,
# and the route's FP8 operand feed is unbuilt - the
# route's store gate refuses the pairing first. On the
# BF16 store the return is a view of store-owned memory
# under the same law as the widening pair: NEVER
# release it.
#
# Diag: the stores emit their own lines on the gpu phase
# through src/diag.mojo; this module is declarations only.
# Telemetry is likewise emitted by implementations (the
# stores, through the telemetry seam), never here
# (cycle-2 fix G078).

from max.gpu.host import DeviceBuffer

from gpu.context import GpuRuntime
from kv.cache import LayerKind


def cache_store_route_refusal(dtype: String) -> String:
    """The construction switch's validation, pure: the
    full refusal message for a cache dtype that has no
    store built behind its slot, or "" for a built route.
    f32 is the standing reference route, bf16 the
    Stage 1 cache_bf16 route, f16 the Stage 2
    cache_f16 route, and fp8 the Stage 3 cache_fp8
    route; the other named slots
    (design Part 2.2) refuse path_route_unbuilt until
    their own stages land, and anything else is not a
    cache dtype at all (paths_bad_cache_dtype, the
    switchboard's own name). Model construction raises
    this before any device work exists, and the host
    tests hold the names here so the card legs and the
    suite read the same table."""
    if (
        dtype == "f32"
        or dtype == "bf16"
        or dtype == "f16"
        or dtype == "fp8"
    ):
        return String("")
    if dtype == "i8" or dtype == "fp4":
        return (
            "path_route_unbuilt: cache route "
            + dtype
            + " is named but unbuilt (built routes: f32, bf16, f16, fp8)"
        )
    return (
        "paths_bad_cache_dtype: cache route "
        + dtype
        + " (valid: f32, bf16, f16, fp8, i8, fp4)"
    )


trait DeviceKvStore:
    """The device KV cache surface the layer machinery
    consumes. All four route stores conform; see the module
    header for the ownership rules that ride along."""

    def layer_count(self) -> Int:
        """Layers held by the store."""
        ...

    def row_len(self) -> Int:
        """Elements in one position's row (kv_heads *
        head_dim), the same count on either route: the
        routes differ in bytes per element, never in
        elements."""
        ...

    def cache_dtype(self) -> String:
        """The cache route this store belongs to
        ("f32" / "bf16" / "f16" / "fp8")."""
        ...

    def layer_kind(self, layer: Int) raises -> LayerKind:
        """The layer's kind (global or windowed)."""
        ...

    def capacity_positions(self, layer: Int) raises -> Int:
        """Positions the layer's ring holds."""
        ...

    def stored_len(self, layer: Int) raises -> Int:
        """Positions currently stored (visible)."""
        ...

    def next_position(self, layer: Int) raises -> Int:
        """The next position an append must carry."""
        ...

    def first_visible_position(self, layer: Int) raises -> Int:
        """Absolute position of the oldest stored entry."""
        ...

    def gather_is_owned(self, layer: Int) raises -> Bool:
        """Whether gather_visible's return for this layer
        is caller-owned scratch (True) or a view of the
        store's own buffer (False, never release it)."""
        ...

    def _append_slot(
        self, layer: Int, position: Int, k_len: Int, v_len: Int
    ) raises -> Int:
        """Validate one append and return its storage
        slot, refusing by the shared gpu_kv_* names."""
        ...

    def _append_commit(mut self, layer: Int, slot: Int, position: Int):
        """Book a validated append into the host state."""
        ...

    def append(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_row: List[Float32],
        v_row: List[Float32],
        position: Int,
    ) raises:
        """Append one position's rows from the host
        (synchronizing; proof and staging paths)."""
        ...

    def append_device(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        position: Int,
    ) raises:
        """Append one position's rows from resident f32
        device buffers, no synchronize (the queue orders
        the launches). On the BF16 route the rows narrow
        at this boundary."""
        ...

    def scatter_row_at_slot(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        src_row: Int,
        slot: Int,
    ) raises:
        """Move row `src_row` of the resident buffers
        into a KNOWN slot (the caller planned it with
        _append_slot and owns the commit)."""
        ...

    def scatter_batch_planned(
        mut self,
        mut rt: GpuRuntime,
        layer: Int,
        k_buf: DeviceBuffer[DType.float32],
        v_buf: DeviceBuffer[DType.float32],
        slots: List[Int],
    ) raises:
        """Move a whole planned batch (slots already
        validated and committed in append order): one
        launch per K/V when the slots are one consecutive
        run, per-row launches otherwise; bit-identical
        under either shape."""
        ...

    def gather_visible(
        mut self, mut rt: GpuRuntime, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's visible K (or V) rows in
        absolute-position order as f32: stored_len x
        row_len floats, the layout the attention kernels
        consume on every route."""
        ...

    def gather_visible_bf16(
        mut self, mut rt: GpuRuntime, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.bfloat16]:
        """The layer's visible K (or V) rows in
        absolute-position order in their STORED BF16
        form: stored_len x row_len BF16 elements, the
        operand layout the upstream attention route
        consumes. BF16 store only, store-owned (never
        release); the f32 and f16 stores refuse by the
        combination's name, and the fp8 store by its own
        name (gpu_kv_store_no_stored_bf16: its rows are
        E4M3 codes, and the route's FP8 operand feed is
        unbuilt)."""
        ...

    def read_key_row(
        mut self, mut rt: GpuRuntime, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's full K row on the host (proof /
        debug read-back)."""
        ...

    def read_value_row(
        mut self, mut rt: GpuRuntime, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's full V row on the host."""
        ...

    def ring_raw_buffer(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """The layer's RAW ring buffer in slot order
        (capacity_positions x row_len floats), for the
        ring-direct attention route (cycle-2 fix G128):
        the kernel computes each visible row's slot as
        (first_visible + visible index) % capacity, so
        no gather copy is launched. F32 store only: its
        raw buffers ARE f32. The narrowing stores'
        buffers hold stored-dtype rows, so they refuse
        attn_ring_direct_unavailable by name. The
        returned handle is a copy; the store owns the
        buffer (never release)."""
        ...

    def widen_raw_bf16(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.bfloat16]:
        """Cycle-2 fix G064: the layer's raw BF16 ring
        buffer (K or V) for the fused-widen attention
        route. Only the BF16 store serves it; every
        other store refuses attn_widen_unavailable by
        name. The returned handle is a copy; the store
        owns the buffer."""
        ...

    def widen_raw_f16(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float16]:
        """Cycle-2 fix G064: the layer's raw F16 ring
        buffer for the fused-widen route; only the F16
        store serves it."""
        ...

    def widen_codes_fp8(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.uint8]:
        """Cycle-2 fix G064: the layer's raw FP8 code
        ring buffer for the fused-widen route; only the
        FP8 store serves it."""
        ...

    def widen_scales_fp8(
        self, layer: Int, want_value: Bool
    ) raises -> DeviceBuffer[DType.float32]:
        """Cycle-2 fix G064: the layer's FP8 per-head
        scale buffer paired with widen_codes_fp8; only
        the FP8 store serves it."""
        ...
