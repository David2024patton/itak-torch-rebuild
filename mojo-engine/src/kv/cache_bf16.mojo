# kv/cache_bf16.mojo - the BF16 cache storage route
# (Pathways Stage 1, Half A, 2026-12-02): route
# cache_bf16 at site kv.storage.
#
# The host half of the BF16 storage path. Storage is
# BF16 bit patterns (List[UInt16]) so the host store and
# the device store (gpu/device_kv_bf16) agree bit for
# bit; the values are written already rotated (K arrives
# rotated, per the design's Part 1.1), narrowed at write
# with round-to-nearest-even, and widened back to f32 at
# read. That widening IS the cast-on-read boundary for
# the host path: every read returns the same f32 rows
# the standing cache's reads return (of the narrowed
# values), so the CPU attention twin and every other
# consumer of the key / value / key_row / value_row seam
# runs unchanged over this cache.
#
# Norms, RoPE, softmax, SwiGLU, the residual stream, and
# logits stay f32 in this route, exactly as everywhere:
# only the STORAGE narrows. The route is held to Tier 1
# (token-identical against the reference golden) until
# its card window answers golden_bf16_token_identity;
# the host proofs here are codec fidelity, cache
# behavior parity with the f32 cache, and the halved
# size accounting through the paths module's one
# bytes-per-element definition.
#
# Refusals mirror kv/cache.mojo's family by name
# (kv_zero_dimension, kv_invalid_window,
# kv_size_overflow via checked arithmetic,
# kv_shape_mismatch, kv_out_of_order_position,
# kv_position_evicted, kv_position_not_written,
# kv_invalid_kv_head, kv_invalid_layer, and the
# kv_checkpoint_* family), so a refusal reads the same
# whichever store raised it.
#
# The prefix pool for this route (PrefixPoolBf16) lives in
# kv/prefix_bf16.mojo (split out, cycle-2 G115); this file
# re-exports it. The pool: it stores BF16 bit rows, records
# cache_dtype "bf16", and shares kv/prefix.mojo's salted
# identity machinery unchanged (same hashes, same
# isolation refusal, same stats shape). A pool serves
# only its own dtype: the dtype door is
# kv.prefix.check_prefix_cache_dtype, raising
# path_combo_prefix_dtype_mismatch.

from std.collections import Dict
from std.memory import bitcast

from config.paths import cache_bytes_per_element
from diag import log_debug
from kernels.dequant.dequant import bf16_to_f32
from kv.cache import (
    KV_APPEND_DIAG_EVERY,
    KV_APPEND_DIAG_SAMPLED,
    KvSizeAccounting,
    LayerKind,
    checked_mul,
    kv_size_accounting,
    resolve_kv_append_diag,
    KV_READ_SEAM_BORROW,
    KV_READ_SEAM_COPY,
    resolve_kv_global_growth,
    resolve_kv_read_seam,
)
from kv.prefix import (
    PREFIX_ROOT_PARENT,
    PrefixMatch,
    PrefixStats,
    check_prefix_cache_dtype,
    prefix_block_hash,
    prefix_content_hash,
)


from kv.prefix_bf16 import PrefixBlockBf16, PrefixPoolBf16
# ---------------------------------------------------------------------------
# The BF16 codec (host side; the device kernels narrow
# through this same codec since cycle-3 critic fix
# G021, and host/device agreement is a card-window
# proof, named in the stage filing)
# ---------------------------------------------------------------------------


def f32_bits(x: Float32) -> UInt32:
    """The bit pattern of an f32 (cycle-1 fix L62:
    stack scalar bitcast; the one-element-list form
    allocated a heap list per call)."""
    return bitcast[DType.uint32, 1](SIMD[DType.float32, 1](x))


def f32_to_bf16_bits(x: Float32) -> UInt16:
    """Narrow an f32 to its BF16 bit pattern with
    round-to-nearest-even on the dropped half: add
    0x7FFF plus the bit that will become the result's
    least significant bit, then take the high half.
    NaN inputs return a quiet NaN pattern (sign kept)
    rather than risk rounding a signaling NaN up into
    an infinity; infinities pass through unchanged."""
    var bits = f32_bits(x)
    var magnitude = bits & UInt32(0x7FFFFFFF)
    if magnitude > UInt32(0x7F800000):
        # NaN: canonical quiet NaN, sign preserved.
        return UInt16(
            UInt32(0x7FC0) | ((bits >> 16) & UInt32(0x8000))
        )
    var lsb = (bits >> 16) & UInt32(1)
    var rounded = bits + UInt32(0x7FFF) + lsb
    return UInt16(rounded >> 16)


def bf16_bits_to_f32(bits: UInt16) -> Float32:
    """Widen a BF16 bit pattern to f32: the tree's
    proven pure high-half copy (kernels.dequant)."""
    return bf16_to_f32(bits)


def narrow_row(row: List[Float32]) -> List[UInt16]:
    """Narrow one f32 row to BF16 bit patterns."""
    var out = List[UInt16](capacity=len(row))
    for i in range(len(row)):
        out.append(f32_to_bf16_bits(row[i]))
    return out^


def widen_row(row: List[UInt16]) -> List[Float32]:
    """Widen one row of BF16 bit patterns to f32 (the
    cast-on-read step at this cache's read seam)."""
    var out = List[Float32](capacity=len(row))
    for i in range(len(row)):
        out.append(bf16_bits_to_f32(row[i]))
    return out^


# ---------------------------------------------------------------------------
# One layer's storage (all validation lives in KvCacheBf16)
# ---------------------------------------------------------------------------


struct LayerCacheBf16(Copyable, Movable):
    var kind: LayerKind
    var keys: List[UInt16]
    var values: List[UInt16]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when the slot was never written.
    # Global layers leave this empty.
    var slot_position: List[Int]
    # Total positions appended; also the next expected position.
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        var keys: List[UInt16],
        var values: List[UInt16],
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
# Checkpoint (the verify-block guard, BF16 snapshots)
# ---------------------------------------------------------------------------


struct KvCheckpointBf16(Copyable, Movable):
    """One live checkpoint over a KvCacheBf16: the same
    record as kv.cache's KvCheckpoint, with BF16 bit
    snapshots. base is the appended count every layer
    shared when the checkpoint was taken; rows is the
    bound."""

    var base: Int
    var rows: Int
    var active: Bool
    # The cache's generation when this checkpoint was taken
    # (cycle-1 fix L1, the kv.cache rule): rewind and
    # release refuse a checkpoint whose generation is not
    # the cache's live one.
    var generation: Int
    var snap_layer: List[Int]
    var snap_slot: List[Int]
    var snap_position: List[Int]
    var snap_slot_position: List[Int]
    var snap_keys: List[UInt16]
    var snap_values: List[UInt16]

    def __init__(
        out self,
        base: Int,
        rows: Int,
        generation: Int,
        var snap_layer: List[Int],
        var snap_slot: List[Int],
        var snap_position: List[Int],
        var snap_slot_position: List[Int],
        var snap_keys: List[UInt16],
        var snap_values: List[UInt16],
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

    def snapshot_elements(self) -> Int:
        """BF16 elements held by the slot snapshots
        (keys + values)."""
        return len(self.snap_keys) + len(self.snap_values)

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes at this cache's element price:
        the paths module's definition at bf16. Checked
        arithmetic (cycle-3 fix G290), like every other
        size figure in the KV family."""
        return checked_mul(
            self.snapshot_elements(),
            cache_bytes_per_element("bf16"),
            "snapshot bytes",
        )


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


struct KvCacheBf16(Copyable, Movable):
    """A KV cache for one sequence storing BF16 bit
    patterns: KvCache's surface and refusal family, with
    narrowing at append and widening (cast-on-read) at
    every read."""

    var layers: List[LayerCacheBf16]
    var num_kv_heads: Int
    var head_dim: Int
    # One live checkpoint at a time (the KvCache rule).
    var checkpoint_active: Bool
    # Cycle-1 fix L1: bumped on every checkpoint take.
    var generation: Int
    # Cycle-2 fix G072: the append diag gate, resolved
    # once in new() (see kv.cache's resolve_kv_append_diag).
    var append_diag_mode: Int
    var append_diag_every: Int
    var append_diag_count: Int
    var read_seam: Int

    def __init__(
        out self,
        var layers: List[LayerCacheBf16],
        num_kv_heads: Int,
        head_dim: Int,
    ):
        self.layers = layers^
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.checkpoint_active = False
        self.generation = 0
        self.append_diag_mode = 0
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
    ) raises -> KvCacheBf16:
        """Build a BF16 cache from a layer pattern.
        Refuses by name exactly as KvCache.new:
        kv_zero_dimension, kv_invalid_window,
        kv_size_overflow. Emits the route's first-use
        line (route, bytes per position) through the
        diag seam at build."""
        if len(pattern) == 0:
            var _refusal_msg_35 = "kv_zero_dimension: layer pattern must not be empty"
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_35)
            raise Error(_refusal_msg_35)
        if num_kv_heads <= 0:
            var _refusal_msg_34 = (
                "kv_zero_dimension: num_kv_heads must be positive, got "
                + String(num_kv_heads)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_34)
            raise Error(_refusal_msg_34)
        if head_dim <= 0:
            var _refusal_msg_33 = (
                "kv_zero_dimension: head_dim must be positive, got "
                + String(head_dim)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_33)
            raise Error(_refusal_msg_33)
        var row = checked_mul(num_kv_heads, head_dim, "kv row length")
        var growth = resolve_kv_global_growth()
        var prealloc = growth == "prealloc_context"
        var reserve = 0
        if prealloc:
            if context_len <= 0:
                raise Error(
                    "kv_prealloc_context_unknown:"
                    " MOJO_ENGINE_KV_GLOBAL_GROWTH=prealloc_context"
                    " needs the context length at construction, got "
                    + String(context_len)
                )
            reserve = checked_mul(
                context_len, row, "global layer preallocation"
            )
            if budget_bytes > 0:
                var globals = 0
                for gi in range(len(pattern)):
                    if pattern[gi].is_global:
                        globals += 1
                var total = checked_mul(
                    checked_mul(reserve, globals, "preallocation total"),
                    4,
                    "preallocation bytes",
                )
                if total > budget_bytes:
                    raise Error(
                        "kv_prealloc_over_budget: reserving "
                        + String(total)
                        + " bytes for "
                        + String(globals)
                        + " global layers at context "
                        + String(context_len)
                        + " exceeds the configured budget "
                        + String(budget_bytes)
                    )
        var layers = List[LayerCacheBf16](capacity=len(pattern))
        for i in range(len(pattern)):
            var kind = pattern[i].copy()
            var keys = List[UInt16]()
            var values = List[UInt16]()
            var slot_position = List[Int]()
            if kind.is_global and prealloc:
                keys = List[UInt16](capacity=reserve)
                values = List[UInt16](capacity=reserve)
            if not kind.is_global:
                if kind.window <= 0:
                    var _refusal_msg_32 = (
                        "kv_invalid_window: sliding window must be"
                        " positive, got "
                        + String(kind.window)
                    )
                    _ = log_debug("kv.cache", "refusing: " + _refusal_msg_32)
                    raise Error(_refusal_msg_32)
                var slots = checked_mul(
                    kind.window, row, "windowed layer storage"
                )
                keys.resize(slots, UInt16(0))
                values.resize(slots, UInt16(0))
                slot_position.resize(kind.window, -1)
            layers.append(
                LayerCacheBf16(kind, keys^, values^, slot_position^)
            )
        var bytes_per_position = (
            row * cache_bytes_per_element("bf16") * 2
        )
        _ = log_debug(
            "kv.cache",
            "kv cache built route=cache_bf16 layers="
            + String(len(pattern))
            + " kv_heads="
            + String(num_kv_heads)
            + " head_dim="
            + String(head_dim)
            + " bytes_per_position="
            + String(bytes_per_position),
        )
        var cache = KvCacheBf16(layers^, num_kv_heads, head_dim)
        var diag = resolve_kv_append_diag()
        cache.append_diag_mode = diag[0]
        cache.append_diag_every = diag[1]
        cache.read_seam = resolve_kv_read_seam()
        return cache^

    # -- inventory ----------------------------------------------------

    def layer_count(self) -> Int:
        return len(self.layers)

    def row_len(self) -> Int:
        """Elements in one position's row: num_kv_heads * head_dim."""
        return self.num_kv_heads * self.head_dim

    def cache_dtype(self) -> String:
        """The cache route this store belongs to:
        "bf16" (the prefix pools check their recorded
        dtype against this answer)."""
        return "bf16"

    def _check_layer(self, layer: Int) raises:
        if layer < 0 or layer >= len(self.layers):
            var _refusal_msg_31 = (
                "kv_invalid_layer: layer "
                + String(layer)
                + " out of range, cache has "
                + String(len(self.layers))
                + " layers"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_31)
            raise Error(_refusal_msg_31)

    def layer_kind(self, layer: Int) raises -> LayerKind:
        self._check_layer(layer)
        return self.layers[layer].kind.copy()

    def stored_len(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].stored()

    def next_position(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].appended

    def first_visible_position(self, layer: Int) raises -> Int:
        self._check_layer(layer)
        return self.layers[layer].first_visible_position()

    def size_accounting(self, context_len: Int) raises -> KvSizeAccounting:
        """Both full-context size figures for this
        cache's pattern and geometry, priced at bf16
        through the paths module's definition: exactly
        half the f32 figures."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_size_accounting(
            pattern, self.num_kv_heads, self.head_dim, context_len, "bf16"
        )

    # -- append ---------------------------------------------------------

    def append(
        mut self,
        layer: Int,
        k_row: List[Float32],
        v_row: List[Float32],
        position: Int,
    ) raises:
        """Append one position's keys and values to a
        layer, narrowing the f32 rows to BF16 at write
        (round-to-nearest-even). The rows arrive already
        rotated. Refusals mirror KvCache.append:
        kv_shape_mismatch, kv_invalid_layer,
        kv_out_of_order_position."""
        var expected_len = self.row_len()
        if len(k_row) != expected_len:
            var _refusal_msg_30 = (
                "kv_shape_mismatch: k row has "
                + String(len(k_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_30)
            raise Error(_refusal_msg_30)
        if len(v_row) != expected_len:
            var _refusal_msg_29 = (
                "kv_shape_mismatch: v row has "
                + String(len(v_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_29)
            raise Error(_refusal_msg_29)
        self._check_layer(layer)
        if position != self.layers[layer].appended:
            var _refusal_msg_28 = (
                "kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_28)
            raise Error(_refusal_msg_28)
        var row = expected_len
        if self.layers[layer].kind.is_global:
            for i in range(row):
                self.layers[layer].keys.append(f32_to_bf16_bits(k_row[i]))
                self.layers[layer].values.append(
                    f32_to_bf16_bits(v_row[i])
                )
        else:
            var slot = position % self.layers[layer].kind.window
            var start = slot * row
            for i in range(row):
                self.layers[layer].keys[start + i] = f32_to_bf16_bits(
                    k_row[i]
                )
                self.layers[layer].values[start + i] = f32_to_bf16_bits(
                    v_row[i]
                )
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        # Cycle-2 fix G072: the diag line is gated by the
        # construction-time mode (off / sampled / every).
        self.append_diag_count += 1
        if self.append_diag_mode == KV_APPEND_DIAG_EVERY or (
            self.append_diag_mode == KV_APPEND_DIAG_SAMPLED
            and self.append_diag_count % self.append_diag_every == 0
        ):
            _ = log_debug(
                "kv.cache",
                "append route=cache_bf16 layer="
                + String(layer)
                + " position="
                + String(position)
                + " kind="
                + self.layers[layer].kind.describe()
                + " stored="
                + String(self.layers[layer].stored()),
            )

    # -- reads (cast-on-read: every read widens to f32) ----------------

    def _check_visible(self, layer: Int, position: Int, kv_head: Int) raises:
        self._check_layer(layer)
        if kv_head < 0 or kv_head >= self.num_kv_heads:
            var _refusal_msg_27 = (
                "kv_invalid_kv_head: kv head "
                + String(kv_head)
                + " out of range, layer has "
                + String(self.num_kv_heads)
                + " kv heads"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_27)
            raise Error(_refusal_msg_27)
        var first = self.layers[layer].first_visible_position()
        if position < first:
            var _refusal_msg_26 = (
                "kv_position_evicted: layer "
                + String(layer)
                + " position "
                + String(position)
                + " was evicted; first visible position is "
                + String(first)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_26)
            raise Error(_refusal_msg_26)
        if position >= self.layers[layer].appended:
            var _refusal_msg_25 = (
                "kv_position_not_written: layer "
                + String(layer)
                + " position "
                + String(position)
                + " has not been appended yet; next position is "
                + String(self.layers[layer].appended)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_25)
            raise Error(_refusal_msg_25)
        if not self.layers[layer].kind.is_global:
            var slot = position % self.layers[layer].kind.window
            if self.layers[layer].slot_position[slot] != position:
                var _refusal_msg_24 = (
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
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_24)
                raise Error(_refusal_msg_24)

    def _head_offset(self, layer: Int, position: Int, kv_head: Int) -> Int:
        var slot = self.layers[layer].slot_of(position)
        return (slot * self.num_kv_heads + kv_head) * self.head_dim

    def key(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Keys for one KV head at one absolute position,
        widened to f32 (cast-on-read). Same refusals as
        KvCache.key."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(bf16_bits_to_f32(self.layers[layer].keys[off + j]))
        return out^

    def value(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Values for one KV head at one absolute position,
        widened to f32 (cast-on-read). Same refusals as
        KvCache.value."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(bf16_bits_to_f32(self.layers[layer].values[off + j]))
        return out^

    def key_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full key row for one absolute position,
        widened to f32 (cast-on-read). Same visibility
        refusals as KvCache.key_row."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.key_row_bits_borrowed(layer, position)
            var bout = List[Float32](capacity=len(s))
            for i in range(len(s)):
                bout.append(bf16_bits_to_f32(s[i]))
            return bout^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(
                bf16_bits_to_f32(self.layers[layer].keys[start + i])
            )
        return out^

    def value_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full value row for one absolute position,
        widened to f32 (cast-on-read). Same visibility
        refusals as KvCache.value_row."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.value_row_bits_borrowed(layer, position)
            var bout = List[Float32](capacity=len(s))
            for i in range(len(s)):
                bout.append(bf16_bits_to_f32(s[i]))
            return bout^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(
                bf16_bits_to_f32(self.layers[layer].values[start + i])
            )
        return out^


    def key_row_bits_borrowed(
        self, layer: Int, position: Int
    ) raises -> Span[UInt16, origin_of(self.layers[0].keys)]:
        """The G204 borrow seam for stored key bits: a
        read-only span over the backing list's row, no
        copy. Same visibility refusals as key_row_bits.
        The span borrows the cache and is invalidated by
        a later append that grows the backing list."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var whole = Span(self.layers[layer].keys)
        return whole[start : start + self.row_len()]

    def value_row_bits_borrowed(
        self, layer: Int, position: Int
    ) raises -> Span[UInt16, origin_of(self.layers[0].values)]:
        """The G204 borrow seam for stored value bits:
        see key_row_bits_borrowed."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var whole = Span(self.layers[layer].values)
        return whole[start : start + self.row_len()]

    def key_row_bits(
        self, layer: Int, position: Int
    ) raises -> List[UInt16]:
        """The full key row as stored BF16 bit patterns
        (no widening): the prefix pool's read, so pooled
        rows are the stored bits exactly."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.key_row_bits_borrowed(layer, position)
            var bout = List[UInt16](capacity=len(s))
            for i in range(len(s)):
                bout.append(s[i])
            return bout^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[UInt16](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].keys[start + i])
        return out^

    def value_row_bits(
        self, layer: Int, position: Int
    ) raises -> List[UInt16]:
        """The full value row as stored BF16 bit
        patterns (no widening): the prefix pool's read."""
        if self.read_seam == KV_READ_SEAM_BORROW:
            var s = self.value_row_bits_borrowed(layer, position)
            var bout = List[UInt16](capacity=len(s))
            for i in range(len(s)):
                bout.append(s[i])
            return bout^
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[UInt16](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].values[start + i])
        return out^


    # -- prefix bulk row transfer (cycle-2 fix G245) ------------

    def _prefix_rows_into(
        self,
        layer: Int,
        position: Int,
        mut keys: List[UInt16],
        mut values: List[UInt16],
    ) raises:
        """Bulk store-side transfer for the twin prefix
        pool: append the position's whole K and V rows
        (stored bit patterns) to `keys` / `values` in
        single bulk copies from the backing lists, under
        key_row_bits' visibility refusals. The seam route
        stays available as the
        MOJO_ENGINE_PREFIX_ROW_MOVE=seam opt-out."""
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
        keys: List[UInt16],
        values: List[UInt16],
        offset: Int,
    ) raises:
        """Bulk materialize-side transfer for the twin
        prefix pool: write the stored-bits row at
        keys[offset:offset+row] (and the values twin)
        into the layer's backing lists at `position`, in
        single bulk copies, with append's layer/order
        checks and bookkeeping and no per-append diag
        event. Placing stored bits directly is exact:
        the seam route widens them to f32 and append
        narrows them back, and the narrowing of an
        already-stored pattern is the identity."""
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

    # -- checkpoint / rewind / release ---------------------------------

    def checkpoint(mut self, rows: Int) raises -> KvCheckpointBf16:
        """Snapshot the cache ahead of a speculative
        verify block of at most `rows` positions: the
        KvCache.checkpoint contract and refusal family,
        with BF16 snapshots."""
        if rows <= 0:
            var _refusal_msg_23 = (
                "kv_checkpoint_bad_bound: checkpoint bound must be"
                " positive, got "
                + String(rows)
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_23)
            raise Error(_refusal_msg_23)
        if self.checkpoint_active:
            var _refusal_msg_22 = (
                "kv_checkpoint_busy: a checkpoint is already live;"
                " rounds never nest checkpoints"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_22)
            raise Error(_refusal_msg_22)
        var base = self.layers[0].appended
        var row = self.row_len()
        var snap_layer = List[Int]()
        var snap_slot = List[Int]()
        var snap_position = List[Int]()
        var snap_slot_position = List[Int]()
        var snap_keys = List[UInt16]()
        var snap_values = List[UInt16]()
        for layer in range(len(self.layers)):
            if self.layers[layer].appended != base:
                var _refusal_msg_21 = (
                    "kv_checkpoint_layer_drift: layer "
                    + String(layer)
                    + " is at position "
                    + String(self.layers[layer].appended)
                    + ", layer 0 is at "
                    + String(base)
                    + "; one checkpoint cannot span drifted layers"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_21)
                raise Error(_refusal_msg_21)
            if self.layers[layer].kind.is_global:
                continue
            var window = self.layers[layer].kind.window
            if rows > window:
                var _refusal_msg_20 = (
                    "kv_checkpoint_bound_exceeds_window: bound "
                    + String(rows)
                    + " exceeds layer "
                    + String(layer)
                    + "'s window "
                    + String(window)
                    + "; the block could overwrite a slot twice and"
                    + " one snapshot per slot could not restore it"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_20)
                raise Error(_refusal_msg_20)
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
                    snap_values.append(
                        self.layers[layer].values[start + i]
                    )
        self.generation += 1
        var cp = KvCheckpointBf16(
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
            "checkpoint route=cache_bf16 base="
            + String(base)
            + " rows="
            + String(rows)
            + " snapshot_slots="
            + String(len(cp.snap_layer))
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
        return cp^

    def rewind_to(mut self, cp: KvCheckpointBf16, to: Int) raises:
        """Restore the cache to the committed position
        `to`, in [cp.base, cp.base + cp.rows]: the
        KvCache.rewind_to contract."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_19 = (
                "kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_19)
            raise Error(_refusal_msg_19)
        if cp.generation != self.generation:
            var _refusal_msg_18 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_18)
            raise Error(_refusal_msg_18)
        if to < cp.base or to > cp.base + cp.rows:
            var _refusal_msg_17 = (
                "kv_rewind_out_of_range: rewind target "
                + String(to)
                + " outside the checkpoint span ["
                + String(cp.base)
                + ", "
                + String(cp.base + cp.rows)
                + "]"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_17)
            raise Error(_refusal_msg_17)
        # Cycle-2 fix G065: the bound is per layer, checked
        # for EVERY layer before any resize or assignment:
        # a drifted layer (appended below layer 0's count)
        # must refuse here, not be raised past its written
        # rows by the mutation loop below.
        for layer in range(len(self.layers)):
            if to > self.layers[layer].appended:
                var _refusal_msg_15 = (
                    "kv_rewind_out_of_range: rewind target "
                    + String(to)
                    + " exceeds layer "
                    + String(layer)
                    + " appended count "
                    + String(self.layers[layer].appended)
                    + "; rewinding there would fabricate positions"
                    " that were never written"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_15)
                raise Error(_refusal_msg_15)
        var row = self.row_len()
        var from_pos = self.layers[0].appended
        for layer in range(len(self.layers)):
            if self.layers[layer].kind.is_global:
                self.layers[layer].keys.resize(to * row, UInt16(0))
                self.layers[layer].values.resize(to * row, UInt16(0))
            self.layers[layer].appended = to
        for s in range(len(cp.snap_layer)):
            if cp.snap_position[s] < to:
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
            "rewind route=cache_bf16 from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.base)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )

    def release_checkpoint(mut self, cp: KvCheckpointBf16) raises:
        """Drop a live checkpoint without rewinding."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_15 = (
                "kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_15)
            raise Error(_refusal_msg_15)
        if cp.generation != self.generation:
            var _refusal_msg_14 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_14)
            raise Error(_refusal_msg_14)
        self.checkpoint_active = False
        _ = log_debug(
            "kv.checkpoint",
            "release route=cache_bf16 base="
            + String(cp.base)
            + " rows="
            + String(cp.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
