# kv/cache_f16.mojo - the FP16 cache storage route
# (Pathways Stage 2, 2026-12-02): route cache_f16 at
# site kv.storage.
#
# The host half of the FP16 storage path: the same slot
# as cache_bf16, second format. Storage is FP16 bit
# patterns (List[UInt16]) so the host store and the
# device store (gpu/device_kv_f16) agree bit for bit;
# the values are written already rotated (K arrives
# rotated, per the design's Part 1.1), narrowed at write
# by the codec below, and widened back to f32 at read.
# That widening IS the cast-on-read boundary for the
# host path: every read returns the same f32 rows the
# standing cache's reads return (of the narrowed
# values), so the CPU attention twin and every other
# consumer of the key / value / key_row / value_row seam
# runs unchanged over this cache.
#
# FP16's shape differs from BF16's in the two ways the
# design names (Part 1.2): the range is NARROW (largest
# finite 65504, smallest normal 2^-14, subnormals down
# to 2^-24) where BF16 keeps f32's range, and the
# mantissa is FINER (10 stored bits against BF16's 7),
# which is the stage's open question: whether the finer
# steps buy measurable quality on Glimmer's cache at
# the same 2-byte price. The card window answers it;
# this module's job is a codec that is exact about the
# boundary:
#
# - In range: round-to-nearest-even, normals and
#   subnormals alike.
# - Overflow: SATURATES. A finite input whose rounded
#   magnitude would pass 65504, and any infinite input,
#   narrows to +-65504; the codec never stores an
#   infinity, so a stored row can never poison a
#   softmax with inf or inf-inf NaNs downstream. (The
#   device scatter kernels clamp to the same bound
#   before their hardware cast, so host and device
#   agree on overflow inputs too; that agreement is a
#   named card proof in the stage filing.)
# - NaN inputs narrow to a quiet NaN pattern, sign
#   kept.
#
# An FP16 cache does NOT unlock upstream attention:
# the upstream gate accepts BF16 or FP8, not FP16
# (design Part 1.2). This route is a memory and
# precision choice served by the engine's own kernels
# through cast-on-read, nothing more.
#
# Norms, RoPE, softmax, SwiGLU, the residual stream, and
# logits stay f32 in this route, exactly as everywhere:
# only the STORAGE narrows. The route is held to Tier 1
# (token-identical against the reference golden) until
# its card window answers the FP16 golden question;
# the host proofs here are codec fidelity against an
# independent reference, cache behavior parity with
# the f32 cache, and the halved size accounting
# through the paths module's one bytes-per-element
# definition (the same 1,826,619,392 B at context
# 131,072 as the BF16 route: the two 16-bit formats
# price identically and differ only in rounding).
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
# The prefix pool for this route (PrefixPoolF16) lives
# here with the cache: it stores FP16 bit rows, records
# cache_dtype "f16", and shares kv/prefix.mojo's salted
# identity machinery unchanged (same hashes, same
# isolation refusal, same stats shape). A pool serves
# only its own dtype: the dtype door is
# kv.prefix.check_prefix_cache_dtype, raising
# path_combo_prefix_dtype_mismatch.

from std.collections import Dict
from std.memory import bitcast

from config.paths import cache_bytes_per_element
from diag import log_debug
from kv.cache import (
    KvSizeAccounting,
    LayerKind,
    checked_mul,
    kv_size_accounting,
)
from kv.prefix import (
    PREFIX_ROOT_PARENT,
    PrefixMatch,
    PrefixStats,
    check_prefix_cache_dtype,
    prefix_block_hash,
    prefix_content_hash,
)


# ---------------------------------------------------------------------------
# The FP16 codec (host side; the device kernels clamp
# to the saturation bound, then convert with the
# hardware cast, and host/device agreement over the
# adversarial set - overflow rows included - is a
# card-window proof, named in the stage filing)
# ---------------------------------------------------------------------------


def f32_bits(x: Float32) -> UInt32:
    """The bit pattern of an f32 (cycle-1 fix L62:
    stack scalar bitcast; the one-element-list form
    allocated a heap list per call)."""
    return bitcast[DType.uint32, 1](SIMD[DType.float32, 1](x))


def f32_from_bits(bits: UInt32) -> Float32:
    """The f32 with the given bit pattern (f32_bits'
    inverse, the same bitcast)."""
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](bits))


comptime F16_MAX_FINITE_BITS = UInt16(0x7BFF)
"""The largest finite FP16 pattern (65504): the
saturation bound. The codec never produces the
infinity pattern 0x7C00."""


def f32_to_f16_bits(x: Float32) -> UInt16:
    """Narrow an f32 to its FP16 bit pattern. The
    contract, all of it deliberate (the module header
    carries the reasoning):

    - Finite in range: round-to-nearest-even over the
      FP16 representable set, normals and subnormals
      alike (subnormal outputs keep precision down to
      2^-24; below half of that, 2^-25, the result is
      a signed zero).
    - Overflow SATURATES: a finite input whose rounded
      magnitude would pass 65504, and any infinite
      input, narrows to +-65504 (F16_MAX_FINITE_BITS).
      No infinity is ever stored.
    - NaN inputs narrow to a quiet NaN pattern
      (0x7E00), sign kept.

    Proved bit for bit against an independent exact-
    arithmetic reference (tests/gen_f16_vectors.py,
    tests/fixtures/f16_vectors.bin), including the
    boundary values: 65504 exact, the 65520 rounding
    midpoint, subnormal ties at 2^-25 and at the
    subnormal/normal seam, and both infinities."""
    var bits = f32_bits(x)
    var sign = UInt16((bits >> 16) & UInt32(0x8000))
    var exp = Int((bits >> 23) & UInt32(0xFF))
    var mant = bits & UInt32(0x7FFFFF)
    if exp == 0xFF:
        if mant != 0:
            return sign | UInt16(0x7E00)
        return sign | F16_MAX_FINITE_BITS
    if exp == 0:
        # f32 subnormals (and zeros) are far below half
        # the smallest FP16 subnormal: signed zero.
        return sign
    var e = exp - 127
    var sig = mant | UInt32(0x800000)
    if e > 15:
        return sign | F16_MAX_FINITE_BITS
    if e >= -14:
        # Normal FP16: keep 11 significant bits, round
        # the dropped 13 to nearest, ties to even.
        var kept = sig >> 13
        var rem = sig & UInt32(0x1FFF)
        if rem > UInt32(0x1000) or (
            rem == UInt32(0x1000) and (kept & UInt32(1)) == 1
        ):
            kept += 1
        var fe = e + 15
        if kept == UInt32(0x800):
            kept = UInt32(0x400)
            fe += 1
        if fe >= 31:
            return sign | F16_MAX_FINITE_BITS
        return sign | UInt16(
            (UInt32(fe) << 10) | (kept - UInt32(0x400))
        )
    if e < -25:
        # Below half the smallest subnormal: zero.
        return sign
    # Subnormal FP16: the result counts units of
    # 2^-24; round the shifted significand to nearest,
    # ties to even. A round-up to 1024 lands on the
    # smallest normal's pattern, which is the same
    # integer: the encoding is continuous at the seam.
    var shift = UInt32(-e - 1)
    var kept = sig >> shift
    var rem = sig & ((UInt32(1) << shift) - 1)
    var half = UInt32(1) << (shift - 1)
    if rem > half or (rem == half and (kept & UInt32(1)) == 1):
        kept += 1
    return sign | UInt16(kept)


def f16_bits_to_f32(bits: UInt16) -> Float32:
    """Widen an FP16 bit pattern to f32: exact for
    every pattern (FP16 values are a subset of f32
    values). Subnormals normalize; the infinity
    pattern (which the codec never stores, but
    widening is total) widens to f32 infinity; NaN
    patterns widen to a quiet f32 NaN carrying the
    payload shifted up, sign kept."""
    var b = UInt32(bits)
    var sign = (b & UInt32(0x8000)) << 16
    var exp = Int((b >> 10) & UInt32(0x1F))
    var mant = b & UInt32(0x3FF)
    var out: UInt32
    if exp == 0x1F:
        if mant != 0:
            out = (
                sign
                | UInt32(0x7F800000)
                | UInt32(0x400000)
                | (mant << 13)
            )
        else:
            out = sign | UInt32(0x7F800000)
    elif exp == 0:
        if mant == 0:
            out = sign
        else:
            var k = 0
            var m = mant
            while (m >> 1) != 0:
                m >>= 1
                k += 1
            out = (
                sign
                | (UInt32(k - 24 + 127) << 23)
                | ((mant - (UInt32(1) << UInt32(k))) << UInt32(23 - k))
            )
    else:
        out = (
            sign
            | (UInt32(exp - 15 + 127) << 23)
            | (mant << 13)
        )
    return f32_from_bits(out)


def narrow_row(row: List[Float32]) -> List[UInt16]:
    """Narrow one f32 row to FP16 bit patterns."""
    var out = List[UInt16](capacity=len(row))
    for i in range(len(row)):
        out.append(f32_to_f16_bits(row[i]))
    return out^


def widen_row(row: List[UInt16]) -> List[Float32]:
    """Widen one row of FP16 bit patterns to f32 (the
    cast-on-read step at this cache's read seam)."""
    var out = List[Float32](capacity=len(row))
    for i in range(len(row)):
        out.append(f16_bits_to_f32(row[i]))
    return out^


# ---------------------------------------------------------------------------
# One layer's storage (all validation lives in KvCacheF16)
# ---------------------------------------------------------------------------


struct LayerCacheF16(Copyable, Movable):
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
# Checkpoint (the verify-block guard, FP16 snapshots)
# ---------------------------------------------------------------------------


struct KvCheckpointF16(Copyable, Movable):
    """One live checkpoint over a KvCacheF16: the same
    record as kv.cache's KvCheckpoint, with FP16 bit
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
        """FP16 elements held by the slot snapshots
        (keys + values)."""
        return len(self.snap_keys) + len(self.snap_values)

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes at this cache's element price:
        the paths module's definition at f16."""
        return self.snapshot_elements() * cache_bytes_per_element("f16")


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


struct KvCacheF16(Copyable, Movable):
    """A KV cache for one sequence storing FP16 bit
    patterns: KvCache's surface and refusal family, with
    narrowing at append and widening (cast-on-read) at
    every read."""

    var layers: List[LayerCacheF16]
    var num_kv_heads: Int
    var head_dim: Int
    # One live checkpoint at a time (the KvCache rule).
    var checkpoint_active: Bool
    # Cycle-1 fix L1: bumped on every checkpoint take.
    var generation: Int

    def __init__(
        out self,
        var layers: List[LayerCacheF16],
        num_kv_heads: Int,
        head_dim: Int,
    ):
        self.layers = layers^
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.checkpoint_active = False
        self.generation = 0

    @staticmethod
    def new(
        var pattern: List[LayerKind], num_kv_heads: Int, head_dim: Int
    ) raises -> KvCacheF16:
        """Build a FP16 cache from a layer pattern.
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
        var layers = List[LayerCacheF16](capacity=len(pattern))
        for i in range(len(pattern)):
            var kind = pattern[i].copy()
            var keys = List[UInt16]()
            var values = List[UInt16]()
            var slot_position = List[Int]()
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
                LayerCacheF16(kind, keys^, values^, slot_position^)
            )
        var bytes_per_position = (
            row * cache_bytes_per_element("f16") * 2
        )
        _ = log_debug(
            "kv.cache",
            "kv cache built route=cache_f16 layers="
            + String(len(pattern))
            + " kv_heads="
            + String(num_kv_heads)
            + " head_dim="
            + String(head_dim)
            + " bytes_per_position="
            + String(bytes_per_position),
        )
        return KvCacheF16(layers^, num_kv_heads, head_dim)

    # -- inventory ----------------------------------------------------

    def layer_count(self) -> Int:
        return len(self.layers)

    def row_len(self) -> Int:
        """Elements in one position's row: num_kv_heads * head_dim."""
        return self.num_kv_heads * self.head_dim

    def cache_dtype(self) -> String:
        """The cache route this store belongs to:
        "f16" (the prefix pools check their recorded
        dtype against this answer)."""
        return "f16"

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
        cache's pattern and geometry, priced at f16
        through the paths module's definition: exactly
        half the f32 figures, and identical to the
        bf16 route's figures (both 16-bit formats
        price at 2 bytes per element)."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_size_accounting(
            pattern, self.num_kv_heads, self.head_dim, context_len, "f16"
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
        layer, narrowing the f32 rows to FP16 at write
        (the codec: round-to-nearest-even in range,
        saturating at 65504). The rows arrive already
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
                self.layers[layer].keys.append(f32_to_f16_bits(k_row[i]))
                self.layers[layer].values.append(
                    f32_to_f16_bits(v_row[i])
                )
        else:
            var slot = position % self.layers[layer].kind.window
            var start = slot * row
            for i in range(row):
                self.layers[layer].keys[start + i] = f32_to_f16_bits(
                    k_row[i]
                )
                self.layers[layer].values[start + i] = f32_to_f16_bits(
                    v_row[i]
                )
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        _ = log_debug(
            "kv.cache",
            "append route=cache_f16 layer="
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
            out.append(f16_bits_to_f32(self.layers[layer].keys[off + j]))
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
            out.append(f16_bits_to_f32(self.layers[layer].values[off + j]))
        return out^

    def key_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full key row for one absolute position,
        widened to f32 (cast-on-read). Same visibility
        refusals as KvCache.key_row."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(
                f16_bits_to_f32(self.layers[layer].keys[start + i])
            )
        return out^

    def value_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full value row for one absolute position,
        widened to f32 (cast-on-read). Same visibility
        refusals as KvCache.value_row."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[Float32](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(
                f16_bits_to_f32(self.layers[layer].values[start + i])
            )
        return out^

    def key_row_bits(
        self, layer: Int, position: Int
    ) raises -> List[UInt16]:
        """The full key row as stored FP16 bit patterns
        (no widening): the prefix pool's read, so pooled
        rows are the stored bits exactly."""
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
        """The full value row as stored FP16 bit
        patterns (no widening): the prefix pool's read."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[UInt16](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].values[start + i])
        return out^

    # -- checkpoint / rewind / release ---------------------------------

    def checkpoint(mut self, rows: Int) raises -> KvCheckpointF16:
        """Snapshot the cache ahead of a speculative
        verify block of at most `rows` positions: the
        KvCache.checkpoint contract and refusal family,
        with FP16 snapshots."""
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
        var cp = KvCheckpointF16(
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
            "checkpoint route=cache_f16 base="
            + String(base)
            + " rows="
            + String(rows)
            + " snapshot_slots="
            + String(len(cp.snap_layer))
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
        return cp^

    def rewind_to(mut self, cp: KvCheckpointF16, to: Int) raises:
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
        if to > self.layers[0].appended:
            var _refusal_msg_16 = (
                "kv_rewind_out_of_range: rewind target "
                + String(to)
                + " exceeds the layers' appended count "
                + String(self.layers[0].appended)
                + "; rewinding there would fabricate positions"
                " that were never written"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_16)
            raise Error(_refusal_msg_16)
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
            "rewind route=cache_f16 from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.base)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )

    def release_checkpoint(mut self, cp: KvCheckpointF16) raises:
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
            "release route=cache_f16 base="
            + String(cp.base)
            + " rows="
            + String(cp.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )


# ---------------------------------------------------------------------------
# The FP16 prefix pool (PrefixPool's contract, FP16 rows)
# ---------------------------------------------------------------------------


struct PrefixBlockF16(Copyable, Movable):
    """One pooled block under the FP16 route: identity,
    tokens, and the per-layer K/V rows as stored FP16
    bit patterns, flat as [layer][position in
    block][row]. refcount / last_touch carry
    kv.prefix's PrefixBlock semantics."""

    var hash: UInt64
    var content_hash: UInt64
    var salt: String
    var tokens: List[Int]
    var keys: List[UInt16]
    var values: List[UInt16]
    var refcount: Int
    var last_touch: Int

    def __init__(
        out self,
        hash: UInt64,
        content_hash: UInt64,
        salt: String,
        var tokens: List[Int],
        var keys: List[UInt16],
        var values: List[UInt16],
        last_touch: Int,
    ):
        self.hash = hash
        self.content_hash = content_hash
        self.salt = salt
        self.tokens = tokens^
        self.keys = keys^
        self.values = values^
        self.refcount = 1
        self.last_touch = last_touch


struct PrefixPoolF16(Copyable, Movable):
    """A pool of prefix blocks for one FP16 KV geometry,
    built over KvCacheF16: kv.prefix's PrefixPool
    contract (salted chained identity, cross-salt
    isolation refusal, copy-on-write stats, config-capped
    LRU eviction, the prefix_* refusal family) with rows
    stored as FP16 bit patterns.

    The pool records its dtype: cache_dtype is "f16",
    and store / materialize check it against the
    cache's own answer through
    kv.prefix.check_prefix_cache_dtype, so this pool can
    never serve an f32 cache (or the reverse) without
    the path_combo_prefix_dtype_mismatch refusal.
    """

    var num_layers: Int
    var row_len: Int
    var block_tokens: Int
    var max_blocks: Int
    var cache_dtype: String
    var blocks: List[PrefixBlockF16]
    var index: Dict[UInt64, Int]
    var clock: Int
    var stats: PrefixStats

    def __init__(
        out self,
        num_layers: Int,
        row_len: Int,
        block_tokens: Int,
        max_blocks: Int,
        var blocks: List[PrefixBlockF16],
        var index: Dict[UInt64, Int],
    ):
        self.num_layers = num_layers
        self.row_len = row_len
        self.block_tokens = block_tokens
        self.max_blocks = max_blocks
        self.cache_dtype = "f16"
        self.blocks = blocks^
        self.index = index^
        self.clock = 0
        self.stats = PrefixStats()

    @staticmethod
    def new(
        num_layers: Int, row_len: Int, block_tokens: Int, max_blocks: Int
    ) raises -> PrefixPoolF16:
        """Build an empty FP16 pool. Every dimension
        must be positive; a zero anywhere refuses as
        prefix_zero_dimension (the PrefixPool rule)."""
        if num_layers <= 0:
            var _refusal_msg_13 = (
                "prefix_zero_dimension: num_layers must be positive, got "
                + String(num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if row_len <= 0:
            var _refusal_msg_12 = (
                "prefix_zero_dimension: row_len must be positive, got "
                + String(row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if block_tokens <= 0:
            var _refusal_msg_11 = (
                "prefix_zero_dimension: block_tokens must be positive, got "
                + String(block_tokens)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_11)
            raise Error(_refusal_msg_11)
        if max_blocks <= 0:
            var _refusal_msg_10 = (
                "prefix_zero_dimension: max_blocks must be positive, got "
                + String(max_blocks)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        var pool = PrefixPoolF16(
            num_layers,
            row_len,
            block_tokens,
            max_blocks,
            List[PrefixBlockF16](),
            Dict[UInt64, Int](),
        )
        _ = log_debug(
            "kv.prefix",
            "prefix pool built route=cache_f16 layers="
            + String(num_layers)
            + " row_len="
            + String(row_len)
            + " block_tokens="
            + String(block_tokens)
            + " max_blocks="
            + String(max_blocks),
        )
        return pool^

    # -- inventory ----------------------------------------------------

    def block_count(self) -> Int:
        return len(self.blocks)

    def get_stats(self) -> PrefixStats:
        return self.stats.copy()

    def _tick(mut self) -> Int:
        self.clock += 1
        return self.clock

    def _find(self, hash: UInt64) -> Int:
        return self.index.get(hash, -1)

    def _check_geometry(self, cache: KvCacheF16) raises:
        if cache.layer_count() != self.num_layers:
            var _refusal_msg_9 = (
                "prefix_shape_mismatch: cache has "
                + String(cache.layer_count())
                + " layers, pool serves "
                + String(self.num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)
        if cache.row_len() != self.row_len:
            var _refusal_msg_8 = (
                "prefix_shape_mismatch: cache row_len is "
                + String(cache.row_len())
                + ", pool serves "
                + String(self.row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_8)
            raise Error(_refusal_msg_8)

    def _verify_block_tokens(
        self, idx: Int, tokens: List[Int], start: Int, salt: String
    ) raises:
        var block = self.blocks[idx].copy()
        if block.salt != salt:
            var _refusal_msg_7 = (
                "prefix_hash_collision: block salt disagrees with"
                " the lookup salt under one hash; refusing to serve"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_7)
            raise Error(_refusal_msg_7)
        for i in range(self.block_tokens):
            if block.tokens[i] != tokens[start + i]:
                var _refusal_msg_6 = (
                    "prefix_hash_collision: block tokens disagree"
                    " with the lookup tokens under one hash;"
                    " refusing to serve"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_6)
                raise Error(_refusal_msg_6)

    # -- match / release ----------------------------------------------

    def match(
        mut self, tokens: List[Int], salt: String
    ) raises -> PrefixMatch:
        """Pin the longest pooled prefix of `tokens`
        under `salt`, whole blocks only: PrefixPool's
        match, including the cross-salt isolation
        refusal (counted and emitted, never served)."""
        self.stats.lookups += 1
        var hashes = List[UInt64]()
        var parent = PREFIX_ROOT_PARENT
        var content_parent = PREFIX_ROOT_PARENT
        var matched = 0
        var full_blocks = len(tokens) // self.block_tokens
        for b in range(full_blocks):
            var start = b * self.block_tokens
            var hash = prefix_block_hash(
                parent, salt, tokens, start, self.block_tokens
            )
            var idx = self._find(hash)
            if idx < 0:
                var content = prefix_content_hash(
                    content_parent, tokens, start, self.block_tokens
                )
                for j in range(len(self.blocks)):
                    if (
                        self.blocks[j].content_hash == content
                        and self.blocks[j].salt != salt
                    ):
                        self.stats.isolation_refusals += 1
                        _ = log_debug(
                            "kv.prefix",
                            "prefix_isolation_refused route=cache_f16"
                            " block="
                            + String(b)
                            + " held_salt_len="
                            + String(self.blocks[j].salt.byte_length())
                            + " lookup_salt_len="
                            + String(salt.byte_length()),
                        )
                        break
                break
            self._verify_block_tokens(idx, tokens, start, salt)
            self.blocks[idx].refcount += 1
            self.blocks[idx].last_touch = self._tick()
            hashes.append(hash)
            parent = hash
            content_parent = prefix_content_hash(
                content_parent, tokens, start, self.block_tokens
            )
            matched += self.block_tokens
        if matched > 0:
            self.stats.hits += 1
            _ = log_debug(
                "kv.prefix",
                "prefix hit route=cache_f16 tokens="
                + String(matched)
                + " blocks="
                + String(len(hashes))
                + " salt_len="
                + String(salt.byte_length()),
            )
        else:
            self.stats.misses += 1
            _ = log_debug(
                "kv.prefix",
                "prefix miss route=cache_f16 tokens=0 salt_len="
                + String(salt.byte_length()),
            )
        return PrefixMatch(matched, hashes^, matched > 0)

    def release(mut self, mut found: PrefixMatch) raises:
        """Unpin a live match's blocks (PrefixPool's
        release; a dead match refuses as
        prefix_match_not_live)."""
        if not found.live:
            var _refusal_msg_5 = (
                "prefix_match_not_live: release against a match"
                " that is not live"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_5)
            raise Error(_refusal_msg_5)
        for i in range(len(found.hashes)):
            var idx = self._find(found.hashes[i])
            if idx >= 0 and self.blocks[idx].refcount > 1:
                self.blocks[idx].refcount -= 1
        found.live = False
        _ = log_debug(
            "kv.prefix",
            "prefix release route=cache_f16 tokens="
            + String(found.matched_tokens),
        )

    # -- store ----------------------------------------------------------

    def _evict_one(mut self) -> Bool:
        """Evict the least recently touched block the
        pool alone holds (PrefixPool's rule)."""
        var victim = -1
        var victim_touch = 0
        for i in range(len(self.blocks)):
            if self.blocks[i].refcount > 1:
                continue
            if victim < 0 or self.blocks[i].last_touch < victim_touch:
                victim = i
                victim_touch = self.blocks[i].last_touch
        if victim < 0:
            return False
        var evicted_hash = self.blocks[victim].hash
        var last = self.blocks.pop()
        if victim < len(self.blocks):
            self.blocks[victim] = last^
            self.index[self.blocks[victim].hash] = victim
        self.index[evicted_hash] = -1
        self.stats.blocks_evicted += 1
        _ = log_debug(
            "kv.prefix",
            "prefix evict route=cache_f16 blocks="
            + String(len(self.blocks)),
        )
        return True

    def store(
        mut self, cache: KvCacheF16, tokens: List[Int], salt: String
    ) raises -> Int:
        """Pool every full block of the prefix `cache`
        holds, reading the STORED FP16 bit rows (never
        widened and re-narrowed: pooled rows are the
        cache's bits exactly). PrefixPool.store's
        contract and refusals."""
        check_prefix_cache_dtype(self.cache_dtype, cache.cache_dtype())
        self._check_geometry(cache)
        var appended = cache.next_position(0)
        for layer in range(self.num_layers):
            if cache.next_position(layer) != appended:
                var _refusal_msg_4 = (
                    "prefix_layer_drift: layer "
                    + String(layer)
                    + " is at position "
                    + String(cache.next_position(layer))
                    + ", layer 0 is at "
                    + String(appended)
                    + "; one prefix cannot span drifted layers"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_4)
                raise Error(_refusal_msg_4)
        if len(tokens) != appended:
            var _refusal_msg_3 = (
                "prefix_shape_mismatch: token list has "
                + String(len(tokens))
                + " tokens, cache holds "
                + String(appended)
                + " appended positions"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_3)
            raise Error(_refusal_msg_3)
        var added = 0
        var parent = PREFIX_ROOT_PARENT
        var content_parent = PREFIX_ROOT_PARENT
        var full_blocks = appended // self.block_tokens
        for b in range(full_blocks):
            var start = b * self.block_tokens
            var hash = prefix_block_hash(
                parent, salt, tokens, start, self.block_tokens
            )
            var content = prefix_content_hash(
                content_parent, tokens, start, self.block_tokens
            )
            var existing = self._find(hash)
            if existing >= 0:
                self._verify_block_tokens(existing, tokens, start, salt)
                self.blocks[existing].last_touch = self._tick()
                self.stats.blocks_shared += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix share route=cache_f16 block=" + String(b),
                )
            else:
                while len(self.blocks) >= self.max_blocks:
                    if not self._evict_one():
                        var _refusal_msg_2 = (
                            "prefix_pool_full: pool holds "
                            + String(len(self.blocks))
                            + " blocks (cap "
                            + String(self.max_blocks)
                            + ") and every block is pinned by a"
                            " live match; refusing to evict live"
                            " state or grow past the cap"
                        )
                        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_2)
                        raise Error(_refusal_msg_2)
                var block_token_list = List[Int](capacity=self.block_tokens)
                for i in range(self.block_tokens):
                    block_token_list.append(tokens[start + i])
                var keys = List[UInt16](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                var values = List[UInt16](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                for layer in range(self.num_layers):
                    for p in range(self.block_tokens):
                        var k_row = cache.key_row_bits(layer, start + p)
                        var v_row = cache.value_row_bits(layer, start + p)
                        for i in range(self.row_len):
                            keys.append(k_row[i])
                            values.append(v_row[i])
                var block = PrefixBlockF16(
                    hash,
                    content,
                    salt,
                    block_token_list^,
                    keys^,
                    values^,
                    self._tick(),
                )
                self.index[hash] = len(self.blocks)
                self.blocks.append(block^)
                self.stats.blocks_stored += 1
                added += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix store route=cache_f16 block="
                    + String(b)
                    + " pool_blocks="
                    + String(len(self.blocks)),
                )
            parent = hash
            content_parent = content
        return added

    # -- materialize ----------------------------------------------------

    def materialize(
        mut self, mut cache: KvCacheF16, tokens: List[Int], salt: String
    ) raises -> Int:
        """Copy the longest pooled prefix of `tokens`
        under `salt` into a FRESH FP16 cache, through
        the cache's append seam (pooled bits widen to
        f32 and append re-narrows them, which is exact
        for every pattern this codec can store: all
        finite patterns including subnormals, and the
        canonical NaN patterns 0x7E00 / 0xFE00. It is
        NOT the identity for other NaN payloads or the
        FP16 infinity pattern, which the codec never
        stores). PrefixPool.materialize's
        contract and refusals; the dtype door is
        checked first."""
        check_prefix_cache_dtype(self.cache_dtype, cache.cache_dtype())
        self._check_geometry(cache)
        for layer in range(self.num_layers):
            if cache.next_position(layer) != 0:
                var _refusal_msg_1 = (
                    "prefix_target_not_empty: layer "
                    + String(layer)
                    + " already holds "
                    + String(cache.next_position(layer))
                    + " positions; a prefix materializes into a"
                    " fresh cache only"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_1)
                raise Error(_refusal_msg_1)
        var found = self.match(tokens, salt)
        if found.matched_tokens == 0:
            return 0
        for b in range(len(found.hashes)):
            var idx = self._find(found.hashes[b])
            if self.blocks[idx].refcount > 2:
                self.stats.cow_copies += 1
            var base = b * self.block_tokens
            for p in range(self.block_tokens):
                var pos = base + p
                for layer in range(self.num_layers):
                    var off = (layer * self.block_tokens + p) * self.row_len
                    var k_row = List[Float32](capacity=self.row_len)
                    var v_row = List[Float32](capacity=self.row_len)
                    for i in range(self.row_len):
                        k_row.append(
                            f16_bits_to_f32(self.blocks[idx].keys[off + i])
                        )
                        v_row.append(
                            f16_bits_to_f32(
                                self.blocks[idx].values[off + i]
                            )
                        )
                    cache.append(layer, k_row, v_row, pos)
                self.stats.positions_copied += 1
        _ = log_debug(
            "kv.prefix",
            "prefix materialize route=cache_f16 tokens="
            + String(found.matched_tokens)
            + " blocks="
            + String(len(found.hashes)),
        )
        var filled = found.matched_tokens
        self.release(found)
        return filled
