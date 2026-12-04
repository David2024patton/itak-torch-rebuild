# kv/cache_fp8.mojo - the FP8 cache storage route
# (Pathways Stage 3, 2026-12-02): route cache_fp8 at
# site kv.storage.
#
# The host half of the FP8 storage path. Storage is
# OCP E4M3 code bytes (List[UInt8]) plus F32 scale side
# data: one scale per (position, K-or-V, KV head), a
# block being exactly one head vector (head_dim
# elements). The layout decision, its probe numbers,
# and its reasoning are filed in bench/mojo-engine-
# paths-fp8-2026-12-02.md BEFORE this module landed,
# per the design's open question fp8_scale_layout:
# per-head blocks, scales in side buffers, never
# interleaved into the code stream.
#
# There is no FP8 math here or anywhere on gfx1100:
# this route is storage only. Values narrow at append
# (scale = the block's finite max magnitude / 448,
# round-to-nearest-even onto the E4M3 grid) and widen
# at read (grid value x scale). That widening IS the
# cast-on-read boundary: every read returns F32 rows
# through the same key / value / key_row / value_row
# seam the standing cache exposes, so the CPU attention
# twin and every other consumer runs unchanged. The
# codec is pure integer bit arithmetic, on the host
# here and in gpu/device_kv_fp8's kernels there: one
# algorithm, not two casts to reconcile.
#
# Tier 2 (design Part 4.1): token identity against the
# F32 reference is NOT promised for this route. Its
# correctness contract is its own frozen golden record
# (tests/golden/cache_fp8_record.txt), the published
# round-trip error distribution (the stage filing), and
# the frozen drift bound the card stage measures. The
# route earns the fp8_economy preset name only from
# card evidence David accepts; nothing here seeds it.
#
# Scale accounting: the element byte is the paths
# module's definition (1 B at fp8); the scale side data
# is priced HERE, by this stage (the paths module's
# standing note): kv_fp8_scale_bytes counts F32 scales
# over the same capped position count kv_size_accounting
# uses, and kv_fp8_total_bytes is the honest reservation
# (elements + scales). At Glimmer geometry (context
# 131,072): elements 913,309,696 B + scales 28,540,928 B
# = 941,850,624 B; 512 B elements + 16 B scales = 528 B
# per position per layer.
#
# Non-finite rules (the codec never manufactures a NaN
# from finite data, and never traps on hostile data):
# a NaN element takes the E4M3 NaN code (S.1111.111,
# sign kept) under any scale and widens back to a quiet
# NaN; an infinite element saturates to the max code;
# the block max runs over FINITE magnitudes only, so
# one Inf cannot poison its block's scale; an all-zero
# (or all-non-finite) block stores scale 0 with zero
# codes; a block whose finite max is so small that
# max/448 underflows F32 stores scale = max instead, so
# its values still round-trip proportionally.
#
# Refusals mirror kv/cache.mojo's family by name (the
# kv_* set and the kv_checkpoint_* set), so a refusal
# reads the same whichever store raised it.
#
# The prefix pool for this route (PrefixPoolFp8) lives
# here with the cache: it stores codes AND scales,
# records cache_dtype "fp8", and shares kv/prefix.mojo's
# salted identity machinery unchanged. One difference
# from the BF16 pool, by necessity: materialize writes
# pooled rows through the cache's append_stored seam
# (codes and scales placed exactly), NOT through append.
# Widening then re-narrowing a BF16 value is the identity,
# so the BF16 pool could ride append; for a scale-derived
# format, re-narrowing recomputes the scale from widened
# values and is not provably the identity, so pooled FP8
# rows move as stored.

from std.collections import Dict
from std.memory import stack_allocation

from max.gpu.memory import AddressSpace

from config.paths import cache_bytes_per_element
from diag import log_debug
from kv.cache import (
    KvSizeAccounting,
    LayerKind,
    checked_add,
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

comptime FP8_E4M3_MAX: Float32 = 448.0
comptime FP8_NAN_CODE = UInt8(0x7F)
comptime FP8_MAX_CODE = UInt8(0x7E)


# ---------------------------------------------------------------------------
# Bit helpers (a one-element stack cell, bitcast through
# its pointer: the form that compiles identically on
# host and in a device kernel, so gpu/device_kv_fp8's
# kernels call the codec below unchanged - one
# algorithm, not two casts to reconcile; probed for
# gfx1100 before this module landed)
# ---------------------------------------------------------------------------


def _f32_bits(x: Float32) -> UInt32:
    var cell = stack_allocation[
        1, Float32, address_space=AddressSpace.LOCAL
    ]()
    cell[unsafe_offset=0] = x
    return cell.unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _f32_from_bits(bits: UInt32) -> Float32:
    var cell = stack_allocation[
        1, UInt32, address_space=AddressSpace.LOCAL
    ]()
    cell[unsafe_offset=0] = bits
    return cell.unsafe_bitcast[Float32]()[unsafe_offset=0]


def _is_nan(x: Float32) -> Bool:
    var mag = _f32_bits(x) & UInt32(0x7FFFFFFF)
    return mag > UInt32(0x7F800000)


def _is_inf(x: Float32) -> Bool:
    var mag = _f32_bits(x) & UInt32(0x7FFFFFFF)
    return mag == UInt32(0x7F800000)


# ---------------------------------------------------------------------------
# The E4M3 codec (pure integer bit arithmetic; the device
# kernels in gpu/device_kv_fp8 call these same functions,
# so host/device agreement is one algorithm)
# ---------------------------------------------------------------------------


def fp8_encode_ratio(y: Float32) -> UInt8:
    """Encode a scaled value y = x / scale onto the OCP
    E4M3 grid with round-to-nearest-even, saturating at
    the max code (448). NaN maps to the NaN code with
    its sign kept; infinities saturate. The result's
    high bit is y's sign; the low 7 bits are the grid
    code (exponent field 15 with mantissa 7 is reserved
    for NaN and is never produced from a finite y)."""
    var bits = _f32_bits(y)
    var sign = (bits >> 31) & UInt32(1)
    var sign_code = UInt8(sign << 7)
    var mag = bits & UInt32(0x7FFFFFFF)
    if mag > UInt32(0x7F800000):
        return FP8_NAN_CODE | sign_code
    if mag == UInt32(0x7F800000):
        return FP8_MAX_CODE | sign_code
    if mag == 0:
        return sign_code
    var exp_field = Int((mag >> 23) & UInt32(0xFF))
    var mant = mag & UInt32(0x7FFFFF)
    if exp_field == 0:
        # F32 subnormal: far below the grid's smallest
        # subnormal step relative to any scale that
        # produced it as a ratio; rounds to zero.
        return sign_code
    var e = exp_field - 127
    if e >= -6:
        # Normal E4M3 range: value (1 + m/8) x 2^(e4-7).
        var e4 = e + 7
        var m3 = Int(mant >> 20)
        var rem = mant & UInt32(0xFFFFF)
        if rem > UInt32(0x80000) or (
            rem == UInt32(0x80000) and (m3 & 1) == 1
        ):
            m3 += 1
            if m3 == 8:
                m3 = 0
                e4 += 1
        if e4 > 15 or (e4 == 15 and m3 > 6):
            return FP8_MAX_CODE | sign_code
        return UInt8((sign << 7) | UInt32(e4 << 3) | UInt32(m3))
    # Subnormal E4M3 range: value m x 2^-9, m in 0..8
    # (8 is the min normal, code 0x08). The significand
    # in units of 2^-9 is S x 2^(e-14); round to nearest
    # even on the shifted-out bits.
    var shift = 14 - e
    if shift >= 25:
        return sign_code
    var s = UInt32(0x800000) | mant
    var units = s >> UInt32(shift)
    var rem_mask = (UInt32(1) << UInt32(shift)) - UInt32(1)
    var rem = s & rem_mask
    var half = UInt32(1) << UInt32(shift - 1)
    if rem > half or (rem == half and (units & UInt32(1)) == 1):
        units += 1
    if units >= 8:
        return UInt8((sign << 7) | UInt32(0x08))
    return UInt8((sign << 7) | units)


def fp8_decode_grid(code: UInt8) -> Float32:
    """The E4M3 grid value a code stands for (WITHOUT
    its block scale): exact in F32 for every code. The
    NaN code decodes to a quiet NaN with its sign kept;
    code 0 decodes to a signed zero."""
    var sign = UInt32((code >> 7) & UInt8(1))
    var e = Int((code >> 3) & UInt8(0xF))
    var m = Int(code & UInt8(7))
    if e == 15 and m == 7:
        return _f32_from_bits((sign << 31) | UInt32(0x7FC00000))
    if e == 0:
        if m == 0:
            return _f32_from_bits(sign << 31)
        # Subnormal: value m x 2^-9, normalized as
        # (1 + frac) x 2^(-9+h), h the highest bit of m.
        var h = 0
        if m >= 4:
            h = 2
        elif m >= 2:
            h = 1
        var exp_field = UInt32(-9 + h + 127)
        var mant_field = UInt32(m - (1 << h)) << UInt32(23 - h)
        return _f32_from_bits(
            (sign << 31) | (exp_field << 23) | mant_field
        )
    var exp_field = UInt32(e + 120)
    var mant_field = UInt32(m) << UInt32(20)
    return _f32_from_bits((sign << 31) | (exp_field << 23) | mant_field)


def fp8_block_scale(max_abs: Float32) -> Float32:
    """The stored scale for one block whose largest
    FINITE magnitude is max_abs: max_abs / 448, so the
    block's largest element lands on the grid's max.
    max_abs == 0 (an all-zero or all-non-finite block)
    stores scale 0. If max_abs / 448 underflows F32
    (a block of subnormal-scale tinies), the scale is
    max_abs itself, so the block still round-trips
    proportionally instead of flushing to zero."""
    if max_abs == 0:
        return Float32(0)
    var scale = max_abs / FP8_E4M3_MAX
    if scale == 0:
        return max_abs
    return scale


def fp8_block_max_abs(row: List[Float32], start: Int, len_: Int) -> Float32:
    """The largest finite magnitude in row[start:start+len_]:
    NaN and infinite elements do not set the scale (a
    NaN takes its code under any scale; an infinity
    saturates), so one non-finite element cannot poison
    its block."""
    var max_abs = Float32(0)
    for i in range(len_):
        var x = row[start + i]
        if _is_nan(x) or _is_inf(x):
            continue
        var a = x if x >= 0 else -x
        if a > max_abs:
            max_abs = a
    return max_abs


def f32_to_fp8_code(x: Float32, scale: Float32) -> UInt8:
    """Narrow one F32 to its E4M3 code under its block's
    scale. NaN takes the NaN code under any scale
    (including a stored scale of 0); with scale 0 a
    finite nonzero x saturates (defensive: unreachable
    when the scale came from fp8_block_scale over a
    block containing x, where scale 0 means every
    finite element was 0)."""
    if _is_nan(x):
        var sign = (_f32_bits(x) >> 31) & UInt32(1)
        return FP8_NAN_CODE | UInt8(sign << 7)
    if scale == 0:
        if x == 0:
            var sign0 = (_f32_bits(x) >> 31) & UInt32(1)
            return UInt8(sign0 << 7)
        var sign1 = (_f32_bits(x) >> 31) & UInt32(1)
        return FP8_MAX_CODE | UInt8(sign1 << 7)
    return fp8_encode_ratio(x / scale)


def fp8_code_to_f32(code: UInt8, scale: Float32) -> Float32:
    """Widen one code to F32 under its block's scale
    (the cast-on-read step): grid value x scale. The
    NaN code widens to a quiet NaN under any scale,
    including 0."""
    if code == FP8_NAN_CODE or code == (FP8_NAN_CODE | UInt8(0x80)):
        return fp8_decode_grid(code)
    return fp8_decode_grid(code) * scale


def narrow_row_fp8(
    row: List[Float32], head_dim: Int
) -> Tuple[List[UInt8], List[Float32]]:
    """Narrow one F32 row to (codes, scales): one scale
    per head block of head_dim elements (the filed
    per-head layout). The caller validates the row
    length is a whole number of blocks."""
    var blocks = len(row) // head_dim
    var codes = List[UInt8](capacity=len(row))
    var scales = List[Float32](capacity=blocks)
    for b in range(blocks):
        var start = b * head_dim
        var scale = fp8_block_scale(fp8_block_max_abs(row, start, head_dim))
        scales.append(scale)
        for i in range(head_dim):
            codes.append(f32_to_fp8_code(row[start + i], scale))
    return (codes^, scales^)


def widen_row_fp8(
    codes: List[UInt8], scales: List[Float32], head_dim: Int
) -> List[Float32]:
    """Widen one row of codes under its per-head scales
    to F32 (cast-on-read at the row seam)."""
    var out = List[Float32](capacity=len(codes))
    var blocks = len(codes) // head_dim
    for b in range(blocks):
        var start = b * head_dim
        var scale = scales[b]
        for i in range(head_dim):
            out.append(fp8_code_to_f32(codes[start + i], scale))
    return out^


# ---------------------------------------------------------------------------
# Scale accounting (this stage prices the side data, per
# the paths module's standing note)
# ---------------------------------------------------------------------------


def fp8_scales_per_row(num_kv_heads: Int) -> Int:
    """Scales stored per K (or V) row: one per KV head
    (the per-head layout)."""
    return num_kv_heads


def fp8_scale_bytes_per_position(num_kv_heads: Int) raises -> Int:
    """Scale bytes for one position in one layer, K and
    V together: heads x 4 B x 2 = 16 B at Glimmer's two
    KV heads. Cycle-1 fix L95: checked arithmetic (the
    kv_size_overflow name), like every other figure in
    this accounting family."""
    return checked_mul(
        checked_mul(num_kv_heads, 4, "fp8 scale bytes per head"),
        2,
        "fp8 scale bytes (K and V)",
    )


def device_fp8_bytes_per_position(
    row_len: Int, num_kv_heads: Int
) raises -> Int:
    """One position's total cost in one layer under
    cache_fp8: element bytes (row_len x 1 B x 2 for K
    and V, the paths definition) plus scale bytes:
    528 B at Glimmer geometry (row 256, 2 heads).
    Cycle-1 fix L95: raises, checked arithmetic."""
    return checked_add(
        checked_mul(row_len, 2, "fp8 element bytes per position"),
        fp8_scale_bytes_per_position(num_kv_heads),
        "fp8 bytes per position",
    )


def kv_fp8_scale_bytes(
    pattern: List[LayerKind],
    num_kv_heads: Int,
    head_dim: Int,
    context_len: Int,
) raises -> Int:
    """The F32 scale side-data total for a pattern at a
    context, over the same capped position count
    kv_size_accounting charges (global layers price at
    context_len positions, windowed layers at their
    window): positions x heads x 4 B x 2 (K and V).
    Checked arithmetic; overflow refuses kv_size_overflow
    (the B1 accounting's name, shared). At Glimmer
    geometry: 28,540,928 B."""
    if len(pattern) == 0:
        var _refusal_msg_44 = "kv_zero_dimension: layer pattern must not be empty"
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_44)
        raise Error(_refusal_msg_44)
    if num_kv_heads <= 0:
        var _refusal_msg_43 = (
            "kv_zero_dimension: num_kv_heads must be positive, got "
            + String(num_kv_heads)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_43)
        raise Error(_refusal_msg_43)
    if head_dim <= 0:
        var _refusal_msg_42 = (
            "kv_zero_dimension: head_dim must be positive, got "
            + String(head_dim)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_42)
        raise Error(_refusal_msg_42)
    if context_len <= 0:
        var _refusal_msg_41 = (
            "kv_zero_dimension: context_len must be positive, got "
            + String(context_len)
        )
        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_41)
        raise Error(_refusal_msg_41)
    var per_position = checked_mul(
        num_kv_heads, 4, "fp8 scale bytes per position (one of K/V)"
    )
    per_position = checked_mul(per_position, 2, "fp8 scale bytes (K and V)")
    var total = 0
    for i in range(len(pattern)):
        var kind = pattern[i].copy()
        var positions = context_len
        if not kind.is_global:
            if kind.window <= 0:
                var _refusal_msg_40 = (
                    "kv_invalid_window: sliding window must be positive,"
                    " got "
                    + String(kind.window)
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_40)
                raise Error(_refusal_msg_40)
            # Cycle-1 fix L93: cap at the context, as
            # kv_size_accounting does - a wider window
            # holds at most context_len positions.
            positions = min(kind.window, context_len)
        var layer_bytes = checked_mul(
            positions, per_position, "fp8 layer scale bytes"
        )
        total = checked_add(total, layer_bytes, "fp8 scale byte total")
    return total


def kv_fp8_total_bytes(
    pattern: List[LayerKind],
    num_kv_heads: Int,
    head_dim: Int,
    context_len: Int,
) raises -> Int:
    """The honest FP8 reservation: element bytes through
    the one definition (kv_size_accounting at "fp8")
    PLUS the scale side data (kv_fp8_scale_bytes). At
    Glimmer geometry: 913,309,696 + 28,540,928 =
    941,850,624 B."""
    var acct = kv_size_accounting(
        pattern, num_kv_heads, head_dim, context_len, "fp8"
    )
    var scales = kv_fp8_scale_bytes(
        pattern, num_kv_heads, head_dim, context_len
    )
    return checked_add(acct.total_bytes, scales, "fp8 total bytes")


# ---------------------------------------------------------------------------
# One layer's storage (all validation lives in KvCacheFp8)
# ---------------------------------------------------------------------------


struct LayerCacheFp8(Copyable, Movable):
    var kind: LayerKind
    var keys: List[UInt8]
    var values: List[UInt8]
    # Per-slot scales: slot * scales_per_row + head, one
    # F32 per (slot, KV head), K and V separately.
    var key_scales: List[Float32]
    var value_scales: List[Float32]
    # Windowed layers only: which absolute position each ring
    # slot currently holds, -1 when the slot was never written.
    # Global layers leave this empty.
    var slot_position: List[Int]
    # Total positions appended; also the next expected position.
    var appended: Int

    def __init__(
        out self,
        kind: LayerKind,
        var keys: List[UInt8],
        var values: List[UInt8],
        var key_scales: List[Float32],
        var value_scales: List[Float32],
        var slot_position: List[Int],
    ):
        self.kind = kind.copy()
        self.keys = keys^
        self.values = values^
        self.key_scales = key_scales^
        self.value_scales = value_scales^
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
# Checkpoint (the verify-block guard, FP8 snapshots:
# codes and their scales, restored exactly)
# ---------------------------------------------------------------------------


struct KvCheckpointFp8(Copyable, Movable):
    """One live checkpoint over a KvCacheFp8: the same
    record as kv.cache's KvCheckpoint, with FP8 code
    snapshots AND the snapshotted slots' scales (a
    verify block overwrites scales with its rows, so a
    restore that kept only codes would widen the
    restored rows under the block's scales)."""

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
    var snap_keys: List[UInt8]
    var snap_values: List[UInt8]
    var snap_key_scales: List[Float32]
    var snap_value_scales: List[Float32]

    def __init__(
        out self,
        base: Int,
        rows: Int,
        generation: Int,
        var snap_layer: List[Int],
        var snap_slot: List[Int],
        var snap_position: List[Int],
        var snap_slot_position: List[Int],
        var snap_keys: List[UInt8],
        var snap_values: List[UInt8],
        var snap_key_scales: List[Float32],
        var snap_value_scales: List[Float32],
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
        self.snap_key_scales = snap_key_scales^
        self.snap_value_scales = snap_value_scales^

    def snapshot_elements(self) -> Int:
        """FP8 code elements held by the slot snapshots
        (keys + values)."""
        return len(self.snap_keys) + len(self.snap_values)

    def snapshot_scale_count(self) -> Int:
        """F32 scales held by the slot snapshots
        (keys + values)."""
        return len(self.snap_key_scales) + len(self.snap_value_scales)

    def snapshot_bytes(self) raises -> Int:
        """Snapshot bytes, honestly split: codes at the
        paths definition's fp8 element price plus the
        scales at F32 (4 B each)."""
        return self.snapshot_elements() * cache_bytes_per_element(
            "fp8"
        ) + self.snapshot_scale_count() * 4


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


struct KvCacheFp8(Copyable, Movable):
    """A KV cache for one sequence storing FP8 codes
    plus per-head F32 scales: KvCache's surface and
    refusal family, with narrowing at append and
    widening (cast-on-read) at every read."""

    var layers: List[LayerCacheFp8]
    var num_kv_heads: Int
    var head_dim: Int
    # One live checkpoint at a time (the KvCache rule).
    var checkpoint_active: Bool
    # Cycle-1 fix L1: bumped on every checkpoint take.
    var generation: Int

    def __init__(
        out self,
        var layers: List[LayerCacheFp8],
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
    ) raises -> KvCacheFp8:
        """Build an FP8 cache from a layer pattern.
        Refuses by name exactly as KvCache.new:
        kv_zero_dimension, kv_invalid_window,
        kv_size_overflow. Emits the route's first-use
        line (route, bytes per position incl. scales)
        through the diag seam at build."""
        if len(pattern) == 0:
            var _refusal_msg_39 = "kv_zero_dimension: layer pattern must not be empty"
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_39)
            raise Error(_refusal_msg_39)
        if num_kv_heads <= 0:
            var _refusal_msg_38 = (
                "kv_zero_dimension: num_kv_heads must be positive, got "
                + String(num_kv_heads)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_38)
            raise Error(_refusal_msg_38)
        if head_dim <= 0:
            var _refusal_msg_37 = (
                "kv_zero_dimension: head_dim must be positive, got "
                + String(head_dim)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_37)
            raise Error(_refusal_msg_37)
        var row = checked_mul(num_kv_heads, head_dim, "kv row length")
        var sp = fp8_scales_per_row(num_kv_heads)
        var layers = List[LayerCacheFp8](capacity=len(pattern))
        for i in range(len(pattern)):
            var kind = pattern[i].copy()
            var keys = List[UInt8]()
            var values = List[UInt8]()
            var key_scales = List[Float32]()
            var value_scales = List[Float32]()
            var slot_position = List[Int]()
            if not kind.is_global:
                if kind.window <= 0:
                    var _refusal_msg_36 = (
                        "kv_invalid_window: sliding window must be"
                        " positive, got "
                        + String(kind.window)
                    )
                    _ = log_debug("kv.cache", "refusing: " + _refusal_msg_36)
                    raise Error(_refusal_msg_36)
                var slots = checked_mul(
                    kind.window, row, "windowed layer storage"
                )
                keys.resize(slots, UInt8(0))
                values.resize(slots, UInt8(0))
                var scale_slots = checked_mul(
                    kind.window, sp, "windowed layer scale storage"
                )
                key_scales.resize(scale_slots, Float32(0))
                value_scales.resize(scale_slots, Float32(0))
                slot_position.resize(kind.window, -1)
            layers.append(
                LayerCacheFp8(
                    kind,
                    keys^,
                    values^,
                    key_scales^,
                    value_scales^,
                    slot_position^,
                )
            )
        _ = log_debug(
            "kv.cache",
            "kv cache built route=cache_fp8 layers="
            + String(len(pattern))
            + " kv_heads="
            + String(num_kv_heads)
            + " head_dim="
            + String(head_dim)
            + " bytes_per_position="
            + String(device_fp8_bytes_per_position(row, num_kv_heads)),
        )
        return KvCacheFp8(layers^, num_kv_heads, head_dim)

    # -- inventory ----------------------------------------------------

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
        """The cache route this store belongs to: "fp8"
        (the prefix pools check their recorded dtype
        against this answer)."""
        return "fp8"

    def _check_layer(self, layer: Int) raises:
        if layer < 0 or layer >= len(self.layers):
            var _refusal_msg_35 = (
                "kv_invalid_layer: layer "
                + String(layer)
                + " out of range, cache has "
                + String(len(self.layers))
                + " layers"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_35)
            raise Error(_refusal_msg_35)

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
        """The ELEMENT-byte figures for this cache's
        pattern and geometry at fp8 through the paths
        module's definition (913,309,696 B at Glimmer
        full context). The scale side data is NOT in
        this struct (it is the shared accounting's
        shape); scale_bytes / total_bytes below carry
        it, and the load plan reads those."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_size_accounting(
            pattern, self.num_kv_heads, self.head_dim, context_len, "fp8"
        )

    def scale_bytes(self, context_len: Int) raises -> Int:
        """The F32 scale side-data total for this cache's
        pattern at a context (28,540,928 B at Glimmer
        full context)."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_fp8_scale_bytes(
            pattern, self.num_kv_heads, self.head_dim, context_len
        )

    def total_bytes(self, context_len: Int) raises -> Int:
        """The honest full reservation for this cache's
        pattern at a context: elements + scales
        (941,850,624 B at Glimmer full context)."""
        var pattern = List[LayerKind](capacity=len(self.layers))
        for i in range(len(self.layers)):
            pattern.append(self.layers[i].kind.copy())
        return kv_fp8_total_bytes(
            pattern, self.num_kv_heads, self.head_dim, context_len
        )

    # -- append ---------------------------------------------------------

    def _place(
        mut self,
        layer: Int,
        k_codes: List[UInt8],
        k_scales: List[Float32],
        v_codes: List[UInt8],
        v_scales: List[Float32],
        position: Int,
        stored: Bool,
    ) raises:
        """Place already-narrowed (or pooled) rows into a
        layer at `position`: the one placement path both
        append (narrows first) and append_stored (pooled
        rows, exact) share, with append's validation and
        refusal family."""
        var row = self.row_len()
        var sp = self.scales_per_row()
        if len(k_codes) != row or len(v_codes) != row:
            var _refusal_msg_34 = (
                "kv_shape_mismatch: k/v code rows have "
                + String(len(k_codes))
                + "/"
                + String(len(v_codes))
                + " elements, expected "
                + String(row)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_34)
            raise Error(_refusal_msg_34)
        if len(k_scales) != sp or len(v_scales) != sp:
            var _refusal_msg_33 = (
                "kv_shape_mismatch: k/v scale rows have "
                + String(len(k_scales))
                + "/"
                + String(len(v_scales))
                + " scales, expected "
                + String(sp)
                + " (one per kv head)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_33)
            raise Error(_refusal_msg_33)
        self._check_layer(layer)
        if position != self.layers[layer].appended:
            var _refusal_msg_32 = (
                "kv_out_of_order_position: layer "
                + String(layer)
                + " appends must be in order: expected position "
                + String(self.layers[layer].appended)
                + ", got "
                + String(position)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_32)
            raise Error(_refusal_msg_32)
        if self.layers[layer].kind.is_global:
            for i in range(row):
                self.layers[layer].keys.append(k_codes[i])
                self.layers[layer].values.append(v_codes[i])
            for h in range(sp):
                self.layers[layer].key_scales.append(k_scales[h])
                self.layers[layer].value_scales.append(v_scales[h])
        else:
            var slot = position % self.layers[layer].kind.window
            var start = slot * row
            var sstart = slot * sp
            for i in range(row):
                self.layers[layer].keys[start + i] = k_codes[i]
                self.layers[layer].values[start + i] = v_codes[i]
            for h in range(sp):
                self.layers[layer].key_scales[sstart + h] = k_scales[h]
                self.layers[layer].value_scales[sstart + h] = v_scales[h]
            self.layers[layer].slot_position[slot] = position
        self.layers[layer].appended += 1
        _ = log_debug(
            "kv.cache",
            "append route=cache_fp8 layer="
            + String(layer)
            + " position="
            + String(position)
            + " stored="
            + ("1" if stored else "0")
            + " kind="
            + self.layers[layer].kind.describe()
            + " stored_len="
            + String(self.layers[layer].stored()),
        )

    def append(
        mut self,
        layer: Int,
        k_row: List[Float32],
        v_row: List[Float32],
        position: Int,
    ) raises:
        """Append one position's keys and values to a
        layer, narrowing the F32 rows to FP8 codes plus
        per-head scales at write. The rows arrive already
        rotated. Refusals mirror KvCache.append:
        kv_shape_mismatch, kv_invalid_layer,
        kv_out_of_order_position."""
        var expected_len = self.row_len()
        if len(k_row) != expected_len:
            var _refusal_msg_31 = (
                "kv_shape_mismatch: k row has "
                + String(len(k_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_31)
            raise Error(_refusal_msg_31)
        if len(v_row) != expected_len:
            var _refusal_msg_30 = (
                "kv_shape_mismatch: v row has "
                + String(len(v_row))
                + " elements, expected "
                + String(expected_len)
                + " (num_kv_heads * head_dim)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_30)
            raise Error(_refusal_msg_30)
        var k = narrow_row_fp8(k_row, self.head_dim)
        var v = narrow_row_fp8(v_row, self.head_dim)
        self._place(layer, k[0], k[1], v[0], v[1], position, False)

    def append_stored(
        mut self,
        layer: Int,
        k_codes: List[UInt8],
        k_scales: List[Float32],
        v_codes: List[UInt8],
        v_scales: List[Float32],
        position: Int,
    ) raises:
        """Append one position's rows AS STORED (codes
        and scales placed exactly, no re-narrowing): the
        prefix pool's materialize seam. Exists because
        widen-then-renarrow is not the identity for a
        scale-derived format (the module header); pooled
        rows must arrive bit-exact. Same validation and
        refusals as append, over the stored shapes."""
        self._place(
            layer, k_codes, k_scales, v_codes, v_scales, position, True
        )


    # -- reads (cast-on-read: every value read widens to f32) ----------

    def _check_visible(self, layer: Int, position: Int, kv_head: Int) raises:
        self._check_layer(layer)
        if kv_head < 0 or kv_head >= self.num_kv_heads:
            var _refusal_msg_29 = (
                "kv_invalid_kv_head: kv head "
                + String(kv_head)
                + " out of range, layer has "
                + String(self.num_kv_heads)
                + " kv heads"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_29)
            raise Error(_refusal_msg_29)
        var first = self.layers[layer].first_visible_position()
        if position < first:
            var _refusal_msg_28 = (
                "kv_position_evicted: layer "
                + String(layer)
                + " position "
                + String(position)
                + " was evicted; first visible position is "
                + String(first)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_28)
            raise Error(_refusal_msg_28)
        if position >= self.layers[layer].appended:
            var _refusal_msg_27 = (
                "kv_position_not_written: layer "
                + String(layer)
                + " position "
                + String(position)
                + " has not been appended yet; next position is "
                + String(self.layers[layer].appended)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_27)
            raise Error(_refusal_msg_27)
        if not self.layers[layer].kind.is_global:
            var slot = position % self.layers[layer].kind.window
            if self.layers[layer].slot_position[slot] != position:
                var _refusal_msg_26 = (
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
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_26)
                raise Error(_refusal_msg_26)

    def _head_offset(self, layer: Int, position: Int, kv_head: Int) -> Int:
        var slot = self.layers[layer].slot_of(position)
        return (slot * self.num_kv_heads + kv_head) * self.head_dim

    def _slot_scales(
        self, layer: Int, position: Int, want_value: Bool
    ) -> List[Float32]:
        """One position's per-head scales (K or V) as a
        fresh list, in head order."""
        var slot = self.layers[layer].slot_of(position)
        var sp = self.scales_per_row()
        var start = slot * sp
        var out = List[Float32](capacity=sp)
        for h in range(sp):
            out.append(
                self.layers[layer].value_scales[start + h]
                if want_value
                else self.layers[layer].key_scales[start + h]
            )
        return out^

    def key(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Keys for one KV head at one absolute position,
        widened to F32 under that head's scale
        (cast-on-read). Same refusals as KvCache.key."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var slot = self.layers[layer].slot_of(position)
        var scale = (
            self.layers[layer].key_scales[
                slot * self.scales_per_row() + kv_head
            ]
        )
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(
                fp8_code_to_f32(self.layers[layer].keys[off + j], scale)
            )
        return out^

    def value(
        self, layer: Int, position: Int, kv_head: Int
    ) raises -> List[Float32]:
        """Values for one KV head at one absolute
        position, widened to F32 (cast-on-read). Same
        refusals as KvCache.value."""
        self._check_visible(layer, position, kv_head)
        var off = self._head_offset(layer, position, kv_head)
        var slot = self.layers[layer].slot_of(position)
        var scale = (
            self.layers[layer].value_scales[
                slot * self.scales_per_row() + kv_head
            ]
        )
        var out = List[Float32](capacity=self.head_dim)
        for j in range(self.head_dim):
            out.append(
                fp8_code_to_f32(self.layers[layer].values[off + j], scale)
            )
        return out^

    def key_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full key row for one absolute position,
        widened to F32 (cast-on-read). Same visibility
        refusals as KvCache.key_row."""
        self._check_visible(layer, position, 0)
        var codes = self.key_row_codes(layer, position)
        var scales = self._slot_scales(layer, position, False)
        return widen_row_fp8(codes, scales, self.head_dim)

    def value_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """The full value row for one absolute position,
        widened to F32 (cast-on-read). Same visibility
        refusals as KvCache.value_row."""
        self._check_visible(layer, position, 0)
        var codes = self.value_row_codes(layer, position)
        var scales = self._slot_scales(layer, position, True)
        return widen_row_fp8(codes, scales, self.head_dim)

    def key_row_codes(
        self, layer: Int, position: Int
    ) raises -> List[UInt8]:
        """The full key row as stored FP8 codes (no
        widening): the prefix pool's read, so pooled
        rows are the stored codes exactly."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[UInt8](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].keys[start + i])
        return out^

    def value_row_codes(
        self, layer: Int, position: Int
    ) raises -> List[UInt8]:
        """The full value row as stored FP8 codes (no
        widening): the prefix pool's read."""
        self._check_visible(layer, position, 0)
        var slot = self.layers[layer].slot_of(position)
        var start = slot * self.row_len()
        var out = List[UInt8](capacity=self.row_len())
        for i in range(self.row_len()):
            out.append(self.layers[layer].values[start + i])
        return out^

    def key_row_scales(
        self, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's per-head KEY scales as stored:
        the prefix pool's read (pooled rows carry their
        scales with their codes)."""
        self._check_visible(layer, position, 0)
        return self._slot_scales(layer, position, False)

    def value_row_scales(
        self, layer: Int, position: Int
    ) raises -> List[Float32]:
        """One position's per-head VALUE scales as
        stored: the prefix pool's read."""
        self._check_visible(layer, position, 0)
        return self._slot_scales(layer, position, True)

    # -- checkpoint / rewind / release ---------------------------------

    def checkpoint(mut self, rows: Int) raises -> KvCheckpointFp8:
        """Snapshot the cache ahead of a speculative
        verify block of at most `rows` positions: the
        KvCache.checkpoint contract and refusal family,
        with FP8 code + scale snapshots."""
        if rows <= 0:
            var _refusal_msg_25 = (
                "kv_checkpoint_bad_bound: checkpoint bound must be"
                " positive, got "
                + String(rows)
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_25)
            raise Error(_refusal_msg_25)
        if self.checkpoint_active:
            var _refusal_msg_24 = (
                "kv_checkpoint_busy: a checkpoint is already live;"
                " rounds never nest checkpoints"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_24)
            raise Error(_refusal_msg_24)
        var base = self.layers[0].appended
        var row = self.row_len()
        var sp = self.scales_per_row()
        var snap_layer = List[Int]()
        var snap_slot = List[Int]()
        var snap_position = List[Int]()
        var snap_slot_position = List[Int]()
        var snap_keys = List[UInt8]()
        var snap_values = List[UInt8]()
        var snap_key_scales = List[Float32]()
        var snap_value_scales = List[Float32]()
        for layer in range(len(self.layers)):
            if self.layers[layer].appended != base:
                var _refusal_msg_23 = (
                    "kv_checkpoint_layer_drift: layer "
                    + String(layer)
                    + " is at position "
                    + String(self.layers[layer].appended)
                    + ", layer 0 is at "
                    + String(base)
                    + "; one checkpoint cannot span drifted layers"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_23)
                raise Error(_refusal_msg_23)
            if self.layers[layer].kind.is_global:
                continue
            var window = self.layers[layer].kind.window
            if rows > window:
                var _refusal_msg_22 = (
                    "kv_checkpoint_bound_exceeds_window: bound "
                    + String(rows)
                    + " exceeds layer "
                    + String(layer)
                    + "'s window "
                    + String(window)
                    + "; the block could overwrite a slot twice and"
                    + " one snapshot per slot could not restore it"
                )
                _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_22)
                raise Error(_refusal_msg_22)
            for p in range(base, base + rows):
                var slot = p % window
                var start = slot * row
                var sstart = slot * sp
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
                for h in range(sp):
                    snap_key_scales.append(
                        self.layers[layer].key_scales[sstart + h]
                    )
                    snap_value_scales.append(
                        self.layers[layer].value_scales[sstart + h]
                    )
        self.generation += 1
        var cp = KvCheckpointFp8(
            base,
            rows,
            self.generation,
            snap_layer^,
            snap_slot^,
            snap_position^,
            snap_slot_position^,
            snap_keys^,
            snap_values^,
            snap_key_scales^,
            snap_value_scales^,
        )
        self.checkpoint_active = True
        _ = log_debug(
            "kv.checkpoint",
            "checkpoint route=cache_fp8 base="
            + String(base)
            + " rows="
            + String(rows)
            + " snapshot_slots="
            + String(len(cp.snap_layer))
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )
        return cp^

    def rewind_to(mut self, cp: KvCheckpointFp8, to: Int) raises:
        """Restore the cache to the committed position
        `to`, in [cp.base, cp.base + cp.rows]: the
        KvCache.rewind_to contract, restoring codes and
        scales together."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_21 = (
                "kv_checkpoint_not_live: rewind against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_21)
            raise Error(_refusal_msg_21)
        if cp.generation != self.generation:
            var _refusal_msg_20 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_20)
            raise Error(_refusal_msg_20)
        if to < cp.base or to > cp.base + cp.rows:
            var _refusal_msg_19 = (
                "kv_rewind_out_of_range: rewind target "
                + String(to)
                + " outside the checkpoint span ["
                + String(cp.base)
                + ", "
                + String(cp.base + cp.rows)
                + "]"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_19)
            raise Error(_refusal_msg_19)
        if to > self.layers[0].appended:
            var _refusal_msg_18 = (
                "kv_rewind_out_of_range: rewind target "
                + String(to)
                + " exceeds the layers' appended count "
                + String(self.layers[0].appended)
                + "; rewinding there would fabricate positions"
                " that were never written"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_18)
            raise Error(_refusal_msg_18)
        var row = self.row_len()
        var sp = self.scales_per_row()
        var from_pos = self.layers[0].appended
        for layer in range(len(self.layers)):
            if self.layers[layer].kind.is_global:
                self.layers[layer].keys.resize(to * row, UInt8(0))
                self.layers[layer].values.resize(to * row, UInt8(0))
                self.layers[layer].key_scales.resize(to * sp, Float32(0))
                self.layers[layer].value_scales.resize(to * sp, Float32(0))
            self.layers[layer].appended = to
        for s in range(len(cp.snap_layer)):
            if cp.snap_position[s] < to:
                continue
            var layer = cp.snap_layer[s]
            var slot = cp.snap_slot[s]
            var start = slot * row
            var sstart = slot * sp
            for i in range(row):
                self.layers[layer].keys[start + i] = cp.snap_keys[
                    s * row + i
                ]
                self.layers[layer].values[start + i] = cp.snap_values[
                    s * row + i
                ]
            for h in range(sp):
                self.layers[layer].key_scales[sstart + h] = (
                    cp.snap_key_scales[s * sp + h]
                )
                self.layers[layer].value_scales[sstart + h] = (
                    cp.snap_value_scales[s * sp + h]
                )
            self.layers[layer].slot_position[slot] = cp.snap_slot_position[s]
        _ = log_debug(
            "kv.checkpoint",
            "rewind route=cache_fp8 from="
            + String(from_pos)
            + " to="
            + String(to)
            + " base="
            + String(cp.base)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )

    def release_checkpoint(mut self, cp: KvCheckpointFp8) raises:
        """Drop a live checkpoint without rewinding."""
        if not cp.active or not self.checkpoint_active:
            var _refusal_msg_17 = (
                "kv_checkpoint_not_live: release against a checkpoint"
                " that is not live"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_17)
            raise Error(_refusal_msg_17)
        if cp.generation != self.generation:
            var _refusal_msg_16 = (
                "kv_checkpoint_not_live: checkpoint generation "
                + String(cp.generation)
                + " is not the cache's live generation "
                + String(self.generation)
                + " (a stale copy or another cache's checkpoint)"
            )
            _ = log_debug("kv.checkpoint", "refusing: " + _refusal_msg_16)
            raise Error(_refusal_msg_16)
        self.checkpoint_active = False
        _ = log_debug(
            "kv.checkpoint",
            "release route=cache_fp8 base="
            + String(cp.base)
            + " rows="
            + String(cp.rows)
            + " snapshot_bytes="
            + String(cp.snapshot_bytes()),
        )


# ---------------------------------------------------------------------------
# The FP8 prefix pool (PrefixPool's contract, FP8 rows)
# ---------------------------------------------------------------------------


struct PrefixBlockFp8(Copyable, Movable):
    """One pooled block under the FP8 route: identity,
    tokens, and the per-layer K/V rows as stored FP8
    codes plus their per-head scales, flat as
    [layer][position in block][row] for codes and
    [layer][position in block][scales_per_row] for
    scales. refcount / last_touch carry kv.prefix's
    PrefixBlock semantics."""

    var hash: UInt64
    var content_hash: UInt64
    var salt: String
    var tokens: List[Int]
    var keys: List[UInt8]
    var values: List[UInt8]
    var key_scales: List[Float32]
    var value_scales: List[Float32]
    var refcount: Int
    var last_touch: Int

    def __init__(
        out self,
        hash: UInt64,
        content_hash: UInt64,
        salt: String,
        var tokens: List[Int],
        var keys: List[UInt8],
        var values: List[UInt8],
        var key_scales: List[Float32],
        var value_scales: List[Float32],
        last_touch: Int,
    ):
        self.hash = hash
        self.content_hash = content_hash
        self.salt = salt
        self.tokens = tokens^
        self.keys = keys^
        self.values = values^
        self.key_scales = key_scales^
        self.value_scales = value_scales^
        self.refcount = 1
        self.last_touch = last_touch


struct PrefixPoolFp8(Copyable, Movable):
    """A pool of prefix blocks for one FP8 KV geometry,
    built over KvCacheFp8: kv.prefix's PrefixPool
    contract (salted chained identity, cross-salt
    isolation refusal, copy-on-write stats, config-capped
    LRU eviction, the prefix_* refusal family) with rows
    stored as FP8 codes plus their scales.

    The pool records its dtype: cache_dtype is "fp8",
    and store / materialize check it against the
    cache's own answer through
    kv.prefix.check_prefix_cache_dtype, so this pool can
    never serve an f32 or bf16 cache (or the reverse)
    without the path_combo_prefix_dtype_mismatch refusal.

    Materialize writes through the cache's append_stored
    seam (codes and scales placed exactly), not through
    append: widen-then-renarrow is not the identity for
    a scale-derived format, so pooled rows move as
    stored (the module header carries the reasoning).
    """

    var num_layers: Int
    var row_len: Int
    var scales_per_row: Int
    var block_tokens: Int
    var max_blocks: Int
    var cache_dtype: String
    var blocks: List[PrefixBlockFp8]
    var index: Dict[UInt64, Int]
    var clock: Int
    var stats: PrefixStats

    def __init__(
        out self,
        num_layers: Int,
        row_len: Int,
        scales_per_row: Int,
        block_tokens: Int,
        max_blocks: Int,
        var blocks: List[PrefixBlockFp8],
        var index: Dict[UInt64, Int],
    ):
        self.num_layers = num_layers
        self.row_len = row_len
        self.scales_per_row = scales_per_row
        self.block_tokens = block_tokens
        self.max_blocks = max_blocks
        self.cache_dtype = "fp8"
        self.blocks = blocks^
        self.index = index^
        self.clock = 0
        self.stats = PrefixStats()

    @staticmethod
    def new(
        num_layers: Int,
        row_len: Int,
        scales_per_row: Int,
        block_tokens: Int,
        max_blocks: Int,
    ) raises -> PrefixPoolFp8:
        """Build an empty FP8 pool. Every dimension must
        be positive; a zero anywhere refuses as
        prefix_zero_dimension (the PrefixPool rule)."""
        if num_layers <= 0:
            var _refusal_msg_15 = (
                "prefix_zero_dimension: num_layers must be positive, got "
                + String(num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_15)
            raise Error(_refusal_msg_15)
        if row_len <= 0:
            var _refusal_msg_14 = (
                "prefix_zero_dimension: row_len must be positive, got "
                + String(row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_14)
            raise Error(_refusal_msg_14)
        if scales_per_row <= 0:
            var _refusal_msg_13 = (
                "prefix_zero_dimension: scales_per_row must be"
                " positive, got "
                + String(scales_per_row)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if block_tokens <= 0:
            var _refusal_msg_12 = (
                "prefix_zero_dimension: block_tokens must be positive, got "
                + String(block_tokens)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if max_blocks <= 0:
            var _refusal_msg_11 = (
                "prefix_zero_dimension: max_blocks must be positive, got "
                + String(max_blocks)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_11)
            raise Error(_refusal_msg_11)
        var pool = PrefixPoolFp8(
            num_layers,
            row_len,
            scales_per_row,
            block_tokens,
            max_blocks,
            List[PrefixBlockFp8](),
            Dict[UInt64, Int](),
        )
        _ = log_debug(
            "kv.prefix",
            "prefix pool built route=cache_fp8 layers="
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

    def _check_geometry(self, cache: KvCacheFp8) raises:
        if cache.layer_count() != self.num_layers:
            var _refusal_msg_10 = (
                "prefix_shape_mismatch: cache has "
                + String(cache.layer_count())
                + " layers, pool serves "
                + String(self.num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        if cache.row_len() != self.row_len:
            var _refusal_msg_9 = (
                "prefix_shape_mismatch: cache row_len is "
                + String(cache.row_len())
                + ", pool serves "
                + String(self.row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)
        if cache.scales_per_row() != self.scales_per_row:
            var _refusal_msg_8 = (
                "prefix_shape_mismatch: cache scales_per_row is "
                + String(cache.scales_per_row())
                + ", pool serves "
                + String(self.scales_per_row)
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
                            "prefix_isolation_refused route=cache_fp8"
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
                "prefix hit route=cache_fp8 tokens="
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
                "prefix miss route=cache_fp8 tokens=0 salt_len="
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
            "prefix release route=cache_fp8 tokens="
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
            "prefix evict route=cache_fp8 blocks="
            + String(len(self.blocks)),
        )
        return True

    def store(
        mut self, cache: KvCacheFp8, tokens: List[Int], salt: String
    ) raises -> Int:
        """Pool every full block of the prefix `cache`
        holds, reading the STORED codes and scales
        (pooled rows are the cache's stored form
        exactly). PrefixPool.store's contract and
        refusals."""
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
                    "prefix share route=cache_fp8 block=" + String(b),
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
                var keys = List[UInt8](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                var values = List[UInt8](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                var key_scales = List[Float32](
                    capacity=self.num_layers
                    * self.block_tokens
                    * self.scales_per_row
                )
                var value_scales = List[Float32](
                    capacity=self.num_layers
                    * self.block_tokens
                    * self.scales_per_row
                )
                for layer in range(self.num_layers):
                    for p in range(self.block_tokens):
                        var k_row = cache.key_row_codes(layer, start + p)
                        var v_row = cache.value_row_codes(layer, start + p)
                        var ks = cache.key_row_scales(layer, start + p)
                        var vs = cache.value_row_scales(layer, start + p)
                        for i in range(self.row_len):
                            keys.append(k_row[i])
                            values.append(v_row[i])
                        for h in range(self.scales_per_row):
                            key_scales.append(ks[h])
                            value_scales.append(vs[h])
                var block = PrefixBlockFp8(
                    hash,
                    content,
                    salt,
                    block_token_list^,
                    keys^,
                    values^,
                    key_scales^,
                    value_scales^,
                    self._tick(),
                )
                self.index[hash] = len(self.blocks)
                self.blocks.append(block^)
                self.stats.blocks_stored += 1
                added += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix store route=cache_fp8 block="
                    + String(b)
                    + " pool_blocks="
                    + String(len(self.blocks)),
                )
            parent = hash
            content_parent = content
        return added

    # -- materialize ----------------------------------------------------

    def materialize(
        mut self, mut cache: KvCacheFp8, tokens: List[Int], salt: String
    ) raises -> Int:
        """Copy the longest pooled prefix of `tokens`
        under `salt` into a FRESH FP8 cache, through the
        cache's append_stored seam (pooled codes and
        scales placed exactly, so the materialized rows
        are the pooled stored form bit for bit).
        PrefixPool.materialize's contract and refusals;
        the dtype door is checked first."""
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
                    var soff = (
                        (layer * self.block_tokens + p) * self.scales_per_row
                    )
                    var k_row = List[UInt8](capacity=self.row_len)
                    var v_row = List[UInt8](capacity=self.row_len)
                    var ks = List[Float32](capacity=self.scales_per_row)
                    var vs = List[Float32](capacity=self.scales_per_row)
                    for i in range(self.row_len):
                        k_row.append(self.blocks[idx].keys[off + i])
                        v_row.append(self.blocks[idx].values[off + i])
                    for h in range(self.scales_per_row):
                        ks.append(self.blocks[idx].key_scales[soff + h])
                        vs.append(self.blocks[idx].value_scales[soff + h])
                    cache.append_stored(layer, k_row, ks, v_row, vs, pos)
                self.stats.positions_copied += 1
        _ = log_debug(
            "kv.prefix",
            "prefix materialize route=cache_fp8 tokens="
            + String(found.matched_tokens)
            + " blocks="
            + String(len(found.hashes)),
        )
        var filled = found.matched_tokens
        self.release(found)
        return filled
