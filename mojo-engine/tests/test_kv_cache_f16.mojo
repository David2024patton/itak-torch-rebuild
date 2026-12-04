# test_kv_cache_f16.mojo - the FP16 cache storage route
# (Pathways Stage 2, 2026-12-02): route cache_f16,
# host half.
#
# The proof shape mirrors the BF16 route's host test,
# with the FP16-specific weight where the format
# differs:
# - the codec against an INDEPENDENT reference: the
#   fixture (tests/fixtures/f16_vectors.bin, generated
#   by tests/gen_f16_vectors.py from exact rational
#   arithmetic and cross-checked there against
#   CPython's IEEE half conversion) must agree with
#   the codec bit for bit on every vector, narrowing
#   AND widening, worst diff reported and required 0;
# - the codec's boundary contract by name: saturation
#   at 65504 (never an infinity), the 65520 rounding
#   midpoint, subnormal ties, NaN handling;
# - cache behavior parity with the f32 cache on rows
#   FP16 holds exactly, narrowed read-back on rows it
#   does not (including a saturating value read back
#   at 65504 through the cache seam);
# - window wrap, checkpoint/rewind at bit level;
# - the halved size accounting at Glimmer geometry,
#   byte-identical to the BF16 route's;
# - the prefix pool round trip and the dtype door.

from std.testing import TestSuite, assert_equal, assert_true

from kv.cache import (
    KvCache,
    LayerKind,
    glimmer_layer_pattern,
    kv_size_accounting,
)
from kv.cache_f16 import (
    KvCacheF16,
    PrefixPoolF16,
    f16_bits_to_f32,
    f32_bits,
    f32_from_bits,
    f32_to_f16_bits,
    narrow_row,
    widen_row,
)
from kv.prefix import PrefixPool, check_prefix_cache_dtype

comptime VECTORS = "tests/fixtures/f16_vectors.bin"


def _row(value: Float32) -> List[Float32]:
    var row = List[Float32](capacity=8)
    for _ in range(8):
        row.append(value)
    return row^


def _row_exact(pos: Int) -> List[Float32]:
    # A row of values FP16 holds exactly (quarters up
    # to 16), distinct per position.
    var row = List[Float32](capacity=8)
    for i in range(8):
        row.append(Float32(pos * 8 + i) * Float32(0.25))
    return row^


def _read_all(path: String) raises -> List[UInt8]:
    var f = open(path, "r")
    var n = Int(f.seek(0, 2))
    _ = f.seek(0, 0)
    var data = f.read_bytes(n)
    f.close()
    return data^


def _u32_at(b: List[UInt8], off: Int) -> Int:
    return (
        Int(b[off])
        | (Int(b[off + 1]) << 8)
        | (Int(b[off + 2]) << 16)
        | (Int(b[off + 3]) << 24)
    )


# -- the codec against the independent reference ------------------------


def test_codec_matches_independent_reference() raises:
    var blob = _read_all(VECTORS)
    assert_equal(Int(blob[0]), 0x46)  # 'F'
    assert_equal(Int(blob[1]), 0x31)  # '1'
    assert_equal(Int(blob[2]), 0x36)  # '6'
    assert_equal(Int(blob[3]), 0x56)  # 'V'
    var count = _u32_at(blob, 4)
    assert_true(
        count >= 7000,
        "the vector set must not silently shrink, got "
        + String(count),
    )
    var narrow_mismatches = 0
    var widen_mismatches = 0
    var worst = Float32(0.0)
    for v in range(count):
        var off = 8 + v * 12
        var in_bits = UInt32(_u32_at(blob, off))
        var want16 = UInt16(_u32_at(blob, off + 4))
        var want_wide = UInt32(_u32_at(blob, off + 8))
        var got16 = f32_to_f16_bits(f32_from_bits(in_bits))
        if got16 != want16:
            narrow_mismatches += 1
        var wide = f16_bits_to_f32(want16)
        if f32_bits(wide) != want_wide:
            widen_mismatches += 1
        # The worst widened-value diff over the finite
        # vectors (NaN patterns carry no value diff).
        var exp_field = (want_wide >> 23) & UInt32(0xFF)
        var mant_field = want_wide & UInt32(0x7FFFFF)
        if not (exp_field == 0xFF and mant_field != 0):
            var d = wide - f32_from_bits(want_wide)
            if d < 0:
                d = -d
            if d > worst:
                worst = d
    assert_equal(narrow_mismatches, 0)
    assert_equal(widen_mismatches, 0)
    assert_equal(worst, Float32(0.0))


def test_codec_boundary_values_named() raises:
    # Saturation: the largest finite value stands, the
    # midpoint and everything above it saturates, and
    # no input - finite or infinite - ever narrows to
    # an infinity pattern.
    assert_equal(f32_to_f16_bits(Float32(65504.0)), UInt16(0x7BFF))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x477FF000)), UInt16(0x7BFF))
    assert_equal(f32_to_f16_bits(Float32(70000.0)), UInt16(0x7BFF))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x7F800000)), UInt16(0x7BFF))
    assert_equal(f32_to_f16_bits(f32_from_bits(0xFF800000)), UInt16(0xFBFF))
    assert_equal(f32_to_f16_bits(Float32(-70000.0)), UInt16(0xFBFF))
    # NaN: quiet pattern, sign kept.
    assert_equal(f32_to_f16_bits(f32_from_bits(0x7FC00000)), UInt16(0x7E00))
    assert_equal(f32_to_f16_bits(f32_from_bits(0xFFC00000)), UInt16(0xFE00))
    # Zeros and the subnormal ladder: smallest
    # subnormal exact, the 2^-25 tie rounds to even
    # (zero), the 3*2^-25 tie rounds to even (two),
    # f32 subnormals underflow to signed zero.
    assert_equal(f32_to_f16_bits(Float32(0.0)), UInt16(0x0000))
    assert_equal(f32_to_f16_bits(Float32(-0.0)), UInt16(0x8000))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x33800000)), UInt16(0x0001))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x33000000)), UInt16(0x0000))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x33C00000)), UInt16(0x0002))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x00000001)), UInt16(0x0000))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x80000001)), UInt16(0x8000))
    # The subnormal/normal seam: the largest subnormal
    # stands; the midpoint above it rounds to the
    # smallest normal (the even neighbor).
    assert_equal(f32_to_f16_bits(f32_from_bits(0x387FC000)), UInt16(0x03FF))
    assert_equal(f32_to_f16_bits(f32_from_bits(0x387FE000)), UInt16(0x0400))
    # Widening is exact and total: the saturation bound
    # widens to 65504, the smallest subnormal to 2^-24,
    # the infinity pattern (never stored) to f32
    # infinity, a NaN pattern to a quiet f32 NaN.
    assert_equal(f32_bits(f16_bits_to_f32(UInt16(0x7BFF))), UInt32(0x477FE000))
    assert_equal(f32_bits(f16_bits_to_f32(UInt16(0x0001))), UInt32(0x33800000))
    assert_equal(f32_bits(f16_bits_to_f32(UInt16(0x0400))), UInt32(0x38800000))
    assert_equal(f32_bits(f16_bits_to_f32(UInt16(0x7C00))), UInt32(0x7F800000))
    var nan_wide = f32_bits(f16_bits_to_f32(UInt16(0x7E00)))
    assert_equal((nan_wide >> 23) & UInt32(0xFF), UInt32(0xFF))
    assert_true((nan_wide & UInt32(0x7FFFFF)) != 0)


def test_codec_row_helpers_round_trip_exact_values() raises:
    var row = _row_exact(3)
    var bits = narrow_row(row)
    assert_equal(len(bits), 8)
    var back = widen_row(bits)
    for i in range(8):
        assert_equal(back[i], row[i])
        assert_equal(bits[i], f32_to_f16_bits(row[i]))


# -- cache behavior ------------------------------------------------------


def test_f16_cache_exact_rows_round_trip() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    pattern.append(LayerKind.make_global())
    var cache = KvCacheF16.new(pattern^, 2, 4)
    assert_equal(cache.cache_dtype(), String("f16"))
    for pos in range(3):
        var k = _row_exact(pos)
        var v = _row_exact(10 + pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    assert_equal(cache.next_position(0), 3)
    for pos in range(3):
        var got_k = cache.key_row(1, pos)
        var want_k = _row_exact(pos)
        for i in range(8):
            assert_equal(got_k[i], want_k[i])
        # Stored bits are the codec's narrowing of the
        # appended row, read back raw.
        var raw = cache.key_row_bits(1, pos)
        for i in range(8):
            assert_equal(raw[i], f32_to_f16_bits(want_k[i]))


def test_f16_cache_reads_back_narrowed_values() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheF16.new(pattern^, 2, 4)
    var k = List[Float32](capacity=8)
    k.append(Float32(0.1))
    k.append(Float32(70000.0))
    k.append(Float32(-70000.0))
    k.append(Float32(1.0) / Float32(3.0))
    for _ in range(4):
        k.append(Float32(0.5))
    cache.append(0, k, k.copy(), 0)
    var got = cache.key_row(0, 0)
    # Every element reads back as widen(narrow(x)) -
    # the cast-on-read contract - and the saturating
    # element reads back at exactly 65504.
    for i in range(8):
        assert_equal(got[i], f16_bits_to_f32(f32_to_f16_bits(k[i])))
    assert_equal(got[1], Float32(65504.0))
    assert_equal(got[2], Float32(-65504.0))


def test_f16_cache_window_wrap_and_eviction() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(3))
    var cache = KvCacheF16.new(pattern^, 2, 4)
    for pos in range(5):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
    assert_equal(cache.stored_len(0), 3)
    assert_equal(cache.first_visible_position(0), 2)
    var refused = String("")
    try:
        _ = cache.key_row(0, 0)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_position_evicted") != -1)
    var visible = cache.key_row(0, 4)
    var want = _row_exact(4)
    for i in range(8):
        assert_equal(visible[i], want[i])


def test_f16_cache_refusals_mirror_the_f32_cache() raises:
    var refused = String("")
    try:
        var pattern = List[LayerKind]()
        pattern.append(LayerKind.make_global())
        _ = KvCacheF16.new(pattern^, 0, 4)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_zero_dimension") != -1)
    var pattern2 = List[LayerKind]()
    pattern2.append(LayerKind.make_global())
    var cache = KvCacheF16.new(pattern2^, 2, 4)
    var bad = List[Float32](capacity=3)
    for _ in range(3):
        bad.append(Float32(0))
    var refused2 = String("")
    try:
        cache.append(0, bad, bad.copy(), 0)
    except e:
        refused2 = String(e)
    assert_true(refused2.find("kv_shape_mismatch") != -1)
    var row = _row(Float32(0))
    var refused3 = String("")
    try:
        cache.append(0, row, row.copy(), 3)
    except e:
        refused3 = String(e)
    assert_true(refused3.find("kv_out_of_order_position") != -1)


def test_f16_checkpoint_rewind_restores_bits() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(8))
    var cache = KvCacheF16.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
    var cp = cache.checkpoint(2)
    assert_equal(cp.snapshot_elements(), 32)
    # Snapshot bytes at the f16 price: 2 per element.
    assert_equal(cp.snapshot_bytes(), 64)
    for pos in range(4, 6):
        var row = _row_exact(40 + pos)
        cache.append(0, row, row.copy(), pos)
    cache.rewind_to(cp, 5)
    assert_equal(cache.next_position(0), 5)
    var kept = cache.key_row(0, 4)
    var want = _row_exact(44)
    for i in range(8):
        assert_equal(kept[i], want[i])
    var refused = String("")
    try:
        _ = cache.key_row(0, 5)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_position_not_written") != -1)
    cache.release_checkpoint(cp)
    assert_true(not cache.checkpoint_active)


def test_f16_checkpoint_generation_refusals() raises:
    # Cycle-1 fix L1 (the kv.cache rule, this route): the
    # generation stamp refuses stale checkpoint copies,
    # and a rewind may not pass the appended count.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheF16.new(pattern^, 2, 4)
    for pos in range(3):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
    var cp_a = cache.checkpoint(2)
    for pos in range(3, 5):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
    cache.rewind_to(cp_a, 4)
    var refused = String("")
    try:
        cache.rewind_to(cp_a, 5)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_rewind_out_of_range") != -1)
    cache.release_checkpoint(cp_a)
    var cp_b = cache.checkpoint(1)
    refused = String("")
    try:
        cache.rewind_to(cp_a, 4)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_checkpoint_not_live") != -1)
    refused = String("")
    try:
        cache.release_checkpoint(cp_a)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_checkpoint_not_live") != -1)
    cache.release_checkpoint(cp_b)


def test_f16_size_accounting_is_half_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var f16_cache = KvCacheF16.new(pattern.copy(), 2, 128)
    var acct = f16_cache.size_accounting(131072)
    # The brief's assertion: the FP16 cache line at
    # Glimmer geometry is 1,826,619,392 B at context
    # 131,072 - exactly the BF16 route's line.
    assert_equal(acct.total_bytes, 1826619392)
    assert_equal(acct.bytes_per_position, 1024)
    var f32_acct = kv_size_accounting(pattern^, 2, 128, 131072)
    assert_equal(f32_acct.total_bytes, 3653238784)
    assert_equal(acct.total_bytes * 2, f32_acct.total_bytes)


# -- the FP16 prefix pool -------------------------------------------------


def _filled_f16_cache() raises -> KvCacheF16:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var cache = KvCacheF16.new(pattern^, 2, 4)
    for pos in range(4):
        var k = _row_exact(pos)
        var v = _row_exact(20 + pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    return cache^


def test_f16_prefix_round_trip_at_bit_level() raises:
    var cache = _filled_f16_cache()
    var pool = PrefixPoolF16.new(2, 8, 2, 4)
    assert_equal(pool.cache_dtype, String("f16"))
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    var added = pool.store(cache, tokens, String("tenant-a"))
    assert_equal(added, 2)
    assert_equal(pool.get_stats().blocks_stored, 2)
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var fresh = KvCacheF16.new(pattern^, 2, 4)
    var filled = pool.materialize(fresh, tokens, String("tenant-a"))
    assert_equal(filled, 4)
    for layer in range(2):
        for pos in range(4):
            var want = cache.key_row_bits(layer, pos)
            var got = fresh.key_row_bits(layer, pos)
            assert_equal(len(got), len(want))
            for i in range(len(want)):
                assert_equal(got[i], want[i])


def test_f16_prefix_salt_isolation_holds() raises:
    var cache = _filled_f16_cache()
    var pool = PrefixPoolF16.new(2, 8, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    _ = pool.store(cache, tokens, String("tenant-a"))
    var found = pool.match(tokens, String("tenant-b"))
    assert_equal(found.matched_tokens, 0)
    assert_equal(pool.get_stats().isolation_refusals, 1)


def test_f16_prefix_dtype_door_refuses_cross_dtype() raises:
    # The shared door, both directions across the new
    # route: an f16 record refuses an f32 cache and a
    # bf16 record refuses an f16 cache, by name; the
    # matching pairs pass.
    var refused = String("")
    try:
        check_prefix_cache_dtype("f16", "f32")
    except e:
        refused = String(e)
    assert_true(refused.find("path_combo_prefix_dtype_mismatch") != -1)
    var refused2 = String("")
    try:
        check_prefix_cache_dtype("bf16", "f16")
    except e:
        refused2 = String(e)
    assert_true(refused2.find("path_combo_prefix_dtype_mismatch") != -1)
    check_prefix_cache_dtype("f16", "f16")
    check_prefix_cache_dtype("bf16", "bf16")
    # A pool stamped f16 serving through the typed f32
    # pool shape is the same door at the store seam: a
    # mis-stamped f32 pool refuses an f32 cache.
    var f32_pattern = List[LayerKind]()
    f32_pattern.append(LayerKind.make_global())
    f32_pattern.append(LayerKind.make_global())
    var f32_cache = KvCache.new(f32_pattern^, 2, 4)
    var mis_stamped = PrefixPool.new_typed(2, 8, 2, 4, "f16")
    var tokens = List[Int]()
    var refused3 = String("")
    try:
        _ = mis_stamped.store(f32_cache, tokens, String("tenant-a"))
    except e:
        refused3 = String(e)
    assert_true(refused3.find("path_combo_prefix_dtype_mismatch") != -1)


def test_rewind_refuses_when_a_layer_drifted() raises:
    # Cycle-2 fix G065: rewind validates the target against
    # EVERY layer, not layer 0 only (the f32 route's rule,
    # this route's twin). Layer 0 drifts two positions past
    # layer 1; a rewind to layer 0's count refuses by name
    # and leaves both layers untouched.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(8))
    var cache = KvCacheF16.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
        cache.append(1, row, row.copy(), pos)
    var cp = cache.checkpoint(2)
    for pos in range(4, 6):
        var row = _row_exact(pos)
        cache.append(0, row, row.copy(), pos)
    var refused = String("")
    try:
        cache.rewind_to(cp, 6)
    except e:
        refused = String(e)
    assert_true(
        refused.find("kv_rewind_out_of_range") != -1,
        "drifted rewind refuses as kv_rewind_out_of_range",
    )
    assert_true(
        refused.find("layer 1") != -1,
        "the refusal names the drifted layer",
    )
    assert_equal(cache.next_position(0), 6)
    assert_equal(cache.next_position(1), 4)
    for pos in range(4, 6):
        var row = _row_exact(pos)
        cache.append(1, row, row.copy(), pos)
    cache.rewind_to(cp, 5)
    assert_equal(cache.next_position(0), 5)
    assert_equal(cache.next_position(1), 5)
    cache.release_checkpoint(cp)


def test_prefix_match_collision_rolls_back_pins() raises:
    # Cycle-2 fix G082: a collision refusal on the second
    # block of a match walk rolls back the first block's
    # pin (the f32 pool's L31 rule, ported). The second
    # block's stored tokens are tampered with after the
    # store so its hash still finds it but verification
    # refuses mid-walk.
    var cache = _filled_f16_cache()
    var pool = PrefixPoolF16.new(2, 8, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    _ = pool.store(cache, tokens, String("tenant-a"))
    assert_equal(len(pool.blocks), 2)
    for i in range(len(pool.blocks)):
        if pool.blocks[i].tokens[0] == 12:
            pool.blocks[i].tokens[0] = 999
    var refused = String("")
    try:
        _ = pool.match(tokens, String("tenant-a"))
    except e:
        refused = String(e)
    assert_true(
        refused.find("prefix_hash_collision") != -1,
        "tampered second block refuses as prefix_hash_collision",
    )
    for i in range(len(pool.blocks)):
        assert_equal(
            pool.blocks[i].refcount,
            1,
            "block refcount is back at its pre-lookup value",
        )



def test_g204_prealloc_and_borrow_f16() raises:
    # Cycle-2 fix G204 twin leg (f16): see the bf16
    # twin test; the same two knobs on the f16 store.
    from std.os import setenv

    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "prealloc_context")
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheF16.new(pattern.copy(), 2, 4, 16, 0)
    assert_true(cache.layers[0].keys.capacity() >= 16 * 8)
    var saw_budget = False
    try:
        _ = KvCacheF16.new(pattern.copy(), 2, 4, 1024, 1024)
    except e:
        saw_budget = String(e).find("kv_prealloc_over_budget") != -1
    assert_true(saw_budget)
    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "")
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "borrow")
    var borrowed = KvCacheF16.new(pattern^, 2, 4)
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "")
    assert_equal(borrowed.read_seam, 1)
    for pos in range(3):
        borrowed.append(0, _row_exact(pos), _row_exact(10 + pos), pos)
    var bits = borrowed.key_row_bits(0, 2)
    var span = borrowed.key_row_bits_borrowed(0, 2)
    assert_equal(len(span), len(bits))
    for i in range(len(bits)):
        assert_equal(span[i], bits[i])
    var wide = borrowed.key_row(0, 2)
    var want = _row_exact(2)
    for i in range(len(want)):
        assert_equal(wide[i], want[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
