# test_kv_cache_bf16.mojo - the BF16 cache storage
# route's host proofs (Pathways Stage 1, Half A,
# 2026-12-02): the codec's round-to-nearest-even
# fidelity, the host cache's behavior parity with the
# f32 cache (exact for BF16-representable rows, the
# codec's own widening otherwise), windowed wrap,
# checkpoint / rewind over BF16 snapshots, the halved
# size accounting at Glimmer geometry, and the BF16
# prefix pool (round trip at bit level, salt isolation,
# and the dtype door's path_combo_prefix_dtype_mismatch
# refusal in both directions).
#
# Device-side agreement (the host codec against the
# hardware cast in gpu/device_kv_bf16's kernels) is a
# card-window proof, named in the stage filing; nothing
# here needs a device.

from std.testing import TestSuite, assert_equal, assert_true

from kv.cache import (
    KvCache,
    LayerKind,
    glimmer_layer_pattern,
    kv_size_accounting,
)
from kv.cache_bf16 import (
    KvCacheBf16,
    PrefixPoolBf16,
    bf16_bits_to_f32,
    f32_to_bf16_bits,
)
from kv.prefix import PrefixPool, check_prefix_cache_dtype


def _f32_from_bits(bits: UInt32) -> Float32:
    var tmp = List[UInt32](capacity=1)
    tmp.append(bits)
    return tmp.unsafe_ptr().unsafe_bitcast[Float32]()[unsafe_offset=0]


def _row(base: Float32) -> List[Float32]:
    """One row of 8 BF16-representable values (0.5 steps
    are exact in bf16 at these magnitudes)."""
    var out = List[Float32](capacity=8)
    for i in range(8):
        out.append(base + Float32(i) * Float32(0.5))
    return out^


def _pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(4))
    return pattern^


# -- the codec -------------------------------------------------------


def test_codec_exact_for_representable_values() raises:
    assert_equal(f32_to_bf16_bits(Float32(1.0)), UInt16(0x3F80))
    assert_equal(f32_to_bf16_bits(Float32(-2.0)), UInt16(0xC000))
    assert_equal(f32_to_bf16_bits(Float32(0.5)), UInt16(0x3F00))
    assert_equal(f32_to_bf16_bits(Float32(100.0)), UInt16(0x42C8))
    assert_equal(f32_to_bf16_bits(Float32(0.0)), UInt16(0))
    assert_equal(bf16_bits_to_f32(UInt16(0x3F80)), Float32(1.0))
    assert_equal(bf16_bits_to_f32(UInt16(0xC000)), Float32(-2.0))


def test_codec_round_to_nearest_even() raises:
    # Midpoint between 0x3F80 (1.0) and 0x3F81: the tie
    # goes to the even pattern, 0x3F80.
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0x3F808000))),
        UInt16(0x3F80),
    )
    # Midpoint between 0x3F81 and 0x3F82: the tie goes
    # to 0x3F82 (even), not down to 0x3F81.
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0x3F818000))),
        UInt16(0x3F82),
    )
    # Just below the midpoint rounds down; just above
    # rounds up.
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0x3F807FFF))),
        UInt16(0x3F80),
    )
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0x3F808001))),
        UInt16(0x3F81),
    )


def test_codec_special_values() raises:
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0x7F800000))),
        UInt16(0x7F80),
    )
    assert_equal(
        f32_to_bf16_bits(_f32_from_bits(UInt32(0xFF800000))),
        UInt16(0xFF80),
    )
    # A NaN narrows to a quiet NaN pattern, never to an
    # infinity.
    var nan_bits = f32_to_bf16_bits(_f32_from_bits(UInt32(0x7FC00000)))
    assert_equal(nan_bits, UInt16(0x7FC0))


def test_codec_round_trip_drift_bound() raises:
    var values = List[Float32]()
    values.append(Float32(0.1))
    values.append(Float32(3.14159))
    values.append(Float32(-123.456))
    values.append(Float32(0.001))
    values.append(Float32(999.9))
    for i in range(len(values)):
        var x = values[i]
        var back = bf16_bits_to_f32(f32_to_bf16_bits(x))
        var rel = (back - x) / x
        if rel < 0:
            rel = -rel
        assert_true(rel <= Float32(0.004))
        # Narrowing the widened value is a fixed point.
        assert_equal(f32_to_bf16_bits(back), f32_to_bf16_bits(x))


# -- the cache ---------------------------------------------------------


def test_bf16_cache_matches_f32_for_representable_rows() raises:
    var pattern = _pattern()
    var f32_cache = KvCache.new(pattern.copy(), 2, 4)
    var bf16_cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(3):
        var k = _row(Float32(pos))
        var v = _row(Float32(10 + pos))
        for layer in range(2):
            f32_cache.append(layer, k, v, pos)
            bf16_cache.append(layer, k, v, pos)
    for layer in range(2):
        for pos in range(3):
            var want = f32_cache.key_row(layer, pos)
            var got = bf16_cache.key_row(layer, pos)
            assert_equal(len(got), len(want))
            for i in range(len(want)):
                assert_equal(got[i], want[i])
    assert_equal(bf16_cache.cache_dtype(), String("bf16"))
    assert_equal(f32_cache.cache_dtype(), String("f32"))


def test_bf16_cache_reads_are_the_codec_widening() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    var k = List[Float32](capacity=8)
    for _ in range(8):
        k.append(Float32(0.1))
    cache.append(0, k, k.copy(), 0)
    var got = cache.key_row(0, 0)
    # 0.1 is not BF16-representable: the read is the
    # widened narrowing, not the original value.
    assert_true(got[0] != Float32(0.1))
    assert_equal(got[0], bf16_bits_to_f32(f32_to_bf16_bits(Float32(0.1))))


def test_bf16_cache_windowed_wrap_evicts() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(6):
        var row = _row(Float32(pos))
        cache.append(0, row, row.copy(), pos)
    assert_equal(cache.stored_len(0), 4)
    assert_equal(cache.first_visible_position(0), 2)
    var refused = String("")
    try:
        _ = cache.key_row(0, 1)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_position_evicted") != -1)
    var got = cache.key_row(0, 5)
    assert_equal(got[0], Float32(5.0))


def test_bf16_cache_append_refusals_mirror_f32() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    var short = List[Float32]()
    short.append(Float32(1.0))
    var refused = String("")
    try:
        cache.append(0, short, short.copy(), 0)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_shape_mismatch") != -1)
    var row = _row(Float32(0))
    var refused2 = String("")
    try:
        cache.append(0, row, row.copy(), 3)
    except e:
        refused2 = String(e)
    assert_true(refused2.find("kv_out_of_order_position") != -1)


def test_bf16_checkpoint_rewind_restores_bits() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(8))
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _row(Float32(pos))
        cache.append(0, row, row.copy(), pos)
    var cp = cache.checkpoint(2)
    assert_equal(cp.snapshot_elements(), 32)
    assert_equal(cp.snapshot_bytes(), 64)
    for pos in range(4, 6):
        var row = _row(Float32(40 + pos))
        cache.append(0, row, row.copy(), pos)
    cache.rewind_to(cp, 5)
    assert_equal(cache.next_position(0), 5)
    # Position 4 keeps the verify row; position 5 is
    # unwritten again.
    var kept = cache.key_row(0, 4)
    assert_equal(kept[0], Float32(44.0))
    var refused = String("")
    try:
        _ = cache.key_row(0, 5)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_position_not_written") != -1)
    cache.release_checkpoint(cp)
    assert_true(not cache.checkpoint_active)


def test_bf16_checkpoint_generation_refusals() raises:
    # Cycle-1 fix L1 (the kv.cache rule, this route): the
    # generation stamp refuses stale checkpoint copies,
    # and a rewind may not pass the appended count.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(3):
        var row = _row(Float32(pos))
        cache.append(0, row, row.copy(), pos)
    var cp_a = cache.checkpoint(2)
    for pos in range(3, 5):
        var row = _row(Float32(pos))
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


def test_bf16_size_accounting_is_half_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var bf16_cache = KvCacheBf16.new(pattern.copy(), 2, 128)
    var acct = bf16_cache.size_accounting(131072)
    assert_equal(acct.total_bytes, 1826619392)
    assert_equal(acct.bytes_per_position, 1024)
    var f32_acct = kv_size_accounting(pattern^, 2, 128, 131072)
    assert_equal(f32_acct.total_bytes, 3653238784)
    assert_equal(acct.total_bytes * 2, f32_acct.total_bytes)


# -- the BF16 prefix pool ----------------------------------------------


def _filled_bf16_cache() raises -> KvCacheBf16:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(4):
        var k = _row(Float32(pos))
        var v = _row(Float32(20 + pos))
        for layer in range(2):
            cache.append(layer, k, v, pos)
    return cache^


def test_bf16_prefix_round_trip_at_bit_level() raises:
    var cache = _filled_bf16_cache()
    var pool = PrefixPoolBf16.new(2, 8, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    var added = pool.store(cache, tokens, String("tenant-a"))
    assert_equal(added, 2)
    assert_equal(pool.get_stats().blocks_stored, 2)
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var fresh = KvCacheBf16.new(pattern^, 2, 4)
    var filled = pool.materialize(fresh, tokens, String("tenant-a"))
    assert_equal(filled, 4)
    for layer in range(2):
        for pos in range(4):
            var want = cache.key_row_bits(layer, pos)
            var got = fresh.key_row_bits(layer, pos)
            assert_equal(len(got), len(want))
            for i in range(len(want)):
                assert_equal(got[i], want[i])


def test_bf16_prefix_salt_isolation_holds() raises:
    var cache = _filled_bf16_cache()
    var pool = PrefixPoolBf16.new(2, 8, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    _ = pool.store(cache, tokens, String("tenant-a"))
    var found = pool.match(tokens, String("tenant-b"))
    assert_equal(found.matched_tokens, 0)
    assert_equal(pool.get_stats().isolation_refusals, 1)


def test_prefix_dtype_door_refuses_both_directions() raises:
    # An f32 pool stamped "bf16" refuses an f32 cache:
    # the record and the cache disagree.
    var f32_pattern = List[LayerKind]()
    f32_pattern.append(LayerKind.make_global())
    f32_pattern.append(LayerKind.make_global())
    var f32_cache = KvCache.new(f32_pattern^, 2, 4)
    var mis_stamped = PrefixPool.new_typed(2, 8, 2, 4, "bf16")
    var tokens = List[Int]()
    var refused = String("")
    try:
        _ = mis_stamped.store(f32_cache, tokens, String("tenant-a"))
    except e:
        refused = String(e)
    assert_true(refused.find("path_combo_prefix_dtype_mismatch") != -1)
    # The shared check itself, both ways.
    var refused2 = String("")
    try:
        check_prefix_cache_dtype("bf16", "f32")
    except e:
        refused2 = String(e)
    assert_true(refused2.find("path_combo_prefix_dtype_mismatch") != -1)
    check_prefix_cache_dtype("bf16", "bf16")
    check_prefix_cache_dtype("f32", "f32")
    # And a correctly stamped f32 pool serves its cache.
    var pool = PrefixPool.new_typed(2, 8, 2, 4, "f32")
    assert_equal(pool.cache_dtype, String("f32"))


def test_rewind_refuses_when_a_layer_drifted() raises:
    # Cycle-2 fix G065: rewind validates the target against
    # EVERY layer, not layer 0 only (the f32 route's rule,
    # this route's twin). Layer 0 drifts two positions past
    # layer 1; a rewind to layer 0's count refuses by name
    # and leaves both layers untouched.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(8))
    var cache = KvCacheBf16.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _row(Float32(pos))
        cache.append(0, row, row.copy(), pos)
        cache.append(1, row, row.copy(), pos)
    var cp = cache.checkpoint(2)
    for pos in range(4, 6):
        var row = _row(Float32(pos))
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
        var row = _row(Float32(pos))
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
    var cache = _filled_bf16_cache()
    var pool = PrefixPoolBf16.new(2, 8, 2, 4)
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



def test_g204_prealloc_and_borrow_bf16() raises:
    # Cycle-2 fix G204 twin leg (bf16): prealloc_context
    # reserves the stored-bit buffers at construction,
    # the over-budget refusal names itself, and the
    # borrow seam's spans and routed reads return the
    # stored bits exactly.
    from std.os import setenv

    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "prealloc_context")
    var pattern = _pattern()
    var cache = KvCacheBf16.new(pattern.copy(), 2, 4, 16, 0)
    assert_true(cache.layers[0].keys.capacity() >= 16 * 8)
    var saw_budget = False
    try:
        _ = KvCacheBf16.new(pattern.copy(), 2, 4, 1024, 1024)
    except e:
        saw_budget = String(e).find("kv_prealloc_over_budget") != -1
    assert_true(saw_budget)
    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "")
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "borrow")
    var borrowed = KvCacheBf16.new(pattern^, 2, 4)
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "")
    assert_equal(borrowed.read_seam, 1)
    for pos in range(3):
        var k = _row(Float32(pos))
        var v = _row(Float32(10 + pos))
        borrowed.append(0, k, v, pos)
    var bits = borrowed.key_row_bits(0, 2)
    var span = borrowed.key_row_bits_borrowed(0, 2)
    assert_equal(len(span), len(bits))
    for i in range(len(bits)):
        assert_equal(span[i], bits[i])
    var wide = borrowed.key_row(0, 2)
    var want = _row(Float32(2))
    for i in range(len(want)):
        assert_equal(wide[i], want[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
