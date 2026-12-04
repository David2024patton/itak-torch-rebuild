# test_prefix_cache.mojo - Wave H5 proof for kv/prefix.
#
# CPU, synthetic small shapes. Row values come from the same
# position formula as test_kv_cache, computed HERE, never from
# the pool's own layout: a materialized row is proven when the
# value the formula predicts for that absolute position comes
# back out of the target cache, so a block landing in the wrong
# place, a cross-salt leak, or a diverged write touching shared
# rows fails loudly.
#
# Formula (exact small integers in f32, distinct per position):
#   k element i of position p: (p * 131 + i * 17 + 11) % 997
#   v element i of position p: (p * 57 + i * 29 + 3) % 991

from std.testing import TestSuite, assert_true, assert_equal

from kv.cache import KvCache, LayerKind
from kv.prefix import (
    FNV1A64_OFFSET,
    PREFIX_ROOT_PARENT,
    PrefixPool,
    prefix_block_hash,
    prefix_content_hash,
    prefix_salt_key,
)


comptime KV_HEADS = 2
comptime HEAD_DIM = 4
comptime ROW_LEN = KV_HEADS * HEAD_DIM


def _k_expected(position: Int, i: Int) -> Float32:
    return Float32((position * 131 + i * 17 + 11) % 997)


def _v_expected(position: Int, i: Int) -> Float32:
    return Float32((position * 57 + i * 29 + 3) % 991)


def _global_pattern(layers: Int) raises -> List[LayerKind]:
    var pattern = List[LayerKind](capacity=layers)
    for _ in range(layers):
        pattern.append(LayerKind.make_global())
    return pattern^


def _cache_with(positions: Int, layers: Int = 2) raises -> KvCache:
    """A cache holding `positions` formula rows on every layer."""
    var cache = KvCache.new(_global_pattern(layers), KV_HEADS, HEAD_DIM)
    for p in range(positions):
        var k = List[Float32](capacity=ROW_LEN)
        var v = List[Float32](capacity=ROW_LEN)
        for i in range(ROW_LEN):
            k.append(_k_expected(p, i))
            v.append(_v_expected(p, i))
        for layer in range(layers):
            cache.append(layer, k, v, p)
    return cache^


def _tokens(start: Int, count: Int) -> List[Int]:
    var out = List[Int](capacity=count)
    for i in range(count):
        out.append(start + i)
    return out^


def _assert_rows(cache: KvCache, layers: Int, positions: Int) raises:
    for layer in range(layers):
        for p in range(positions):
            var k = cache.key_row(layer, p)
            var v = cache.value_row(layer, p)
            assert_equal(len(k), ROW_LEN)
            assert_equal(len(v), ROW_LEN)
            for i in range(ROW_LEN):
                assert_equal(k[i], _k_expected(p, i))
                assert_equal(v[i], _v_expected(p, i))


def _refusal_name(callable_name: String, e: Error) -> Bool:
    return String(e).find(callable_name) != -1


# -- hashing -----------------------------------------------------------------


def test_hash_chain_properties() raises:
    var toks = _tokens(100, 8)
    var h1 = prefix_block_hash(PREFIX_ROOT_PARENT, String(""), toks, 0, 4)
    var h2 = prefix_block_hash(PREFIX_ROOT_PARENT, String(""), toks, 0, 4)
    assert_equal(h1, h2)
    # One token different: different identity.
    var other = _tokens(100, 8)
    other[2] = 777
    var h3 = prefix_block_hash(PREFIX_ROOT_PARENT, String(""), other, 0, 4)
    assert_true(h1 != h3, "a changed token must change the block hash")
    # Same tokens behind a different parent: different identity
    # (the chain is the prefix path, not the token bag).
    var h4 = prefix_block_hash(h1, String(""), toks, 4, 4)
    var h5 = prefix_block_hash(h3, String(""), toks, 4, 4)
    assert_true(h4 != h5, "a changed parent must change the block hash")
    # Same tokens and parent under a different salt: different
    # identity (the isolation mechanism itself).
    var h6 = prefix_block_hash(PREFIX_ROOT_PARENT, String("tenant-a"), toks, 0, 4)
    assert_true(h1 != h6, "a changed salt must change the block hash")
    # The salt-free partition keys to the bare offset basis.
    assert_equal(prefix_salt_key(String("")), FNV1A64_OFFSET)
    assert_true(
        prefix_salt_key(String("tenant-a")) != FNV1A64_OFFSET,
        "a named salt must key away from the default partition",
    )
    # The content chain is deterministic and parent-chained too.
    var c1 = prefix_content_hash(PREFIX_ROOT_PARENT, toks, 0, 4)
    var c2 = prefix_content_hash(PREFIX_ROOT_PARENT, toks, 0, 4)
    assert_equal(c1, c2)
    var c3 = prefix_content_hash(c1, toks, 4, 4)
    var c4 = prefix_content_hash(PREFIX_ROOT_PARENT, toks, 4, 4)
    assert_true(c3 != c4, "the content chain must chain on its parent")


# -- store / match / materialize ----------------------------------------------


def test_store_and_match_round_trip() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var cache = _cache_with(10)
    var toks = _tokens(100, 10)
    var added = pool.store(cache, toks, String(""))
    assert_equal(added, 2)
    assert_equal(pool.block_count(), 2)
    var m = pool.match(toks, String(""))
    assert_equal(m.matched_tokens, 8)
    assert_true(m.live, "a nonzero match must be live")
    pool.release(m)
    assert_true(not m.live, "release must consume the match")
    var miss = pool.match(_tokens(500, 10), String(""))
    assert_equal(miss.matched_tokens, 0)
    var stats = pool.get_stats()
    assert_equal(stats.lookups, 2)
    assert_equal(stats.hits, 1)
    assert_equal(stats.misses, 1)
    assert_equal(stats.blocks_stored, 2)


def test_materialize_byte_identical_and_empty_pool_noop() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var source = _cache_with(10)
    var toks = _tokens(100, 10)
    _ = pool.store(source, toks, String(""))
    # Materialize the pooled prefix, then finish the sequence
    # by hand: the result must equal a cache built purely by
    # appends, row for row (the off-path identity proof).
    var via_pool = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled = pool.materialize(via_pool, toks, String(""))
    assert_equal(filled, 8)
    for p in range(8, 10):
        var k = List[Float32](capacity=ROW_LEN)
        var v = List[Float32](capacity=ROW_LEN)
        for i in range(ROW_LEN):
            k.append(_k_expected(p, i))
            v.append(_v_expected(p, i))
        for layer in range(2):
            via_pool.append(layer, k, v, p)
    var direct = _cache_with(10)
    for layer in range(2):
        for p in range(10):
            var a_k = via_pool.key_row(layer, p)
            var b_k = direct.key_row(layer, p)
            var a_v = via_pool.value_row(layer, p)
            var b_v = direct.value_row(layer, p)
            for i in range(ROW_LEN):
                assert_equal(a_k[i], b_k[i])
                assert_equal(a_v[i], b_v[i])
    # An empty pool materializes nothing and leaves the target
    # untouched: the prefix path off is an exact no-op.
    var empty = PrefixPool.new(2, ROW_LEN, 4, 64)
    var untouched = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled0 = empty.materialize(untouched, toks, String(""))
    assert_equal(filled0, 0)
    assert_equal(untouched.next_position(0), 0)
    assert_equal(untouched.next_position(1), 0)


def test_partial_block_never_pooled() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var cache = _cache_with(6)
    var toks = _tokens(100, 6)
    var added = pool.store(cache, toks, String(""))
    assert_equal(added, 1)
    var m = pool.match(toks, String(""))
    assert_equal(m.matched_tokens, 4)
    pool.release(m)


def test_windowed_layer_round_trip() raises:
    var pattern = List[LayerKind](capacity=2)
    pattern.append(LayerKind.make_windowed(16))
    pattern.append(LayerKind.make_global())
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var source = KvCache.new(pattern.copy(), KV_HEADS, HEAD_DIM)
    for p in range(12):
        var k = List[Float32](capacity=ROW_LEN)
        var v = List[Float32](capacity=ROW_LEN)
        for i in range(ROW_LEN):
            k.append(_k_expected(p, i))
            v.append(_v_expected(p, i))
        for layer in range(2):
            source.append(layer, k, v, p)
    var toks = _tokens(100, 12)
    var added = pool.store(source, toks, String(""))
    assert_equal(added, 3)
    var target = KvCache.new(pattern^, KV_HEADS, HEAD_DIM)
    var filled = pool.materialize(target, toks, String(""))
    assert_equal(filled, 12)
    _assert_rows(target, 2, 12)


# -- isolation ------------------------------------------------------------------


def test_isolation_cross_salt_never_shares() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var cache = _cache_with(8)
    var toks = _tokens(100, 8)
    _ = pool.store(cache, toks, String("tenant-a"))
    # The same tokens under another salt: no share, and the
    # stop is named an isolation refusal in the stats.
    var m_b = pool.match(toks, String("tenant-b"))
    assert_equal(m_b.matched_tokens, 0)
    assert_true(
        pool.get_stats().isolation_refusals >= 1,
        "a cross-salt content match must count an isolation refusal",
    )
    # The salt-free default partition is isolated from a named
    # salt too: partitions never bleed in either direction.
    var m_free = pool.match(toks, String(""))
    assert_equal(m_free.matched_tokens, 0)
    # Materialize under the wrong salt fills nothing.
    var target = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled = pool.materialize(target, toks, String("tenant-b"))
    assert_equal(filled, 0)
    assert_equal(target.next_position(0), 0)
    # Under the storing salt, the prefix is fully there.
    var m_a = pool.match(toks, String("tenant-a"))
    assert_equal(m_a.matched_tokens, 8)
    pool.release(m_a)


# -- copy-on-write ----------------------------------------------------------------


def test_cow_divergence_keeps_shared_rows() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var toks_p = _tokens(100, 12)
    var a = _cache_with(12)
    var added_a = pool.store(a, toks_p, String(""))
    assert_equal(added_a, 3)
    # Session B shares the first two blocks, then diverges:
    # its token ids at positions 8..12 differ, so its third
    # block is a different identity and must be stored fresh,
    # while blocks 0 and 1 are shared, never duplicated.
    var toks_q = _tokens(100, 8)
    toks_q.append(555)
    toks_q.append(556)
    toks_q.append(557)
    toks_q.append(558)
    var b = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled = pool.materialize(b, toks_q, String(""))
    assert_equal(filled, 8)
    # B's own rows at the diverged positions are TOKEN-
    # dependent, not the position-only formula: if the pool
    # ever served A's rows for B's third block, the values
    # would come back as the plain formula and this test
    # would see it. (With the position-only formula on both
    # sides, A's rows and B's rows are identical and the
    # wrong-block serve is invisible.)
    for p in range(8, 12):
        var k = List[Float32](capacity=ROW_LEN)
        var v = List[Float32](capacity=ROW_LEN)
        for i in range(ROW_LEN):
            k.append(_k_expected(p, i) + Float32(toks_q[p]))
            v.append(_v_expected(p, i) + Float32(toks_q[p]))
        for layer in range(2):
            b.append(layer, k, v, p)
    var added_b = pool.store(b, toks_q, String(""))
    assert_equal(added_b, 1)
    assert_equal(pool.block_count(), 4)
    assert_equal(pool.get_stats().blocks_shared, 2)
    # A's pooled rows are untouched by B's divergence: a fresh
    # materialize of P still serves the formula rows exactly.
    var c = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled_c = pool.materialize(c, toks_p, String(""))
    assert_equal(filled_c, 12)
    _assert_rows(c, 2, 12)
    # And Q materializes in full under its own chain: the
    # shared prefix keeps the plain formula, and B's own
    # block serves the token-dependent rows B stored.
    var d = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled_d = pool.materialize(d, toks_q, String(""))
    assert_equal(filled_d, 12)
    _assert_rows(d, 2, 8)
    for layer in range(2):
        for p in range(8, 12):
            var k = d.key_row(layer, p)
            var v = d.value_row(layer, p)
            for i in range(ROW_LEN):
                assert_equal(k[i], _k_expected(p, i) + Float32(toks_q[p]))
                assert_equal(v[i], _v_expected(p, i) + Float32(toks_q[p]))


# -- eviction ---------------------------------------------------------------------


def test_eviction_lru() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 2, 3)
    var s1 = _tokens(1, 4)
    var c1 = _cache_with(4)
    _ = pool.store(c1, s1, String(""))
    assert_equal(pool.block_count(), 2)
    # Storing a second 2-block sequence past the cap evicts
    # the least recently touched unpinned block: s1's block 0,
    # which breaks s1's chain (a chained hash cannot serve a
    # prefix whose head is gone) but leaves s2 whole.
    var s2 = _tokens(9, 4)
    var c2 = _cache_with(4)
    _ = pool.store(c2, s2, String(""))
    assert_equal(pool.block_count(), 3)
    assert_equal(pool.get_stats().blocks_evicted, 1)
    var m2 = pool.match(s2, String(""))
    assert_equal(m2.matched_tokens, 4)
    pool.release(m2)
    var m1 = pool.match(s1, String(""))
    assert_equal(m1.matched_tokens, 0)


def test_pinned_blocks_never_evicted_and_pool_full() raises:
    var pool = PrefixPool.new(2, ROW_LEN, 2, 2)
    var s2 = _tokens(9, 4)
    var c2 = _cache_with(4)
    _ = pool.store(c2, s2, String(""))
    assert_equal(pool.block_count(), 2)
    # Pin both blocks with a live match: now nothing in the
    # pool is evictable, and a store that needs a slot refuses
    # BY NAME rather than evicting live state or growing.
    var m2 = pool.match(s2, String(""))
    assert_equal(m2.matched_tokens, 4)
    var s3 = _tokens(5, 4)
    var c3 = _cache_with(4)
    try:
        _ = pool.store(c3, s3, String(""))
        assert_true(False, "store past a fully pinned pool must refuse")
    except e:
        assert_true(
            _refusal_name("prefix_pool_full", e),
            "the refusal must be prefix_pool_full",
        )
    assert_equal(pool.block_count(), 2)
    assert_equal(pool.get_stats().blocks_evicted, 0)
    pool.release(m2)
    # After release the same store completes, evicting the
    # now-unpinned s2 blocks.
    _ = pool.store(c3, s3, String(""))
    var m3 = pool.match(s3, String(""))
    assert_equal(m3.matched_tokens, 4)
    pool.release(m3)
    var m2b = pool.match(s2, String(""))
    assert_equal(m2b.matched_tokens, 0)


# -- refusals ---------------------------------------------------------------------


def test_refusals_by_name() raises:
    try:
        _ = PrefixPool.new(0, ROW_LEN, 4, 4)
        assert_true(False, "zero layers must refuse")
    except e:
        assert_true(_refusal_name("prefix_zero_dimension", e))
    try:
        _ = PrefixPool.new(2, ROW_LEN, 0, 4)
        assert_true(False, "zero block tokens must refuse")
    except e:
        assert_true(_refusal_name("prefix_zero_dimension", e))
    try:
        _ = PrefixPool.new(2, ROW_LEN, 4, 0)
        assert_true(False, "zero max blocks must refuse")
    except e:
        assert_true(_refusal_name("prefix_zero_dimension", e))

    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    # Geometry: a cache whose row_len disagrees with the pool.
    var narrow = KvCache.new(_global_pattern(2), 1, HEAD_DIM)
    try:
        _ = pool.store(narrow, _tokens(1, 0), String(""))
        assert_true(False, "a narrow cache must refuse at store")
    except e:
        assert_true(_refusal_name("prefix_shape_mismatch", e))
    # Token list shorter than the appended count.
    var cache = _cache_with(8)
    try:
        _ = pool.store(cache, _tokens(100, 7), String(""))
        assert_true(False, "a short token list must refuse")
    except e:
        assert_true(_refusal_name("prefix_shape_mismatch", e))
    # Layer drift: layer 0 appended, layer 1 not.
    var drifted = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var k = List[Float32](capacity=ROW_LEN)
    var v = List[Float32](capacity=ROW_LEN)
    for i in range(ROW_LEN):
        k.append(_k_expected(0, i))
        v.append(_v_expected(0, i))
    drifted.append(0, k, v, 0)
    try:
        _ = pool.store(drifted, _tokens(100, 1), String(""))
        assert_true(False, "drifted layers must refuse")
    except e:
        assert_true(_refusal_name("prefix_layer_drift", e))
    # Materialize into a cache that already holds positions.
    _ = pool.store(cache, _tokens(100, 8), String(""))
    var nonempty = _cache_with(4)
    try:
        _ = pool.materialize(nonempty, _tokens(100, 8), String(""))
        assert_true(False, "a non-empty target must refuse")
    except e:
        assert_true(_refusal_name("prefix_target_not_empty", e))
    # Releasing a match that was never live.
    var zero = pool.match(_tokens(900, 8), String(""))
    assert_equal(zero.matched_tokens, 0)
    try:
        pool.release(zero)
        assert_true(False, "releasing a dead match must refuse")
    except e:
        assert_true(_refusal_name("prefix_match_not_live", e))


def test_materialize_counts_cow_per_matched_block() raises:
    # Cycle-2 fix G168: with no other live match, a store
    # followed by a materialize counts one copy-on-write
    # copy per matched block: the shared-at-match record
    # is captured in match() (post-pin refcount above the
    # pool hold), not read back at materialize time.
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var cache = _cache_with(8)
    var tokens = _tokens(0, 8)
    _ = pool.store(cache, tokens, String("tenant-a"))
    var fresh = KvCache.new(_global_pattern(2), KV_HEADS, HEAD_DIM)
    var filled = pool.materialize(fresh, tokens, String("tenant-a"))
    assert_equal(filled, 8)
    assert_equal(pool.get_stats().cow_copies, 2)


def test_store_refusal_midway_leaves_pool_unchanged() raises:
    # Cycle-2 fix G165 (site 3): store is two-phase. The
    # second block's stored tokens are tampered with
    # after the first store, so re-storing the same
    # prefix plans block 1 as a share and then refuses
    # on block 2's verification: the pool (blocks,
    # touches, stats) must be exactly as before the call.
    var pool = PrefixPool.new(2, ROW_LEN, 4, 64)
    var cache = _cache_with(8)
    var tokens = _tokens(0, 8)
    _ = pool.store(cache, tokens, String("tenant-a"))
    assert_equal(len(pool.blocks), 2)
    var touch0 = pool.blocks[0].last_touch
    var touch1 = pool.blocks[1].last_touch
    var shared_before = pool.get_stats().blocks_shared
    var stored_before = pool.get_stats().blocks_stored
    for i in range(len(pool.blocks)):
        if pool.blocks[i].tokens[0] == 4:
            pool.blocks[i].tokens[0] = 999
    var refused = String("")
    try:
        _ = pool.store(cache, tokens, String("tenant-a"))
    except e:
        refused = String(e)
    assert_true(
        refused.find("prefix_hash_collision") != -1,
        "tampered second block refuses as prefix_hash_collision",
    )
    assert_equal(len(pool.blocks), 2)
    assert_equal(pool.blocks[0].last_touch, touch0)
    assert_equal(pool.blocks[1].last_touch, touch1)
    assert_equal(pool.get_stats().blocks_shared, shared_before)
    assert_equal(pool.get_stats().blocks_stored, stored_before)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
