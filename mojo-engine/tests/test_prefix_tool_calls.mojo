# test_prefix_tool_calls.mojo - Wave H5 proof for
# kv/tool_calls.
#
# The whole point of the cache is byte fidelity: the stored
# payload must come back EXACTLY as recorded, including the
# spacing and key order a client's re-serialization would
# change. Every payload assertion here is a byte-for-byte
# string equality against the recorded literal.

from std.testing import TestSuite, assert_true, assert_equal

from kv.tool_calls import ToolCallCache


def test_record_and_lookup_verbatim() raises:
    var cache = ToolCallCache.new(4)
    # The shape that motivates the cache: irregular spacing
    # and a key order no canonical serializer would keep.
    var payload = String('{"b": 1,  "a": [1,2], "z": {"y":  2}}')
    cache.record(String("call_1"), payload)
    var hit = cache.lookup(String("call_1"))
    assert_true(hit.found, "a recorded id must be found")
    assert_equal(hit.payload, payload)
    assert_equal(cache.hits, 1)
    assert_equal(cache.misses, 0)
    assert_equal(cache.size(), 1)


def test_miss_returns_not_found() raises:
    var cache = ToolCallCache.new(4)
    cache.record(String("call_1"), String("{}"))
    var miss = cache.lookup(String("call_unknown"))
    assert_true(not miss.found, "an unrecorded id must miss")
    assert_equal(miss.payload, String(""))
    assert_equal(cache.misses, 1)
    assert_equal(cache.hits, 0)


def test_fifo_eviction_at_cap() raises:
    var cache = ToolCallCache.new(3)
    cache.record(String("a"), String("A"))
    cache.record(String("b"), String("B"))
    cache.record(String("c"), String("C"))
    cache.record(String("d"), String("D"))
    assert_equal(cache.size(), 3)
    assert_equal(cache.evictions, 1)
    # The oldest id is gone; the rest are verbatim.
    var gone = cache.lookup(String("a"))
    assert_true(not gone.found, "the oldest id must be evicted first")
    var kept = cache.lookup(String("d"))
    assert_true(kept.found)
    assert_equal(kept.payload, String("D"))
    var kept_b = cache.lookup(String("b"))
    assert_true(kept_b.found)
    assert_equal(kept_b.payload, String("B"))


def test_rerecord_updates_in_place() raises:
    var cache = ToolCallCache.new(3)
    cache.record(String("a"), String("A1"))
    cache.record(String("b"), String("B"))
    cache.record(String("a"), String("A2"))
    assert_equal(cache.size(), 2)
    var hit = cache.lookup(String("a"))
    assert_true(hit.found)
    assert_equal(hit.payload, String("A2"))
    # The update kept a's FIFO position: filling the cache
    # evicts a (the oldest) before b.
    cache.record(String("c"), String("C"))
    cache.record(String("d"), String("D"))
    var evicted = cache.lookup(String("a"))
    assert_true(not evicted.found, "the updated id keeps its FIFO age")
    var b = cache.lookup(String("b"))
    assert_true(b.found)


def test_zero_cap_refuses_by_name() raises:
    try:
        _ = ToolCallCache.new(0)
        assert_true(False, "a zero cap must refuse")
    except e:
        assert_true(
            String(e).find("prefix_zero_dimension") != -1,
            "the refusal must be prefix_zero_dimension",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
