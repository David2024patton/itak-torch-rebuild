# test_gpu_span_pool.mojo - host proof for the G156
# RoPE span pool resolver (cycle-2 fix G156).
#
# The ring itself serves device buffers and its
# behavioral proof is the Wave P1 card re-run named
# card-owed in the fix report; what a host run can pin
# is the knob's resolution surface: per_call standing
# default, ring4 accepted, any other spelling refused
# by name, and the span contents definition both
# routes write (rope_span_position).

from std.os import setenv
from std.testing import TestSuite, assert_equal, assert_true

from gpu.context import resolve_rope_span_pool, rope_span_position


def test_span_pool_resolution() raises:
    _ = setenv("MOJO_ENGINE_ROPE_SPAN_POOL", "")
    assert_equal(resolve_rope_span_pool(), String("per_call"))
    _ = setenv("MOJO_ENGINE_ROPE_SPAN_POOL", "per_call")
    assert_equal(resolve_rope_span_pool(), String("per_call"))
    _ = setenv("MOJO_ENGINE_ROPE_SPAN_POOL", "ring4")
    assert_equal(resolve_rope_span_pool(), String("ring4"))
    _ = setenv("MOJO_ENGINE_ROPE_SPAN_POOL", "ring8")
    var saw = False
    try:
        _ = resolve_rope_span_pool()
    except e:
        saw = String(e).find("MOJO_ENGINE_ROPE_SPAN_POOL") != -1
    assert_true(saw, "bad span pool spelling refuses by name")
    _ = setenv("MOJO_ENGINE_ROPE_SPAN_POOL", "")


def test_span_contents_definition() raises:
    # Entry v of a span starting at 100 with 2 vectors
    # per batch row: rows advance every 2 entries.
    assert_equal(rope_span_position(100, 0, 2), 100)
    assert_equal(rope_span_position(100, 1, 2), 100)
    assert_equal(rope_span_position(100, 2, 2), 101)
    assert_equal(rope_span_position(100, 5, 2), 102)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
