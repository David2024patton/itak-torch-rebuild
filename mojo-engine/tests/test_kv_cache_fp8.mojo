# test_kv_cache_fp8.mojo - the FP8 cache storage
# route's host proofs (Pathways Stage 3, 2026-12-02):
# the E4M3 codec's exact grid values and
# round-to-nearest-even, its measured round-trip error
# distribution at KV-like ranges, the per-head scale
# layout's boundary behavior (block max at a head
# boundary, zero block, subnormal-scale block,
# NaN / Inf elements, saturation), the host cache's
# behavior parity with the f32 cache (reads are the
# codec's own widening), windowed wrap, checkpoint /
# rewind restoring codes AND scales, the honest byte
# accounting at Glimmer geometry (elements + scales),
# append_stored exactness, and the FP8 prefix pool
# (round trip at stored level, salt isolation, and the
# dtype door's path_combo_prefix_dtype_mismatch
# refusal in both directions).
#
# Device-side agreement (the device kernels call this
# same codec) and the card golden gate against the
# route's own frozen record are card-window proofs,
# named in the stage filing; nothing here needs a
# device.

from std.testing import TestSuite, assert_equal, assert_true

from kv.cache import KvCache, LayerKind, glimmer_layer_pattern
from kv.cache_fp8 import (
    KvCacheFp8,
    PrefixPoolFp8,
    device_fp8_bytes_per_position,
    f32_to_fp8_code,
    fp8_block_max_abs,
    fp8_block_scale,
    fp8_code_to_f32,
    fp8_decode_grid,
    fp8_encode_ratio,
    fp8_scale_bytes_per_position,
    fp8_scales_per_row,
    kv_fp8_scale_bytes,
    kv_fp8_total_bytes,
    narrow_row_fp8,
    widen_row_fp8,
)
from kv.prefix import (
    FNV1A64_OFFSET,
    FNV1A64_PRIME,
    PrefixPool,
    check_prefix_cache_dtype,
)


def _f32_from_bits(bits: UInt32) -> Float32:
    var tmp = List[UInt32](capacity=1)
    tmp.append(bits)
    return tmp.unsafe_ptr().unsafe_bitcast[Float32]()[unsafe_offset=0]


def _is_nan(x: Float32) -> Bool:
    var tmp = List[Float32](capacity=1)
    tmp.append(x)
    var mag = tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[
        unsafe_offset=0
    ] & UInt32(0x7FFFFFFF)
    return mag > UInt32(0x7F800000)


def _close(got: Float32, want: Float32) -> Bool:
    var d = got - want
    if d < 0:
        d = -d
    var scale = want if want >= 0 else -want
    if scale < 1:
        scale = Float32(1)
    return d <= scale * Float32(0.000001)


def _const_row(value: Float32) -> List[Float32]:
    var out = List[Float32](capacity=8)
    for _ in range(8):
        out.append(value)
    return out^


def _pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(4))
    return pattern^


# -- the codec: grid, rounding, special values -------------------------


def test_codec_grid_values_are_exact() raises:
    assert_equal(fp8_decode_grid(UInt8(0x00)), Float32(0.0))
    assert_equal(fp8_decode_grid(UInt8(0x38)), Float32(1.0))
    assert_equal(fp8_decode_grid(UInt8(0x3C)), Float32(1.5))
    assert_equal(fp8_decode_grid(UInt8(0x40)), Float32(2.0))
    assert_equal(fp8_decode_grid(UInt8(0x7E)), Float32(448.0))
    assert_equal(fp8_decode_grid(UInt8(0xB8)), Float32(-1.0))
    # Subnormals: code 1 is 2^-9, code 8 is the min
    # normal 2^-6.
    assert_equal(fp8_decode_grid(UInt8(0x01)), Float32(0.001953125))
    assert_equal(fp8_decode_grid(UInt8(0x08)), Float32(0.015625))
    # Every non-NaN code decodes and re-encodes to
    # itself at scale 1 (the grid is a fixed point).
    for c in range(256):
        var code = UInt8(c)
        if code == UInt8(0x7F) or code == UInt8(0xFF):
            continue
        assert_equal(fp8_encode_ratio(fp8_decode_grid(code)), code)


def test_codec_round_to_nearest_even() raises:
    assert_equal(fp8_encode_ratio(Float32(1.0)), UInt8(0x38))
    # Midpoint between 1.0 (m=0) and 1.125 (m=1): the
    # tie goes to the even pattern, 0x38.
    assert_equal(fp8_encode_ratio(Float32(1.0625)), UInt8(0x38))
    # Midpoint between 1.125 (m=1) and 1.25 (m=2): the
    # tie goes to 0x3A (even), not down to 0x39.
    assert_equal(fp8_encode_ratio(Float32(1.1875)), UInt8(0x3A))
    # Just above the 1.0/1.125 midpoint rounds up.
    assert_equal(fp8_encode_ratio(Float32(1.1)), UInt8(0x39))
    # Subnormal ties: half of the smallest step (2^-10)
    # ties to even zero; 1.5 steps (3 x 2^-10) ties to
    # the even code 2.
    assert_equal(
        fp8_encode_ratio(Float32(0.0009765625)), UInt8(0x00)
    )
    assert_equal(
        fp8_encode_ratio(Float32(0.0029296875)), UInt8(0x02)
    )
    # A mantissa carry at the top of a binade moves to
    # the next binade's min code.
    assert_equal(fp8_encode_ratio(Float32(1.97)), UInt8(0x40))


def test_codec_special_values() raises:
    # Saturation: past the max finite ratio the code is
    # the max code, sign kept; infinities saturate too.
    assert_equal(fp8_encode_ratio(Float32(500.0)), UInt8(0x7E))
    assert_equal(fp8_encode_ratio(Float32(-500.0)), UInt8(0xFE))
    assert_equal(fp8_encode_ratio(Float32(448.0)), UInt8(0x7E))
    assert_equal(
        fp8_encode_ratio(_f32_from_bits(UInt32(0x7F800000))),
        UInt8(0x7E),
    )
    # NaN takes the NaN code under any scale and widens
    # back to a quiet NaN.
    var nan = _f32_from_bits(UInt32(0x7FC00000))
    assert_equal(f32_to_fp8_code(nan, Float32(1.0)), UInt8(0x7F))
    assert_equal(f32_to_fp8_code(nan, Float32(0.0)), UInt8(0x7F))
    assert_true(_is_nan(fp8_code_to_f32(UInt8(0x7F), Float32(1.0))))
    assert_true(_is_nan(fp8_code_to_f32(UInt8(0x7F), Float32(0.0))))
    # Zero under a zero scale is the zero code and
    # widens to zero.
    assert_equal(f32_to_fp8_code(Float32(0.0), Float32(0.0)), UInt8(0))
    assert_equal(fp8_code_to_f32(UInt8(0), Float32(0.0)), Float32(0.0))
    # An infinity under a finite scale saturates to the
    # max code.
    assert_equal(
        f32_to_fp8_code(_f32_from_bits(UInt32(0x7F800000)), Float32(2.0)),
        UInt8(0x7E),
    )


def test_codec_round_trip_error_distribution() raises:
    # 64 blocks at Glimmer head geometry (128 elements):
    # block maxima cycle through KV-like ranges with
    # K-like outlier blocks every third block; elements
    # spread below the max by a fixed LCG sequence. The
    # measured distribution is printed for the filing;
    # the assertions hold the grid's guarantee (worst
    # relative error at most half a step, 1/16, for
    # elements at or above 1% of their block max) and a
    # typical bound the probe's figures sit well under.
    var state = UInt32(0x12345678)
    var worst = Float32(0)
    var total = Float64(0)
    var count = 0
    for b in range(64):
        var maxmag = Float32(0.5) * Float32(b % 8 + 1)
        if b % 3 == 0:
            maxmag = Float32(20.0)
        var row = List[Float32](capacity=128)
        for i in range(128):
            state = state * UInt32(1664525) + UInt32(1013904223)
            var u = Float32(Int(state >> 8)) / Float32(16777216.0)
            var x = (u * Float32(2) - Float32(1)) * maxmag
            if i == 0:
                x = maxmag
            row.append(x)
        var narrowed = narrow_row_fp8(row, 128)
        var back = widen_row_fp8(narrowed[0], narrowed[1], 128)
        for i in range(128):
            var x = row[i]
            var ax = x if x >= 0 else -x
            if ax < maxmag * Float32(0.01):
                continue
            var err = back[i] - x
            if err < 0:
                err = -err
            var rel = err / ax
            if rel > worst:
                worst = rel
            total += Float64(rel)
            count += 1
    assert_true(count > 4000)
    var mean = Float32(total / Float64(count))
    print(
        "fp8 round-trip over "
        + String(count)
        + " significant elements: worst rel err "
        + String(worst)
        + ", mean rel err "
        + String(mean)
    )
    assert_true(worst <= Float32(0.0625))
    assert_true(mean <= Float32(0.03))


# -- the scale layout's boundary behavior ------------------------------


def test_scale_layout_block_max_at_head_boundary() raises:
    # head_dim 4, two heads: head 0's max sits at its
    # LAST element, head 1's max is 16x smaller. Under
    # the per-head layout each head's max lands on the
    # max code under its own scale; under a per-row
    # scale head 1's max would land near code 0x3E's
    # neighbourhood instead (16x below the top).
    var row = List[Float32](capacity=8)
    for v in [
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(4.0),
        Float32(0.25),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    ]:
        row.append(v)
    var narrowed = narrow_row_fp8(row, 4)
    assert_equal(len(narrowed[1]), 2)
    assert_equal(narrowed[1][0], Float32(4.0) / Float32(448.0))
    assert_equal(narrowed[1][1], Float32(0.25) / Float32(448.0))
    assert_equal(narrowed[0][3], UInt8(0x7E))
    assert_equal(narrowed[0][4], UInt8(0x7E))
    # The block max runs per head: head 1's max ignores
    # head 0's 4.0 entirely.
    assert_equal(fp8_block_max_abs(row, 4, 4), Float32(0.25))
    assert_equal(fp8_block_max_abs(row, 0, 4), Float32(4.0))


def test_scale_layout_zero_and_tiny_blocks() raises:
    # An all-zero block stores scale 0 and zero codes,
    # and widens back to zeros.
    var zeros = List[Float32](capacity=4)
    for _ in range(4):
        zeros.append(Float32(0.0))
    var zn = narrow_row_fp8(zeros, 4)
    assert_equal(zn[1][0], Float32(0.0))
    for i in range(4):
        assert_equal(zn[0][i], UInt8(0))
    var zw = widen_row_fp8(zn[0], zn[1], 4)
    for i in range(4):
        assert_equal(zw[i], Float32(0.0))
    # A block of F32 subnormals: max/448 underflows, so
    # the scale is the max itself and the block still
    # round-trips proportionally (the max element is
    # exact: ratio 1.0 under its own scale).
    var tiny = _f32_from_bits(UInt32(1))
    assert_equal(fp8_block_scale(tiny), tiny)
    var trow = List[Float32](capacity=4)
    trow.append(tiny)
    trow.append(tiny)
    trow.append(Float32(0.0))
    trow.append(Float32(0.0))
    var tn = narrow_row_fp8(trow, 4)
    assert_equal(tn[1][0], tiny)
    assert_equal(tn[0][0], UInt8(0x38))
    var tw = widen_row_fp8(tn[0], tn[1], 4)
    assert_equal(tw[0], tiny)


def test_scale_layout_nonfinite_elements_do_not_poison() raises:
    # One block: a finite max, a NaN, +Inf, -Inf. The
    # block max runs over finite magnitudes only, so
    # the scale is the finite max's; the NaN takes its
    # code, the infinities saturate.
    var row = List[Float32](capacity=4)
    row.append(Float32(1.0))
    row.append(_f32_from_bits(UInt32(0x7FC00000)))
    row.append(_f32_from_bits(UInt32(0x7F800000)))
    row.append(_f32_from_bits(UInt32(0xFF800000)))
    var narrowed = narrow_row_fp8(row, 4)
    assert_equal(narrowed[1][0], Float32(1.0) / Float32(448.0))
    assert_equal(narrowed[0][0], UInt8(0x7E))
    assert_equal(narrowed[0][1], UInt8(0x7F))
    assert_equal(narrowed[0][2], UInt8(0x7E))
    assert_equal(narrowed[0][3], UInt8(0xFE))
    var back = widen_row_fp8(narrowed[0], narrowed[1], 4)
    assert_true(_close(back[0], Float32(1.0)))
    assert_true(_is_nan(back[1]))
    assert_true(_close(back[2], Float32(1.0)))
    assert_true(_close(back[3], Float32(-1.0)))


# -- the cache -----------------------------------------------------------


def test_fp8_cache_reads_are_the_codec_widening() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    var row = List[Float32](capacity=8)
    for _ in range(8):
        row.append(Float32(0.1))
    cache.append(0, row, row.copy(), 0)
    var got = cache.key_row(0, 0)
    var narrowed = narrow_row_fp8(row, 4)
    var expect = widen_row_fp8(narrowed[0], narrowed[1], 4)
    # 0.1 under a block scale of 0.1/448 lands on the
    # max code and widens to 448 x (0.1/448): the read
    # is the codec's widening of the stored form, bit
    # for bit, not the original row.
    for i in range(8):
        assert_equal(got[i], expect[i])
    assert_equal(cache.cache_dtype(), String("fp8"))


def test_fp8_cache_exact_for_grid_values() raises:
    # Rows whose values sit exactly on the grid under
    # their block scale read back exactly: head 0 at
    # scale 1 (448, 224, 112, 56 are all grid values),
    # head 1 all zeros at scale 0.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    var row = List[Float32](capacity=8)
    for v in [
        Float32(448.0),
        Float32(224.0),
        Float32(112.0),
        Float32(56.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    ]:
        row.append(v)
    cache.append(0, row, row.copy(), 0)
    var got = cache.key_row(0, 0)
    for i in range(8):
        assert_equal(got[i], row[i])
    # The per-head read agrees with the row read.
    var head0 = cache.key(0, 0, 0)
    for i in range(4):
        assert_equal(head0[i], row[i])


def test_fp8_cache_windowed_wrap_evicts() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    for pos in range(6):
        var row = _const_row(Float32(pos + 1))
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
    assert_true(_close(got[0], Float32(6.0)))


def test_fp8_cache_append_refusals_mirror_f32() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    var short = List[Float32]()
    short.append(Float32(1.0))
    var refused = String("")
    try:
        cache.append(0, short, short.copy(), 0)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_shape_mismatch") != -1)
    var row = _const_row(Float32(1.0))
    var refused2 = String("")
    try:
        cache.append(0, row, row.copy(), 3)
    except e:
        refused2 = String(e)
    assert_true(refused2.find("kv_out_of_order_position") != -1)
    # append_stored validates the scale row's shape by
    # the same name.
    var narrowed = narrow_row_fp8(row, 4)
    var bad_scales = List[Float32]()
    bad_scales.append(Float32(1.0))
    var refused3 = String("")
    try:
        cache.append_stored(
            0, narrowed[0], bad_scales, narrowed[0].copy(), bad_scales.copy(), 0
        )
    except e:
        refused3 = String(e)
    assert_true(refused3.find("kv_shape_mismatch") != -1)


def test_fp8_append_stored_places_rows_exactly() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    var row = List[Float32](capacity=8)
    for v in [
        Float32(0.3),
        Float32(-1.7),
        Float32(12.5),
        Float32(0.0),
        Float32(99.0),
        Float32(3.25),
        Float32(-0.5),
        Float32(7.0),
    ]:
        row.append(v)
    var narrowed = narrow_row_fp8(row, 4)
    cache.append_stored(
        0, narrowed[0], narrowed[1], narrowed[0].copy(), narrowed[1].copy(), 0
    )
    var codes = cache.key_row_codes(0, 0)
    var scales = cache.key_row_scales(0, 0)
    for i in range(8):
        assert_equal(codes[i], narrowed[0][i])
    for h in range(2):
        assert_equal(scales[h], narrowed[1][h])
    var got = cache.key_row(0, 0)
    var expect = widen_row_fp8(narrowed[0], narrowed[1], 4)
    for i in range(8):
        assert_equal(got[i], expect[i])


def test_fp8_checkpoint_rewind_restores_codes_and_scales() raises:
    # Windowed(4): the verify block overwrites slots 0
    # and 1 (positions 4 and 5) with rows whose scales
    # differ wildly from the originals'; the rewind
    # must restore codes AND scales, or the restored
    # rows would widen under the block's scales.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _const_row(Float32(pos + 1))
        cache.append(0, row, row.copy(), pos)
    var want_codes = cache.key_row_codes(0, 0)
    var want_scales = cache.key_row_scales(0, 0)
    var want_row = cache.key_row(0, 0)
    var cp = cache.checkpoint(2)
    assert_equal(cp.snapshot_elements(), 32)
    assert_equal(cp.snapshot_scale_count(), 8)
    assert_equal(cp.snapshot_bytes(), 64)
    for pos in range(4, 6):
        var row = _const_row(Float32(4000 + pos))
        cache.append(0, row, row.copy(), pos)
    cache.rewind_to(cp, 4)
    assert_equal(cache.next_position(0), 4)
    var got_codes = cache.key_row_codes(0, 0)
    var got_scales = cache.key_row_scales(0, 0)
    var got_row = cache.key_row(0, 0)
    for i in range(8):
        assert_equal(got_codes[i], want_codes[i])
        assert_equal(got_row[i], want_row[i])
    for h in range(2):
        assert_equal(got_scales[h], want_scales[h])
    var refused = String("")
    try:
        _ = cache.key_row(0, 4)
    except e:
        refused = String(e)
    assert_true(refused.find("kv_position_not_written") != -1)
    cache.release_checkpoint(cp)
    assert_true(not cache.checkpoint_active)


def test_fp8_checkpoint_generation_refusals() raises:
    # Cycle-1 fix L1 (the kv.cache rule, this route): the
    # generation stamp refuses stale checkpoint copies,
    # and a rewind may not pass the appended count.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    for pos in range(3):
        var row = _const_row(Float32(pos + 1))
        cache.append(0, row, row.copy(), pos)
    var cp_a = cache.checkpoint(2)
    for pos in range(3, 5):
        var row = _const_row(Float32(pos + 1))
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


def test_fp8_accounting_at_glimmer_geometry() raises:
    var pattern = glimmer_layer_pattern()
    var cache = KvCacheFp8.new(pattern.copy(), 2, 128)
    var acct = cache.size_accounting(131072)
    # Element bytes through the one definition: the
    # filed cache line, asserted.
    assert_equal(acct.total_bytes, 913309696)
    assert_equal(acct.bytes_per_position, 512)
    # Scale side data priced honestly, and the total
    # the reservation must carry.
    assert_equal(cache.scale_bytes(131072), 28540928)
    assert_equal(cache.total_bytes(131072), 941850624)
    assert_equal(
        kv_fp8_scale_bytes(pattern.copy(), 2, 128, 131072), 28540928
    )
    assert_equal(
        kv_fp8_total_bytes(pattern.copy(), 2, 128, 131072), 941850624
    )
    assert_equal(fp8_scales_per_row(2), 2)
    assert_equal(fp8_scale_bytes_per_position(2), 16)
    assert_equal(device_fp8_bytes_per_position(256, 2), 528)


# -- the FP8 prefix pool -------------------------------------------------


def _filled_fp8_cache() raises -> KvCacheFp8:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    for pos in range(4):
        var k = List[Float32](capacity=8)
        var v = List[Float32](capacity=8)
        for i in range(8):
            k.append(Float32(pos) + Float32(i) * Float32(0.3))
            v.append(Float32(20 + pos) + Float32(i) * Float32(0.7))
        for layer in range(2):
            cache.append(layer, k, v, pos)
    return cache^


def test_fp8_prefix_round_trip_at_stored_level() raises:
    var cache = _filled_fp8_cache()
    var pool = PrefixPoolFp8.new(2, 8, 2, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    var added = pool.store(cache, tokens, String("tenant-a"))
    assert_equal(added, 2)
    assert_equal(pool.get_stats().blocks_stored, 2)
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_global())
    var fresh = KvCacheFp8.new(pattern^, 2, 4)
    var filled = pool.materialize(fresh, tokens, String("tenant-a"))
    assert_equal(filled, 4)
    for layer in range(2):
        for pos in range(4):
            var want_codes = cache.key_row_codes(layer, pos)
            var got_codes = fresh.key_row_codes(layer, pos)
            var want_scales = cache.key_row_scales(layer, pos)
            var got_scales = fresh.key_row_scales(layer, pos)
            for i in range(8):
                assert_equal(got_codes[i], want_codes[i])
            for h in range(2):
                assert_equal(got_scales[h], want_scales[h])
            var want_row = cache.key_row(layer, pos)
            var got_row = fresh.key_row(layer, pos)
            for i in range(8):
                assert_equal(got_row[i], want_row[i])


def test_fp8_prefix_salt_isolation_holds() raises:
    var cache = _filled_fp8_cache()
    var pool = PrefixPoolFp8.new(2, 8, 2, 2, 4)
    var tokens = List[Int]()
    for t in [10, 11, 12, 13]:
        tokens.append(t)
    _ = pool.store(cache, tokens, String("tenant-a"))
    var found = pool.match(tokens, String("tenant-b"))
    assert_equal(found.matched_tokens, 0)
    assert_equal(pool.get_stats().isolation_refusals, 1)


def test_fp8_prefix_dtype_door_refuses_both_directions() raises:
    # The shared check itself, both ways and against
    # the other built route.
    var refused = String("")
    try:
        check_prefix_cache_dtype("fp8", "f32")
    except e:
        refused = String(e)
    assert_true(refused.find("path_combo_prefix_dtype_mismatch") != -1)
    var refused2 = String("")
    try:
        check_prefix_cache_dtype("f32", "fp8")
    except e:
        refused2 = String(e)
    assert_true(refused2.find("path_combo_prefix_dtype_mismatch") != -1)
    var refused3 = String("")
    try:
        check_prefix_cache_dtype("fp8", "bf16")
    except e:
        refused3 = String(e)
    assert_true(refused3.find("path_combo_prefix_dtype_mismatch") != -1)
    check_prefix_cache_dtype("fp8", "fp8")
    # An f32 pool stamped "fp8" refuses an f32 cache:
    # the record and the cache disagree.
    var f32_pattern = List[LayerKind]()
    f32_pattern.append(LayerKind.make_global())
    f32_pattern.append(LayerKind.make_global())
    var f32_cache = KvCache.new(f32_pattern^, 2, 4)
    var mis_stamped = PrefixPool.new_typed(2, 8, 2, 4, "fp8")
    var tokens = List[Int]()
    var refused4 = String("")
    try:
        _ = mis_stamped.store(f32_cache, tokens, String("tenant-a"))
    except e:
        refused4 = String(e)
    assert_true(refused4.find("path_combo_prefix_dtype_mismatch") != -1)


# -- the Tier 2 golden record --------------------------------------------
#
# The stream below is the filed stream of
# tests/probes/probe_fp8_golden.mojo, re-derived here:
# if the cache's read-back moves off the frozen facts
# of tests/golden/cache_fp8_record.txt (the four
# hashes and the first-value bit patterns, copied from
# the record), this test refuses. The record itself is
# generated by an INDEPENDENT E4M3 transcription
# (tests/gen_fp8_golden.py, ggml-table value space),
# never by the codec under test (critic cycle 1,
# L41/M34). Regenerate the record with
# bench/mojo-engine-paths-fp8-golden-2026-12-02.sh and
# copy its facts here in the same pass, or not at all.


def _golden_gen(salt: UInt32, p: Int, i: Int) -> Float32:
    var s = salt + UInt32(p * 4096 + i)
    s = s * UInt32(1664525) + UInt32(1013904223)
    s = s * UInt32(1664525) + UInt32(1013904223)
    var q = Int((s >> 9) % UInt32(2001)) - 1000
    return Float32(q) / Float32(64.0)


def _golden_row(salt: UInt32, p: Int) -> List[Float32]:
    var out = List[Float32](capacity=256)
    for i in range(256):
        out.append(_golden_gen(salt, p, i))
    return out^


def _golden_hash(
    cache: KvCacheFp8, layer: Int, want_value: Bool
) raises -> UInt64:
    var h = FNV1A64_OFFSET
    var first = cache.first_visible_position(layer)
    var stored = cache.stored_len(layer)
    for pos in range(first, first + stored):
        var row = (
            cache.value_row(layer, pos)
            if want_value
            else cache.key_row(layer, pos)
        )
        for i in range(len(row)):
            var tmp = List[Float32](capacity=1)
            tmp.append(row[i])
            var b = tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[
                unsafe_offset=0
            ]
            for k in range(4):
                var byte = UInt8((b >> UInt32(8 * k)) & UInt32(0xFF))
                h = (h ^ UInt64(byte)) * FNV1A64_PRIME
    return h


def test_fp8_golden_record_holds() raises:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheFp8.new(pattern^, 2, 128)
    for pos in range(6):
        var k = _golden_row(UInt32(0x2545F491), pos)
        var v = _golden_row(UInt32(0x9E3779B9), pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    var cp = cache.checkpoint(2)
    for pos in range(6, 8):
        var k = _golden_row(UInt32(0x2545F491), pos)
        var v = _golden_row(UInt32(0x9E3779B9), pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    cache.rewind_to(cp, 7)
    var k7 = _golden_row(UInt32(0x2545F491), 7)
    var v7 = _golden_row(UInt32(0x9E3779B9), 7)
    for layer in range(2):
        cache.append(layer, k7, v7, 7)
    cache.release_checkpoint(cp)
    # The record's frozen facts (cache_fp8_record.txt).
    assert_equal(_golden_hash(cache, 0, False), UInt64(16202937104789549599))
    assert_equal(_golden_hash(cache, 0, True), UInt64(16331839587781889286))
    assert_equal(_golden_hash(cache, 1, False), UInt64(2347930155098055319))
    assert_equal(_golden_hash(cache, 1, True), UInt64(6169878052386057731))
    var k0 = cache.key_row(0, 0)
    var v0 = cache.value_row(0, 0)
    var want_k = List[UInt32]()
    for bits in [
        UInt32(0x40C04DB7),
        UInt32(0x41634493),
        UInt32(0xC11D56DC),
        UInt32(0xBFD1C925),
    ]:
        want_k.append(bits)
    var want_v = List[UInt32]()
    for bits in [
        UInt32(0x41794000),
        UInt32(0xC1677249),
        UInt32(0xC0D5A492),
        UInt32(0x3F8E6DB7),
    ]:
        want_v.append(bits)
    for i in range(4):
        var ktmp = List[Float32](capacity=1)
        ktmp.append(k0[i])
        assert_equal(
            ktmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0],
            want_k[i],
        )
        var vtmp = List[Float32](capacity=1)
        vtmp.append(v0[i])
        assert_equal(
            vtmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0],
            want_v[i],
        )


def test_rewind_refuses_when_a_layer_drifted() raises:
    # Cycle-2 fix G065: rewind validates the target against
    # EVERY layer, not layer 0 only (the f32 route's rule,
    # this route's twin). Layer 0 drifts two positions past
    # layer 1; a rewind to layer 0's count refuses by name
    # and leaves both layers untouched.
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(8))
    var cache = KvCacheFp8.new(pattern^, 2, 4)
    for pos in range(4):
        var row = _const_row(Float32(pos + 1))
        cache.append(0, row, row.copy(), pos)
        cache.append(1, row, row.copy(), pos)
    var cp = cache.checkpoint(2)
    for pos in range(4, 6):
        var row = _const_row(Float32(pos + 1))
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
        var row = _const_row(Float32(pos + 1))
        cache.append(1, row, row.copy(), pos)
    cache.rewind_to(cp, 5)
    assert_equal(cache.next_position(0), 5)
    assert_equal(cache.next_position(1), 5)
    cache.release_checkpoint(cp)


def test_fp8_block_scale_subnormal_disclosed() raises:
    # Cycle-2 fix G375: max_abs = 2^-120 puts max_abs / 448
    # in the F32 subnormal range; the scale is stored as-is
    # (nonzero, subnormal), as the docstring now discloses.
    var max_abs = _f32_from_bits(58720256)  # 2^-120 exactly
    var scale = fp8_block_scale(max_abs)
    assert_true(scale != Float32(0.0), "subnormal scale is stored, not flushed")
    assert_true(
        scale < Float32(1.18e-38),
        "the stored scale is below the smallest normal F32 (2^-126)",
    )
    # A normal-range block keeps a normal scale.
    var big = fp8_block_scale(_f32_from_bits(226492416))  # 2^-100
    assert_true(big > Float32(1.18e-38), "2^-100 block scale stays normal")


def test_prefix_match_collision_rolls_back_pins() raises:
    # Cycle-2 fix G082: a collision refusal on the second
    # block of a match walk rolls back the first block's
    # pin (the f32 pool's L31 rule, ported). The second
    # block's stored tokens are tampered with after the
    # store so its hash still finds it but verification
    # refuses mid-walk.
    var cache = _filled_fp8_cache()
    var pool = PrefixPoolFp8.new(2, 8, 2, 2, 4)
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



def test_g204_prealloc_and_borrow_fp8() raises:
    # Cycle-2 fix G204 twin leg (fp8): prealloc_context
    # reserves the code and scale buffers at
    # construction, the over-budget refusal names
    # itself, and the borrow seam's code spans and
    # routed reads return the stored codes exactly.
    from std.os import setenv

    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "prealloc_context")
    var pattern = _pattern()
    var cache = KvCacheFp8.new(pattern.copy(), 2, 4, 16, 0)
    assert_true(cache.layers[0].keys.capacity() >= 16 * 8)
    assert_true(cache.layers[0].key_scales.capacity() >= 16 * 2)
    var saw_budget = False
    try:
        _ = KvCacheFp8.new(pattern.copy(), 2, 4, 1024, 1024)
    except e:
        saw_budget = String(e).find("kv_prealloc_over_budget") != -1
    assert_true(saw_budget)
    _ = setenv("MOJO_ENGINE_KV_GLOBAL_GROWTH", "")
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "borrow")
    var borrowed = KvCacheFp8.new(pattern^, 2, 4)
    _ = setenv("MOJO_ENGINE_KV_READ_SEAM", "")
    assert_equal(borrowed.read_seam, 1)
    for pos in range(3):
        var row = _const_row(Float32(pos + 1))
        borrowed.append(0, row, row.copy(), pos)
    var codes = borrowed.key_row_codes(0, 2)
    var span = borrowed.key_row_codes_borrowed(0, 2)
    assert_equal(len(span), len(codes))
    for i in range(len(codes)):
        assert_equal(span[i], codes[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
