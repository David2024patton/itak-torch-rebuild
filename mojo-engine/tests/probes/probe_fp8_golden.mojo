# probe_fp8_golden.mojo - generates the FP8 cache
# route's Tier 2 golden record (Pathways Stage 3,
# 2026-12-02): drives the filed deterministic stream
# through KvCacheFp8 on the HOST codec path and prints
# the record in format v1 (see bench/mojo-engine-
# paths-fp8-2026-12-02.md, "The Tier 2 golden
# record"). The record is the fp8 route's OWN record:
# it freezes what this route stores and reads back,
# and is never compared against, or mixed with, the
# F32 reference golden record.
#
# Regenerate the checked-in record with
# bench/mojo-engine-paths-fp8-golden-2026-12-02.sh;
# tests/test_kv_cache_fp8.mojo re-derives this same
# stream and refuses if the read-back moves off the
# record's frozen facts (the hashes and first-value
# bit patterns printed here are copied into that test
# when the record is regenerated).

from kv.cache import LayerKind
from kv.cache_fp8 import KvCacheFp8
from kv.prefix import FNV1A64_OFFSET, FNV1A64_PRIME


def _bits(x: Float32) -> UInt32:
    var tmp = List[Float32](capacity=1)
    tmp.append(x)
    return tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _hex8(v: UInt32) -> String:
    var digits = String("0123456789abcdef")
    var out = String("")
    for shift in range(7, -1, -1):
        var nib = Int((v >> UInt32(shift * 4)) & UInt32(0xF))
        out += digits[byte=nib]
    return out


def _gen(salt: UInt32, p: Int, i: Int) -> Float32:
    """The stream's fixed integer generator: a pure
    function of (salt, position, index), two LCG steps
    over a per-element seed, quantized to 1/64 steps in
    [-15.625, 15.625] (a KV-like range). K and V rows
    differ by salt only."""
    var s = salt + UInt32(p * 4096 + i)
    s = s * UInt32(1664525) + UInt32(1013904223)
    s = s * UInt32(1664525) + UInt32(1013904223)
    var q = Int((s >> 9) % UInt32(2001)) - 1000
    return Float32(q) / Float32(64.0)


def _row(salt: UInt32, p: Int) -> List[Float32]:
    var out = List[Float32](capacity=256)
    for i in range(256):
        out.append(_gen(salt, p, i))
    return out^


def _hash_rows(cache: KvCacheFp8, layer: Int, want_value: Bool) raises -> UInt64:
    """FNV-1a 64 over the layer's widened read-back in
    visible order: positions ascending, each value's
    four little-endian bytes in row order."""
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
            var b = _bits(row[i])
            for k in range(4):
                var byte = UInt8((b >> UInt32(8 * k)) & UInt32(0xFF))
                h = (h ^ UInt64(byte)) * FNV1A64_PRIME
    return h


def _run_stream() raises -> KvCacheFp8:
    """The filed stream: appends 0..5 on both layers
    (the windowed layer wraps), a checkpoint of bound
    2, verify appends 6..7, a rewind to 7, the
    position-7 append again, and the release."""
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    pattern.append(LayerKind.make_windowed(4))
    var cache = KvCacheFp8.new(pattern^, 2, 128)
    for pos in range(6):
        var k = _row(UInt32(0x2545F491), pos)
        var v = _row(UInt32(0x9E3779B9), pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    var cp = cache.checkpoint(2)
    for pos in range(6, 8):
        var k = _row(UInt32(0x2545F491), pos)
        var v = _row(UInt32(0x9E3779B9), pos)
        for layer in range(2):
            cache.append(layer, k, v, pos)
    cache.rewind_to(cp, 7)
    var k7 = _row(UInt32(0x2545F491), 7)
    var v7 = _row(UInt32(0x9E3779B9), 7)
    for layer in range(2):
        cache.append(layer, k7, v7, 7)
    cache.release_checkpoint(cp)
    return cache^


def main() raises:
    var cache = _run_stream()
    print("format: cache-golden-record v1")
    print("route: cache_fp8")
    print("tier: 2")
    print(
        "source: host codec path (kv/cache_fp8.mojo via"
        " tests/probes/probe_fp8_golden.mojo)"
    )
    print(
        "layout: per-head blocks; one f32 scale per"
        " (position, k-or-v, kv head); side buffers"
    )
    print(
        "stream: pattern [global, windowed(4)]; kv_heads 2;"
        " head_dim 128; generator lcg x2 over salt + p*4096 + i,"
        " value ((s>>9) mod 2001 - 1000) / 64, k salt 0x2545F491,"
        " v salt 0x9E3779B9; appends 0..5; checkpoint(2);"
        " appends 6..7; rewind_to 7; append 7; release"
    )
    for layer in range(2):
        print(
            "layer "
            + String(layer)
            + " key_hash: "
            + String(_hash_rows(cache, layer, False))
        )
        print(
            "layer "
            + String(layer)
            + " value_hash: "
            + String(_hash_rows(cache, layer, True))
        )
    var k0 = cache.key_row(0, 0)
    var v0 = cache.value_row(0, 0)
    var kbits = String("")
    var vbits = String("")
    for i in range(4):
        if i > 0:
            kbits += " "
            vbits += " "
        kbits += _hex8(_bits(k0[i]))
        vbits += _hex8(_bits(v0[i]))
    print("layer 0 position 0 first key bits: " + kbits)
    print("layer 0 position 0 first value bits: " + vbits)
