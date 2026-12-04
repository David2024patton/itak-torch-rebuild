# sha256.mojo - SHA-256 (FIPS 180-4) in pure Mojo.
#
# Built for the IQ tables loader (cycle-1 fix T22): the
# tables manifest records a sha256 per codebook, and the
# loader verifies each file's digest before any decode
# runs on it. One entry point: sha256_hex over a byte
# list, returning the lowercase hex digest. The
# implementation is the FIPS 180-4 construction directly:
# the 64 round constants and 8 initial hash values from
# the standard, message padding with the 64-bit
# big-endian bit length, and the standard round
# functions over wrapping UInt32 arithmetic.

from diag import log_debug


def _k_table() -> List[UInt32]:
    return [
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
        0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
        0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
        0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
        0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
        0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
        0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
        0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
        0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    ]


def _rotr(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (32 - n))


def _hex_digit(v: UInt32) -> UInt8:
    if v < 10:
        return UInt8(48 + v)
    return UInt8(87 + v)


def sha256_hex(data: List[UInt8]) raises -> String:
    """The SHA-256 digest of `data` as 64 lowercase hex
    characters (FIPS 180-4)."""
    var h0: UInt32 = 0x6A09E667
    var h1: UInt32 = 0xBB67AE85
    var h2: UInt32 = 0x3C6EF372
    var h3: UInt32 = 0xA54FF53A
    var h4: UInt32 = 0x510E527F
    var h5: UInt32 = 0x9B05688C
    var h6: UInt32 = 0x1F83D9AB
    var h7: UInt32 = 0x5BE0CD19
    # Padding: 0x80, zeros to 56 mod 64, then the bit
    # length as a 64-bit big-endian integer.
    var msg = data.copy()
    var bit_len = UInt64(len(data)) * 8
    msg.append(UInt8(0x80))
    while len(msg) % 64 != 56:
        msg.append(UInt8(0))
    for i in range(8):
        msg.append(UInt8((bit_len >> UInt64(56 - 8 * i)) & 0xFF))
    var k = _k_table()
    var w = List[UInt32](capacity=64)
    w.resize(64, UInt32(0))
    for block in range(0, len(msg), 64):
        for t in range(16):
            var o = block + 4 * t
            w[t] = (
                (UInt32(msg[o]) << 24)
                | (UInt32(msg[o + 1]) << 16)
                | (UInt32(msg[o + 2]) << 8)
                | UInt32(msg[o + 3])
            )
        for t in range(16, 64):
            var s0 = (
                _rotr(w[t - 15], 7)
                ^ _rotr(w[t - 15], 18)
                ^ (w[t - 15] >> 3)
            )
            var s1 = (
                _rotr(w[t - 2], 17)
                ^ _rotr(w[t - 2], 19)
                ^ (w[t - 2] >> 10)
            )
            w[t] = w[t - 16] + s0 + w[t - 7] + s1
        var a = h0
        var b = h1
        var c = h2
        var d = h3
        var e = h4
        var f = h5
        var g = h6
        var hh = h7
        for t in range(64):
            var bs1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)
            var ch = (e & f) ^ ((~e) & g)
            var t1 = hh + bs1 + ch + k[t] + w[t]
            var bs0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)
            var maj = (a & b) ^ (a & c) ^ (b & c)
            var t2 = bs0 + maj
            hh = g
            g = f
            f = e
            e = d + t1
            d = c
            c = b
            b = a
            a = t1 + t2
        h0 += a
        h1 += b
        h2 += c
        h3 += d
        h4 += e
        h5 += f
        h6 += g
        h7 += hh
    var hs = [h0, h1, h2, h3, h4, h5, h6, h7]
    var out = List[UInt8](capacity=64)
    for i in range(8):
        for shift in range(4):
            var word = (hs[i] >> UInt32(24 - 8 * shift)) & 0xFF
            out.append(_hex_digit(word >> 4))
            out.append(_hex_digit(word & 0xF))
    _ = log_debug("iq.sha256", "digest bytes=" + String(len(data)))
    return String(from_utf8=out)
