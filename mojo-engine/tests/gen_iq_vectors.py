#!/usr/bin/env python3
"""gen_iq_vectors.py - independent reference vectors for
the grid IQ decoders.

This is the correctness checker's other half: a Python
transcription of ggml's reference dequantizers
(ggml-quants.c: dequantize_row_iq2_xxs, _iq2_xs, _iq2_s,
_iq3_xxs, _iq3_s, _iq1_s, _iq1_m, _iq4_xs), written
separately from the engine's Mojo decoder code path. It
reads the SAME codebook tables the engine loads
(src/kernels/iq/tables/*.bin), builds 128 synthetic
256-element blocks per type from a fixed seed, computes
the expected F32 outputs, and writes
tests/fixtures/iq_vectors.bin:

  char[4]  magic "IQV1"
  u32      type count (8)
  per type:
    u32    ggml type id
    u32    block bytes
    u32    block count (128)
    per block:
      u8[block_bytes]  the stored block
      f32[256]         the expected decoded values

tests/test_iq_grid.mojo decodes the stored blocks with
the engine's decoders and compares value for value.

The synthetic blocks are seeded random bytes, except the
f16 scale fields, which cycle through ten bit patterns
(SCALE_PATTERNS below): ordinary finite values, both
zeros, subnormals, maximum-finite, and +Inf / -Inf / NaN,
so the scale edges a real tensor can carry are exercised
instead of pinned away. Neither implementation treats a
non-finite scale specially: it propagates arithmetically
through the same products on both sides, so the
exact-equality assertion is unchanged. IQ1_M has no
scale field: its block scale is reassembled from the
scales bytes, so those bytes are constructed to
reassemble to the same pattern bits (asserted in
iq1m_scales_bytes), and the rest of the block stays
random.

Regenerate after any table refresh:
  python3 tests/gen_iq_vectors.py
"""

import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
TABLES_DIR = os.path.join(ENGINE, "src", "kernels", "iq", "tables")
OUT = os.path.join(HERE, "fixtures", "iq_vectors.bin")
SEED = 20261202

IQ1S_DELTA = 0.125


def load_tables():
    t = {}
    for name in (
        "kmask_iq2xs",
        "ksigns_iq2xs",
        "iq2xxs_grid",
        "iq2xs_grid",
        "iq2s_grid",
        "iq3xxs_grid",
        "iq3s_grid",
        "iq1s_grid",
        "kvalues_iq4nl",
    ):
        with open(os.path.join(TABLES_DIR, name + ".bin"), "rb") as f:
            t[name] = f.read()
    return t


def f16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def u16(b, off):
    return b[off] | (b[off + 1] << 8)


def u32(b, off):
    return (
        b[off]
        | (b[off + 1] << 8)
        | (b[off + 2] << 16)
        | (b[off + 3] << 24)
    )


def sgn(byte, mask):
    return -1.0 if byte & mask else 1.0


def deq_iq2_xxs(blk, t):
    d = f16(u16(blk, 0))
    qs = blk[2:66]
    out = []
    for ib32 in range(8):
        chunk = qs[4 * ib32 : 4 * ib32 + 8]
        aux1 = u32(chunk, 4)
        db = d * (0.5 + (aux1 >> 28)) * 0.25
        for l in range(4):
            g = t["iq2xxs_grid"][chunk[l] * 8 : chunk[l] * 8 + 8]
            signs = t["ksigns_iq2xs"][(aux1 >> (7 * l)) & 127]
            for j in range(8):
                out.append(db * g[j] * sgn(signs, t["kmask_iq2xs"][j]))
    return out


def deq_iq2_xs(blk, t):
    d = f16(u16(blk, 0))
    out = []
    for ib32 in range(8):
        sc = blk[66 + ib32]
        db = [
            d * (0.5 + (sc & 0xF)) * 0.25,
            d * (0.5 + (sc >> 4)) * 0.25,
        ]
        for l in range(4):
            q = u16(blk, 2 + 2 * (4 * ib32 + l))
            g = t["iq2xs_grid"][(q & 511) * 8 : (q & 511) * 8 + 8]
            signs = t["ksigns_iq2xs"][q >> 9]
            for j in range(8):
                out.append(db[l // 2] * g[j] * sgn(signs, t["kmask_iq2xs"][j]))
    return out


def deq_iq2_s(blk, t):
    d = f16(u16(blk, 0))
    qs = blk[2:66]
    out = []
    for ib32 in range(8):
        sc = blk[74 + ib32]
        db = [
            d * (0.5 + (sc & 0xF)) * 0.25,
            d * (0.5 + (sc >> 4)) * 0.25,
        ]
        for l in range(4):
            idx = qs[4 * ib32 + l] | ((blk[66 + ib32] << (8 - 2 * l)) & 0x300)
            g = t["iq2s_grid"][idx * 8 : idx * 8 + 8]
            sign_byte = qs[32 + 4 * ib32 + l]
            for j in range(8):
                out.append(
                    db[l // 2] * g[j] * sgn(sign_byte, t["kmask_iq2xs"][j])
                )
    return out


def deq_iq3_xxs(blk, t):
    d = f16(u16(blk, 0))
    qs = blk[2:98]
    sas = qs[64:96]
    out = []
    for ib32 in range(8):
        aux = u32(sas, 4 * ib32)
        db = d * (0.5 + (aux >> 28)) * 0.5
        for l in range(4):
            signs = t["ksigns_iq2xs"][(aux >> (7 * l)) & 127]
            g1 = t["iq3xxs_grid"][qs[8 * ib32 + 2 * l] * 4 :][:4]
            g2 = t["iq3xxs_grid"][qs[8 * ib32 + 2 * l + 1] * 4 :][:4]
            # ggml writes y[j] from grid1 and y[j+4] from
            # grid2, per j: one 8-group, halves interleaved
            # by position, not by source.
            vals = [0.0] * 8
            for j in range(4):
                vals[j] = db * g1[j] * sgn(signs, t["kmask_iq2xs"][j])
                vals[j + 4] = db * g2[j] * sgn(signs, t["kmask_iq2xs"][j + 4])
            out.extend(vals)
    return out


def deq_iq3_s(blk, t):
    d = f16(u16(blk, 0))
    qs = blk[2:66]
    qh = blk[66:74]
    signs = blk[74:106]
    out = []
    for p in range(4):
        sc = blk[106 + p]
        dbs = [d * (1 + 2 * (sc & 0xF)), d * (1 + 2 * (sc >> 4))]
        for half in range(2):
            qhb = qh[2 * p + half]
            qs_p = 16 * p + 8 * half
            sg_p = 8 * p + 4 * half
            for l in range(4):
                i1 = qs[qs_p + 2 * l] | ((qhb << (8 - 2 * l)) & 256)
                i2 = qs[qs_p + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256)
                g1 = t["iq3s_grid"][i1 * 4 : i1 * 4 + 4]
                g2 = t["iq3s_grid"][i2 * 4 : i2 * 4 + 4]
                sb = signs[sg_p + l]
                vals = [0.0] * 8
                for j in range(4):
                    vals[j] = dbs[half] * g1[j] * sgn(sb, t["kmask_iq2xs"][j])
                    vals[j + 4] = (
                        dbs[half] * g2[j] * sgn(sb, t["kmask_iq2xs"][j + 4])
                    )
                out.extend(vals)
    return out


def grid1s(t, idx, j):
    b = t["iq1s_grid"][idx * 8 + j]
    return b - 256 if b >= 128 else b


def deq_iq1_s(blk, t):
    d = f16(u16(blk, 0))
    out = []
    for ib in range(8):
        qh = u16(blk, 34 + 2 * ib)
        dl = d * (2 * ((qh >> 12) & 7) + 1)
        delta = -IQ1S_DELTA if qh & 0x8000 else IQ1S_DELTA
        for l in range(4):
            idx = blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)
            for j in range(8):
                out.append(dl * (grid1s(t, idx, j) + delta))
    return out


def deq_iq1_m(blk, t):
    qs = blk[0:32]
    qh = blk[32:48]
    sc = [u16(blk, 48 + 2 * i) for i in range(4)]
    scale_bits = (
        (sc[0] >> 12)
        | ((sc[1] >> 8) & 0xF0)
        | ((sc[2] >> 4) & 0xF00)
        | (sc[3] & 0xF000)
    )
    d = f16(scale_bits)
    out = []
    for ib in range(8):
        scw = sc[ib // 2]
        shift = 6 * (ib % 2)
        dl = [
            d * (2 * ((scw >> shift) & 7) + 1),
            d * (2 * ((scw >> (shift + 3)) & 7) + 1),
        ]
        qh0 = qh[2 * ib]
        qh1 = qh[2 * ib + 1]
        idx = [
            qs[4 * ib] | ((qh0 << 8) & 0x700),
            qs[4 * ib + 1] | ((qh0 << 4) & 0x700),
            qs[4 * ib + 2] | ((qh1 << 8) & 0x700),
            qs[4 * ib + 3] | ((qh1 << 4) & 0x700),
        ]
        delta = [
            -IQ1S_DELTA if qh0 & 0x08 else IQ1S_DELTA,
            -IQ1S_DELTA if qh0 & 0x80 else IQ1S_DELTA,
            -IQ1S_DELTA if qh1 & 0x08 else IQ1S_DELTA,
            -IQ1S_DELTA if qh1 & 0x80 else IQ1S_DELTA,
        ]
        for l in range(4):
            for j in range(8):
                out.append(dl[l // 2] * (grid1s(t, idx[l], j) + delta[l]))
    return out


def kvalues(t):
    return [
        b - 256 if b >= 128 else b for b in t["kvalues_iq4nl"]
    ]


def deq_iq4_xs(blk, t):
    # ggml dequantize_row_iq4_xs: per 32-group the 6-bit
    # scale is split across scales_l (nibble) and
    # scales_h (2 bits), applied as d * (scale - 32);
    # low nibbles fill the group's first 16 slots, high
    # nibbles the second 16.
    d = f16(u16(blk, 0))
    scales_h = u16(blk, 2)
    kv = kvalues(t)
    out = []
    for ib in range(8):
        ls = ((blk[4 + ib // 2] >> (4 * (ib % 2))) & 0xF) | (
            ((scales_h >> (2 * ib)) & 3) << 4
        )
        dl = d * (ls - 32)
        vals = [0.0] * 32
        for j in range(16):
            byte = blk[8 + 16 * ib + j]
            vals[j] = dl * kv[byte & 0xF]
            vals[j + 16] = dl * kv[byte >> 4]
        out.extend(vals)
    return out


# type id -> (name, block bytes, dequantizer, d-field offset
# or None; IQ1_M pins its scales bytes instead)
TYPES = [
    (16, "IQ2_XXS", 66, deq_iq2_xxs, 0),
    (17, "IQ2_XS", 74, deq_iq2_xs, 0),
    (22, "IQ2_S", 82, deq_iq2_s, 0),
    (18, "IQ3_XXS", 98, deq_iq3_xxs, 0),
    (21, "IQ3_S", 110, deq_iq3_s, 0),
    (19, "IQ1_S", 50, deq_iq1_s, 0),
    (29, "IQ1_M", 56, deq_iq1_m, None),
    (23, "IQ4_XS", 136, deq_iq4_xs, 0),
]

# f16 scale bit patterns, cycled by block number: two
# ordinary finite values (different in sign and
# magnitude), both zeros, the smallest and largest
# subnormals, maximum-finite, +Inf, -Inf, and a NaN.
SCALE_PATTERNS = [
    0x3C00,  # 1.0
    0xC000,  # -2.0
    0x0000,  # +0.0
    0x8000,  # -0.0
    0x0001,  # smallest subnormal
    0x03FF,  # largest subnormal
    0x7BFF,  # maximum finite
    0x7C00,  # +Inf
    0xFC00,  # -Inf
    0x7E00,  # NaN
]

BLOCKS_PER_TYPE = 128


def iq1m_scales_bytes(bits):
    # IQ1_M reassembles its f16 scale from the TOP nibble
    # of each of its four scale words (see deq_iq1_m):
    # word 0 carries bits 0-3, word 1 bits 4-7, word 2
    # bits 8-11, word 3 bits 12-15. Build the four words
    # with the pattern's nibbles in those positions and
    # assert the reassembly lands back on the pattern.
    sc = [
        (bits & 0xF) << 12,
        ((bits >> 4) & 0xF) << 12,
        ((bits >> 8) & 0xF) << 12,
        ((bits >> 12) & 0xF) << 12,
    ]
    reassembled = (
        (sc[0] >> 12)
        | ((sc[1] >> 8) & 0xF0)
        | ((sc[2] >> 4) & 0xF00)
        | (sc[3] & 0xF000)
    )
    if reassembled != bits:
        raise SystemExit(
            "IQ1_M scales construction reassembles to"
            " 0x%04X, not the pattern 0x%04X"
            % (reassembled, bits)
        )
    out = bytearray()
    for w in sc:
        out += struct.pack("<H", w)
    return bytes(out)


def make_block(rng, block_bytes, d_off, blk_no, type_id):
    blk = bytearray(rng.randrange(256) for _ in range(block_bytes))
    bits = SCALE_PATTERNS[blk_no % len(SCALE_PATTERNS)]
    if type_id == 29:
        blk[48:56] = iq1m_scales_bytes(bits)
    else:
        blk[d_off] = bits & 0xFF
        blk[d_off + 1] = (bits >> 8) & 0xFF
    return bytes(blk)


def main():
    t = load_tables()
    rng = random.Random(SEED)
    out = bytearray()
    out += b"IQV1"
    out += struct.pack("<I", len(TYPES))
    for type_id, name, block_bytes, fn, d_off in TYPES:
        out += struct.pack("<III", type_id, block_bytes, BLOCKS_PER_TYPE)
        for blk_no in range(BLOCKS_PER_TYPE):
            blk = make_block(rng, block_bytes, d_off, blk_no, type_id)
            vals = fn(blk, t)
            if len(vals) != 256:
                raise SystemExit(
                    "%s block %d: reference produced %d values"
                    % (name, blk_no, len(vals))
                )
            out += blk
            out += struct.pack("<256f", *vals)
        print("%s: %d blocks written" % (name, BLOCKS_PER_TYPE))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(out)
    print("wrote %s (%d bytes)" % (OUT, len(out)))


if __name__ == "__main__":
    sys.exit(main())
