#!/usr/bin/env python3
"""gen_f16_vectors.py - independent reference vectors for
the FP16 cache codec (kv/cache_f16.mojo, Pathways
Stage 2, 2026-12-02).

This is the correctness checker's other half: the
expected FP16 bit patterns are computed here from first
principles with exact rational arithmetic
(fractions.Fraction), NOT by transliterating the Mojo
codec's bit-field shifts. The semantics implemented are
the codec's documented contract:

  - Round-to-nearest-even over the FP16 representable
    set (normals and subnormals), for every finite input
    whose rounded value fits.
  - SATURATION at the finite boundary: a finite input
    whose rounded magnitude would pass 65504 (the
    largest finite FP16), and any infinite input,
    narrows to +-65504 (pattern 0x7BFF / 0xFBFF). The
    codec never stores an infinity.
  - NaN inputs narrow to a quiet NaN pattern with the
    sign kept (0x7E00 / 0xFE00).
  - Widening is exact: every FP16 pattern widens to the
    f32 with the same value; a stored NaN pattern widens
    to a quiet f32 NaN carrying the payload shifted up
    (sign kept); the infinity pattern (which the codec
    never stores) widens to f32 infinity.

Self-check: for every finite input whose narrowing does
not engage saturation, the Fraction reference is also
compared against CPython's own IEEE conversion
(struct format 'e'). Any disagreement aborts the
generation loudly: the reference must agree with an
independent IEEE implementation wherever both are
defined before it is trusted against the Mojo codec.

Output: tests/fixtures/f16_vectors.bin

  char[4]  magic "F16V"
  u32      vector count
  per vector (little-endian u32s):
    u32    f32 input bit pattern
    u32    expected f16 bit pattern (low 16 bits)
    u32    expected widened f32 bit pattern
           (widen(expected f16), exact)

Vectors: a curated adversarial set (both zeros, the
subnormal ladder and its ties, normal ties at several
binades, the saturation boundary at 65504 / 65520 /
65536 and beyond, infinities, NaN payloads, f32
subnormals) plus seeded random patterns in three
families (any finite f32 pattern, exponents 80..150
around the f16 range, and exact f16 values with a
small exact-arithmetic nudge).

Regenerate after any codec semantics change:
  python3 tests/gen_f16_vectors.py
"""

import os
import random
import struct
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures", "f16_vectors.bin")

F16_MAX_FINITE = Fraction(65504)
# The midpoint between 65504 and the (unrepresentable)
# next value 65536: at or above it, RNE would round out
# of the finite set, so saturation decides instead.
SAT_POINT = Fraction(65520)


def f32_value(bits):
    """Exact value of an f32 bit pattern as a Fraction,
    or ('inf', sign) / ('nan', sign, payload)."""
    sign = (bits >> 31) & 1
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant:
            return ("nan", sign, mant)
        return ("inf", sign)
    if exp == 0:
        val = Fraction(mant, 1 << 149)
    else:
        val = Fraction((1 << 23) + mant, 1 << 23) * Fraction(2) ** (exp - 127)
    return ("num", -val if sign else val, sign)


def floor_log2(fr):
    """floor(log2(fr)) for a positive Fraction, exactly."""
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    # fr is within a factor 2 of 2**e; adjust.
    while Fraction(2) ** e > fr:
        e -= 1
    while Fraction(2) ** (e + 1) <= fr:
        e += 1
    return e


def ref_narrow(bits):
    """The codec contract, from first principles."""
    kind = f32_value(bits)
    if kind[0] == "nan":
        return (kind[1] << 15) | 0x7E00
    if kind[0] == "inf":
        return (kind[1] << 15) | 0x7BFF
    _, val, sign = kind
    sign_bit = sign << 15
    mag = -val if val < 0 else val
    if mag == 0:
        return sign_bit
    if mag >= SAT_POINT:
        return sign_bit | 0x7BFF
    # Round to the representable grid at this magnitude.
    if mag >= Fraction(1, 1 << 14):
        ulp = Fraction(2) ** (floor_log2(mag) - 10)
    else:
        ulp = Fraction(1, 1 << 24)
    q = mag / ulp
    n = q.numerator // q.denominator
    rem = q - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    rounded = n * ulp
    if rounded > F16_MAX_FINITE:
        return sign_bit | 0x7BFF
    if rounded == 0:
        return sign_bit
    if rounded >= Fraction(1, 1 << 14):
        e = floor_log2(rounded)
        m = rounded / Fraction(2) ** (e - 10) - 1024
        assert m.denominator == 1 and 0 <= m <= 1023
        return sign_bit | ((e + 15) << 10) | int(m)
    m = rounded / Fraction(1, 1 << 24)
    assert m.denominator == 1 and 1 <= m <= 1023
    return sign_bit | int(m)


def ref_widen(f16):
    """Exact widening of an f16 pattern to f32 bits."""
    sign = (f16 >> 15) & 1
    exp = (f16 >> 10) & 0x1F
    mant = f16 & 0x3FF
    if exp == 0x1F:
        if mant:
            return (sign << 31) | 0x7F800000 | 0x400000 | (mant << 13)
        return (sign << 31) | 0x7F800000
    if exp == 0:
        if mant == 0:
            return sign << 31
        # Subnormal: value = mant * 2**-24; normalize.
        k = mant.bit_length() - 1  # top bit position
        e = k - 24
        m = (mant - (1 << k)) << (23 - k)
        return (sign << 31) | ((e + 127) << 23) | m
    return (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13)


def f32_bits_of_float(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def ieee_half_bits(x_float):
    """CPython's IEEE f32->f16 (via the exact f64 the
    f32 value widens to), or None where struct refuses
    (overflow raises OverflowError)."""
    try:
        return struct.unpack(">H", struct.pack(">e", x_float))[0]
    except OverflowError:
        return None


def curated_bits():
    vals = []
    raw = [
        0x00000000, 0x80000000,  # +-0
        0x00000001, 0x80000001,  # smallest f32 subnormals
        0x007FFFFF, 0x00800000,  # largest f32 subnormal, smallest normal
        0x7F800000, 0xFF800000,  # +-inf
        0x7FC00000, 0xFFC00000,  # quiet NaNs
        0x7F800001, 0x7FFFFFFF, 0xFFA00000,  # NaN payloads
        0x3F800000, 0xBF800000,  # +-1
        0x3F800800, 0x3F801000, 0x3F801800,  # 1.0 + quarter/half/three-quarter ulp steps (f16 ulp at 1.0 is 2**-10; f32 patterns step 2**-13 of value)
        0x477FE000, 0x477FE001,  # 65504 exact, one f32 ulp up
        0x477FF000, 0x477FF001,  # 65520 (saturation midpoint), one ulp up
        0x477FEFFF,              # one ulp below 65520
        0x47800000,              # 65536
        0x47C35000,              # 100000
        0x7F7FFFFF,              # largest finite f32
    ]
    vals.extend(raw)
    # Exact-value neighborhoods, built as Fractions so
    # the intent is readable: for each anchor value, the
    # anchor, its f16 midpoint neighbors, and one-f32-ulp
    # jitters come from exact arithmetic.
    anchors = [
        Fraction(1, 1 << 25),   # half of smallest f16 subnormal (tie to 0)
        Fraction(3, 1 << 25),   # 1.5 * 2**-24 (tie subnormal 1|2 -> 2)
        Fraction(1, 1 << 24),   # smallest f16 subnormal
        Fraction(1023, 1 << 24),  # largest f16 subnormal
        Fraction(2047, 1 << 25),  # midpoint largest subnormal | smallest normal (tie -> normal, even)
        Fraction(1, 1 << 14),   # smallest f16 normal
        Fraction(1, 3), Fraction(2, 3), Fraction(1, 10),
        Fraction(355, 113),     # pi-ish
        Fraction(65504), Fraction(65519), Fraction(65520),
        Fraction(65536), Fraction(10) ** 30,
        Fraction(1, 1 << 20), Fraction(12345, 100),
    ]
    for a in anchors:
        for v in (a, -a):
            b = f32_bits_of_float(float(v)) if v != 0 else 0
            # float() of these anchors is exact or the
            # nearest f32; either way the vector is just
            # an input pattern and the reference decides.
            vals.append(b)
            vals.append(b + 1 if (b & 0x7FFFFFFF) != 0x7F800000 else b)
            if b & 0x7FFFFFFF:
                vals.append(b - 1)
    return vals


def random_bits(rng):
    out = []
    # Family 1: any finite f32 pattern.
    for _ in range(2000):
        b = rng.getrandbits(32)
        if (b >> 23) & 0xFF == 0xFF:
            continue
        out.append(b)
    # Family 2: exponents in and around the f16 range.
    for _ in range(3000):
        sign = rng.getrandbits(1)
        exp = rng.randint(80, 150)
        mant = rng.getrandbits(23)
        out.append((sign << 31) | (exp << 23) | mant)
    # Family 3: exact f16 values, each widened to f32,
    # plus the value perturbed by +-2**-30 in exact
    # arithmetic before f32 rounding (a sub-ulp nudge
    # for large magnitudes, a few-ulp step only for
    # values near the f16 subnormal scale). No midpoint
    # vectors are generated here; midpoint ties are
    # covered by the curated anchors in curated_bits().
    for _ in range(1500):
        p = rng.getrandbits(15)  # finite patterns (exp < 31)
        if (p >> 10) & 0x1F == 0x1F:
            continue
        widened = ref_widen(p)
        base = f32_value(widened)
        assert base[0] == "num"
        val = base[1]
        for dv in (Fraction(0), Fraction(1, 1 << 30), Fraction(-1, 1 << 30)):
            v = val + dv
            out.append(f32_bits_of_float(float(v)))
        out.append(widened)
    return out


def main():
    rng = random.Random(20261202)
    bits_list = curated_bits() + random_bits(rng)
    # Deduplicate, keep order.
    seen = set()
    uniq = []
    for b in bits_list:
        if b not in seen:
            seen.add(b)
            uniq.append(b)
    rows = []
    checked = 0
    for b in uniq:
        exp16 = ref_narrow(b)
        widened = ref_widen(exp16)
        # Self-check against CPython's IEEE conversion
        # wherever it is defined and saturation is not
        # the deciding rule.
        kind = f32_value(b)
        if kind[0] == "num":
            mag = kind[1] if kind[1] >= 0 else -kind[1]
            if mag < SAT_POINT:
                # The float from the original bits (a
                # Fraction cannot carry a signed zero).
                x_float = struct.unpack("<f", struct.pack("<I", b))[0]
                ieee = ieee_half_bits(x_float)
                if ieee is not None:
                    if ieee != exp16:
                        print(
                            "REFERENCE DISAGREES WITH IEEE: "
                            f"f32 bits {b:#010x} ref {exp16:#06x} "
                            f"ieee {ieee:#06x}",
                            file=sys.stderr,
                        )
                        return 1
                    checked += 1
        rows.append((b, exp16, widened))
    with open(OUT, "wb") as f:
        f.write(b"F16V")
        f.write(struct.pack("<I", len(rows)))
        for b, e16, w in rows:
            f.write(struct.pack("<III", b, e16, w))
    print(f"wrote {OUT}: {len(rows)} vectors, "
          f"{checked} cross-checked against CPython IEEE 'e'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
