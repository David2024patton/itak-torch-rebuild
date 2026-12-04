# microkernels/plant.mojo - planted inputs and their
# hand-computed expectations.
#
# Every hammer times its module's operation over
# inputs built here, deterministically, from stated
# pattern rules. Where an operation has a hand-computed
# expectation (the F32 plants, the Q4_K plant read
# straight off the documented GGUF layout, the Q8_0
# and Q4_0 plants), the expectation is computed HERE
# from the pattern rule or the format spec, never by
# calling the engine code under test: the self-tests
# compare the engine's output against these numbers.
# Plants with no hand expectation (the LCG byte plants
# for Q5_K / Q6_K / the remaining dequant families)
# carry determinism checks instead: the same plant
# through the same twin twice must agree exactly, and
# the engine's own fixture tests pin those decoders.

# f16 bit patterns for the planted scales (exact
# powers of two, so planted products are exact in
# Float32 and expectations compare bit for bit).
comptime F16_ONE = 0x3C00  # 1.0
comptime F16_HALF = 0x3800  # 0.5
comptime F16_QUARTER = 0x3400  # 0.25


def put_f16(mut w: List[UInt8], off: Int, bits: Int):
    """Write one f16 bit pattern little-endian."""
    w[off] = UInt8(bits & 0xFF)
    w[off + 1] = UInt8((bits >> 8) & 0xFF)


def plant_f32_weights(rows: Int, cols: Int) -> List[Float32]:
    """F32 weight plant: w[i] = ((i % 5) - 2) * 0.25,
    a small exact pattern in [-0.5, 0.5]."""
    var w = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):
        w.append(Float32((i % 5) - 2) * Float32(0.25))
    return w^


def plant_x(n: Int) -> List[Float32]:
    """Input vector plant: x[i] = ((i % 3) + 1) * 0.5."""
    var x = List[Float32](capacity=n)
    for i in range(n):
        x.append(Float32((i % 3) + 1) * Float32(0.5))
    return x^


def expected_f32_dot(w: List[Float32], x: List[Float32], row: Int, cols: Int) -> Float64:
    """The test-side dot for one planted F32 row,
    accumulated in Float64 from the plant lists."""
    var acc = Float64(0.0)
    for c in range(cols):
        acc += Float64(w[row * cols + c]) * Float64(x[c])
    return acc


# ---- Q4_K plant -------------------------------------------------
#
# The documented GGUF Q4_K super-block (256 elements,
# 144 bytes): f16 d at 0, f16 dmin at 2, twelve scale
# bytes at 4..16, then 128 quant bytes at 16..144.
# Element `within` reads sub-block 2g (low nibbles) or
# 2g+1 (high nibbles) of its 64-group g, with value
# d * sc * q - dmin * m (kernels/dequant.mojo's own
# header states the same layout).
#
# The plant sets d = 1.0, dmin = 0, and every scale
# byte to 1, which the packed scale/min reader reads
# back as sc = 1 and m = 0 for all eight sub-blocks
# (for j >= 4: sc = (1 & 0xF) | ((1 >> 6) << 4) = 1,
# m = (1 >> 4) | ((1 >> 6) << 4) = 0). Every element
# therefore decodes to exactly its nibble, and the
# expectation below is computed from the quant bytes
# alone, straight off this layout.

comptime Q4K_SB_BYTES = 144
comptime Q4K_SB_ELEMS = 256


def plant_q4k_weights(rows: Int, cols: Int) -> List[UInt8]:
    """Q4_K weight plant: every row the same planted
    super-blocks (d = 1, dmin = 0, scales 1, mins 0;
    quant byte k of a block is (k % 13) | ((k % 7) << 4))."""
    var blocks_per_row = cols // Q4K_SB_ELEMS
    var w = List[UInt8](capacity=rows * blocks_per_row * Q4K_SB_BYTES)
    for _ in range(rows * blocks_per_row):
        var base = len(w)
        for _ in range(Q4K_SB_BYTES):
            w.append(UInt8(0))
        put_f16(w, base, F16_ONE)
        put_f16(w, base + 2, 0)
        for j in range(12):
            w[base + 4 + j] = UInt8(1)
        for k in range(128):
            w[base + 16 + k] = UInt8((k % 13) | ((k % 7) << 4))
    return w^


def q4k_plant_value(w: List[UInt8], sb_off: Int, within: Int) -> Float32:
    """The planted Q4_K element value under the plant's
    own rule (d = 1, sc = 1, m = 0): exactly the nibble
    the layout assigns to `within`. Computed from the
    quant bytes and the documented layout only; this
    is the hand-computed expectation, not a decode."""
    var g = within >> 6
    var p = within & 63
    var byte = Int(w[sb_off + 16 + g * 32 + (p & 31)])
    if p < 32:
        return Float32(byte & 0xF)
    return Float32(byte >> 4)


def expected_q4k_row_dot(w: List[UInt8], x: List[Float32], row: Int, cols: Int) -> Float64:
    """One planted Q4_K row's dot, from the layout
    expectation above (Float64 accumulation)."""
    var acc = Float64(0.0)
    var blocks_per_row = cols // Q4K_SB_ELEMS
    for b in range(blocks_per_row):
        var sb_off = (row * blocks_per_row + b) * Q4K_SB_BYTES
        for within in range(Q4K_SB_ELEMS):
            acc += Float64(q4k_plant_value(w, sb_off, within)) * Float64(
                x[b * Q4K_SB_ELEMS + within]
            )
    return acc


# ---- byte plants ------------------------------------------------


def plant_zero_bytes(n: Int) -> List[UInt8]:
    """All-zero bytes: every f16 scale in every format
    reads 0, so every dequantized element is exactly 0
    and every K GEMV row sums to exactly 0."""
    var w = List[UInt8](capacity=n)
    for _ in range(n):
        w.append(UInt8(0))
    return w^


def plant_lcg_bytes(n: Int, seed: UInt32) -> List[UInt8]:
    """Deterministic non-trivial bytes (a 32-bit LCG,
    high byte taken): a plant with no hand expectation,
    used where the check is determinism plus the
    engine's own element decoder (see the header)."""
    var w = List[UInt8](capacity=n)
    var state = seed
    for _ in range(n):
        state = state * UInt32(1664525) + UInt32(1013904223)
        w.append(UInt8((state >> 24) & 0xFF))
    return w^


# ---- dequant plants ---------------------------------------------
#
# Q8_0 (34-byte blocks of 32: f16 d, then 32 int8
# quants; value = d * q). The plant sets d = 0.5 and
# quant i of a block to (i % 9) - 4, so every value is
# an exact multiple of 0.5 in [-2, 2].

comptime Q8_0_BLOCK_BYTES = 34
comptime Q4_0_BLOCK_BYTES = 18


def plant_q8_0(elements: Int) -> List[UInt8]:
    var w = List[UInt8](capacity=(elements // 32) * Q8_0_BLOCK_BYTES)
    for _ in range(elements // 32):
        var base = len(w)
        for _ in range(Q8_0_BLOCK_BYTES):
            w.append(UInt8(0))
        put_f16(w, base, F16_HALF)
        for i in range(32):
            var q = (i % 9) - 4
            w[base + 2 + i] = UInt8(q & 0xFF)
    return w^


def q8_0_expected(i: Int) -> Float32:
    """Planted Q8_0 element i of the row (the plant
    repeats every 32-element block):
    0.5 * ((i % 9 within the block) - 4), exact."""
    return Float32(0.5) * Float32(((i % 32) % 9) - 4)


# Q4_0 (18-byte blocks of 32: f16 d, then 16 quant
# bytes; low nibbles are elements 0..15, high nibbles
# 16..31; value = d * (q - 8)). The plant sets
# d = 0.25 and quant byte k to (k % 11) | ((k % 5) << 4).


def plant_q4_0(elements: Int) -> List[UInt8]:
    var w = List[UInt8](capacity=(elements // 32) * Q4_0_BLOCK_BYTES)
    for _ in range(elements // 32):
        var base = len(w)
        for _ in range(Q4_0_BLOCK_BYTES):
            w.append(UInt8(0))
        put_f16(w, base, F16_QUARTER)
        for k in range(16):
            w[base + 2 + k] = UInt8((k % 11) | ((k % 5) << 4))
    return w^


def q4_0_expected(i: Int) -> Float32:
    """Planted Q4_0 element i of the row (the plant
    repeats every 32-element block), straight off the
    layout: position p = i % 32 reads byte p % 16, low
    nibble for p < 16, high nibble above; value
    0.25 * (nibble - 8), exact."""
    var p = i % 32
    var k = p % 16
    var byte = (k % 11) | ((k % 5) << 4)
    var nibble: Int
    if p < 16:
        nibble = byte & 0xF
    else:
        nibble = byte >> 4
    return Float32(0.25) * Float32(nibble - 8)


# ---- LCG plants with sane f16 fields -----------------------------
#
# A raw LCG byte stream is NOT a safe plant for the
# K and IQ formats: their f16 scale fields would read
# arbitrary bit patterns, including NaN and infinity,
# and a NaN decodes to a NaN checksum (and NaN != NaN
# breaks determinism checks). These plants keep the
# LCG bytes for the quant data and pin every f16
# field to an exact finite value, per each format's
# documented layout.


def plant_q5k_lcg(rows: Int, cols: Int) -> List[UInt8]:
    """Q5_K plant: LCG bytes, with each 176-byte
    super-block's d pinned to 1.0 and dmin to 0 (the
    f16 pair at the block head)."""
    var w = plant_lcg_bytes(rows * (cols // 256) * 176, UInt32(5))
    for base in range(0, len(w), 176):
        put_f16(w, base, F16_ONE)
        put_f16(w, base + 2, 0)
    return w^


def plant_q6k_lcg(rows: Int, cols: Int) -> List[UInt8]:
    """Q6_K plant: LCG bytes, with each 210-byte
    super-block's d (at offset 208) pinned to 1.0."""
    var w = plant_lcg_bytes(rows * (cols // 256) * 210, UInt32(6))
    for base in range(0, len(w), 210):
        put_f16(w, base + 208, F16_ONE)
    return w^


def plant_f16_bytes(elements: Int) -> List[UInt8]:
    """F16 plant: the exact pattern ((i % 5) - 2) *
    0.25 written as f16 bit patterns, so every decoded
    element is finite and known."""
    var bits = List[Int]()
    bits.append(0xB800)  # -0.5
    bits.append(0xB400)  # -0.25
    bits.append(0x0000)  # 0.0
    bits.append(0x3400)  # 0.25
    bits.append(0x3800)  # 0.5
    var w = List[UInt8](capacity=elements * 2)
    for _ in range(elements * 2):
        w.append(UInt8(0))
    for i in range(elements):
        put_f16(w, i * 2, bits[i % 5])
    return w^


def plant_q2k_lcg(elements: Int) -> List[UInt8]:
    """Q2_K plant: LCG bytes in 84-byte super-blocks,
    d (offset 80) pinned to 1.0, dmin (offset 82) to 0."""
    var w = plant_lcg_bytes((elements // 256) * 84, UInt32(2))
    for base in range(0, len(w), 84):
        put_f16(w, base + 80, F16_ONE)
        put_f16(w, base + 82, 0)
    return w^


def plant_q3k_lcg(elements: Int) -> List[UInt8]:
    """Q3_K plant: LCG bytes in 110-byte super-blocks,
    d (offset 108) pinned to 1.0."""
    var w = plant_lcg_bytes((elements // 256) * 110, UInt32(3))
    for base in range(0, len(w), 110):
        put_f16(w, base + 108, F16_ONE)
    return w^


def plant_iq4nl_lcg(elements: Int) -> List[UInt8]:
    """IQ4_NL plant: LCG bytes in 18-byte blocks of
    32, d (offset 0) pinned to 1.0."""
    var w = plant_lcg_bytes((elements // 32) * 18, UInt32(4))
    for base in range(0, len(w), 18):
        put_f16(w, base, F16_ONE)
    return w^


# ---- attention / KV / sampler plants ----------------------------


def plant_q_row(q_heads: Int, head_dim: Int) -> List[Float32]:
    """One position's query row: q[i] = ((i % 7) - 3) * 0.25."""
    var q = List[Float32](capacity=q_heads * head_dim)
    for i in range(q_heads * head_dim):
        q.append(Float32((i % 7) - 3) * Float32(0.25))
    return q^


def plant_kv_rows(count: Int, row_len: Int, salt: Int) -> List[Float32]:
    """Flat K or V store plant: element i is
    (((i + salt) % 9) - 4) * 0.125, exact in Float32."""
    var rows = List[Float32](capacity=count * row_len)
    for i in range(count * row_len):
        rows.append(Float32(((i + salt) % 9) - 4) * Float32(0.125))
    return rows^


def plant_logits(vocab: Int) -> List[Float32]:
    """Logits plant: a deterministic wave,
    logits[i] = ((i * 2654435761) >> 16) % 1024 / 128 - 4,
    computed in integers so the plant is identical on
    every machine. The argmax is wherever the wave
    peaks; the tests find it by scanning, the sampler
    must agree."""
    var logits = List[Float32](capacity=vocab)
    for i in range(vocab):
        var h = (UInt64(i) * UInt64(2654435761)) >> 16
        logits.append(Float32(Int(h % 1024)) / Float32(128.0) - Float32(4.0))
    return logits^


def argmax_of(logits: List[Float32]) -> Int:
    """The test-side argmax (first peak wins)."""
    var best = 0
    for i in range(1, len(logits)):
        if logits[i] > logits[best]:
            best = i
    return best
