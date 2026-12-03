# test_dequant_rows.mojo - Wave H4 coverage completion tests.
#
# The DECODE arm of the GGUF coverage table: whole-tensor row
# dequantizers in kernels/dequant.mojo, proven against
# hand-computed vectors. For BF16, Q8_0, Q2_K, and Q3_K the
# vectors are the project's own semantic reference tests
# (crates/gguf/src/dequant.rs) mirrored value for value, so the
# Mojo decode is pinned to the same numbers the Rust reference
# asserts. All values in these fixtures are exact dyadic
# rationals, so equality is asserted exactly, not to a
# tolerance: a decode that is merely close is a wrong decode.
#
# The legacy rows (Q4_0, Q4_1, Q5_0, Q5_1, Q8_1), IQ4_NL, and
# the plain integer/F64 rows carry vectors computed by hand
# from the mainline ggml block layouts stated in dequant.mojo.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.dequant import (
    dequant_bf16_row,
    dequant_q8_0_row,
    dequant_q2_k_row,
    dequant_q3_k_row,
    dequant_q4_0_row,
    dequant_q4_1_row,
    dequant_q5_0_row,
    dequant_q5_1_row,
    dequant_q8_1_row,
    dequant_iq4_nl_row,
    dequant_i8_row,
    dequant_i16_row,
    dequant_i32_row,
    dequant_i64_row,
    dequant_f64_row,
    _q3k_unpack_scales,
    dequantize_tensor,
)
from gguf.loader import parse_gguf, ggml_byte_len, ggml_sized
from model.model import GlimmerModel


def put_f16(mut w: List[UInt8], bits: Int):
    w.append(UInt8(bits & 0xFF))
    w.append(UInt8((bits >> 8) & 0xFF))


def filled(n: Int, v: Int) -> List[UInt8]:
    var w = List[UInt8](capacity=n)
    w.resize(n, UInt8(v))
    return w^


# -- BF16 ----------------------------------------------------------------------


def test_bf16_known_values() raises:
    # The Rust reference's own vectors: 0x3f80 -> 1.0,
    # 0xc020 -> -2.5, 0x0000 -> 0.0.
    var w = List[UInt8]()
    put_f16(w, 0x3F80)
    put_f16(w, 0xC020)
    put_f16(w, 0x0000)
    put_f16(w, 0xBF80)
    var out = dequant_bf16_row(w, 4)
    assert_true(out[0] == Float32(1.0), "bf16 0x3f80 must be 1.0")
    assert_true(out[1] == Float32(-2.5), "bf16 0xc020 must be -2.5")
    assert_true(out[2] == Float32(0.0), "bf16 0x0000 must be 0.0")
    assert_true(out[3] == Float32(-1.0), "bf16 0xbf80 must be -1.0")


# -- Q8_0 ----------------------------------------------------------------------


def test_q8_0_signed_quants() raises:
    # d = 2.0 (f16 0x4000); quants are the signed bytes
    # -16..15, so outputs are exactly 2 * q.
    var w = List[UInt8]()
    put_f16(w, 0x4000)
    for i in range(32):
        w.append(UInt8(i - 16))
    var out = dequant_q8_0_row(w, 32)
    for i in range(32):
        assert_true(
            out[i] == Float32(2 * (i - 16)),
            "q8_0 element " + String(i) + " must be d * signed quant",
        )


def test_q8_0_second_block_scale() raises:
    # Two blocks: the second block's own d (0.5) applies, not
    # the first block's (2.0).
    var w = List[UInt8]()
    put_f16(w, 0x4000)
    for _ in range(32):
        w.append(UInt8(1))
    put_f16(w, 0x3800)
    for _ in range(32):
        w.append(UInt8(4))
    var out = dequant_q8_0_row(w, 64)
    assert_true(out[0] == Float32(2.0), "block 0 uses d = 2.0")
    assert_true(out[32] == Float32(2.0), "block 1: 0.5 * 4 = 2.0")
    assert_true(out[63] == Float32(2.0), "block 1 last element")


# -- Q2_K (vectors mirrored from crates/gguf/src/dequant.rs) -------------------


def q2k_block(scales: List[UInt8], qs: List[UInt8], d: Int, dmin: Int) -> List[UInt8]:
    var w = List[UInt8](capacity=84)
    for i in range(16):
        w.append(scales[i])
    for i in range(64):
        w.append(qs[i])
    put_f16(w, d)
    put_f16(w, dmin)
    return w^


def test_q2_k_zero_quants_hit_the_mins() raises:
    # Scale byte s: low nibble 1 (scale), high nibble s (min).
    # d = 2.0, dmin = 0.25, all quants zero, so every output
    # is -(dmin * min) = -0.25 * s in sub-block s.
    var scales = List[UInt8](capacity=16)
    for s in range(16):
        scales.append(UInt8((s << 4) | 1))
    var w = q2k_block(scales, filled(64, 0), 0x4000, 0x3400)
    var out = dequant_q2_k_row(w, 256)
    for s in range(16):
        var base = (s // 8) * 128 + ((s % 8) // 2) * 32 + (s % 2) * 16
        assert_true(
            out[base] == Float32(-0.25) * Float32(s),
            "q2_k sub-block " + String(s) + " first element is its min",
        )
        assert_true(
            out[base + 15] == Float32(-0.25) * Float32(s),
            "q2_k sub-block " + String(s) + " last element is its min",
        )


def test_q2_k_planes_chunks_and_subblocks() raises:
    # d = 1.0, dmin = 0, every scale byte 0x01, so outputs
    # equal the raw 2-bit quants. 0xE4 = planes 0,1,2,3.
    var qs = filled(64, 0)
    qs[0] = 0xE4
    qs[16] = 0xE4
    qs[32] = 0xE4
    var w = q2k_block(filled(16, 0x01), qs, 0x3C00, 0x0000)
    var out = dequant_q2_k_row(w, 256)
    for base in [0, 16, 128]:
        assert_true(out[base] == Float32(0.0), "plane 0 quant 0")
        assert_true(out[base + 32] == Float32(1.0), "plane 1 quant 1")
        assert_true(out[base + 64] == Float32(2.0), "plane 2 quant 2")
        assert_true(out[base + 96] == Float32(3.0), "plane 3 quant 3")
    assert_true(out[1] == Float32(0.0), "untouched element stays 0")
    assert_true(out[200] == Float32(0.0), "untouched element stays 0")
    assert_true(out[255] == Float32(0.0), "untouched element stays 0")


def test_q2_k_max_scale_min_and_quant() raises:
    # Scale 15, min 15, quant 3 everywhere: 0.5*15*3 - 0.5*15 = 15.
    var w = q2k_block(filled(16, 0xFF), filled(64, 0xFF), 0x3800, 0x3800)
    var out = dequant_q2_k_row(w, 256)
    for i in range(256):
        assert_true(out[i] == Float32(15.0), "q2_k maxed block is 15.0")


def test_q2_k_zero_scales_give_zero() raises:
    var w = q2k_block(filled(16, 0xFF), filled(64, 0xFF), 0x0000, 0x0000)
    var out = dequant_q2_k_row(w, 256)
    for i in range(256):
        assert_true(out[i] == Float32(0.0), "q2_k zero d/dmin is zero")


# -- Q3_K (vectors mirrored from crates/gguf/src/dequant.rs) -------------------


def q3k_block(
    hmask: List[UInt8], qs: List[UInt8], scales: List[UInt8], d: Int
) -> List[UInt8]:
    var w = List[UInt8](capacity=110)
    for i in range(32):
        w.append(hmask[i])
    for i in range(64):
        w.append(qs[i])
    for i in range(12):
        w.append(scales[i])
    put_f16(w, d)
    return w^


def test_q3_k_scale_unpack_matches_hand_computation() raises:
    var packed = List[UInt8]()
    for v in [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x21, 0x43, 0x65, 0x87]:
        packed.append(UInt8(v))
    var scales = _q3k_unpack_scales(packed, 0)
    var expected = [18, 52, 22, 56, 10, 12, 30, 16, 33, 3, 37, 7, 9, 27, 29, 47]
    assert_equal(len(scales), 16)
    for i in range(16):
        assert_equal(scales[i], expected[i])


def test_q3_k_mask_clear_subtracts_four() raises:
    # All scale bytes zero unpack to scale 0, so dl = d * -32.
    # d = 2^-5 (0x2800) makes dl exactly -1. Quants all zero.
    var w = q3k_block(filled(32, 0), filled(64, 0), filled(12, 0), 0x2800)
    var out = dequant_q3_k_row(w, 256)
    for i in range(256):
        assert_true(out[i] == Float32(4.0), "mask clear: (0-4) * -1 = 4")
    var w2 = q3k_block(filled(32, 0xFF), filled(64, 0), filled(12, 0), 0x2800)
    var out2 = dequant_q3_k_row(w2, 256)
    for i in range(256):
        assert_true(out2[i] == Float32(0.0), "mask set: quant stands at 0")


def test_q3_k_planes_and_second_chunk_mask_bits() raises:
    # dl = -1 as above; mask fully set so values are the raw
    # quants negated. 0xE4 in qs[0] and qs[32] exercises the
    # planes in chunk 0 and chunk 1 (mask bits 4..8).
    var qs = filled(64, 0)
    qs[0] = 0xE4
    qs[32] = 0xE4
    var w = q3k_block(filled(32, 0xFF), qs, filled(12, 0), 0x2800)
    var out = dequant_q3_k_row(w, 256)
    for base in [0, 128]:
        assert_true(out[base] == Float32(0.0), "plane 0")
        assert_true(out[base + 32] == Float32(-1.0), "plane 1")
        assert_true(out[base + 64] == Float32(-2.0), "plane 2")
        assert_true(out[base + 96] == Float32(-3.0), "plane 3")
    assert_true(out[1] == Float32(0.0), "untouched element")
    assert_true(out[255] == Float32(0.0), "untouched element")


def test_q3_k_scale_extremes() raises:
    # Every scale unpacks to 63, factor (63 - 32) = 31, d = 1.
    var w = q3k_block(filled(32, 0xFF), filled(64, 0xFF), filled(12, 0xFF), 0x3C00)
    var out = dequant_q3_k_row(w, 256)
    for i in range(256):
        assert_true(out[i] == Float32(93.0), "mask set: 31 * 3 = 93")
    var w2 = q3k_block(filled(32, 0), filled(64, 0xFF), filled(12, 0xFF), 0x3C00)
    var out2 = dequant_q3_k_row(w2, 256)
    for i in range(256):
        assert_true(out2[i] == Float32(-31.0), "mask clear: 31 * -1 = -31")


# -- dispatcher ------------------------------------------------------------------


def test_dispatcher_decodes_and_refuses_by_name() raises:
    # A decodable type goes through.
    var w = List[UInt8]()
    put_f16(w, 0x4000)
    for _ in range(32):
        w.append(UInt8(3))
    var out = dequantize_tensor(8, "Q8_0", w, 32)
    assert_true(out[0] == Float32(6.0), "dispatcher Q8_0 decode")
    # A type with no decode path refuses BY NAME.
    var msg = String("")
    try:
        _ = dequantize_tensor(15, "Q8_K", filled(292, 0), 256)
    except e:
        msg = String(e)
    assert_true(
        msg.find("dequant_unsupported_dtype") != -1,
        "Q8_K decode must refuse as dequant_unsupported_dtype",
    )
    assert_true(msg.find("Q8_K") != -1, "refusal must name the type")
    # A tabled IQ type through the PLAIN dispatcher refuses
    # as dequant_iq_tables_required (it decodes only
    # through the tabled entry; tabled coverage lives in
    # test_iq_grid.mojo).
    var msg_iq = String("")
    try:
        _ = dequantize_tensor(22, "IQ2_S", filled(82, 0), 256)
    except e:
        msg_iq = String(e)
    assert_true(
        msg_iq.find("dequant_iq_tables_required") != -1,
        "IQ2_S via the plain dispatcher must refuse as"
        + " dequant_iq_tables_required",
    )
    var msg_xs = String("")
    try:
        _ = dequantize_tensor(23, "IQ4_XS", filled(136, 0), 256)
    except e:
        msg_xs = String(e)
    assert_true(
        msg_xs.find("dequant_iq_tables_required") != -1,
        "IQ4_XS via the plain dispatcher must refuse as"
        + " dequant_iq_tables_required",
    )
    # A bad shape refuses BY NAME too.
    var msg2 = String("")
    try:
        _ = dequantize_tensor(8, "Q8_0", filled(10, 0), 32)
    except e:
        msg2 = String(e)
    assert_true(
        msg2.find("dequant_bad_shape") != -1,
        "short Q8_0 bytes must refuse as dequant_bad_shape",
    )


# -- legacy rows (vectors computed by hand from the ggml layouts) ---------------


def test_q4_0_nibbles_around_eight() raises:
    # d = 1.0; every quant byte 0xE4: low nibble 4 -> -4,
    # high nibble 14 -> 6.
    var w = List[UInt8]()
    put_f16(w, 0x3C00)
    for _ in range(16):
        w.append(UInt8(0xE4))
    var out = dequant_q4_0_row(w, 32)
    for i in range(16):
        assert_true(out[i] == Float32(-4.0), "q4_0 low nibble: 4 - 8")
        assert_true(out[i + 16] == Float32(6.0), "q4_0 high nibble: 14 - 8")
    # A byte of 0x08: low 8 -> 0, high 0 -> -8.
    var w2 = List[UInt8]()
    put_f16(w2, 0x3C00)
    w2.append(UInt8(0x08))
    for _ in range(15):
        w2.append(UInt8(0x88))
    var out2 = dequant_q4_0_row(w2, 32)
    assert_true(out2[0] == Float32(0.0), "q4_0 nibble 8 is the zero point")
    assert_true(out2[16] == Float32(-8.0), "q4_0 nibble 0 is -8")


def test_q4_1_scale_and_min() raises:
    # d = 2.0 (0x4000), m = 3.0 (0x4200); byte 0x21:
    # low 1 -> 2*1 + 3 = 5, high 2 -> 2*2 + 3 = 7.
    var w = List[UInt8]()
    put_f16(w, 0x4000)
    put_f16(w, 0x4200)
    w.append(UInt8(0x21))
    for _ in range(15):
        w.append(UInt8(0))
    var out = dequant_q4_1_row(w, 32)
    assert_true(out[0] == Float32(5.0), "q4_1 low: d*q + m")
    assert_true(out[16] == Float32(7.0), "q4_1 high: d*q + m")
    assert_true(out[1] == Float32(3.0), "q4_1 zero quant is the min")


def put_u32_le(mut w: List[UInt8], v: UInt32):
    for i in range(4):
        w.append(UInt8((v >> UInt32(8 * i)) & 0xFF))


def test_q5_0_fifth_bit_pairing() raises:
    # d = 1.0. qh bit 0 set, bit 16 clear, qs[0] = 0x00:
    # element 0 takes the fifth bit (0 + 16 - 16 = 0) while
    # element 16 does not (0 + 0 - 16 = -16). qs[1] = 0xFF
    # with qh bit 1 clear and bit 17 set: element 1 is
    # 15 + 0 - 16 = -1, element 17 is 15 + 16 - 16 = 15.
    # This vector fails if the qh halves are swapped.
    var w = List[UInt8]()
    put_f16(w, 0x3C00)
    put_u32_le(w, UInt32(0x20001))
    w.append(UInt8(0x00))
    w.append(UInt8(0xFF))
    for _ in range(14):
        w.append(UInt8(0))
    var out = dequant_q5_0_row(w, 32)
    assert_true(out[0] == Float32(0.0), "q5_0 element 0 has fifth bit")
    assert_true(out[16] == Float32(-16.0), "q5_0 element 16 has none")
    assert_true(out[1] == Float32(-1.0), "q5_0 element 1: 15 - 16")
    assert_true(out[17] == Float32(15.0), "q5_0 element 17: 15 + 16 - 16")
    assert_true(out[2] == Float32(-16.0), "q5_0 untouched quant is -16")


def test_q5_1_fifth_bit_with_min() raises:
    # d = 2.0, m = 1.0, qh bit 0 set, qs[0] = 0x00:
    # element 0: 2*16 + 1 = 33; element 16: 2*0 + 1 = 1.
    var w = List[UInt8]()
    put_f16(w, 0x4000)
    put_f16(w, 0x3C00)
    put_u32_le(w, UInt32(1))
    w.append(UInt8(0x00))
    for _ in range(15):
        w.append(UInt8(0))
    var out = dequant_q5_1_row(w, 32)
    assert_true(out[0] == Float32(33.0), "q5_1 element 0: d*32q + m")
    assert_true(out[16] == Float32(1.0), "q5_1 element 16 is the min")


def test_q8_1_values_ignore_the_sum_field() raises:
    # d = 0.5; the s field (here deliberately wrong, 0) must
    # not enter the values: out = 0.5 * signed quant.
    var w = List[UInt8]()
    put_f16(w, 0x3800)
    put_f16(w, 0x0000)
    for i in range(32):
        w.append(UInt8(i - 16))
    var out = dequant_q8_1_row(w, 32)
    for i in range(32):
        assert_true(
            out[i] == Float32(i - 16) * Float32(0.5),
            "q8_1 element " + String(i) + " is d * q",
        )


def test_iq4_nl_full_codebook() raises:
    # d = 1.0; quant byte i is (i | (15 - i) << 4), so element
    # i reads codebook[i] and element i + 16 codebook[15 - i].
    var w = List[UInt8]()
    put_f16(w, 0x3C00)
    for i in range(16):
        w.append(UInt8(i | ((15 - i) << 4)))
    var out = dequant_iq4_nl_row(w, 32)
    var table = [
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113,
    ]
    for i in range(16):
        assert_true(
            out[i] == Float32(table[i]),
            "iq4_nl element " + String(i) + " is codebook[" + String(i) + "]",
        )
        assert_true(
            out[i + 16] == Float32(table[15 - i]),
            "iq4_nl high nibble reads the codebook in reverse here",
        )


def test_plain_integer_and_f64_rows() raises:
    var w8 = List[UInt8]()
    for v in [0, 127, 128, 255]:
        w8.append(UInt8(v))
    var o8 = dequant_i8_row(w8, 4)
    assert_true(o8[0] == Float32(0.0), "i8 zero")
    assert_true(o8[1] == Float32(127.0), "i8 max")
    assert_true(o8[2] == Float32(-128.0), "i8 min")
    assert_true(o8[3] == Float32(-1.0), "i8 -1")

    var w16 = List[UInt8]()
    for v in [1000, -1000]:
        var u = v if v >= 0 else v + 65536
        w16.append(UInt8(u & 0xFF))
        w16.append(UInt8((u >> 8) & 0xFF))
    var o16 = dequant_i16_row(w16, 2)
    assert_true(o16[0] == Float32(1000.0), "i16 1000")
    assert_true(o16[1] == Float32(-1000.0), "i16 -1000")

    var w32 = List[UInt8]()
    put_u32_le(w32, UInt32(100000))
    put_u32_le(w32, UInt32(4294867296))
    var o32 = dequant_i32_row(w32, 2)
    assert_true(o32[0] == Float32(100000.0), "i32 100000 exact")
    assert_true(o32[1] == Float32(-100000.0), "i32 -100000 exact")

    var w64 = List[UInt8]()
    for i in range(8):
        w64.append(UInt8((1099511627776 >> (8 * i)) & 0xFF))
    w64.append(UInt8(253))
    for _ in range(7):
        w64.append(UInt8(255))
    var o64 = dequant_i64_row(w64, 2)
    assert_true(o64[0] == Float32(1099511627776.0), "i64 2^40 exact")
    assert_true(o64[1] == Float32(-3.0), "i64 -3 exact")

    var wf = List[UInt8]()
    # f64 1.5 = 0x3FF8000000000000, -2.25 = 0xC002000000000000.
    for i in range(8):
        wf.append(UInt8((0x3FF8000000000000 >> (8 * i)) & 0xFF))
    for i in range(8):
        wf.append(UInt8((0xC002000000000000 >> (8 * i)) & 0xFF))
    var of = dequant_f64_row(wf, 2)
    assert_true(of[0] == Float32(1.5), "f64 1.5 narrows exactly")
    assert_true(of[1] == Float32(-2.25), "f64 -2.25 narrows exactly")


def test_dispatcher_refuses_sized_but_undecoded_by_name() raises:
    # One refusal per sized type with no decode path: the
    # dispatcher names the type instead of guessing. (The
    # grid IQ types left this list when their decoders
    # landed, and IQ4_XS left it with its own decoder:
    # through the plain dispatcher they now refuse as
    # dequant_iq_tables_required, covered in
    # test_iq_grid.mojo.)
    var cases = List[Tuple[Int, String, Int, Int]]()
    cases.append((15, "Q8_K", 292, 256))
    cases.append((39, "MXFP4", 17, 32))
    for c in cases:
        var msg = String("")
        try:
            _ = dequantize_tensor(c[0], c[1], filled(c[2], 0), c[3])
        except e:
            msg = String(e)
        assert_true(
            msg.find("dequant_unsupported_dtype") != -1,
            c[1] + " decode must refuse as dequant_unsupported_dtype",
        )
        assert_true(msg.find(c[1]) != -1, "refusal must name " + c[1])


# -- model wiring: decode-at-load, end to end -----------------------------------
#
# A tiny muse-glimmer file (the test_model_layer shape:
# hidden 32, ffn 64, q_heads 4, kv_heads 2, head_dim 8,
# vocab 16, one sliding layer) built three ways from ONE
# value set whose entries are multiples of 0.25 in [-4, 4]:
#   mode 0: every tensor F32 (the twin).
#   mode 1: matrices stored Q8_0 with d = 0.25, so the stored
#           form decodes back to the twin's values EXACTLY;
#           norms stay F32, as real files keep them.
#   mode 2: mode 1, but attn_q is stored IQ2_S (raw zero
#           payload): with the grid decode switch on (the
#           default) the slot decodes at load (d = 0, so
#           all-zero values) and the projection runs the
#           F32 arm; with the switch off (the opt-out) the
#           slot loads bytes-only and the projection must
#           refuse BY NAME at compute, the pre-decoder
#           behavior read back exactly.

comptime TH = 32
comptime TFF = 64
comptime TQH = 4
comptime TKVH = 2
comptime THD = 8
comptime TVOCAB = 16


def _qv(seed: Int, i: Int) -> Float32:
    var r = (seed * 7919 + i * 104729 + 13) % 33
    return Float32(r - 16) * Float32(0.25)


def _qvals(n: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(_qv(seed, i))
    return out^


def _norm_vals(n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(Float32(0.9) + Float32(i % 7) * Float32(0.03))
    return out^


def _f32_payload(vals: List[Float32]) -> List[UInt8]:
    var w = List[UInt8](capacity=len(vals) * 4)
    for i in range(len(vals)):
        var tmp = List[Float32](capacity=1)
        tmp.append(vals[i])
        var u = tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]
        put_u32_le(w, u)
    return w^


def _q8_payload(vals: List[Float32]) -> List[UInt8]:
    # d = 0.25 exactly (f16 0x3400); q = v * 4 is an exact
    # integer in [-16, 16] for every generator value.
    var w = List[UInt8]()
    var blocks = len(vals) // 32
    for b in range(blocks):
        put_f16(w, 0x3400)
        for j in range(32):
            var q = Int(vals[b * 32 + j] * Float32(4.0))
            w.append(UInt8(q & 0xFF))
    return w^


struct _TSpec(Copyable, Movable):
    var name: String
    var dims: List[Int]
    var type_id: Int
    var payload: List[UInt8]

    def __init__(
        out self,
        name: String,
        var dims: List[Int],
        type_id: Int,
        var payload: List[UInt8],
    ):
        self.name = name
        self.dims = dims^
        self.type_id = type_id
        self.payload = payload^


def _spec(
    name: String, rows: Int, cols: Int, vals: List[Float32], mode: Int, is_norm: Bool
) -> _TSpec:
    var dims = List[Int]()
    dims.append(cols)
    if rows != 1:
        dims.append(rows)
    if mode == 0 or is_norm:
        return _TSpec(name, dims^, 0, _f32_payload(vals))
    return _TSpec(name, dims^, 8, _q8_payload(vals))


def _m_u32(mut b: List[UInt8], key: String, v: Int):
    put_str(b, key)
    put_u32(b, 4)
    put_u32(b, UInt32(v))


def _m_f32(mut b: List[UInt8], key: String, v: Float32):
    put_str(b, key)
    put_u32(b, 6)
    var tmp = List[Float32](capacity=1)
    tmp.append(v)
    put_u32(b, tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0])


def _m_str(mut b: List[UInt8], key: String, v: String):
    put_str(b, key)
    put_u32(b, 8)
    put_str(b, v)


def _build_tiny(path: String, mode: Int) raises:
    var specs = List[_TSpec]()
    specs.append(
        _spec("token_embd.weight", TVOCAB, TH, _qvals(TVOCAB * TH, 5), mode, False)
    )
    specs.append(
        _spec("output_norm.weight", 1, TH, _norm_vals(TH), mode, True)
    )
    specs.append(
        _spec("output.weight", TVOCAB, TH, _qvals(TVOCAB * TH, 9), mode, False)
    )
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((TH, 1))
    shapes.append((TQH * THD, TH))
    shapes.append((TKVH * THD, TH))
    shapes.append((TKVH * THD, TH))
    shapes.append((THD, 1))
    shapes.append((THD, 1))
    shapes.append((TH, TQH * THD))
    shapes.append((TQH * THD, TH))
    shapes.append((TH, 1))
    shapes.append((TH, 1))
    shapes.append((TFF, TH))
    shapes.append((TFF, TH))
    shapes.append((TH, TFF))
    shapes.append((TH, 1))
    var suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "attn_gate.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "post_ffw_norm.weight",
    ]
    var norm_idx = [0, 4, 5, 8, 9, 13]
    for i in range(len(suffixes)):
        var is_norm = False
        for j in range(len(norm_idx)):
            if norm_idx[j] == i:
                is_norm = True
        var rows = shapes[i][0]
        var cols = shapes[i][1]
        var vals = (
            _norm_vals(rows * cols) if is_norm else _qvals(rows * cols, 100 + i * 31)
        )
        var spec = _spec(
            "blk.0." + suffixes[i], rows, cols, vals, mode, is_norm
        )
        if mode == 2 and suffixes[i] == "attn_q.weight":
            # IQ2_S sabotage: 1024 elements = 4 blocks of 82
            # bytes, payload all zero. Loads; must refuse at
            # compute, by name.
            spec = _TSpec(spec.name, spec.dims.copy(), 22, filled(328, 0))
        specs.append(spec^)

    var meta = List[UInt8]()
    var count = 0
    _m_str(meta, "general.architecture", "muse-glimmer")
    count += 1
    _m_str(meta, "general.name", "tiny-h4")
    count += 1
    _m_u32(meta, "muse-glimmer.block_count", 1)
    count += 1
    _m_u32(meta, "muse-glimmer.context_length", 64)
    count += 1
    _m_u32(meta, "muse-glimmer.embedding_length", TH)
    count += 1
    _m_u32(meta, "muse-glimmer.feed_forward_length", TFF)
    count += 1
    _m_u32(meta, "muse-glimmer.attention.head_count", TQH)
    count += 1
    _m_u32(meta, "muse-glimmer.attention.head_count_kv", TKVH)
    count += 1
    _m_u32(meta, "muse-glimmer.attention.key_length", THD)
    count += 1
    _m_u32(meta, "muse-glimmer.attention.value_length", THD)
    count += 1
    _m_u32(meta, "muse-glimmer.attention.sliding_window", 4)
    count += 1
    _m_f32(meta, "muse-glimmer.attention.layer_norm_rms_epsilon", Float32(1.0e-5))
    count += 1
    _m_f32(meta, "muse-glimmer.rope.freq_base", Float32(500000.0))
    count += 1
    _m_f32(meta, "muse-glimmer.final_logit_softcapping", Float32(20.0))
    count += 1
    _m_f32(meta, "muse-glimmer.logit_scale", Float32(0.1961161345243454))
    count += 1
    put_str(meta, "muse-glimmer.attention.sliding_window_pattern")
    put_u32(meta, 9)
    put_u32(meta, 7)
    put_u64(meta, 1)
    meta.append(UInt8(1))
    count += 1
    put_str(meta, "tokenizer.ggml.tokens")
    put_u32(meta, 9)
    put_u32(meta, 8)
    put_u64(meta, UInt64(TVOCAB))
    for i in range(TVOCAB):
        put_str(meta, "t" + String(i))
    count += 1
    _m_u32(meta, "tokenizer.ggml.eos_token_id", 15)
    count += 1

    var offsets = List[Int]()
    var cur = 0
    for i in range(len(specs)):
        offsets.append(cur)
        cur += len(specs[i].payload)
        while cur % 32 != 0:
            cur += 1
    var hdr = List[UInt8]()
    put_u32(hdr, 0x46554747)
    put_u32(hdr, 3)
    put_u64(hdr, UInt64(len(specs)))
    put_u64(hdr, UInt64(count))
    for i in range(len(meta)):
        hdr.append(meta[i])
    for i in range(len(specs)):
        put_str(hdr, specs[i].name)
        put_u32(hdr, UInt32(len(specs[i].dims)))
        for d in range(len(specs[i].dims)):
            put_u64(hdr, UInt64(specs[i].dims[d]))
        put_u32(hdr, UInt32(specs[i].type_id))
        put_u64(hdr, UInt64(offsets[i]))
    while len(hdr) % 32 != 0:
        hdr.append(UInt8(0))
    var out = List[UInt8]()
    for i in range(len(hdr)):
        out.append(hdr[i])
    var data_start = len(out)
    for i in range(len(specs)):
        while len(out) - data_start < offsets[i]:
            out.append(UInt8(0))
        for j in range(len(specs[i].payload)):
            out.append(specs[i].payload[j])
    write_file(path, out)


def _max_abs_diff(a: List[Float32], b: List[Float32]) -> Float32:
    var m = Float32(0.0)
    for i in range(len(a)):
        var d = a[i] - b[i]
        if d < 0:
            d = -d
        if d > m:
            m = d
    return m


def test_decoded_q8_0_model_matches_f32_twin() raises:
    var path_a = "/tmp/test_dequant_rows_twin_f32.gguf"
    var path_b = "/tmp/test_dequant_rows_twin_q8.gguf"
    _build_tiny(path_a, 0)
    _build_tiny(path_b, 1)
    var a = GlimmerModel.open(path_a)
    var b = GlimmerModel.open(path_b)
    # The decoded slot really carries values, not just bytes.
    var slot_b = b.slot(0, 1)
    assert_equal(slot_b.type_id, 8)
    assert_equal(len(slot_b.values), slot_b.rows * slot_b.cols)
    # Embedding: the decode arm serves the twin's exact rows.
    var ea = a.embed_token(3)
    var eb = b.embed_token(3)
    assert_equal(len(ea), len(eb))
    for j in range(len(ea)):
        assert_true(ea[j] == eb[j], "decoded embedding row must be exact")
    # Full forward and logits: identical values through
    # identical arithmetic, so the outputs agree to the last
    # bit in principle; 1e-6 leaves room for nothing but a
    # genuinely different code path.
    var toks = List[Int]()
    toks.append(1)
    toks.append(2)
    toks.append(3)
    var ha = a.forward_rows(toks.copy())
    var hb = b.forward_rows(toks.copy())
    assert_true(
        _max_abs_diff(ha, hb) <= Float32(1.0e-6),
        "decoded model's hidden row must match the F32 twin",
    )
    var la = a.logits(ha)
    var lb = b.logits(hb)
    assert_true(
        _max_abs_diff(la, lb) <= Float32(1.0e-6),
        "decoded model's logits must match the F32 twin",
    )


def test_grid_iq_slot_decodes_at_load() raises:
    # Switch on (the default): the IQ2_S slot decodes at
    # load. Its payload is all zeros, so d = 0 and every
    # decoded value is zero; the forward runs the F32 arm
    # instead of refusing.
    var path = "/tmp/test_dequant_rows_iq2s_model.gguf"
    _build_tiny(path, 2)
    var model = GlimmerModel.open(path)
    # Layer suffix order: 0 attn_norm, 1 attn_q (the
    # mode-2 IQ2_S tensor), 2 attn_k, ...
    assert_equal(model.layer_weights[1].type_id, 22)
    assert_equal(len(model.layer_weights[1].values), TH * TH)
    for i in range(len(model.layer_weights[1].values)):
        assert_true(
            model.layer_weights[1].values[i] == Float32(0.0),
            "zero-payload IQ2_S decodes to zero values",
        )
    var toks = List[Int]()
    toks.append(1)
    _ = model.forward_rows(toks)


def test_grid_iq_slot_opt_out_refuses_at_compute_by_name() raises:
    # Switch off (MOJO_ENGINE_DEQUANT_IQ_GRID=0's read-back):
    # the slot loads bytes-only and the projection refuses
    # BY NAME at compute, exactly the pre-decoder behavior.
    var path = "/tmp/test_dequant_rows_iq2s_model_off.gguf"
    _build_tiny(path, 2)
    var model = GlimmerModel.open_configured(
        path, False, String("src/kernels/iq/tables")
    )
    var toks = List[Int]()
    toks.append(1)
    var msg = String("")
    try:
        _ = model.forward_rows(toks)
    except e:
        msg = String(e)
    assert_true(
        msg.find("model_unsupported_dtype") != -1,
        "an IQ2_S projection must refuse as model_unsupported_dtype",
    )
    assert_true(msg.find("IQ2_S") != -1, "the refusal must name IQ2_S")


# -- loader sizing (the coverage table's stage one) -----------------------------


def test_sizing_table_all_named_types() raises:
    # One block of every sized type, byte length from the
    # loader's own geometry. (type_id, elements, bytes).
    var cases = List[Tuple[Int, Int, Int]]()
    cases.append((0, 256, 1024))  # F32
    cases.append((1, 256, 512))  # F16
    cases.append((30, 256, 512))  # BF16
    cases.append((2, 32, 18))  # Q4_0
    cases.append((3, 32, 20))  # Q4_1
    cases.append((6, 32, 22))  # Q5_0
    cases.append((7, 32, 24))  # Q5_1
    cases.append((8, 32, 34))  # Q8_0
    cases.append((9, 32, 36))  # Q8_1
    cases.append((10, 256, 84))  # Q2_K
    cases.append((11, 256, 110))  # Q3_K
    cases.append((12, 256, 144))  # Q4_K
    cases.append((13, 256, 176))  # Q5_K
    cases.append((14, 256, 210))  # Q6_K
    cases.append((15, 256, 292))  # Q8_K
    cases.append((16, 256, 66))  # IQ2_XXS
    cases.append((17, 256, 74))  # IQ2_XS
    cases.append((18, 256, 98))  # IQ3_XXS (98 since the
    # 2026-12-02 sizing correction; the H4 audit's 50 was
    # IQ1_S's size carried over by mistake)
    cases.append((19, 256, 50))  # IQ1_S
    cases.append((20, 32, 18))  # IQ4_NL
    cases.append((21, 256, 110))  # IQ3_S
    cases.append((22, 256, 82))  # IQ2_S
    cases.append((23, 256, 136))  # IQ4_XS
    cases.append((24, 256, 256))  # I8
    cases.append((25, 256, 512))  # I16
    cases.append((26, 256, 1024))  # I32
    cases.append((27, 256, 2048))  # I64
    cases.append((28, 256, 2048))  # F64
    cases.append((29, 256, 56))  # IQ1_M
    cases.append((39, 32, 17))  # MXFP4
    for c in cases:
        assert_true(ggml_sized(c[0]), "type id " + String(c[0]) + " is sized")
        assert_equal(
            ggml_byte_len(c[0], c[1]),
            c[2],
        )
    # Two blocks cost exactly twice one block.
    assert_equal(ggml_byte_len(22, 512), 164)
    assert_equal(ggml_byte_len(2, 64), 36)
    # Not whole blocks: no size.
    assert_equal(ggml_byte_len(22, 100), -1)
    assert_equal(ggml_byte_len(2, 33), -1)


def test_sizing_refusals_stay_named() raises:
    # TQ1_0 / TQ2_0 are deliberately NOT sized (their ternary
    # packing is held in no project source), and unassigned
    # ids are not sized either.
    assert_true(not ggml_sized(34), "TQ1_0 stays unsized")
    assert_true(not ggml_sized(35), "TQ2_0 stays unsized")
    assert_true(not ggml_sized(999), "id 999 stays unsized")
    assert_equal(ggml_byte_len(34, 256), -1)
    assert_equal(ggml_byte_len(35, 256), -1)
    assert_equal(ggml_byte_len(999, 4), -1)


def put_u32(mut b: List[UInt8], v: UInt32):
    for i in range(4):
        b.append(UInt8((v >> UInt32(8 * i)) & 0xFF))


def put_u64(mut b: List[UInt8], v: UInt64):
    for i in range(8):
        b.append(UInt8((v >> UInt64(8 * i)) & 0xFF))


def put_str(mut b: List[UInt8], s: String):
    put_u64(b, UInt64(s.byte_length()))
    for byte in s.bytes():
        b.append(byte)


def write_file(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(data)


def build_one_tensor_file(type_id: UInt32, dim: UInt64) -> List[UInt8]:
    var b = List[UInt8]()
    b.append(0x47)
    b.append(0x47)
    b.append(0x55)
    b.append(0x46)
    put_u32(b, 3)
    put_u64(b, 1)
    put_u64(b, 0)
    put_str(b, "w.coverage")
    put_u32(b, 1)
    put_u64(b, dim)
    put_u32(b, type_id)
    put_u64(b, 0)
    var data_start = ((len(b) + 31) // 32) * 32
    while len(b) < data_start:
        b.append(0)
    for _ in range(1024):
        b.append(0xAB)
    return b^


def test_sized_iq_file_parses_and_serves_bytes() raises:
    # An IQ2_S tensor (David's Qwen UD3 majority type) now
    # parses and byte-serves at exactly 82 bytes per 256.
    var path = "/tmp/test_dequant_rows_iq2s.gguf"
    write_file(path, build_one_tensor_file(22, 256))
    var model = parse_gguf(path)
    var info = model.tensor_info("w.coverage")
    assert_equal(info.type_name(), "IQ2_S")
    assert_equal(info.byte_len(), 82)
    var raw = model.tensor_bytes("w.coverage")
    assert_equal(len(raw), 82)
    assert_equal(Int(raw[0]), 0xAB)


def test_tq_files_refuse_byte_access_by_name() raises:
    # One refusal test per unsized ternary type: the refusal
    # names the type the file actually contains.
    for tid in [UInt32(34), UInt32(35)]:
        var path = "/tmp/test_dequant_rows_tq" + String(tid) + ".gguf"
        write_file(path, build_one_tensor_file(tid, 256))
        var model = parse_gguf(path)
        var msg = String("")
        try:
            _ = model.tensor_bytes("w.coverage")
        except e:
            msg = String(e)
        assert_true(
            msg.find("gguf_unsupported_tensor_type") != -1,
            "ternary byte access must refuse as gguf_unsupported_tensor_type",
        )
        var want = "TQ1_0" if tid == 34 else "TQ2_0"
        assert_true(
            msg.find(want) != -1, "refusal must name " + want
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
