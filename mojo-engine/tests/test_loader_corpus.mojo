# test_loader_corpus.mojo - the GGUF loader's malformed-file corpus.
#
# Lane H1 (loader hardening): one crafted bad file per case, each
# asserting the specific named refusal the parser must produce.
# The round-trip and first refusal proofs live in
# test_loader_full.mojo; this file is the systematic corpus the
# queue brief calls for: truncated headers and directories,
# lying offsets and lengths, oversized counts, bad alignment,
# short tensor data. Every case is a file the parser must refuse
# BY NAME (a gguf_* error), never crash on and never accept.

from std.testing import TestSuite, assert_true

from gguf.loader import parse_gguf


# -- synthetic file writer (same pattern as test_loader_full) -----------------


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


def put_header(
    mut b: List[UInt8], tensor_count: UInt64, metadata_count: UInt64
):
    b.append(0x47)
    b.append(0x47)
    b.append(0x55)
    b.append(0x46)
    put_u32(b, 3)
    put_u64(b, tensor_count)
    put_u64(b, metadata_count)


def put_kv_header(mut b: List[UInt8], key: String, type_id: UInt32):
    put_str(b, key)
    put_u32(b, type_id)


def write_file(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(data)


def refusal_of(path: String) -> String:
    try:
        _ = parse_gguf(path)
        return String("")
    except e:
        return String(e)


def assert_refusal(path: String, name: String, why: String) raises:
    var msg = refusal_of(path)
    assert_true(msg != "", why + ": file must refuse, not parse")
    assert_true(
        msg.find(name) != -1,
        why + ": refusal must be " + name + ", got: " + msg,
    )


# -- truncation family ---------------------------------------------------------


def test_corpus_empty_file() raises:
    var path = "/tmp/test_loader_corpus_empty.gguf"
    write_file(path, List[UInt8]())
    assert_refusal(path, "gguf_truncated", "empty file")


def test_corpus_truncated_header_counts() raises:
    # Magic and version only; the two count fields are missing.
    var b = List[UInt8]()
    b.append(0x47)
    b.append(0x47)
    b.append(0x55)
    b.append(0x46)
    put_u32(b, 3)
    put_u32(b, 1)
    var path = "/tmp/test_loader_corpus_trunc_counts.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "header cut inside counts")


def test_corpus_truncated_tensor_directory() raises:
    # Header promises two tensors; the directory holds one entry
    # and then the file ends.
    var b = List[UInt8]()
    put_header(b, 2, 0)
    put_str(b, "w.one")
    put_u32(b, 1)
    put_u64(b, 4)
    put_u32(b, 0)
    put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_trunc_dir.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "directory cut after one entry")


def test_corpus_truncated_metadata_value() raises:
    # A u64 metadata value with only 3 of its 8 bytes present.
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_kv_header(b, "synth.u64", 10)
    b.append(1)
    b.append(2)
    b.append(3)
    var path = "/tmp/test_loader_corpus_trunc_value.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "metadata value cut short")


def test_corpus_short_tensor_data() raises:
    # Directory and header are whole; the tensor data region is
    # one byte short of the declared range.
    var b = List[UInt8]()
    put_header(b, 1, 0)
    put_str(b, "w.f32")
    put_u32(b, 1)
    put_u64(b, 4)
    put_u32(b, 0)
    put_u64(b, 0)
    var data_start = ((len(b) + 31) // 32) * 32
    while len(b) < data_start:
        b.append(0)
    for _ in range(15):
        b.append(0x11)
    var path = "/tmp/test_loader_corpus_short_data.gguf"
    write_file(path, b)
    assert_refusal(
        path, "gguf_tensor_out_of_bounds", "tensor data one byte short"
    )


# -- oversized counts and lying lengths ----------------------------------------


def test_corpus_oversized_tensor_count() raises:
    var b = List[UInt8]()
    put_header(b, 1099511627776, 0)
    var path = "/tmp/test_loader_corpus_big_tcount.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "tensor count 2^40, no directory")


def test_corpus_oversized_metadata_count() raises:
    var b = List[UInt8]()
    put_header(b, 0, 1099511627776)
    var path = "/tmp/test_loader_corpus_big_mcount.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "metadata count 2^40, no entries")


def test_corpus_count_length_overflow() raises:
    var b = List[UInt8]()
    put_header(b, 9223372036854775808, 0)
    var path = "/tmp/test_loader_corpus_count_overflow.gguf"
    write_file(path, b)
    assert_refusal(
        path, "gguf_length_overflow", "tensor count 2^63 cannot fit"
    )


def test_corpus_lying_string_length() raises:
    # The metadata key declares a million bytes; the file has 4.
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_u64(b, 1000000)
    put_str(b, "ab")
    var path = "/tmp/test_loader_corpus_lying_strlen.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "string length lies past EOF")


def test_corpus_lying_array_length() raises:
    # A u8 array declaring a million elements with none present:
    # the at-least-one-byte-per-element rule refuses it up front.
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_kv_header(b, "synth.arr", 9)
    put_u32(b, 0)
    put_u64(b, 1000000)
    var path = "/tmp/test_loader_corpus_lying_arrlen.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "array length lies past EOF")


def test_corpus_truncated_array_strings() raises:
    # A string array of two whose second string is cut mid-body.
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_kv_header(b, "synth.arr_str", 9)
    put_u32(b, 8)
    put_u64(b, 2)
    put_str(b, "aa")
    put_u64(b, 5)
    b.append(0x62)
    b.append(0x62)
    var path = "/tmp/test_loader_corpus_trunc_arrstr.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_truncated", "array string cut mid-body")


# -- format violations -----------------------------------------------------------


def test_corpus_bad_alignment_value() raises:
    # 48 is not a power of two (the 3 and 0 cases ride with the
    # alignment fix in test_loader_full).
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_kv_header(b, "general.alignment", 4)
    put_u32(b, 48)
    var path = "/tmp/test_loader_corpus_align48.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_invalid_format", "alignment 48")


def test_corpus_too_many_dims() raises:
    var b = List[UInt8]()
    put_header(b, 1, 0)
    put_str(b, "w.deep")
    put_u32(b, 5)
    for _ in range(5):
        put_u64(b, 2)
    put_u32(b, 0)
    put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_dims5.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_invalid_format", "dimension count 5")


def test_corpus_zero_dims() raises:
    var b = List[UInt8]()
    put_header(b, 1, 0)
    put_str(b, "w.scalar")
    put_u32(b, 0)
    put_u32(b, 0)
    put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_dims0.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_invalid_format", "dimension count 0")


def test_corpus_duplicate_tensor_name() raises:
    var b = List[UInt8]()
    put_header(b, 2, 0)
    for _ in range(2):
        put_str(b, "w.dup")
        put_u32(b, 1)
        put_u64(b, 4)
        put_u32(b, 0)
        put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_dup.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_invalid_format", "duplicate tensor name")


def test_corpus_non_utf8_tensor_name() raises:
    var b = List[UInt8]()
    put_header(b, 1, 0)
    put_u64(b, 2)
    b.append(0xFF)
    b.append(0xFE)
    put_u32(b, 1)
    put_u64(b, 4)
    put_u32(b, 0)
    put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_nonutf8.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_invalid_utf8", "tensor name not UTF-8")


def test_corpus_nested_array_metadata() raises:
    # GGUF arrays cannot nest; element type 9 (array) must refuse.
    var b = List[UInt8]()
    put_header(b, 0, 1)
    put_kv_header(b, "synth.nested", 9)
    put_u32(b, 9)
    put_u64(b, 1)
    var path = "/tmp/test_loader_corpus_nested.gguf"
    write_file(path, b)
    assert_refusal(
        path, "gguf_unknown_metadata_type", "array of arrays is not GGUF"
    )


def test_corpus_version_4() raises:
    var b = List[UInt8]()
    b.append(0x47)
    b.append(0x47)
    b.append(0x55)
    b.append(0x46)
    put_u32(b, 4)
    put_u64(b, 0)
    put_u64(b, 0)
    var path = "/tmp/test_loader_corpus_version4.gguf"
    write_file(path, b)
    assert_refusal(path, "gguf_unsupported_version", "version 4")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
