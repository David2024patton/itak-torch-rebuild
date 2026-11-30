# test_loader_fuzz.mojo - the GGUF parser's bounded mutation sweep.
#
# Lane H1 (loader hardening), scope item 5: the fuzz entry point.
# MAX 26.7 / Mojo 1.2 ships no libFuzzer-style harness (no fuzz
# subcommand, no fuzz target support in the toolchain), so the
# entry point the toolchain DOES support is this deterministic,
# bounded sweep, run by the normal test gate:
#
#   - every strict prefix of a known-good file (every truncation
#     length) must refuse, and refuse by name (a gguf_* error);
#   - every single-byte corruption of that file (two masks, every
#     offset) must either parse or refuse by name; a crash, a
#     hang, or an unnamed error fails the suite.
#
# The corpus is fixed (no randomness), so a failure reproduces
# byte for byte. The malformed-file corpus with one named case
# per refusal lives in test_loader_corpus.mojo.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import parse_gguf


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


def build_sweep_file() -> List[UInt8]:
    """One string kv, one F32 tensor, alignment padding, data."""
    var b = List[UInt8]()
    b.append(0x47)
    b.append(0x47)
    b.append(0x55)
    b.append(0x46)
    put_u32(b, 3)
    put_u64(b, 1)
    put_u64(b, 1)
    put_str(b, "general.architecture")
    put_u32(b, 8)
    put_str(b, "synth")
    put_str(b, "w.f32")
    put_u32(b, 1)
    put_u64(b, 4)
    put_u32(b, 0)
    put_u64(b, 0)
    var data_start = ((len(b) + 31) // 32) * 32
    while len(b) < data_start:
        b.append(0)
    for i in range(16):
        b.append(UInt8(i * 7 + 1))
    return b^


def write_file(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(data)


def refusal_of(path: String) -> String:
    try:
        _ = parse_gguf(path)
        return String("")
    except e:
        return String(e)


def test_fuzz_every_truncation_refuses_by_name() raises:
    var full = build_sweep_file()
    var path = "/tmp/test_loader_fuzz_trunc.gguf"
    var cases = 0
    for cut in range(len(full)):
        var b = List[UInt8]()
        for i in range(cut):
            b.append(full[i])
        write_file(path, b)
        var msg = refusal_of(path)
        assert_true(
            msg != "",
            "truncation to "
            + String(cut)
            + " bytes must refuse, not parse",
        )
        assert_true(
            msg.find("gguf_") != -1,
            "truncation to "
            + String(cut)
            + " bytes must refuse by name, got: "
            + msg,
        )
        cases += 1
    assert_equal(cases, len(full))


def test_fuzz_single_byte_corruptions() raises:
    var full = build_sweep_file()
    var path = "/tmp/test_loader_fuzz_flip.gguf"
    var masks = List[Int]()
    masks.append(0xFF)
    masks.append(0x01)
    var cases = 0
    var refused = 0
    var accepted = 0
    for m in range(len(masks)):
        for i in range(len(full)):
            var b = full.copy()
            b[i] = full[i] ^ UInt8(masks[m])
            write_file(path, b)
            var msg = refusal_of(path)
            if msg == "":
                accepted += 1
            else:
                assert_true(
                    msg.find("gguf_") != -1,
                    "corruption at offset "
                    + String(i)
                    + " with mask "
                    + String(masks[m])
                    + " must refuse by name, got: "
                    + msg,
                )
                refused += 1
            cases += 1
    assert_equal(cases, 2 * len(full))
    # Both outcomes must actually occur: header corruptions
    # refuse, tensor-data corruptions are opaque bytes and parse.
    assert_true(refused > 0, "sweep must exercise refusals")
    assert_true(accepted > 0, "sweep must exercise acceptances")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
