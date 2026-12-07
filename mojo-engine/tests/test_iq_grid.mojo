# test_iq_grid.mojo - the tabled IQ decoders' proof.
#
# Three layers, mirroring how the decode arm is wired:
#   1. Reference vectors: tests/fixtures/iq_vectors.bin
#      holds, per tabled type (the seven grid types plus
#      IQ4_XS), five synthetic 256-element blocks plus the
#      expected F32 outputs computed by
#      tests/gen_iq_vectors.py, an INDEPENDENT Python
#      transcription of ggml's reference dequantizers
#      working from the same codebook tables. The engine
#      decoders must reproduce the expected values; the
#      worst absolute difference per type is printed and
#      asserted. (IQ dequant is table lookup plus scale
#      math on small integers and dyadic scales: every
#      intermediate is exact in f32, so the honest
#      expectation is a worst difference of exactly 0.0,
#      and that is what is asserted; the printed number
#      is the measured one.)
#   2. Table loader refusals: missing manifest, malformed
#      manifest, and a truncated table file each refuse
#      BY NAME (fixtures under tests/fixtures/iq_tables_*).
#      Each iq_tables_* directory is a full table set with
#      exactly one planted mutation:
#        iq_tables_nomanifest    no manifest.tsv at all
#                                (iq_tables_manifest_missing)
#        iq_tables_badmanifest   a malformed manifest row
#                                (iq_tables_manifest_malformed)
#        iq_tables_badelem       a manifest row naming a bad
#                                element type
#                                (iq_tables_manifest_malformed)
#        iq_tables_swappedfiles  two manifest rows swapped
#                                between files
#                                (iq_tables_manifest_malformed)
#        iq_tables_noversion     the format_version row is
#                                absent
#                                (iq_tables_manifest_malformed)
#        iq_tables_version2      format_version 2
#                                (unsupported IQ table format
#                                version 2)
#        iq_tables_badsize       one table file truncated
#                                (iq_tables_bad_size)
#        iq_tables_badhash       one table file byte-flipped
#                                (iq_tables_bad_hash)
#   3. Dispatcher contract: the plain dispatcher refuses
#      tabled types as dequant_iq_tables_required; the
#      tabled dispatcher with the switch off refuses with
#      the EXACT pre-decoder dequant_unsupported_dtype
#      message; with the switch on it decodes.
#
# Paths are relative to the engine root: run_tests.sh
# runs every suite from there.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import f32_from_bits
from kernels.dequant.dequant import dequantize_tensor, dequantize_tensor_tabled, iq4nl_value
from kernels.iq.tables import IqTables, load_iq_tables

comptime TABLES_DIR = "src/kernels/iq/tables"
comptime VECTORS = "tests/fixtures/iq_vectors.bin"


def _read_all(path: String) raises -> List[UInt8]:
    var f = open(path, "r")
    var n = Int(f.seek(0, 2))
    _ = f.seek(0, 0)
    var data = f.read_bytes(n)
    f.close()
    return data^


def _u32_at(b: List[UInt8], off: Int) -> Int:
    return (
        Int(b[off])
        | (Int(b[off + 1]) << 8)
        | (Int(b[off + 2]) << 16)
        | (Int(b[off + 3]) << 24)
    )


def _f32_at(b: List[UInt8], off: Int) -> Float32:
    return f32_from_bits(UInt32(_u32_at(b, off)))


def _zeros(n: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        out.append(UInt8(0))
    return out^


def _type_name(type_id: Int) -> String:
    if type_id == 16:
        return "IQ2_XXS"
    if type_id == 17:
        return "IQ2_XS"
    if type_id == 22:
        return "IQ2_S"
    if type_id == 18:
        return "IQ3_XXS"
    if type_id == 21:
        return "IQ3_S"
    if type_id == 19:
        return "IQ1_S"
    if type_id == 23:
        return "IQ4_XS"
    return "IQ1_M"


def test_reference_vectors_all_tabled_types() raises:
    var tables = load_iq_tables(TABLES_DIR)
    var blob = _read_all(VECTORS)
    assert_equal(Int(blob[0]), 0x49)  # 'I'
    assert_equal(Int(blob[1]), 0x51)  # 'Q'
    assert_equal(Int(blob[2]), 0x56)  # 'V'
    assert_equal(Int(blob[3]), 0x31)  # '1'
    var n_types = _u32_at(blob, 4)
    assert_equal(n_types, 8)
    var seen_ids = List[Int]()
    var off = 8
    for _ in range(n_types):
        var type_id = _u32_at(blob, off)
        seen_ids.append(type_id)
        var block_bytes = _u32_at(blob, off + 4)
        var n_blocks = _u32_at(blob, off + 8)
        off += 12
        var name = _type_name(type_id)
        var worst = Float32(0.0)
        for _ in range(n_blocks):
            var block = List[UInt8](capacity=block_bytes)
            for i in range(block_bytes):
                block.append(blob[off + i])
            off += block_bytes
            var got = dequantize_tensor_tabled(
                type_id, name, block, 256, tables, True
            )
            assert_equal(len(got), 256)
            for i in range(256):
                var want = _f32_at(blob, off + 4 * i)
                var diff = got[i] - want
                if diff < 0:
                    diff = -diff
                if diff > worst:
                    worst = diff
            off += 1024
        print(
            "IQ_VECTOR " + name + " worst_abs_diff=" + String(worst)
        )
        assert_true(
            worst == Float32(0.0),
            name
            + " decode must reproduce the reference values exactly; worst_abs_diff="
            + String(worst),
        )
    # The vector file must carry exactly the eight tabled
    # types: an unknown id would silently rename to IQ1_M in
    # _type_name and the gate would prove the wrong decoder.
    # Sort the collected ids (insertion sort; eight entries)
    # and compare position by position with the expected set.
    var sorted_ids = seen_ids.copy()
    for i in range(1, len(sorted_ids)):
        var j = i
        while j > 0 and sorted_ids[j - 1] > sorted_ids[j]:
            var tmp = sorted_ids[j - 1]
            sorted_ids[j - 1] = sorted_ids[j]
            sorted_ids[j] = tmp
            j -= 1
    var expected_ids = List[Int]()
    expected_ids.append(16)  # IQ2_XXS
    expected_ids.append(17)  # IQ2_XS
    expected_ids.append(18)  # IQ3_XXS
    expected_ids.append(19)  # IQ1_S
    expected_ids.append(21)  # IQ3_S
    expected_ids.append(22)  # IQ2_S
    expected_ids.append(23)  # IQ4_XS
    expected_ids.append(29)  # IQ1_M
    assert_equal(len(sorted_ids), len(expected_ids))
    for i in range(len(expected_ids)):
        assert_equal(sorted_ids[i], expected_ids[i])


def test_table_loader_refusals_are_named() raises:
    var msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_nomanifest")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_manifest_missing") != -1,
        "missing manifest must refuse as iq_tables_manifest_missing, got: "
        + msg,
    )
    msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_badmanifest")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_manifest_malformed") != -1,
        "manifest missing a table row must refuse as"
        + " iq_tables_manifest_malformed, got: "
        + msg,
    )
    msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_badsize")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_bad_size") != -1,
        "truncated table must refuse as iq_tables_bad_size, got: " + msg,
    )
    # Cycle-1 fix T22: a same-size table whose bytes no
    # longer match the manifest's sha256 refuses before
    # any decode runs on it.
    msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_badhash")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_bad_hash") != -1,
        "byte-flipped table must refuse as iq_tables_bad_hash, got: "
        + msg,
    )


def test_dispatcher_contract_and_opt_out() raises:
    var tables = load_iq_tables(TABLES_DIR)
    # Plain dispatcher: tabled types name the tables entry.
    var msg = String("")
    try:
        _ = dequantize_tensor(22, "IQ2_S", _zeros(82), 256)
    except e:
        msg = String(e)
    assert_true(
        msg.find("dequant_iq_tables_required") != -1,
        "plain dispatcher must refuse grid types as"
        + " dequant_iq_tables_required, got: "
        + msg,
    )
    msg = String("")
    try:
        _ = dequantize_tensor(23, "IQ4_XS", _zeros(136), 256)
    except e:
        msg = String(e)
    assert_true(
        msg.find("dequant_iq_tables_required") != -1,
        "plain dispatcher must refuse IQ4_XS as"
        + " dequant_iq_tables_required, got: "
        + msg,
    )
    # Switch off: the EXACT pre-decoder refusal, byte for
    # byte (this is the opt-out's read-back contract).
    msg = String("")
    try:
        _ = dequantize_tensor_tabled(22, "IQ2_S", _zeros(82), 256, tables, False)
    except e:
        msg = String(e)
    assert_equal(
        msg,
        "dequant_unsupported_dtype: tensor type IQ2_S (ggml type id 22)"
        " has no decode path in this engine; refusing to substitute"
        " placeholder values",
    )
    msg = String("")
    try:
        _ = dequantize_tensor_tabled(
            23, "IQ4_XS", _zeros(136), 256, tables, False
        )
    except e:
        msg = String(e)
    assert_equal(
        msg,
        "dequant_unsupported_dtype: tensor type IQ4_XS (ggml type id 23)"
        " has no decode path in this engine; refusing to substitute"
        " placeholder values",
    )
    # Switch on: an all-zero block has d = 0, so every
    # decoded value is exactly zero.
    var out = dequantize_tensor_tabled(22, "IQ2_S", _zeros(82), 256, tables, True)
    assert_equal(len(out), 256)
    for i in range(256):
        assert_true(out[i] == Float32(0.0), "zero block decodes to zeros")
    var out4 = dequantize_tensor_tabled(
        23, "IQ4_XS", _zeros(136), 256, tables, True
    )
    assert_equal(len(out4), 256)
    for i in range(256):
        assert_true(out4[i] == Float32(0.0), "zero block decodes to zeros")


def test_table_loader_happy_path_sizes() raises:
    var tables = load_iq_tables(TABLES_DIR)
    assert_equal(len(tables.kmask), 8)
    assert_equal(len(tables.ksigns), 128)
    assert_equal(len(tables.iq2xxs), 2048)
    assert_equal(len(tables.iq2xs), 4096)
    assert_equal(len(tables.iq2s), 8192)
    assert_equal(len(tables.iq3xxs), 1024)
    assert_equal(len(tables.iq3s), 2048)
    assert_equal(len(tables.iq1s), 16384)
    assert_equal(len(tables.kvalues), 16)
    # Spot values against the ggml source tables:
    # kmask is the powers of two; iq2xxs entry 0 is all 8s;
    # iq1s entry 0 is all -1 (0xFF bytes, signed);
    # kvalues_iq4nl runs -127 .. 113 (signed levels).
    assert_equal(tables.kmask_at(3), 8)
    assert_equal(tables.iq2xxs_at(0, 0), 8)
    assert_equal(tables.iq2xxs_at(1, 0), 43)
    assert_equal(tables.iq1s_at(0, 0), -1)
    assert_equal(tables.kvalues_at(0), -127)
    assert_equal(tables.kvalues_at(7), -10)
    assert_equal(tables.kvalues_at(8), 1)
    assert_equal(tables.kvalues_at(15), 113)


def test_iq4nl_codebook_single_source() raises:
    """Cycle-1 fix L163: the IQ4_NL codebook lives in
    two representations - the extracted kvalues_iq4nl
    table (the module law's one source) and the typed
    iq4nl_value chain the untabled IQ4_NL row decoder
    reads. This standing test binds them: any fix that
    lands in only one representation fails here, by
    index."""
    var tables = load_iq_tables(TABLES_DIR)
    for i in range(16):
        assert_equal(
            iq4nl_value(i),
            tables.kvalues_at(i),
            "iq4nl level drift at index " + String(i),
        )


def test_table_loader_manifest_row_fields_checked() raises:
    # Cycle-2 fix G215: a manifest row whose elem column
    # was edited away from the format's fixed element
    # type refuses as malformed, naming the recorded and
    # fixed values, before any table file is read.
    var msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_badelem")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_manifest_malformed") != -1,
        "elem-edited manifest must refuse as"
        + " iq_tables_manifest_malformed, got: "
        + msg,
    )
    assert_true(
        msg.find("uint32_t") != -1 and msg.find("uint8_t") != -1,
        "the refusal names recorded and fixed elem, got: " + msg,
    )


def test_table_loader_manifest_file_column_checked() raises:
    # Cycle-2 fix G401: the manifest's file column is
    # compared against the file the loader actually opens
    # for the table (the check rides the cycle-2 fix G215
    # recorded-row validation in _load_one: recorded_file
    # must equal the expect_file the loader opens). A
    # manifest with two rows' file columns swapped refuses
    # as malformed before any table file is read.
    var msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_swappedfiles")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_manifest_malformed") != -1,
        "file-swapped manifest must refuse as"
        + " iq_tables_manifest_malformed, got: "
        + msg,
    )
    assert_true(
        msg.find("ksigns_iq2xs.bin") != -1
        and msg.find("kmask_iq2xs.bin") != -1,
        "the refusal names recorded and fixed files, got: " + msg,
    )


def test_table_loader_manifest_version_row() raises:
    # Cycle-2 fix G214: the manifest's first data row is
    # the format version. A manifest with the row removed
    # refuses as malformed; a manifest naming version 2
    # refuses with the unsupported-version message.
    var msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_noversion")
    except e:
        msg = String(e)
    assert_true(
        msg.find("iq_tables_manifest_malformed") != -1,
        "version-row-removed manifest must refuse as"
        + " iq_tables_manifest_malformed, got: "
        + msg,
    )
    msg = String("")
    try:
        _ = load_iq_tables("tests/fixtures/iq_tables_version2")
    except e:
        msg = String(e)
    assert_true(
        msg.find("unsupported IQ table format version 2") != -1,
        "version 2 manifest must refuse as unsupported, got: " + msg,
    )


def test_iq4nl_value_refuses_out_of_range() raises:
    # Cycle-2 fix G392: an index outside the codebook
    # refuses by name instead of falling through to the
    # idx-15 level.
    var bads = List[Int]()
    bads.append(-1)
    bads.append(16)
    bads.append(100)
    for bad in bads:
        var refused = String("")
        try:
            _ = iq4nl_value(bad)
        except e:
            refused = String(e)
        assert_true(
            refused.find("dequant_iq4nl_index_out_of_range") != -1,
            "index " + String(bad) + " refuses by name",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
