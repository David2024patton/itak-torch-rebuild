# tables.mojo - the IQ codebook tables, loaded from
# data files owned by this module (kernels/iq/tables/).
#
# The grid IQ types decode by looking vectors up in
# codebook grids, and IQ4_XS decodes by looking its
# nibbles up in the 16-level kvalues_iq4nl codebook: the
# tables ARE the format. They live as raw little-endian
# data files (extracted from the ggml source by
# extract_tables.py; provenance and sha256 per table in
# tables/manifest.tsv), never as constants typed into
# code. This loader reads the manifest, then each
# table file, and validates every size twice: against the
# manifest's record and against the format's fixed size
# (the sizes below are format facts, like block geometry
# in the GGUF loader) - and, since cycle-1 fix T22, each
# file's sha256 against the manifest's recorded digest,
# so a same-size corrupted codebook refuses instead of
# silently changing every IQ decode. Any failure refuses
# BY NAME and no decode ever runs on partial tables:
#   iq_tables_manifest_missing   manifest.tsv cannot open
#   iq_tables_manifest_malformed a row is unparsable, a
#                                required table is absent,
#                                or a recorded sha256 is
#                                not 64 lowercase hex chars
#   iq_tables_file_missing       a table .bin cannot open
#   iq_tables_bad_size           a file's size disagrees
#                                with the manifest or the
#                                format's fixed size
#   iq_tables_bad_hash           a file's sha256 disagrees
#                                with the manifest
#
# Byte layout: each file is its C array in memory on a
# little-endian machine. The grid accessors index the
# packed words byte-wise, exactly as ggml's dequantizers
# cast the grid pointers to uint8_t* / int8_t*.

from diag import log_debug

from kernels.iq.sha256 import sha256_hex

comptime IQ_TABLE_KMASK_BYTES = 8
comptime IQ_TABLE_KSIGNS_BYTES = 128
comptime IQ_TABLE_IQ2XXS_BYTES = 2048
comptime IQ_TABLE_IQ2XS_BYTES = 4096
comptime IQ_TABLE_IQ2S_BYTES = 8192
comptime IQ_TABLE_IQ3XXS_BYTES = 1024
comptime IQ_TABLE_IQ3S_BYTES = 2048
comptime IQ_TABLE_IQ1S_BYTES = 16384
comptime IQ_TABLE_KVALUES_BYTES = 16

comptime IQ_TABLES_TOTAL_BYTES = 33944


struct IqTables(Copyable, Movable):
    """The nine grid/sign/codebook tables, as raw bytes."""

    var kmask: List[UInt8]
    var ksigns: List[UInt8]
    var iq2xxs: List[UInt8]
    var iq2xs: List[UInt8]
    var iq2s: List[UInt8]
    var iq3xxs: List[UInt8]
    var iq3s: List[UInt8]
    var iq1s: List[UInt8]
    var kvalues: List[UInt8]

    def __init__(
        out self,
        var kmask: List[UInt8],
        var ksigns: List[UInt8],
        var iq2xxs: List[UInt8],
        var iq2xs: List[UInt8],
        var iq2s: List[UInt8],
        var iq3xxs: List[UInt8],
        var iq3s: List[UInt8],
        var iq1s: List[UInt8],
        var kvalues: List[UInt8],
    ):
        self.kmask = kmask^
        self.ksigns = ksigns^
        self.iq2xxs = iq2xxs^
        self.iq2xs = iq2xs^
        self.iq2s = iq2s^
        self.iq3xxs = iq3xxs^
        self.iq3s = iq3s^
        self.iq1s = iq1s^
        self.kvalues = kvalues^

    # -- accessors (idx = grid entry, j = element in entry) --

    def kmask_at(self, j: Int) -> Int:
        return Int(self.kmask[j])

    def ksigns_at(self, idx: Int) -> Int:
        return Int(self.ksigns[idx])

    def iq2xxs_at(self, idx: Int, j: Int) -> Int:
        return Int(self.iq2xxs[idx * 8 + j])

    def iq2xs_at(self, idx: Int, j: Int) -> Int:
        return Int(self.iq2xs[idx * 8 + j])

    def iq2s_at(self, idx: Int, j: Int) -> Int:
        return Int(self.iq2s[idx * 8 + j])

    def iq3xxs_at(self, idx: Int, j: Int) -> Int:
        return Int(self.iq3xxs[idx * 4 + j])

    def iq3s_at(self, idx: Int, j: Int) -> Int:
        return Int(self.iq3s[idx * 4 + j])

    def iq1s_at(self, idx: Int, j: Int) -> Int:
        """IQ1 grids hold SIGNED bytes (ggml reads them
        through an int8_t pointer)."""
        var b = Int(self.iq1s[idx * 8 + j])
        return b - 256 if b >= 128 else b

    def kvalues_at(self, idx: Int) -> Int:
        """The kvalues_iq4nl codebook holds SIGNED bytes
        (ggml declares it int8_t): the 16 non-linear levels
        an IQ4_XS (or IQ4_NL) nibble selects."""
        var b = Int(self.kvalues[idx])
        return b - 256 if b >= 128 else b


def _read_table_file(path: String, name: String) raises -> List[UInt8]:
    var f: FileHandle
    try:
        f = open(path, "r")
    except e:
        raise Error(
            "iq_tables_file_missing: cannot open IQ table "
            + name
            + " at "
            + path
            + ": "
            + String(e)
        )
    var n = Int(f.seek(0, 2))
    _ = f.seek(0, 0)
    var data = f.read_bytes(n)
    f.close()
    if len(data) != n:
        raise Error(
            "iq_tables_bad_size: IQ table "
            + name
            + " at "
            + path
            + " read "
            + String(len(data))
            + " of "
            + String(n)
            + " bytes"
        )
    return data^


def _manifest_sizes(
    dir: String,
) raises -> List[Tuple[String, String, String, Int, Int, String]]:
    """(table name, file, elem, entries, byte size,
    sha256 hex) rows from tables/manifest.tsv, after the
    format_version row (cycle-2 fix G214); all six fields
    ride along since cycle-2 fix G215 so _load_one can
    check the recorded row against the format's fixed
    file/elem/entries. A recorded digest that is not
    exactly 64 lowercase hex characters refuses the
    manifest as malformed (cycle-1 fix T22)."""
    var path = dir + "/manifest.tsv"
    var text: String
    try:
        with open(path, "r") as f:
            text = f.read()
    except e:
        raise Error(
            "iq_tables_manifest_missing: cannot open grid IQ"
            + " tables manifest at "
            + path
            + ": "
            + String(e)
        )
    var rows = List[Tuple[String, String, String, Int, Int, String]]()
    var seen_names = List[String]()
    var lines = text.split("\n")
    # Cycle-2 fix G214: the first data row is the format
    # version (format_version<TAB>1), written by
    # extract_tables.py ahead of the table rows. A manifest
    # without it, or naming any other version, refuses
    # here instead of being read as a version this loader
    # may not understand.
    var saw_version = False
    for li in range(len(lines)):
        var line = lines[li]
        if line == "" or line.startswith("#"):
            continue
        var fields = line.split("\t")
        if not saw_version:
            saw_version = True
            if len(fields) != 2 or String(fields[0]) != "format_version":
                raise Error(
                    "iq_tables_manifest_malformed: manifest"
                    " line "
                    + String(li + 1)
                    + " is not the format_version row the"
                    " format fixes first: "
                    + line
                )
            var version: Int
            try:
                version = Int(fields[1])
            except:
                raise Error(
                    "iq_tables_manifest_malformed: manifest"
                    " format_version is not an integer: "
                    + fields[1]
                )
            if version != 1:
                raise Error(
                    "iq_tables_manifest_malformed: unsupported"
                    " IQ table format version "
                    + fields[1]
                    + ", this loader reads version 1"
                )
            continue
        if len(fields) != 6:
            raise Error(
                "iq_tables_manifest_malformed: manifest line "
                + String(li + 1)
                + " has "
                + String(len(fields))
                + " fields, expected 6: "
                + line
            )
        var entries: Int
        try:
            entries = Int(fields[3])
        except:
            raise Error(
                "iq_tables_manifest_malformed: manifest line "
                + String(li + 1)
                + " entry count is not an integer: "
                + fields[3]
            )
        var size: Int
        try:
            size = Int(fields[4])
        except:
            raise Error(
                "iq_tables_manifest_malformed: manifest line "
                + String(li + 1)
                + " byte size is not an integer: "
                + fields[4]
            )
        var digest = String(fields[5])
        var digest_ok = digest.byte_length() == 64
        if digest_ok:
            var bytes = digest.as_bytes()
            for bi in range(len(bytes)):
                var c = Int(bytes[bi])
                if not ((48 <= c and c <= 57) or (97 <= c and c <= 102)):
                    digest_ok = False
                    break
        if not digest_ok:
            raise Error(
                "iq_tables_manifest_malformed: manifest line "
                + String(li + 1)
                + " sha256 is not 64 lowercase hex characters: "
                + digest
            )
        # Cycle-3 fix G301: a duplicated table name
        # refuses by name; _load_one takes the first
        # matching row, so a duplicate would otherwise
        # make which digest governs depend on row order.
        var table_name = String(fields[0])
        for si in range(len(seen_names)):
            if seen_names[si] == table_name:
                raise Error(
                    "iq_tables_manifest_malformed: manifest"
                    " has a duplicate row for IQ table "
                    + table_name
                )
        seen_names.append(table_name.copy())
        rows.append(
            (
                table_name,
                String(fields[1]),
                String(fields[2]),
                entries,
                size,
                digest,
            )
        )
    return rows^


def _load_one(
    dir: String,
    sizes: List[Tuple[String, String, String, Int, Int, String]],
    name: String,
    expect_file: String,
    expect_elem: String,
    expect_entries: Int,
    format_bytes: Int,
) raises -> List[UInt8]:
    var recorded = -1
    var recorded_file = String("")
    var recorded_elem = String("")
    var recorded_entries = -1
    var recorded_hash = String("")
    for i in range(len(sizes)):
        if sizes[i][0] == name:
            recorded_file = sizes[i][1].copy()
            recorded_elem = sizes[i][2].copy()
            recorded_entries = sizes[i][3]
            recorded = sizes[i][4]
            recorded_hash = sizes[i][5].copy()
            break
    if recorded == -1:
        raise Error(
            "iq_tables_manifest_malformed: manifest has no row"
            + " for IQ table "
            + name
        )
    # Cycle-2 fix G215: the manifest row must record the
    # file, element type, and entry count the format
    # fixes for this table; a row edited to name another
    # file or type refuses here, before any file is read.
    # (This is also the cycle-2 fix G401 check: the file
    # column is compared against the very name this loader
    # is about to open, expect_file.)
    if (
        recorded_file != expect_file
        or recorded_elem != expect_elem
        or recorded_entries != expect_entries
    ):
        raise Error(
            "iq_tables_manifest_malformed: manifest row for"
            " IQ table "
            + name
            + " records file/elem/entries "
            + recorded_file
            + "/"
            + recorded_elem
            + "/"
            + String(recorded_entries)
            + "; the format fixes "
            + expect_file
            + "/"
            + expect_elem
            + "/"
            + String(expect_entries)
        )
    var data = _read_table_file(dir + "/" + expect_file, name)
    if len(data) != format_bytes or len(data) != recorded:
        raise Error(
            "iq_tables_bad_size: IQ table "
            + name
            + " is "
            + String(len(data))
            + " bytes; the format fixes "
            + String(format_bytes)
            + " and the manifest records "
            + String(recorded)
        )
    var digest = sha256_hex(data)
    if digest != recorded_hash:
        raise Error(
            "iq_tables_bad_hash: IQ table "
            + name
            + " hashes to "
            + digest
            + "; the manifest records "
            + recorded_hash
        )
    return data^


def load_iq_tables(dir: String) raises -> IqTables:
    """Load and validate all nine tables from `dir` (the
    directory holding manifest.tsv and the .bin files)."""
    var sizes = _manifest_sizes(dir)
    var kmask = _load_one(
        dir, sizes, "kmask_iq2xs", "kmask_iq2xs.bin", "uint8_t", 8, IQ_TABLE_KMASK_BYTES
    )
    var ksigns = _load_one(
        dir, sizes, "ksigns_iq2xs", "ksigns_iq2xs.bin", "uint8_t", 128, IQ_TABLE_KSIGNS_BYTES
    )
    var iq2xxs = _load_one(
        dir, sizes, "iq2xxs_grid", "iq2xxs_grid.bin", "uint64_t", 256, IQ_TABLE_IQ2XXS_BYTES
    )
    var iq2xs = _load_one(
        dir, sizes, "iq2xs_grid", "iq2xs_grid.bin", "uint64_t", 512, IQ_TABLE_IQ2XS_BYTES
    )
    var iq2s = _load_one(
        dir, sizes, "iq2s_grid", "iq2s_grid.bin", "uint64_t", 1024, IQ_TABLE_IQ2S_BYTES
    )
    var iq3xxs = _load_one(
        dir, sizes, "iq3xxs_grid", "iq3xxs_grid.bin", "uint32_t", 256, IQ_TABLE_IQ3XXS_BYTES
    )
    var iq3s = _load_one(
        dir, sizes, "iq3s_grid", "iq3s_grid.bin", "uint32_t", 512, IQ_TABLE_IQ3S_BYTES
    )
    var iq1s = _load_one(
        dir, sizes, "iq1s_grid", "iq1s_grid.bin", "uint64_t", 2048, IQ_TABLE_IQ1S_BYTES
    )
    var kvalues = _load_one(
        dir, sizes, "kvalues_iq4nl", "kvalues_iq4nl.bin", "int8_t", 16, IQ_TABLE_KVALUES_BYTES
    )
    # Cycle-3 fix G301: leftover rows (a table name the
    # format does not know) refuse by name; the format
    # fixes exactly nine table rows.
    if len(sizes) != 9:
        raise Error(
            "iq_tables_manifest_malformed: manifest has "
            + String(len(sizes))
            + " table rows, the format fixes 9"
        )
    _ = log_debug(
        "iq",
        "tables_loaded dir="
        + dir
        + " bytes="
        + String(IQ_TABLES_TOTAL_BYTES),
    )
    return IqTables(
        kmask^, ksigns^, iq2xxs^, iq2xs^, iq2s^, iq3xxs^, iq3s^, iq1s^, kvalues^
    )
