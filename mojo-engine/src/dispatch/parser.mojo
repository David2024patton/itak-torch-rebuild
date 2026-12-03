# dispatch/parser.mojo - the operator table text
# format: one entry per line, fields separated by '|',
# named refusals for malformed lines and for duplicate
# rows. Split from dispatch/table.mojo (cycle-1 fix
# L166); table.mojo re-exports the whole dispatch
# surface.

from dispatch.keys import DispatchEntry, DispatchKey
from dispatch.resolution import DispatchTable

def _split_fields(line: String) raises -> List[String]:
    """Split one spec line on '|'. Fields may not contain
    the separator; that is the spec format's one rule."""
    var fields = List[String]()
    var start = 0
    var bytes = line.as_bytes()
    for i in range(len(bytes) + 1):
        if i == len(bytes) or bytes[i] == 124:  # '|'
            fields.append(String(line[byte=start:i]))
            start = i + 1
    return fields^


def parse_dispatch_table(spec: String) raises -> DispatchTable:
    """Parse an operator dispatch table from text.

    Format: one entry per line, fields separated by '|':
    site|type|shape|arch|batch|variant|selectable|identity
    Blank lines and lines starting with '#' are skipped.
    selectable and identity are exactly "0" or "1". Parsed
    rows carry citation "operator table" and an empty
    measured string: an operator row is an instruction,
    not evidence, and the table never dresses it as a
    measurement. Any malformed line refuses BY NAME
    (dispatch_table_bad_entry) naming the line.
    """
    var entries = List[DispatchEntry]()
    var lines = spec.split("\n")
    for li in range(len(lines)):
        var line = String(lines[li])
        if line == "" or line.startswith("#"):
            continue
        var f = _split_fields(line)
        if len(f) != 8:
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " has "
                + String(len(f))
                + " fields, want 8: '"
                + line
                + "'"
            )
        if f[6] != "0" and f[6] != "1":
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " selectable must be 0 or 1, got '"
                + f[6]
                + "'"
            )
        if f[7] != "0" and f[7] != "1":
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " identity must be 0 or 1, got '"
                + f[7]
                + "'"
            )
        # Cycle-1 fix L33: a duplicate (key, variant) row
        # refuses by name - under first-match resolution
        # the second row could never fire, so accepting
        # it silently would file a dead instruction as
        # if it were live.
        for j in range(len(entries)):
            var prev = entries[j].copy()
            if (
                prev.key.site == f[0]
                and prev.key.tensor_type == f[1]
                and prev.key.shape_class == f[2]
                and prev.key.arch == f[3]
                and prev.key.batch_class == f[4]
                and prev.variant == f[5]
            ):
                raise Error(
                    "dispatch_table_duplicate_row: line "
                    + String(li + 1)
                    + " repeats the key and variant of an"
                    + " earlier row ('"
                    + line
                    + "'); the duplicate could never fire"
                    + " under first-match resolution"
                )
        entries.append(
            DispatchEntry(
                DispatchKey(f[0], f[1], f[2], f[3], f[4]),
                f[5],
                f[6] == "1",
                f[7] == "1",
                "operator-declared; no filed measurement",
                "operator table",
                "",
            )
        )
    return DispatchTable(entries^)

