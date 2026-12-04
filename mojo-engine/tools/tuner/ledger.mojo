# tuner/ledger.mojo - the resumable run ledger.
#
# One row per combination per stage, appended as
# stages complete. Two faces of the same rows:
#   ledger.jsonl  the machine-readable twin: one JSON
#                 object per line, the append target.
#   ledger.md     the readable face: regenerated from
#                 the jsonl on every append, so the two
#                 can never drift.
# A killed sweep resumes from the ledger: a (combo,
# stage) pair with a recorded row is done, and the
# runner skips exactly those. Rows are only ever
# appended; a verdict, once recorded, is the record.
#
# A ledger line that does not parse refuses by name
# (tuner_ledger_malformed, naming the line): a ledger
# that cannot be read exactly is never read
# approximately, because a resumed sweep standing on a
# misread row would skip a stage that never ran.
#
# Detail strings are metric carriers: `k=v;k=v` pairs
# (tok_per_s figures, fingerprint values, refusal
# names). Values may not contain ';' or a newline; the
# writer refuses a detail that does (tuner_ledger_bad_detail)
# rather than writing a row the reader would misparse.
# One exception, stated plainly (cycle-1 fix L100):
# free-text segments embedded in a detail (the error=
# prose a resolve refusal or an operator record
# carries) are flattened at write time by the runner -
# their ';' become ',' and newlines become spaces -
# so the metric pairs around them parse back exactly.

from tuner.battery import stage_order
from tuner.log import tlog
from tuner.textutil import (
    append_file,
    find_sub,
    read_file_opt,
    trim,
    write_file,
)

comptime VERDICT_OK = "OK"
comptime VERDICT_REFUSED = "REFUSED"
comptime VERDICT_PASS = "PASS"
comptime VERDICT_GOLDEN_FAIL = "GOLDEN_FAIL"
comptime VERDICT_NUMERICS_REVIEW = "NUMERICS-REVIEW"
comptime VERDICT_MEASURED = "MEASURED"
comptime VERDICT_SKIPPED_DUPLICATE = "SKIPPED-DUPLICATE"
comptime VERDICT_UNBUILT = "UNBUILT"


struct LedgerRow(Copyable, Movable):
    """One stage result for one combination."""

    var sweep: String
    var combo: String
    var stage: String
    var verdict: String
    var detail: String

    def __init__(
        out self,
        sweep: String,
        combo: String,
        stage: String,
        verdict: String,
        detail: String,
    ):
        self.sweep = sweep
        self.combo = combo
        self.stage = stage
        self.verdict = verdict
        self.detail = detail

    def key(self) -> String:
        return self.combo + "|" + self.stage


def detail_value(detail: String, key: String) -> Optional[String]:
    """One metric out of a detail string, or None."""
    var pairs = detail.split(";")
    for i in range(len(pairs)):
        var pair = trim(String(pairs[i]))
        var eq = find_sub(pair, "=")
        if eq > 0 and String(pair[byte=0:eq]) == key:
            return Optional[String](String(pair[byte=eq + 1 : pair.byte_length()]))
    return Optional[String](None)


def _json_escape(text: String) -> String:
    var out = String("")
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == 34:  # "
            out += "\\\""
        elif b == 92:  # backslash
            out += "\\\\"
        elif b == 10:
            out += "\\n"
        elif b == 13:
            out += "\\r"
        elif b == 9:
            out += "\\t"
        elif b < 32:
            out += "?"
        else:
            out += String(text[byte=i : i + 1])
    return out


def row_to_json(row: LedgerRow) -> String:
    return (
        "{\"sweep\":\""
        + _json_escape(row.sweep)
        + "\",\"combo\":\""
        + _json_escape(row.combo)
        + "\",\"stage\":\""
        + _json_escape(row.stage)
        + "\",\"verdict\":\""
        + _json_escape(row.verdict)
        + "\",\"detail\":\""
        + _json_escape(row.detail)
        + "\"}"
    )


def _json_field(line: String, field: String, line_no: Int) raises -> String:
    """Extract one string field from a ledger JSON
    line. The schema is fixed and machine-written, so
    the reader is strict: the field marker must exist
    and the value must terminate."""
    var marker = "\"" + field + "\":\""
    var start = find_sub(line, marker)
    if start < 0:
        raise Error(
            "tuner_ledger_malformed: line "
            + String(line_no)
            + " has no field "
            + field
        )
    var i = start + marker.byte_length()
    var bytes = line.as_bytes()
    var out = String("")
    while i < len(bytes):
        var b = bytes[i]
        if b == 92 and i + 1 < len(bytes):  # backslash escape
            var n = bytes[i + 1]
            if n == 110:
                out += "\n"
            elif n == 114:
                out += "\r"
            elif n == 116:
                out += "\t"
            elif n == 34:
                out += "\""
            elif n == 92:
                out += "\\"
            else:
                out += String(line[byte=i + 1 : i + 2])
            i += 2
            continue
        if b == 34:  # closing quote
            return out
        out += String(line[byte=i : i + 1])
        i += 1
    raise Error(
        "tuner_ledger_malformed: line "
        + String(line_no)
        + " field "
        + field
        + " never terminates"
    )


def row_from_json(line: String, line_no: Int) raises -> LedgerRow:
    var t = trim(line)
    if not t.startswith("{") or not t.endswith("}"):
        raise Error(
            "tuner_ledger_malformed: line "
            + String(line_no)
            + " is not a JSON object: '"
            + t
            + "'"
        )
    return LedgerRow(
        _json_field(t, "sweep", line_no),
        _json_field(t, "combo", line_no),
        _json_field(t, "stage", line_no),
        _json_field(t, "verdict", line_no),
        _json_field(t, "detail", line_no),
    )


def ledger_jsonl_path(dir: String) -> String:
    return dir + "/ledger.jsonl"


def ledger_md_path(dir: String) -> String:
    return dir + "/ledger.md"


def read_ledger(dir: String) raises -> List[LedgerRow]:
    """All rows in append order. A missing ledger is a
    fresh sweep (no rows), never an error; a malformed
    one refuses by name."""
    var rows = List[LedgerRow]()
    var text_opt = read_file_opt(ledger_jsonl_path(dir))
    if not text_opt:
        return rows^
    var lines = text_opt.value().split("\n")
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line == "":
            continue
        rows.append(row_from_json(line, li + 1))
    return rows^


def completed_stages(rows: List[LedgerRow], combo: String) -> List[String]:
    """The stages one combination already has rows for:
    the resume rule. Any recorded verdict is terminal
    for its stage."""
    var done = List[String]()
    for i in range(len(rows)):
        if rows[i].combo == combo:
            var seen = False
            for j in range(len(done)):
                if done[j] == rows[i].stage:
                    seen = True
                    break
            if not seen:
                done.append(rows[i].stage)
    return done^


def row_for(
    rows: List[LedgerRow], combo: String, stage: String
) -> Optional[LedgerRow]:
    """The recorded row for one (combo, stage), if
    any."""
    for i in range(len(rows)):
        if rows[i].combo == combo and rows[i].stage == stage:
            return Optional[LedgerRow](rows[i].copy())
    return Optional[LedgerRow](None)


def ledger_markdown(rows: List[LedgerRow]) -> String:
    """The readable face: one table per combination, in
    first-appearance order, stages in battery order."""
    var out = String("# Tuner run ledger\n\n")
    var combos = List[String]()
    for i in range(len(rows)):
        var seen = False
        for j in range(len(combos)):
            if combos[j] == rows[i].combo:
                seen = True
                break
        if not seen:
            combos.append(rows[i].combo)
    var order = stage_order()
    for ci in range(len(combos)):
        out += "## " + combos[ci] + "\n\n"
        out += "| Stage | Verdict | Detail |\n| :--- | :--- | :--- |\n"
        for si in range(len(order)):
            var row_opt = row_for(rows, combos[ci], order[si])
            if row_opt:
                var row = row_opt.value().copy()
                out += (
                    "| "
                    + row.stage
                    + " | "
                    + row.verdict
                    + " | "
                    + row.detail
                    + " |\n"
                )
        out += "\n"
    return out


def append_row(dir: String, row: LedgerRow) raises:
    """Append one row to the jsonl and regenerate the
    readable face from the full row set, so the two
    faces cannot drift."""
    if find_sub(row.detail, "\n") >= 0:
        raise Error(
            "tuner_ledger_bad_detail: detail for "
            + row.combo
            + "/"
            + row.stage
            + " contains a newline"
        )
    if find_sub(row.detail, ";") >= 0:
        var segments = row.detail.split(";")
        for si in range(len(segments)):
            var segment = trim(String(segments[si]))
            if find_sub(segment, "=") < 0:
                raise Error(
                    "tuner_ledger_bad_detail: detail for "
                    + row.combo
                    + "/"
                    + row.stage
                    + " contains a ';' inside a value"
                )
    append_file(ledger_jsonl_path(dir), row_to_json(row) + "\n")
    var rows = read_ledger(dir)
    write_file(ledger_md_path(dir), ledger_markdown(rows))
    _ = tlog("ledger", "appended " + row.combo + "|" + row.stage + " -> " + row.verdict)
