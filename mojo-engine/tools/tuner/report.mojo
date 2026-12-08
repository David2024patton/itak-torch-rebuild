# tuner/report.mojo - the ranked results table, the
# runs index, and the standing stats page.
#
# Three generators live here, all pure functions of
# their inputs (ledger rows, filing texts, the standing
# facts file), so the self-tests can prove them on
# synthetic data:
#
#   generate_report  per shape, the measured
#     combinations ranked by speed. Every row carries
#     its golden verdict, its fingerprint pair and
#     distances from the reference pair, and its flags:
#     NUMERICS-REVIEW (golden divergence, or per-element
#     drift beyond the gate bound 1e-6, or a moved
#     fingerprint pair with no drift on record),
#     REFUSED with the refusal name, UNBUILT for
#     named-but-unbuilt routes. The report ranks; it
#     never promotes. A flagged combination is flagged
#     for David's call, in those words.
#   runs_index       bench/RUNS.md: one row per
#     recorded run - every bench filing (date and title
#     read from the filing itself, headline from the
#     filing's own Result: line when it carries one,
#     else from tools/tuner/run_headlines.txt, else
#     "see filing") plus one row per sweep ledger.
#   current sections bench/CURRENT.md: the standing
#     stats page. Generated sections sit between
#     tuner markers and are replaced wholesale on
#     regeneration; everything outside the markers -
#     hand-written notes included - is preserved byte
#     for byte.

from tuner.battery import (
    GATE_DRIFT_BOUND,
    REFERENCE_FP1022,
    REFERENCE_FP512,
)
from tuner.combine import Combination
from tuner.ledger import LedgerRow, detail_value, row_for
from tuner.log import tlog
from tuner.registry import HeldRoute, Inventory
from tuner.textutil import find_sub, join_strings, parse_number_opt, trim


struct RankedRow(Copyable, Movable):
    var combo: String
    var speed: Float64
    var speed_text: String
    var golden: String
    var fp512: String
    var fp1022: String
    var dist512: String
    var dist1022: String
    var flags: String
    var source: String

    def __init__(
        out self,
        combo: String,
        speed: Float64,
        speed_text: String,
        golden: String,
        fp512: String,
        fp1022: String,
        dist512: String,
        dist1022: String,
        flags: String,
        source: String,
    ):
        self.combo = combo
        self.speed = speed
        self.speed_text = speed_text
        self.golden = golden
        self.fp512 = fp512
        self.fp1022 = fp1022
        self.dist512 = dist512
        self.dist1022 = dist1022
        self.flags = flags
        self.source = source


def sweep_source(sweep: String) -> String:
    """The filing of record for one sweep's ledger
    rows. A sweep with its own bench filing cites it;
    any other sweep cites its ledger directly."""
    if sweep == "first-card":
        return "bench/mojo-engine-tuner-sweep1-2026-12-02.md"
    return "tools/tuner/runs/" + sweep + "/ledger.jsonl"


def combo_flags(rows: List[LedgerRow], combo: String) -> List[String]:
    """The flags one combination carries, from its own
    ledger rows."""
    var flags = List[String]()
    var golden = row_for(rows, combo, "golden")
    if golden and golden.value().verdict == "NUMERICS-REVIEW":
        flags.append("NUMERICS-REVIEW")
    if golden and golden.value().verdict == "GOLDEN_FAIL":
        flags.append("GOLDEN_FAIL")
    var fp = row_for(rows, combo, "fingerprint")
    if fp:
        var detail = fp.value().detail
        var drift = detail_value(detail, "drift_max")
        var flagged = False
        if drift:
            var parsed = parse_number_opt(drift.value())
            if parsed and parsed.value() > GATE_DRIFT_BOUND:
                flagged = True
            elif not parsed:
                # Cycle-1 fix L98: a present but
                # unparseable drift_max flags the
                # combination - the old read treated it
                # as inside the bound, so a corrupted
                # metric passed the gate silently.
                flagged = True
        else:
            # No per-element drift on record: a moved
            # pair is itself the flag (the gate's
            # philosophy: unmeasured numerics are not
            # assumed inside the bound). The distance
            # is parsed numerically, never string
            # compared: "0.0" is zero, and a present but
            # unparseable distance flags like an
            # unparseable drift_max above.
            var d512 = detail_value(detail, "dist512")
            var d1022 = detail_value(detail, "dist1022")
            if d512:
                var p512 = parse_number_opt(d512.value())
                if not p512 or p512.value() != 0.0:
                    flagged = True
            if d1022:
                var p1022 = parse_number_opt(d1022.value())
                if not p1022 or p1022.value() != 0.0:
                    flagged = True
        # Cycle-3 fix G182: the consistency check runs in
        # all branches. When a drift_max is on record and
        # parses, a recorded distance larger than that
        # drift can explain over the 6,656-wide hidden
        # row (6656 * drift_max) cannot both be true:
        # flag it instead of letting the small drift
        # number carry a moved fingerprint as in-bound.
        if drift:
            var parsed_drift = parse_number_opt(drift.value())
            if parsed_drift:
                var bound = 6656.0 * parsed_drift.value() + 1.0e-9
                for key in ["dist512", "dist1022"]:
                    var dv = detail_value(detail, key)
                    if dv:
                        var pd = parse_number_opt(dv.value())
                        if pd:
                            var a = pd.value()
                            if a < 0:
                                a = -a
                            if a > bound:
                                flagged = True
        if flagged:
            var already = False
            for i in range(len(flags)):
                if flags[i] == "NUMERICS-REVIEW":
                    already = True
                    break
            if not already:
                flags.append("NUMERICS-REVIEW")
    return flags^


def _golden_verdict_of(rows: List[LedgerRow], combo: String) -> String:
    var golden = row_for(rows, combo, "golden")
    if golden:
        return golden.value().verdict
    return "-"


def _ranked_rows(
    rows: List[LedgerRow], combos: List[Combination], stage: String, metric: String
) -> List[RankedRow]:
    var out = List[RankedRow]()
    for ci in range(len(combos)):
        var combo = combos[ci].id
        if _golden_verdict_of(rows, combo) == "GOLDEN_FAIL":
            # A combination that failed the golden gate is
            # not a candidate for best-known, however fast
            # its (wrong) numbers are.
            continue
        if _golden_verdict_of(rows, combo) == "NUMERICS-REVIEW":
            # Cycle-3 fix G213: a combination whose tokens
            # diverged with no frozen record
            # (NUMERICS-REVIEW) is not a candidate either;
            # it is listed unranked under "Held for
            # David's call" by generate_report, and any
            # promotion from that list is David's gate
            # call (C3-N12), never the harness's.
            continue
        var row_opt = row_for(rows, combo, stage)
        if not row_opt:
            continue
        var speed_text_opt = detail_value(row_opt.value().detail, metric)
        if not speed_text_opt:
            continue
        var parsed = parse_number_opt(speed_text_opt.value())
        if not parsed:
            continue
        var fp = row_for(rows, combo, "fingerprint")
        var fp512 = String("-")
        var fp1022 = String("-")
        var dist512 = String("-")
        var dist1022 = String("-")
        if fp:
            var d = fp.value().detail
            var v = detail_value(d, "fp512")
            if v:
                fp512 = v.value()
            v = detail_value(d, "fp1022")
            if v:
                fp1022 = v.value()
            v = detail_value(d, "dist512")
            if v:
                dist512 = v.value()
            v = detail_value(d, "dist1022")
            if v:
                dist1022 = v.value()
        out.append(
            RankedRow(
                combo,
                parsed.value(),
                speed_text_opt.value(),
                _golden_verdict_of(rows, combo),
                fp512,
                fp1022,
                dist512,
                dist1022,
                join_strings(combo_flags(rows, combo), ", "),
                sweep_source(row_opt.value().sweep),
            )
        )
    # Rank by speed, fastest first (insertion sort: the
    # row counts are sweep-sized, and stability keeps
    # equal speeds in combination order).
    for i in range(1, len(out)):
        var j = i
        while j > 0 and out[j].speed > out[j - 1].speed:
            var tmp = out[j].copy()
            out[j] = out[j - 1].copy()
            out[j - 1] = tmp^
            j -= 1
    return out^


def _ranked_table(
    title: String,
    rows: List[LedgerRow],
    combos: List[Combination],
    stage: String,
    metric: String,
) -> String:
    var ranked = _ranked_rows(rows, combos, stage, metric)
    var out = String("## " + title + "\n\n")
    if len(ranked) == 0:
        out += "No measured rows yet.\n\n"
        return out
    out += "| Rank | Combination | tok/s | Golden | Fingerprint @512 | Fingerprint @1,022 | Distance @512 | Distance @1,022 | Flags |\n"
    out += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
    for i in range(len(ranked)):
        var r = ranked[i].copy()
        out += (
            "| "
            + String(i + 1)
            + " | "
            + r.combo
            + " | "
            + r.speed_text
            + " | "
            + r.golden
            + " | "
            + r.fp512
            + " | "
            + r.fp1022
            + " | "
            + r.dist512
            + " | "
            + r.dist1022
            + " | "
            + (r.flags if r.flags != "" else "-")
            + " |\n"
        )
    out += "\n"
    return out


def generate_report(
    sweep: String,
    rows: List[LedgerRow],
    combos: List[Combination],
    inv: Inventory,
) -> String:
    """The ranked results table for one sweep."""
    var out = String("# Tuner sweep report: " + sweep + "\n\n")
    out += (
        "Ranked by measured speed per shape. The harness"
        " measures and ranks; it never promotes, never"
        " changes a default, and never grants a gate"
        " exception. A combination flagged NUMERICS-REVIEW"
        " is flagged for David's call.\n\n"
    )
    out += (
        "Reference fingerprint pair: "
        + String(REFERENCE_FP512)
        + " @512, "
        + String(REFERENCE_FP1022)
        + " @1,022. Gate per-element drift bound: 1e-6 class.\n\n"
    )
    out += _ranked_table("Prefill @512", rows, combos, "prefill", "prefill512")
    out += _ranked_table("Prefill @1,022", rows, combos, "prefill", "prefill1022")
    out += _ranked_table("Plain decode", rows, combos, "decode", "decode")
    out += _ranked_table(
        "Decode at 18 stored", rows, combos, "decode_attn", "attn18"
    )
    out += _ranked_table(
        "Decode at 512 stored", rows, combos, "decode_attn", "attn512"
    )
    out += _ranked_table(
        "Decode at 2,048 stored", rows, combos, "decode_attn", "attn2048"
    )
    out += _ranked_table("Draft at history 20", rows, combos, "draft", "draft20")
    out += _ranked_table(
        "Draft at history 2,100", rows, combos, "draft", "draft2100"
    )
    out += _ranked_table(
        "Prefill @4,096", rows, combos, "long_context", "prefill4096"
    )
    out += _ranked_table(
        "Decode at 4,096 stored", rows, combos, "long_context", "attn4096"
    )
    out += "## Refused combinations\n\n"
    var refused = List[String]()
    for ci in range(len(combos)):
        var row_opt = row_for(rows, combos[ci].id, "resolve")
        if row_opt and row_opt.value().verdict == "REFUSED":
            refused.append(combos[ci].id)
    if len(refused) == 0:
        out += "None.\n\n"
    else:
        out += "| Combination | Refusal | Detail |\n| :--- | :--- | :--- |\n"
        for i in range(len(refused)):
            var row = row_for(rows, refused[i], "resolve").value().copy()
            var name = detail_value(row.detail, "refusal")
            out += (
                "| "
                + refused[i]
                + " | REFUSED: "
                + (name.value() if name else "unnamed")
                + " | "
                + row.detail
                + " |\n"
            )
        out += "\n"
    out += "## Duplicates (same resolved routes as an earlier combination)\n\n"
    var dups = List[String]()
    for ci in range(len(combos)):
        var row_opt = row_for(rows, combos[ci].id, "resolve")
        if row_opt and row_opt.value().verdict == "SKIPPED-DUPLICATE":
            dups.append(combos[ci].id)
    if len(dups) == 0:
        out += "None.\n\n"
    else:
        for i in range(len(dups)):
            var row = row_for(rows, dups[i], "resolve").value().copy()
            out += "- " + dups[i] + ": " + row.detail + "\n"
        out += "\n"
    out += "## Held for David's call\n\n"
    out += (
        "Combinations whose golden verdict is"
        " NUMERICS-REVIEW (tokens diverged, no frozen"
        " record of their own) are listed here unranked"
        " (cycle-3 fix G213). They are never ranked and"
        " never best-known; promoting one is David's"
        " gate call, not the harness's.\n\n"
    )
    var held_combos = List[String]()
    for ci in range(len(combos)):
        if _golden_verdict_of(rows, combos[ci].id) == "NUMERICS-REVIEW":
            held_combos.append(combos[ci].id)
    if len(held_combos) == 0:
        out += "None.\n\n"
    else:
        for i in range(len(held_combos)):
            var grow = row_for(rows, held_combos[i], "golden").value().copy()
            out += "- " + held_combos[i] + ": " + grow.detail + "\n"
        out += "\n"
    out += "## Held routes (named in a lane overlay, not rowed on this tree)\n\n"
    if len(inv.held) == 0:
        out += "None read.\n\n"
    else:
        out += "| Route | Kind | Lane | Flag |\n| :--- | :--- | :--- | :--- |\n"
        for i in range(len(inv.held)):
            var h = inv.held[i].copy()
            out += (
                "| "
                + h.name
                + " | "
                + h.kind
                + " | "
                + h.lane
                + " | HELD |\n"
            )
        out += "\n"
    _ = tlog("report", "sweep " + sweep + " ranked tables generated")
    return out


# ----------------------------------------------------------------
# bench/RUNS.md - the runs index


struct FilingInfo(Copyable, Movable):
    """One bench filing, as the index reads it. link is
    the target the index's Filing column points at,
    resolved from bench/ (a sibling filing links by
    name; a filing still living in a lane worktree
    links by its lane path)."""

    var filename: String
    var link: String
    var date: String
    var title: String
    var headline: String

    def __init__(
        out self,
        filename: String,
        link: String,
        date: String,
        title: String,
        headline: String,
    ):
        self.filename = filename
        self.link = link
        self.date = date
        self.title = title
        self.headline = headline


def _date_from_filename(filename: String) -> String:
    """The filing's date: the YYYY-MM-DD the engine
    filing names carry at the end (before .md). "" when
    the name carries none."""
    var base = filename
    if base.endswith(".md"):
        var shortened = String(base[byte=0 : base.byte_length() - 3])
        base = shortened
    if base.byte_length() < 10:
        return ""
    var tail = String(base[byte=base.byte_length() - 10 : base.byte_length()])
    var bytes = tail.as_bytes()
    if (
        bytes[4] == 45
        and bytes[7] == 45
        and bytes[0] >= 48
        and bytes[0] <= 57
        and bytes[9] >= 48
        and bytes[9] <= 57
    ):
        return tail
    return ""


def _title_for_index(title: String) -> String:
    """The title as the runs index prints it (cycle-4
    fix C4-05): an em dash in a copied filing title is
    normalized to a colon when the row is emitted, per
    the no-em-dash law. The historical filings keep
    their own text; the generated index does not carry
    the dash."""
    var dash = String(" — ")
    var at = find_sub(title, dash)
    if at < 0:
        return title
    var head = String(title[byte=0:at])
    var rest = String(
        title[byte=at + dash.byte_length() : title.byte_length()]
    )
    return head + ": " + _title_for_index(rest)


def filing_info(
    filename: String, link: String, text: String, headlines: Dict[String, String]
) -> FilingInfo:
    """One filing's index row: date from the name,
    title from the filing's own first heading, headline
    from the filing's own Result: line when it carries
    one, else the headlines table, else "see filing"."""
    var title = filename
    var headline = String("")
    var lines = text.split("\n")
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line.startswith("## "):
            break
        if line.startswith("# "):
            title = String(line[byte=2 : line.byte_length()])
        if line.startswith("Result:"):
            headline = trim(String(line[byte=7 : line.byte_length()]))
    if headline == "":
        var stem = filename
        if stem.endswith(".md"):
            var shortened = String(stem[byte=0 : stem.byte_length() - 3])
            stem = shortened
        var known = headlines.get(stem)
        if known:
            headline = known.value()
        else:
            headline = "see filing"
    return FilingInfo(
        filename,
        link,
        _date_from_filename(filename),
        _title_for_index(title),
        headline,
    )


def load_headlines(text: String) -> Dict[String, String]:
    """The run headlines table (tools/tuner/
    run_headlines.txt): `filing-stem | headline` lines;
    blank lines and '#' comments skipped."""
    var out = Dict[String, String]()
    var lines = text.split("\n")
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line == "" or line.startswith("#"):
            continue
        var bar = find_sub(line, "|")
        if bar < 0:
            continue
        var stem = trim(String(line[byte=0:bar]))
        var headline = trim(String(line[byte=bar + 1 : line.byte_length()]))
        out[stem] = headline
    return out^


def runs_index(
    filings: List[FilingInfo], sweep_rows: List[List[LedgerRow]], sweep_ids: List[String]
) -> String:
    """The full RUNS.md body: filings newest first,
    then one row per sweep ledger."""
    var out = String("# Runs index\n\n")
    out += (
        "Every recorded run of the engine program: what"
        " was tried, what the current stats were, and what"
        " the result was, so any of it can be looked back"
        " on. Filing rows are generated from the bench"
        " filings themselves (date and title from the"
        " filing; headline from the filing's Result: line"
        " or the tuner's run headlines table). Sweep rows"
        " are generated from the tuner ledgers. Rows whose"
        " filing carries no Result: line and no"
        " run-headlines entry show \"see filing\" and carry"
        " no headline result in this index (135 of 156"
        " filing rows).\n\n"
    )
    out += "| Date | Run | What was tried | Headline result | Filing |\n"
    out += "| :--- | :--- | :--- | :--- | :--- |\n"
    # Newest first: insertion order by date descending,
    # filename ascending inside a date (stable, simple).
    var order = List[Int]()
    for i in range(len(filings)):
        order.append(i)
    for i in range(1, len(order)):
        var j = i
        while j > 0 and filings[order[j]].date > filings[order[j - 1]].date:
            var tmp = order[j]
            order[j] = order[j - 1]
            order[j - 1] = tmp
            j -= 1
    for oi in range(len(order)):
        var f = filings[order[oi]].copy()
        out += (
            "| "
            + (f.date if f.date != "" else "-")
            + " | "
            + f.filename
            + " | "
            + f.title
            + " | "
            + f.headline
            + " | ["
            + f.filename
            + "]("
            + f.link
            + ") |\n"
        )
    for si in range(len(sweep_ids)):
        var rows = sweep_rows[si].copy()
        # The headline accounting comes from the resolve rows,
        # not from counting distinct combo names over every row:
        # the referee enumerates each combination exactly once at
        # the resolve stage, and its verdict is the accounting of
        # record (canonical measured / refused / duplicate).
        var measured = 0
        var refused = 0
        var duplicates = 0
        for ri in range(len(rows)):
            if rows[ri].stage == "resolve":
                if rows[ri].verdict == "OK":
                    measured += 1
                elif rows[ri].verdict == "REFUSED":
                    refused += 1
                elif rows[ri].verdict == "SKIPPED-DUPLICATE":
                    duplicates += 1
        var headline = (
            String("combinations recorded: ")
            + String(measured + refused + duplicates)
            + " enumerated ("
            + String(measured)
            + " canonical measured / "
            + String(refused)
            + " refused / "
            + String(duplicates)
            + " duplicates)"
        )
        var decode_row = row_for(rows, "default", "decode")
        if decode_row:
            var dv = detail_value(decode_row.value().detail, "decode")
            if dv:
                headline += "; default plain decode " + dv.value() + " tok/s"
        if sweep_ids[si] == "first-card":
            # The first sweep's filing carries a correction
            # (2026-12-03, L119/T39): its numbers were measured
            # with window-local harnesses and stand UNVERIFIED
            # against the in-tree executors until the owed
            # re-run lands. The index headline carries the
            # qualifier so the figure never circulates bare.
            headline += (
                "; UNVERIFIED against the in-tree executors"
                " (window-local harnesses timing15/depth15/spec_time15;"
                " re-run owed, sweep filing correction 2026-12-03, L119/T39)"
            )
        out += (
            "| - | sweep "
            + sweep_ids[si]
            + " | tuner sweep ledger | "
            + headline
            + " | ledger: tools/tuner/runs/"
            + sweep_ids[si]
            + "/ (not committed; see "
            + sweep_source(sweep_ids[si])
            + ") |\n"
        )
    out += "\n"
    return out


# ----------------------------------------------------------------
# bench/CURRENT.md - the standing stats page


def load_facts(text: String) raises -> Dict[String, List[String]]:
    """The standing facts table (tools/tuner/
    standing_facts.txt): `section | key | value |
    filing` lines, grouped by section as rendered
    table rows. Every figure carries its filing; a
    fact without a filing is not rendered. A
    non-comment line that does not split into
    exactly 4 fields refuses with
    tuner_facts_malformed naming the line number,
    mirroring load_golden_records: a silently
    skipped line would drop a standing figure from
    CURRENT.md without anyone noticing."""
    var facts = Dict[String, List[String]]()
    var lines = text.split("\n")
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line == "" or line.startswith("#"):
            continue
        var fields = line.split("|")
        if len(fields) != 4:
            raise Error(
                "tuner_facts_malformed: line "
                + String(li + 1)
                + ": expected 'section | key | value | filing'"
            )
        var section = trim(String(fields[0]))
        var key = trim(String(fields[1]))
        var value = trim(String(fields[2]))
        var filing = trim(String(fields[3]))
        var row = "| " + key + " | " + value + " | " + filing + " |"
        var rows = List[String]()
        var prior_rows = facts.get(section)
        if prior_rows:
            rows = prior_rows.value().copy()
        rows.append(row)
        facts[section] = rows^
    return facts^


def _facts_table(facts: Dict[String, List[String]], section: String) -> String:
    var got = facts.get(section)
    if not got or len(got.value()) == 0:
        return "None on record.\n"
    var out = String("| Item | Value | Source filing |\n| :--- | :--- | :--- |\n")
    var rows = got.value().copy()
    for i in range(len(rows)):
        out += rows[i] + "\n"
    return out


def _fact_candidate(
    facts: Dict[String, List[String]], key: String
) -> Optional[Tuple[Float64, String, String]]:
    """The standing-facts speed figure for one shape,
    as a best-known candidate for the DEFAULT
    combination: (speed, speed text, source filing).
    The facts rows are the rendered table rows
    load_facts produced (`| key | value | filing |`);
    the figure is the value's leading number, so the
    best-known table and the defaults table print the
    same number for the same combination."""
    var got = facts.get("speed")
    if not got:
        return Optional[Tuple[Float64, String, String]](None)
    var rows = got.value().copy()
    for i in range(len(rows)):
        var fields = rows[i].split("|")
        if len(fields) != 5:
            continue
        if trim(String(fields[1])) != key:
            continue
        var value = trim(String(fields[2]))
        var filing = trim(String(fields[3]))
        var token = String(value.split(" ")[0])
        var parsed = parse_number_opt(token)
        if not parsed:
            return Optional[Tuple[Float64, String, String]](None)
        return Optional[Tuple[Float64, String, String]](
            Tuple[Float64, String, String](parsed.value(), token, filing)
        )
    return Optional[Tuple[Float64, String, String]](None)


def best_known_section(
    rows: List[LedgerRow],
    combos: List[Combination],
    facts: Dict[String, List[String]],
) -> String:
    """Best-known per shape across all measured
    combinations in the given ledgers, each flagged
    when the best is not the default and why (its
    flags), and each carrying the filing its figure
    came from. The standing-facts figure for the
    default combination competes with the sweep
    figures on equal footing: a shape carries ONE
    number per combination, so this table can never
    sit below (or silently beside) the defaults
    table's figure for the same combination."""
    var shapes = List[Tuple[String, String, String, String]]()
    shapes.append(Tuple[String, String, String, String]("Prefill @512", "prefill", "prefill512", "Prefill @512"))
    shapes.append(Tuple[String, String, String, String]("Prefill @1,022", "prefill", "prefill1022", "Prefill @1,022"))
    shapes.append(Tuple[String, String, String, String]("Plain decode", "decode", "decode", "Plain decode"))
    shapes.append(Tuple[String, String, String, String]("Decode at 18 stored", "decode_attn", "attn18", ""))
    shapes.append(Tuple[String, String, String, String]("Decode at 512 stored", "decode_attn", "attn512", ""))
    shapes.append(Tuple[String, String, String, String]("Decode at 2,048 stored", "decode_attn", "attn2048", ""))
    shapes.append(Tuple[String, String, String, String]("Draft at history 20", "draft", "draft20", "Draft effective @history 20"))
    shapes.append(Tuple[String, String, String, String]("Draft at history 2,100", "draft", "draft2100", "Draft effective @history 2,100"))
    var out = String(
        "| Shape | Best combination | tok/s | Source filing | Note |\n| :--- | :--- | :--- | :--- | :--- |\n"
    )
    var any_row = False
    for si in range(len(shapes)):
        var shape = shapes[si]
        var ranked = _ranked_rows(rows, combos, shape[1], shape[2])
        var win_combo = String("")
        var win_text = String("")
        var win_source = String("")
        var win_flags = String("")
        var win_speed = Float64(0)
        var have_win = False
        var win_from_ledger = False
        if len(ranked) > 0:
            var best = ranked[0].copy()
            win_combo = best.combo
            win_text = best.speed_text
            win_source = best.source
            win_flags = best.flags
            win_speed = best.speed
            have_win = True
            win_from_ledger = True
        if shape[3] != "":
            var fact = _fact_candidate(facts, shape[3])
            if fact and (not have_win or fact.value()[0] > win_speed):
                win_combo = "default"
                win_text = fact.value()[1]
                win_source = fact.value()[2]
                win_flags = ""
                win_speed = fact.value()[0]
                have_win = True
                win_from_ledger = False
        if not have_win:
            continue
        any_row = True
        var note = String("the promoted default")
        if win_combo != "default":
            note = "NOT the default"
            if win_flags != "":
                note += "; flags: " + win_flags
            note += "; promotion is David's call, never the harness's"
        if win_from_ledger and win_source == sweep_source("first-card"):
            # Sweep-1 figures were measured by window-local
            # harnesses and stand UNVERIFIED against the
            # in-tree executors until the owed re-run lands
            # (sweep filing correction, 2026-12-03); the row
            # carries the qualifier on its own note.
            note += (
                "; measured by window-local harnesses"
                " (timing15/depth15/spec_time15); UNVERIFIED against"
                " the in-tree executors; re-run owed (sweep1 correction)"
            )
        out += (
            "| "
            + shape[0]
            + " | "
            + win_combo
            + " | "
            + win_text
            + " | "
            + win_source
            + " | "
            + note
            + " |\n"
        )
    if not any_row:
        out += "| - | - | - | - | no sweep measurements yet; the first card sweep fills this in |\n"
    return out


def current_sections(
    facts: Dict[String, List[String]],
    rows: List[LedgerRow],
    combos: List[Combination],
) -> Dict[String, String]:
    """The generated CURRENT.md sections, by marker
    name."""
    var sections = Dict[String, String]()
    var defaults = String(
        "## Promoted defaults and their speeds\n\n"
    )
    defaults += _facts_table(facts, "default")
    defaults += "\nSpeeds of the standing default combination:\n\n"
    defaults += _facts_table(facts, "speed")
    sections["defaults"] = defaults
    var fp = String("## Standing fingerprint pair and gate exceptions\n\n")
    fp += _facts_table(facts, "fingerprint")
    fp += "\nNamed exceptions the gate carries:\n\n"
    fp += _facts_table(facts, "exception")
    sections["fingerprints"] = fp
    var best = String("## Best-known per shape (all measured combinations)\n\n")
    best += best_known_section(rows, combos, facts)
    sections["best_known"] = best
    var cache = String("## Cache price per path. Per-position means per stored layer-position: 13 global layers at 131,072 positions plus 39 windowed layers at 2,048 positions = 1,783,808 stored layer-positions; totals are layer-positions x per-position price.\n\n")
    cache += _facts_table(facts, "cache")
    sections["cache_prices"] = cache
    return sections^


def section_markers(name: String) -> Tuple[String, String]:
    return (
        String("<!-- BEGIN tuner:") + name + " -->",
        String("<!-- END tuner:") + name + " -->",
    )


def update_current(existing: String, sections: Dict[String, String]) -> String:
    """Replace each generated section between its
    markers in an existing CURRENT.md. Text outside the
    markers (hand-written notes included) is preserved
    byte for byte. A section whose markers are absent
    is appended at the end, with its markers, so the
    next regeneration finds it."""
    var out = existing
    for name in ["defaults", "fingerprints", "best_known", "cache_prices"]:
        var body_opt = sections.get(name)
        if not body_opt:
            continue
        var body = body_opt.value()
        var markers = section_markers(name)
        var begin = markers[0]
        var end = markers[1]
        var bi = find_sub(out, begin)
        var ei = find_sub(out, end)
        if bi >= 0 and ei > bi:
            out = (
                String(out[byte=0 : bi + begin.byte_length()])
                + "\n"
                + body
                + String(out[byte=ei : out.byte_length()])
            )
        else:
            out += "\n" + begin + "\n" + body + end + "\n"
    return out


def fresh_current(sections: Dict[String, String]) -> String:
    """A first CURRENT.md: title, the generated
    sections in standing order, and a hand notes
    section the generator never touches."""
    var out = String("# Current standing stats\n\n")
    out += (
        "Source filings are cited by their path from the"
        " repository root: bench/… is the root bench"
        " directory; mojo-engine/bench/… is the engine"
        " subtree's bench directory. Both exist; do not"
        " merge them.\n\n"
    )
    out += (
        "The engine's current state on one page: the"
        " promoted defaults and their speeds, the standing"
        " fingerprint pair, the gate's named exceptions,"
        " the best-known figure per shape across every"
        " measured combination, and the cache price per"
        " path. Every figure carries the filing it came"
        " from. Sections between tuner markers are"
        " generated by the sweep harness (tools/tuner);"
        " the hand notes at the bottom are not.\n\n"
    )
    for name in ["defaults", "fingerprints", "best_known", "cache_prices"]:
        var body_opt = sections.get(name)
        if body_opt:
            var markers = section_markers(name)
            out += markers[0] + "\n" + body_opt.value() + markers[1] + "\n\n"
    out += "## Hand notes\n\n"
    out += "Notes written by hand live here and in any text outside the tuner markers; regeneration preserves them.\n"
    return out
