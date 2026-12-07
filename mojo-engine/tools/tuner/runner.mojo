# tuner/runner.mojo - the sweep driver.
#
# Modes:
#   host          everything runnable without the card:
#                 inventory, enumeration, the referee
#                 over every combination (resumable
#                 through the ledger), the ranked
#                 report, and the bench index/stats
#                 refresh. This is the mode the harness
#                 is proven end to end in.
#   prepare-card  write one step script per canonical
#                 combination that still owes card
#                 stages. The scripts carry the RUNBOOK
#                 discipline as named steps (phase lock,
#                 tree staging, tenant drain, golden
#                 gate, stage runs, record-back, tenant
#                 restore) and refuse to run without
#                 TUNER_CARD_CONFIRM=1. Steps and stages
#                 the harness cannot perform itself are
#                 not echoed as if done: each refuses
#                 loudly by name (exit 3), so a prepared
#                 script never exits 0 having only
#                 echoed. Preparation only: this harness
#                 never executes a card script.
#   record        append one stage row to a sweep
#                 ledger (the card window's way back
#                 in), then regenerate the report.
#   report        regenerate a sweep's report from its
#                 ledger.
#   inventory     print the inventory markdown.
#
# The referee refuses to run under a contaminated
# environment (tuner_env_not_clean): the engine's
# EnvView seam reads the process environment over the
# file layer, so a stray MOJO_ENGINE_* variable would
# silently rewrite every combination. run_host.sh
# clears them; a direct caller must too.

from tuner.battery import (
    REFERENCE_FP1022,
    REFERENCE_FP512,
    GoldenRecord,
    golden_verdict_multi,
    legs_for,
    load_golden_records,
    reference_records,
    stage_executor,
    stage_is_card,
    stage_order,
)
from tuner.combine import (
    Combination,
    combinations_markdown,
    enumerate_combinations,
)
from tuner.ledger import (
    VERDICT_GOLDEN_FAIL,
    VERDICT_MEASURED,
    VERDICT_NUMERICS_REVIEW,
    VERDICT_OK,
    VERDICT_PASS,
    VERDICT_REFUSED,
    VERDICT_SKIPPED_DUPLICATE,
    VERDICT_UNBUILT,
    LedgerRow,
    append_row,
    completed_stages,
    detail_value,
    ledger_jsonl_path,
    read_ledger,
    row_for,
)
from tuner.log import tlog
from tuner.registry import Inventory, build_inventory, inventory_markdown
from tuner.report import (
    FilingInfo,
    current_sections,
    filing_info,
    fresh_current,
    generate_report,
    load_facts,
    load_headlines,
    runs_index,
    update_current,
)
from tuner.resolve import env_contamination, resolve_combination
from tuner.textutil import (
    find_sub,
    join_strings,
    parse_number_opt,
    read_file_opt,
    trim,
    write_file,
)


struct Options(Copyable, Movable):
    var mode: String
    var src: String
    var sweep: String
    var out_dir: String
    var max_tier: Int
    var overlay: String
    var bench_dir: String
    var filings_list: String
    var golden_path: String
    var facts_path: String
    var headlines_path: String
    var combo: String
    var stage: String
    var verdict: String
    var detail: String

    def __init__(out self):
        self.mode = "host"
        self.src = "src"
        self.sweep = "host-dry"
        self.out_dir = ""
        self.max_tier = 1
        self.overlay = ""
        self.bench_dir = "../bench"
        self.filings_list = ""
        self.golden_path = "tools/tuner/golden_records.txt"
        self.facts_path = "tools/tuner/standing_facts.txt"
        self.headlines_path = "tools/tuner/run_headlines.txt"
        self.combo = ""
        self.stage = ""
        self.verdict = ""
        self.detail = ""


def parse_args(args: List[String]) raises -> Options:
    var opts = Options()
    if len(args) >= 2:
        opts.mode = args[1]
    var i = 2
    while i < len(args):
        var flag = args[i]
        if i + 1 >= len(args):
            raise Error("tuner_bad_args: flag " + flag + " needs a value")
        var value = args[i + 1]
        if flag == "--src":
            opts.src = value
        elif flag == "--sweep":
            opts.sweep = value
        elif flag == "--out":
            opts.out_dir = value
        elif flag == "--max-tier":
            opts.max_tier = Int(value)
        elif flag == "--overlay":
            opts.overlay = value
        elif flag == "--bench-dir":
            opts.bench_dir = value
        elif flag == "--filings":
            opts.filings_list = value
        elif flag == "--golden":
            opts.golden_path = value
        elif flag == "--facts":
            opts.facts_path = value
        elif flag == "--headlines":
            opts.headlines_path = value
        elif flag == "--combo":
            opts.combo = value
        elif flag == "--stage":
            opts.stage = value
        elif flag == "--verdict":
            opts.verdict = value
        elif flag == "--detail":
            opts.detail = value
        else:
            raise Error("tuner_bad_args: unknown flag " + flag)
        i += 2
    if opts.out_dir == "":
        opts.out_dir = "tools/tuner/runs/" + opts.sweep
    return opts^


def _sanitize_detail(text: String) -> String:
    """Ledger details are `k=v;k=v` carriers on one
    line: the semicolon is the pair separator and is
    preserved; newlines (which would break the
    one-row-per-line ledger) and table pipes (which
    would break the readable face) are flattened so a
    row always parses back."""
    var out = String("")
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == 10 or b == 13:
            out += " "
        elif b == 124:  # |
            out += "/"
        else:
            out += String(text[byte=i : i + 1])
    return out


def _sanitize_freetext(text: String) -> String:
    """Cycle-1 fix L100: the free-text variant for
    embedded error segments. A detail VALUE may not
    contain ';' (the pair separator), but error text
    is prose and does; flatten its semicolons to
    commas so the row still parses back with its
    metric fields unchanged. Applied to the free-text
    segment only, never to a metric carrier."""
    var out = String("")
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == 10 or b == 13:
            out += " "
        elif b == 124:  # |
            out += "/"
        elif b == 59:  # ;
            out += ","
        else:
            out += String(text[byte=i : i + 1])
    return out


def _sanitize_error_segment(detail: String) -> String:
    """Flatten the free-text error= segment of a detail
    (its value runs to the end of the string, the
    composition run_host writes and the record script
    documents); metric pairs before it pass through
    _sanitize_detail unchanged."""
    var at = find_sub(detail, "error=")
    if at < 0:
        return _sanitize_detail(detail)
    var head = String(detail[byte=0 : at + 6])
    var tail = String(detail[byte=at + 6 : detail.byte_length()])
    return _sanitize_detail(head) + _sanitize_freetext(tail)


def _combo_by_id(
    combos: List[Combination], id: String
) -> Optional[Combination]:
    for i in range(len(combos)):
        if combos[i].id == id:
            return Optional[Combination](combos[i].copy())
    return Optional[Combination](None)


def _refresh_bench(opts: Options, inv: Inventory, combos: List[Combination]) raises:
    """Regenerate bench/RUNS.md and the generated
    sections of bench/CURRENT.md. Best-effort by
    design: a missing bench dir or filings list logs
    and skips, never fails the sweep."""
    var rows = read_ledger_or_empty(opts.out_dir)
    # RUNS.md from the filings list, when one was given.
    if opts.filings_list != "":
        var list_opt = read_file_opt(opts.filings_list)
        if list_opt:
            var headlines = Dict[String, String]()
            var hl_opt = read_file_opt(opts.headlines_path)
            if hl_opt:
                headlines = load_headlines(hl_opt.value())
            var filings = List[FilingInfo]()
            var entries = list_opt.value().split("\n")
            for ni in range(len(entries)):
                var entry = trim(String(entries[ni]))
                if entry == "":
                    continue
                var text_opt = read_file_opt(entry)
                if not text_opt:
                    continue
                # The index lives in bench/: a filing in
                # bench/ links by name. Any other entry (a
                # filing still living in a lane worktree)
                # links by its path as given: bench/ and
                # mojo-engine/ are siblings at the same
                # depth, so a path relative to one resolves
                # identically from the other.
                var parts = entry.split("/")
                var name = String(parts[len(parts) - 1])
                var link = entry
                if entry.startswith(opts.bench_dir + "/"):
                    link = name
                elif entry.startswith("bench/"):
                    # An entry given relative to mojo-engine/
                    # (bench/<name>): the filing lives in
                    # mojo-engine/bench/, a sibling of bench/,
                    # so the index must climb out and back in;
                    # the bare bench/ path resolves to
                    # bench/bench/, which does not exist.
                    link = "../mojo-engine/" + entry
                filings.append(
                    filing_info(name, link, text_opt.value(), headlines)
                )
            var sweep_rows = List[List[LedgerRow]]()
            sweep_rows.append(rows.copy())
            var sweep_ids = List[String]()
            sweep_ids.append(opts.sweep)
            write_file(
                opts.bench_dir + "/RUNS.md", runs_index(filings, sweep_rows, sweep_ids)
            )
            _ = tlog("report", "RUNS.md regenerated: " + String(len(filings)) + " filings")
    # CURRENT.md generated sections.
    var facts_opt = read_file_opt(opts.facts_path)
    if facts_opt:
        var facts = load_facts(facts_opt.value())
        var sections = current_sections(facts, rows, combos)
        var current_path = opts.bench_dir + "/CURRENT.md"
        var existing = read_file_opt(current_path)
        var body: String
        if existing:
            body = update_current(existing.value(), sections)
        else:
            body = fresh_current(sections)
        write_file(current_path, body)
        _ = tlog("report", "CURRENT.md generated sections refreshed")


def run_host(opts: Options) raises:
    var inv = build_inventory(opts.src, opts.overlay)
    var dirty = env_contamination(inv)
    if len(dirty) > 0:
        raise Error(
            "tuner_env_not_clean: the process environment"
            " supplies registry knobs ("
            + join_strings(dirty, ", ")
            + "); the referee resolves through the EnvView"
            " seam, which reads the environment over the"
            " file layer, so these would silently rewrite"
            " every combination. Clear them (run_host.sh"
            " does) and rerun."
        )
    var combos = enumerate_combinations(inv, opts.max_tier)
    write_file(opts.out_dir + "/inventory.md", inventory_markdown(inv))
    write_file(opts.out_dir + "/combinations.md", combinations_markdown(combos))
    print("tuner: inventory knobs=" + String(len(inv.knobs)) + " boolean=" + String(len(inv.boolean_knobs())) + " sites=" + String(len(inv.sites)) + " variants=" + String(len(inv.variants)) + " held=" + String(len(inv.held)))
    print("tuner: combinations enumerated (tiers 0.." + String(opts.max_tier) + "): " + String(len(combos)))
    var rows = read_ledger(opts.out_dir)
    var seen_signatures = Dict[String, String]()
    for ci in range(len(combos)):
        var combo = combos[ci].copy()
        var done = completed_stages(rows, combo.id)
        var already = False
        for d in range(len(done)):
            if done[d] == "resolve":
                already = True
                break
        if already:
            var prior = row_for(rows, combo.id, "resolve")
            if prior and prior.value().verdict == "OK":
                var sig_opt = _detail_signature(prior.value().detail)
                if sig_opt:
                    seen_signatures[sig_opt.value()] = combo.id
            continue
        var result = resolve_combination(combo, inv)
        var row: LedgerRow
        if not result.ok:
            row = LedgerRow(
                opts.sweep,
                combo.id,
                "resolve",
                "REFUSED",
                _sanitize_detail(
                    "refusal="
                    + result.refusal
                    + ";error="
                    + _sanitize_freetext(result.detail)
                ),
            )
        elif result.signature in seen_signatures:
            row = LedgerRow(
                opts.sweep,
                combo.id,
                "resolve",
                "SKIPPED-DUPLICATE",
                "duplicate_of="
                + seen_signatures[result.signature]
                + ";signature="
                + result.signature,
            )
            _ = tlog("duplicate", combo.id + " -> " + seen_signatures[result.signature])
        else:
            seen_signatures[result.signature] = combo.id
            row = LedgerRow(
                opts.sweep,
                combo.id,
                "resolve",
                "OK",
                "signature=" + result.signature,
            )
        append_row(opts.out_dir, row)
        rows.append(row.copy())
    rows = read_ledger(opts.out_dir)
    write_file(opts.out_dir + "/report.md", generate_report(opts.sweep, rows, combos, inv))
    try:
        _refresh_bench(opts, inv, combos)
    except e:
        _ = tlog("report", "bench refresh skipped: " + String(e))
    var refused = 0
    var ok = 0
    var dups = 0
    for ci in range(len(combos)):
        var row_opt = row_for(rows, combos[ci].id, "resolve")
        if row_opt:
            var v = row_opt.value().verdict
            if v == "REFUSED":
                refused += 1
            elif v == "OK":
                ok += 1
            elif v == "SKIPPED-DUPLICATE":
                dups += 1
    print("tuner: referee: ok=" + String(ok) + " refused=" + String(refused) + " duplicates=" + String(dups))
    print("tuner: ledger at " + ledger_jsonl_path(opts.out_dir))


def read_ledger_or_empty(dir: String) -> List[LedgerRow]:
    """The sweep's rows, or none when the ledger does
    not exist yet or cannot be read (the bench refresh
    is best-effort; the sweep's own paths read the
    ledger strictly)."""
    try:
        return read_ledger(dir)
    except:
        return List[LedgerRow]()


def _detail_signature(detail: String) -> Optional[String]:
    var marker = "signature="
    var pos = detail.find(marker)
    if pos < 0:
        return Optional[String](None)
    var rest = String(detail[byte=pos + marker.byte_length() : detail.byte_length()])
    var semi = rest.find(";")
    if semi >= 0:
        var cut = String(rest[byte=0:semi])
        rest = cut
    return Optional[String](rest)


def _card_script(
    opts: Options, combo: Combination, missing: List[String], inv: Inventory
) -> String:
    """One prepared card step script. Named RUNBOOK
    steps, the combination's own switch assignment, and
    a hard confirmation gate: the script refuses to run
    (tuner_card_not_confirmed) until an operator sets
    TUNER_CARD_CONFIRM=1 inside a real card window."""
    var out = String("#!/bin/bash\n")
    out += "# Prepared by the tuner sweep harness for combination: " + combo.id + "\n"
    out += "# " + combo.description + "\n"
    out += "# PREPARATION ONLY. Run inside a card window, under the\n"
    out += "# RUNBOOK discipline (docs/RUNBOOK.md in inference-lab):\n"
    out += "# one window at a time, tenants drained and restored,\n"
    out += "# golden gate before any timing is trusted.\n"
    out += "set -euo pipefail\n\n"
    out += "if [ \"${TUNER_CARD_CONFIRM:-}\" != \"1\" ]; then\n"
    out += "  echo \"tuner_card_not_confirmed: set TUNER_CARD_CONFIRM=1 inside a real card window to run this script\" >&2\n"
    out += "  exit 2\n"
    out += "fi\n\n"
    out += "# --- the combination's switch assignment ---\n"
    for i in range(len(combo.knob_env)):
        out += "export " + combo.knob_env[i] + "=" + combo.knob_values[i] + "\n"
    out += "export MODULAR_TELEMETRY_ENABLED=0\n"
    out += "export MAX_SERVE_DISABLE_TELEMETRY=1\n"
    out += "export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318\n"
    if combo.table_spec != "":
        out += "TUNER_TABLE_FILE=\"" + opts.out_dir + "/steps/" + combo.id + ".table\"\n"
        out += "export MOJO_ENGINE_DISPATCH_TABLE=\"$(cat \"$TUNER_TABLE_FILE\")\"\n"
    out += "\n# --- named RUNBOOK steps ---\n"
    out += "# Steps this harness cannot perform itself are NOT\n"
    out += "# echoed as if done: each one refuses loudly, naming\n"
    out += "# the unwired step, and exits 3. A prepared script\n"
    out += "# must never exit 0 having only echoed intent.\n"
    out += "phase_lock() { exec 9>/tmp/itak-phase.lock; flock -w 14400 9; }\n"
    out += "stage_tree() { echo 'tuner_card_step_unwired: stage_tree (stage the sweep tree by git archive of the recorded commit; verify sha256 before use) is not wired in this script; perform it by hand under the RUNBOOK' >&2; exit 3; }\n"
    out += "tenant_drain() { echo 'tuner_card_step_unwired: tenant_drain (pin deploy-glimmer-llama-1 restart policy to no, drain card tenants, verify /health quiet) is not wired in this script; perform it by hand under the RUNBOOK' >&2; exit 3; }\n"
    out += "tenant_restore() { echo 'tuner_card_step_unwired: tenant_restore (restore tenants, verify /health = 200 on 8091/18098/8095) is not wired in this script; perform it by hand under the RUNBOOK' >&2; exit 3; }\n"
    out += "golden_gate() { echo 'tuner_card_step_unwired: golden_gate (teacher-forced first-8 must match the applicable golden record before any timing counts) is not wired in this script; perform it by hand under the RUNBOOK' >&2; exit 3; }\n"
    out += "record_back() { echo 'tuner_card_step_unwired: record_back (file each stage result with: tuner record --combo " + combo.id + " --stage <stage> --verdict <verdict> --detail <k=v;k=v>) is not wired in this script; perform it by hand under the RUNBOOK' >&2; exit 3; }\n\n"
    out += "phase_lock\nstage_tree\ntenant_drain\ngolden_gate\n"
    for si in range(len(missing)):
        var stage = missing[si]
        if stage == "resolve":
            continue
        out += "echo 'tuner_card_stage_unwired: stage " + stage + " via " + stage_executor(stage) + " is not wired in this script; run the stage by hand under the RUNBOOK and file it with record mode' >&2\n"
        out += "exit 3\n"
    out += "record_back\ntenant_restore\n"
    return out


def run_prepare_card(opts: Options) raises:
    var inv = build_inventory(opts.src, opts.overlay)
    var combos = enumerate_combinations(inv, opts.max_tier)
    var rows = read_ledger(opts.out_dir)
    var written = 0
    for ci in range(len(combos)):
        var combo = combos[ci].copy()
        var resolve_row = row_for(rows, combo.id, "resolve")
        if not resolve_row or resolve_row.value().verdict != "OK":
            continue
        var done = completed_stages(rows, combo.id)
        var missing = List[String]()
        var legs = legs_for(combo, inv)
        for li in range(len(legs)):
            var leg = legs[li]
            var have = False
            for d in range(len(done)):
                if done[d] == leg:
                    have = True
                    break
            if not have and stage_is_card(leg):
                missing.append(leg)
        if len(missing) == 0:
            continue
        write_file(
            opts.out_dir + "/steps/" + combo.id + ".sh",
            _card_script(opts, combo, missing, inv),
        )
        if combo.table_spec != "":
            write_file(
                opts.out_dir + "/steps/" + combo.id + ".table", combo.table_spec
            )
        written += 1
        _ = tlog("prepare", combo.id + ": " + String(len(missing)) + " card stages prepared")
    print("tuner: prepared card scripts: " + String(written))


def _parse_observed_records(detail: String) raises -> List[GoldenRecord]:
    """The observed first-8s a golden record call must
    carry in --detail: one observed_<prompt-id>=<8
    comma-separated ints> per battery reference record
    (cycle-3 fix G185). A missing prompt, a non-integer
    token, or a token count other than 8 refuses with
    the same tuner_bad_args family as before."""
    var refs = reference_records()
    var out = List[GoldenRecord]()
    for r in range(len(refs)):
        var key = refs[r].key
        var marker = "observed_" + key + "="
        var at = find_sub(detail, marker)
        if at < 0:
            raise Error(
                "tuner_bad_args: a golden record needs --detail "
                + marker
                + "<8 comma-separated ints> for every battery prompt"
            )
        var tail = String(
            detail[byte=at + marker.byte_length() : detail.byte_length()]
        )
        var semi = find_sub(tail, ";")
        if semi >= 0:
            var head = String(tail[byte=0:semi])
            tail = head^
        var tokens = tail.split(",")
        var first8 = List[Int]()
        for t in range(len(tokens)):
            try:
                first8.append(Int(trim(String(tokens[t]))))
            except:
                raise Error(
                    "tuner_bad_args: observed token "
                    + String(t + 1)
                    + " for prompt "
                    + key
                    + " is not an integer"
                )
        if len(first8) != 8:
            raise Error(
                "tuner_bad_args: observed for prompt "
                + key
                + " carries "
                + String(len(first8))
                + " tokens, expected 8"
            )
        out.append(GoldenRecord(key, first8^, "recorded observation"))
    return out^


def _is_hex(text: String, length: Int) -> Bool:
    """True when text is exactly `length` hex digits."""
    if text.byte_length() != length:
        return False
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        var ok = (
            (b >= 48 and b <= 57)
            or (b >= 97 and b <= 102)
            or (b >= 65 and b <= 70)
        )
        if not ok:
            return False
    return True


def _require_provenance(opts: Options) raises:
    """Cycle-3 fix G061: a card-stage record must carry
    its provenance in the detail: commit= (40-hex),
    executor= (exactly battery.stage_executor(stage))
    and log_sha256= (64-hex). Anything missing or
    malformed refuses with the one named refusal."""
    var commit = detail_value(opts.detail, "commit")
    var executor = detail_value(opts.detail, "executor")
    var log_sha = detail_value(opts.detail, "log_sha256")
    var ok = True
    if not commit or not _is_hex(commit.value(), 40):
        ok = False
    if not executor or executor.value() != stage_executor(opts.stage):
        ok = False
    if not log_sha or not _is_hex(log_sha.value(), 64):
        ok = False
    if not ok:
        raise Error(
            "tuner_record_unprovenanced: card stage "
            + opts.stage
            + " for "
            + opts.combo
            + " lacks commit/executor/log_sha256"
        )


def _refuse_unwired_metrics(opts: Options) raises:
    """Cycle-3 fix G060 (interim branch): while the
    prefill and long_context stages are unwired, a
    record for them carrying any of the metrics no
    in-tree executor produces refuses by name instead
    of filing numbers with no measurement behind them.
    The fingerprint stage's fp metrics are governed by
    the G182 recomputation below, not this refusal."""
    if opts.stage != "prefill" and opts.stage != "long_context":
        return
    for key in ["prefill512", "prefill4096", "fp512", "fp1022"]:
        if detail_value(opts.detail, key):
            raise Error(
                "tuner_record_unwired_metric: stage "
                + opts.stage
                + " for "
                + opts.combo
                + " carries "
                + key
                + ", which no in-tree executor produces ("
                + stage_executor(opts.stage)
                + ")"
            )


def _replace_detail_value(detail: String, key: String, value: String) -> String:
    """The detail string with one key's value replaced
    (the key must be present; callers check first)."""
    var pairs = detail.split(";")
    var out = String("")
    for i in range(len(pairs)):
        var pair = trim(String(pairs[i]))
        var eq = find_sub(pair, "=")
        if eq > 0 and String(pair[byte=0:eq]) == key:
            pair = key + "=" + value
        if i > 0:
            out += ";"
        out += pair
    return out


def _recompute_fingerprint_detail(opts: Options) raises -> String:
    """Cycle-3 fix G182: a fingerprint record's five
    metrics are recomputed, never filed on the caller's
    say-so. fp512/fp1022/dist512/dist1022/drift_max
    must all be present and parse (tuner_record_mismatch
    naming the field); the distances are recomputed
    from the fp values against the battery reference
    pair, a recorded distance off by more than
    max(1e-6, 1e-9*|fp|) refuses, and the recomputed
    distances are filed in place of the caller's."""
    var detail = opts.detail
    var names = List[String]()
    names.append("fp512")
    names.append("fp1022")
    names.append("dist512")
    names.append("dist1022")
    names.append("drift_max")
    var values = List[Float64]()
    for i in range(len(names)):
        var raw = detail_value(detail, names[i])
        if not raw:
            raise Error(
                "tuner_record_mismatch: fingerprint record for "
                + opts.combo
                + " lacks "
                + names[i]
            )
        var parsed = parse_number_opt(raw.value())
        if not parsed:
            raise Error(
                "tuner_record_mismatch: fingerprint record for "
                + opts.combo
                + " carries unparseable "
                + names[i]
                + " '"
                + raw.value()
                + "'"
            )
        values.append(parsed.value())
    var fp512 = values[0]
    var fp1022 = values[1]
    var dist512 = fp512 - REFERENCE_FP512
    var dist1022 = fp1022 - REFERENCE_FP1022
    var tol512 = 1.0e-6
    var rel512 = 1.0e-9 * (fp512 if fp512 >= 0 else -fp512)
    if rel512 > tol512:
        tol512 = rel512
    var tol1022 = 1.0e-6
    var rel1022 = 1.0e-9 * (fp1022 if fp1022 >= 0 else -fp1022)
    if rel1022 > tol1022:
        tol1022 = rel1022
    var d = values[2] - dist512
    if d < 0:
        d = -d
    if d > tol512:
        raise Error(
            "tuner_record_mismatch: fingerprint record for "
            + opts.combo
            + " carries dist512 "
            + String(values[2])
            + " but fp512 "
            + String(fp512)
            + " recomputes to "
            + String(dist512)
        )
    d = values[3] - dist1022
    if d < 0:
        d = -d
    if d > tol1022:
        raise Error(
            "tuner_record_mismatch: fingerprint record for "
            + opts.combo
            + " carries dist1022 "
            + String(values[3])
            + " but fp1022 "
            + String(fp1022)
            + " recomputes to "
            + String(dist1022)
        )
    detail = _replace_detail_value(detail, "dist512", String(dist512))
    detail = _replace_detail_value(detail, "dist1022", String(dist1022))
    return detail


def run_record(opts: Options) raises:
    if opts.combo == "" or opts.stage == "" or opts.verdict == "":
        raise Error(
            "tuner_bad_args: record needs --combo, --stage and --verdict"
        )
    # A recorded verdict is evidence; it is validated before
    # it is filed, never filed on the caller's say-so: the
    # combination must be an enumerated one, the stage a
    # battery stage, the verdict in the ledger vocabulary,
    # and the (combo, stage) pair not already recorded (a
    # verdict, once recorded, is the record; row_for reads
    # the first match, so a second row would be invisible
    # everywhere the record is read).
    var inv = build_inventory(opts.src, opts.overlay)
    var combos = enumerate_combinations(inv, opts.max_tier)
    var rows = read_ledger(opts.out_dir)
    var combo_opt = _combo_by_id(combos, opts.combo)
    if not combo_opt:
        raise Error(
            "tuner_record_unknown_combo: '"
            + opts.combo
            + "' is not an enumerated combination"
        )
    var stages = stage_order()
    var stage_known = False
    for i in range(len(stages)):
        if stages[i] == opts.stage:
            stage_known = True
    if not stage_known:
        raise Error("tuner_record_unknown_stage: '" + opts.stage + "'")
    if (
        opts.verdict != VERDICT_OK
        and opts.verdict != VERDICT_REFUSED
        and opts.verdict != VERDICT_PASS
        and opts.verdict != VERDICT_GOLDEN_FAIL
        and opts.verdict != VERDICT_NUMERICS_REVIEW
        and opts.verdict != VERDICT_MEASURED
        and opts.verdict != VERDICT_SKIPPED_DUPLICATE
        and opts.verdict != VERDICT_UNBUILT
    ):
        raise Error(
            "tuner_record_unknown_verdict: '" + opts.verdict + "'"
        )
    if row_for(rows, opts.combo, opts.stage):
        raise Error(
            "tuner_record_duplicate_stage: "
            + opts.combo
            + "|"
            + opts.stage
            + " already recorded; a verdict, once recorded,"
            + " is the record"
        )
    var detail = opts.detail
    if stage_is_card(opts.stage):
        # Card-stage records carry provenance (G061) and
        # may not file metrics no in-tree executor
        # produces (G060); both checks run before any
        # stage recomputation, on the caller's raw detail.
        _refuse_unwired_metrics(opts)
        _require_provenance(opts)
    if opts.stage == "fingerprint":
        # The fingerprint metrics are recomputed from
        # the fp values (G182), never filed as the
        # caller's unverified numbers; the recomputed
        # distances replace the caller's in the detail.
        detail = _recompute_fingerprint_detail(opts)
    if opts.stage == "golden":
        # The golden verdict is recomputed from the observed
        # first-8s against the loaded records, never filed as
        # the caller's unverified string; the computed detail
        # replaces the caller's free text.
        var observed = _parse_observed_records(opts.detail)
        var records = load_golden_records(opts.golden_path)
        var combo = combo_opt.value().copy()
        var resolved = resolve_combination(combo, inv)
        var computed = golden_verdict_multi(records, resolved.signature, observed)
        if opts.verdict != computed[0]:
            raise Error(
                "tuner_record_mismatch: caller verdict '"
                + opts.verdict
                + "' != computed golden verdict '"
                + computed[0]
                + "' ("
                + computed[1]
                + ")"
            )
        detail = computed[1]
    append_row(
        opts.out_dir,
        LedgerRow(
            opts.sweep,
            opts.combo,
            opts.stage,
            opts.verdict,
            _sanitize_error_segment(detail),
        ),
    )
    rows = read_ledger(opts.out_dir)
    write_file(opts.out_dir + "/report.md", generate_report(opts.sweep, rows, combos, inv))
    print("tuner: recorded " + opts.combo + "|" + opts.stage + " -> " + opts.verdict)


def run_report(opts: Options) raises:
    var inv = build_inventory(opts.src, opts.overlay)
    var combos = enumerate_combinations(inv, opts.max_tier)
    var rows = read_ledger(opts.out_dir)
    write_file(opts.out_dir + "/report.md", generate_report(opts.sweep, rows, combos, inv))
    try:
        _refresh_bench(opts, inv, combos)
    except e:
        _ = tlog("report", "bench refresh skipped: " + String(e))
    print("tuner: report regenerated for sweep " + opts.sweep)


def run(opts: Options) raises:
    if opts.mode == "host":
        run_host(opts)
    elif opts.mode == "prepare-card":
        run_prepare_card(opts)
    elif opts.mode == "record":
        run_record(opts)
    elif opts.mode == "report":
        run_report(opts)
    elif opts.mode == "inventory":
        var inv = build_inventory(opts.src, opts.overlay)
        print(inventory_markdown(inv))
    else:
        raise Error("tuner_bad_args: unknown mode '" + opts.mode + "'")
