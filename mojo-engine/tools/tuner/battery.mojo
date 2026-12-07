# tuner/battery.mojo - the fixed test battery, as data.
#
# Every combination runs the same battery, in this
# order, at the same shapes. The shapes are constants
# of the battery, recorded in every result row's
# detail, so two sweeps at different times are
# comparable leg for leg:
#
#   resolve      (host) the referee: the combination
#                resolves through the engine's own
#                loaders, or refuses by name.
#   golden       (card) teacher-forced first-8 against
#                the combination's applicable golden
#                record. A combination whose storage or
#                numerics legitimately move tokens runs
#                under its own frozen record when one
#                exists; with no record, a divergence is
#                flagged NUMERICS-REVIEW with the
#                divergence recorded - never auto-passed
#                and never auto-promoted.
#   fingerprint  (card) the whole-prefill hidden
#                fingerprint pair at 512 and 1,022,
#                with distances from the reference pair
#                and the worst per-element drift the
#                harness measured.
#   prefill      (card) prefill tok/s at 512 and 1,022.
#   decode       (card) plain decode tok/s.
#   decode_attn  (card) decode tok/s at 18, 512 and
#                2,048 stored tokens; only for
#                combinations that touch attention or
#                the cache.
#   draft        (card) draft effective tok/s at
#                histories 20 and 2,100; only for
#                combinations that touch the spec path.
#   long_context (card) prefill tok/s and the hidden
#                fingerprint at 4,096, plus decode
#                tok/s at 4,096 stored tokens (a depth
#                past the 2,048 sliding window, so the
#                ring wraps); only for combinations
#                that touch attention or the cache.
#                Its row detail carries prefill4096,
#                fp4096 and attn4096.
#
# Shapes deliberately excluded, with reasons: batch>1
# legs (the battery prices the batch-1 serving shape;
# batching is a serving-policy axis, not a route axis),
# short-prompt prefill legs at 32/128 (the 512 leg
# already prices the small-shape regime the routes
# differ in), and prefill shapes beyond 4,096 (the
# 4,096 leg crosses the window wrap, which is the
# long-context behavior under test; deeper shapes are
# priced by the dedicated long-context card proofs,
# not the sweep).
#
# The default combination runs every leg: it is the
# referee baseline every other row is read against.

from tuner.combine import Combination
from tuner.registry import Inventory
from tuner.textutil import read_file_opt, trim

comptime STAGE_RESOLVE = "resolve"
comptime STAGE_GOLDEN = "golden"
comptime STAGE_FINGERPRINT = "fingerprint"
comptime STAGE_PREFILL = "prefill"
comptime STAGE_DECODE = "decode"
comptime STAGE_DECODE_ATTN = "decode_attn"
comptime STAGE_DRAFT = "draft"
comptime STAGE_LONG_CONTEXT = "long_context"

# The standing fingerprint pair of the promoted
# default. Landing note (2026-12-02): the pair moved
# with Beat-It Wave 12's landing, which promoted the
# split-dot attention route to the prefill default
# under David's grant of the gate's second named
# exception. The previous pair (369.1010090652853 /
# 99.85849310085177) is now the reading of the
# split-dot OFF route (the wave-5 grouped kernel),
# which the battery treats as a combination like any
# other: its distance from this reference is its
# recorded fact, not an error.
comptime REFERENCE_FP512 = 368.83943708986044
comptime REFERENCE_FP1022 = 99.86595419794321
comptime GATE_DRIFT_BOUND = 1e-6


def stage_order() -> List[String]:
    """The battery's stage order; ledger and report
    both read it from here."""
    var stages = List[String]()
    stages.append(STAGE_RESOLVE)
    stages.append(STAGE_GOLDEN)
    stages.append(STAGE_FINGERPRINT)
    stages.append(STAGE_PREFILL)
    stages.append(STAGE_DECODE)
    stages.append(STAGE_DECODE_ATTN)
    stages.append(STAGE_DRAFT)
    stages.append(STAGE_LONG_CONTEXT)
    return stages^


def stage_executor(stage: String) -> String:
    """The program that executes a stage on the card
    (or, for resolve, in this harness). Named so a
    prepared card script and a filed result cite the
    same executor."""
    if stage == STAGE_RESOLVE:
        return "tuner resolve (engine config loaders + dispatch table)"
    if stage == STAGE_GOLDEN:
        return "tests/server_proof_gpu_generate.mojo (teacher-forced gate)"
    if stage == STAGE_FINGERPRINT:
        # Cycle-3 fix G060 (interim branch): the 1,022-only
        # proof produces none of the fingerprint stage's
        # metrics, so the stage is named unwired until a
        # shapes executor exists; run_record refuses the
        # metrics by name rather than filing numbers no
        # in-tree executor could have produced.
        return "unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
    if stage == STAGE_PREFILL:
        return "unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
    if stage == STAGE_DECODE:
        return "the in-tree timing executor (decode leg; the executor the first-card correction folded timing15's threading into)"
    if stage == STAGE_DECODE_ATTN:
        return "tests/server_proof_decode_price9.mojo (stored-depth legs)"
    if stage == STAGE_DRAFT:
        return "tests/server_proof_verify_resident.mojo (session legs)"
    if stage == STAGE_LONG_CONTEXT:
        return "unwired: no in-tree executor produces prefill512/prefill4096/fp512/fp1022"
    return "unknown stage"


def stage_is_card(stage: String) -> Bool:
    return stage != STAGE_RESOLVE


def reference_first8() -> List[Int]:
    """The standing golden record: the teacher-forced
    first-8 of the known-good engine on the battery's
    fixed prompt."""
    var out = List[Int]()
    out.append(13796)
    out.append(26)
    out.append(1573)
    out.append(373)
    out.append(290)
    out.append(2167)
    out.append(26899)
    out.append(1212)
    return out^


def _touches_attention_or_cache(combo: Combination, inv: Inventory) -> Bool:
    if combo.kind == "default":
        return True
    if combo.kind == "path" or combo.kind == "preset":
        # A paths combination moves the cache storage,
        # layout, or activation routes by construction.
        return True
    if combo.kind == "site":
        return (
            combo.forced_site == "prefill.attention"
            or combo.forced_site == "prefill.kv_append"
            or combo.forced_site == "prefill.residency"
        )
    for i in range(len(combo.knob_env)):
        # Two attention singles live in the registry's
        # "prefill" section, so the section check below
        # misses them; their names decide.
        if (
            combo.knob_env[i] == "MOJO_ENGINE_PREFILL_ATTN_GQA"
            or combo.knob_env[i] == "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT"
        ):
            return True
        var info = inv.knob_named(combo.knob_env[i])
        if info:
            var section = info.value().section
            if (
                section == "attention"
                or section == "prefix"
                or section == "paths"
            ):
                return True
    return False


def _touches_spec(combo: Combination, inv: Inventory) -> Bool:
    if combo.kind == "default":
        return True
    if combo.kind == "path" or combo.kind == "preset":
        # A cache dtype/layout path or preset rewrites the
        # KV bytes the draft and verify path reads, so the
        # draft legs price it like a spec change.
        for i in range(len(combo.knob_env)):
            if (
                combo.knob_env[i] == "MOJO_ENGINE_CACHE_DTYPE"
                or combo.knob_env[i] == "MOJO_ENGINE_CACHE_LAYOUT"
            ):
                return True
    if combo.kind == "site":
        return (
            combo.forced_site == "spec.verify"
            or combo.forced_site == "spec.verify_residency"
        )
    for i in range(len(combo.knob_env)):
        var info = inv.knob_named(combo.knob_env[i])
        if info:
            var section = info.value().section
            if section == "spec" or section == "lookup":
                return True
    return False


def legs_for(combo: Combination, inv: Inventory) -> List[String]:
    """The battery stages after resolve that apply to
    this combination, in battery order."""
    var legs = List[String]()
    legs.append(STAGE_GOLDEN)
    legs.append(STAGE_FINGERPRINT)
    legs.append(STAGE_PREFILL)
    legs.append(STAGE_DECODE)
    if _touches_attention_or_cache(combo, inv):
        legs.append(STAGE_DECODE_ATTN)
    if _touches_spec(combo, inv):
        legs.append(STAGE_DRAFT)
    if _touches_attention_or_cache(combo, inv):
        legs.append(STAGE_LONG_CONTEXT)
    return legs^


struct GoldenRecord(Copyable, Movable):
    """One frozen golden record: the first-8 a route
    signature is held to, and where the record came
    from. The key is a route signature, or "reference"
    for the standing record."""

    var key: String
    var first8: List[Int]
    var source: String

    def __init__(out self, key: String, var first8: List[Int], source: String):
        self.key = key
        self.first8 = first8^
        self.source = source


def load_golden_records(path: String) raises -> List[GoldenRecord]:
    """Golden records from a text file: one per line,
    `key | t1,t2,...,t8 | source` with exactly 8 integer
    tokens; blank lines and lines starting with '#' are
    skipped. A missing file yields just the standing
    reference record, so the battery is defined even
    before any combination earns a record of its own.
    A malformed line, a token count other than 8, or a
    repeated key (including "reference", which the
    built-in standing record already owns) refuses with
    tuner_golden_malformed naming the line: a silently
    dropped record would downgrade this frozen gate to
    a reference comparison without anyone noticing."""
    var records = List[GoldenRecord]()
    records.append(
        GoldenRecord(
            "reference",
            reference_first8(),
            "the standing golden record (repo golden/ and the wave"
            " filings' teacher-forced gate)",
        )
    )
    var text_opt = read_file_opt(path)
    if not text_opt:
        return records^
    var seen = List[String]()
    seen.append(String("reference"))
    var lines = text_opt.value().split("\n")
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line == "" or line.startswith("#"):
            continue
        var where = path + " line " + String(li + 1)
        var fields = line.split("|")
        if len(fields) != 3:
            raise Error(
                "tuner_golden_malformed: "
                + where
                + ": expected 'key | t1,...,t8 | source'"
            )
        var tokens = String(fields[1]).split(",")
        var first8 = List[Int]()
        for t in range(len(tokens)):
            try:
                first8.append(Int(trim(String(tokens[t]))))
            except:
                raise Error(
                    "tuner_golden_malformed: "
                    + where
                    + ": token "
                    + String(t + 1)
                    + " is not an integer"
                )
        if len(first8) != 8:
            raise Error(
                "tuner_golden_malformed: "
                + where
                + ": a golden record holds exactly 8 tokens, got "
                + String(len(first8))
            )
        var key = trim(String(fields[0]))
        for s in range(len(seen)):
            if seen[s] == key:
                raise Error(
                    "tuner_golden_malformed: "
                    + where
                    + ": repeated golden record key '"
                    + key
                    + "'"
                )
        seen.append(key)
        records.append(
            GoldenRecord(key, first8^, trim(String(fields[2])))
        )
    return records^


def golden_verdict(
    records: List[GoldenRecord], signature: String, observed: List[Int]
) -> Tuple[String, String]:
    """The golden stage's verdict for one combination.

    (verdict, detail): PASS when the observed first-8
    matches the combination's own frozen record, or the
    reference record when it has none; GOLDEN_FAIL when
    it diverges from its OWN record (a correctness
    break against a frozen expectation); NUMERICS-REVIEW
    when it diverges from the reference with no record
    of its own - the divergence (first differing index,
    expected and observed) is recorded, and the call is
    David's, never the harness's."""
    var reference = reference_first8()
    for r in range(len(records)):
        if records[r].key == signature:
            var record = records[r].first8.copy()
            if _first8_equal(record, observed):
                return (
                    String("PASS"),
                    String("matches its frozen record (") + records[r].source + ")",
                )
            var idx = _first_divergence(record, observed)
            return (
                String("GOLDEN_FAIL"),
                String("diverges from its own frozen record at index ")
                + String(idx)
                + ": record="
                + _first8_text(record)
                + " observed="
                + _first8_text(observed),
            )
    if _first8_equal(reference, observed):
        return (String("PASS"), String("matches the reference record"))
    var idx = _first_divergence(reference, observed)
    return (
        String("NUMERICS-REVIEW"),
        String("diverges from the reference record at index ")
        + String(idx)
        + ": reference="
        + _first8_text(reference)
        + " observed="
        + _first8_text(observed)
        + "; no frozen record for signature "
        + signature
        + "; flagged for David's call, never auto-passed",
    )


def reference_records() -> List[GoldenRecord]:
    """The battery's three fixed golden records
    (cycle-3 fix G185): the Glimmer subset fixture's
    three prompts, each with its frozen teacher-forced
    first-8. The golden stage requires every record to
    match before PASS; the single standing record
    (reference_first8) is the factual_capital record,
    kept as the per-prompt core's reference."""
    var out = List[GoldenRecord]()
    var capital = List[Int]()
    for v in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        capital.append(v)
    out.append(
        GoldenRecord(
            "factual_capital",
            capital^,
            "golden/fixtures/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.subset.golden.jsonl",
        )
    )
    var science = List[Int]()
    for v in [465, 30, 59, 26, 2473, 2406, 290, 220]:
        science.append(v)
    out.append(
        GoldenRecord(
            "factual_science",
            science^,
            "golden/fixtures/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.subset.golden.jsonl",
        )
    )
    var history = List[Int]()
    for v in [71559, 90930, 26, 2055, 812, 290, 89311, 323]:
        history.append(v)
    out.append(
        GoldenRecord(
            "factual_history",
            history^,
            "golden/fixtures/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.subset.golden.jsonl",
        )
    )
    return out^


def golden_verdict_multi(
    records: List[GoldenRecord],
    signature: String,
    observed: List[GoldenRecord],
) -> Tuple[String, String]:
    """The golden stage's verdict over the battery's
    three records (cycle-3 fix G185). `observed` carries
    one (prompt-id, first-8) entry per reference record,
    keyed by prompt id. Every record must match before
    PASS; the first mismatch decides, follows the
    single-record GOLDEN_FAIL / NUMERICS-REVIEW split
    for that record, and names the record. The
    factual_capital record goes through golden_verdict
    itself, so a combination's own frozen record keeps
    its standing meaning."""
    var refs = reference_records()
    for r in range(len(refs)):
        var ref_rec = refs[r].copy()
        var obs: Optional[List[Int]] = None
        for o in range(len(observed)):
            if observed[o].key == ref_rec.key:
                obs = Optional[List[Int]](observed[o].first8.copy())
                break
        if not obs:
            return (
                String("NUMERICS-REVIEW"),
                String("no observed first-8 recorded for prompt ")
                + ref_rec.key
                + "; flagged for David's call, never auto-passed",
            )
        if ref_rec.key == "factual_capital":
            var verdict = golden_verdict(records, signature, obs.value())
            if verdict[0] != "PASS":
                return verdict^
            continue
        if _first8_equal(ref_rec.first8, obs.value()):
            continue
        var idx = _first_divergence(ref_rec.first8, obs.value())
        return (
            String("NUMERICS-REVIEW"),
            String("diverges from the reference record for prompt ")
            + ref_rec.key
            + " at index "
            + String(idx)
            + ": reference="
            + _first8_text(ref_rec.first8)
            + " observed="
            + _first8_text(obs.value())
            + "; flagged for David's call, never auto-passed",
        )
    return (
        String("PASS"),
        String(
            "matches all three reference records"
            " (factual_capital, factual_science, factual_history)"
        ),
    )


def _first8_equal(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _first_divergence(a: List[Int], b: List[Int]) -> Int:
    var n = len(a) if len(a) < len(b) else len(b)
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _first8_text(first8: List[Int]) -> String:
    var out = String("[")
    for i in range(len(first8)):
        if i > 0:
            out += ", "
        out += String(first8[i])
    out += "]"
    return out
