# reasons/entry.mojo - what one reason-ledger entry IS,
# plus the classifier that decides whether a diag seam
# line carries a verdict worth recording.
#
# Pure: no IO, no env, no state. ledger.mojo owns the
# store; seam.mojo owns the wiring; this file owns the
# entry shape and the classification rule, so both are
# testable without a process around them.
#
# THE ENTRY. One recorded reason: when it happened
# (wall-clock unix nanos, the telemetry span module's
# clock), which module decided it, what kind of decision
# it was, the limit or switch that governed it, the
# configured value of that limit, the observed value
# that tripped it, and the plain-language reason text.
# A field the source emission does not carry is marked
# ABSENT (its has_* flag is False and the plain line
# prints the literal token `absent`); the ledger never
# invents a value to fill a slot.
#
# THE KINDS. refusal: a named refusal (a load, a pool,
# a route said no). cap: a configured cap was reached
# or applied. gate: a gate decision diverted the run
# (the dispatch table's alarm lines are the standing
# example: a key missed or lost and a fallback ran).
# slowdown: a slower path was taken in place of the
# asked-for one (a fallback route, a per-row path in
# place of a batched one).
#
# THE CLASSIFIER. classify_diag(phase, msg) reads one
# diag seam emission (the exact pair log_debug takes)
# and returns its kind, or "" when the line carries no
# verdict. The rule is deliberately conservative and
# matches the tree's own spellings:
#   - a message containing "refus" is a refusal (the
#     tree spells its refusals refuse / refused /
#     refusal / refusing, and named tokens like
#     prefix_isolation_refused contain it);
#   - a message naming a cap ("cap=" or " cap ") is a
#     cap record;
#   - a message naming a fallback ("fallback", "fell
#     back") is a slowdown: a slower path stood in;
#   - every non-refusal, non-cap, non-fallback
#     emission under the dispatch phase is a gate
#     decision (that module's seam traffic is its
#     resolution decisions and their alarms);
#     dispatch-phase refusals classify as refusal,
#     because the refusal test runs first.
# The content tests run on a lowercase-normalized
# copy of the message (and the phase test on a
# lowercase-normalized phase), so a capitalized
# spelling ("Refused:", "REFUSAL") classifies the
# same as its lowercase form, and they run ahead of
# the dispatch phase fallback, so a dispatch line
# whose content carries a more specific verdict
# classifies by that verdict.
# Anything else is not a verdict and is not recorded.
# The structured record() path on the ledger is the
# precise instrument; the classifier is the tap that
# lets verdict-bearing seam lines land without their
# call sites changing shape.

comptime KIND_REFUSAL = "refusal"
comptime KIND_CAP = "cap"
comptime KIND_GATE = "gate"
comptime KIND_SLOWDOWN = "slowdown"

comptime ABSENT = "absent"


struct ReasonEntry(Copyable, Movable):
    """One recorded reason, in run order (seq is the
    ledger's own sequence number, 1-based and strictly
    increasing across the store's life, evictions
    included, so a gap in the held seqs is the visible
    shape of an eviction)."""

    var seq: Int
    var time_ns: Int64
    var module: String
    var kind: String
    var limit_name: String
    var has_limit: Bool
    var configured: String
    var has_configured: Bool
    var observed: String
    var has_observed: Bool
    var reason: String

    def __init__(
        out self,
        seq: Int,
        time_ns: Int64,
        module: String,
        kind: String,
        limit_name: String,
        has_limit: Bool,
        configured: String,
        has_configured: Bool,
        observed: String,
        has_observed: Bool,
        reason: String,
    ):
        self.seq = seq
        self.time_ns = time_ns
        self.module = module
        self.kind = kind
        self.limit_name = limit_name
        self.has_limit = has_limit
        self.configured = configured
        self.has_configured = has_configured
        self.observed = observed
        self.has_observed = has_observed
        self.reason = reason

    def plain_line(self) -> String:
        """The entry as one plain line, the shape the
        diag mirror and the run dump both print:
        fixed fields in a fixed order, an unfilled
        field spelled `absent`, the reason text last
        (it may contain spaces)."""
        var limit = self.limit_name if self.has_limit else ABSENT
        var configured = self.configured if self.has_configured else ABSENT
        var observed = self.observed if self.has_observed else ABSENT
        return (
            "reason seq="
            + String(self.seq)
            + " kind="
            + self.kind
            + " module="
            + self.module
            + " limit="
            + limit
            + " configured="
            + configured
            + " observed="
            + observed
            + " text="
            + self.reason
        )


def classify_diag(phase: String, msg: String) -> String:
    """The kind a diag seam emission carries, or ""
    when it carries no verdict. See the header for the
    rule and its rationale."""
    var m = msg.lower()
    var ph = phase.lower()
    if m.find("refus") != -1:
        return KIND_REFUSAL
    if m.find("cap=") != -1 or m.find(" cap ") != -1:
        return KIND_CAP
    if m.find("fallback") != -1 or m.find("fell back") != -1:
        return KIND_SLOWDOWN
    if ph == "dispatch":
        return KIND_GATE
    return String("")


struct DiagFields(Copyable, Movable):
    """The structured fields one diag line carries, as
    extracted by diag_fields: the limit or switch the
    line names and the values it states, each behind
    its own has_* flag."""

    var limit_name: String
    var has_limit: Bool
    var configured: String
    var has_configured: Bool
    var observed: String
    var has_observed: Bool

    def __init__(out self):
        self.limit_name = String("")
        self.has_limit = False
        self.configured = String("")
        self.has_configured = False
        self.observed = String("")
        self.has_observed = False


def _apply_token(mut fields: DiagFields, token: String):
    """One space-separated token's contribution to the
    fields: only key=value tokens speak, and only the
    keys the ledger understands. A MOJO_ENGINE_* key
    names the governing switch (its value is the
    configured value in force); cap= names the cap it
    states; limit= names a limit; observed= states the
    observed value. First speaker wins per field, so a
    line's own headline value is never overwritten by a
    later mention."""
    var eq = token.find("=")
    if eq <= 0:
        return
    var key = String(token[byte=0:eq])
    var value = String(token[byte=eq + 1 : token.byte_length()])
    if key.startswith("MOJO_ENGINE_"):
        if not fields.has_limit:
            fields.limit_name = key
            fields.has_limit = True
            fields.configured = value
            fields.has_configured = True
    elif key == "cap":
        if not fields.has_limit:
            fields.limit_name = key
            fields.has_limit = True
            fields.configured = value
            fields.has_configured = True
    elif key == "limit":
        if not fields.has_limit:
            fields.limit_name = value
            fields.has_limit = True
    elif key == "observed":
        if not fields.has_observed:
            fields.observed = value
            fields.has_observed = True


def diag_fields(msg: String) -> DiagFields:
    """Extract the structured fields from a diag
    message's key=value tokens. Fields the line does
    not state stay absent; nothing is inferred."""
    var fields = DiagFields()
    var bytes = msg.as_bytes()
    var start = 0
    for i in range(len(bytes) + 1):
        if i == len(bytes) or bytes[i] == 32:
            if i > start:
                _apply_token(
                    fields, String(msg[byte=start:i])
                )
            start = i + 1
    return fields^
