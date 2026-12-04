# tuner/textutil.mojo - text, number and file helpers
# for the sweep harness. No engine knowledge lives here;
# every other tuner module builds on these primitives.

from std.os import getenv


def find_sub(text: String, needle: String, start: Int = 0) -> Int:
    """Index of needle in text at or after start, or -1.
    Byte-wise search; the tuner's texts are ASCII by
    construction (names, numbers, table specs)."""
    var tb = text.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return start
    var i = start
    while i + len(nb) <= len(tb):
        var hit = True
        for j in range(len(nb)):
            if tb[i + j] != nb[j]:
                hit = False
                break
        if hit:
            return i
        i += 1
    return -1


def contains(text: String, needle: String) -> Bool:
    return find_sub(text, needle) >= 0


def list_contains(items: List[String], needle: String) -> Bool:
    """Membership for string lists (kept distinct from
    the substring `contains` above: the two questions
    are different and sharing a name invited the wrong
    call)."""
    for i in range(len(items)):
        if items[i] == needle:
            return True
    return False


def trim(text: String) -> String:
    """Strip leading and trailing spaces, tabs and
    newlines."""
    var bytes = text.as_bytes()
    var lo = 0
    var hi = len(bytes)
    while lo < hi and (
        bytes[lo] == 32 or bytes[lo] == 9 or bytes[lo] == 10 or bytes[lo] == 13
    ):
        lo += 1
    while hi > lo and (
        bytes[hi - 1] == 32
        or bytes[hi - 1] == 9
        or bytes[hi - 1] == 10
        or bytes[hi - 1] == 13
    ):
        hi -= 1
    return String(text[byte=lo:hi])


def lower_ascii(text: String) -> String:
    """Lowercase ASCII letters; every other byte passes
    through. Used for combination ids."""
    comptime lowers = "abcdefghijklmnopqrstuvwxyz"
    var bytes = text.as_bytes()
    var out = String("")
    for i in range(len(bytes)):
        var b = Int(bytes[i])
        if b >= 65 and b <= 90:
            out += String(lowers[byte=b - 65 : b - 64])
        else:
            out += String(text[byte=i : i + 1])
    return out


def join_strings(parts: List[String], sep: String) -> String:
    var out = String("")
    for i in range(len(parts)):
        if i > 0:
            out += sep
        out += parts[i]
    return out


def parse_decimal_opt(text: String) -> Optional[Float64]:
    """Parse a decimal number (optional sign, digits,
    one optional fraction point, one optional exponent:
    the drift and distance metrics the battery records
    arrive in scientific notation, e.g. 5.96e-07).
    Anything else is None: the ledger's metrics are
    machine-written, so a value that does not parse is
    a malformed record, never a guess."""
    var t = trim(text)
    if t.byte_length() == 0:
        return Optional[Float64](None)
    var bytes = t.as_bytes()
    var i = 0
    var neg = False
    if bytes[0] == 45:  # '-'
        neg = True
        i = 1
    elif bytes[0] == 43:  # '+'
        i = 1
    # Cycle-1 fix L98: the value is built by integer
    # accumulation into a UInt64 mantissa, not by
    # per-digit Float64 addition - the float path
    # rounded long metrics (a 20-digit drift read back
    # as a nearby value instead of refusing). More
    # than 19 significant digits cannot be represented
    # honestly and parse as None (a malformed record).
    var mantissa: UInt64 = 0
    var sig_digits = 0
    var frac_digits = 0
    var seen_digit = False
    var seen_dot = False
    var seen_nonzero = False
    while i < len(bytes):
        var b = bytes[i]
        if b == 46:  # '.'
            if seen_dot:
                return Optional[Float64](None)
            seen_dot = True
        elif b >= 48 and b <= 57:
            seen_digit = True
            var d = UInt64(Int(b) - 48)
            if d != 0 or seen_nonzero:
                seen_nonzero = True
                sig_digits += 1
                if sig_digits > 19:
                    return Optional[Float64](None)
                mantissa = mantissa * 10 + d
            if seen_dot:
                frac_digits += 1
        else:
            return Optional[Float64](None)
        i += 1
    if not seen_digit:
        return Optional[Float64](None)
    var value = Float64(mantissa)
    for _ in range(frac_digits):
        value /= 10.0
    if neg:
        value = -value
    return Optional[Float64](value)


def _parse_exponent_tail(t: String, start: Int) -> Optional[Int]:
    """The integer after an 'e'/'E' at position start-1:
    optional sign, then at least one digit, then the
    end of the string. None on anything else."""
    var bytes = t.as_bytes()
    var i = start
    var neg = False
    if i < len(bytes) and (bytes[i] == 45 or bytes[i] == 43):
        neg = bytes[i] == 45
        i += 1
    var value = 0
    var digits = 0
    while i < len(bytes):
        var b = bytes[i]
        if b < 48 or b > 57:
            return Optional[Int](None)
        value = value * 10 + (Int(b) - 48)
        digits += 1
        i += 1
    if digits == 0:
        return Optional[Int](None)
    if value > 308:
        return Optional[Int](None)
    return Optional[Int](-value if neg else value)


def parse_number_opt(text: String) -> Optional[Float64]:
    """parse_decimal_opt plus an optional exponent tail
    (e/E). The ranking and flag code reads every metric
    through here, so a drift written 2e-6 and a speed
    written 468.86 both parse exactly once, in one
    place."""
    var t = trim(text)
    var bytes = t.as_bytes()
    var epos = -1
    for i in range(len(bytes)):
        if bytes[i] == 101 or bytes[i] == 69:  # e or E
            epos = i
            break
    if epos < 0:
        return parse_decimal_opt(t)
    var mantissa = parse_decimal_opt(String(t[byte=0:epos]))
    if not mantissa:
        return Optional[Float64](None)
    var exponent = _parse_exponent_tail(t, epos + 1)
    if not exponent:
        return Optional[Float64](None)
    var value = mantissa.value()
    var e = exponent.value()
    while e > 0:
        value *= 10.0
        e -= 1
    while e < 0:
        value /= 10.0
        e += 1
    return Optional[Float64](value)


def refusal_name(error_text: String) -> String:
    """The named refusal at the head of an engine error.

    Engine refusals are named: "dispatch_loser: ...",
    "settings_unknown_key: ...", "path_route_unbuilt:
    ...", "dispatch_table_bad_entry: ...". The config
    family shares one head token, "mojo_engine_config:",
    followed by the knob name, so for that family the
    name is the head plus the knob: "mojo_engine_config
    MOJO_ENGINE_TUNED_DISPATCH". Anything else returns
    the text up to the first ':' or the whole first
    line, so an unnamed error is recorded verbatim,
    never dressed up as a name it does not carry."""
    var first_line = error_text
    var nl = find_sub(error_text, "\n")
    if nl >= 0:
        first_line = String(error_text[byte=0:nl])
    var t = trim(first_line)
    var colon = find_sub(t, ":")
    if colon < 0:
        return t
    var head = trim(String(t[byte=0:colon]))
    if head == "mojo_engine_config":
        var rest = trim(String(t[byte=colon + 1 : t.byte_length()]))
        var space = find_sub(rest, " ")
        if space > 0:
            return head + " " + String(rest[byte=0:space])
        return head + " " + rest
    return head


def read_file_opt(path: String) -> Optional[String]:
    """A whole file as text, or None when it cannot be
    read. Absence is a fact the caller names (a missing
    paths.mojo is the paths ABSENT record), so this
    never raises."""
    try:
        var text: String
        with open(path, "r") as f:
            text = f.read()
        return Optional[String](text)
    except:
        return Optional[String](None)


def write_file(path: String, text: String) raises:
    """Write a whole file, replacing any previous
    content."""
    with open(path, "w") as f:
        f.write(text)


def append_file(path: String, text: String) raises:
    """Append to a file, creating it when absent. The
    ledger's append-only discipline rides on this."""
    with open(path, "a") as f:
        f.write(text)


def env_is_set(name: String) -> Bool:
    """True when the process environment supplies a
    non-empty value for name (the EnvView seam's own
    rule: unset or empty reads as absent)."""
    return getenv(name) != ""
