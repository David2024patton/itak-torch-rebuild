# microkernels/textutil.mojo - text, number and file
# helpers for the microkernel harness. No engine
# knowledge lives here; every other microkernels module
# builds on these primitives. (The tuner keeps its own
# copy of the same primitives; each tool stays
# self-contained, the repo's tools convention.)

from std.os import getenv


def find_sub(text: String, needle: String, start: Int = 0) -> Int:
    """Index of needle in text at or after start, or -1.
    Byte-wise search; the harness's texts are ASCII by
    construction (names, numbers, baseline lines)."""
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


def split_lines(text: String) -> List[String]:
    """Split on newline; a trailing newline does not
    produce an empty final line."""
    var lines = List[String]()
    var start = 0
    var tb = text.as_bytes()
    var i = 0
    while i < len(tb):
        if tb[i] == 10:
            lines.append(String(text[byte=start:i]))
            start = i + 1
        i += 1
    if start < len(tb):
        lines.append(String(text[byte=start : len(tb)]))
    return lines^


def trim(text: String) -> String:
    """Strip leading and trailing spaces and tabs."""
    var tb = text.as_bytes()
    var lo = 0
    var hi = len(tb)
    while lo < hi and (tb[lo] == 32 or tb[lo] == 9):
        lo += 1
    while hi > lo and (tb[hi - 1] == 32 or tb[hi - 1] == 9):
        hi -= 1
    return String(text[byte=lo:hi])


def split_fields(line: String) -> List[String]:
    """Split a line on runs of spaces/tabs (the baseline
    file's field separator)."""
    var fields = List[String]()
    var tb = line.as_bytes()
    var i = 0
    while i < len(tb):
        while i < len(tb) and (tb[i] == 32 or tb[i] == 9):
            i += 1
        if i >= len(tb):
            break
        var start = i
        while i < len(tb) and tb[i] != 32 and tb[i] != 9:
            i += 1
        fields.append(String(line[byte=start:i]))
    return fields^


def parse_number_opt(text: String) -> Optional[Float64]:
    """Parse a plain decimal number, or None when the
    text is not one. Accepts an optional sign, digits,
    one dot, and an optional exponent; refuses anything
    else (no hex, no inf/nan spellings)."""
    var tb = text.as_bytes()
    if len(tb) == 0:
        return Optional[Float64](None)
    var i = 0
    if tb[0] == 43 or tb[0] == 45:
        i = 1
    var digits = 0
    var dots = 0
    while i < len(tb):
        var b = tb[i]
        if b >= 48 and b <= 57:
            digits += 1
        elif b == 46:
            dots += 1
            if dots > 1:
                return Optional[Float64](None)
        else:
            break
        i += 1
    if digits == 0:
        return Optional[Float64](None)
    if i < len(tb) and (tb[i] == 101 or tb[i] == 69):
        i += 1
        if i < len(tb) and (tb[i] == 43 or tb[i] == 45):
            i += 1
        var exp_digits = 0
        while i < len(tb) and tb[i] >= 48 and tb[i] <= 57:
            exp_digits += 1
            i += 1
        if exp_digits == 0:
            return Optional[Float64](None)
    if i != len(tb):
        return Optional[Float64](None)
    try:
        return Optional[Float64](Float64(text))
    except:
        return Optional[Float64](None)


def fmt_rate(value: Float64) -> String:
    """Format a rate with three decimals (rates are the
    harness's one floating output; three decimals is
    the filed precision)."""
    var negative = value < 0.0
    var v = value
    if negative:
        v = -v
    var scaled = Int(v * 1000.0 + 0.5)
    var whole = scaled // 1000
    var frac = scaled % 1000
    var frac_text = String(frac)
    while frac_text.byte_length() < 3:
        frac_text = "0" + frac_text
    var out = String(whole) + "." + frac_text
    if negative:
        out = "-" + out
    return out


def read_file_opt(path: String) -> Optional[String]:
    """Read a whole file, or None when it cannot be
    read. Callers turn None into a named refusal."""
    try:
        var f = open(path, "r")
        var text = f.read()
        f.close()
        return Optional[String](text)
    except:
        return Optional[String](None)


def write_file(path: String, text: String) raises:
    """Write a whole file, replacing any prior content."""
    var f = open(path, "w")
    f.write(text)
    f.close()


def env_present(name: String) -> Bool:
    """True when the process environment carries a
    non-empty value for name (the seam's own rule,
    exposed for the run scripts' pre-flight checks)."""
    return getenv(name) != ""
