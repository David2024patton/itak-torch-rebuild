# pretokenize.mojo - the pre-tokenizer: a hand-written scanner
# implementing the llama4 / GPT-4o split pattern, a direct port
# of crates/tokenizer/src/pretokenize.rs (see that file and
# crates/tokenizer/src/lib.rs for the pattern text). BPE runs per
# piece, never across piece boundaries. The split is lossless:
# concatenating the pieces reproduces the input exactly.
#
# The pattern, as the Rust crate documents it:
#
#   [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'s|'t|'re|'ve|'m|'ll|'d)?
#   | [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'s|'t|'re|'ve|'m|'ll|'d)?
#   | \\p{N}{1,3}
#   |  ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*
#   | \\s*[\\r\\n]+
#   | \\s+(?!\S)
#   | \\s+
#
# The two word alternatives span the same maximal letter run, so
# the scanner implements them as one letter run plus the optional
# contraction suffix. There is no standalone contraction
# alternative: a contraction that does not follow a word (the 've
# in you'd've, the 's in 90's) is picked up by the prefix-char
# word branch instead.
#
# Deviations, mirroring the Rust crate's stated ones and adding
# this port's own:
# - Rust approximates \\p{L} by char::is_alphabetic and \\p{N} by
#   char::is_numeric, and \\s by char::is_whitespace (the exact
#   Unicode White_Space property, reproduced exactly below).
# - Mojo has no Unicode property tables, so is_alphabetic /
#   is_numeric below are curated codepoint range tables covering
#   the major scripts (Latin incl. extensions, Greek, Cyrillic,
#   Armenian, Hebrew, Arabic, Indic, Thai, CJK, kana, Hangul,
#   Ethiopic, Georgian, and the other blocks listed in the
#   ranges). Combining marks U+0300..=U+036F count as letters,
#   matching the pattern's \\p{M} inside word runs. Digits are
#   classified before letters, so a digit block inside a broad
#   script range still classifies as a number. Rare scripts and
#   newer Unicode additions can classify as symbols where Rust
#   says letter (or the reverse at block edges); splitting is
#   always lossless either way. The 16-prompt Glimmer parity set
#   (Latin, accented Latin, CJK, kana, digits, emoji, symbols)
#   sits entirely inside the covered ranges.

from tokenizer.byte_level import codepoints_of

from tokenizer.unicode_tables import is_letter_cp, is_numeric_cp, is_symbol_cp, is_whitespace_cp


def is_letter(cps: List[Int], idx: Int) -> Bool:
    return is_letter_cp(cps[idx])


def is_number(cps: List[Int], idx: Int) -> Bool:
    return is_numeric_cp(cps[idx])


def _ascii_lower(cp: Int) -> Int:
    if 0x41 <= cp and cp <= 0x5A:
        return cp + 32
    return cp


def contraction_len(cps: List[Int], i: Int) -> Int:
    """If a contraction starts at `i` (cps[i] is `'`), returns
    its length in codepoints including the apostrophe, else 0.
    Suffixes, longest first: re, ve, ll, then s, t, m, d; ASCII
    case-insensitive (port of the Rust helper)."""
    var c1 = -1
    var c2 = -1
    if i + 1 < len(cps):
        c1 = _ascii_lower(cps[i + 1])
    if i + 2 < len(cps):
        c2 = _ascii_lower(cps[i + 2])
    # 'r' 'e' / 'v' 'e' / 'l' 'l'
    if (
        (c1 == 0x72 and c2 == 0x65)
        or (c1 == 0x76 and c2 == 0x65)
        or (c1 == 0x6C and c2 == 0x6C)
    ):
        return 3
    if c1 == 0x73 or c1 == 0x74 or c1 == 0x6D or c1 == 0x64:  # s t m d
        return 2
    return 0


def letter_run(cps: List[Int], start: Int) -> Int:
    """Consumes a run of letters starting at `start`; returns
    the end index."""
    var i = start
    while i < len(cps) and is_letter_cp(cps[i]):
        i += 1
    return i


def word_end(cps: List[Int], end: Int) -> Int:
    """The end of a word piece whose letters end at `end`:
    absorbs one trailing contraction when one starts there."""
    if end < len(cps) and cps[end] == 0x27:  # '\''
        var clen = contraction_len(cps, end)
        if clen > 0:
            return end + clen
    return end


def symbol_run(cps: List[Int], start: Int) -> Int:
    """Consumes a symbol run starting at `start`, plus any
    \\r/\\n run that immediately follows it (the pattern's
    [\\r\\n]* tail); returns the end index."""
    var i = start
    while i < len(cps) and is_symbol_cp(cps[i]):
        i += 1
    while i < len(cps) and (cps[i] == 0x0D or cps[i] == 0x0A):
        i += 1
    return i


def scan_whitespace(cps: List[Int], i: Int) -> Int:
    """The whitespace branches: \\s*[\\r\\n]+, then \\s+(?!\\S),
    then \\s+. Port of the Rust helper."""
    var n = len(cps)
    var run_end = i
    while run_end < n and is_whitespace_cp(cps[run_end]):
        run_end += 1
    # Run contains a newline: take the run up to the end of its
    # last newline; spaces after that newline are rescanned.
    var last_newline = -1
    for k in range(i, run_end):
        if cps[k] == 0x0D or cps[k] == 0x0A:
            last_newline = k
    if last_newline >= 0:
        return last_newline + 1
    # Run reaches the end of the text: \\s+(?!\S) matches all.
    if run_end == n:
        return run_end
    # Run of 2+ before non-whitespace: \\s+(?!\S) backtracks by
    # one, leaving the final space to prefix the next piece.
    if run_end - i >= 2:
        return run_end - 1
    # A single whitespace char before non-whitespace prefixes a
    # letter or symbol piece; before a digit it stands alone.
    var next_cp = cps[run_end]
    if is_letter_cp(next_cp):
        return word_end(cps, letter_run(cps, run_end))
    if is_symbol_cp(next_cp):
        return symbol_run(cps, run_end)
    return run_end


def scan_piece(cps: List[Int], i: Int) -> Int:
    """Scans one piece starting at codepoint index `i` and
    returns the index just past its end. Mirrors the alternation
    order of the pattern. There is deliberately no standalone
    contraction branch: see word_end."""
    var n = len(cps)
    var c = cps[i]
    # 1. Letter branch, bare.
    if is_letter_cp(c):
        return word_end(cps, letter_run(cps, i))
    # 2. Letter branch with one prefix char. Covers " word",
    #    "-word", and a contraction left over after a word piece.
    if (
        not is_numeric_cp(c)
        and c != 0x0D
        and c != 0x0A
        and i + 1 < n
        and is_letter_cp(cps[i + 1])
    ):
        return word_end(cps, letter_run(cps, i + 1))
    # 3. Number branch: \\p{N}{1,3}.
    if is_numeric_cp(c):
        var j = i
        while j < n and j - i < 3 and is_numeric_cp(cps[j]):
            j += 1
        return j
    # 4. Whitespace branches.
    if is_whitespace_cp(c):
        return scan_whitespace(cps, i)
    # 5. Symbol branch.
    return symbol_run(cps, i)


def pretokenize(cps: List[Int]) -> List[List[Int]]:
    """Splits codepoints into the pieces BPE will encode
    independently. Lossless: the pieces concatenate to the
    input."""
    var pieces = List[List[Int]]()
    var i = 0
    while i < len(cps):
        var end = scan_piece(cps, i)
        var piece = List[Int]()
        for k in range(i, end):
            piece.append(cps[k])
        pieces.append(piece^)
        i = end
    return pieces^


def pretokenize_text(text: String) -> List[String]:
    """String convenience wrapper over pretokenize, matching
    the Rust signature pretokenize(&str) -> Vec<&str> in
    content."""
    from tokenizer.byte_level import string_from_codepoints

    var cps = codepoints_of(text)
    var pieces = pretokenize(cps)
    var out = List[String]()
    for piece in pieces:
        out.append(string_from_codepoints(piece, 0, len(piece)))
    return out^
