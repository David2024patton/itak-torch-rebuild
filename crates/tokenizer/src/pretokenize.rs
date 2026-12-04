//! The pre-tokenizer: a hand-written scanner implementing the
//! llama4 / GPT-4o split pattern documented in the crate root. BPE runs
//! per piece, never across piece boundaries.
//!
//! The split is lossless: concatenating the returned pieces reproduces
//! the input exactly. No piece is ever dropped, including trailing
//! whitespace.

/// Splits `text` into the pieces BPE will encode independently.
///
/// Pieces borrow from `text`. The pattern and its deviations are
/// documented in the crate-level documentation.
pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = i;
        i = scan_piece(&chars, i);
        let end_byte = if i < n { chars[i].0 } else { text.len() };
        pieces.push(&text[chars[start].0..end_byte]);
    }
    pieces
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// A character the symbol branch consumes: not whitespace, not a
/// letter, not a number.
fn is_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// If a contraction starts at `i` (chars[i] is `'`), returns its length
/// in chars including the apostrophe. Suffixes, longest first:
/// `re`, `ve`, `ll`, then `s`, `t`, `m`, `d`; ASCII case-insensitive.
fn contraction_len(chars: &[(usize, char)], i: usize) -> Option<usize> {
    let rest: String = chars
        .iter()
        .skip(i + 1)
        .take(2)
        .map(|&(_, c)| c.to_ascii_lowercase())
        .collect();
    for suffix in ["re", "ve", "ll"] {
        if rest == suffix {
            return Some(3);
        }
    }
    for suffix in ["s", "t", "m", "d"] {
        if rest.starts_with(suffix) {
            return Some(2);
        }
    }
    None
}

/// The pattern's upper letter class: `\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}`,
/// approximated with the crate's stated `\p{L}` deviation
/// (`char::is_alphabetic`): uppercase letters, plus alphabetic
/// characters that are not lowercase (the Lm/Lo/M members).
fn is_upper_class(c: char) -> bool {
    c.is_uppercase() || (c.is_alphabetic() && !c.is_lowercase())
}

/// The pattern's lower letter class: `\p{Ll}\p{Lm}\p{Lo}\p{M}` —
/// lowercase letters, plus the same shared Lm/Lo/M members.
fn is_lower_class(c: char) -> bool {
    c.is_lowercase() || (c.is_alphabetic() && !c.is_uppercase())
}

/// Consumes a word piece's letter run starting at `i`; returns the
/// end index. The pattern's two word alternatives are
/// `[upper]*[lower]+` and `[upper]+[lower]*`, tried in that order,
/// so a run splits where a lowercase stretch gives way to an
/// uppercase-led stretch: `camelCase` is `camel` + `Case`, while
/// `Hello`, `HELLO`, and `ABCdef` are each one piece. The first
/// alternative is tried with the same backtracking a regex engine
/// applies: the upper-class prefix shrinks until a lower-class
/// char can start the `[lower]+` part.
fn letter_run(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    // First alternative: [upper]*[lower]+.
    let mut upper_end = i;
    while upper_end < n && is_upper_class(chars[upper_end].1) {
        upper_end += 1;
    }
    let mut s = upper_end;
    loop {
        if s < n && is_lower_class(chars[s].1) {
            let mut end = s;
            while end < n && is_lower_class(chars[end].1) {
                end += 1;
            }
            return end;
        }
        if s == i {
            break;
        }
        s -= 1;
    }
    // Second alternative: [upper]+[lower]*.
    let mut end = upper_end;
    if end > i {
        while end < n && is_lower_class(chars[end].1) {
            end += 1;
        }
        return end;
    }
    // Neither alternative matched (unreachable for a letter start:
    // every letter is in at least one class). Consume the one char
    // so the scanner always makes progress.
    i + 1
}

/// The end of a word piece whose letters end at `end`: absorbs one
/// trailing contraction when one starts there. In the GPT-4o pattern
/// the contraction is an optional suffix of the word alternatives
/// (`(?:'s|'t|'re|'ve|'m|'ll|'d)?`), never a standalone alternative,
/// so `don't` is one piece; a second contraction in a row
/// (`you'd've`) is left for the next piece, where the prefix-char
/// letter branch picks it up as `'ve`.
fn word_end(chars: &[(usize, char)], end: usize) -> usize {
    if end < chars.len() && chars[end].1 == '\'' {
        if let Some(len) = contraction_len(chars, end) {
            return end + len;
        }
    }
    end
}

/// Consumes a symbol run starting at `i`, plus any `[\r\n/]` run
/// that immediately follows it (the pattern's `[\r\n/]*` tail);
/// returns the end index.
fn symbol_run(chars: &[(usize, char)], mut i: usize) -> usize {
    while i < chars.len() && is_symbol(chars[i].1) {
        i += 1;
    }
    while i < chars.len() && matches!(chars[i].1, '\r' | '\n' | '/') {
        i += 1;
    }
    i
}

/// Scans one piece starting at char index `i` and returns the index
/// just past its end. Mirrors the alternation order of the pattern:
/// letter branch (bare, then with a one-char prefix), number, symbol
/// (via the whitespace branch's single-space case), newline and
/// whitespace branches. There is deliberately no standalone
/// contraction branch: see [`word_end`].
fn scan_piece(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    let c = chars[i].1;

    // 1. Letter branch, bare: \p{L}+ with an optional contraction
    //    suffix.
    if is_letter(c) {
        return word_end(chars, letter_run(chars, i));
    }

    // 2. Letter branch with one prefix char ([^\r\n\p{L}\p{N}]? before
    //    letters). Covers " word", "-word", and a contraction left
    //    over after a word piece ("'ve" in "you'd've"). Newlines are
    //    excluded from the prefix class by the pattern.
    if !is_number(c) && !matches!(c, '\r' | '\n') && i + 1 < n && is_letter(chars[i + 1].1) {
        return word_end(chars, letter_run(chars, i + 1));
    }

    // 3. Number branch: \p{N}{1,3}.
    if is_number(c) {
        let mut j = i;
        while j < n && j - i < 3 && is_number(chars[j].1) {
            j += 1;
        }
        return j;
    }

    // 4. Whitespace branches.
    if c.is_whitespace() {
        return scan_whitespace(chars, i);
    }

    // 5. Symbol branch: [^\s\p{L}\p{N}]+ with an optional newline tail.
    symbol_run(chars, i)
}

/// The whitespace branches: `\s*[\r\n]+`, then `\s+(?!\S)`, then `\s+`.
fn scan_whitespace(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    // Maximal whitespace run starting at i: [i, run_end).
    let mut run_end = i;
    while run_end < n && chars[run_end].1.is_whitespace() {
        run_end += 1;
    }

    // Run contains a newline: \s*[\r\n]+ takes the run up to the end
    // of its last newline; spaces after that newline are rescanned.
    let last_newline = (i..run_end)
        .rev()
        .find(|&k| matches!(chars[k].1, '\r' | '\n'));
    if let Some(k) = last_newline {
        return k + 1;
    }

    // Run reaches the end of the text: \s+(?!\S) matches all of it.
    if run_end == n {
        return run_end;
    }

    // Run of 2+ spaces before non-whitespace: \s+(?!\S) backtracks by
    // one, leaving the final space to prefix the next piece.
    if run_end - i >= 2 {
        return run_end - 1;
    }

    // A single whitespace char before non-whitespace. Before a
    // letter, any such char prefixes the word piece (the word
    // alternatives' prefix class admits any non-\r\n char). Before
    // a symbol, only a literal space prefixes (the symbol
    // alternative's leading ` ?`); any other whitespace stands
    // alone. Before a digit it also stands alone (the number
    // branch has no prefix).
    let next = chars[run_end].1;
    if is_letter(next) {
        return word_end(chars, letter_run(chars, run_end));
    }
    if is_symbol(next) && chars[i].1 == ' ' {
        return symbol_run(chars, run_end);
    }
    run_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_are_lossless() {
        let samples = [
            "",
            "Hello world",
            "  leading and trailing  ",
            "don't stop believin'",
            "you'd've thought we'd have learned",
            "'tis the season, the 90's are back",
            "abc1234567def",
            "line one\nline two\r\n\r\nend",
            "tabs\tand\ttabs",
            "a  b   c    d",
            "price: $3.50 (cheap!)",
            "123 4567 89",
            "café 中 text",
            "word- word -word",
            " \n \n ",
        ];
        for s in samples {
            assert_eq!(pretokenize(s).concat(), s, "split of {s:?} is not lossless");
        }
    }

    #[test]
    fn basic_splits_match_the_pattern() {
        assert_eq!(pretokenize("Hello world"), vec!["Hello", " world"]);
        assert_eq!(pretokenize("I don't know"), vec!["I", " don't", " know"]);
        assert_eq!(pretokenize("abc1234567"), vec!["abc", "123", "456", "7"]);
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize("hello "), vec!["hello", " "]);
        assert_eq!(pretokenize("one\ntwo"), vec!["one", "\n", "two"]);
        assert_eq!(pretokenize("123"), vec!["123"]);
        assert_eq!(pretokenize(" 123"), vec![" ", "123"]);
    }

    #[test]
    fn symbol_branch_matches_the_pattern_edges() {
        // The symbol alternative's only whitespace prefix is a
        // literal space: a tab before a symbol stands alone.
        assert_eq!(pretokenize("\t!"), vec!["\t", "!"]);
        assert_eq!(pretokenize(" !"), vec![" !"]);
        // The symbol tail class is [\r\n/]: a slash after a newline
        // stays in the same piece.
        assert_eq!(pretokenize("!\n/"), vec!["!\n/"]);
        // camelCase splits at the case boundary via the letter runs.
        assert_eq!(pretokenize("camelCase"), vec!["camel", "Case"]);
    }

    #[test]
    fn contractions_are_word_suffixes_not_pieces() {
        // The GPT-4o pattern attaches one optional contraction to the
        // word piece. A second contraction in a row splits, via the
        // prefix-char letter branch. A contraction-shaped fragment
        // after digits goes through the same prefix branch, and an
        // apostrophe that starts no contraction is a symbol.
        assert_eq!(pretokenize("you'd've"), vec!["you'd", "'ve"]);
        assert_eq!(
            pretokenize("'tis the season"),
            vec!["'tis", " the", " season"]
        );
        assert_eq!(
            pretokenize("the 90's vibe"),
            vec!["the", " ", "90", "'s", " vibe"]
        );
        assert_eq!(pretokenize("dogs' bones"), vec!["dogs", "'", " bones"]);
        assert_eq!(pretokenize("DON'T"), vec!["DON'T"]);
    }
}
