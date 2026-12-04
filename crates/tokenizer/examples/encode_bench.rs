//! Byte-level BPE encode timing bench (critic cycle 2, G110).
//!
//! Times `Tokenizer::encode` on two corpora:
//!
//! - one 10,000-char single pre-tokenizer piece (the quadratic
//!   worst case for the old string-keyed merge loop: long words,
//!   URLs, base64 blobs);
//! - a ~100 KB mixed prose prompt (many short pieces).
//!
//! Usage: `cargo run --release -p tokenizer --example encode_bench`

use std::time::Instant;

use tokenizer::{Tokenizer, TokenizerData};

fn bench_tokenizer() -> Tokenizer {
    // Every byte-mapped single char is a token, so any ASCII text
    // encodes; the merges below give the a-j alphabet a merge ladder.
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|b| tokenizer::byte_to_char(b).to_string())
        .collect();
    for t in ["ab", "cd", "ef", "gh", "ij", "abcd", "efgh", "abcdefgh", "abcdefghij"] {
        tokens.push(t.to_string());
    }
    // Word tokens for the prose corpus: the letters above cover
    // single chars; prose pieces simply stay unmerged past singles
    // where no merge applies, which still exercises the full scan.
    let merges: Vec<String> = [
        "a b", "c d", "e f", "g h", "i j", "ab cd", "ef gh", "abcd efgh", "abcdefgh ij",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    Tokenizer::new(TokenizerData {
        tokens,
        merges,
        ..Default::default()
    })
    .expect("bench tokenizer builds")
}

fn time_encode(tok: &Tokenizer, text: &str, reps: usize) -> (f64, usize) {
    // Warm up, then take the best of `reps` runs (least noise).
    let ids = tok.encode(text).expect("encode");
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let start = Instant::now();
        let out = tok.encode(text).expect("encode");
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(out.len(), ids.len());
        best = best.min(elapsed);
    }
    (best, ids.len())
}

fn main() {
    let tok = bench_tokenizer();

    let long_piece = "abcdefghij".repeat(1_000); // 10,000 chars, one piece
    let (ms, n) = time_encode(&tok, &long_piece, 5);
    println!("single 10k-char piece: {ms:.2} ms ({n} tokens)");

    let prose = "The quick brown fox jumps over the lazy dog. ".repeat(2_300); // ~103 KB
    let (ms, n) = time_encode(&tok, &prose, 5);
    println!("mixed prose {} bytes: {ms:.2} ms ({n} tokens)", prose.len());
}
