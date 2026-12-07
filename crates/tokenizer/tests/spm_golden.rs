//! SentencePiece conformance against the TinyLlama golden fixture.
//!
//! The fixture (`golden/fixtures/tinyllama-1.1b-chat-v1.0.Q4_K_M.golden.jsonl`)
//! was produced by llama.cpp itself (`llama-tokenize --ids` for the
//! prompt ids, a greedy `llama-server` run for the completions), so
//! its `prompt_token_ids` are the reference tokenizer's ground truth for the 15 golden prompts on this vocabulary's token strings; this test feeds the crate a zeroed scores section, so it proves leftmost-first merging only. This test rebuilds
//! the tokenizer from the model's own extracted arrays
//! (`conformance/tinyllama.tokdata`, produced by the gguf crate's
//! `tokenizer_extract` example from the real GGUF on the server) and
//! requires:
//!
//! - `[bos] + encode(prompt)` equals the fixture prompt ids exactly,
//!   for all 15 prompts (the BOS is the runner's job, mirroring
//!   llama.cpp's `add_bos`; see `arch-llama/examples/golden_run.rs`);
//! - `decode` of the prompt ids after the BOS reproduces the prompt
//!   with exactly one leading space (the space prefix the encoder
//!   adds, unescaped back);
//! - `decode` of the fixture completion ids reproduces the fixture
//!   completion text (with the terminal stop token excluded when a
//!   record ended on EOS, the golden runner's rule).

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use tokenizer::{TokenType, Tokenizer, TokenizerData, TokenizerFamily};

const TOKDATA: &str = "conformance/tinyllama.tokdata";
const FIXTURE: &str = "../../golden/fixtures/tinyllama-1.1b-chat-v1.0.Q4_K_M.golden.jsonl";

/// The framed reader for the `.tokdata` format (see the gguf crate's
/// `tokenizer_extract` example for the format definition). A compact
/// copy of the conformance harness's reader: the two consumers stay
/// independent on purpose.
struct Frame {
    inner: BufReader<fs::File>,
}

impl Frame {
    fn open(path: &Path) -> Frame {
        Frame {
            inner: BufReader::new(fs::File::open(path).expect("tokdata opens")),
        }
    }

    fn line(&mut self) -> String {
        let mut s = String::new();
        self.inner.read_line(&mut s).expect("tokdata line");
        s.trim_end_matches(['\n', '\r']).to_string()
    }

    fn field(&mut self, key: &str) -> String {
        let line = self.line();
        line.strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(' '))
            .map(str::to_string)
            .unwrap_or_else(|| panic!("expected '{key} ...' line, found {line:?}"))
    }

    fn framed_string(&mut self) -> String {
        let len: usize = self.line().parse().expect("frame length");
        let mut buf = vec![0u8; len];
        self.inner.read_exact(&mut buf).expect("frame bytes");
        let mut nl = [0u8; 1];
        self.inner.read_exact(&mut nl).expect("frame newline");
        assert_eq!(nl[0], b'\n');
        String::from_utf8(buf).expect("frame is UTF-8")
    }
}

fn load_tokdata(path: &Path) -> TokenizerData {
    let mut frame = Frame::open(path);
    let header = frame.line();
    let version = match header.as_str() {
        "ITAK-TOKDATA-1" => 1,
        "ITAK-TOKDATA-2" => 2,
        "ITAK-TOKDATA-3" => 3,
        other => panic!("expected an ITAK-TOKDATA header, found {other:?}"),
    };
    let model = frame.field("model");
    let pre = frame.field("pre");
    let add_space_prefix = if version == 3 {
        match frame.field("space_prefix").as_str() {
            "-" => None,
            "1" => Some(true),
            "0" => Some(false),
            other => panic!("unknown space_prefix value {other:?} in tokdata"),
        }
    } else {
        None
    };
    let parse_id = |v: String| {
        if v == "-" {
            None
        } else {
            Some(v.parse::<u32>().expect("special id"))
        }
    };
    let bos = parse_id(frame.field("bos"));
    let eos = parse_id(frame.field("eos"));
    let unk = parse_id(frame.field("unk"));
    let pad = parse_id(frame.field("pad"));
    let n_tokens: usize = frame.field("tokens").parse().expect("token count");
    let mut tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        tokens.push(frame.framed_string());
    }
    let n_types: usize = frame.field("token_types").parse().expect("type count");
    let mut token_types = Vec::with_capacity(n_types);
    for _ in 0..n_types {
        let raw: i32 = frame.line().parse().expect("token type");
        token_types.push(TokenType::from_gguf(raw));
    }
    let n_merges: usize = frame.field("merges").parse().expect("merge count");
    let mut merges = Vec::with_capacity(n_merges);
    for _ in 0..n_merges {
        merges.push(frame.framed_string());
    }
    let (n_scores, scores) = if version == 1 {
        (0, Vec::new())
    } else {
        let n_scores: usize = frame.field("scores").parse().expect("score count");
        let mut scores = Vec::with_capacity(n_scores);
        for _ in 0..n_scores {
            scores.push(frame.line().parse::<f32>().expect("score value"));
        }
        (n_scores, scores)
    };
    assert_scores_load_bearing(&scores);
    TokenizerData {
        model: if model == "-" { None } else { Some(model) },
        tokens,
        token_types,
        merges,
        scores: if n_scores == 0 { None } else { Some(scores) },
        bos_token_id: bos,
        eos_token_id: eos,
        unknown_token_id: unk,
        padding_token_id: pad,
        add_space_prefix,
        pre: if pre == "-" { None } else { Some(pre) },
    }
}

fn load_tinyllama() -> (Tokenizer, Option<u32>) {
    let data = load_tokdata(Path::new(TOKDATA));
    let bos = data.bos_token_id;
    let tok = Tokenizer::new(data).expect("tinyllama tokenizer builds");
    (tok, bos)
}

/// One golden fixture record, the fields this test checks.
struct Record {
    id: String,
    prompt: String,
    prompt_token_ids: Vec<u32>,
    completion_token_ids: Vec<u32>,
    completion_text: String,
    ended_with_eos: bool,
}

/// Extracts a `"key": "value"` JSON string field. The record layout
/// puts `"prompt"` before `"prompt_token_ids"`, and the quoted key
/// cannot match inside the longer key, so a plain search is exact
/// for this shape (the same approach as the golden runner).
fn json_string(line: &str, key: &str) -> String {
    let pat = format!("\"{key}\"");
    let at = line
        .find(&pat)
        .unwrap_or_else(|| panic!("no {key} in {line:.60}"))
        + pat.len();
    let rest = line[at..]
        .trim_start()
        .strip_prefix(':')
        .unwrap()
        .trim_start();
    parse_json_string(rest)
}

fn parse_json_string(s: &str) -> String {
    let mut chars = s.chars();
    assert_eq!(chars.next(), Some('"'));
    let mut out = String::new();
    loop {
        match chars.next().expect("string terminates") {
            '"' => return out,
            '\\' => match chars.next().expect("escape") {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'u' => {
                    let hex4 = |chars: &mut std::str::Chars| -> u32 {
                        let mut v = 0u32;
                        for _ in 0..4 {
                            v = v * 16 + chars.next().unwrap().to_digit(16).unwrap();
                        }
                        v
                    };
                    let hi = hex4(&mut chars);
                    if (0xd800..0xdc00).contains(&hi) {
                        assert_eq!(chars.next(), Some('\\'));
                        assert_eq!(chars.next(), Some('u'));
                        let lo = hex4(&mut chars);
                        let c = 0x1_0000 + ((hi - 0xd800) << 10) + (lo - 0xdc00);
                        out.push(char::from_u32(c).unwrap_or('\u{fffd}'));
                    } else {
                        out.push(char::from_u32(hi).unwrap_or('\u{fffd}'));
                    }
                }
                other => panic!("bad escape \\{other}"),
            },
            c => out.push(c),
        }
    }
}

fn json_ids(line: &str, key: &str) -> Vec<u32> {
    let pat = format!("\"{key}\"");
    let at = line.find(&pat).unwrap_or_else(|| panic!("no {key}")) + pat.len();
    let rest = line[at..]
        .trim_start()
        .strip_prefix(':')
        .unwrap()
        .trim_start();
    let rest = rest.strip_prefix('[').unwrap();
    let end = rest.find(']').unwrap();
    rest[..end]
        .split(',')
        .filter(|w| !w.trim().is_empty())
        .map(|w| w.trim().parse::<u32>().expect("token id"))
        .collect()
}

/// Loads the golden fixture records. The `ended_with_eos` flag is
/// detected by a raw substring search over the whole line, so
/// fixture texts are trusted not to contain the ended_with_eos
/// marker themselves.
fn load_records() -> Vec<Record> {
    let text = fs::read_to_string(FIXTURE).expect("fixture reads");
    let mut records = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.contains("\"meta\"") {
            continue;
        }
        records.push(Record {
            id: json_string(line, "id"),
            prompt: json_string(line, "prompt"),
            prompt_token_ids: json_ids(line, "prompt_token_ids"),
            completion_token_ids: json_ids(line, "completion_token_ids"),
            completion_text: json_string(line, "completion_text"),
            ended_with_eos: line.contains("\"ended_with_eos\": true"),
        });
    }
    records
}

/// The load-bearing guard for the golden fixture's scores section
/// (critic cycle 2, G004): a zero-filled or mostly-zero scores array
/// cannot exercise score-ordered SPM merging, so the golden proof
/// must fail by name instead of passing on leftmost-first merging.
///
/// It is called from `load_tinyllama`, so the golden tests fail by name on a degenerate scores section.
fn assert_scores_load_bearing(scores: &[f32]) {
    assert!(
        scores.iter().any(|&s| s != 0.0),
        "tinyllama scores are all zero: the golden fixture cannot exercise score-ordered SPM merging"
    );
    assert!(
        scores.iter().filter(|&&s| s != 0.0).count() > scores.len() / 2,
        "tinyllama scores are mostly zero: the golden fixture barely exercises score-ordered SPM merging"
    );
}

#[test]
fn scores_guard_rejects_degenerate_arrays_and_accepts_real_ones() {
    // The guard fails on the all-zero shape the committed fixture
    // carries today (verified by parsing the file: 32,000 values,
    // exactly 1 distinct value, all 0.0).
    let zeros = vec![0.0f32; 64];
    assert!(
        std::panic::catch_unwind(|| assert_scores_load_bearing(&zeros)).is_err(),
        "the guard must reject an all-zero scores array"
    );
    let mostly_zero: Vec<f32> = (0..64).map(|i| if i < 8 { -1.0 } else { 0.0 }).collect();
    assert!(
        std::panic::catch_unwind(|| assert_scores_load_bearing(&mostly_zero)).is_err(),
        "the guard must reject a mostly-zero scores array"
    );
    let real: Vec<f32> = (0..64).map(|i| -0.01 * i as f32 - 0.5).collect();
    assert_scores_load_bearing(&real);
}

#[test]
fn score_permutation_changes_spm_tokenization() {
    // The mutation test, over a synthetic in-test fixture (the
    // golden-fixture version waits on the same gate call as the
    // guard above): with genuine scores, "bc" (2.0) outranks "ab"
    // (1.0) and merges first; reversing the scores vector must
    // change at least one encoding, or the scores are not
    // load-bearing in the merge path.
    let tokens: Vec<String> = ["<unk>", "▁", "a", "b", "c", "ab", "bc"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let scores: Vec<f32> = vec![0.0, -1.0, -1.0, -1.0, -1.0, 1.0, 2.0];
    let build = |scores: Vec<f32>| {
        Tokenizer::new(TokenizerData {
            model: Some("llama".to_string()),
            tokens: tokens.clone(),
            scores: Some(scores),
            ..Default::default()
        })
        .expect("synthetic spm tokenizer builds")
    };
    let forward = build(scores.clone());
    // Permute the scores: swap the "ab" and "bc" entries, so "ab"
    // now outranks "bc". (A full-vector reversal was tried first
    // and does not discriminate here: it leaves "bc" with the
    // higher of the two pair scores.)
    let mut permuted_scores = scores;
    permuted_scores.swap(5, 6);
    let permuted = build(permuted_scores);
    assert_eq!(forward.encode("abc").unwrap(), vec![1, 2, 6]); // ▁, a, bc
    assert_eq!(permuted.encode("abc").unwrap(), vec![1, 5, 4]); // ▁, ab, c
    assert_ne!(
        forward.encode("abc").unwrap(),
        permuted.encode("abc").unwrap(),
        "permuting the scores must change the tokenization"
    );
}

#[test]
fn tinyllama_prompt_ids_match_the_golden_fixture() {
    let (tok, bos) = load_tinyllama();
    assert_eq!(tok.family(), TokenizerFamily::SentencePiece);
    let bos = bos.expect("tinyllama records a bos");
    let records = load_records();
    assert_eq!(records.len(), 15, "the golden set has 15 prompts");
    for record in &records {
        let mut ids = vec![bos];
        ids.extend(tok.encode(&record.prompt).expect("encode"));
        assert_eq!(
            ids, record.prompt_token_ids,
            "prompt {} tokenization diverges",
            record.id
        );
    }
}

/// The completion ids to decode for a record: when a record
/// ended on EOS, the terminal id is excluded (the golden runner's
/// rule), but only after asserting by name that the record really
/// does end on the tokenizer's EOS id.
fn completion_ids_for_decode(record: &Record, eos: Option<u32>) -> &[u32] {
    let ids: &[u32] = if record.ended_with_eos {
        assert_eq!(
            record.completion_token_ids.last().copied(),
            eos,
            "record {} claims EOS but does not end on it",
            record.id
        );
        &record.completion_token_ids[..record.completion_token_ids.len() - 1]
    } else {
        &record.completion_token_ids[..]
    };
    ids
}

#[test]
#[should_panic(expected = "claims EOS but does not end on it")]
fn completion_ids_for_decode_refuses_a_record_claiming_eos_without_ending_on_it() {
    let record = Record {
        id: "synthetic".to_string(),
        prompt: String::new(),
        prompt_token_ids: Vec::new(),
        completion_token_ids: vec![42],
        completion_text: String::new(),
        ended_with_eos: true,
    };
    let _ = completion_ids_for_decode(&record, Some(2));
}

#[test]
fn tinyllama_decode_reproduces_fixture_text() {
    let (tok, _bos) = load_tinyllama();
    for record in load_records() {
        // Prompt: the encoder's added space prefix comes back as one
        // leading space, the documented family behavior.
        let prompt_text = tok
            .decode(&record.prompt_token_ids[1..])
            .expect("prompt decode");
        assert_eq!(prompt_text, format!(" {}", record.prompt), "{}", record.id);
        // Completion: the terminal stop token carries no text in the
        // golden records, so it is excluded when a record ended on
        // EOS (the golden runner's rule), after the helper asserts
        // the record really ends on the tokenizer's EOS id.
        let ids = completion_ids_for_decode(&record, tok.eos_id());
        let text = tok.decode(ids).expect("completion decode");
        assert_eq!(text, record.completion_text, "{}", record.id);
    }
}

#[test]
fn tokdata_v3_space_prefix_zero_round_trips() {
    // A synthetic v3 tokdata with `space_prefix 0`: the loader must
    // pass it through as add_space_prefix Some(false), so encoding
    // "ab" lands on the bare "ab" piece (8), not the word-initial
    // "▁ab" piece (7) the default prefix would produce.
    let tokens: Vec<&str> = vec![
        "<unk>", "<s>", "</s>", "▁", "a", "b", "▁a", "▁ab", "ab", "<0xC3>", "<0xA9>",
    ];
    // GGUF raw types: Unknown 2, Control 3, Normal 1, Byte 6.
    let types: Vec<i32> = vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 6, 6];
    let scores: Vec<f32> = vec![0.0, 0.0, 0.0, -4.0, -1.0, -2.0, -0.5, -0.1, -3.0, 0.0, 0.0];
    let mut text = String::new();
    text.push_str("ITAK-TOKDATA-3\n");
    text.push_str("model llama\n");
    text.push_str("pre -\n");
    text.push_str("space_prefix 0\n");
    text.push_str("bos 1\n");
    text.push_str("eos 2\n");
    text.push_str("unk 0\n");
    text.push_str("pad -\n");
    text.push_str(&format!("tokens {}\n", tokens.len()));
    for token in &tokens {
        text.push_str(&format!("{}\n{}\n", token.len(), token));
    }
    text.push_str(&format!("token_types {}\n", types.len()));
    for ty in &types {
        text.push_str(&format!("{ty}\n"));
    }
    text.push_str("merges 0\n");
    text.push_str(&format!("scores {}\n", scores.len()));
    for score in &scores {
        text.push_str(&format!("{score}\n"));
    }
    let path = std::env::temp_dir().join("itak-tokdata-v3-space-prefix.tokdata");
    fs::write(&path, text).expect("synthetic v3 tokdata writes");
    let data = load_tokdata(&path);
    let _ = fs::remove_file(&path);
    assert_eq!(data.add_space_prefix, Some(false));
    let tok = Tokenizer::new(data).expect("v3 spm tokenizer builds");
    assert_eq!(tok.encode("ab").unwrap(), vec![8]);
}
