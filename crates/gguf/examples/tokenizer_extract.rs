//! Extract a GGUF file's embedded tokenizer data to a `.tokdata` file.
//!
//! The tokenizer crate deliberately does not depend on this crate, so
//! conformance work needs the vocabulary in a neutral interchange
//! format. This tool produces it: it opens a GGUF file (which
//! memory-maps the file, so run it where the file is reachable; the
//! map costs no anonymous RAM proportional to its size), reads
//! `tokenizer.ggml.*` through [`GgufFile::tokenizer`] plus the unknown
//! token id from raw metadata, and writes the arrays out framed.
//!
//! Usage: `cargo run --release --example tokenizer_extract -- <model.gguf> <out.tokdata>`
//!
//! # The `.tokdata` format (version 3)
//!
//! Line-oriented ASCII framing; string payloads are length-prefixed raw
//! UTF-8 bytes so any token text survives verbatim:
//!
//! ```text
//! ITAK-TOKDATA-3
//! model <tokenizer.ggml.model, or ->
//! pre <tokenizer.ggml.pre, or ->
//! space_prefix <tokenizer.ggml.add_space_prefix as 1 or 0, or ->
//! bos <id, or ->
//! eos <id, or ->
//! unk <id, or ->
//! pad <id, or ->
//! tokens <count>
//! <byte length>\n<raw bytes>\n   (repeated count times)
//! token_types <count, 0 when the file records none>
//! <one signed decimal per line>  (repeated count times)
//! merges <count>
//! <byte length>\n<raw bytes>\n   (repeated count times)
//! scores <count, 0 when the file records none>
//! <one decimal float per line>  (repeated count times)
//! ```
//!
//! Version 1 (written by the first cut of this tool) is identical
//! except for the header line and the missing scores section;
//! version 2 adds the scores section, and version 3 adds the
//! `space_prefix` line after `pre`; readers accept all three.
//! Scores ride along because SentencePiece
//! family tokenizers merge by per-token score, and the scores live
//! in `tokenizer.ggml.scores`, a separate array from the merges.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use gguf::GgufFile;

fn opt_id(id: Option<u32>) -> String {
    id.map_or_else(|| "-".to_string(), |v| v.to_string())
}

fn write_framed(out: &mut impl Write, s: &str) -> std::io::Result<()> {
    writeln!(out, "{}", s.len())?;
    out.write_all(s.as_bytes())?;
    writeln!(out)
}

fn run(model_path: &str, out_path: &str) -> Result<(), String> {
    let file = GgufFile::open(Path::new(model_path)).map_err(|e| e.to_string())?;
    let info = file.tokenizer().map_err(|e| e.to_string())?;
    let md = file.metadata();
    let model = md
        .opt_string("tokenizer.ggml.model")
        .map_err(|e| e.to_string())?;
    let pre = md
        .opt_string("tokenizer.ggml.pre")
        .map_err(|e| e.to_string())?;
    let unk = md
        .opt_u32("tokenizer.ggml.unknown_token_id")
        .map_err(|e| e.to_string())?;
    let add_space_prefix = md
        .opt_bool("tokenizer.ggml.add_space_prefix")
        .map_err(|e| e.to_string())?;

    let mut out = BufWriter::new(File::create(out_path).map_err(|e| e.to_string())?);
    let write = |out: &mut BufWriter<File>| -> std::io::Result<()> {
        writeln!(out, "ITAK-TOKDATA-3")?;
        writeln!(out, "model {}", model.unwrap_or("-"))?;
        writeln!(out, "pre {}", pre.unwrap_or("-"))?;
        writeln!(
            out,
            "space_prefix {}",
            match add_space_prefix {
                Some(true) => "1",
                Some(false) => "0",
                None => "-",
            }
        )?;
        writeln!(out, "bos {}", opt_id(info.bos_token_id))?;
        writeln!(out, "eos {}", opt_id(info.eos_token_id))?;
        writeln!(out, "unk {}", opt_id(unk))?;
        writeln!(out, "pad {}", opt_id(info.padding_token_id))?;
        writeln!(out, "tokens {}", info.tokens.len())?;
        for token in &info.tokens {
            write_framed(out, token)?;
        }
        match &info.token_types {
            Some(types) => {
                writeln!(out, "token_types {}", types.len())?;
                for ty in types {
                    writeln!(out, "{ty}")?;
                }
            }
            None => writeln!(out, "token_types 0")?,
        }
        let merges: &[String] = info.merges.as_deref().unwrap_or(&[]);
        writeln!(out, "merges {}", merges.len())?;
        for merge in merges {
            write_framed(out, merge)?;
        }
        let scores: &[f32] = info.scores.as_deref().unwrap_or(&[]);
        writeln!(out, "scores {}", scores.len())?;
        for score in scores {
            // f32 Display is the shortest decimal that parses back to
            // the identical value, so the scores survive verbatim.
            writeln!(out, "{score}")?;
        }
        Ok(())
    };
    write(&mut out).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;

    println!(
        "extracted {} tokens, {} merges, {} scores -> {out_path}",
        info.tokens.len(),
        info.merges.as_deref().unwrap_or(&[]).len(),
        info.scores.as_deref().unwrap_or(&[]).len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(out)) = (args.next(), args.next()) else {
        eprintln!("usage: tokenizer_extract <model.gguf> <out.tokdata>");
        return ExitCode::from(2);
    };
    match run(&model, &out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
