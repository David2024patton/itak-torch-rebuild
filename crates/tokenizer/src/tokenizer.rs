//! The tokenizer itself: construction from [`TokenizerData`], byte-level
//! BPE encoding, and byte-faithful decoding.

use std::collections::HashMap;

use crate::byte_level::{byte_token_name, parse_byte_token};
use crate::data::{TokenType, TokenizerData, TokenizerFamily};
use crate::diag::dbglog;
use crate::error::Error;
use crate::pretokenize::pretokenize;
use crate::spm;
use crate::Result;

/// A tokenizer over a fixed vocabulary, in one of the two families
/// ([`TokenizerFamily`]) the file's `tokenizer.ggml.model` selects.
///
/// Construct with [`Tokenizer::new`]; construction validates the data
/// and fails loudly on anything malformed rather than letting a bad
/// vocabulary produce silent garbage later.
#[derive(Debug)]
pub struct Tokenizer {
    family: TokenizerFamily,
    tokens: Vec<String>,
    token_types: Vec<TokenType>,
    /// Whether token types were supplied at all. When they were not,
    /// byte tokens can only be recognized by their `<0xXX>` shape.
    types_supplied: bool,
    vocab: HashMap<String, u32>,
    /// Interned symbol texts: every token text, merge part, and
    /// merged combination gets one small integer id, so the BPE
    /// merge loop works on integers and never allocates per pair
    /// (critic cycle 2, G110).
    symbol_texts: Vec<String>,
    /// Merge ranks keyed by interned symbol-id pairs.
    merge_ranks: HashMap<(u32, u32), u32>,
    /// The interned id of each merge pair's combined symbol.
    merge_combined: HashMap<(u32, u32), u32>,
    /// Interned symbol id of each byte's byte-mapped char, so a
    /// piece's initial symbols are one table lookup per byte.
    byte_symbol: [u32; 256],
    /// Per-token scores, parallel to `tokens` (zero-filled when the
    /// file recorded none). Only the SentencePiece family reads them.
    scores: Vec<f32>,
    /// The resolved `add_space_prefix`: the file's override when it
    /// recorded one, otherwise the family default (true for
    /// SentencePiece). Only the SentencePiece family reads it.
    add_space_prefix: bool,
    /// Special token (text, id) pairs, longest text first so the
    /// longest match wins at any position.
    specials: Vec<(String, u32)>,
    bos: Option<u32>,
    eos: Option<u32>,
    unk: Option<u32>,
    pad: Option<u32>,
}

impl Tokenizer {
    /// Builds a tokenizer from parsed GGUF tokenizer metadata.
    ///
    /// The family is selected by `data.model`: `None` or `"gpt2"`
    /// gives byte-level BPE, `"llama"` gives SentencePiece BPE, and
    /// anything else is refused with
    /// [`Error::UnsupportedTokenizerModel`] rather than silently
    /// tokenized by the wrong family's rules.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyVocab`], [`Error::DuplicateToken`],
    /// [`Error::TokenTypeLengthMismatch`], [`Error::InvalidMerge`],
    /// [`Error::SpecialTokenOutOfRange`],
    /// [`Error::UnsupportedTokenizerModel`],
    /// [`Error::UnsupportedPreTokenizer`],
    /// [`Error::ScoresLengthMismatch`], or
    /// [`Error::NonFiniteScore`] when the data is malformed.
    pub fn new(data: TokenizerData) -> Result<Tokenizer> {
        let family = match data.model.as_deref() {
            None | Some("gpt2") => TokenizerFamily::ByteLevelBpe,
            Some("llama") => TokenizerFamily::SentencePiece,
            Some(other) => {
                dbglog!("refusing unsupported tokenizer model {other:?}");
                return Err(Error::UnsupportedTokenizerModel(other.to_string()));
            }
        };
        // The byte-level family's pretokenizer is the one pattern
        // pretokenize.rs implements (llama4). A file naming any
        // other pattern must refuse by name here rather than be
        // silently split by the wrong rules; an absent name and an
        // explicit "llama4" are the same tokenizer.
        if family == TokenizerFamily::ByteLevelBpe {
            match data.pre.as_deref() {
                None | Some("llama4") => {}
                Some(other) => {
                    dbglog!("refusing unsupported tokenizer pre {other:?}");
                    return Err(Error::UnsupportedPreTokenizer(other.to_string()));
                }
            }
        }
        if data.tokens.is_empty() {
            dbglog!("refusing empty vocabulary");
            return Err(Error::EmptyVocab);
        }
        let scores_ignored = family == TokenizerFamily::ByteLevelBpe;
        let scores: Vec<f32> = match &data.scores {
            Some(scores) => {
                if family == TokenizerFamily::SentencePiece {
                    if scores.len() != data.tokens.len() {
                        dbglog!(
                            "refusing scores length {} != tokens length {}",
                            scores.len(),
                            data.tokens.len()
                        );
                        return Err(Error::ScoresLengthMismatch {
                            scores: scores.len(),
                            tokens: data.tokens.len(),
                        });
                    }
                    if let Some(index) = scores.iter().position(|s| !s.is_finite()) {
                        dbglog!("refusing non-finite score at index {index}");
                        return Err(Error::NonFiniteScore { index });
                    }
                    scores.clone()
                } else if scores.len() == data.tokens.len() {
                    // The byte-level family never reads scores; a
                    // length-correct array is kept as recorded.
                    scores.clone()
                } else {
                    // Length normalization only for the byte-level
                    // family: a mismatched array it would never read
                    // is normalized to the zero-filled form.
                    vec![0.0; data.tokens.len()]
                }
            }
            // llama.cpp's vocab load: no scores array means every
            // token scores 0.0.
            None => vec![0.0; data.tokens.len()],
        };
        if !data.token_types.is_empty() && data.token_types.len() != data.tokens.len() {
            dbglog!(
                "refusing token_types length {} != tokens length {}",
                data.token_types.len(),
                data.tokens.len()
            );
            return Err(Error::TokenTypeLengthMismatch {
                tokens: data.tokens.len(),
                types: data.token_types.len(),
            });
        }
        let types_supplied = !data.token_types.is_empty();
        let token_types: Vec<TokenType> = if types_supplied {
            data.token_types
        } else {
            vec![TokenType::Undefined; data.tokens.len()]
        };

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(data.tokens.len());
        for (id, token) in data.tokens.iter().enumerate() {
            if vocab.insert(token.clone(), id as u32).is_some() {
                dbglog!("refusing duplicate token {token:?}");
                return Err(Error::DuplicateToken(token.clone()));
            }
        }

        // Merge ranks drive only the byte-level family. The
        // SentencePiece family merges by token score and llama.cpp
        // does not read the merges array for it at all, so the array
        // is neither parsed nor validated there.
        //
        // Symbols are interned to integer ids (token texts first,
        // then merge parts and their combinations), and the merge
        // tables are keyed by id pairs: the merge loop in
        // encode_piece then does no per-pair allocation at all.
        let mut symbol_texts: Vec<String> = Vec::new();
        let mut symbol_ids: HashMap<String, u32> = HashMap::new();
        let intern = |text: &str,
                          texts: &mut Vec<String>,
                          ids: &mut HashMap<String, u32>|
         -> u32 {
            if let Some(&id) = ids.get(text) {
                return id;
            }
            let id = texts.len() as u32;
            texts.push(text.to_string());
            ids.insert(text.to_string(), id);
            id
        };
        for token in &data.tokens {
            intern(token, &mut symbol_texts, &mut symbol_ids);
        }
        let mut byte_symbol = [0u32; 256];
        for (byte, slot) in byte_symbol.iter_mut().enumerate() {
            let name = crate::byte_level::byte_to_char(byte as u8).to_string();
            *slot = intern(&name, &mut symbol_texts, &mut symbol_ids);
        }
        let mut merge_ranks: HashMap<(u32, u32), u32> = HashMap::new();
        let mut merge_combined: HashMap<(u32, u32), u32> = HashMap::new();
        if family == TokenizerFamily::ByteLevelBpe {
            merge_ranks.reserve(data.merges.len());
            for (index, merge) in data.merges.iter().enumerate() {
                let parsed = merge.split_once(' ').and_then(|(a, b)| {
                    if a.is_empty() || b.is_empty() || b.contains(' ') {
                        None
                    } else {
                        Some((a.to_string(), b.to_string()))
                    }
                });
                let Some((a, b)) = parsed else {
                    dbglog!("refusing merge entry {index}: {merge:?}");
                    return Err(Error::InvalidMerge {
                        index,
                        value: merge.clone(),
                    });
                };
                // A merge whose combined symbol is absent from the
                // vocabulary contradicts the vocabulary: at encode
                // time the merged symbol could only collapse to unk
                // or refuse, so refuse it here, naming the merge.
                let combined_text = format!("{a}{b}");
                if !vocab.contains_key(&combined_text) {
                    dbglog!("refusing merge entry {index}: {merge:?} (combined symbol absent from vocabulary)");
                    return Err(Error::InvalidMerge {
                        index,
                        value: merge.clone(),
                    });
                }
                let left = intern(&a, &mut symbol_texts, &mut symbol_ids);
                let right = intern(&b, &mut symbol_texts, &mut symbol_ids);
                let combined = intern(&combined_text, &mut symbol_texts, &mut symbol_ids);
                if merge_ranks.contains_key(&(left, right)) {
                    dbglog!("refusing duplicate merge entry {index}: {merge:?}");
                    return Err(Error::InvalidMerge {
                        index,
                        value: merge.clone(),
                    });
                }
                merge_ranks.insert((left, right), index as u32);
                merge_combined.insert((left, right), combined);
            }
        }

        let vocab_size = data.tokens.len();
        let check_role = |role: &'static str, id: Option<u32>| -> Result<()> {
            if let Some(id) = id {
                if id as usize >= vocab_size {
                    dbglog!("refusing {role} token id {id} outside vocabulary of size {vocab_size}");
                    return Err(Error::SpecialTokenOutOfRange {
                        role,
                        id,
                        vocab_size,
                    });
                }
            }
            Ok(())
        };
        check_role("bos", data.bos_token_id)?;
        check_role("eos", data.eos_token_id)?;
        check_role("unk", data.unknown_token_id)?;
        check_role("padding", data.padding_token_id)?;

        let mut specials: Vec<(String, u32)> = data
            .tokens
            .iter()
            .enumerate()
            .filter(|(id, text)| token_types[*id].is_special() && !text.is_empty())
            .map(|(id, text)| (text.clone(), id as u32))
            .collect();
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        dbglog!(
            "loaded family={family:?} vocab={} merges={} specials={} scores_ignored={scores_ignored}",
            vocab_size,
            data.merges.len(),
            specials.len()
        );
        Ok(Tokenizer {
            family,
            tokens: data.tokens,
            token_types,
            types_supplied,
            vocab,
            symbol_texts,
            merge_ranks,
            merge_combined,
            byte_symbol,
            scores,
            add_space_prefix: data
                .add_space_prefix
                .unwrap_or(family == TokenizerFamily::SentencePiece),
            specials,
            bos: data.bos_token_id,
            eos: data.eos_token_id,
            unk: data.unknown_token_id,
            pad: data.padding_token_id,
        })
    }

    /// The tokenizer family this instance tokenizes with, as selected
    /// from `tokenizer.ggml.model` at construction.
    pub fn family(&self) -> TokenizerFamily {
        self.family
    }

    /// The number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The text of a token, verbatim as stored (byte-mapped).
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The id of a token by its stored text, if it exists.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.vocab.get(text).copied()
    }

    /// The beginning-of-sequence token id, by role.
    pub fn bos_id(&self) -> Option<u32> {
        self.bos
    }

    /// The end-of-sequence token id, by role.
    pub fn eos_id(&self) -> Option<u32> {
        self.eos
    }

    /// The unknown token id, by role.
    pub fn unk_id(&self) -> Option<u32> {
        self.unk
    }

    /// The padding token id, by role.
    pub fn pad_id(&self) -> Option<u32> {
        self.pad
    }

    /// Encodes text to token ids.
    ///
    /// Special (control / user-defined) tokens present in the text are
    /// matched literally, longest first, and emitted as their own ids;
    /// the text between them goes through pre-tokenization and BPE.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnencodableSymbol`] when a symbol has no token,
    /// no byte-token fallback, and no unknown token is configured.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_special(rest) {
                Some((byte_pos, id, byte_len)) => {
                    let segment = &rest[..byte_pos];
                    if !segment.is_empty() {
                        self.encode_plain(segment, &mut out)?;
                    }
                    out.push(id);
                    rest = &rest[byte_pos + byte_len..];
                }
                None => {
                    self.encode_plain(rest, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Finds the earliest special token occurrence in `text`, breaking
    /// ties toward the longest match. Returns (byte position, id, byte
    /// length).
    fn find_special(&self, text: &str) -> Option<(usize, u32, usize)> {
        let mut best: Option<(usize, u32, usize)> = None;
        for (special, id) in &self.specials {
            if let Some(pos) = text.find(special.as_str()) {
                let better = match best {
                    None => true,
                    Some((bp, _, bl)) => pos < bp || (pos == bp && special.len() > bl),
                };
                if better {
                    best = Some((pos, *id, special.len()));
                }
            }
        }
        best
    }

    /// Encodes text known to contain no special tokens, by family.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        match self.family {
            TokenizerFamily::ByteLevelBpe => {
                for piece in pretokenize(text) {
                    self.encode_piece(piece, out)?;
                }
                Ok(())
            }
            TokenizerFamily::SentencePiece => {
                // llama.cpp prefixes a fragment when the previous
                // fragment was special (`is_prev_special`, initially
                // true), and in this segmentation a plain segment
                // only ever occurs at the start or right after a
                // special token, so the prefix decision reduces to
                // the resolved add_space_prefix: the file's override
                // when it recorded one, the family default (true)
                // otherwise. A vocab that disables the prefix is
                // honored, not silently ignored.
                let ids = spm::encode_segment(
                    &self.vocab,
                    &self.scores,
                    text,
                    self.add_space_prefix,
                )?;
                out.extend_from_slice(&ids);
                Ok(())
            }
        }
    }

    /// Byte-maps one pre-tokenizer piece and runs BPE over it.
    ///
    /// Symbols are interned integer ids end to end (G110): the
    /// initial symbols are one table lookup per byte, pair ranks are
    /// looked up by id pair with no allocation, and merges rewrite
    /// the id vector in place. The merge semantics are unchanged
    /// from the string-keyed loop this replaced: each pass finds the
    /// lowest-rank adjacent pair and merges every occurrence of it.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut symbols: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_symbol[b as usize])
            .collect();

        while symbols.len() > 1 {
            // Find the adjacent pair with the lowest merge rank.
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i], symbols[i + 1]);
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, first)) = best else { break };
            let pair = (symbols[first], symbols[first + 1]);
            let combined = self.merge_combined[&pair];
            // Merge every occurrence of that pair in this pass.
            let mut merged: Vec<u32> = Vec::with_capacity(symbols.len() - 1);
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && (symbols[i], symbols[i + 1]) == pair {
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(symbols[i]);
                    i += 1;
                }
            }
            symbols = merged;
        }

        for symbol in &symbols {
            out.push(self.symbol_id(&self.symbol_texts[*symbol as usize])?);
        }
        Ok(())
    }

    /// Resolves one BPE symbol to a token id: vocabulary first, then
    /// the `<0xXX>` byte-token fallback for single characters, then the
    /// unknown token, then a named error.
    fn symbol_id(&self, symbol: &str) -> Result<u32> {
        if let Some(&id) = self.vocab.get(symbol) {
            return Ok(id);
        }
        let mut chars = symbol.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            if let Some(byte) = crate::byte_level::char_to_byte(ch) {
                if let Some(&id) = self.vocab.get(&byte_token_name(byte)) {
                    dbglog!("byte fallback for symbol {symbol:?} -> byte {byte:#04x}");
                    return Ok(id);
                }
            }
        }
        if let Some(unk) = self.unk {
            dbglog!("unk fallback for symbol {symbol:?}");
            return Ok(unk);
        }
        dbglog!("refusing unencodable symbol {symbol:?}");
        Err(Error::UnencodableSymbol(symbol.to_string()))
    }

    /// Decodes token ids into the raw byte stream they represent.
    ///
    /// Byte-level family: byte-mapped token text runs through the
    /// inverse byte map (so `Ġ` becomes a real space byte), `<0xXX>`
    /// byte tokens contribute their single byte, and control /
    /// user-defined tokens contribute their literal text.
    /// SentencePiece family: token text is unescaped (`▁` becomes a
    /// space byte) instead, with the same byte-token and literal
    /// rules. A multibyte UTF-8 character split across several
    /// tokens reassembles in this stream either way.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTokenId`] for an id outside the
    /// vocabulary, or [`Error::MalformedByteToken`] when a token typed
    /// as a byte token does not have the `<0xXX>` shape.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            self.append_token_bytes(id, &mut out)?;
        }
        Ok(out)
    }

    fn append_token_bytes(&self, id: u32, out: &mut Vec<u8>) -> Result<()> {
        let text = self
            .tokens
            .get(id as usize)
            .ok_or(Error::InvalidTokenId(id))?;
        let ty = self.token_types[id as usize];
        if self.family == TokenizerFamily::SentencePiece {
            return self.append_token_bytes_spm(text, ty, out);
        }
        match ty {
            TokenType::Byte => {
                let byte = parse_byte_token(text)
                    .ok_or_else(|| Error::MalformedByteToken(text.clone()))?;
                out.push(byte);
            }
            TokenType::Control | TokenType::UserDefined => {
                out.extend_from_slice(text.as_bytes());
            }
            _ => {
                // With no type array, a <0xXX>-shaped token can only be
                // a byte token; the byte-mapped alphabet can never
                // produce that literal shape as ordinary text.
                if !self.types_supplied {
                    if let Some(byte) = parse_byte_token(text) {
                        out.push(byte);
                        return Ok(());
                    }
                }
                for ch in text.chars() {
                    match crate::byte_level::char_to_byte(ch) {
                        Some(byte) => out.push(byte),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// SentencePiece decode, the `LLAMA_VOCAB_TYPE_SPM` case of
    /// llama.cpp's `token_to_piece`: byte tokens contribute their
    /// byte, control / user-defined / unknown tokens render
    /// literally, normal tokens are unescaped (`▁` becomes a space),
    /// and tokens typed unused or undefined contribute nothing. With
    /// no type array, llama.cpp treats every token as normal, so a
    /// `<0xXX>`-shaped token is the only byte signal available; that
    /// is the one case handled by shape here.
    fn append_token_bytes_spm(&self, text: &str, ty: TokenType, out: &mut Vec<u8>) -> Result<()> {
        match ty {
            TokenType::Byte => {
                let byte = parse_byte_token(text)
                    .ok_or_else(|| Error::MalformedByteToken(text.to_string()))?;
                out.push(byte);
            }
            TokenType::Control | TokenType::UserDefined | TokenType::Unknown => {
                out.extend_from_slice(text.as_bytes());
            }
            TokenType::Normal => {
                out.extend_from_slice(spm::unescape_whitespace(text).as_bytes());
            }
            TokenType::Unused => {}
            TokenType::Undefined => {
                if !self.types_supplied {
                    if let Some(byte) = parse_byte_token(text) {
                        out.push(byte);
                        return Ok(());
                    }
                    out.extend_from_slice(spm::unescape_whitespace(text).as_bytes());
                }
            }
        }
        Ok(())
    }

    /// Decodes token ids to a string, requiring the full byte stream
    /// to be valid UTF-8.
    ///
    /// # Errors
    ///
    /// Everything [`Tokenizer::decode_bytes`] can return, plus
    /// [`Error::InvalidUtf8`] when the byte stream is not valid UTF-8
    /// (for example when a caller decodes a partial stream that ends
    /// mid-character; use [`Tokenizer::decode_lossy`] or buffer the
    /// bytes in that case).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let bytes = self.decode_bytes(ids)?;
        String::from_utf8(bytes).map_err(|e| Error::InvalidUtf8 {
            valid_up_to: e.utf8_error().valid_up_to(),
        })
    }

    /// Decodes token ids to a string, replacing invalid UTF-8
    /// sequences with the replacement character.
    ///
    /// # Errors
    ///
    /// Everything [`Tokenizer::decode_bytes`] can return.
    pub fn decode_lossy(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }
}
