//! Named error types for the tokenizer. Nothing in this crate panics on
//! malformed input; every refusal is one of these variants.

use std::fmt;

/// Errors returned by tokenizer construction, encoding, and decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The vocabulary passed to [`crate::Tokenizer::new`] was empty.
    EmptyVocab,
    /// The same token string appeared twice in the vocabulary.
    DuplicateToken(String),
    /// `token_types` was non-empty but its length differed from `tokens`.
    TokenTypeLengthMismatch {
        /// Length of the `tokens` vector.
        tokens: usize,
        /// Length of the `token_types` vector.
        types: usize,
    },
    /// A merge entry was not exactly two non-empty token strings
    /// separated by a single space.
    InvalidMerge {
        /// Index of the offending entry in the merges vector.
        index: usize,
        /// The offending entry, verbatim.
        value: String,
    },
    /// A special token id (bos/eos/unk/padding) pointed outside the
    /// vocabulary.
    SpecialTokenOutOfRange {
        /// Which role was being validated: "bos", "eos", "unk", "padding".
        role: &'static str,
        /// The offending id.
        id: u32,
        /// The vocabulary size it was checked against.
        vocab_size: usize,
    },
    /// A symbol produced by BPE had no vocabulary entry, no byte-token
    /// fallback, and no unknown token was configured.
    UnencodableSymbol(String),
    /// `decode` was given a token id outside the vocabulary.
    InvalidTokenId(u32),
    /// A token marked as a byte token did not have the `<0xXX>` shape.
    MalformedByteToken(String),
    /// The decoded byte stream was not valid UTF-8.
    InvalidUtf8 {
        /// Byte offset of the first invalid sequence, as reported by
        /// [`std::str::Utf8Error::valid_up_to`].
        valid_up_to: usize,
    },
    /// `tokenizer.ggml.model` named a family this crate does not
    /// implement (it implements `"gpt2"` byte-level BPE and `"llama"`
    /// SentencePiece BPE). Refused loudly instead of silently applying
    /// the wrong family's rules.
    UnsupportedTokenizerModel(String),
    /// `tokenizer.ggml.pre` named a pretokenizer pattern this crate
    /// does not implement (the byte-level family implements exactly
    /// one pattern, `\"llama4\"`). Refused loudly instead of silently
    /// splitting text by the wrong pattern.
    UnsupportedPreTokenizer(String),
    /// `scores` was supplied but its length differed from `tokens`.
    ScoresLengthMismatch {
        /// Length of the `scores` vector.
        scores: usize,
        /// Length of the `tokens` vector.
        tokens: usize,
    },
    /// A `scores` entry was NaN or infinite: SentencePiece merging
    /// is ordered by score, so a non-finite score has no defined
    /// merge order and is refused at construction. This refusal is
    /// SentencePiece-only; the byte-level family ignores scores.
    NonFiniteScore {
        /// Index (token id) of the offending score.
        index: usize,
    },
    /// SentencePiece re-segmentation needed the byte token for a byte
    /// the vocabulary does not carry (llama.cpp's `byte_to_token`
    /// throws in the same situation; there is no fallback token).
    MissingByteToken(u8),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyVocab => write!(f, "tokenizer vocabulary is empty"),
            Error::DuplicateToken(t) => write!(f, "duplicate token in vocabulary: {t:?}"),
            Error::TokenTypeLengthMismatch { tokens, types } => write!(
                f,
                "token_types length {types} does not match tokens length {tokens}"
            ),
            Error::InvalidMerge { index, value } => write!(
                f,
                "merge entry {index} is not two token strings separated by one space: {value:?}"
            ),
            Error::SpecialTokenOutOfRange {
                role,
                id,
                vocab_size,
            } => write!(
                f,
                "{role} token id {id} is outside the vocabulary of size {vocab_size}"
            ),
            Error::UnencodableSymbol(s) => {
                write!(f, "symbol has no token, byte fallback, or unk: {s:?}")
            }
            Error::InvalidTokenId(id) => write!(f, "token id {id} is outside the vocabulary"),
            Error::MalformedByteToken(s) => {
                write!(f, "byte token is not in <0xXX> form: {s:?}")
            }
            Error::InvalidUtf8 { valid_up_to } => {
                write!(
                    f,
                    "decoded bytes are not valid UTF-8 (valid up to byte {valid_up_to})"
                )
            }
            Error::UnsupportedTokenizerModel(model) => {
                write!(f, "unsupported tokenizer.ggml.model family: {model:?}")
            }
            Error::UnsupportedPreTokenizer(pre) => {
                write!(f, "unsupported tokenizer.ggml.pre pretokenizer: {pre:?}")
            }
            Error::ScoresLengthMismatch { scores, tokens } => write!(
                f,
                "scores length {scores} does not match tokens length {tokens}"
            ),
            Error::NonFiniteScore { index } => {
                write!(f, "scores[{index}] is NaN or infinite")
            }
            Error::MissingByteToken(byte) => {
                write!(f, "vocabulary has no byte token for byte {byte:#04x}")
            }
        }
    }
}

impl std::error::Error for Error {}
