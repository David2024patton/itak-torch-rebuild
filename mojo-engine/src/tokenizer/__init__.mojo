# tokenizer package: byte-level BPE and SentencePiece BPE,
# selected by the model's own GGUF metadata, mirroring the Rust
# reference in crates/tokenizer/ (see tokenizer.mojo for the
# semantics contract; the conformance results live in
# crates/tokenizer/CONFORMANCE.md).
# Modules: byte_level (the GPT-2 byte alphabet + UTF-8 codec),
# pretokenize (the GPT-4o / llama4 scanner), spm (SentencePiece),
# tokenizer (construction, encode, decode), gguf_vocab (the
# permanent GGUF loader route; see its header).
