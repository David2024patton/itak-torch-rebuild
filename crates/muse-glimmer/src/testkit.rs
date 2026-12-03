//! Shared fixtures for this crate's tests: metadata maps carrying the
//! measured real-file values and a tiny synthetic model shape. Test code
//! only; nothing here ships in the library's API surface.

use crate::config::*;
use crate::layer::SWA_PATTERN_KEY;
use crate::metadata::MapMetadata;

/// Metadata exactly as measured in the real Muse-Glimmer-30B GGUF
/// (census 2026-10-29). Building the config from these values is the
/// closest a unit test gets to the real file without a 15 GiB fixture.
pub fn real_glimmer_metadata() -> MapMetadata {
    let mut m = MapMetadata::new();
    m.insert_string(KEY_ARCHITECTURE, "muse-glimmer");
    m.insert_string(KEY_NAME, "Muse Glimmer Hf");
    m.insert_u32(KEY_BLOCK_COUNT, 52);
    m.insert_u32(KEY_CONTEXT_LENGTH, 131_072);
    m.insert_u32(KEY_HIDDEN, 6656);
    m.insert_u32(KEY_FFN_HIDDEN, 19_968);
    m.insert_u32(KEY_Q_HEADS, 32);
    m.insert_u32(KEY_KV_HEADS, 2);
    m.insert_u32(KEY_KEY_LENGTH, 128);
    m.insert_u32(KEY_VALUE_LENGTH, 128);
    m.insert_f32(KEY_ROPE_FREQ_BASE, 500_000.0);
    m.insert_f32(KEY_RMS_EPS, 1e-5);
    m.insert_u32(KEY_SLIDING_WINDOW, 2048);
    // The pattern array exactly as stored in the real file's header
    // (read 2026-11-05): ARRAY of BOOL, `[true, true, true, false]`
    // repeated 13 times. The literal 52 values are quoted in
    // layer.rs's tests, which pin this construction to them.
    m.insert_bool_array(SWA_PATTERN_KEY, (0..52).map(|i| i % 4 != 3).collect());
    m.insert_f32(KEY_LOGIT_SOFTCAP, 20.0);
    m.insert_f32(KEY_LOGIT_SCALE, 0.196_116_13);
    m.insert_array_len(KEY_VOCAB_TOKENS, 202_048);
    m
}

/// A two-layer synthetic model: hidden 32, FFN 64, 4 Q heads over 2 KV
/// heads, head dim 8, vocab 128. Small enough that tests can build its
/// full weight set from dummy tensors and walk the whole forward shape.
pub fn tiny_metadata() -> MapMetadata {
    let mut m = MapMetadata::new();
    m.insert_string(KEY_ARCHITECTURE, "muse-glimmer");
    m.insert_u32(KEY_BLOCK_COUNT, 2);
    m.insert_u32(KEY_CONTEXT_LENGTH, 128);
    m.insert_u32(KEY_HIDDEN, 32);
    m.insert_u32(KEY_FFN_HIDDEN, 64);
    m.insert_u32(KEY_Q_HEADS, 4);
    m.insert_u32(KEY_KV_HEADS, 2);
    m.insert_u32(KEY_KEY_LENGTH, 8);
    m.insert_u32(KEY_VALUE_LENGTH, 8);
    m.insert_f32(KEY_ROPE_FREQ_BASE, 10_000.0);
    m.insert_f32(KEY_RMS_EPS, 1e-6);
    m.insert_u32(KEY_SLIDING_WINDOW, 16);
    m.insert_f32(KEY_LOGIT_SOFTCAP, 20.0);
    m.insert_f32(KEY_LOGIT_SCALE, 1.0);
    m.insert_array_len(KEY_VOCAB_TOKENS, 128);
    m
}

/// The shape [`crate::Weights::load`] requires for `name` under
/// `cfg`, in GGUF stored order: the fixture-side statement of the
/// loader's shape table, so test sources hand out honestly shaped
/// tensors (a source that answered every name with shape `[1]`
/// would now refuse at load, which is the point of the check).
pub fn expected_shape(cfg: &crate::config::GlimmerConfig, name: &str) -> Vec<u64> {
    let hidden = cfg.hidden as u64;
    let ffn = cfg.ffn_hidden as u64;
    let vocab = cfg.vocab_size as u64;
    let q_width = cfg.q_width() as u64;
    let k_width = cfg.k_width() as u64;
    let v_width = cfg.v_width() as u64;
    let head_dim = cfg.key_length as u64;
    match name {
        "token_embd.weight" | "output.weight" => vec![hidden, vocab],
        "output_norm.weight" => vec![hidden],
        _ => {
            let suffix = name
                .splitn(3, '.')
                .nth(2)
                .expect("fixture names are globals or blk.<n>.<suffix>");
            match suffix {
                "attn_norm.weight" | "post_attention_norm.weight" | "ffn_norm.weight"
                | "post_ffw_norm.weight" => vec![hidden],
                "attn_q.weight" | "attn_gate.weight" => vec![hidden, q_width],
                "attn_k.weight" => vec![hidden, k_width],
                "attn_v.weight" => vec![hidden, v_width],
                "attn_q_norm.weight" | "attn_k_norm.weight" => vec![head_dim],
                "attn_output.weight" => vec![q_width, hidden],
                "ffn_gate.weight" | "ffn_up.weight" => vec![hidden, ffn],
                "ffn_down.weight" => vec![ffn, hidden],
                other => panic!("no fixture shape for suffix {other}"),
            }
        }
    }
}
