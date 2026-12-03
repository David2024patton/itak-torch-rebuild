//! The f16 half of the prefix-KV session seam, in its own
//! test binary: `resident_session_prefix_seam_refuses_f16_storage`
//! composes the prefix-store switch with the
//! `WGPU_COMPUTE_KV_F16` storage switch, and both are read
//! from the process environment. In the shared
//! `prefix_kv_session` binary its `std::env::set_var` calls
//! raced the round-trip test's own env choreography in the
//! same process; here the process env is private to this
//! test, so the switches cannot leak across tests. The test
//! body is unchanged from the move; the fixture helpers it
//! uses are carried over from `prefix_kv_session.rs`.
//!
//! Needs a discrete Vulkan GPU under the backend's default
//! policy; skips with a printed reason where none qualifies.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use itak_kv::{KvGeometry, KvSnapshot};
use muse_glimmer::{
    expected_tensor_names, Dtype, GlimmerConfig, GlimmerError, LayerKind, PatternSource, Result,
    TensorSource, TensorView, Weights,
};
use wgpu_compute::kernels::k1_q4k_gemv::f32_to_f16_bits;
use wgpu_compute::{ResidentSession, WgpuCompute, WgpuError};

const FINGERPRINT: &str = "fixture-gguf-sha256-0000";

struct Rng(u64);

impl Rng {
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 56) as u8
    }

    /// A value in [-0.5, 0.5).
    fn next_f32(&mut self) -> f32 {
        self.next_u8() as f32 / 256.0 - 0.5
    }
}

fn q4k_tensor(rng: &mut Rng, name: &str, inn: usize, out: usize) -> TensorView {
    let blocks = inn * out / 256;
    let mut data = Vec::with_capacity(blocks * 144);
    for _ in 0..blocks {
        data.extend_from_slice(&f32_to_f16_bits(0.005).to_le_bytes());
        data.extend_from_slice(&f32_to_f16_bits(0.002).to_le_bytes());
        for _ in 0..12 {
            data.push(rng.next_u8() & 0x07);
        }
        for _ in 0..128 {
            data.push(rng.next_u8());
        }
    }
    TensorView {
        name: name.to_string(),
        dtype: Dtype::Q4K,
        shape: vec![inn as u64, out as u64],
        data: Arc::from(data.into_boxed_slice()),
    }
}

fn q5k_tensor(rng: &mut Rng, name: &str, inn: usize, out: usize) -> TensorView {
    let blocks = inn * out / 256;
    let mut data = Vec::with_capacity(blocks * 176);
    for _ in 0..blocks {
        data.extend_from_slice(&f32_to_f16_bits(0.005).to_le_bytes());
        data.extend_from_slice(&f32_to_f16_bits(0.002).to_le_bytes());
        for _ in 0..12 {
            data.push(rng.next_u8() & 0x07);
        }
        for _ in 0..32 {
            data.push(rng.next_u8());
        }
        for _ in 0..128 {
            data.push(rng.next_u8());
        }
    }
    TensorView {
        name: name.to_string(),
        dtype: Dtype::Q5K,
        shape: vec![inn as u64, out as u64],
        data: Arc::from(data.into_boxed_slice()),
    }
}

fn f32_tensor(rng: &mut Rng, name: &str, shape: &[u64], center: f32) -> TensorView {
    let count: u64 = shape.iter().product();
    let data: Vec<u8> = (0..count)
        .flat_map(|_| (center + rng.next_f32()).to_le_bytes())
        .collect();
    TensorView {
        name: name.to_string(),
        dtype: Dtype::F32,
        shape: shape.to_vec(),
        data: Arc::from(data.into_boxed_slice()),
    }
}

/// The resident fixture's config: window 4, so a 70-token
/// prompt's windowed rows wrap the 67-slot ring.
fn fixture_cfg() -> GlimmerConfig {
    GlimmerConfig {
        name: None,
        block_count: 6,
        context_length: 256,
        hidden: 512,
        ffn_hidden: 1024,
        q_heads: 32,
        kv_heads: 2,
        key_length: 128,
        value_length: 128,
        rope_freq_base: 500_000.0,
        rope_freq_base_swa: 500_000.0,
        rms_eps: 1e-5,
        sliding_window: 4,
        logit_softcap: 20.0,
        logit_scale: 0.196_116_13,
        vocab_size: 1024,
        layers: vec![
            LayerKind::SlidingWindow,
            LayerKind::SlidingWindow,
            LayerKind::SlidingWindow,
            LayerKind::Global,
            LayerKind::SlidingWindow,
            LayerKind::Global,
        ],
        pattern_source: PatternSource::MeasuredFallback,
    }
}

fn fixture_weights(cfg: &GlimmerConfig) -> Weights {
    struct MapSource {
        tensors: HashMap<String, TensorView>,
    }
    impl TensorSource for MapSource {
        fn tensor(&self, name: &str) -> Result<TensorView> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| GlimmerError::MissingTensor {
                    name: name.to_string(),
                })
        }
    }

    let hidden = cfg.hidden as usize;
    let ffn = cfg.ffn_hidden as usize;
    let q_width = cfg.q_width() as usize;
    let kv_width = cfg.k_width() as usize;
    let vocab = cfg.vocab_size as usize;
    let head_dim = cfg.key_length as usize;

    let mut rng = Rng(0x5eed_c0de);
    let mut tensors: HashMap<String, TensorView> = HashMap::new();
    for name in expected_tensor_names(cfg) {
        let view = if name == "token_embd.weight" {
            q4k_tensor(&mut rng, &name, hidden, vocab)
        } else if name == "output.weight" {
            q5k_tensor(&mut rng, &name, hidden, vocab)
        } else if name == "output_norm.weight" {
            f32_tensor(&mut rng, &name, &[hidden as u64], 0.0)
        } else if name.ends_with("attn_q_norm.weight") || name.ends_with("attn_k_norm.weight") {
            f32_tensor(&mut rng, &name, &[head_dim as u64], 1.0)
        } else if name.ends_with("attn_norm.weight")
            || name.ends_with("post_attention_norm.weight")
            || name.ends_with("ffn_norm.weight")
            || name.ends_with("post_ffw_norm.weight")
        {
            f32_tensor(&mut rng, &name, &[hidden as u64], 1.0)
        } else if name.ends_with("attn_q.weight") || name.ends_with("attn_gate.weight") {
            q4k_tensor(&mut rng, &name, hidden, q_width)
        } else if name.ends_with("attn_k.weight") || name.ends_with("attn_v.weight") {
            q4k_tensor(&mut rng, &name, hidden, kv_width)
        } else if name.ends_with("attn_output.weight") {
            q4k_tensor(&mut rng, &name, q_width, hidden)
        } else if name.ends_with("ffn_gate.weight") || name.ends_with("ffn_up.weight") {
            q4k_tensor(&mut rng, &name, hidden, ffn)
        } else if name.ends_with("ffn_down.weight") {
            q4k_tensor(&mut rng, &name, ffn, hidden)
        } else {
            panic!("no fixture rule for tensor {name}");
        };
        tensors.insert(name, view);
    }
    Weights::load(&MapSource { tensors }, cfg).expect("fixture weights load")
}

fn backend_or_skip(test: &str) -> Option<WgpuCompute> {
    match WgpuCompute::new() {
        Ok(b) => Some(b),
        Err(WgpuError::NoSuitableAdapter { seen, .. }) => {
            eprintln!(
                "skipping {test}: no suitable adapter (enumerated: [{}])",
                seen.join("; ")
            );
            if std::env::var("WGPU_COMPUTE_TEST_REQUIRE_GPU").is_ok_and(|v| v == "1") {
                panic!(
                    "WGPU_COMPUTE_TEST_REQUIRE_GPU=1 but no suitable adapter (enumerated: [{}])",
                    seen.join("; ")
                );
            }
            None
        }
        Err(e) => panic!("backend construction failed unexpectedly: {e}"),
    }
}

fn temp_root(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "itak-prefix-session-test-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    root
}
/// A hand-built, structurally valid snapshot for the fixture
/// geometry at `tokens` tokens (zeros; its contents never
/// reach a device buffer in the tests that use it, because
/// the refusal under test fires before any byte moves).
fn fixture_snapshot(cfg: &GlimmerConfig, tokens: usize) -> KvSnapshot {
    let geometry = KvGeometry {
        layers: cfg
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Global => attention::LayerKind::Global,
                LayerKind::SlidingWindow => attention::LayerKind::Windowed { window: 4 },
            })
            .collect(),
        num_kv_heads: 2,
        head_dim: 128,
    };
    let row = geometry.row_floats();
    let layers = geometry
        .layers
        .iter()
        .map(|kind| {
            let (first, rows) = match kind {
                attention::LayerKind::Global => (0, tokens),
                attention::LayerKind::Windowed { window } => {
                    let rows = tokens.min(*window);
                    (tokens - rows, rows)
                }
            };
            itak_kv::LayerSnapshot {
                first_position: first,
                keys: vec![0.0; rows * row],
                values: vec![0.0; rows * row],
            }
        })
        .collect();
    KvSnapshot {
        geometry,
        model_fingerprint: FINGERPRINT.to_string(),
        token_count: tokens,
        layers,
    }
}
/// The two switches composed: prefix store ON and KV storage
/// f16. Snapshots are f32 and the seam does not convert, so
/// capture and install must refuse by name (naming the f16
/// storage and the remedy), the refusals must leave the
/// session byte-identical (proven by an exact continuation
/// match against an untouched twin), the restore flow must
/// fall back to `None` rather than erroring, and the store
/// flow must never write a snapshot. Needs a discrete GPU;
/// skips like the round-trip test where none qualifies.
#[test]
fn resident_session_prefix_seam_refuses_f16_storage() {
    // Both switches are read from the process environment
    // (the prefix switch per call, the f16 switch at backend
    // construction), so the choreography is explicit: f16
    // off while the fixture snapshot is captured, on for the
    // sessions under test, off again on the way out.
    std::env::remove_var("WGPU_COMPUTE_KV_F16");
    std::env::set_var(itak_kv::ENABLE_ENV, "1");
    let root = temp_root("f16");
    std::env::set_var(itak_kv::DIR_ENV, &root);

    let Some(_backend32) = backend_or_skip("prefix f16 guard") else {
        std::env::remove_var(itak_kv::ENABLE_ENV);
        std::env::remove_var(itak_kv::DIR_ENV);
        return;
    };
    let cfg = fixture_cfg();
    let weights = fixture_weights(&cfg);
    let prompt: Vec<u32> = (0..12).map(|i| (i * 37 % 1024) as u32).collect();

    // The valid snapshot the install arm is refused: built
    // by hand for the fixture geometry (the same shape the
    // round-trip test's switch-off arm builds), so on an f32
    // session it would install; only the storage format can
    // refuse it below. Its contents never reach a device
    // buffer here.
    let snapshot = fixture_snapshot(&cfg, 12);
    std::env::set_var("WGPU_COMPUTE_KV_F16", "1");
    let backend16 = WgpuCompute::new().expect("f16 backend builds");
    let mut guarded = ResidentSession::new(&backend16, &cfg, &weights).expect("f16 session builds");
    let mut twin = ResidentSession::new(&backend16, &cfg, &weights).expect("f16 twin builds");
    guarded.forward(&prompt).expect("guarded forward");
    twin.forward(&prompt).expect("twin forward");
    assert_eq!(guarded.position(), 12);

    // Capture refuses by name: the f16 storage, the switch
    // that selected it, and the remedy.
    let err = guarded
        .capture_prefix_snapshot(FINGERPRINT)
        .expect_err("f16 capture must refuse");
    let text = err.to_string();
    assert!(
        text.contains("f16"),
        "capture refusal names the storage: {err}"
    );
    assert!(
        text.contains("WGPU_COMPUTE_KV_F16"),
        "capture refusal names the switch: {err}"
    );
    assert!(
        text.contains("unset or off"),
        "capture refusal names the remedy: {err}"
    );
    assert!(
        matches!(&err, GlimmerError::StepFailed { step, .. } if *step == "prefix_capture"),
        "capture refusal is raised under prefix_capture: {err:?}"
    );
    assert_eq!(
        guarded.position(),
        12,
        "capture refusal: position untouched"
    );
    assert_eq!(
        guarded.stats().prefix_captures,
        0,
        "capture refusal: no capture counted"
    );

    // The store flow refuses through the capture and writes
    // nothing to the store.
    let mut store = ResidentSession::prefix_store_open()
        .expect("switch on: the store opens")
        .expect("store opens cleanly");
    let err = guarded
        .capture_and_store_prefix(&mut store, &prompt, FINGERPRINT)
        .expect_err("f16 store flow must refuse");
    assert!(err.to_string().contains("f16"), "{err}");
    assert_eq!(store.stats().entries, 0, "no snapshot reaches the store");

    // Install refuses by name BEFORE its reset: a successful
    // install would rewind the session to the snapshot's 12
    // tokens and stamp the restore counters; the refusal
    // must leave position, match, and counters alone.
    let err = guarded
        .install_prefix_snapshot(&snapshot, FINGERPRINT)
        .expect_err("f16 install must refuse");
    let text = err.to_string();
    assert!(
        text.contains("f16"),
        "install refusal names the storage: {err}"
    );
    assert!(
        text.contains("unset or off"),
        "install refusal names the remedy: {err}"
    );
    assert!(
        matches!(&err, GlimmerError::StepFailed { step, .. } if *step == "prefix_install"),
        "install refusal is raised under prefix_install: {err:?}"
    );
    assert_eq!(guarded.position(), 12, "install refusal: no reset happened");
    assert!(
        guarded.prefix_match().is_none(),
        "install refusal: no match"
    );
    assert_eq!(guarded.stats().prefix_restores, 0);

    // The restore flow keeps its fallback contract under
    // f16: even with a real hit in the store it returns
    // `None` (its diag line names the refusal) instead of
    // surfacing the install refusal as a hard error.
    store
        .put(&prompt, &snapshot, itak_kv::now_unix())
        .expect("the f32 snapshot is stored directly");
    assert_eq!(store.stats().entries, 1);
    let restored = guarded
        .restore_prefix_from_store(&mut store, &prompt, FINGERPRINT)
        .expect("restore flow must not hard-fail under f16");
    assert_eq!(restored, None, "f16 restore falls back to a cold prefill");
    assert_eq!(guarded.position(), 12);
    drop(store);

    // Byte-identical state after every refusal: the next
    // forward matches the untouched twin exactly (same
    // backend configuration, deterministic fixture, so the
    // cross-session comparison is exact, the bar the f16
    // fixture test's determinism arm establishes).
    let guarded_logits = guarded.forward(&[prompt[0]]).expect("post-refusal forward");
    let twin_logits = twin.forward(&[prompt[0]]).expect("twin forward");
    assert_eq!(
        guarded_logits, twin_logits,
        "refusals leave the session byte-identical"
    );
    assert_eq!(guarded.position(), 13);

    std::env::remove_var("WGPU_COMPUTE_KV_F16");
    std::env::remove_var(itak_kv::ENABLE_ENV);
    std::env::remove_var(itak_kv::DIR_ENV);
    let _ = std::fs::remove_dir_all(&root);
}
