//! End-to-end wiring tests over synthetic GGUF files: real bytes in,
//! config, tensors, and coverage out, through the same adapters the
//! engine will use. The tiny GGUF writer is adapted from the `gguf`
//! crate's synthetic tests; expectations here are the muse-glimmer
//! module's measured inventory, not the writer's opinion.

use gguf::{GgufFile, MetadataValue};
use itak_loader::{
    coverage, load_config, load_dflash_config, load_weights, load_weights_prechecked,
    DflashMetadata, GgufTensorSource, LoaderError,
};
use muse_glimmer::layer::SWA_PATTERN_KEY;
use muse_glimmer::{Dtype, GlimmerError, LayerKind, PatternSource, TensorSource};

// ---------- tiny GGUF writer (adapted from crates/gguf/tests) ----------

struct TestTensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    data: Vec<u8>,
}

fn tensor(name: &str, dims: &[u64], type_id: u32, data: Vec<u8>) -> TestTensor {
    TestTensor {
        name: name.to_string(),
        dims: dims.to_vec(),
        type_id,
        data,
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_scalar(out: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::UInt8(x) => out.push(*x),
        MetadataValue::Int8(x) => out.push(*x as u8),
        MetadataValue::UInt16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::UInt32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Float32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Bool(x) => out.push(u8::from(*x)),
        MetadataValue::String(s) => write_string(out, s),
        MetadataValue::UInt64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Float64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Array(_) => panic!("nested arrays are not valid GGUF"),
    }
}

fn write_value(out: &mut Vec<u8>, v: &MetadataValue) {
    out.extend_from_slice(&v.type_id().to_le_bytes());
    match v {
        MetadataValue::Array(items) => {
            let elem_type = items.first().map_or(8, MetadataValue::type_id);
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_scalar(out, item);
            }
        }
        _ => write_scalar(out, v),
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

fn build(metadata: &[(&str, MetadataValue)], tensors: &[TestTensor]) -> Vec<u8> {
    let alignment = 32u64;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        write_string(&mut out, k);
        write_value(&mut out, v);
    }
    let mut offsets = Vec::new();
    let mut cursor = 0u64;
    for t in tensors {
        let aligned = align_up(cursor, alignment);
        offsets.push(aligned);
        cursor = aligned + t.data.len() as u64;
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        write_string(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.type_id.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    let data_start = align_up(out.len() as u64, alignment);
    out.resize(data_start as usize, 0);
    for (t, off) in tensors.iter().zip(&offsets) {
        out.resize((data_start + off) as usize, 0);
        out.extend_from_slice(&t.data);
    }
    out
}

// ---------- tiny Glimmer fixture ----------

/// The 14 per-layer suffixes of the measured inventory.
const SUFFIXES: [&str; 14] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "post_ffw_norm.weight",
];

fn tiny_metadata() -> Vec<(String, MetadataValue)> {
    let s = |v: &str| MetadataValue::String(v.to_string());
    let u = MetadataValue::UInt32;
    let f = MetadataValue::Float32;
    let tokens: Vec<MetadataValue> = (0..128).map(|i| s(&format!("t{i}"))).collect();
    vec![
        ("general.architecture".into(), s("muse-glimmer")),
        ("general.name".into(), s("Tiny Glimmer")),
        ("muse-glimmer.block_count".into(), u(2)),
        ("muse-glimmer.context_length".into(), u(128)),
        ("muse-glimmer.embedding_length".into(), u(32)),
        ("muse-glimmer.feed_forward_length".into(), u(64)),
        ("muse-glimmer.attention.head_count".into(), u(4)),
        ("muse-glimmer.attention.head_count_kv".into(), u(2)),
        ("muse-glimmer.attention.key_length".into(), u(8)),
        ("muse-glimmer.attention.value_length".into(), u(8)),
        ("muse-glimmer.rope.freq_base".into(), f(10_000.0)),
        (
            "muse-glimmer.attention.layer_norm_rms_epsilon".into(),
            f(1e-6),
        ),
        ("muse-glimmer.attention.sliding_window".into(), u(16)),
        ("muse-glimmer.final_logit_softcapping".into(), f(20.0)),
        ("muse-glimmer.logit_scale".into(), f(1.0)),
        ("tokenizer.ggml.tokens".into(), MetadataValue::Array(tokens)),
    ]
}

fn refs(metadata: &[(String, MetadataValue)]) -> Vec<(&str, MetadataValue)> {
    metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect()
}

/// The shape the tiny config requires for `name`, in GGUF stored
/// order (hidden 32, FFN 64, 4 Q heads over 2 KV heads, head dim 8,
/// vocab 128): the loader validates shapes at load, so the fixture
/// must be honestly shaped.
fn tiny_shape(name: &str) -> Vec<u64> {
    match name {
        "token_embd.weight" | "output.weight" => vec![32, 128],
        "output_norm.weight" => vec![32],
        _ => {
            let suffix = name.splitn(3, '.').nth(2).expect("blk.<n>.<suffix>");
            match suffix {
                "attn_norm.weight" | "post_attention_norm.weight" | "ffn_norm.weight"
                | "post_ffw_norm.weight" => vec![32],
                "attn_q.weight" | "attn_gate.weight" => vec![32, 32],
                "attn_k.weight" | "attn_v.weight" => vec![32, 16],
                "attn_q_norm.weight" | "attn_k_norm.weight" => vec![8],
                "attn_output.weight" => vec![32, 32],
                "ffn_gate.weight" | "ffn_up.weight" => vec![32, 64],
                "ffn_down.weight" => vec![64, 32],
                other => panic!("no fixture shape for {other}"),
            }
        }
    }
}

/// Every expected tensor of the tiny model, honestly shaped for
/// its name. All F32 except one Q4_K tensor, so dtype mapping is
/// exercised on the serve path.
fn tiny_tensors() -> Vec<TestTensor> {
    let mut names = vec![
        "token_embd.weight".to_string(),
        "output_norm.weight".to_string(),
        "output.weight".to_string(),
    ];
    for layer in 0..2 {
        for suffix in SUFFIXES {
            names.push(format!("blk.{layer}.{suffix}"));
        }
    }
    names
        .iter()
        .map(|name| {
            let shape = tiny_shape(name);
            let elements: u64 = shape.iter().product();
            if name == "blk.0.attn_q.weight" {
                // Q4_K: 144 stored bytes per 256-element block.
                tensor(name, &shape, 12, vec![0u8; (elements / 256 * 144) as usize])
            } else {
                tensor(name, &shape, 0, vec![0u8; (elements * 4) as usize])
            }
        })
        .collect()
}

fn tiny_file() -> GgufFile {
    let md = tiny_metadata();
    GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).expect("tiny file parses")
}

// ---------- the wiring ----------

#[test]
fn config_loads_end_to_end_from_gguf_bytes() {
    let file = tiny_file();
    let cfg = load_config(&file).expect("config loads");
    assert_eq!(cfg.block_count, 2);
    assert_eq!(cfg.hidden, 32);
    assert_eq!(cfg.ffn_hidden, 64);
    assert_eq!(cfg.q_heads, 4);
    assert_eq!(cfg.kv_heads, 2);
    assert_eq!(cfg.gqa_group(), 2);
    assert_eq!(cfg.vocab_size, 128);
    assert_eq!(cfg.name.as_deref(), Some("Tiny Glimmer"));
    // The tiny file carries no pattern key and no SWA rope base: both
    // optional reads fall back the way llama.cpp does (measured
    // pattern; train base), and say so in the config.
    assert_eq!(cfg.pattern_source, PatternSource::MeasuredFallback);
    assert!((cfg.rope_freq_base_swa - 10_000.0).abs() < f32::EPSILON);
}

#[test]
fn bool_array_pattern_drives_the_config() {
    // The shape the real Glimmer file stores: an array of bools, one
    // per layer, true for sliding-window. It must win over the
    // measured fallback and drive the layer kinds directly.
    let mut md = tiny_metadata();
    md.push((
        SWA_PATTERN_KEY.into(),
        MetadataValue::Array(vec![MetadataValue::Bool(true), MetadataValue::Bool(false)]),
    ));
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let cfg = load_config(&file).expect("config loads");
    assert_eq!(cfg.pattern_source, PatternSource::Metadata);
    assert_eq!(
        cfg.layers,
        vec![LayerKind::SlidingWindow, LayerKind::Global]
    );
}

#[test]
fn explicit_swa_rope_base_in_the_file_wins() {
    let mut md = tiny_metadata();
    md.push((
        "muse-glimmer.rope.freq_base_swa".into(),
        MetadataValue::Float32(1_000.0),
    ));
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let cfg = load_config(&file).expect("config loads");
    assert!((cfg.rope_freq_base_swa - 1_000.0).abs() < f32::EPSILON);
    assert!((cfg.rope_freq_base - 10_000.0).abs() < f32::EPSILON);
}

#[test]
fn wrong_length_bool_pattern_is_refused_by_name() {
    // One flag for a two-layer model: the file's declaration
    // contradicts its own block_count, so the load refuses by name
    // instead of guessing which layers the flag meant.
    let mut md = tiny_metadata();
    md.push((
        SWA_PATTERN_KEY.into(),
        MetadataValue::Array(vec![MetadataValue::Bool(true)]),
    ));
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let err = load_config(&file).unwrap_err();
    match err {
        GlimmerError::InvalidMetadata { key, .. } => assert_eq!(key, SWA_PATTERN_KEY),
        other => panic!("expected InvalidMetadata, got {other:?}"),
    }
}

#[test]
fn non_array_pattern_value_falls_back_to_the_measured_pattern() {
    // A pattern key holding the wrong kind of value is unreadable as
    // a pattern: the adapter answers None (and notes it on the diag
    // channel), so the config takes the measured fallback rather
    // than inventing a reading of the wrong shape.
    let mut md = tiny_metadata();
    md.push((
        SWA_PATTERN_KEY.into(),
        MetadataValue::String("SG".to_string()),
    ));
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let cfg = load_config(&file).expect("config loads");
    assert_eq!(cfg.pattern_source, PatternSource::MeasuredFallback);
}

#[test]
fn metadata_adapter_coerces_stored_integer_widths() {
    // The real world stores counts at whatever width the writer chose;
    // the trait contract is coercion, and the gguf getter owns it.
    let mut md = tiny_metadata();
    for (k, v) in &mut md {
        if k == "muse-glimmer.block_count" {
            *v = MetadataValue::UInt64(2);
        }
        if k == "muse-glimmer.rope.freq_base" {
            *v = MetadataValue::Float64(10_000.0);
        }
    }
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let cfg = load_config(&file).expect("wide storage still parses");
    assert_eq!(cfg.block_count, 2);
    assert!((cfg.rope_freq_base - 10_000.0).abs() < 0.01);
}

#[test]
fn tensor_source_serves_measured_facts() {
    let file = tiny_file();
    let source = GgufTensorSource::new(&file);
    let q = source.tensor("blk.0.attn_q.weight").expect("q serves");
    assert_eq!(q.dtype, Dtype::Q4K);
    assert_eq!(q.shape, vec![32, 32]);
    assert_eq!(q.data.len(), 576);
    assert_eq!(q.elements(), 1024);
    let norm = source.tensor("output_norm.weight").expect("norm serves");
    assert_eq!(norm.dtype, Dtype::F32);
    assert_eq!(norm.data.len(), 128);
}

#[test]
fn missing_tensor_is_named_missing() {
    let file = tiny_file();
    let source = GgufTensorSource::new(&file);
    let err = source.tensor("blk.9.ffn_down.weight").unwrap_err();
    match err {
        GlimmerError::MissingTensor { name } => assert_eq!(name, "blk.9.ffn_down.weight"),
        other => panic!("expected MissingTensor, got {other:?}"),
    }
}

#[test]
fn unsupported_type_is_unreadable_not_missing() {
    // Q8_1 (mainline id 9): present in the directory, but the gguf
    // crate cannot size or read it. The seam must say unreadable, with
    // the type named, never missing and never placeholder bytes.
    let mut tensors = tiny_tensors();
    for t in &mut tensors {
        if t.name == "blk.0.attn_q.weight" {
            t.type_id = 9;
            t.data = vec![0u8; 64];
        }
    }
    let md = tiny_metadata();
    let file = GgufFile::from_bytes(build(&refs(&md), &tensors)).unwrap();
    let source = GgufTensorSource::new(&file);
    let err = source.tensor("blk.0.attn_q.weight").unwrap_err();
    match err {
        GlimmerError::TensorUnreadable { name, detail } => {
            assert_eq!(name, "blk.0.attn_q.weight");
            assert!(detail.contains("Q8_1"), "detail names the type: {detail}");
        }
        other => panic!("expected TensorUnreadable, got {other:?}"),
    }
}

#[test]
fn coverage_complete_and_weights_load() {
    let file = tiny_file();
    let cfg = load_config(&file).unwrap();
    let report = coverage(&file, &cfg);
    assert_eq!(report.expected_count(), 31);
    assert_eq!(report.found_count(), 31);
    assert!(report.is_complete());
    assert!(report.unexpected().is_empty());
    report.require_complete().expect("complete coverage passes");
    let weights = load_weights(&file, &cfg).expect("weights load");
    assert_eq!(weights.layers.len(), 2);
    assert_eq!(weights.output.name, "output.weight");
    assert_eq!(weights.final_norm.name, "output_norm.weight");
    assert_eq!(weights.layers[0].attn_q.dtype, Dtype::Q4K);
}

#[test]
fn coverage_names_every_missing_tensor() {
    let omit = ["output.weight", "blk.1.ffn_down.weight"];
    let tensors: Vec<TestTensor> = tiny_tensors()
        .into_iter()
        .filter(|t| !omit.contains(&t.name.as_str()))
        .collect();
    let md = tiny_metadata();
    let file = GgufFile::from_bytes(build(&refs(&md), &tensors)).unwrap();
    let cfg = load_config(&file).unwrap();
    let report = coverage(&file, &cfg);
    assert_eq!(report.found_count(), 29);
    assert_eq!(
        report.missing(),
        ["output.weight", "blk.1.ffn_down.weight"].as_slice()
    );
    let err = report.require_complete().unwrap_err();
    assert!(err.to_string().contains("output.weight"));
    assert!(err.to_string().contains("blk.1.ffn_down.weight"));
    // load_weights is gated on the same check and fails the same way.
    let err = load_weights(&file, &cfg).unwrap_err();
    assert!(matches!(err, LoaderError::MissingTensors(_)));
    assert!(err.to_string().contains("blk.1.ffn_down.weight"));
}

#[test]
fn prechecked_load_gates_on_the_callers_report() {
    // The complete file loads through the prechecked path with the
    // report the caller already computed: no second inventory run
    // is needed to get the same weights load_weights returns.
    let file = tiny_file();
    let cfg = load_config(&file).unwrap();
    let report = coverage(&file, &cfg);
    assert!(report.is_complete());
    let weights = load_weights_prechecked(&file, &cfg, &report).expect("weights load");
    assert_eq!(weights.layers.len(), 2);

    // And the gate is the caller's report, not a recomputation:
    // handing the complete file an incomplete report (computed
    // from a file missing two tensors) refuses with that report's
    // misses, which a silent recompute against the complete file
    // would never produce.
    let omit = ["output.weight", "blk.1.ffn_down.weight"];
    let tensors: Vec<TestTensor> = tiny_tensors()
        .into_iter()
        .filter(|t| !omit.contains(&t.name.as_str()))
        .collect();
    let md = tiny_metadata();
    let short_file = GgufFile::from_bytes(build(&refs(&md), &tensors)).unwrap();
    let short_report = coverage(&short_file, &cfg);
    assert!(!short_report.is_complete());
    let err = load_weights_prechecked(&file, &cfg, &short_report).unwrap_err();
    assert!(matches!(err, LoaderError::MissingTensors(_)));
    assert!(err.to_string().contains("blk.1.ffn_down.weight"));
}

#[test]
fn unexpected_tensors_are_reported_not_fatal() {
    let mut tensors = tiny_tensors();
    tensors.push(tensor("vision_tower.weight", &[4], 0, vec![0u8; 16]));
    let md = tiny_metadata();
    let file = GgufFile::from_bytes(build(&refs(&md), &tensors)).unwrap();
    let cfg = load_config(&file).unwrap();
    let report = coverage(&file, &cfg);
    assert!(report.is_complete());
    assert_eq!(report.unexpected(), ["vision_tower.weight"].as_slice());
}

#[test]
fn wrong_architecture_is_refused() {
    let mut md = tiny_metadata();
    for (k, v) in &mut md {
        if k == "general.architecture" {
            *v = MetadataValue::String("llama".to_string());
        }
    }
    let file = GgufFile::from_bytes(build(&refs(&md), &tiny_tensors())).unwrap();
    let err = load_config(&file).unwrap_err();
    match err {
        GlimmerError::WrongArchitecture { found } => assert_eq!(found, "llama"),
        other => panic!("expected WrongArchitecture, got {other:?}"),
    }
}

// ---------- tiny DFlash fixture ----------

/// The one bool-array key the dflash config reads, spelled as
/// it appears in the real file (the dflash module keeps the
/// constant private; the wiring test spells it the way the
/// file does).
const DFLASH_PATTERN_KEY: &str = "dflash.attention.sliding_window_pattern";

/// A complete tiny DFlash metadata set: every key
/// `DflashConfig::from_metadata` requires, at toy sizes.
/// The optional keys (`general.name`, `dflash.hidden_act`,
/// `dflash.attention.causal`) are absent on purpose: absence
/// is a legitimate answer for them.
fn tiny_dflash_metadata() -> Vec<(String, MetadataValue)> {
    let s = |v: &str| MetadataValue::String(v.to_string());
    let u = MetadataValue::UInt32;
    let f = MetadataValue::Float32;
    let tokens: Vec<MetadataValue> = (0..4).map(|i| s(&format!("t{i}"))).collect();
    vec![
        ("general.architecture".into(), s("dflash")),
        ("dflash.block_count".into(), u(2)),
        ("dflash.context_length".into(), u(1024)),
        ("dflash.embedding_length".into(), u(256)),
        ("dflash.feed_forward_length".into(), u(512)),
        ("dflash.attention.head_count".into(), u(4)),
        ("dflash.attention.head_count_kv".into(), u(2)),
        ("dflash.attention.key_length".into(), u(128)),
        ("dflash.attention.value_length".into(), u(128)),
        ("dflash.rope.freq_base".into(), f(500_000.0)),
        ("dflash.attention.layer_norm_rms_epsilon".into(), f(1e-5)),
        ("dflash.block_size".into(), u(16)),
        (
            "dflash.target_layers".into(),
            MetadataValue::Array(vec![u(0), u(1)]),
        ),
        ("dflash.attention.sliding_window".into(), u(2048)),
        (
            DFLASH_PATTERN_KEY.into(),
            MetadataValue::Array(vec![MetadataValue::Bool(true), MetadataValue::Bool(false)]),
        ),
        ("tokenizer.ggml.tokens".into(), MetadataValue::Array(tokens)),
        ("tokenizer.ggml.mask_token_id".into(), u(3)),
    ]
}

fn tiny_dflash_file() -> GgufFile {
    let md = tiny_dflash_metadata();
    GgufFile::from_bytes(build(&refs(&md), &[])).expect("tiny dflash file parses")
}

#[test]
fn dflash_config_loads_end_to_end_from_gguf_bytes() {
    // Fixture sanity: the complete tiny set loads, and the
    // bool array round-trips through the adapter.
    let file = tiny_dflash_file();
    let cfg = load_dflash_config(&file).expect("dflash config loads");
    assert_eq!(cfg.block_count, 2);
    assert_eq!(cfg.block_size, 16);
    assert_eq!(cfg.target_layers, vec![0, 1]);
    assert_eq!(cfg.sliding_pattern, vec![true, false]);
    assert_eq!(cfg.sliding_window, 2048);
    assert_eq!(cfg.vocab_size, 4);
}

#[test]
fn absent_dflash_bool_array_key_probes_none_quietly() {
    use dflash::Metadata as _;

    // The adapter-level probe of an absent optional key
    // answers None. Quiet is by construction: the probe
    // routes through gguf's `opt_array`, which returns
    // Ok(None) for absence without building the strict
    // getter's MissingMetadata refusal (the refusal and its
    // missing_metadata diag event are what the scalar fix
    // removed for the Glimmer adapter; the gguf crate's own
    // tests pin opt_array's silence and its wrong-type
    // loudness against the captured diag events).
    let file = tiny_dflash_file();
    let meta = DflashMetadata::new(&file);
    assert_eq!(meta.get_bool_array("dflash.attention.no_such_key"), None);
    // And through the config path, absence of the pattern
    // key surfaces as the config's own named refusal, not
    // as an adapter-level error.
    let md: Vec<(String, MetadataValue)> = tiny_dflash_metadata()
        .into_iter()
        .filter(|(k, _)| k != DFLASH_PATTERN_KEY)
        .collect();
    let file = GgufFile::from_bytes(build(&refs(&md), &[])).unwrap();
    let err = load_dflash_config(&file).unwrap_err();
    match err {
        dflash::DflashError::MissingMetadata { key } => assert_eq!(key, DFLASH_PATTERN_KEY),
        other => panic!("expected MissingMetadata naming the pattern key, got {other:?}"),
    }
}

#[test]
fn wrong_typed_dflash_pattern_key_refuses_by_name() {
    // A present pattern key holding a non-array value must
    // refuse, and the refusal names the key: the adapter
    // returns None (the gguf opt read logs the type mismatch
    // at its own seam), and the config converts None into
    // its MissingMetadata refusal for exactly this key.
    let mut md = tiny_dflash_metadata();
    for (k, v) in &mut md {
        if k == DFLASH_PATTERN_KEY {
            *v = MetadataValue::String("not an array".to_string());
        }
    }
    let file = GgufFile::from_bytes(build(&refs(&md), &[])).unwrap();
    let err = load_dflash_config(&file).unwrap_err();
    assert!(
        err.to_string().contains(DFLASH_PATTERN_KEY),
        "the refusal must name the key in its message too: {err}"
    );
    match err {
        dflash::DflashError::MissingMetadata { key } => assert_eq!(key, DFLASH_PATTERN_KEY),
        other => panic!("expected MissingMetadata naming the pattern key, got {other:?}"),
    }
}
