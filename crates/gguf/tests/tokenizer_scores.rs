//! Regression guard (critic cycle 1, T5): does the gguf crate's
//! tokenizer scores read survive a synthetic GGUF?

use gguf::{GgufFile, MetadataValue};

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_scalar(out: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::Float32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::String(s) => write_string(out, s),
        MetadataValue::UInt32(x) => out.extend_from_slice(&x.to_le_bytes()),
        _ => panic!("probe only writes f32/string/u32"),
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

#[test]
fn scores_survive_the_read_path() {
    let scores = vec![
        MetadataValue::Float32(-13.5),
        MetadataValue::Float32(0.25),
        MetadataValue::Float32(-0.001),
        MetadataValue::Float32(7.75),
    ];
    let metadata: Vec<(&str, MetadataValue)> = vec![
        (
            "tokenizer.ggml.tokens",
            MetadataValue::Array(vec![
                MetadataValue::String("a".into()),
                MetadataValue::String("b".into()),
                MetadataValue::String("c".into()),
                MetadataValue::String("d".into()),
            ]),
        ),
        ("tokenizer.ggml.scores", MetadataValue::Array(scores)),
        (
            "tokenizer.ggml.token_type",
            MetadataValue::Array(vec![
                MetadataValue::UInt32(1),
                MetadataValue::UInt32(1),
                MetadataValue::UInt32(1),
                MetadataValue::UInt32(1),
            ]),
        ),
    ];
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // tensor count
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in &metadata {
        write_string(&mut out, key);
        write_value(&mut out, value);
    }
    let file = GgufFile::from_bytes(out).expect("synthetic gguf parses");
    let info = file.tokenizer().expect("tokenizer info");
    let got = info.scores.expect("scores present");
    assert_eq!(got, vec![-13.5f32, 0.25, -0.001, 7.75]);
}
