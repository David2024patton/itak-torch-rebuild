//! QKV source probe (layer-diff follow-up to integration run A).
//!
//! llama.cpp prefers a fused `attn_qkv.weight` when a GGUF carries
//! one and slices it as contiguous [Q; K; V] row blocks; this crate
//! loads the split `attn_q/k/v.weight` tensors. When a file carries
//! both, the two sources must agree or one of them is not what it
//! claims to be. This probe dequantizes both sources for one layer,
//! applies each to a caller-supplied attn_norm dump (the Rust
//! layer_dump output, proven to match the reference to 1e-6), and
//! writes every candidate Q/K as .bin files for numerical
//! comparison against the reference's Qcur/Kcur dump.
//!
//! Usage:
//!   qkv_probe --model <file.gguf> --attn-norm <L00_attn_norm.bin>
//!             --out <dir> [--layer 0]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use gguf::GgufFile;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("qkv_probe: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn next_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next()
        .ok_or_else(|| format!("flag {flag} needs a value"))
}

fn write_bin(dir: &Path, name: &str, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let path = dir.join(format!("{name}.bin"));
    fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// out = h * W^T + bias, W in [out][in] row-major (GGUF order).
/// Refuses by name when any buffer is not exactly the shape the
/// projection slices it as.
fn proj(
    h: &[f32],
    rows: usize,
    w: &[f32],
    in_w: usize,
    out_w: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    if w.len() != out_w * in_w {
        return Err(format!(
            "weight buffer holds {} values, not the {out_w}x{in_w} matrix the projection needs",
            w.len()
        ));
    }
    if h.len() < rows * in_w {
        return Err(format!(
            "input buffer holds {} values, fewer than the {rows}x{in_w} rows the projection reads",
            h.len()
        ));
    }
    if let Some(b) = bias {
        if b.len() != out_w {
            return Err(format!(
                "bias buffer holds {} values, not the {out_w} outputs the projection produces",
                b.len()
            ));
        }
    }
    let mut out = vec![0.0f32; rows * out_w];
    for r in 0..rows {
        let hr = &h[r * in_w..(r + 1) * in_w];
        for o in 0..out_w {
            let wr = &w[o * in_w..(o + 1) * in_w];
            let mut acc: f32 = hr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
            if let Some(b) = bias {
                acc += b[o];
            }
            out[r * out_w + o] = acc;
        }
    }
    Ok(out)
}

fn run() -> Result<(), String> {
    let mut model = None;
    let mut attn_norm_path = None;
    let mut out_dir = None;
    let mut layer = 0usize;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = Some(next_value(&mut it, &arg)?),
            "--attn-norm" => attn_norm_path = Some(next_value(&mut it, &arg)?),
            "--out" => out_dir = Some(next_value(&mut it, &arg)?),
            "--layer" => {
                layer = next_value(&mut it, &arg)?
                    .parse()
                    .map_err(|_| "bad --layer".to_string())?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let model = model.ok_or("missing --model")?;
    let attn_norm_path = attn_norm_path.ok_or("missing --attn-norm")?;
    let out_dir = PathBuf::from(out_dir.ok_or("missing --out")?);
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let file = GgufFile::open(Path::new(&model)).map_err(|e| format!("open: {e}"))?;
    let p = format!("blk.{layer}");
    for suffix in [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_qkv.weight",
        "attn_q.bias",
        "attn_k.bias",
        "attn_v.bias",
        "attn_qkv.bias",
    ] {
        let name = format!("{p}.{suffix}");
        match file.tensor_info(&name) {
            Ok(info) => eprintln!(
                "{name}: dims={:?} type={} elements={}",
                info.dims(),
                info.type_name(),
                info.element_count()
            ),
            Err(_) => eprintln!("{name}: ABSENT"),
        }
    }

    let raw = fs::read(&attn_norm_path).map_err(|e| format!("{attn_norm_path}: {e}"))?;
    let h: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Hidden width comes from the model's own metadata, never a
    // hardcoded constant for one model: `<arch>.embedding_length`.
    let arch = file
        .architecture()
        .map_err(|e| format!("general.architecture: {e}"))?
        .to_string();
    let hidden_key = format!("{arch}.embedding_length");
    let hidden = file
        .metadata()
        .get_u32(&hidden_key)
        .map_err(|e| format!("{hidden_key}: {e}"))? as usize;
    if hidden == 0 {
        return Err(format!("{hidden_key} is 0"));
    }
    if h.len() % hidden != 0 {
        return Err(format!(
            "attn-norm dump holds {} values, not a whole number of {hidden}-wide rows",
            h.len()
        ));
    }
    let rows = h.len() / hidden;

    let load = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
        let name = format!("{p}.{suffix}");
        if file.has_tensor(&name) {
            Ok(Some(
                file.load_f32(&name).map_err(|e| format!("{name}: {e}"))?,
            ))
        } else {
            Ok(None)
        }
    };
    let wq = load("attn_q.weight")?.ok_or("attn_q.weight absent")?;
    let wk = load("attn_k.weight")?.ok_or("attn_k.weight absent")?;
    let bq = load("attn_q.bias")?;
    let bk = load("attn_k.bias")?;
    // Output widths come from the tensors' own directory dims
    // ([in, out] in GGUF order), cross-checked against the metadata
    // hidden width, never hardcoded for one model.
    let width_of = |suffix: &str| -> Result<usize, String> {
        let name = format!("{p}.{suffix}");
        let info = file
            .tensor_info(&name)
            .map_err(|e| format!("{name}: {e}"))?;
        let dims = info.dims();
        if dims.len() != 2 {
            return Err(format!("{name}: expected 2 dims, found {dims:?}"));
        }
        if dims[0] != hidden as u64 {
            return Err(format!(
                "{name}: input width {} does not match {hidden_key} {hidden}",
                dims[0]
            ));
        }
        Ok(dims[1] as usize)
    };
    let q_w = width_of("attn_q.weight")?;
    let k_w = width_of("attn_k.weight")?;

    write_bin(
        &out_dir,
        "q_split",
        &proj(&h, rows, &wq, hidden, q_w, bq.as_deref())?,
    )?;
    write_bin(
        &out_dir,
        "k_split",
        &proj(&h, rows, &wk, hidden, k_w, bk.as_deref())?,
    )?;

    if let Some(wqkv) = load("attn_qkv.weight")? {
        let total_w = q_w + 2 * k_w;
        if wqkv.len() != total_w * hidden {
            return Err(format!(
                "{p}.attn_qkv.weight holds {} values, not the {total_w}x{hidden} fused matrix",
                wqkv.len()
            ));
        }
        let bqkv = load("attn_qkv.bias")?;
        if let Some(b) = &bqkv {
            if b.len() != total_w {
                return Err(format!(
                    "{p}.attn_qkv.bias holds {} values, not the {total_w} fused outputs",
                    b.len()
                ));
            }
        }
        let bias_q: Option<&[f32]> = match (&bqkv, &bq) {
            (Some(b), _) => Some(&b[..q_w]),
            (None, Some(b)) => Some(b.as_slice()),
            (None, None) => None,
        };
        let bias_k: Option<&[f32]> = match (&bqkv, &bk) {
            (Some(b), _) => Some(&b[q_w..q_w + k_w]),
            (None, Some(b)) => Some(b.as_slice()),
            (None, None) => None,
        };
        // Contiguous [Q; K; V] row blocks: the llama.cpp slicing.
        // wqkv was length-checked against total_w x hidden above, so
        // these block ranges are in bounds by that check.
        let wq_f = &wqkv[..q_w * hidden];
        let wk_f = &wqkv[q_w * hidden..(q_w + k_w) * hidden];
        write_bin(&out_dir, "q_fused", &proj(&h, rows, wq_f, hidden, q_w, bias_q)?)?;
        write_bin(&out_dir, "k_fused", &proj(&h, rows, wk_f, hidden, k_w, bias_k)?)?;
        // Interleaved GQA slicing: per KV group, [group Q heads; 1 K; 1 V].
        // Group geometry derives from the model's own head counts:
        // head_dim from `<arch>.attention.head_count`, KV groups from
        // the K width it implies.
        let heads_key = format!("{arch}.attention.head_count");
        let q_heads = file
            .metadata()
            .get_u32(&heads_key)
            .map_err(|e| format!("{heads_key}: {e}"))? as usize;
        if q_heads == 0 || hidden % q_heads != 0 {
            return Err(format!(
                "{heads_key} {q_heads} does not divide {hidden_key} {hidden}"
            ));
        }
        let head_dim = hidden / q_heads;
        if head_dim == 0 || k_w % head_dim != 0 {
            return Err(format!(
                "attn_k width {k_w} is not a whole number of {head_dim}-wide KV heads"
            ));
        }
        let kv_groups = k_w / head_dim;
        if q_w % kv_groups != 0 {
            return Err(format!(
                "attn_q width {q_w} does not split evenly across {kv_groups} KV groups"
            ));
        }
        let group_q = q_w / kv_groups;
        let stride = group_q + 2 * head_dim;
        let mut wq_i = vec![0.0f32; q_w * hidden];
        let mut wk_i = vec![0.0f32; k_w * hidden];
        for g in 0..kv_groups {
            let src = g * stride * hidden;
            let q_end = src + group_q * hidden;
            let k_end = q_end + head_dim * hidden;
            if k_end > wqkv.len() {
                return Err(format!(
                    "interleaved group {g} reads fused rows up to value {k_end}, past the {} values attn_qkv.weight holds",
                    wqkv.len()
                ));
            }
            wq_i[g * group_q * hidden..(g + 1) * group_q * hidden]
                .copy_from_slice(&wqkv[src..q_end]);
            wk_i[g * head_dim * hidden..(g + 1) * head_dim * hidden]
                .copy_from_slice(&wqkv[q_end..k_end]);
        }
        // The K bias for the interleaved candidate is gathered in
        // the same per-group layout: from the fused bias, per-head
        // slices of head_dim, one per group, not reused whole. A
        // split K bias is reused as is, since it is already in
        // per-head order.
        let bias_k_i: Option<Vec<f32>> = match (&bqkv, &bk) {
            (Some(b), _) => {
                let mut gathered = vec![0.0f32; k_w];
                for g in 0..kv_groups {
                    let src = g * stride + group_q;
                    gathered[g * head_dim..(g + 1) * head_dim]
                        .copy_from_slice(&b[src..src + head_dim]);
                }
                Some(gathered)
            }
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        write_bin(
            &out_dir,
            "q_fused_interleaved",
            &proj(&h, rows, &wq_i, hidden, q_w, bias_q)?,
        )?;
        write_bin(
            &out_dir,
            "k_fused_interleaved",
            &proj(&h, rows, &wk_i, hidden, k_w, bias_k_i.as_deref())?,
        )?;
    }
    eprintln!("qkv_probe: wrote candidates to {}", out_dir.display());
    Ok(())
}
