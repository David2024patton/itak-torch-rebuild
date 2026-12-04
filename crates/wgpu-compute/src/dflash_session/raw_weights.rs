use super::*;

/// The tensors of one draft layer as raw stored views, in
/// forward order: the mirror of `dflash::LayerWeights`
/// before dequantization.
#[derive(Clone, Debug)]
pub struct DflashRawLayer {
    /// `attn_norm.weight`: pre-attention RMSNorm.
    pub attn_norm: TensorView,
    /// `attn_q.weight`: query projection.
    pub attn_q: TensorView,
    /// `attn_k.weight`: key projection.
    pub attn_k: TensorView,
    /// `attn_v.weight`: value projection.
    pub attn_v: TensorView,
    /// `attn_q_norm.weight`: per-head query RMSNorm.
    pub attn_q_norm: TensorView,
    /// `attn_k_norm.weight`: per-head key RMSNorm.
    pub attn_k_norm: TensorView,
    /// `attn_output.weight`: attention output projection.
    pub attn_output: TensorView,
    /// `post_attention_norm.weight` when the file carries
    /// it (absent in the real file).
    pub post_attention_norm: Option<TensorView>,
    /// `ffn_norm.weight`: pre-FFN RMSNorm.
    pub ffn_norm: TensorView,
    /// `ffn_gate.weight`: SwiGLU gate projection.
    pub ffn_gate: TensorView,
    /// `ffn_up.weight`: SwiGLU up projection.
    pub ffn_up: TensorView,
    /// `ffn_down.weight`: FFN down projection.
    pub ffn_down: TensorView,
    /// `post_ffw_norm.weight` when the file carries it
    /// (absent in the real file).
    pub post_ffw_norm: Option<TensorView>,
}

/// The draft's full weight set as raw stored views: the
/// mirror of `dflash::Weights` before dequantization,
/// loaded from a [`muse_glimmer::TensorSource`] with the
/// CPU load's exact checks (same variant gates, same shape
/// requirements, same `fc` width derivation), so a file
/// the CPU load refuses is refused here with the same
/// error, and a file it accepts uploads here unchanged.
#[derive(Clone, Debug)]
pub struct DflashRawWeights {
    /// `fc.weight`: the conditioning fusion projection.
    pub fc: TensorView,
    /// `enc.output_norm.weight`: RMSNorm over fused rows.
    pub enc_output_norm: TensorView,
    /// `output_norm.weight`: final RMSNorm.
    pub output_norm: TensorView,
    /// The draft's own `token_embd.weight` when present;
    /// `None` is the borrowed state, as on the CPU load.
    pub embedding: Option<TensorView>,
    /// The draft's own `output.weight` when present.
    pub output: Option<TensorView>,
    /// The target hidden size derived from `fc` at load,
    /// exactly as the CPU load derives it.
    pub target_hidden: u32,
    /// Per-layer weights, in layer order.
    pub layers: Vec<DflashRawLayer>,
}

/// Per-layer tensor suffixes the raw load always requires,
/// in the CPU load's order.
pub(crate) const LAYER_SUFFIXES: [&str; 11] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Variant gates, with the CPU load's refusal text
/// verbatim: a file carrying any of these tensors is a
/// different draft than this module implements.
pub(crate) const VARIANT_GATES: [(&str, &str); 3] = [
    (
        "d2t",
        "a d2t tensor means the draft predicts a reduced vocabulary that maps to target ids; this module implements the plain full-vocabulary draft",
    ),
    (
        "markov_w1.weight",
        "a markov_w1 tensor marks a DSpark draft (Markov + confidence heads); this module implements plain DFlash",
    ),
    (
        "selector_hidden.weight",
        "a selector_hidden tensor marks a DFlash2 draft (conv + selector lattice); this module implements plain DFlash",
    ),
];

/// Probe a tensor's presence through the raw source: the
/// glimmer source has no `has_tensor`, so presence is a
/// fetch whose missing-tensor error means absent and
/// whose other errors propagate in draft vocabulary.
pub(crate) fn probe<S: TensorSource>(source: &S, name: &str) -> Result<Option<TensorView>> {
    match source.tensor(name) {
        Ok(view) => Ok(Some(view)),
        Err(GlimmerError::MissingTensor { .. }) => Ok(None),
        Err(e) => Err(ge(name, e)),
    }
}

/// Fetch one tensor and verify its shape, the CPU load's
/// `checked` in raw-view form.
pub(crate) fn checked_raw<S: TensorSource>(source: &S, name: &str, expected: &[u64]) -> Result<TensorView> {
    let view = source.tensor(name).map_err(|e| ge(name, e))?;
    if view.shape != expected {
        return Err(DflashError::ShapeMismatch {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: view.shape.clone(),
        });
    }
    Ok(view)
}

impl DflashRawWeights {
    /// Load the full raw weight set for `cfg` from
    /// `source`, mirroring `dflash::Weights::load` check
    /// for check. The first missing or misshaped tensor
    /// aborts the load with the CPU load's named error.
    ///
    /// # Errors
    ///
    /// The [`DflashError`] the CPU load raises for the
    /// same file: variant gates as
    /// [`DflashError::UnsupportedFeature`], absence as
    /// [`DflashError::MissingTensor`], wrong shapes as
    /// [`DflashError::ShapeMismatch`], an `fc` width that
    /// is not a whole multiple of the target layer count
    /// as [`DflashError::InvalidMetadata`].
    pub fn load<S: TensorSource>(source: &S, cfg: &DflashConfig) -> Result<Self> {
        for (gate, detail) in VARIANT_GATES {
            if probe(source, gate)?.is_some() {
                return Err(DflashError::UnsupportedFeature {
                    name: gate.to_string(),
                    detail: detail.to_string(),
                });
            }
        }

        let hidden = u64::from(cfg.hidden);
        let ffn = u64::from(cfg.ffn_hidden);
        let vocab = u64::from(cfg.vocab_size);
        let q_w = u64::from(cfg.q_width());
        let k_w = u64::from(cfg.k_width());
        let v_w = u64::from(cfg.v_width());
        let out_w = u64::from(cfg.attn_out_width());

        // The fc derivation, the CPU load's exact words.
        let fc = source.tensor("fc.weight").map_err(|e| ge("fc.weight", e))?;
        if fc.shape.len() != 2 || fc.shape[1] != hidden {
            return Err(DflashError::ShapeMismatch {
                name: fc.name.clone(),
                expected: vec![0, hidden],
                actual: fc.shape.clone(),
            });
        }
        let cond_in = fc.shape[0];
        let n_target = cfg.target_layers.len() as u64;
        if cond_in == 0 || cond_in % n_target != 0 {
            return Err(DflashError::InvalidMetadata {
                key: "dflash.target_layers".to_string(),
                detail: format!(
                    "fc.weight input width {cond_in} is not a whole multiple of the {} target layers, so the concatenated conditioning rows cannot be its input",
                    cfg.target_layers.len()
                ),
            });
        }
        let target_hidden =
            u32::try_from(cond_in / n_target).map_err(|_| DflashError::InvalidMetadata {
                key: "dflash.target_layers".to_string(),
                detail: "target hidden size derived from fc.weight does not fit in u32".to_string(),
            })?;

        let enc_output_norm = checked_raw(source, "enc.output_norm.weight", &[hidden])?;
        let output_norm = checked_raw(source, "output_norm.weight", &[hidden])?;
        let embedding = match probe(source, "token_embd.weight")? {
            Some(_) => Some(checked_raw(source, "token_embd.weight", &[hidden, vocab])?),
            None => None,
        };
        let output = match probe(source, "output.weight")? {
            Some(_) => Some(checked_raw(source, "output.weight", &[hidden, vocab])?),
            None => None,
        };

        let mut layers = Vec::with_capacity(cfg.block_count as usize);
        for index in 0..cfg.block_count {
            let get = |suffix: &str, shape: &[u64]| {
                checked_raw(source, &format!("blk.{index}.{suffix}"), shape)
            };
            let post = |suffix: &str| -> Result<Option<TensorView>> {
                let name = format!("blk.{index}.{suffix}");
                match probe(source, &name)? {
                    Some(_) => Ok(Some(checked_raw(source, &name, &[hidden])?)),
                    None => Ok(None),
                }
            };
            layers.push(DflashRawLayer {
                attn_norm: get(LAYER_SUFFIXES[0], &[hidden])?,
                attn_q: get(LAYER_SUFFIXES[1], &[hidden, q_w])?,
                attn_k: get(LAYER_SUFFIXES[2], &[hidden, k_w])?,
                attn_v: get(LAYER_SUFFIXES[3], &[hidden, v_w])?,
                attn_q_norm: get(LAYER_SUFFIXES[4], &[u64::from(cfg.key_length)])?,
                attn_k_norm: get(LAYER_SUFFIXES[5], &[u64::from(cfg.key_length)])?,
                attn_output: get(LAYER_SUFFIXES[6], &[out_w, hidden])?,
                post_attention_norm: post("post_attention_norm.weight")?,
                ffn_norm: get(LAYER_SUFFIXES[7], &[hidden])?,
                ffn_gate: get(LAYER_SUFFIXES[8], &[hidden, ffn])?,
                ffn_up: get(LAYER_SUFFIXES[9], &[hidden, ffn])?,
                ffn_down: get(LAYER_SUFFIXES[10], &[ffn, hidden])?,
                post_ffw_norm: post("post_ffw_norm.weight")?,
            });
        }
        Ok(DflashRawWeights {
            fc,
            enc_output_norm,
            output_norm,
            embedding,
            output,
            target_hidden,
            layers,
        })
    }

    /// The row width conditioning features must have, as
    /// loaded from `fc` (the CPU weights' own definition).
    pub fn conditioning_width(&self) -> usize {
        self.fc.shape[0] as usize
    }
}
