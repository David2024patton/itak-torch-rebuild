use super::*;

/// The windowed layers' ring capacity in a session:
/// `sliding_window + chunk_cap - 1`, where `chunk_cap` is the
/// session's resolved chunk row cap. The headroom is a
/// correctness requirement, not tuning. A chunk appends all
/// its rows before its attention runs, so the oldest query in
/// the chunk (at `start`) still needs its whole window
/// `[start - window + 1, start]` resident after the newest
/// row (at `start + rows - 1`) has been appended: the ring
/// must span `window + rows - 1` positions or the appends
/// evict keys the chunk's own early queries attend to (and a
/// fully-masked query row reduces to 0/0). The mask window
/// stays the config's window; only the storage ring grows.
pub(crate) fn ring_capacity(cfg: &GlimmerConfig, chunk_cap: usize) -> usize {
    cfg.sliding_window as usize + chunk_cap - 1
}

/// The itak-kv snapshot geometry a session with `cfg` captures
/// into and installs from: the config's layer pattern in
/// `attention` kinds (a sliding layer's window is the config's
/// sliding window, NOT the device ring capacity; the snapshot
/// stores attention-visible rows, and the ring's chunk headroom
/// is a device-side storage detail), with the session's KV row
/// width (`kv_heads * key_length`; the session refuses configs
/// whose key and value lengths differ, so one width serves
/// both).
pub(crate) fn prefix_geometry(cfg: &GlimmerConfig) -> itak_kv::KvGeometry {
    let layers = cfg
        .layers
        .iter()
        .map(|kind| match kind {
            LayerKind::Global => attention::LayerKind::Global,
            LayerKind::SlidingWindow => attention::LayerKind::Windowed {
                window: cfg.sliding_window as usize,
            },
        })
        .collect();
    itak_kv::KvGeometry {
        layers,
        num_kv_heads: cfg.kv_heads as usize,
        head_dim: cfg.key_length as usize,
    }
}

/// The snapshot-visible range of one layer at session position
/// `position`, as `(first_position, rows)`: every row for a
/// global layer, the last `window` rows for a sliding one.
/// This is the snapshot format's own rule
/// ([`itak_kv::KvSnapshot::validate`] pins it), stated here so
/// capture and install share one spelling.
pub(crate) fn prefix_visible_range(kind: &LayerKind, window: usize, position: usize) -> (usize, usize) {
    match kind {
        LayerKind::Global => (0, position),
        LayerKind::SlidingWindow => {
            let rows = position.min(window);
            (position - rows, rows)
        }
    }
}

/// One maximal run of consecutive device slots in a layer's
/// stored rows: snapshot row `row` lands at device slot `slot`,
/// and the run covers `count` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotRun {
    /// Index of the run's first stored (snapshot) row.
    pub(crate) row: usize,
    /// Device slot the run's first row lands in.
    pub(crate) slot: usize,
    /// Rows in the run.
    pub(crate) count: usize,
}

/// Split one layer's stored rows into their device slot runs.
/// A global layer addresses rows by absolute position, so its
/// rows are always one run. A windowed layer slots position
/// `p` at `p % ring` (the ring being `window + chunk_cap - 1`,
/// see [`ring_capacity`]), so a stored range is at most two
/// runs: the slots climb to the ring's end, wrap to zero, and
/// climb again, because the stored count never exceeds the
/// window and the window never exceeds the ring. This mapping
/// is the whole install/capture correctness story: the host
/// snapshot's rows are in absolute-position order, the device
/// ring is in slot order, and copying one order into the
/// other without this remap is the corruption the prefix-KV
/// foundation note names.
pub(crate) fn prefix_slot_runs(
    kind: &LayerKind,
    first_position: usize,
    rows: usize,
    ring: usize,
) -> Vec<SlotRun> {
    let mut runs: Vec<SlotRun> = Vec::new();
    for r in 0..rows {
        let position = first_position + r;
        let slot = match kind {
            LayerKind::Global => position,
            LayerKind::SlidingWindow => position % ring,
        };
        if let Some(last) = runs.last_mut() {
            if last.slot + last.count == slot {
                last.count += 1;
                continue;
            }
        }
        runs.push(SlotRun {
            row: r,
            slot,
            count: 1,
        });
    }
    runs
}

/// The prefix seam's off position, as a named refusal under
/// `step`: itak-kv's master switch is fail-closed (exact `1`
/// enables), and a caller that reaches a prefix method with
/// the switch off gets this refusal, never a silent no-op
/// that looks like a miss.
pub(crate) fn prefix_switch_refusal(step: &'static str) -> GlimmerError {
    GlimmerError::StepFailed {
        step,
        detail: format!(
            "the prefix store switch {} is not \"1\"; the prefix-KV seam is off \
             (itak-kv config, fail-closed) and no prefix work happens",
            itak_kv::ENABLE_ENV
        ),
    }
}

/// The prefix seam's KV-format guard: a snapshot moves KV
/// rows as f32, but a session built with
/// `WGPU_COMPUTE_KV_F16` stores its KV packed f16
/// ([`KvStorage::F16`], two values per u32 word). Reading
/// those buffers as f32 would reinterpret the packed words
/// at double offsets and write the result to the store as a
/// checksummed, valid-looking snapshot, poisoning later
/// sessions (including f32 ones); writing a snapshot's f32
/// rows into the f16 buffers would write twice the bytes at
/// f32 offsets. The store's snapshot format carries no
/// storage-format field and the seam does not convert, so
/// the only honest composition is a named refusal, decided
/// here as a pure predicate over the session's one uniform
/// storage format: `Some` of the `step` refusal when the
/// format is f16, `None` when the seam may proceed. Every
/// prefix method checks it BEFORE any byte moves and before
/// any session state is touched, so the refusal always
/// leaves the session exactly as it was. See
/// bench/prefix-f16-guard-2026-11-07.md.
pub(crate) fn prefix_storage_refusal(step: &'static str, storage: KvStorage) -> Option<GlimmerError> {
    match storage {
        KvStorage::F32 => None,
        KvStorage::F16 => Some(GlimmerError::StepFailed {
            step,
            detail: format!(
                "the session's KV storage is f16 ({}=1): prefix snapshots carry f32 \
                 rows and the prefix-KV seam does not convert between formats, so \
                 capturing or installing under f16 storage would corrupt the KV in \
                 both directions; run with {} unset or off to use the prefix store",
                crate::compute::KV_F16_ENV,
                crate::compute::KV_F16_ENV
            ),
        }),
    }
}

/// Validate a snapshot against a session's geometry, the
/// caller's required model fingerprint, and the session's
/// context capacity, returning the token count it would
/// install. Pure (no session state is touched), so an install
/// runs it BEFORE its reset: every refusal it can produce
/// leaves the session exactly as it was. Refusals are the
/// snapshot's own validation first (a self-disagreeing
/// snapshot is refused before it is compared to anything),
/// then geometry, then fingerprint, then the empty and
/// oversized positions.
pub(crate) fn validate_prefix_snapshot(
    cfg: &GlimmerConfig,
    expected_fingerprint: &str,
    snapshot: &itak_kv::KvSnapshot,
) -> Result<usize> {
    snapshot.validate().map_err(|e| GlimmerError::StepFailed {
        step: "prefix_install",
        detail: e.to_string(),
    })?;
    let expected = prefix_geometry(cfg);
    if snapshot.geometry != expected {
        return Err(GlimmerError::StepFailed {
            step: "prefix_install",
            detail: itak_kv::KvError::GeometryMismatch {
                detail: format!(
                    "snapshot geometry ({} layers, {} KV heads, head dim {}) differs from \
                     the session geometry ({} layers, {} KV heads, head dim {})",
                    snapshot.geometry.layers.len(),
                    snapshot.geometry.num_kv_heads,
                    snapshot.geometry.head_dim,
                    expected.layers.len(),
                    expected.num_kv_heads,
                    expected.head_dim,
                ),
            }
            .to_string(),
        });
    }
    if snapshot.model_fingerprint != expected_fingerprint {
        return Err(GlimmerError::StepFailed {
            step: "prefix_install",
            detail: itak_kv::KvError::FingerprintMismatch {
                expected: expected_fingerprint.to_string(),
                actual: snapshot.model_fingerprint.clone(),
            }
            .to_string(),
        });
    }
    if snapshot.token_count == 0 {
        return Err(GlimmerError::StepFailed {
            step: "prefix_install",
            detail: "snapshot covers zero tokens; an empty prefix installs nothing and \
                     is refused rather than resetting the session to no effect"
                .to_string(),
        });
    }
    if snapshot.token_count > cfg.context_length as usize {
        return Err(GlimmerError::StepFailed {
            step: "prefix_install",
            detail: format!(
                "snapshot covers {} tokens, past the session's context capacity of {} \
                 positions; the prefix can never have been produced by this model",
                snapshot.token_count, cfg.context_length
            ),
        });
    }
    Ok(snapshot.token_count)
}

/// Wrap a backend failure in the model's step-failure shape,
/// under the same step names the trait path reports, so a
/// refusal reads identically whichever path raised it.
pub(crate) fn we(error: WgpuError, step: &'static str) -> GlimmerError {
    GlimmerError::StepFailed {
        step,
        detail: error.to_string(),
    }
}

/// Fold one chunk's captures into a forward's accumulated
/// captures: each layer's rows concatenate in chunk order
/// (chunks run in position order), and layers stay in
/// ascending order because every chunk reports the same
/// ascending list.
pub(crate) fn merge_captures(acc: &mut Vec<LayerInputCapture>, chunk: Vec<LayerInputCapture>) {
    for capture in chunk {
        match acc.iter_mut().find(|c| c.layer == capture.layer) {
            Some(existing) => existing.rows.extend_from_slice(&capture.rows),
            None => acc.push(capture),
        }
    }
}
