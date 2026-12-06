    use super::*;
    use super::plan::*;
    use super::prefix::*;
    use super::routing::*;
    use muse_glimmer::PatternSource;

    #[test]
    fn defers_readback_only_before_the_final_chunk() {
        // The pipelining contract, pinned: a single-chunk
        // forward (every decode step, and any prompt under
        // the cap) never defers; its only chunk carries the
        // return value.
        assert!(!defers_readback(0, 1));
        // Two chunks (the resident test's 70-token prompt
        // at the 64-row cap): the first defers, the second
        // reads back.
        assert!(defers_readback(0, 2));
        assert!(!defers_readback(1, 2));
        // The profiled shape (1,022 tokens at the 64-row
        // cap): sixteen chunks, the first fifteen defer.
        assert!(defers_readback(0, 16));
        assert!(defers_readback(14, 16));
        assert!(!defers_readback(15, 16));
    }

    #[test]
    fn pow2_chunks_decompose_the_verify_band() {
        // The exact decompositions the chunked GEMV form
        // dispatches at, largest power of two first.
        assert_eq!(pow2_chunks(2), vec![(0, 2)]);
        assert_eq!(pow2_chunks(3), vec![(0, 2), (2, 1)]);
        assert_eq!(pow2_chunks(4), vec![(0, 4)]);
        assert_eq!(pow2_chunks(5), vec![(0, 4), (4, 1)]);
        assert_eq!(pow2_chunks(6), vec![(0, 4), (4, 2)]);
        assert_eq!(pow2_chunks(7), vec![(0, 4), (4, 2), (6, 1)]);
        assert_eq!(pow2_chunks(8), vec![(0, 8)]);
        assert_eq!(pow2_chunks(15), vec![(0, 8), (8, 4), (12, 2), (14, 1)]);
    }

    #[test]
    fn pow2_chunks_cover_any_batch_contiguously() {
        for batch in 1..=64u32 {
            let chunks = pow2_chunks(batch);
            let covered: u32 = chunks.iter().map(|&(_, len)| len).sum();
            assert_eq!(covered, batch, "batch {batch} must be covered exactly");
            let mut next = 0;
            for &(start, len) in &chunks {
                assert_eq!(start, next, "batch {batch} chunks must be contiguous");
                assert!(
                    len.is_power_of_two(),
                    "batch {batch} chunk {len} is not a power of two"
                );
                next += len;
            }
        }
    }

    #[test]
    fn chunk_cap_resolution_takes_valid_counts() {
        assert_eq!(resolve_chunk_rows(None), DEFAULT_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some("1")), 1);
        assert_eq!(resolve_chunk_rows(Some("32")), 32);
        assert_eq!(resolve_chunk_rows(Some("64")), MAX_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some(" 16 ")), 16);
    }

    #[test]
    fn chunk_cap_resolution_falls_back_by_name() {
        // Unparsable, empty, zero, and past the structural
        // ceiling all land on the default, never on a cap the
        // ring algebra was not built around.
        assert_eq!(resolve_chunk_rows(Some("abc")), DEFAULT_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some("")), DEFAULT_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some("0")), DEFAULT_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some("65")), DEFAULT_CHUNK_ROWS);
        assert_eq!(resolve_chunk_rows(Some("-4")), DEFAULT_CHUNK_ROWS);
    }

    #[test]
    fn chunk_rows_hold_the_cap_at_any_remainder() {
        assert_eq!(chunk_rows_for(64, 200), 64);
        assert_eq!(chunk_rows_for(64, 64), 64);
        assert_eq!(chunk_rows_for(64, 6), 6);
        assert_eq!(chunk_rows_for(64, 1), 1);
        // A lowered cap is honored exactly, including the
        // decode-shaped remainder of one.
        assert_eq!(chunk_rows_for(32, 200), 32);
        assert_eq!(chunk_rows_for(32, 1), 1);
        // The cap is the only sizing input: no stored-count
        // term exists anymore, so a chunk deep in a long
        // context sizes exactly like the first chunk. (The
        // two-pass budget this replaced shrank a 64-row chunk
        // to 4 rows at the full 131,072 context.)
        assert_eq!(chunk_rows_for(DEFAULT_CHUNK_ROWS, 1024), 64);
    }

    #[test]
    fn ring_capacity_is_window_plus_cap_headroom() {
        let mut cfg = GlimmerConfig {
            name: None,
            block_count: 1,
            context_length: 131_072,
            hidden: 6656,
            ffn_hidden: 19_968,
            q_heads: 32,
            kv_heads: 2,
            key_length: 128,
            value_length: 128,
            rope_freq_base: 500_000.0,
            rope_freq_base_swa: 500_000.0,
            rms_eps: 1e-5,
            sliding_window: 2048,
            logit_softcap: 20.0,
            logit_scale: 0.196_116_13,
            vocab_size: 202_048,
            layers: vec![LayerKind::SlidingWindow],
            pattern_source: PatternSource::MeasuredFallback,
        };
        // The recorded Glimmer geometry: window 2048, cap 64,
        // ring 2111 (the profile note's ring figure).
        assert_eq!(ring_capacity(&cfg, 64), 2111);
        assert_eq!(ring_capacity(&cfg, 32), 2079);
        assert_eq!(ring_capacity(&cfg, 1), 2048);
        cfg.sliding_window = 4;
        assert_eq!(ring_capacity(&cfg, 64), 67);
    }

    #[test]
    fn geometry_refusal_names_zero_window_ring_and_chunk_cap() {
        // Usable geometry passes: the recorded Glimmer
        // window at the default cap, and a global-only
        // config at any window value.
        let mut cfg = prefix_cfg();
        assert!(geometry_refusal(&cfg, 64).is_none());
        // A zero chunk cap refuses by name.
        let refusal = geometry_refusal(&cfg, 0).expect("a zero chunk cap must refuse");
        assert!(
            format!("{refusal}").contains("chunk cap is zero"),
            "refusal must name the chunk cap: {refusal}"
        );
        // A zero sliding window on a windowed layer refuses
        // by name.
        cfg.sliding_window = 0;
        let refusal = geometry_refusal(&cfg, 64).expect("a zero window must refuse");
        assert!(
            format!("{refusal}").contains("sliding window is zero"),
            "refusal must name the window: {refusal}"
        );
        // The same zero window on a global-only config is
        // not geometry any helper divides by, so it passes.
        cfg.layers = vec![LayerKind::Global, LayerKind::Global];
        assert!(geometry_refusal(&cfg, 64).is_none());
    }

    /// A small config for the prefix seam's pure tests: two
    /// layers (one sliding at window 4, one global), KV width
    /// 2 heads x 3 = 6 floats, context 256.
    fn prefix_cfg() -> GlimmerConfig {
        GlimmerConfig {
            name: None,
            block_count: 2,
            context_length: 256,
            hidden: 512,
            ffn_hidden: 1024,
            q_heads: 32,
            kv_heads: 2,
            key_length: 3,
            value_length: 3,
            rope_freq_base: 500_000.0,
            rope_freq_base_swa: 500_000.0,
            rms_eps: 1e-5,
            sliding_window: 4,
            logit_softcap: 20.0,
            logit_scale: 0.196_116_13,
            vocab_size: 1024,
            layers: vec![LayerKind::SlidingWindow, LayerKind::Global],
            pattern_source: PatternSource::MeasuredFallback,
        }
    }

    /// A self-consistent snapshot over `prefix_cfg`'s geometry
    /// (or `geometry` when given) covering `tokens` positions.
    fn prefix_snapshot(
        tokens: usize,
        geometry: Option<itak_kv::KvGeometry>,
        fingerprint: &str,
    ) -> itak_kv::KvSnapshot {
        let geometry = geometry.unwrap_or_else(|| prefix_geometry(&prefix_cfg()));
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
                    keys: vec![0.25; rows * row],
                    values: vec![-0.5; rows * row],
                }
            })
            .collect();
        itak_kv::KvSnapshot {
            geometry,
            model_fingerprint: fingerprint.to_string(),
            token_count: tokens,
            layers,
        }
    }

    #[test]
    fn prefix_visible_range_is_the_snapshot_rule() {
        // Global layers store everything from position zero.
        assert_eq!(prefix_visible_range(&LayerKind::Global, 4, 0), (0, 0));
        assert_eq!(prefix_visible_range(&LayerKind::Global, 4, 70), (0, 70));
        // Windowed layers store the last `window` rows, tagged
        // with the first stored row's absolute position.
        assert_eq!(
            prefix_visible_range(&LayerKind::SlidingWindow, 4, 3),
            (0, 3)
        );
        assert_eq!(
            prefix_visible_range(&LayerKind::SlidingWindow, 4, 4),
            (0, 4)
        );
        assert_eq!(
            prefix_visible_range(&LayerKind::SlidingWindow, 4, 70),
            (66, 4)
        );
    }

    #[test]
    fn prefix_slot_runs_remap_the_windowed_ring() {
        // Global: absolute addressing is one run, always.
        assert_eq!(
            prefix_slot_runs(&LayerKind::Global, 0, 70, 67),
            vec![SlotRun {
                row: 0,
                slot: 0,
                count: 70
            }]
        );
        // Windowed, no wrap: positions 10..14 at ring 67.
        assert_eq!(
            prefix_slot_runs(&LayerKind::SlidingWindow, 10, 4, 67),
            vec![SlotRun {
                row: 0,
                slot: 10,
                count: 4
            }]
        );
        // Windowed, the corruption case: a 70-token prefix at
        // window 4 and ring 67 stores positions 66..70, whose
        // slots wrap the ring end (66, 0, 1, 2). A naive slot
        // order copy would put row 66 at slot 0; the runs put
        // it at slot 66, alone, then the wrapped run at 0.
        assert_eq!(
            prefix_slot_runs(&LayerKind::SlidingWindow, 66, 4, 67),
            vec![
                SlotRun {
                    row: 0,
                    slot: 66,
                    count: 1
                },
                SlotRun {
                    row: 1,
                    slot: 0,
                    count: 3
                },
            ]
        );
        // Every windowed stored range at any position is at
        // most two runs and covers its rows exactly, for any
        // ring the chunk caps can produce.
        for cap in [1usize, 4, 32, 64] {
            let ring = 4 + cap - 1;
            for position in 0..300usize {
                let (first, rows) = prefix_visible_range(&LayerKind::SlidingWindow, 4, position);
                let runs = prefix_slot_runs(&LayerKind::SlidingWindow, first, rows, ring);
                assert!(runs.len() <= 2, "cap {cap} position {position}: {runs:?}");
                assert_eq!(
                    runs.iter().map(|r| r.count).sum::<usize>(),
                    rows,
                    "cap {cap} position {position}"
                );
                // Slots are exactly the positions' slots, in
                // position order.
                let slots: Vec<usize> = runs
                    .iter()
                    .flat_map(|r| (0..r.count).map(move |i| r.slot + i))
                    .collect();
                let want: Vec<usize> = (first..first + rows).map(|p| p % ring).collect();
                assert_eq!(slots, want, "cap {cap} position {position}");
            }
        }
    }

    #[test]
    fn prefix_geometry_comes_from_the_config() {
        let geometry = prefix_geometry(&prefix_cfg());
        assert_eq!(
            geometry.layers,
            vec![
                attention::LayerKind::Windowed { window: 4 },
                attention::LayerKind::Global,
            ]
        );
        assert_eq!(geometry.num_kv_heads, 2);
        assert_eq!(geometry.head_dim, 3);
        assert_eq!(geometry.row_floats(), 6);
    }

    #[test]
    fn validate_prefix_snapshot_accepts_and_refuses_by_name() {
        let cfg = prefix_cfg();
        let snapshot = prefix_snapshot(10, None, "model-a");
        assert_eq!(
            validate_prefix_snapshot(&cfg, "model-a", &snapshot).expect("valid snapshot"),
            10
        );
        // Fingerprint mismatch refuses and names both sides.
        let err = validate_prefix_snapshot(&cfg, "model-b", &snapshot)
            .expect_err("fingerprint mismatch must refuse");
        assert!(err.to_string().contains("fingerprint"), "{err}");
        // A self-consistent foreign geometry refuses as a
        // geometry mismatch (head dim 9 instead of 3).
        let foreign = itak_kv::KvGeometry {
            layers: vec![
                attention::LayerKind::Windowed { window: 4 },
                attention::LayerKind::Global,
            ],
            num_kv_heads: 2,
            head_dim: 9,
        };
        let snapshot = prefix_snapshot(10, Some(foreign), "model-a");
        let err = validate_prefix_snapshot(&cfg, "model-a", &snapshot)
            .expect_err("foreign geometry must refuse");
        assert!(err.to_string().contains("geometry"), "{err}");
        // Oversized: 300 tokens against a 256-position context.
        let snapshot = prefix_snapshot(300, None, "model-a");
        let err = validate_prefix_snapshot(&cfg, "model-a", &snapshot)
            .expect_err("past the context capacity must refuse");
        assert!(err.to_string().contains("context capacity"), "{err}");
        // Empty refuses.
        let snapshot = prefix_snapshot(0, None, "model-a");
        let err = validate_prefix_snapshot(&cfg, "model-a", &snapshot)
            .expect_err("an empty prefix must refuse");
        assert!(err.to_string().contains("zero tokens"), "{err}");
        // A self-disagreeing snapshot (a layer's rows cut
        // short) refuses in its own validation, before any
        // comparison.
        let mut snapshot = prefix_snapshot(10, None, "model-a");
        snapshot.layers[1].keys.truncate(4);
        let err = validate_prefix_snapshot(&cfg, "model-a", &snapshot)
            .expect_err("an inconsistent snapshot must refuse");
        assert!(err.to_string().contains("inconsistent"), "{err}");
    }

    #[test]
    fn prefix_storage_refusal_gates_the_f16_composition() {
        // f32 storage: the seam may proceed, under every
        // prefix step name.
        for step in ["prefix_capture", "prefix_install", "prefix_store"] {
            assert!(
                prefix_storage_refusal(step, KvStorage::F32).is_none(),
                "f32 storage must not refuse under {step}"
            );
        }
        // f16 storage: a named refusal under the caller's own
        // step, stating the cause (f16 storage), the switch
        // that selected it, and the remedy (run with the
        // switch unset or off).
        for step in ["prefix_capture", "prefix_install", "prefix_store"] {
            let err = prefix_storage_refusal(step, KvStorage::F16)
                .expect("f16 storage must refuse the prefix seam");
            let GlimmerError::StepFailed { step: got, detail } = err else {
                panic!("the storage refusal is a step failure, got {err:?}");
            };
            assert_eq!(got, step);
            assert!(detail.contains("f16"), "{detail}");
            assert!(
                detail.contains(crate::compute::KV_F16_ENV),
                "the refusal names the selecting switch: {detail}"
            );
            assert!(
                detail.contains("unset or off"),
                "the refusal names the remedy: {detail}"
            );
        }
    }

    /// The resident fixture's layer shape: full QKV+gate
    /// batch, fused gate, paired FFN, chained norms.
    fn fixture_shape(first: bool) -> LayerFusionShape {
        LayerFusionShape {
            batched: true,
            full_batch_gate: true,
            gate_fused: true,
            ffn_paired: true,
            chained: true,
            first,
        }
    }

    #[test]
    fn dispatch_count_fixture_layers_match_the_resident_pin() {
        // Every projection at one dispatch (the GEMV and
        // GEMM forms quantize nothing, so no stage has a
        // share): layer 0 records 9 and each later layer 8,
        // the per-layer counts the resident session test's
        // 51-per-chunk pin is built from (gather + 9 + 5 x 8
        // + head).
        let one = [1; 8];
        assert_eq!(layer_dispatch_count(fixture_shape(true), one, 0), 9);
        assert_eq!(layer_dispatch_count(fixture_shape(false), one, 0), 8);
    }

    #[test]
    fn dispatch_count_sharing_is_neutral_on_full_batch_layers() {
        // A full-batch paired layer at MMQ rows: the batch
        // is the attention stage's only h projection and
        // the pair is the FFN stage's only one, so each
        // stage already had exactly one quantize. Sharing
        // moves those two quantizes off the products and
        // onto the layer (products 1, shared 1 per stage)
        // and the total does not move: quantize-once costs
        // nothing where there was no duplication.
        // Slots: Q(batch), K, V, gate, output (gated, own
        // quantize), FFN gate (pair), FFN up, FFN down
        // (SwiGLU, own quantize).
        let own = [2, 1, 1, 1, 2, 2, 1, 2];
        let shared = [1, 1, 1, 1, 2, 1, 1, 2];
        assert_eq!(layer_dispatch_count(fixture_shape(true), own, 0), 13);
        assert_eq!(layer_dispatch_count(fixture_shape(true), shared, 2), 13);
        assert_eq!(layer_dispatch_count(fixture_shape(false), shared, 2), 12);
    }

    #[test]
    fn dispatch_count_partial_batch_layer_drops_the_v_quantize() {
        // A partial batch (Q6_K V, the real model's other
        // layer class): the batch and the separate V both
        // quantized the attention stage's h. Sharing drops
        // exactly one dispatch per layer.
        let shape = LayerFusionShape {
            batched: true,
            full_batch_gate: false,
            gate_fused: true,
            ffn_paired: true,
            chained: true,
            first: true,
        };
        // Slots: batch, K (absent), V, gate (absent, rides
        // the batch), output, pair, up (absent), down.
        let own = [2, 1, 2, 1, 2, 2, 1, 2];
        let shared = [1, 1, 1, 1, 2, 1, 1, 2];
        assert_eq!(layer_dispatch_count(shape, own, 0), 15);
        assert_eq!(layer_dispatch_count(shape, shared, 2), 14);
    }

    #[test]
    fn dispatch_count_mixed_layer_shares_both_stages() {
        // Partial batch and an unpaired FFN (Q6_K up): the
        // attention stage shares across batch + V and the
        // FFN stage across gate + up, one dispatch saved
        // per stage. These are the per-layer counts the
        // mixed resident test's chunk pin (93) is built
        // from: 16 for layer 0, 15 for each later layer.
        let shape = LayerFusionShape {
            batched: true,
            full_batch_gate: false,
            gate_fused: true,
            ffn_paired: false,
            chained: true,
            first: true,
        };
        let own = [2, 1, 2, 1, 2, 2, 2, 2];
        let shared = [1, 1, 1, 1, 2, 1, 1, 2];
        assert_eq!(layer_dispatch_count(shape, own, 0), 18);
        assert_eq!(layer_dispatch_count(shape, shared, 2), 16);
        let later = LayerFusionShape {
            first: false,
            ..shape
        };
        assert_eq!(layer_dispatch_count(later, shared, 2), 15);
    }

    #[test]
    fn dispatch_count_unbatched_layer_shares_across_qkv_and_gate() {
        // No batch at all: Q, K, V, and the separate gate
        // projection all read the attention stage's h, and
        // an unpaired FFN reads the FFN stage's h twice.
        // Sharing drops three dispatches in the attention
        // stage and one in the FFN stage.
        let shape = LayerFusionShape {
            batched: false,
            full_batch_gate: false,
            gate_fused: false,
            ffn_paired: false,
            chained: true,
            first: true,
        };
        let own = [2, 2, 2, 2, 2, 2, 2, 2];
        let shared = [1, 1, 1, 1, 2, 1, 1, 2];
        assert_eq!(layer_dispatch_count(shape, own, 0), 23);
        assert_eq!(layer_dispatch_count(shape, shared, 2), 19);
    }

    #[test]
    fn mmv_band_never_admits_batch_one_so_the_batch_one_head_stays_k3() {
        // The band half of the head-routing gate,
        // pinned at its floor: the standard head runs
        // at batch 1 (hardcoded at its site) and a
        // block chunk can too. At no resolved threshold
        // does the band admit a single row, so
        // try_mmv_q5k_finish returns None there without
        // preparing anything and the site prepares the
        // K3 fused call: batch-1 heads stay K3 by
        // construction, at every configuration, which
        // is what keeps decode on the shipped
        // composition. The combined gate
        // (k21f_head_admits) inherits the floor even
        // with the head switch on.
        for max_rows in [1, 2, 16, 64, u32::MAX] {
            assert!(
                !mmv_band_admits(max_rows, 1),
                "batch 1 must stay on the K3 fused head at threshold {max_rows}"
            );
            assert!(!k21f_head_admits(true, max_rows, 1));
        }
        assert!(!mmv_band_admits(16, 0));
    }

    #[test]
    fn mmv_band_admits_the_block_batch_only_when_the_gate_is_open() {
        // The band half's arithmetic, the spec block
        // case at 16 rows: a threshold of 1 admits
        // nothing (the block head then prepares K3,
        // exactly the pre-routing composition); opening
        // the shared gate to the kernel band's top (16)
        // admits the block batch and the band floor; a
        // threshold below the batch, or a batch past
        // the threshold, closes the band again (and a
        // batch past the kernel band itself, admitted
        // by an over-wide threshold, is refused by the
        // prepare and falls back at the site). The
        // shipped ceiling default is 16 since the
        // 2026-11-06 flip; the head route no longer
        // follows from this half alone (see
        // k21f_head_gate_requires_both_halves).
        assert!(!mmv_band_admits(1, 16));
        assert!(mmv_band_admits(16, 16));
        assert!(mmv_band_admits(16, 2));
        assert!(!mmv_band_admits(8, 16));
        assert!(!mmv_band_admits(16, 17));
    }

    #[test]
    fn k21f_head_gate_requires_both_halves() {
        // The guard (bench/k21f-default-guard-2026-11-07.md):
        // the head route prepares K21F only when the
        // route's own switch is on AND the shared band
        // admits the batch. The switch's DEFAULT moved
        // back to on with the default flip
        // (bench/k21f-default-flip-2026-11-07.md) after
        // the wave18 retest met the guard's reopen
        // criterion (bench/k21f-retest-2026-11-07.md);
        // the combined gate itself is unchanged.
        //
        // Switch off (the explicit
        // WGPU_COMPUTE_K21F_HEAD=0 rollback, or a
        // fail-closed unrecognized value): even at the
        // shipped ceiling of 16 the block batch is NOT
        // admitted and the block head stays on the K3
        // fused call. The shared ceiling being open
        // never opens the head route on its own; the
        // switch position is always consulted.
        assert!(!k21f_head_admits(false, 16, 16));
        assert!(!k21f_head_admits(false, 16, 2));
        assert!(!k21f_head_admits(false, u32::MAX, 16));
        // Switch on (the shipped default position:
        // unset or "1"; the resolver half is pinned in
        // compute::k21f_head_switch_resolution): the
        // band half governs, so the block batch and the
        // band floor are admitted at the shipped
        // ceiling, and a closed ceiling still refuses
        // every batch.
        assert!(k21f_head_admits(true, 16, 16));
        assert!(k21f_head_admits(true, 16, 2));
        assert!(!k21f_head_admits(true, 1, 16));
        assert!(!k21f_head_admits(true, 8, 16));
    }
