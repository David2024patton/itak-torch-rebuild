    use super::*;

    #[test]
    fn contiguous_runs_group_only_true_runs() {
        assert_eq!(contiguous_runs(&[]), Vec::<(usize, usize)>::new());
        assert_eq!(contiguous_runs(&[0, 1, 2, 3]), vec![(0, 4)]);
        assert_eq!(
            contiguous_runs(&[0, 1, 4, 5, 9]),
            vec![(0, 2), (2, 2), (4, 1)]
        );
        assert_eq!(contiguous_runs(&[7]), vec![(0, 1)]);
    }

    #[test]
    fn reported_width_matches_the_cpu_helper() {
        assert_eq!(reported_width(24, 4), 6);
        assert_eq!(reported_width(24, 0), 24);
        assert_eq!(reported_width(25, 4), 6);
    }

    #[test]
    fn capped_rows_accepts_only_true_prefixes() {
        assert_eq!(capped_rows(16, 1), Some(1));
        assert_eq!(capped_rows(16, 2), Some(2));
        assert_eq!(capped_rows(16, 16), Some(16));
        assert_eq!(capped_rows(16, 0), None);
        assert_eq!(capped_rows(16, 17), None);
        assert_eq!(capped_rows(0, 1), None);
        assert_eq!(capped_rows(1, 1), Some(1));
    }

    #[test]
    fn session_config_default_is_the_documented_capacity() {
        assert_eq!(DflashSessionConfig::default().kv_capacity, 8192);
    }

    /// A minimal draft config for the capture wiring pins:
    /// three layers deep, block size 4, the fixture's shape
    /// discipline in miniature.
    fn capture_test_cfg() -> DflashConfig {
        DflashConfig {
            name: None,
            block_count: 3,
            context_length: 128,
            hidden: 256,
            ffn_hidden: 512,
            q_heads: 4,
            kv_heads: 2,
            key_length: 64,
            value_length: 64,
            rope_freq_base: 10_000.0,
            rms_eps: 1e-5,
            block_size: 4,
            target_layers: vec![0, 2],
            sliding_window: 3,
            sliding_pattern: vec![true, false, true],
            causal_attention: false,
            mask_token_id: 511,
            vocab_size: 512,
        }
    }

    /// The manifest's session section states the draft's
    /// own shape: kind, depth (the layer count), and block
    /// size first, then the target shape the draft serves.
    #[test]
    fn capture_session_pairs_state_the_draft_shape() {
        let pairs = DflashSession::capture_session_pairs(&capture_test_cfg(), 512, 256, 64);
        let expected: Vec<(String, String)> = [
            ("kind", "dflash"),
            ("depth", "3"),
            ("block_size", "4"),
            ("hidden", "256"),
            ("vocab", "512"),
            ("context_length", "128"),
            ("target_hidden", "256"),
            ("conditioning_width", "512"),
            ("kv_capacity", "64"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        assert_eq!(pairs, expected);
    }

    /// The exact calls the constructor and the block exit
    /// make, driven against a timing-mode accumulator (the
    /// resident path's pin, restated for the draft
    /// session): no manifest begins, the block record
    /// returns nothing, no capture rows exist, and the
    /// finish writes the timing report with NO capture
    /// sidecars beside it.
    #[test]
    fn capture_wiring_is_inert_in_timing_mode() {
        let dir = std::env::temp_dir().join(format!(
            "wgpu-compute-dflash-capture-timing-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("timing.csv");
        let manifest = RunManifest {
            session: DflashSession::capture_session_pairs(&capture_test_cfg(), 512, 256, 64),
            ..RunManifest::default()
        };
        let mut acc = DiagAccumulator::with_mode(Some(out.clone()), DiagMode::Timing);
        acc.begin_manifest(manifest);
        assert!(acc.manifest_json().is_none(), "timing begins no manifest");
        assert!(acc
            .record_forward(CaptureRecord::KIND_BLOCK, &[1.0, 2.0])
            .is_none());
        assert!(acc.record_spec_round(&[7, 8], 1).is_none());
        assert!(acc.capture_records().is_empty());
        assert!(acc.write_report(0));
        assert!(!crate::timestamps::manifest_sidecar_path(&out).exists());
        assert!(!crate::timestamps::capture_sidecar_path(&out).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same calls at capture level: the manifest
    /// begins with the draft's pairs inside it, and the
    /// block forward's logits land as one `block` record.
    #[test]
    fn capture_wiring_records_the_block_in_capture_mode() {
        let dir = std::env::temp_dir().join(format!(
            "wgpu-compute-dflash-capture-capture-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("capture.csv");
        let manifest = RunManifest {
            session: DflashSession::capture_session_pairs(&capture_test_cfg(), 512, 256, 64),
            ..RunManifest::default()
        };
        let mut acc = DiagAccumulator::with_mode(Some(out.clone()), DiagMode::Capture);
        acc.begin_manifest(manifest);
        let json = acc.manifest_json().expect("capture begins a manifest");
        assert!(json.contains("\"kind\":\"dflash\""), "manifest: {json}");
        assert!(json.contains("\"depth\":\"3\""), "manifest: {json}");
        assert!(json.contains("\"block_size\":\"4\""), "manifest: {json}");
        let record = acc
            .record_forward(CaptureRecord::KIND_BLOCK, &[0.0, 1.0, 0.5])
            .expect("capture records the block");
        assert_eq!(record.kind, CaptureRecord::KIND_BLOCK);
        assert_eq!(record.values, 3);
        assert_eq!(acc.capture_record_count(), 1);
        assert!(acc.write_report(0));
        let capture_text = std::fs::read_to_string(crate::timestamps::capture_sidecar_path(&out))
            .expect("capture sidecar written");
        let parsed =
            crate::timestamps::parse_capture_csv(&capture_text).expect("capture sidecar parses");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].kind, CaptureRecord::KIND_BLOCK);
        assert!(crate::timestamps::manifest_sidecar_path(&out).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The draft ladder's resolution, pinned against
    /// the shipped band table at the draft's own
    /// geometries. The Glimmer draft is hidden-6656
    /// like its target, so the shape representatives
    /// are the sweep's: attention (6656 out), FFN
    /// (19968 out), KV (256 out), and the head
    /// (202048 out, FFN class by relative geometry).
    /// `cands` resolves with the shipped bands and the
    /// given ceilings in [`proj_candidates`] order
    /// (mmv ceiling, small ceiling, chunked ceiling).
    fn cands(
        ceilings: (u32, u32, u32),
        family: MmvFamily,
        in_features: usize,
        out_rows: usize,
        batch: u32,
    ) -> Vec<ProjForm> {
        proj_candidates(
            &crate::compute::default_mmv_bands(),
            ceilings.0,
            ceilings.1,
            ceilings.2,
            family,
            in_features,
            out_rows,
            batch,
        )
    }

    const DRAFT_ATTN: (usize, usize) = (6656, 6656);
    const DRAFT_FFN: (usize, usize) = (6656, 19968);
    const DRAFT_KV: (usize, usize) = (6656, 256);
    const DRAFT_HEAD: (usize, usize) = (6656, 202048);

    #[test]
    fn draft_ladder_ships_open_at_default_ceilings() {
        // The shipped defaults since the 2026-11-06
        // flip (bench/baseline-session-2026-11-06.md
        // leg (d)): the MMV ceiling resolves to 16,
        // the small and chunked ceilings stay 1. At
        // those ceilings the ladder carries exactly the
        // band table's MMV admissions and nothing else.
        // The ceilings are read from the constants, so
        // this pins the shipped resolution itself, not
        // a copy of it.
        let defaults = (
            crate::compute::DEFAULT_MMV_MAX_ROWS,
            crate::compute::DEFAULT_SMALL_BATCH_MAX_ROWS,
            crate::compute::DEFAULT_CHUNKED_GEMV_MAX_ROWS,
        );
        assert_eq!(defaults, (16, 1, 1));
        // The draft head at the block batch routes to
        // K21 through the Q5_K FFN cell: the route the
        // baseline session's leg (e) priced at 10 ms a
        // round of draft time.
        assert_eq!(
            cands(defaults, MmvFamily::Q5K, DRAFT_HEAD.0, DRAFT_HEAD.1, 16),
            vec![ProjForm::Mmv]
        );
        // Measured in-band admissions across families.
        assert_eq!(
            cands(defaults, MmvFamily::Q4K, DRAFT_ATTN.0, DRAFT_ATTN.1, 7),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands(defaults, MmvFamily::Q6K, DRAFT_KV.0, DRAFT_KV.1, 12),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands(defaults, MmvFamily::Q5K, DRAFT_KV.0, DRAFT_KV.1, 16),
            vec![ProjForm::Mmv]
        );
        // The table's exclusions stay exclusions at the
        // shipped default: Q4_K and Q6_K admit nothing
        // at the block batch, the Q4_K FFN hole at
        // row 3 stays a hole, the Q5_K KV cell admits
        // only row 16, and single rows and past-band
        // batches stay the GEMV's.
        for family in [MmvFamily::Q4K, MmvFamily::Q6K] {
            for (inf, out) in [DRAFT_ATTN, DRAFT_FFN, DRAFT_KV] {
                assert_eq!(
                    cands(defaults, family, inf, out, 16),
                    Vec::<ProjForm>::new(),
                    "{family:?} in {inf} out {out} batch 16"
                );
            }
        }
        assert_eq!(
            cands(defaults, MmvFamily::Q4K, DRAFT_FFN.0, DRAFT_FFN.1, 3),
            Vec::<ProjForm>::new()
        );
        assert_eq!(
            cands(defaults, MmvFamily::Q5K, DRAFT_KV.0, DRAFT_KV.1, 12),
            Vec::<ProjForm>::new()
        );
        for family in [MmvFamily::Q4K, MmvFamily::Q5K, MmvFamily::Q6K] {
            for (inf, out) in [DRAFT_ATTN, DRAFT_FFN, DRAFT_KV, DRAFT_HEAD] {
                for batch in [1, 64] {
                    assert_eq!(
                        cands(defaults, family, inf, out, batch),
                        Vec::<ProjForm>::new(),
                        "{family:?} in {inf} out {out} batch {batch}"
                    );
                }
            }
        }
        // The explicit close still closes everything:
        // with every ceiling at 1 no rung applies at
        // any batch, so the GEMV form serves exactly as
        // the pre-ladder draft served.
        for family in [MmvFamily::Q4K, MmvFamily::Q5K, MmvFamily::Q6K] {
            for (inf, out) in [DRAFT_ATTN, DRAFT_FFN, DRAFT_KV, DRAFT_HEAD] {
                for batch in [2, 3, 7, 12, 16, 64] {
                    assert_eq!(
                        cands((1, 1, 1), family, inf, out, batch),
                        Vec::<ProjForm>::new(),
                        "{family:?} in {inf} out {out} batch {batch}"
                    );
                }
            }
        }
    }

    #[test]
    fn draft_head_routes_to_mmv_at_block_batch() {
        // The cost map's fattest dispatch: the Q5_K
        // head at the block's 16 rows, ceiling open.
        // The Q5_K cells admit 16 in every shape class
        // (attn 2-16, ffn 3-16, kv exactly 16), so the
        // head takes K21.
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q5K, DRAFT_HEAD.0, DRAFT_HEAD.1, 16),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q5K, DRAFT_ATTN.0, DRAFT_ATTN.1, 16),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q5K, DRAFT_KV.0, DRAFT_KV.1, 16),
            vec![ProjForm::Mmv]
        );
        // The Q5_K KV cell is exactly row 16: at 12
        // nothing routes.
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q5K, DRAFT_KV.0, DRAFT_KV.1, 12),
            Vec::<ProjForm>::new()
        );
        // The global gate still rules: ceiling 1
        // closes the head like everything else.
        assert_eq!(
            cands((1, 1, 1), MmvFamily::Q5K, DRAFT_HEAD.0, DRAFT_HEAD.1, 16),
            Vec::<ProjForm>::new()
        );
    }

    #[test]
    fn draft_block_batch_leaves_q4k_q6k_on_the_lower_ladder() {
        // At the block's 16 rows the shipped Q4_K and
        // Q6_K cells admit nothing (their measured
        // cells end at 12; the sweep never measured
        // MMV at 16, where MMQ served both arms), so
        // with the lower ceilings also closed the GEMV
        // form serves, and the exclusion is policy, not
        // a kernel limit (the kernels serve 16).
        for family in [MmvFamily::Q4K, MmvFamily::Q6K] {
            for (inf, out) in [DRAFT_ATTN, DRAFT_FFN, DRAFT_KV] {
                assert_eq!(
                    cands((16, 1, 1), family, inf, out, 16),
                    Vec::<ProjForm>::new(),
                    "{family:?} in {inf} out {out}"
                );
            }
        }
        // Inside the measured band they route: Q4_K
        // attention at 7, Q6_K attention and KV at 12.
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q4K, DRAFT_ATTN.0, DRAFT_ATTN.1, 7),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q6K, DRAFT_ATTN.0, DRAFT_ATTN.1, 12),
            vec![ProjForm::Mmv]
        );
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q6K, DRAFT_KV.0, DRAFT_KV.1, 12),
            vec![ProjForm::Mmv]
        );
        // The Q4_K FFN cell has a measured hole at
        // row 3 ("2,4-12"): 3 falls through, 4 routes.
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q4K, DRAFT_FFN.0, DRAFT_FFN.1, 3),
            Vec::<ProjForm>::new()
        );
        assert_eq!(
            cands((16, 1, 1), MmvFamily::Q4K, DRAFT_FFN.0, DRAFT_FFN.1, 4),
            vec![ProjForm::Mmv]
        );
    }

    #[test]
    fn draft_ladder_orders_rungs_and_bounds_the_lower_ones() {
        // All ceilings open: the order is MMV, then
        // K18, then chunked, and a batch the MMV cell
        // excludes still reaches the lower rungs.
        assert_eq!(
            cands((16, 16, 15), MmvFamily::Q5K, DRAFT_ATTN.0, DRAFT_ATTN.1, 7),
            vec![ProjForm::Mmv, ProjForm::Small, ProjForm::Chunked]
        );
        assert_eq!(
            cands((16, 16, 15), MmvFamily::Q4K, DRAFT_KV.0, DRAFT_KV.1, 12),
            vec![ProjForm::Small, ProjForm::Chunked]
        );
        // The chunked rung keeps the resident bound:
        // at 16 rows the matrix threshold owns the
        // ladder, so even a wide-open chunked ceiling
        // admits nothing there.
        assert_eq!(
            cands((16, 1, 64), MmvFamily::Q4K, DRAFT_KV.0, DRAFT_KV.1, 16),
            Vec::<ProjForm>::new()
        );
        // Single rows are the GEMV's at every setting.
        for family in [MmvFamily::Q4K, MmvFamily::Q5K, MmvFamily::Q6K] {
            assert_eq!(
                cands((16, 16, 64), family, DRAFT_ATTN.0, DRAFT_ATTN.1, 1),
                Vec::<ProjForm>::new()
            );
        }
    }
