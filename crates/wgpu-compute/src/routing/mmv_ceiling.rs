//! Wide-MMQ, small-batch, and MMV ceiling row-threshold resolvers.

/// Environment variable naming the wide-MMQ row threshold
/// override: the chunk row count at or past which the
/// session prefers the wide-tile double-buffered MMQ
/// products (K15/K16) over the standard ones (K13/K14).
/// Operational config, not a compiled constant: set it
/// past the batch cap (64) to take the wide form out of
/// the ladder entirely (the A/B control position the
/// prefill bench script uses), or lower it to widen the
/// wide form's reach. An unparsable value falls back to
/// [`DEFAULT_WIDE_MIN_ROWS`], with the fallback logged.
pub const WIDE_MIN_ROWS_ENV: &str = "WGPU_COMPUTE_MMQ_WIDE_MIN_ROWS";

/// The wide-MMQ row threshold when the environment does
/// not override it: past the chunk cap, so the wide form
/// is OUT of the ladder by default. The server proof of
/// 2026-11-04 (bench/mmq-wide-tile-2026-11-03.md) found
/// the wide kernels numerically correct but about 3.5x
/// slower per tensor than the standard MMQ, and the wide
/// ladder hung the real session outright (GPU context
/// lost). The standard MMQ is the shipping position; the
/// wide form stays in the tree for future work and can be
/// opted into with the env override.
pub const DEFAULT_WIDE_MIN_ROWS: u32 = 65;

/// Resolve the wide-MMQ row threshold from the raw
/// environment value: a plain u32, or the default when
/// unset or unparsable.
pub(crate) fn resolve_wide_min_rows(raw: Option<&str>) -> u32 {
    match raw {
        Some(s) => s.trim().parse::<u32>().unwrap_or(DEFAULT_WIDE_MIN_ROWS),
        None => DEFAULT_WIDE_MIN_ROWS,
    }
}

/// Environment variable naming the small-batch product
/// threshold override: the largest batch row count at
/// which the session prefers the small-batch products
/// (K18) over the GEMV forms, inside the band from 2
/// rows up. Operational config, not a compiled
/// constant: set it to 15 or 16 to enable K18 across
/// its measured band (the kernel itself refuses past
/// [`crate::kernels::k18_small_batch::SMALL_MAX_BATCH`]),
/// or leave it at the default to keep K18 out of the
/// ladder entirely. An unparsable value falls back to
/// [`DEFAULT_SMALL_BATCH_MAX_ROWS`], with the fallback
/// logged at construction.
pub const SMALL_BATCH_MAX_ROWS_ENV: &str = "WGPU_COMPUTE_SMALL_BATCH_MAX_ROWS";

/// The small-batch row threshold when the environment
/// does not override it: 1, which is OFF, since the
/// ladder only routes batches of 2 or more rows to
/// K18. The shipped default follows the wide-MMQ
/// precedent: an unproven kernel does not enter the
/// ladder by default. The server proof that can move
/// this value is sequenced in
/// bench/small-batch-2026-11-04.md.
pub const DEFAULT_SMALL_BATCH_MAX_ROWS: u32 = 1;

/// Resolve the small-batch row threshold from the raw
/// environment value: a plain u32, or the default when
/// unset or unparsable.
pub(crate) fn resolve_small_batch_max_rows(raw: Option<&str>) -> u32 {
    match raw {
        Some(s) => s
            .trim()
            .parse::<u32>()
            .unwrap_or(DEFAULT_SMALL_BATCH_MAX_ROWS),
        None => DEFAULT_SMALL_BATCH_MAX_ROWS,
    }
}

/// Environment variable naming the register-streaming
/// small-batch (MMV) threshold override: the largest
/// batch row count at which the session prefers the
/// register-streaming products (K19 for Q4_K, K20
/// for Q6_K, K21 for Q5_K) over the K18 and GEMV
/// forms, inside the band
/// from 2 rows up. Operational config, not a compiled
/// constant: the shipped default (16) enables the MMV
/// forms across their band (each kernel itself refuses
/// past its cap); set it to 1 to keep them out of the
/// ladder entirely, or to any value in between to clip
/// the band from above. The ceiling is only
/// the outer gate: the band routing table below
/// ([`MmvBands`]) narrows it per family and shape to
/// the cells the 2026-11-06 sweep measured as wins.
/// An unparsable value falls back to the closed
/// ceiling ([`MMV_MAX_ROWS_FALLBACK`]), never to the
/// shipped default, with the resolved value logged at
/// construction.
pub const MMV_MAX_ROWS_ENV: &str = "WGPU_COMPUTE_MMV_MAX_ROWS";

/// The MMV row threshold when the environment does not
/// override it: 16, the kernels' full band, so the MMV
/// forms are in the ladder wherever the band table
/// admits the batch. This default shipped at 1 (OFF:
/// the ladder only routes batches of 2 or more rows)
/// under the wide-MMQ and K18 precedent, that an
/// unproven kernel does not enter the ladder by
/// default. The server proofs sequenced in
/// bench/mmv-prototype-2026-11-05.md (Q4_K),
/// bench/mmv-q6k-2026-11-05.md (Q6_K) and
/// bench/mmv-q5k-2026-11-05.md (Q5_K), then the band
/// table of bench/mmv-band-routing-2026-11-06.md,
/// discharged that burden, and the baseline session's
/// card protocol (bench/baseline-session-2026-11-06.md
/// leg (d)) passed at this ceiling at both depths with
/// identity, golden, and byte-identical streams in
/// every arm; the default moved to 16 on 2026-11-06.
/// Rollback is one env value:
/// `WGPU_COMPUTE_MMV_MAX_ROWS=1` restores the pre-flip
/// ladder exactly.
pub const DEFAULT_MMV_MAX_ROWS: u32 = 16;

/// The MMV ceiling a present but unparsable env value
/// resolves to: 1, closed. The fallback is deliberately
/// NOT the shipped default: a typo in the environment
/// must never widen routing, so the malformed case
/// keeps the fail-closed value it resolved to before
/// the default moved.
const MMV_MAX_ROWS_FALLBACK: u32 = 1;

/// Resolve the MMV row threshold from the raw
/// environment value: a plain u32; the shipped default
/// when unset; the closed fallback when present but
/// unparsable. Production resolution goes through
/// [`resolve_mmv_max_rows_with_profile`]; this is the
/// tests' handle on the env layer alone.
#[cfg(test)]
pub(crate) fn resolve_mmv_max_rows(raw: Option<&str>) -> u32 {
    resolve_mmv_max_rows_with_profile(raw, None)
}

/// Resolve the MMV row threshold with the calibration
/// profile's layer in its precedence place: an env
/// value, when present, decides on its own (a present
/// but unparsable value still falls to the closed
/// fallback, never to the profile: a typo must not
/// widen routing through any layer); with the env
/// unset, the loaded profile's ceiling applies when
/// it states one; only then the shipped default.
pub(crate) fn resolve_mmv_max_rows_with_profile(raw: Option<&str>, profile_ceiling: Option<u32>) -> u32 {
    match raw {
        Some(s) => s.trim().parse::<u32>().unwrap_or(MMV_MAX_ROWS_FALLBACK),
        None => profile_ceiling.unwrap_or(DEFAULT_MMV_MAX_ROWS),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_min_rows_resolution() {
        // Unset: the default.
        assert_eq!(resolve_wide_min_rows(None), DEFAULT_WIDE_MIN_ROWS);
        // Plain values pass through, including the two
        // bench positions: 1 (wide everywhere the matrix
        // path runs) and 65 (past the batch cap: wide out
        // of the ladder, the A/B control).
        assert_eq!(resolve_wide_min_rows(Some("1")), 1);
        assert_eq!(resolve_wide_min_rows(Some("65")), 65);
        assert_eq!(resolve_wide_min_rows(Some(" 48 ")), 48);
        // Unparsable values fall back to the default rather
        // than failing backend construction.
        assert_eq!(resolve_wide_min_rows(Some("wide")), DEFAULT_WIDE_MIN_ROWS);
        assert_eq!(resolve_wide_min_rows(Some("")), DEFAULT_WIDE_MIN_ROWS);
        assert_eq!(resolve_wide_min_rows(Some("-3")), DEFAULT_WIDE_MIN_ROWS);
    }
    #[test]
    fn small_batch_max_rows_resolution() {
        // Unset: the default, which is off (1 routes
        // nothing, since the ladder's band starts at 2).
        assert_eq!(
            resolve_small_batch_max_rows(None),
            DEFAULT_SMALL_BATCH_MAX_ROWS
        );
        assert_eq!(DEFAULT_SMALL_BATCH_MAX_ROWS, 1);
        // Plain values pass through, including the
        // proof positions: 15 (the routed band under
        // GEMM_MIN_ROWS) and 16 (the kernel's full
        // band).
        assert_eq!(resolve_small_batch_max_rows(Some("15")), 15);
        assert_eq!(resolve_small_batch_max_rows(Some("16")), 16);
        assert_eq!(resolve_small_batch_max_rows(Some(" 0 ")), 0);
        // Unparsable values fall back to the default
        // rather than failing backend construction.
        assert_eq!(
            resolve_small_batch_max_rows(Some("small")),
            DEFAULT_SMALL_BATCH_MAX_ROWS
        );
        assert_eq!(
            resolve_small_batch_max_rows(Some("")),
            DEFAULT_SMALL_BATCH_MAX_ROWS
        );
        assert_eq!(
            resolve_small_batch_max_rows(Some("-2")),
            DEFAULT_SMALL_BATCH_MAX_ROWS
        );
    }
    #[test]
    fn mmv_max_rows_resolution() {
        // Unset: the shipped default, 16, the kernels'
        // full band. The default moved from 1 (off) to
        // 16 on the baseline session's card verdict
        // (bench/baseline-session-2026-11-06.md leg
        // (d): cap 16 beat the unset control at both
        // depths, 21.73 vs 17.39 and 16.33 vs 10.14,
        // with identity and golden green in every arm).
        assert_eq!(resolve_mmv_max_rows(None), DEFAULT_MMV_MAX_ROWS);
        assert_eq!(DEFAULT_MMV_MAX_ROWS, 16);
        // Plain values pass through, including the
        // proof positions: 15 (the routed band under
        // GEMM_MIN_ROWS) and 16 (the kernels' full
        // band). The explicit close still closes: a set
        // "1" wins over the shipped default.
        assert_eq!(resolve_mmv_max_rows(Some("1")), 1);
        assert_eq!(resolve_mmv_max_rows(Some("15")), 15);
        assert_eq!(resolve_mmv_max_rows(Some("16")), 16);
        assert_eq!(resolve_mmv_max_rows(Some(" 0 ")), 0);
        // Unparsable values fall back to the CLOSED
        // ceiling, not the shipped default, rather than
        // failing backend construction: a typo in the
        // env must never widen routing. This is the
        // fail-closed behavior the malformed case had
        // before the default moved, kept deliberately.
        assert_eq!(MMV_MAX_ROWS_FALLBACK, 1);
        assert_eq!(resolve_mmv_max_rows(Some("mmv")), MMV_MAX_ROWS_FALLBACK);
        assert_eq!(resolve_mmv_max_rows(Some("")), MMV_MAX_ROWS_FALLBACK);
        assert_eq!(resolve_mmv_max_rows(Some("-2")), MMV_MAX_ROWS_FALLBACK);
    }
}
