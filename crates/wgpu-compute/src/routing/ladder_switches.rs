//! Chunked-GEMV and K22 MMQ ladder switches.

/// Environment variable naming the chunked-GEMV row
/// threshold override: the largest batch row count at
/// which the session serves a plain projection as
/// several windowed GEMV dispatches at power-of-two row
/// counts (the chunked form) instead of one GEMV dispatch
/// at the batch's own count, inside the band from 2 rows
/// up to below the matrix threshold. Operational config,
/// not a compiled constant: set it to 15 to enable the
/// chunked form across the whole speculative verify band,
/// or leave it at the default to keep the ladder's GEMV
/// rung exactly as shipped. An unparsable value falls
/// back to [`DEFAULT_CHUNKED_GEMV_MAX_ROWS`], with the
/// fallback logged at construction.
pub const CHUNKED_GEMV_MAX_ROWS_ENV: &str = "WGPU_COMPUTE_CHUNKED_GEMV_MAX_ROWS";

/// The chunked-GEMV row threshold when the environment
/// does not override it: 1, which is OFF, since the
/// ladder only routes batches of 2 or more rows to the
/// chunked form. The shipped default follows the K18
/// precedent: an unproven dispatch shape does not enter
/// the ladder by default. The head-to-head proof that
/// can move this value is sequenced in
/// bench/chunked-gemv-2026-11-05.md.
pub const DEFAULT_CHUNKED_GEMV_MAX_ROWS: u32 = 1;

/// Resolve the chunked-GEMV row threshold from the raw
/// environment value: a plain u32, or the default when
/// unset or unparsable.
pub(crate) fn resolve_chunked_gemv_max_rows(raw: Option<&str>) -> u32 {
    match raw {
        Some(s) => s
            .trim()
            .parse::<u32>()
            .unwrap_or(DEFAULT_CHUNKED_GEMV_MAX_ROWS),
        None => DEFAULT_CHUNKED_GEMV_MAX_ROWS,
    }
}

/// Environment variable naming the K22 (Q4_K MMQ,
/// register-organization prototype) routing switch: the
/// exact value `1` makes the resident session prefer the
/// K22 product over the standard K13 product for Q4_K MMQ
/// projections. Operational config, not a compiled
/// constant, and deliberately fail-closed: an unset
/// variable, or any other value, keeps K22 out of the
/// ladder entirely, so the shipped ladder is byte-for-byte
/// the ladder every existing proof ran on. The shipped
/// default follows the wide-MMQ and K18 precedent: an
/// unproven kernel does not enter the ladder by default.
/// The server proof that can move this switch's default
/// is sequenced in bench/k22-mmq-2026-11-05.md.
pub const K22_MMQ_ENV: &str = "WGPU_COMPUTE_K22_MMQ";

/// Resolve the K22 routing switch from the raw
/// environment value: only the exact value `1` (after
/// trimming) enables it; everything else is off.
pub(crate) fn resolve_k22_mmq(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_gemv_max_rows_resolution() {
        // Unset: the default, which is off (1 routes
        // nothing, since the ladder's band starts at 2).
        assert_eq!(
            resolve_chunked_gemv_max_rows(None),
            DEFAULT_CHUNKED_GEMV_MAX_ROWS
        );
        assert_eq!(DEFAULT_CHUNKED_GEMV_MAX_ROWS, 1);
        // Plain values pass through, including the
        // head-to-head proof position: 15 (the routed
        // band under GEMM_MIN_ROWS).
        assert_eq!(resolve_chunked_gemv_max_rows(Some("15")), 15);
        assert_eq!(resolve_chunked_gemv_max_rows(Some(" 7 ")), 7);
        assert_eq!(resolve_chunked_gemv_max_rows(Some(" 0 ")), 0);
        // Unparsable values fall back to the default
        // rather than failing backend construction.
        assert_eq!(
            resolve_chunked_gemv_max_rows(Some("chunked")),
            DEFAULT_CHUNKED_GEMV_MAX_ROWS
        );
        assert_eq!(
            resolve_chunked_gemv_max_rows(Some("")),
            DEFAULT_CHUNKED_GEMV_MAX_ROWS
        );
        assert_eq!(
            resolve_chunked_gemv_max_rows(Some("-2")),
            DEFAULT_CHUNKED_GEMV_MAX_ROWS
        );
    }
    #[test]
    fn k22_mmq_switch_resolution() {
        // Unset: off. The shipped ladder is the ladder
        // with K22 nowhere in it.
        assert!(!resolve_k22_mmq(None));
        // The exact value "1" (trimmed) is the only
        // enabling position: the switch is fail-closed by
        // design, so a typo routes the proven kernel, not
        // the prototype.
        assert!(resolve_k22_mmq(Some("1")));
        assert!(resolve_k22_mmq(Some(" 1 ")));
        assert!(!resolve_k22_mmq(Some("0")));
        assert!(!resolve_k22_mmq(Some("true")));
        assert!(!resolve_k22_mmq(Some("")));
        assert!(!resolve_k22_mmq(Some("11")));
    }
}
