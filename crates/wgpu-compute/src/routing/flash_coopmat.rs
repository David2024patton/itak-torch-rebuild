//! Staged-flash, K23 MMQ, and cooperative-matrix rung switches.

use crate::diag::dbg_log;

/// Environment variable naming the staged-flash routing
/// switch: it decides whether the resident session runs
/// multi-row attention calls through K6's staged flash
/// form (K/V blocks of 32 keys staged in workgroup memory,
/// 8 query rows per workgroup; see
/// `crate::kernels::k6_attention::FLASH_STAGED_SHADER`)
/// instead of the shipped flash form. Operational config,
/// not a compiled constant. The staged form is the
/// DEFAULT: an unset variable resolves to on, and the
/// exact value `1` (after trimming) also resolves to on,
/// so a value that meant on before the default flip still
/// means on. The exact value `0` is the explicit off and
/// the one-variable rollback to the shipped form. Any
/// other value fails closed to off, with the refusal
/// logged by name at construction: a typo must never
/// silently select a form. Single-row calls keep the
/// shipped form in every switch position (a one-row
/// workgroup would stage a KV block for one active row
/// of eight); that exclusion is routing, not part of the
/// switch. The default flipped on the interleaved card
/// evidence in bench/flash-host-cost-2026-11-06.md,
/// which discharged the decision rule written in
/// bench/flash-rework-2026-11-06.md; the flip itself is
/// recorded in bench/flash-default-flip-2026-11-07.md.
pub const FLASH_STAGED_ENV: &str = "WGPU_COMPUTE_FLASH_STAGED";

/// Resolve the staged-flash routing switch from the raw
/// environment value: unset is ON (the shipped default),
/// the exact value `1` (after trimming) is ON, the exact
/// value `0` is the explicit OFF, and any other value
/// fails closed to OFF. The caller logs the refusal for
/// an unrecognized value at construction
/// ([`log_flash_staged_fallback`]), so the fail-closed
/// position is visible in the run log, never silent.
pub(crate) fn resolve_flash_staged(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("1") => true,
        Some("0") => false,
        Some(_) => false,
    }
}

/// Whether a raw staged-flash env value is one the
/// resolver recognizes (`1` or `0` after trimming, or
/// unset). An unrecognized value resolves off; the
/// construction log names it, following the MMV band
/// fallback pattern: a silent fallback in a routing
/// switch is how a typo becomes a mystery regression.
fn flash_staged_value_recognized(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), None | Some("1") | Some("0"))
}

/// Log, at construction, when the staged-flash env
/// value is present but unrecognized and the switch
/// therefore fails closed to off.
pub(crate) fn log_flash_staged_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !flash_staged_value_recognized(raw) {
            dbg_log!(
                "flash staged env {FLASH_STAGED_ENV}={value:?} is not a recognized \
                 value (\"1\" or unset enables, \"0\" disables); failing closed, \
                 the staged form is OFF"
            );
        }
    }
}

/// Environment variable naming the K23 (Q4_K MMQ,
/// staging-repack prototype) routing switch: the exact
/// value `1` makes the resident session prefer the K23
/// product over the standard K13 product for Q4_K MMQ
/// projections when the K22 switch is off (K22 keeps its
/// rung above K23; see `session::mmq_product_q4k`).
/// Operational config, not a compiled constant, and
/// deliberately fail-closed on the same terms as
/// [`K22_MMQ_ENV`]: an unset variable, or any other value,
/// keeps K23 out of the ladder entirely. The server proof
/// that can move this switch's default is sequenced in
/// bench/k23-mmq-repack-2026-11-06.md.
pub const K23_MMQ_ENV: &str = "WGPU_COMPUTE_K23_MMQ";

/// Resolve the K23 routing switch from the raw
/// environment value: only the exact value `1` (after
/// trimming) enables it; everything else is off.
pub(crate) fn resolve_k23_mmq(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1"))
}

/// Environment variable naming the coopmat (Q4_K
/// cooperative-matrix MMQ) routing switch: it makes
/// the resident session prefer the cooperative-matrix
/// product over every other Q4_K MMQ form, the form
/// inside the rung chosen by the v2 selector
/// ([`COOPMAT_V2_ENV`]: K24 by shipped default, K23
/// the fallback behind it). Operational config, not a
/// compiled constant. The rung is the DEFAULT: an
/// unset variable resolves to on (see
/// [`DEFAULT_COOPMAT`]), and the exact value `1`
/// (after trimming) also resolves to on, so a value
/// that meant on before the default flip still means
/// on. The exact value `0` is the explicit off and
/// the one-variable rollback to the standard ladder.
/// Any other value fails closed to off
/// ([`COOPMAT_FALLBACK`]), with the refusal logged by
/// name at construction: a typo must never silently
/// select a route. The pipelines themselves exist
/// only on a device opened through the coopmat bridge
/// ([`crate::coopmat_bridge`]); with the routing on
/// but no pipeline present, the session logs the
/// refusal by name at plan build and the standard
/// ladder serves, so a machine without coopmat runs
/// the shipped ladder exactly, with the refusal on
/// record. The switch originally shipped fail-closed
/// off (bench/coopmat-build-2026-11-06.md); the
/// wave20 card verdict (bench/wave20-session-2026-11-07.md,
/// leg 2: the K24 decision rule from
/// bench/coopmat-v2-2026-11-07.md met, kernel line
/// 1,737.2 / 1,751.9 ms against K13's 4,021.0 /
/// 4,046.5 ms over 2,912 dispatches at the 1,022-token
/// prefill shape, walls about 36 percent lower,
/// identity and golden PASS with the rung engaged)
/// is what moved the default to on; the flip itself
/// is recorded in bench/coopmat-default-flip-2026-11-07.md.
pub const COOPMAT_ENV: &str = "WGPU_COMPUTE_COOPMAT";

/// Whether the coopmat routing rung is live when the
/// environment does not override it: on. The rung
/// shipped off behind an exact-"1" switch while both
/// coopmat kernels were unproven on the card; the
/// wave20 session discharged the v2 note's written
/// decision rule (material kernel-line win over K13
/// with identity intact), and David's standing order
/// of 2026-11-07 ("anything that makes sense engine
/// go faster should be set to on") plus that verdict
/// moved the default. Rollback is one env value:
/// `WGPU_COMPUTE_COOPMAT=0` restores the pre-flip
/// ladder composition exactly.
pub const DEFAULT_COOPMAT: bool = true;

/// The coopmat routing switch position a present but
/// unrecognized env value resolves to: off, closed.
/// The fallback is deliberately NOT the shipped
/// default: a typo in the environment must never
/// widen routing, so the malformed case keeps the
/// fail-closed value it resolved to while the
/// switch's default was off.
const COOPMAT_FALLBACK: bool = false;

/// Resolve the coopmat routing switch from the raw
/// environment value: unset is ON (the shipped
/// default, [`DEFAULT_COOPMAT`]), the exact value
/// `1` (after trimming) is ON, the exact value `0` is
/// the explicit OFF, and any other value fails closed
/// to OFF ([`COOPMAT_FALLBACK`]). The caller logs
/// the refusal for an unrecognized value at
/// construction ([`log_coopmat_fallback`]), so the
/// fail-closed position is visible in the run log,
/// never silent. `pub(crate)`: the coopmat bridge
/// reads the unset position to decide whether the
/// routing default implies a bridged device (see
/// `crate::coopmat_bridge::coopmat_bridge_requested`).
pub(crate) fn resolve_coopmat(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None => DEFAULT_COOPMAT,
        Some("1") => true,
        Some("0") => false,
        Some(_) => COOPMAT_FALLBACK,
    }
}

/// Whether a raw coopmat routing env value is one the
/// resolver recognizes (`1` or `0` after trimming, or
/// unset). An unrecognized value resolves off; the
/// construction log names it, following the flash
/// staged fallback pattern: a silent fallback in a
/// routing switch is how a typo becomes a mystery
/// regression.
fn coopmat_value_recognized(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), None | Some("1") | Some("0"))
}

/// Log, at construction, when the coopmat routing env
/// value is present but unrecognized and the switch
/// therefore fails closed to off.
pub(crate) fn log_coopmat_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !coopmat_value_recognized(raw) {
            dbg_log!(
                "mmq coopmat env {COOPMAT_ENV}={value:?} is not a recognized \
                 value (\"1\" or unset enables, \"0\" disables); failing closed, \
                 the coopmat rung is OFF"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_staged_switch_resolution() {
        // Unset: ON. The default flipped on the
        // interleaved card evidence in
        // bench/flash-host-cost-2026-11-06.md: cache-
        // controlled arms show the staged form winning
        // the prefill wall at 1,022 tokens (about 6,150
        // ms on against 6,490 ms off) and at every
        // longer shape measured, with the wall delta
        // matching the kernel delta and identical
        // session stats, discharging the decision rule
        // in bench/flash-rework-2026-11-06.md. The flip
        // is recorded in
        // bench/flash-default-flip-2026-11-07.md.
        assert!(resolve_flash_staged(None));
        // The exact value "1" (trimmed) still means on:
        // a value that enabled the staged form before
        // the flip enables it after.
        assert!(resolve_flash_staged(Some("1")));
        assert!(resolve_flash_staged(Some(" 1 ")));
        // The exact value "0" (trimmed) is the explicit
        // off, the one-variable rollback to the shipped
        // flash form.
        assert!(!resolve_flash_staged(Some("0")));
        assert!(!resolve_flash_staged(Some(" 0 ")));
        // Any other value fails closed to off: a typo
        // never silently selects a form, and the refusal
        // is logged by name at construction.
        assert!(!resolve_flash_staged(Some("true")));
        assert!(!resolve_flash_staged(Some("")));
        assert!(!resolve_flash_staged(Some("11")));
        assert!(!resolve_flash_staged(Some("on")));
        assert_eq!(FLASH_STAGED_ENV, "WGPU_COMPUTE_FLASH_STAGED");
    }
    #[test]
    fn flash_staged_value_recognition() {
        // The recognized set is exactly the positions
        // the resolver gives meaning to: unset, "1",
        // "0" (either after trimming). Everything else
        // is the unrecognized set the construction log
        // names when it fails closed.
        assert!(flash_staged_value_recognized(None));
        assert!(flash_staged_value_recognized(Some("1")));
        assert!(flash_staged_value_recognized(Some(" 1 ")));
        assert!(flash_staged_value_recognized(Some("0")));
        assert!(flash_staged_value_recognized(Some(" 0 ")));
        assert!(!flash_staged_value_recognized(Some("true")));
        assert!(!flash_staged_value_recognized(Some("")));
        assert!(!flash_staged_value_recognized(Some("11")));
        assert!(!flash_staged_value_recognized(Some("on")));
    }
    #[test]
    fn k23_mmq_switch_resolution() {
        // Unset: off. The shipped ladder is the ladder
        // with K23 nowhere in it.
        assert!(!resolve_k23_mmq(None));
        // The exact value "1" (trimmed) is the only
        // enabling position: the switch is fail-closed by
        // design, so a typo routes the proven kernel, not
        // the prototype.
        assert!(resolve_k23_mmq(Some("1")));
        assert!(resolve_k23_mmq(Some(" 1 ")));
        assert!(!resolve_k23_mmq(Some("0")));
        assert!(!resolve_k23_mmq(Some("true")));
        assert!(!resolve_k23_mmq(Some("")));
        assert!(!resolve_k23_mmq(Some("11")));
    }
    #[test]
    fn coopmat_switch_resolution() {
        // Unset: ON (the shipped default). The rung
        // earned the default in the wave20 card session
        // (bench/wave20-session-2026-11-07.md, leg 2):
        // with the rung engaged and K24 selected, the
        // Q4_K kernel line ran 1,737.2 / 1,751.9 ms
        // against K13's 4,021.0 / 4,046.5 ms over 2,912
        // dispatches at the 1,022-token prefill shape
        // (about 2.3x), walls about 36 percent lower,
        // and identity and golden PASSED, discharging
        // the decision rule written in
        // bench/coopmat-v2-2026-11-07.md. Before that
        // proof the default was off (the switch shipped
        // fail-closed in bench/coopmat-build-2026-11-06.md).
        // (This assertion also pins DEFAULT_COOPMAT
        // itself: the unset arm returns the constant.)
        assert!(resolve_coopmat(None));
        // The exact value "1" (trimmed) is on: the
        // value that meant on before the flip still
        // means on after it.
        assert!(resolve_coopmat(Some("1")));
        assert!(resolve_coopmat(Some(" 1 ")));
        // The exact value "0" (trimmed) is the
        // explicit off: the one-variable rollback to
        // the standard ladder.
        assert!(!resolve_coopmat(Some("0")));
        assert!(!resolve_coopmat(Some(" 0 ")));
        // Anything else fails closed to the fallback,
        // never to the shipped default: a typo must
        // not silently widen routing.
        // (These arms pin COOPMAT_FALLBACK the same
        // way: the unrecognized arm returns it.)
        assert!(!resolve_coopmat(Some("true")));
        assert!(!resolve_coopmat(Some("")));
        assert!(!resolve_coopmat(Some("11")));
        assert!(!resolve_coopmat(Some("on")));
        assert_eq!(COOPMAT_ENV, "WGPU_COMPUTE_COOPMAT");
    }
    #[test]
    fn coopmat_value_recognition() {
        // The recognized positions are exactly the
        // ones the resolver gives a non-fallback
        // meaning: unset, "1", "0" (each trimmed).
        // The construction log names the rest.
        assert!(coopmat_value_recognized(None));
        assert!(coopmat_value_recognized(Some("1")));
        assert!(coopmat_value_recognized(Some(" 0 ")));
        assert!(!coopmat_value_recognized(Some("true")));
        assert!(!coopmat_value_recognized(Some("")));
        assert!(!coopmat_value_recognized(Some("11")));
        assert!(!coopmat_value_recognized(Some("on")));
    }
}
