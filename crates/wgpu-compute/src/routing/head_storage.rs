//! Coopmat v2 selector, K21F head route, and F16 KV storage switches.

use crate::diag::dbg_log;

/// Environment variable naming the K24 (Q4_K coopmat
/// MMQ v2) selector: when the coopmat routing switch
/// ([`COOPMAT_ENV`]) is on, it chooses the form inside
/// the rung: the v2 register-resident product (K24)
/// over the v1 product (K23). Operational config, not
/// a compiled constant. K24 is the DEFAULT inside the
/// rung: an unset variable resolves to selected (see
/// [`DEFAULT_COOPMAT_V2`]), and the exact value `1`
/// (after trimming) also resolves to selected, so a
/// value that meant selected before the default flip
/// still means selected. The exact value `0` is the
/// explicit deselect and the one-variable rollback to
/// K23 inside the rung (the v1 kernel stays intact
/// behind the same routing flag, the A/B reference
/// and the fallback when a K24 prepare refuses). Any
/// other value fails closed to deselected
/// ([`COOPMAT_V2_FALLBACK`]), with the refusal logged
/// by name at construction: a typo must never
/// silently select a form. The selector alone never
/// routes anything (the coopmat switch must also be
/// on), and the K24 pipeline itself exists only on a
/// device opened through the coopmat bridge; with the
/// selector on but no pipeline present, the session
/// logs the refusal by name at plan build and the v1
/// form, then the standard ladder, serves. The
/// resolved pair is named in the sessions' diag
/// manifests (`coopmat`, `coopmat_v2`). The selector
/// originally shipped fail-closed off with its
/// default-moving proof sequenced in
/// bench/coopmat-v2-2026-11-07.md; the wave20 card
/// verdict (bench/wave20-session-2026-11-07.md, leg
/// 2) discharged that decision rule, and the flip is
/// recorded in bench/coopmat-default-flip-2026-11-07.md.
pub const COOPMAT_V2_ENV: &str = "WGPU_COMPUTE_COOPMAT_V2";

/// Whether the K24 v2 form is the coopmat rung's form
/// when the environment does not override the
/// selector: selected. The selector shipped off while
/// K24's wave64 accumulator element mapping rested on
/// Mesa source reading; the wave20 numeric gates
/// proved the mapping on the card (K24 against the
/// host reference at relative error at most 1.158e-6,
/// against K13 at most 2.9e-7), the kernel line beat
/// K13 by about 2.3x with identity intact, and the
/// decision rule written in
/// bench/coopmat-v2-2026-11-07.md was met, so the
/// default moved together with the rung's
/// ([`DEFAULT_COOPMAT`]): defaulting only one of the
/// two switches would ship either a rung serving the
/// 4x-slower v1 kernel or a selector behind a closed
/// rung. Rollback is one env value:
/// `WGPU_COMPUTE_COOPMAT_V2=0` restores K23 as the
/// rung's form exactly.
pub const DEFAULT_COOPMAT_V2: bool = true;

/// The K24 v2 selector position a present but
/// unrecognized env value resolves to: deselected,
/// closed. The fallback is deliberately NOT the
/// shipped default: a typo in the environment must
/// never widen routing, so the malformed case keeps
/// the fail-closed value it resolved to while the
/// selector's default was off (K23 serves the rung).
const COOPMAT_V2_FALLBACK: bool = false;

/// Resolve the K24 coopmat v2 selector from the raw
/// environment value: unset is SELECTED (the shipped
/// default, [`DEFAULT_COOPMAT_V2`]), the exact value
/// `1` (after trimming) is SELECTED, the exact value
/// `0` is the explicit DESELECT, and any other value
/// fails closed to DESELECTED ([`COOPMAT_V2_FALLBACK`]).
/// The caller logs the refusal for an unrecognized
/// value at construction ([`log_coopmat_v2_fallback`]),
/// so the fail-closed position is visible in the run
/// log, never silent.
pub(crate) fn resolve_coopmat_v2(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None => DEFAULT_COOPMAT_V2,
        Some("1") => true,
        Some("0") => false,
        Some(_) => COOPMAT_V2_FALLBACK,
    }
}

/// Whether a raw K24 v2 selector env value is one the
/// resolver recognizes (`1` or `0` after trimming, or
/// unset). An unrecognized value resolves deselected;
/// the construction log names it, following the flash
/// staged fallback pattern.
fn coopmat_v2_value_recognized(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), None | Some("1") | Some("0"))
}

/// Log, at construction, when the K24 v2 selector env
/// value is present but unrecognized and the selector
/// therefore fails closed to deselected.
pub(crate) fn log_coopmat_v2_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !coopmat_v2_value_recognized(raw) {
            dbg_log!(
                "mmq coopmat v2 env {COOPMAT_V2_ENV}={value:?} is not a recognized \
                 value (\"1\" or unset selects K24, \"0\" selects K23); failing \
                 closed, K23 serves the coopmat rung"
            );
        }
    }
}

/// Environment variable naming the K21F finish-carrying
/// head routing switch: it allows the resident session's
/// block head to route its Q5_K product to the
/// finish-carrying MMV form (K21F, see
/// `crate::kernels::k21_q5k_mmv_finish`) when the shared
/// MMV band also admits the block batch. Operational
/// config, not a compiled constant. The route is the
/// DEFAULT: an unset variable resolves to on (see
/// [`DEFAULT_K21F_HEAD`]), and the exact value `1`
/// (after trimming) also resolves to on, so a value
/// that meant on under the guard still means on. The
/// exact value `0` is the explicit off and the
/// one-variable rollback to the K3 fused head. Any
/// other value fails closed to off
/// ([`K21F_HEAD_FALLBACK`]), with the refusal logged by
/// name at construction: a typo must never silently
/// select a route. The switch is the head route's own
/// gate, separate from the shared MMV ceiling
/// ([`MMV_MAX_ROWS_ENV`]): the route used to ride that
/// ceiling alone, so when the ceiling's default opened
/// to 16 the head route went live by default, and the
/// 2026-11-07 defaults-confirmation session
/// (bench/defaults-confirmation-2026-11-07.md) proved
/// speculative identity FAILS on the real file with
/// the route live (deterministic divergence at stream
/// index 23, depths 1 and 6). The guard that closed it
/// by default is recorded in
/// bench/k21f-default-guard-2026-11-07.md; the
/// root-cause fix (a truncated dequant mask in the
/// K21F shader, bench/k21f-mask-fix-2026-11-07.md) and
/// the wave18 card retest that met the guard's reopen
/// criterion (bench/k21f-retest-2026-11-07.md) are what
/// moved the default back to on; the flip itself is
/// recorded in bench/k21f-default-flip-2026-11-07.md.
pub const K21F_HEAD_ENV: &str = "WGPU_COMPUTE_K21F_HEAD";

/// Whether the K21F head route is live when the
/// environment does not override it: on. The route
/// originally shipped live by riding the shared MMV
/// ceiling; the 2026-11-07 defaults-confirmation
/// identity failure closed it behind this switch with
/// the default off (bench/k21f-default-guard-2026-11-07.md)
/// until the numerics were fixed and the route
/// re-earned the default under the guard's written
/// reopen criterion. The mask fix
/// (bench/k21f-mask-fix-2026-11-07.md) plus the wave18
/// card retest (bench/k21f-retest-2026-11-07.md:
/// identity and golden PASS at depths 1 and 6 with the
/// switch on, K21F's finished output bit-identical to
/// K3's at the real head geometry) discharged that
/// criterion, and the default moved back to on.
/// Rollback is one env value:
/// `WGPU_COMPUTE_K21F_HEAD=0` restores the guarded
/// (K3 fused head) composition exactly.
pub const DEFAULT_K21F_HEAD: bool = true;

/// The K21F head switch position a present but
/// unrecognized env value resolves to: off, closed.
/// The fallback is deliberately NOT the shipped
/// default: a typo in the environment must never
/// widen routing, so the malformed case keeps the
/// fail-closed value it resolved to while the guard's
/// default was off.
const K21F_HEAD_FALLBACK: bool = false;

/// Resolve the K21F head routing switch from the raw
/// environment value: unset is ON (the shipped
/// default, [`DEFAULT_K21F_HEAD`]), the exact value
/// `1` (after trimming) is ON, the exact value `0` is
/// the explicit OFF, and any other value fails closed
/// to OFF ([`K21F_HEAD_FALLBACK`]). The caller logs
/// the refusal for an unrecognized value at
/// construction ([`log_k21f_head_fallback`]), so the
/// fail-closed position is visible in the run log,
/// never silent.
pub(crate) fn resolve_k21f_head(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None => DEFAULT_K21F_HEAD,
        Some("1") => true,
        Some("0") => false,
        Some(_) => K21F_HEAD_FALLBACK,
    }
}

/// Whether a raw K21F head env value is one the
/// resolver recognizes (`1` or `0` after trimming, or
/// unset). An unrecognized value resolves off; the
/// construction log names it, following the MMV band
/// and flash-staged fallback pattern: a silent
/// fallback in a routing switch is how a typo becomes
/// a mystery regression.
fn k21f_head_value_recognized(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), None | Some("1") | Some("0"))
}

/// Log, at construction, when the K21F head env value
/// is present but unrecognized and the switch
/// therefore fails closed to off.
pub(crate) fn log_k21f_head_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !k21f_head_value_recognized(raw) {
            dbg_log!(
                "k21f head env {K21F_HEAD_ENV}={value:?} is not a recognized \
                 value (\"1\" or unset enables, \"0\" disables); failing closed, \
                 the K21F head route is OFF"
            );
        }
    }
}

/// Environment variable naming the resident session's
/// f16 KV storage switch: the exact value `1` makes
/// the resident session store its per-layer K and V
/// buffers as packed f16 (two values per u32 word)
/// instead of f32, halving the KV bytes and the
/// attention read traffic (see
/// `crate::kernels::k6_attention::KvStorage` and
/// bench/f16-kv-2026-11-07.md). Operational config,
/// not a compiled constant, and deliberately
/// fail-closed on the K23 pattern: an unset variable,
/// or any other value, keeps the storage f32. The
/// default stays OFF until the card identity gate
/// sequenced in the bench note passes (identity and
/// golden on the real file with the switch on); the
/// flip, when it comes, is a later decision recorded
/// the same way the flash and K21F flips were. The
/// switch governs the resident session only: the trait
/// path's [`GpuKvState`](crate::kernels::k6_attention::GpuKvState)
/// is f32 by construction, and the DFlash session owns
/// separate KV buffers this switch does not reach.
pub const KV_F16_ENV: &str = "WGPU_COMPUTE_KV_F16";

/// Resolve the f16 KV storage switch from the raw
/// environment value: only the exact value `1` (after
/// trimming) enables it; everything else is off,
/// including unset (the default is off in this lane;
/// see [`KV_F16_ENV`]). The caller logs the refusal
/// for an unrecognized value at construction
/// ([`log_kv_f16_fallback`]), so the fail-closed
/// position is visible in the run log, never silent.
pub(crate) fn resolve_kv_f16(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1"))
}

/// Whether a raw f16 KV env value is one the resolver
/// recognizes (`1` or `0` after trimming, or unset).
/// An unrecognized value resolves off; the
/// construction log names it, following the MMV band
/// fallback pattern: a silent fallback in a storage
/// switch is how a typo becomes a mystery precision
/// change.
fn kv_f16_value_recognized(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), None | Some("1") | Some("0"))
}

/// Log, at construction, when the f16 KV env value is
/// present but unrecognized and the switch therefore
/// fails closed to off.
pub(crate) fn log_kv_f16_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !kv_f16_value_recognized(raw) {
            dbg_log!(
                "kv f16 env {KV_F16_ENV}={value:?} is not a recognized \
                 value (only \"1\" enables, \"0\" or unset keeps f32); \
                 failing closed, KV storage is F32"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coopmat_v2_selector_resolution() {
        // Unset: SELECTED (the shipped default inside
        // the rung). The wave20 numeric gates proved
        // K24's wave64 accumulator element mapping on
        // the card (against the host reference at
        // relative error at most 1.158e-6; against K13
        // at most 2.9e-7), the kernel line beat K13 by
        // about 2.3x with identity intact, and the
        // decision rule in bench/coopmat-v2-2026-11-07.md
        // was met; the selector flipped together with
        // the rung it refines
        // (bench/coopmat-default-flip-2026-11-07.md).
        // Before that proof the default was off and
        // the rung served K23.
        // (This assertion also pins DEFAULT_COOPMAT_V2
        // itself: the unset arm returns the constant.)
        assert!(resolve_coopmat_v2(None));
        // The exact value "1" (trimmed) is selected:
        // the value that meant selected before the
        // flip still means selected after it.
        assert!(resolve_coopmat_v2(Some("1")));
        assert!(resolve_coopmat_v2(Some(" 1 ")));
        // The exact value "0" (trimmed) is the
        // explicit deselect: the one-variable rollback
        // to K23 as the rung's form.
        assert!(!resolve_coopmat_v2(Some("0")));
        assert!(!resolve_coopmat_v2(Some(" 0 ")));
        // Anything else fails closed to the fallback
        // (deselected), never to the shipped default.
        // (These arms pin COOPMAT_V2_FALLBACK the same
        // way: the unrecognized arm returns it.)
        assert!(!resolve_coopmat_v2(Some("true")));
        assert!(!resolve_coopmat_v2(Some("")));
        assert!(!resolve_coopmat_v2(Some("11")));
        assert!(!resolve_coopmat_v2(Some("on")));
        assert_eq!(COOPMAT_V2_ENV, "WGPU_COMPUTE_COOPMAT_V2");
    }
    #[test]
    fn coopmat_v2_value_recognition() {
        // The recognized positions are exactly the
        // ones the resolver gives a non-fallback
        // meaning: unset, "1", "0" (each trimmed).
        // The construction log names the rest.
        assert!(coopmat_v2_value_recognized(None));
        assert!(coopmat_v2_value_recognized(Some("1")));
        assert!(coopmat_v2_value_recognized(Some(" 0 ")));
        assert!(!coopmat_v2_value_recognized(Some("true")));
        assert!(!coopmat_v2_value_recognized(Some("")));
        assert!(!coopmat_v2_value_recognized(Some("11")));
        assert!(!coopmat_v2_value_recognized(Some("on")));
    }
    #[test]
    fn k21f_head_switch_resolution() {
        // Unset: ON (the shipped default). The route
        // earned the default back under the guard's
        // written reopen criterion: the wave18 card
        // retest (bench/k21f-retest-2026-11-07.md) ran
        // the mask-fixed kernel on the real file with
        // the switch on and recorded IDENTITY and
        // GOLDEN PASS at depths 1 and 6, with the
        // finish output bit-identical to K3's at the
        // real head geometry. Before that proof the
        // default was off (the guard, bench/k21f-
        // default-guard-2026-11-07.md, after the
        // defaults-confirmation identity failure).
        // (This assertion also pins DEFAULT_K21F_HEAD
        // itself: the unset arm returns the constant.)
        assert!(resolve_k21f_head(None));
        // The exact value "1" (trimmed) is on: the
        // value that meant on under the guard still
        // means on after the flip.
        assert!(resolve_k21f_head(Some("1")));
        assert!(resolve_k21f_head(Some(" 1 ")));
        // The exact value "0" (trimmed) is the
        // explicit off: the one-variable rollback to
        // the K3 fused head.
        assert!(!resolve_k21f_head(Some("0")));
        assert!(!resolve_k21f_head(Some(" 0 ")));
        // Anything else fails closed to the fallback,
        // never to the shipped default: a typo must
        // not silently widen routing (the MMV
        // ceiling's fallback discipline).
        assert!(!resolve_k21f_head(Some("true")));
        assert!(!resolve_k21f_head(Some("")));
        assert!(!resolve_k21f_head(Some("11")));
        // (These arms pin K21F_HEAD_FALLBACK the same
        // way: the unrecognized arm returns it.)
        assert!(!resolve_k21f_head(Some("on")));
        assert_eq!(K21F_HEAD_ENV, "WGPU_COMPUTE_K21F_HEAD");
    }
    #[test]
    fn k21f_head_value_recognition() {
        // The recognized positions are exactly the
        // ones the resolver gives a non-fallback
        // meaning: unset, "1", "0" (each trimmed).
        // The construction log names the rest.
        assert!(k21f_head_value_recognized(None));
        assert!(k21f_head_value_recognized(Some("1")));
        assert!(k21f_head_value_recognized(Some(" 0 ")));
        assert!(!k21f_head_value_recognized(Some("true")));
        assert!(!k21f_head_value_recognized(Some("")));
        assert!(!k21f_head_value_recognized(Some("11")));
        assert!(!k21f_head_value_recognized(Some("on")));
    }
    #[test]
    fn kv_f16_switch_resolution() {
        // Unset: OFF. Unlike the flash and K21F routing
        // switches, unset does NOT enable here: f16 KV
        // storage ships default-off until the card
        // identity gate in bench/f16-kv-2026-11-07.md
        // passes, and the flip is a later decision.
        assert!(!resolve_kv_f16(None));
        // The exact value "1" (trimmed) is the only
        // enabling position: the switch is fail-closed
        // by design, so a typo keeps the proven f32
        // storage, never the new format.
        assert!(resolve_kv_f16(Some("1")));
        assert!(resolve_kv_f16(Some(" 1 ")));
        assert!(!resolve_kv_f16(Some("0")));
        assert!(!resolve_kv_f16(Some(" 0 ")));
        assert!(!resolve_kv_f16(Some("true")));
        assert!(!resolve_kv_f16(Some("")));
        assert!(!resolve_kv_f16(Some("11")));
        assert!(!resolve_kv_f16(Some("on")));
        assert_eq!(KV_F16_ENV, "WGPU_COMPUTE_KV_F16");
    }
    #[test]
    fn kv_f16_value_recognition() {
        // The recognized positions are exactly the
        // ones the resolver gives a non-fallback
        // meaning: unset, "1", "0" (each trimmed).
        // The construction log names the rest.
        assert!(kv_f16_value_recognized(None));
        assert!(kv_f16_value_recognized(Some("1")));
        assert!(kv_f16_value_recognized(Some(" 0 ")));
        assert!(!kv_f16_value_recognized(Some("true")));
        assert!(!kv_f16_value_recognized(Some("")));
        assert!(!kv_f16_value_recognized(Some("11")));
        assert!(!kv_f16_value_recognized(Some("on")));
    }
}
