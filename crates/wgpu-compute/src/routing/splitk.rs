//! MMQ split-K factor switch.

use crate::diag::dbg_log;

/// Environment variable naming the MMQ split-K routing
/// config for the standard products (K13 Q4_K, K14 Q6_K):
/// the split partitions a product's reduction dimension
/// across S workgroups per output tile writing f32
/// partial sums, folded by a reduction dispatch, so a
/// narrow output whose plain grid cannot fill the card
/// (the 256-wide Q6_K KV projections: 4 tiles walking 26
/// super-blocks each) still parallelizes. Values:
/// unset resolves to the shipped default
/// ([`DEFAULT_MMQ_SPLITK`], fixed factor 4); `off`
/// keeps the unsplit products; `1`..=`8` fixes the
/// split factor; `auto` picks the factor per
/// projection from its tile count (see
/// [`mmq_splitk_factor`]). Operational config, not a
/// compiled constant, and deliberately fail-closed on
/// the K22 pattern: any other value resolves to
/// [`MMQ_SPLITK_FALLBACK`] (off), never to the shipped
/// default, and is named in the construction log. The
/// default shipped OFF while the dispatch shape was
/// unproven on the card; the wave20 card session
/// (bench/wave20-session-2026-11-07.md, leg 1)
/// discharged the flip criterion written in
/// bench/splitk-mmq-2026-11-07.md at fixed factor 4,
/// and the default moved there on 2026-11-07
/// (bench/splitk-default-flip-2026-11-07.md).
/// Rollback is one env value:
/// `WGPU_COMPUTE_MMQ_SPLITK=off` restores the pre-flip
/// unsplit ladder exactly.
pub const MMQ_SPLITK_ENV: &str = "WGPU_COMPUTE_MMQ_SPLITK";

/// The resolved MMQ split-K mode (see [`MMQ_SPLITK_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MmqSplitK {
    /// Split-K off: the standard products serve as shipped.
    Off,
    /// A fixed split factor in 1..=[`crate::kernels::splitk_reduce::SPLITK_MAX`]
    /// (1 resolves to no split at the factor rule).
    Fixed(u32),
    /// The per-projection auto rule (see
    /// [`mmq_splitk_factor`]).
    Auto,
}

impl MmqSplitK {
    /// The diag manifest's spelling of this mode.
    pub(crate) fn describe(&self) -> String {
        match self {
            MmqSplitK::Off => "off".to_string(),
            MmqSplitK::Fixed(n) => format!("fixed:{n}"),
            MmqSplitK::Auto => "auto".to_string(),
        }
    }
}

/// The MMQ split-K mode when the environment does not
/// override it: fixed factor 4. The mode shipped OFF
/// under the wide-MMQ and K18 precedent, that an
/// unproven dispatch shape does not enter the ladder
/// by default. The wave20 card session
/// (bench/wave20-session-2026-11-07.md, leg 1)
/// discharged the flip criterion written in
/// bench/splitk-mmq-2026-11-07.md at this factor:
/// interleaved prefill walls fell about 18% at 1,022
/// tokens and about 14% at 8,202 against the unsplit
/// control, the split forms beat the plain kernels on
/// the wide shapes too (K13 split 59.1 GB/s vs plain
/// 47.9; K14 split 64.0 vs 35.6, so no unsplit-shape
/// regression), the split GPU legs executed with
/// reassociation-class drift, identity and golden
/// held, and the family autopsy showed no new spills.
/// Factor 8 was measured in the same session and is
/// DISQUALIFIED (+50% / +88% walls; the reduction
/// alone took 27.5 s at 8,202 tokens): it stays an
/// explicit operator choice, never a default. The
/// auto rule was marginal (about -3.5% / -2%) and is
/// likewise not the default. The default moved to
/// fixed 4 on 2026-11-07
/// (bench/splitk-default-flip-2026-11-07.md) under
/// David's standing order that anything the evidence
/// shows makes the engine faster is set on.
/// Rollback is one env value:
/// `WGPU_COMPUTE_MMQ_SPLITK=off` restores the pre-flip
/// unsplit ladder exactly.
pub(crate) const DEFAULT_MMQ_SPLITK: MmqSplitK = MmqSplitK::Fixed(4);

/// The MMQ split-K mode a present but unrecognized
/// env value resolves to: off, closed. The fallback
/// is deliberately NOT the shipped default: a typo in
/// the environment must never widen routing, so the
/// malformed case keeps the fail-closed value it
/// resolved to before the default moved.
const MMQ_SPLITK_FALLBACK: MmqSplitK = MmqSplitK::Off;

/// Resolve the MMQ split-K config from the raw
/// environment value: unset is the shipped default
/// ([`DEFAULT_MMQ_SPLITK`]), `off` is off, `auto` is
/// the auto rule, an integer in 1..=8 is a fixed
/// factor, and anything else fails closed to off
/// ([`MMQ_SPLITK_FALLBACK`]). The caller logs the
/// refusal for an unrecognized value at construction
/// ([`log_mmq_splitk_fallback`]).
pub(crate) fn resolve_mmq_splitk(raw: Option<&str>) -> MmqSplitK {
    match raw.map(str::trim) {
        None => DEFAULT_MMQ_SPLITK,
        Some("off") => MmqSplitK::Off,
        Some("auto") => MmqSplitK::Auto,
        Some(value) => match value.parse::<u32>() {
            Ok(n) if (1..=crate::kernels::splitk_reduce::SPLITK_MAX).contains(&n) => {
                MmqSplitK::Fixed(n)
            }
            _ => MMQ_SPLITK_FALLBACK,
        },
    }
}

/// Whether a raw MMQ split-K env value is one the
/// resolver recognizes (unset, `off`, `auto`, or an
/// integer in 1..=8 after trimming). An unrecognized
/// value resolves off; the construction log names it
/// (the flash fallback pattern).
fn mmq_splitk_value_recognized(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("off") | Some("auto") => true,
        Some(value) => matches!(
            value.parse::<u32>(),
            Ok(n) if (1..=crate::kernels::splitk_reduce::SPLITK_MAX).contains(&n)
        ),
    }
}

/// Log, at construction, when the MMQ split-K env value
/// is present but unrecognized and the config therefore
/// fails closed to off ([`MMQ_SPLITK_FALLBACK`]), NOT
/// to the shipped default: the fail-closed position is
/// visible in the run log, never silent.
pub(crate) fn log_mmq_splitk_fallback(raw: Option<&str>) {
    if let Some(value) = raw {
        if !mmq_splitk_value_recognized(raw) {
            dbg_log!(
                "mmq splitk env {MMQ_SPLITK_ENV}={value:?} is not a recognized value \
                 (\"off\", \"auto\", or 1..=8); failing closed to off, \
                 NOT the shipped default fixed:4"
            );
        }
    }
}

/// The split factor for one projection under `mode`,
/// from the shape math (bench/splitk-mmq-2026-11-07.md):
/// `tiles` is the unsplit grid's workgroup count
/// (output rows over the kernel's tile) and
/// `blocks_per_row` the super-block columns each
/// workgroup would walk. The factor never exceeds the
/// block count (a slice past the last block is empty
/// work) and never exceeds [`crate::kernels::splitk_reduce::SPLITK_MAX`].
/// The auto rule targets roughly 64 workgroups: the KV
/// shape's 4 tiles get the full factor of 8 (32
/// workgroups, about 4 blocks per slice), a 32-tile
/// projection doubles to 64, and any projection already
/// filling the card (64+ tiles) stays unsplit. The rule
/// is a heuristic pending the card A/B; the fixed mode
/// exists so the verdict can sweep the factor directly.
pub(crate) fn mmq_splitk_factor(mode: MmqSplitK, tiles: u32, blocks_per_row: u32) -> u32 {
    let blocks = blocks_per_row.max(1);
    let cap = blocks.min(crate::kernels::splitk_reduce::SPLITK_MAX);
    match mode {
        MmqSplitK::Off => 1,
        MmqSplitK::Fixed(n) => n.clamp(1, cap),
        MmqSplitK::Auto => 64u32.div_ceil(tiles.max(1)).clamp(1, cap),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmq_splitk_resolution() {
        // Unset: the shipped default, fixed factor 4.
        // The wave20 card session (bench/wave20-session-
        // 2026-11-07.md, leg 1) discharged the flip
        // criterion in bench/splitk-mmq-2026-11-07.md at
        // this factor: prefill walls -18% at 1,022
        // tokens and -14% at 8,202, the split forms
        // faster than plain on the wide shapes too,
        // identity and golden held, no new spills.
        assert_eq!(resolve_mmq_splitk(None), DEFAULT_MMQ_SPLITK);
        assert_eq!(DEFAULT_MMQ_SPLITK, MmqSplitK::Fixed(4));
        // The explicit off (the one-variable rollback to
        // the pre-flip unsplit ladder).
        assert_eq!(resolve_mmq_splitk(Some("off")), MmqSplitK::Off);
        assert_eq!(resolve_mmq_splitk(Some(" off ")), MmqSplitK::Off);
        // The auto rule (measured marginal in wave20,
        // about -3.5% / -2%: an operator choice, not
        // the default).
        assert_eq!(resolve_mmq_splitk(Some("auto")), MmqSplitK::Auto);
        assert_eq!(resolve_mmq_splitk(Some(" auto ")), MmqSplitK::Auto);
        // Fixed factors across the admitted range keep
        // their meaning. Factor 8 stays admissible as
        // an explicit choice; wave20 disqualified it as
        // a default (+50% / +88% walls), which is a
        // defaults judgment, not a resolver refusal.
        assert_eq!(resolve_mmq_splitk(Some("1")), MmqSplitK::Fixed(1));
        assert_eq!(resolve_mmq_splitk(Some("4")), MmqSplitK::Fixed(4));
        assert_eq!(resolve_mmq_splitk(Some(" 8 ")), MmqSplitK::Fixed(8));
        // Everything else fails closed to the fallback
        // (off), NEVER to the shipped default: zero,
        // past the ceiling, booleans, words, empty. A
        // typo must not silently widen routing to
        // fixed:4 (the MMV flip's deliberate split).
        assert_eq!(MMQ_SPLITK_FALLBACK, MmqSplitK::Off);
        assert_eq!(resolve_mmq_splitk(Some("0")), MMQ_SPLITK_FALLBACK);
        assert_eq!(resolve_mmq_splitk(Some("9")), MMQ_SPLITK_FALLBACK);
        assert_eq!(resolve_mmq_splitk(Some("true")), MMQ_SPLITK_FALLBACK);
        assert_eq!(resolve_mmq_splitk(Some("on")), MMQ_SPLITK_FALLBACK);
        assert_eq!(resolve_mmq_splitk(Some("")), MMQ_SPLITK_FALLBACK);
        assert_eq!(resolve_mmq_splitk(Some("-2")), MMQ_SPLITK_FALLBACK);
        assert_eq!(MMQ_SPLITK_ENV, "WGPU_COMPUTE_MMQ_SPLITK");
    }
    #[test]
    fn mmq_splitk_value_recognition() {
        // The recognized positions are exactly the ones
        // the resolver gives a non-fallback meaning.
        assert!(mmq_splitk_value_recognized(None));
        assert!(mmq_splitk_value_recognized(Some("off")));
        assert!(mmq_splitk_value_recognized(Some("auto")));
        assert!(mmq_splitk_value_recognized(Some("1")));
        assert!(mmq_splitk_value_recognized(Some(" 8 ")));
        // The unrecognized rest resolve off and are
        // named in the construction log.
        assert!(!mmq_splitk_value_recognized(Some("0")));
        assert!(!mmq_splitk_value_recognized(Some("9")));
        assert!(!mmq_splitk_value_recognized(Some("true")));
        assert!(!mmq_splitk_value_recognized(Some("")));
    }
    #[test]
    fn mmq_splitk_factor_rule() {
        // Off never splits.
        assert_eq!(mmq_splitk_factor(MmqSplitK::Off, 4, 26), 1);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Off, 512, 26), 1);
        // Fixed: the factor itself, capped at the block
        // count (past it the extra slices are empty) and
        // floored at 1. Fixed(1) is an explicit no-split.
        assert_eq!(mmq_splitk_factor(MmqSplitK::Fixed(4), 4, 26), 4);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Fixed(8), 4, 3), 3);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Fixed(1), 4, 26), 1);
        // Auto: target roughly 64 workgroups. The KV
        // shape (4 tiles, 26 blocks) takes the full 8;
        // a 32-tile projection doubles; anything at or
        // past 64 tiles stays unsplit.
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 4, 26), 8);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 32, 26), 2);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 64, 26), 1);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 312, 26), 1);
        // Auto never exceeds the block count either: a
        // 4-tile projection over a single super-block
        // cannot split.
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 4, 1), 1);
        assert_eq!(mmq_splitk_factor(MmqSplitK::Auto, 8, 2), 2);
    }
}
