# dispatch/prefill_asks.mojo - the prefill per-shape ask
# loop of apply_dispatch, extracted as its own module
# (cycle-2 critic fix G319): both measured prefill shapes
# are asked for every prefill variant, the hits and losers
# are tracked per variant across the shapes (cycle-2
# critic fix G185), and the flags resolve once, here.
# flags.mojo keeps the decode asks, the verify ask, and
# the operator-set-stands reconciliation; this module is
# the prefill story only.

from diag import log_debug

from dispatch.keys import (
    SHAPE_PREFILL_1022,
    SHAPE_PREFILL_512,
    SITE_PREFILL_ATTENTION,
    SITE_PREFILL_GEMM,
    SITE_PREFILL_KV_APPEND,
    SITE_PREFILL_RESIDENCY,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_DEQUANT_F16,
    VARIANT_DEQUANT_F16_ARENA,
    VARIANT_DEQUANT_F16_BIG,
    VARIANT_DEQUANT_F16_DBUF,
    VARIANT_DEQUANT_F16_FAST,
    VARIANT_PREFILL_KV_APPEND_BATCH,
    VARIANT_PREFILL_RESIDENT,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    DispatchDecision,
    DispatchKey,
)
from dispatch.resolution import DispatchTable


struct PrefillAskResults(Copyable, Movable):
    """The prefill flags after the per-shape asks: the
    eleven out_* values the loop and its resolution set
    (the dequant family, the attention pair, residency,
    the KV-append batch, and the WMMA pair)."""

    var dequant_f16: Bool
    var dequant_f16_big: Bool
    var dequant_f16_fast: Bool
    var dequant_f16_dbuf: Bool
    var dequant_f16_arena: Bool
    var attn_gqa: Bool
    var attn_gqa_splitdot: Bool
    var resident: Bool
    var kv_append_batch: Bool
    var wmma: Bool
    var wmma_wide: Bool

    def __init__(
        out self,
        dequant_f16: Bool,
        dequant_f16_big: Bool,
        dequant_f16_fast: Bool,
        dequant_f16_dbuf: Bool,
        dequant_f16_arena: Bool,
        attn_gqa: Bool,
        attn_gqa_splitdot: Bool,
        resident: Bool,
        kv_append_batch: Bool,
        wmma: Bool,
        wmma_wide: Bool,
    ):
        self.dequant_f16 = dequant_f16
        self.dequant_f16_big = dequant_f16_big
        self.dequant_f16_fast = dequant_f16_fast
        self.dequant_f16_dbuf = dequant_f16_dbuf
        self.dequant_f16_arena = dequant_f16_arena
        self.attn_gqa = attn_gqa
        self.attn_gqa_splitdot = attn_gqa_splitdot
        self.resident = resident
        self.kv_append_batch = kv_append_batch
        self.wmma = wmma
        self.wmma_wide = wmma_wide


def apply_prefill_asks(
    table: DispatchTable,
    arch: String,
    dequant_f16: Bool,
    dequant_f16_big: Bool,
    dequant_f16_fast: Bool,
    dequant_f16_dbuf: Bool,
    dequant_f16_arena: Bool,
    attn_gqa: Bool,
    attn_gqa_splitdot: Bool,
    resident: Bool,
    kv_append_batch: Bool,
    wmma: Bool,
    wmma_wide: Bool,
    wide_opt_out: Bool,
    dequant_opt_out: Bool,
    big_opt_out: Bool,
    fast_opt_out: Bool,
    dbuf_opt_out: Bool,
    attn_gqa_opt_out: Bool,
    attn_splitdot_opt_out: Bool,
    resident_opt_out: Bool,
    kv_append_batch_opt_out: Bool,
    arena_opt_out: Bool,
    mut decisions: List[DispatchDecision],
) -> PrefillAskResults:
    """Ask both measured prefill shapes for every prefill
    variant and resolve the eleven prefill flags. The
    standing values come in (the operator's flags after
    the opt-out vetoes), every decision is appended to
    decisions in ask order, and the resolved flags go
    back in the result. No ask order, opt-out condition,
    or flag assignment changes from the in-line loop this
    extraction replaces."""
    var out_dequant_f16 = dequant_f16
    var out_dequant_f16_big = dequant_f16_big
    var out_dequant_f16_fast = dequant_f16_fast
    var out_dequant_f16_dbuf = dequant_f16_dbuf
    var out_dequant_f16_arena = dequant_f16_arena
    var out_attn_gqa = attn_gqa
    var out_attn_gqa_splitdot = attn_gqa_splitdot
    var out_resident = resident
    var out_kv_append_batch = kv_append_batch
    var out_wmma = wmma
    var out_wide = wmma_wide

    # Cycle-2 critic fix G185: hits and losers are tracked
    # per variant across both shapes and resolved once
    # after the loop (the resolution block at the bottom
    # of this function): a measured loser at any shape the
    # flag would serve clears the flag, a hit at any shape
    # with no loser sets it, and with neither the standing
    # value passed in is untouched.
    var du_hit = False
    var du_loser = False
    var da_hit = False
    var da_loser = False
    var ds_hit = False
    var ds_loser = False
    var dr_hit = False
    var dr_loser = False
    var dk_hit = False
    var dk_loser = False
    var dn_hit = False
    var dn_loser = False
    var df_hit = False
    var df_loser = False
    var db_hit = False
    var db_loser = False
    var dd_hit = False
    var dd_loser = False
    var wm_hit = False
    var wm_wide_hit = False
    var wm_loser = False
    for shape in [SHAPE_PREFILL_512, SHAPE_PREFILL_1022]:
        if (
            not dequant_opt_out
            and not big_opt_out
            and not dbuf_opt_out
        ):
            var du = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_DEQUANT_F16_DBUF,
            )
            if du.hit:
                du_hit = True
            if du.loser:
                du_loser = True
                _ = log_debug("dispatch", du.alarm)
            decisions.append(du^)
        if not attn_gqa_opt_out:
            var da = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_ATTENTION, "any", shape, arch, "b12p"
                ),
                VARIANT_ATTN_GQA,
            )
            if da.hit:
                da_hit = True
            if da.loser:
                da_loser = True
                _ = log_debug("dispatch", da.alarm)
            decisions.append(da^)
        # The split-dot ask runs only when the table
        # rows the variant at all: the seeded table
        # rows it since the wave-12 landing (David
        # granted the summation-regrouping exception
        # 2026-12-02), and an operator table without
        # the rows never wakes the ask, so such a
        # table resolves attention exactly as before
        # this wave.
        var splitdot_rowed = False
        for ei in range(len(table.entries)):
            if table.entries[ei].variant == VARIANT_ATTN_GQA_SPLITDOT:
                splitdot_rowed = True
                break
        if (
            splitdot_rowed
            and not attn_gqa_opt_out
            and not attn_splitdot_opt_out
        ):
            var ds = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_ATTENTION, "any", shape, arch, "b12p"
                ),
                VARIANT_ATTN_GQA_SPLITDOT,
            )
            if ds.hit:
                ds_hit = True
            if ds.loser:
                ds_loser = True
                _ = log_debug("dispatch", ds.alarm)
            decisions.append(ds^)
        if not resident_opt_out:
            var dr = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_RESIDENCY, "any", shape, arch, "b12p"
                ),
                VARIANT_PREFILL_RESIDENT,
            )
            if dr.hit:
                dr_hit = True
            if dr.loser:
                dr_loser = True
                _ = log_debug("dispatch", dr.alarm)
            decisions.append(dr^)
        if not kv_append_batch_opt_out:
            var dk = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_KV_APPEND, "any", shape, arch, "b12p"
                ),
                VARIANT_PREFILL_KV_APPEND_BATCH,
            )
            if dk.hit:
                dk_hit = True
            if dk.loser:
                dk_loser = True
                _ = log_debug("dispatch", dk.alarm)
            decisions.append(dk^)
        if not dequant_opt_out and not arena_opt_out:
            var dn = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_DEQUANT_F16_ARENA,
            )
            if dn.hit:
                dn_hit = True
            if dn.loser:
                dn_loser = True
                _ = log_debug("dispatch", dn.alarm)
            decisions.append(dn^)
        if not dequant_opt_out and not fast_opt_out:
            var df = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_DEQUANT_F16_FAST,
            )
            if df.hit:
                df_hit = True
            if df.loser:
                df_loser = True
                _ = log_debug("dispatch", df.alarm)
            decisions.append(df^)
        if not dequant_opt_out and not big_opt_out:
            var db = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_DEQUANT_F16_BIG,
            )
            if db.hit:
                db_hit = True
            if db.loser:
                db_loser = True
                _ = log_debug("dispatch", db.alarm)
            decisions.append(db^)
        if not dequant_opt_out:
            var dd = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_DEQUANT_F16,
            )
            if dd.hit:
                dd_hit = True
            if dd.loser:
                dd_loser = True
                _ = log_debug("dispatch", dd.alarm)
            decisions.append(dd^)
        if wide_opt_out:
            var d = table.variant_decision(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                ),
                VARIANT_WMMA,
            )
            if d.hit:
                wm_hit = True
            if d.loser:
                wm_loser = True
            if d.loser or not d.hit:
                _ = log_debug("dispatch", d.alarm)
            decisions.append(d^)
        else:
            var d = table.resolve_and_log(
                DispatchKey(
                    SITE_PREFILL_GEMM, "Q4_K", shape, arch, "b12p"
                )
            )
            if d.hit and d.variant == VARIANT_WMMA_WIDE:
                wm_hit = True
                wm_wide_hit = True
            elif d.hit and d.variant == VARIANT_WMMA:
                wm_hit = True
            decisions.append(d^)
    # Cycle-2 critic fix G185: the per-shape resolution.
    # A loser at any shape the flag would serve clears
    # the flag (out_dequant_f16_dbuf = du_hit and not
    # du_loser, and likewise for each repeated ask); a
    # hit with no loser sets it, with the coupled flags
    # the in-loop assignments used to set beside it; with
    # neither, the standing value passed in stands.
    if du_loser:
        out_dequant_f16_dbuf = False
    elif du_hit:
        out_dequant_f16_dbuf = True
        out_dequant_f16_big = True
        out_dequant_f16 = True
    if da_loser:
        out_attn_gqa = False
    elif da_hit:
        out_attn_gqa = True
    if ds_loser:
        out_attn_gqa_splitdot = False
    elif ds_hit:
        out_attn_gqa_splitdot = True
        out_attn_gqa = True
    if dr_loser:
        out_resident = False
    elif dr_hit:
        out_resident = True
    if dk_loser:
        out_kv_append_batch = False
    elif dk_hit:
        out_kv_append_batch = True
    if dn_loser:
        out_dequant_f16_arena = False
    elif dn_hit:
        out_dequant_f16_arena = True
    if df_loser:
        out_dequant_f16_fast = False
    elif df_hit:
        out_dequant_f16_fast = True
        out_dequant_f16 = True
    if db_loser:
        out_dequant_f16_big = False
    elif db_hit:
        out_dequant_f16_big = True
        out_dequant_f16 = True
    if dd_loser:
        out_dequant_f16 = False
    elif dd_hit:
        out_dequant_f16 = True
    if wm_loser:
        out_wmma = False
    elif wm_wide_hit:
        out_wmma = True
        out_wide = True
    elif wm_hit:
        out_wmma = True

    return PrefillAskResults(
        out_dequant_f16,
        out_dequant_f16_big,
        out_dequant_f16_fast,
        out_dequant_f16_dbuf,
        out_dequant_f16_arena,
        out_attn_gqa,
        out_attn_gqa_splitdot,
        out_resident,
        out_kv_append_batch,
        out_wmma,
        out_wide,
    )
