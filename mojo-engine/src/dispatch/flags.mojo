# dispatch/flags.mojo - the flag-application seam:
# EffectiveFlags, apply_dispatch, and dispatched_flags
# (the runners' one wiring point). Split from
# dispatch/table.mojo (cycle-1 fix L166); table.mojo
# re-exports the whole dispatch surface.

from config import EngineConfig, resolve_attn_route, resolve_paths
from diag import log_debug

from dispatch.keys import (
    ARCH_GFX1100,
    SHAPE_ANY,
    SHAPE_PREFILL_1022,
    SHAPE_PREFILL_512,
    SHAPE_ROW,
    SITE_DECODE_ATTENTION,
    SITE_DECODE_FFN_PAIR,
    SITE_DECODE_GEMV,
    SITE_DECODE_QKV,
    SITE_PREFILL_ATTENTION,
    SITE_PREFILL_GEMM,
    SITE_PREFILL_KV_APPEND,
    SITE_PREFILL_RESIDENCY,
    SITE_SPEC_VERIFY_RESIDENCY,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_DEQUANT_F16,
    VARIANT_DEQUANT_F16_ARENA,
    VARIANT_DEQUANT_F16_BIG,
    VARIANT_DEQUANT_F16_DBUF,
    VARIANT_DEQUANT_F16_FAST,
    VARIANT_FUSE_GATE_UP,
    VARIANT_FUSE_QKV,
    VARIANT_FUSE_QKV_MIXED_V,
    VARIANT_GATE_UP_SEPARATE_VDR,
    VARIANT_PREFILL_KV_APPEND_BATCH,
    VARIANT_PREFILL_RESIDENT,
    VARIANT_Q5K_VDR_HOIST,
    VARIANT_Q6K_VDR_R2,
    VARIANT_VDR,
    VARIANT_VERIFY_RESIDENT,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    DispatchDecision,
    DispatchKey,
    batch_class_of,
    type_name_of,
)
from dispatch.parser import parse_dispatch_table
from dispatch.resolution import DispatchTable
from dispatch.seeded import seeded_table

struct EffectiveFlags(Copyable, Movable):
    """The kernel-variant knobs after dispatch has spoken:
    the same bools the runners thread into the model (the
    six H3 knobs plus prefill_wmma_wide, added by the
    dispatch-default wave so the table's wide rows have
    somewhere to land, plus prefill_dequant_f16, added by
    Beat-It Wave 1 for its dequantize-once rows, plus
    prefill_dequant_f16_big, added by Beat-It Wave 2 for
    its big-tile variant rows, plus
    prefill_dequant_f16_fast, added by Beat-It Wave 3
    for its vectorized dequant rows, plus
    prefill_dequant_f16_dbuf, added by Beat-It Wave 4
    for its double-buffered big-tile variant rows, plus
    prefill_attn_gqa, added by Beat-It Wave 5 for
    its GQA-grouped attention variant rows, plus
    prefill_attn_gqa_splitdot, added by Beat-It
    Wave 12 for its split-dot attention variant
    (seeded in the dispatch table since the wave's
    2026-12-02 landing; the field also moves on an
    operator-set flag or an operator table's rows),
    plus
    prefill_resident, added by Beat-It Wave 6 for
    its device-resident prefill route rows, plus
    prefill_kv_append_batch, added by Beat-It Wave 7
    for its batched KV append rows, plus
    prefill_dequant_f16_arena, added by Beat-It Wave 8
    for its dequant provisioning variant rows, plus
    verify_resident, added by Beat-It Wave 10 for its
    device-resident verify route rows), plus
    gemv_q5k_hoist, added by Beat-It Wave 11 for its
    hoisted-header Q5_K head GEMV variant), plus
    gemv_q6k_r2, added by the critic cycle-1 lane
    (group L172) for its 2-row Q6_K GEMV variant
    (after decisions in the constructor, defaulted,
    like prefill_attn_upstream_bf16, so every existing
    positional construction keeps its meaning), plus
    prefill_attn_upstream_bf16, added by Pathways
    Stage 1 Half B for its upstream RDNA attention
    route (knob-selected only; the table seeds no rows
    for the variant until its card filing), plus
    every decision that produced them (so the caller can
    log or record the full story), plus the path
    resolution's text fields (Pathways Stage 1): the
    resolved route per path slot, recorded by
    dispatched_flags after the variant resolutions
    (design Part 2.3). The paths-owned slots carry the
    resolution's values; the slots whose selectors land
    in later stages (rope_recipe, weight_format,
    device_path, sample_path, attn_state_layers) carry
    their standing values until their axes build."""

    var gemv_wave32: Bool
    var fuse_gate_up: Bool
    var fuse_qkv: Bool
    var fuse_qkv_mixed_v: Bool
    var gemv_vdr: Bool
    var gemv_q5k_hoist: Bool
    var prefill_wmma: Bool
    var prefill_wmma_wide: Bool
    var prefill_dequant_f16: Bool
    var prefill_dequant_f16_big: Bool
    var prefill_dequant_f16_fast: Bool
    var prefill_dequant_f16_dbuf: Bool
    var prefill_attn_gqa: Bool
    var prefill_attn_gqa_splitdot: Bool
    var prefill_resident: Bool
    var prefill_kv_append_batch: Bool
    var prefill_dequant_f16_arena: Bool
    var verify_resident: Bool
    var decisions: List[DispatchDecision]
    # Pathways Stage 1: the resolved path combination,
    # as text (route values per slot), stamped by
    # dispatched_flags from config.paths' resolution.
    var preset: String
    var cache_dtype: String
    var cache_layout: String
    var matmul_operand: String
    var activation_dtype: String
    var rope_recipe: String
    var weight_format: String
    var device_path: String
    var sample_path: String
    var attn_state_layers: String
    # Pathways Stage 1 Half B: the upstream attention
    # route's flag (after decisions in the constructor,
    # defaulted, so every existing positional
    # construction keeps its meaning) and the resolved
    # attention route's name, stamped by
    # dispatched_flags from the paths resolution (the
    # telemetry combination record reads it).
    var prefill_attn_upstream_bf16: Bool
    var attn_route: String
    # Critic cycle-1 lane (group L172): the Q6_K r2
    # route's flag (after decisions in the constructor,
    # defaulted, so every existing positional
    # construction keeps its meaning).
    var gemv_q6k_r2: Bool

    def __init__(
        out self,
        gemv_wave32: Bool,
        fuse_gate_up: Bool,
        fuse_qkv: Bool,
        fuse_qkv_mixed_v: Bool,
        gemv_vdr: Bool,
        prefill_wmma: Bool,
        prefill_wmma_wide: Bool,
        prefill_dequant_f16: Bool,
        prefill_dequant_f16_big: Bool,
        prefill_dequant_f16_fast: Bool,
        prefill_dequant_f16_dbuf: Bool,
        prefill_attn_gqa: Bool,
        prefill_attn_gqa_splitdot: Bool,
        prefill_resident: Bool,
        prefill_kv_append_batch: Bool,
        prefill_dequant_f16_arena: Bool,
        verify_resident: Bool,
        gemv_q5k_hoist: Bool,
        var decisions: List[DispatchDecision],
        preset: String = "reference",
        cache_dtype: String = "f32",
        cache_layout: String = "contiguous",
        matmul_operand: String = "f32",
        activation_dtype: String = "f32",
        rope_recipe: String = "native",
        weight_format: String = "gguf",
        device_path: String = "gpu",
        sample_path: String = "host",
        attn_state_layers: String = "",
        prefill_attn_upstream_bf16: Bool = False,
        attn_route: String = "attn_f32",
        gemv_q6k_r2: Bool = False,
    ):
        self.gemv_wave32 = gemv_wave32
        self.fuse_gate_up = fuse_gate_up
        self.fuse_qkv = fuse_qkv
        self.fuse_qkv_mixed_v = fuse_qkv_mixed_v
        self.gemv_vdr = gemv_vdr
        self.gemv_q5k_hoist = gemv_q5k_hoist
        self.prefill_wmma = prefill_wmma
        self.prefill_wmma_wide = prefill_wmma_wide
        self.prefill_dequant_f16 = prefill_dequant_f16
        self.prefill_dequant_f16_big = prefill_dequant_f16_big
        self.prefill_dequant_f16_fast = prefill_dequant_f16_fast
        self.prefill_dequant_f16_dbuf = prefill_dequant_f16_dbuf
        self.prefill_attn_gqa = prefill_attn_gqa
        self.prefill_attn_gqa_splitdot = prefill_attn_gqa_splitdot
        self.prefill_resident = prefill_resident
        self.prefill_kv_append_batch = prefill_kv_append_batch
        self.prefill_dequant_f16_arena = prefill_dequant_f16_arena
        self.verify_resident = verify_resident
        self.decisions = decisions^
        self.preset = preset
        self.cache_dtype = cache_dtype
        self.cache_layout = cache_layout
        self.matmul_operand = matmul_operand
        self.activation_dtype = activation_dtype
        self.rope_recipe = rope_recipe
        self.weight_format = weight_format
        self.device_path = device_path
        self.sample_path = sample_path
        self.attn_state_layers = attn_state_layers
        self.prefill_attn_upstream_bf16 = prefill_attn_upstream_bf16
        self.attn_route = attn_route
        self.gemv_q6k_r2 = gemv_q6k_r2


def apply_dispatch(
    table: DispatchTable,
    arch: String,
    gemv_wave32: Bool,
    fuse_gate_up: Bool,
    fuse_qkv: Bool,
    fuse_qkv_mixed_v: Bool,
    gemv_vdr: Bool,
    prefill_wmma: Bool,
    prefill_wmma_wide: Bool,
    prefill_wmma_wide_set: Bool,
    prefill_dequant_f16: Bool = False,
    prefill_dequant_f16_set: Bool = False,
    prefill_dequant_f16_big: Bool = False,
    prefill_dequant_f16_big_set: Bool = False,
    prefill_dequant_f16_fast: Bool = False,
    prefill_dequant_f16_fast_set: Bool = False,
    prefill_dequant_f16_dbuf: Bool = False,
    prefill_dequant_f16_dbuf_set: Bool = False,
    prefill_attn_gqa: Bool = False,
    prefill_attn_gqa_set: Bool = False,
    prefill_resident: Bool = False,
    prefill_resident_set: Bool = False,
    prefill_kv_append_batch: Bool = False,
    prefill_kv_append_batch_set: Bool = False,
    prefill_dequant_f16_arena: Bool = False,
    prefill_dequant_f16_arena_set: Bool = False,
    fuse_gate_up_set: Bool = False,
    verify_resident: Bool = False,
    verify_resident_set: Bool = False,
    gemv_q5k_hoist: Bool = False,
    gemv_q5k_hoist_set: Bool = False,
    prefill_attn_gqa_splitdot: Bool = False,
    prefill_attn_gqa_splitdot_set: Bool = False,
    prefill_attn_upstream_bf16: Bool = False,
    prefill_attn_upstream_bf16_set: Bool = False,
    gemv_q6k_r2: Bool = False,
    gemv_q6k_r2_set: Bool = False,
) -> EffectiveFlags:
    """Apply the table to the operator's flag set.

    Called by the runners ONLY when tuned dispatch is on
    (config MOJO_ENGINE_TUNED_DISPATCH); with the feature
    off this function is never called and the flags reach
    the model untouched, launch-for-launch as before.

    Rules, all driven by the seeded evidence:
    - Decode GEMV: the table is asked once per K-quant
      type the GEMV family serves. VDR turns on only when
      every asked type resolves to it; any miss leaves the
      operator's own gemv_vdr value in place and the miss
      alarm stands in the decisions.
    - wave32: if the operator turned it on, the table is
      asked; its measured-loser rows force it back off
      with the loser alarm in the decisions. The table can
      never turn wave32 on.
    - Fusions: a hit on the gate/up pair key turns
      fuse_gate_up on; QKV resolves per V type: both the
      Q6_K and the Q4_K keys select the mixed-V pair
      (fuse_qkv AND fuse_qkv_mixed_v, the pair the tuning
      wave proved). The plain fusion has no seeded row
      (its F1-B citation measured nothing; see the
      seeded_table note, group L48) and is reached only
      through the operator knob.
    - Beat-It Wave 9 (2026-12-01): the gate/up pair is
      asked BY NAME for the gate_up_separate_vdr variant
      before the plain pair ask. A hit turns fuse_gate_up
      OFF: the wave-9 pricing measured the F1-B fused
      launch behind the two separate VDR launches it
      predates (189-192 us per layer against 161-173 us).
      An operator who explicitly set
      MOJO_ENGINE_FUSE_GATE_UP=1 (fuse_gate_up_set and
      fuse_gate_up) has opted out by name: the variant is
      never asked and the pair resolves exactly as before
      this wave, fused launch included. An operator-set
      False needs no veto (the pair already resolves
      separate). A table with no separate-pair row (an
      operator table) resolves through the plain ask
      exactly as before this wave.
    - Critic cycle-1 lane, group L172 (2026-12-03):
      the Q6_K r2 variant (the 2-row shared-scale-
      staging VDR kernel) is asked BY NAME at the Q6_K
      decode GEMV key after the VDR resolution, only
      when the VDR route stands AND the operator's
      MOJO_ENGINE_GEMV_Q6K_R2 knob is on. Unlike the
      wave-11 row below, this row is not a promotion:
      the table never asks for it on its own, so the
      default resolution is launch-for-launch the
      standing route. An operator who explicitly set
      the knob to 0 has opted out by name (the same
      state the default holds). The flag is consumed
      at the layer projections (the down and V
      projections are the served model's Q6_K decode
      GEMVs). A loser row for the variant forces the
      flag back off; a table with no r2 row leaves the
      operator's knob standing, as with every variant.
    - Beat-It Wave 11 (2026-12-01): the Q5_K head GEMV
      variant (the hoisted-header VDR kernel) is asked
      BY NAME at the Q5_K decode GEMV key after the VDR
      resolution, and only when the VDR route stands
      (it is a variant OF that route: same assignment,
      tile, and per-row arithmetic, with each
      super-block's header loaded once per row instead
      of once per half; bit-identical by construction).
      An operator who explicitly set
      MOJO_ENGINE_GEMV_Q5K_HOIST=0 (gemv_q5k_hoist_set
      and not gemv_q5k_hoist) has opted out by name: the
      variant is never asked and the head resolves to
      the plain VDR kernel exactly as before this wave.
      An operator-set True stands as set. The flag is
      consumed at the output projection only (the head
      is the served model's only Q5_K decode GEMV); a
      table with no hoist row resolves nothing here.
    - Prefill: both measured shape classes are asked.
      PRECEDENCE RULE (dispatch-default wave): the seeded
      rows carry the wide tile first (it beat the F2 tile
      at both shapes on card), so plain resolution selects
      wide and sets prefill_wmma AND prefill_wmma_wide.
      An operator who explicitly set
      MOJO_ENGINE_PREFILL_WMMA_WIDE=0 (prefill_wmma_wide_set
      and not prefill_wmma_wide) has opted out of wide by
      name: dispatch then asks for the F2 variant
      specifically and wide stays off, so the explicit
      opt-out falls back to the F2 resolution. An
      operator-set wide=True stands as set and keeps
      prefill_wmma on with it (the pair the model
      requires). A table with no wide rows (an operator
      table) resolves prefill to its F2 row exactly as
      before this wave.
    - Prefill dequantize-once (Beat-It Wave 1,
      2026-12-01): at each prefill shape the table is
      asked BY NAME for the dequant_f16 variant before
      the wide/F2 story; a hit sets prefill_dequant_f16,
      and the layer then takes that route for byte slots
      (it supersedes the WMMA flags there). An operator
      who explicitly set MOJO_ENGINE_PREFILL_DEQUANT_F16
      =0 (prefill_dequant_f16_set and not the flag) has
      opted out by name: the variant is never asked and
      prefill resolves exactly as before this wave (the
      wide rows, or the F2 fallback under a wide
      opt-out). An operator-set dequant_f16=True stands
      as set. A table with no dequant rows resolves
      nothing here and the operator's value is the floor,
      as with every variant.
    - Prefill dequantize-once, big tile (Beat-It Wave 2,
      2026-12-01): the dequant_f16_big variant is a
      variant OF the dequant route (same dequantize-once
      pass, the 128x64-tile kernel), so at each prefill
      shape it is asked BY NAME ahead of dequant_f16,
      and only when neither opt-out stands: an explicit
      MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 falls back
      to the wave-1 dequant resolution, and an explicit
      MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the big
      variant too (it never engages without its route).
      A hit sets prefill_dequant_f16_big AND
      prefill_dequant_f16 (the route stands with its
      big kernel). An operator-set big=True stands the
      same way, unless the dequant opt-out blocks it.
    - Prefill dequantize-once, fast pass (Beat-It
      Wave 3, 2026-12-01): the dequant_f16_fast variant
      is a variant OF the dequant route's pass (the
      vectorized kernels fill the same F16 scratch with
      bit-identical operands), so at each prefill shape
      it is asked BY NAME ahead of dequant_f16_big, and
      only when neither opt-out stands: an explicit
      MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0 falls back
      to the big/wave-1 resolution, and an explicit
      MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the fast
      variant too (it never engages without its route).
      A hit sets prefill_dequant_f16_fast AND
      prefill_dequant_f16. An operator-set fast=True
      stands the same way, unless the dequant opt-out
      blocks it. Fast and big compose: both flags can
      stand together (the fast pass fills the scratch,
      the big kernel consumes it).
    - Prefill dequantize-once, double-buffered big tile
      (Beat-It Wave 4, 2026-12-01): the
      dequant_f16_dbuf variant is a variant OF the big
      kernel (same tile, same operands, two LDS buffer
      sets so the next K step's loads hide behind the
      current step's math), so at each prefill shape it
      is asked BY NAME ahead of dequant_f16_fast and
      dequant_f16_big, and only when no opt-out stands:
      an explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF
      =0 falls back to the fast/big/wave-1 resolution,
      an explicit MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0
      blocks it (it never engages without its kernel),
      and an explicit MOJO_ENGINE_PREFILL_DEQUANT_F16=0
      blocks it too (it never engages without its
      route). A hit sets prefill_dequant_f16_dbuf AND
      prefill_dequant_f16_big AND prefill_dequant_f16.
      An operator-set dbuf=True stands the same way,
      unless the dequant or big opt-out blocks it. Dbuf
      and fast compose: both flags can stand together
      (the fast pass fills the scratch, the dbuf kernel
      consumes it).
    - Prefill dequantize-once, arena provisioning
      (Beat-It Wave 8, 2026-12-01): the
      dequant_f16_arena variant is a provisioning
      variant OF the dequant route (the runtime's one
      grow-only F16 arena replaces the per-call scratch
      allocation, and the route's output buffer skips
      its zero-fill; operands, kernels, and launch
      order are unchanged), so at each prefill shape it
      is asked BY NAME on the prefill GEMM site,
      independently of which kernel variant of the
      route stands, and only when neither opt-out
      stands: an explicit
      MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA=0 falls
      back to the per-call provisioning, and an
      explicit MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks
      it (it never engages without its route). A hit
      sets prefill_dequant_f16_arena alone (the route
      and kernel flags resolve on their own precedence
      above). An operator-set arena=True stands the
      same way, unless the dequant opt-out blocks it.
    - Beat-It Wave 5: the GQA-grouped attention
      variant asks at (prefill.attention, model
      type, shape, arch, "b12p") for both bench
      shapes unless the operator opted out of it.
      It composes with every projection route (the
      grouped kernel consumes the same Q rows and
      cache layout). An operator-set attn_gqa flag
      stands as set.
    - Beat-It Wave 12: the split-dot attention
      variant asks at (prefill.attention, model
      type, shape, arch, "b12p") for both bench
      shapes unless the operator opted out of it
      or out of the grouped route it restructures.
      The ask runs only when the table rows the
      variant at all; the seeded table rows it
      since the wave's 2026-12-02 landing (David's
      grant of the gate's second named exception),
      so a default config's decisions record the
      two split-dot hits, and an operator table
      without the rows resolves attention exactly
      as before this wave. A hit sets the
      grouped flag beside it (the split-dot kernel
      is the grouped kernel restructured, and the
      step reads split-dot first). An operator-set
      attn_gqa_splitdot flag stands as set.
    - Beat-It Wave 6: the device-resident prefill
      route asks at (prefill.residency, model type,
      shape, arch, "b12p") for both bench shapes
      unless the operator opted out of it. It
      composes with every projection and attention
      variant (the resident chain runs the same
      kernels over the same values; only the batch's
      host crossings change). An operator-set
      resident flag stands as set.
    - Beat-It Wave 10: the device-resident verify
      route asks BY NAME at (spec.verify_residency,
      "any", "any", arch, "b2_11") - one ask, not per
      shape: the route is a property of the verify
      forward, not of a prompt shape - unless the
      operator opted out of it with an explicit
      MOJO_ENGINE_SPEC_VERIFY_RESIDENT=0. It composes
      with the verify GEMV band (the resident chain
      runs the same verify projections over the same
      values; only the block's host crossings
      change). An operator-set verify_resident flag
      stands as set.
    - Pathways Stage 1 Half B: the upstream RDNA
      attention variant is NOT asked at all. The table
      seeds no rows for attn_upstream_bf16 (the seeding
      law: rows wait for the card filing that measures
      the route in this engine), so the flag is exactly
      the operator's knob value: set stands, unset
      stays off, and no table - seeded or operator -
      can wake the route in this stage. Its legality is
      not the table's business either: the combination
      check against the resolved cache route runs in
      dispatched_flags, after this function, through
      the paths resolution.
    A miss never clears an operator-set flag and never
    sets one. The named exceptions above are not misses:
    a measured-loser verdict (wave32) and the dequant
    family's opt-out vetoes (big, fast, dbuf, arena) DO
    clear operator-set flags, by name, with the decision
    recorded.
    """
    var decisions = List[DispatchDecision]()
    var out_wave32 = gemv_wave32
    var out_gate_up = fuse_gate_up
    var out_qkv = fuse_qkv
    var out_mixed_v = fuse_qkv_mixed_v
    var out_vdr = gemv_vdr
    var out_wmma = prefill_wmma
    var out_wide = prefill_wmma_wide
    var out_dequant_f16 = prefill_dequant_f16
    var out_dequant_f16_big = prefill_dequant_f16_big
    var out_dequant_f16_fast = prefill_dequant_f16_fast
    var out_dequant_f16_dbuf = prefill_dequant_f16_dbuf
    var out_attn_gqa = prefill_attn_gqa
    var out_attn_gqa_splitdot = prefill_attn_gqa_splitdot
    var out_resident = prefill_resident
    var out_kv_append_batch = prefill_kv_append_batch
    var out_dequant_f16_arena = prefill_dequant_f16_arena
    var out_verify_resident = verify_resident
    var out_q5k_hoist = gemv_q5k_hoist
    var out_q6k_r2 = gemv_q6k_r2
    var out_attn_upstream = prefill_attn_upstream_bf16

    var vdr_all = True
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        var d = table.resolve_and_log(
            DispatchKey(SITE_DECODE_GEMV, t, SHAPE_ROW, arch, "b1")
        )
        if not d.hit or d.variant != VARIANT_VDR:
            vdr_all = False
        decisions.append(d^)
    if vdr_all:
        out_vdr = True

    # Critic cycle-1 lane (L172): the Q6_K r2 variant is
    # asked by name at the Q6_K decode GEMV key, only
    # when the VDR route stands and the operator's knob
    # is on. The knob is the gate: unset or explicitly
    # 0, the ask never runs and Q6_K resolves to the
    # plain VDR kernel exactly as before this lane.
    if out_vdr and gemv_q6k_r2:
        var dq6 = table.variant_decision(
            DispatchKey(SITE_DECODE_GEMV, "Q6_K", SHAPE_ROW, arch, "b1"),
            VARIANT_Q6K_VDR_R2,
        )
        if dq6.hit:
            out_q6k_r2 = True
        elif dq6.loser:
            out_q6k_r2 = False
        decisions.append(dq6^)

    # Beat-It Wave 11: the hoisted-header Q5_K variant is
    # asked by name at the Q5_K decode GEMV key, only
    # when the VDR route stands and the operator's
    # explicit 0 does not veto it.
    var q5k_hoist_opt_out = gemv_q5k_hoist_set and not gemv_q5k_hoist
    if out_vdr and not q5k_hoist_opt_out:
        var dh11 = table.variant_decision(
            DispatchKey(SITE_DECODE_GEMV, "Q5_K", SHAPE_ROW, arch, "b1"),
            VARIANT_Q5K_VDR_HOIST,
        )
        if dh11.hit:
            out_q5k_hoist = True
        decisions.append(dh11^)

    if gemv_wave32:
        # The wave32 question is variant-shaped: what does
        # the table say about wave32 itself at this key?
        # A loser verdict forces the flag back off and the
        # decision carries the alarm. A hit (only possible
        # from an operator table that deliberately marks
        # wave32 selectable) leaves the operator's value.
        var d = table.variant_decision(
            DispatchKey(
                SITE_DECODE_GEMV, "Q4_K", SHAPE_ROW, arch, "b1"
            ),
            VARIANT_WAVE32,
        )
        if d.loser:
            out_wave32 = False
            _ = log_debug("dispatch", d.alarm)
        decisions.append(d^)

    # Beat-It Wave 9: the separate-VDR-pair variant is
    # asked by name first, unless the operator's explicit
    # fused setting stands as the named opt-out.
    var gate_up_opt_out = fuse_gate_up_set and fuse_gate_up
    var dgu_done = False
    if not gate_up_opt_out:
        var dgu9 = table.variant_decision(
            DispatchKey(
                SITE_DECODE_FFN_PAIR, SHAPE_ANY, SHAPE_ANY, arch, "b1"
            ),
            VARIANT_GATE_UP_SEPARATE_VDR,
        )
        if dgu9.hit:
            out_gate_up = False
            decisions.append(dgu9^)
            dgu_done = True
        elif dgu9.loser:
            # A loser row for the variant is loud, then
            # the plain ask below still answers the pair.
            decisions.append(dgu9^)
    if not dgu_done:
        var dgu = table.resolve_and_log(
            DispatchKey(
                SITE_DECODE_FFN_PAIR, SHAPE_ANY, SHAPE_ANY, arch, "b1"
            )
        )
        if dgu.hit and dgu.variant == VARIANT_FUSE_GATE_UP:
            out_gate_up = True
        decisions.append(dgu^)

    for t in ["Q6_K", "Q4_K"]:
        var d = table.resolve_and_log(
            DispatchKey(SITE_DECODE_QKV, t, SHAPE_ROW, arch, "b1")
        )
        if d.hit and d.variant == VARIANT_FUSE_QKV:
            out_qkv = True
        if d.hit and d.variant == VARIANT_FUSE_QKV_MIXED_V:
            out_qkv = True
            out_mixed_v = True
        decisions.append(d^)

    # Prefill, under the precedence rule in the docstring:
    # both measured shapes are asked, so the decisions
    # record the full prefill story. The Beat-It
    # dequantize-once variant is asked BY NAME first at
    # each shape (it leads the precedence when it hits;
    # the wide/F2 resolution below still runs and is
    # recorded, and the layer takes the dequant route
    # whenever the flag stands).
    var wide_opt_out = prefill_wmma_wide_set and not prefill_wmma_wide
    var dequant_opt_out = prefill_dequant_f16_set and not prefill_dequant_f16
    var big_opt_out = (
        prefill_dequant_f16_big_set and not prefill_dequant_f16_big
    )
    var fast_opt_out = (
        prefill_dequant_f16_fast_set and not prefill_dequant_f16_fast
    )
    var dbuf_opt_out = (
        prefill_dequant_f16_dbuf_set and not prefill_dequant_f16_dbuf
    )
    var attn_gqa_opt_out = (
        prefill_attn_gqa_set and not prefill_attn_gqa
    )
    var attn_splitdot_opt_out = (
        prefill_attn_gqa_splitdot_set and not prefill_attn_gqa_splitdot
    )
    var resident_opt_out = (
        prefill_resident_set and not prefill_resident
    )
    var kv_append_batch_opt_out = (
        prefill_kv_append_batch_set and not prefill_kv_append_batch
    )
    var arena_opt_out = (
        prefill_dequant_f16_arena_set and not prefill_dequant_f16_arena
    )
    var verify_resident_opt_out = (
        verify_resident_set and not verify_resident
    )
    if dequant_opt_out:
        # The route opt-out vetoes the variants outright:
        # big and fast never engage without their route,
        # even when the operator set them beside the
        # opt-out.
        out_dequant_f16_big = False
        out_dequant_f16_fast = False
    if dequant_opt_out or big_opt_out:
        # The dbuf variant never engages without its
        # route or without its kernel: the route opt-out
        # and the big opt-out both veto it outright, even
        # when the operator set it beside either opt-out.
        out_dequant_f16_dbuf = False
    if dequant_opt_out:
        # The arena variant never engages without its
        # route: the route opt-out vetoes it outright,
        # even when the operator set it beside the
        # opt-out.
        out_dequant_f16_arena = False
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
                out_dequant_f16_dbuf = True
                out_dequant_f16_big = True
                out_dequant_f16 = True
            if du.loser:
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
                out_attn_gqa = True
            if da.loser:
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
                out_attn_gqa_splitdot = True
                out_attn_gqa = True
            if ds.loser:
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
                out_resident = True
            if dr.loser:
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
                out_kv_append_batch = True
            if dk.loser:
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
                out_dequant_f16_arena = True
            if dn.loser:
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
                out_dequant_f16_fast = True
                out_dequant_f16 = True
            if df.loser:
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
                out_dequant_f16_big = True
                out_dequant_f16 = True
            if db.loser:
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
                out_dequant_f16 = True
            if dd.loser:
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
                out_wmma = True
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
                out_wmma = True
                out_wide = True
            elif d.hit and d.variant == VARIANT_WMMA:
                out_wmma = True
            decisions.append(d^)
    # Beat-It Wave 10: the resident verify route is
    # asked BY NAME once (it is a property of the
    # verify forward, not of a prefill shape), unless
    # the operator's explicit opt-out stands.
    if not verify_resident_opt_out:
        var dv = table.variant_decision(
            DispatchKey(
                SITE_SPEC_VERIFY_RESIDENCY,
                "any",
                SHAPE_ANY,
                arch,
                "b2_11",
            ),
            VARIANT_VERIFY_RESIDENT,
        )
        if dv.hit:
            out_verify_resident = True
        if dv.loser:
            _ = log_debug("dispatch", dv.alarm)
        decisions.append(dv^)
    if prefill_wmma_wide:
        # An operator-set wide stands, and the pair stays
        # constructible: wide is a variant of the WMMA
        # path, never a path of its own.
        out_wide = True
        out_wmma = True
    if prefill_dequant_f16:
        # An operator-set dequantize-once flag stands as
        # set (it is a full route of its own at the GEMM
        # seam, not a variant of another path).
        out_dequant_f16 = True
    if prefill_dequant_f16_big and not dequant_opt_out:
        # An operator-set big-tile flag stands with its
        # route (the big kernel is the dequant route's
        # kernel, so the route flag stands with it). The
        # dequant opt-out blocks it: big never engages
        # without its route.
        out_dequant_f16_big = True
        out_dequant_f16 = True
    if prefill_dequant_f16_fast and not dequant_opt_out:
        # An operator-set fast flag stands with its route
        # (the fast kernels are the dequant route's pass,
        # so the route flag stands with it). The dequant
        # opt-out blocks it: fast never engages without
        # its route.
        out_dequant_f16_fast = True
        out_dequant_f16 = True
    if (
        prefill_dequant_f16_dbuf
        and not dequant_opt_out
        and not big_opt_out
    ):
        # An operator-set dbuf flag stands with its
        # kernel and its route (the dbuf kernel is the
        # big kernel's staging variant, so both flags
        # stand with it). The dequant opt-out and the
        # big opt-out both block it: dbuf never engages
        # without its route or its kernel.
        out_dequant_f16_dbuf = True
        out_dequant_f16_big = True
        out_dequant_f16 = True
    if prefill_dequant_f16_arena and not dequant_opt_out:
        # An operator-set arena flag stands (it is a
        # provisioning variant of the dequant route, so
        # it needs no kernel flag of its own). The
        # dequant opt-out blocks it: the arena never
        # engages without its route.
        out_dequant_f16_arena = True

    return EffectiveFlags(
        out_wave32,
        out_gate_up,
        out_qkv,
        out_mixed_v,
        out_vdr,
        out_wmma,
        out_wide,
        out_dequant_f16,
        out_dequant_f16_big,
        out_dequant_f16_fast,
        out_dequant_f16_dbuf,
        out_attn_gqa,
        out_attn_gqa_splitdot,
        out_resident,
        out_kv_append_batch,
        out_dequant_f16_arena,
        out_verify_resident,
        out_q5k_hoist,
        decisions^,
        prefill_attn_upstream_bf16=out_attn_upstream,
        gemv_q6k_r2=out_q6k_r2,
    )


def dispatched_flags(config: EngineConfig) raises -> EffectiveFlags:
    """The runners' one wiring point: the effective
    kernel-variant flags for a config.

    Feature off (MOJO_ENGINE_TUNED_DISPATCH=0, the
    reversal setting since the 2026-11-30 promotion made
    the feature default-on): the config's own flags come
    back untouched and NO variant resolution runs, so
    construction is launch-for-launch the pre-H3 tree.
    Feature on: the table (the operator spec when one is
    configured, else the seeded table) is applied over
    the config's flags; a malformed operator spec
    refuses BY NAME here, at construction time, before
    any model is built. On BOTH branches, the path
    combination (config.paths, Pathways Stage 1) is
    then resolved and recorded on the record's text
    fields: path legality is not part of the tuned
    table, so an illegal combination refuses by name
    here even with tuned dispatch off. An explicitly
    set matmul operand knob then binds the prefill
    flags as a constraint (Pathways Stage 2, the
    fuse_gate_up_set pattern; see the code at the
    resolve_paths call).
    """
    var flags: EffectiveFlags
    if not config.dispatch.tuned_dispatch:
        flags = EffectiveFlags(
            config.kernels.gemv_wave32,
            config.kernels.fuse_gate_up,
            config.kernels.fuse_qkv,
            config.kernels.fuse_qkv_mixed_v,
            config.kernels.gemv_vdr,
            config.prefill.wmma,
            config.prefill.wmma_wide,
            config.prefill.dequant_f16,
            config.prefill.dequant_f16_big,
            config.prefill.dequant_f16_fast,
            config.prefill.dequant_f16_dbuf,
            config.prefill.attn_gqa,
            config.prefill.attn_gqa_splitdot,
            config.prefill.resident,
            config.prefill.kv_append_batch,
            config.prefill.dequant_f16_arena,
            config.spec.verify_resident,
            config.kernels.gemv_q5k_hoist,
            List[DispatchDecision](),
            prefill_attn_upstream_bf16=config.prefill.attn_upstream_bf16,
            gemv_q6k_r2=config.kernels.gemv_q6k_r2,
        )
    else:
        var table: DispatchTable
        if config.dispatch.table_spec != "":
            table = parse_dispatch_table(config.dispatch.table_spec)
        else:
            table = seeded_table()
        flags = apply_dispatch(
        table,
        config.dispatch.arch,
        config.kernels.gemv_wave32,
        config.kernels.fuse_gate_up,
        config.kernels.fuse_qkv,
        config.kernels.fuse_qkv_mixed_v,
        config.kernels.gemv_vdr,
        config.prefill.wmma,
        config.prefill.wmma_wide,
        config.prefill.wmma_wide_set,
        config.prefill.dequant_f16,
        config.prefill.dequant_f16_set,
        config.prefill.dequant_f16_big,
        config.prefill.dequant_f16_big_set,
        config.prefill.dequant_f16_fast,
        config.prefill.dequant_f16_fast_set,
        config.prefill.dequant_f16_dbuf,
        config.prefill.dequant_f16_dbuf_set,
        config.prefill.attn_gqa,
        config.prefill.attn_gqa_set,
        config.prefill.resident,
        config.prefill.resident_set,
        config.prefill.kv_append_batch,
        config.prefill.kv_append_batch_set,
        config.prefill.dequant_f16_arena,
        config.prefill.dequant_f16_arena_set,
        config.kernels.fuse_gate_up_set,
        config.spec.verify_resident,
        config.spec.verify_resident_set,
        config.kernels.gemv_q5k_hoist,
        config.kernels.gemv_q5k_hoist_set,
        config.prefill.attn_gqa_splitdot,
        config.prefill.attn_gqa_splitdot_set,
        config.prefill.attn_upstream_bf16,
        config.prefill.attn_upstream_bf16_set,
        config.kernels.gemv_q6k_r2,
        config.kernels.gemv_q6k_r2_set,
    )
    # Path resolution (Pathways Stage 1, design Part
    # 2.3): after the standing variant resolutions, the
    # combination is resolved here, on both branches, so
    # an illegal combination refuses by name even with
    # tuned dispatch off (the paths are not part of the
    # tuned table), and the resolved route values are
    # recorded on the flags as text fields. The slots
    # whose selectors land in later stages keep their
    # standing values from the struct's defaults: rope
    # native, weights gguf, device gpu, sampler host,
    # no state layers.
    var resolved = resolve_paths(config.paths)
    flags.preset = resolved.preset
    flags.cache_dtype = resolved.cache_dtype
    flags.cache_layout = resolved.cache_layout
    flags.matmul_operand = resolved.matmul_operand
    flags.activation_dtype = resolved.activation_dtype
    # The matmul operand constraint (Pathways Stage 2,
    # design Part 2.2): MOJO_ENGINE_MATMUL_OPERAND is
    # the operator's constraint on the prefill.gemm
    # selection, and it binds only when EXPLICITLY set
    # (the fuse_gate_up_set pattern: an unset knob
    # constrains nothing, so the default combination -
    # whose standing rows select the F16-operand route -
    # does not move). An explicit setting wins over the
    # variant resolutions above, on both branches, and
    # every application emits its paths.operand line:
    # - f32: no 16-bit-operand route may stand. The
    #   dequant_f16 family and the WMMA family both
    #   stage 16-bit operands for the tensor cores, so
    #   their flags are vetoed and prefill falls back
    #   to the reference F32 GEMM resolution.
    # - f16: the F16-operand route must stand: the base
    #   dequant flag is set (an operator-set True stands
    #   as set, the variant pattern); the family's own
    #   variant flags keep the resolution they earned
    #   above.
    # - bf16: refused in resolve_paths just above
    #   (path_route_unbuilt, the dequant_bf16 kernel
    #   pair is the owed follow-on); never reaches here.
    if config.paths.matmul_operand_set:
        if resolved.matmul_operand == "f32":
            flags.prefill_dequant_f16 = False
            flags.prefill_dequant_f16_big = False
            flags.prefill_dequant_f16_fast = False
            flags.prefill_dequant_f16_dbuf = False
            flags.prefill_dequant_f16_arena = False
            flags.prefill_wmma = False
            flags.prefill_wmma_wide = False
            _ = log_debug(
                "paths",
                "paths.operand constraint=f32"
                " vetoed=dequant_f16_family,wmma_family",
            )
        elif resolved.matmul_operand == "f16":
            flags.prefill_dequant_f16 = True
            _ = log_debug(
                "paths",
                "paths.operand constraint=f16 route=dequant_f16",
            )
    # The attention slot (Pathways Stage 1 Half B): its
    # selector is the prefill knob, resolved here
    # against the combination's cache route, on both
    # branches like every path legality. The resolution
    # emits the slot's paths.slot line and refuses the
    # upstream route on a non-BF16/FP8 cache by name
    # (path_combo_upstream_attn_needs_bf16_or_fp8_
    # cache); the resolved route name is stamped on the
    # record for the telemetry combination event.
    flags.attn_route = resolve_attn_route(
        flags.prefill_attn_upstream_bf16,
        resolved.cache_dtype,
        "knob" if config.prefill.attn_upstream_bf16_set else "default",
    )
    return flags^

