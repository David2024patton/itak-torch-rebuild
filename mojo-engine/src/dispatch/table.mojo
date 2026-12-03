# table.mojo - Wave H3: tuned dispatch with a named-miss
# alarm.
#
# The field's speed lives in dispatch tables keyed by
# (weight type, shape class, architecture) - AITER's tuned
# CSVs are the purest form - and the field's silent failure
# lives there too: AITER PR #3911 documents a tuned-key
# miss silently costing about 8 percent, because a missing
# key never errors, it just runs slow (evidence: the
# every-engine teardown report, section "Kernels and
# tuning tables"). This module is the engine's table, built
# against that failure mode:
#
#   - A key is (site, tensor_type, shape_class, arch,
#     batch_class). Batch class is a first-class dimension
#     because the RAD source study found a hand-written
#     table doing exactly that (integer dot-product path
#     below batch 12, WMMA at 12 and up), and this engine's
#     own shapes split the same way: decode is batch 1, the
#     speculative verify band is 2..8, the batched prefill
#     route starts at 16.
#   - A MISS IS LOUD. Resolution returns a decision that
#     carries the alarm line, and resolve_and_log emits it
#     through the diag seam (phase "dispatch"): the key,
#     the fallback taken, and why. Nothing falls back
#     silently.
#   - A measured LOSER is recorded, never selected. The
#     wave32 striping measured 18.5 percent slower decode
#     on this card (bench/mojo-engine-wave-f1b-2026-11-29
#     .md); its entries sit in the seeded table marked
#     selectable=False, so a lookup that reaches one
#     resolves as a named loser alarm with the reference
#     fallback, and a table edit cannot promote it without
#     also flipping the selectable mark in the open.
#   - The table is DATA. The seeded table is a list built
#     by seeded_table(); an operator table arrives as text
#     through config (MOJO_ENGINE_DISPATCH_TABLE) and is
#     parsed by parse_dispatch_table with named refusals.
#     Editing the data changes dispatch with no recompile;
#     the tests prove it.
#
# Seeding law: an entry exists ONLY where a bench note
# filed in this repo measured the variant on the real card
# (RX 7900 XTX, gfx1100). Every entry carries its citation
# (the note's file name) and its measured result in plain
# text. Variants with no filed measurement do not get
# entries; their keys miss loudly instead.
#
# Identity law: entry.identity is True only where the
# variant's arithmetic is the reference path's own (the
# reference variant itself, and the verify GEMV twin, which
# delegates per row to the decode GEMV twin and is proven
# bit-identical on host). Everything else carries the
# tolerance class its wave declared (fp16-class for WMMA,
# golden-gated card proof for the fusions and VDR), and the
# pairing test mode (tests/test_dispatch_pairing.mojo)
# checks each entry against the reference path under
# exactly that claim.

from config import EngineConfig, resolve_attn_route, resolve_paths
from diag import log_debug

# Variant names (the strings the seeded table and operator
# tables use; the flag-application seam below maps them
# onto the engine's existing kernel-variant knobs).
comptime VARIANT_REFERENCE = "reference"
comptime VARIANT_VDR = "vdr"
comptime VARIANT_WAVE32 = "wave32"
comptime VARIANT_FUSE_GATE_UP = "fuse_gate_up"
# Beat-It Wave 9 (2026-12-01): the gate/up pair as two
# separate VDR GEMV launches. Not a kernel: the route the
# layer already takes when fuse_gate_up is off, named as
# a variant so the table can select it from evidence (the
# F1-B fused launch predates the VDR kernels and the
# wave-9 pricing measured it behind them).
comptime VARIANT_GATE_UP_SEPARATE_VDR = "gate_up_separate_vdr"
comptime VARIANT_Q5K_VDR_HOIST = "q5k_vdr_hoist"
comptime VARIANT_FUSE_QKV = "fuse_qkv"
comptime VARIANT_FUSE_QKV_MIXED_V = "fuse_qkv_mixed_v"
comptime VARIANT_WMMA = "wmma"
comptime VARIANT_WMMA_WIDE = "wmma_wide"
comptime VARIANT_DEQUANT_F16 = "dequant_f16"
comptime VARIANT_DEQUANT_F16_BIG = "dequant_f16_big"
comptime VARIANT_DEQUANT_F16_FAST = "dequant_f16_fast"
comptime VARIANT_DEQUANT_F16_DBUF = "dequant_f16_dbuf"
comptime VARIANT_DEQUANT_F16_ARENA = "dequant_f16_arena"
comptime VARIANT_ATTN_GQA = "attn_gqa"
comptime VARIANT_ATTN_GQA_SPLITDOT = "attn_gqa_splitdot"
# Pathways Stage 1 Half B (2026-12-02): the standing
# attention route family (this engine's own tiled
# kernels, the reference for the attention slot) and
# the upstream RDNA flash attention route over the
# BF16 cache's rows. The upstream variant is NOT
# seeded in the table (the seeding law: its rows wait
# for the Half B card filing that measures it); the
# operator knob MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_
# BF16 is its only selector until then.
comptime VARIANT_ATTN_F32 = "attn_f32"
comptime VARIANT_ATTN_UPSTREAM_BF16 = "attn_upstream_bf16"
comptime VARIANT_PREFILL_RESIDENT = "prefill_resident"
comptime VARIANT_PREFILL_KV_APPEND_BATCH = "prefill_kv_append_batch"
comptime VARIANT_VERIFY_GEMV = "verify_gemv"
comptime VARIANT_VERIFY_RESIDENT = "verify_resident"

# Call sites (the layer-kind dimension of the key).
comptime SITE_DECODE_GEMV = "decode.gemv"
comptime SITE_DECODE_FFN_PAIR = "decode.ffn_pair"
comptime SITE_DECODE_QKV = "decode.qkv"
comptime SITE_PREFILL_GEMM = "prefill.gemm"
comptime SITE_PREFILL_ATTENTION = "prefill.attention"
# Pathways Stage 1 Half B: the decode attention site
# exists as a name from this stage (design Part 6).
# Nothing is seeded at it and no flag resolves there
# yet: the upstream route landed at prefill.attention
# only, because upstream attention was spiked and
# compile-proven at prefill shapes while its batch-1
# decode service is unmeasured (the design's open
# question upstream_attn_decode_shape); decode keeps
# resolving to the standing route until the Half B
# card stage prices the decode shape.
comptime SITE_DECODE_ATTENTION = "decode.attention"
comptime SITE_PREFILL_RESIDENCY = "prefill.residency"
comptime SITE_PREFILL_KV_APPEND = "prefill.kv_append"
comptime SITE_SPEC_VERIFY = "spec.verify"
comptime SITE_SPEC_VERIFY_RESIDENCY = "spec.verify_residency"

# Shape classes.
comptime SHAPE_ROW = "row"
comptime SHAPE_ANY = "any"
comptime SHAPE_PREFILL_512 = "tokens_512"
comptime SHAPE_PREFILL_1022 = "tokens_1022plus"

# The one arch the seeded measurements exist for. Other
# archs miss loudly by design: no measurement, no entry.
comptime ARCH_GFX1100 = "gfx1100"

# Fallback variant on any miss or loser: the plain
# reference path, which is always correct.
comptime DISPATCH_FALLBACK = VARIANT_REFERENCE


def batch_class_of(batch: Int) raises -> String:
    """The batch-width class of a launch width.

    Boundaries from evidence, not taste: 1 is decode; 2..11
    holds the speculative verify band (2..8 by config) and
    stays under the batch-12 kernel-family switch the RAD
    study documented; 12 and up is the batched class this
    engine's prefill route lives in (16 and up by the
    Wave E crossover knob). A non-positive width is a
    caller bug and refuses by name.
    """
    if batch <= 0:
        raise Error(
            "dispatch_bad_batch: batch width must be positive, got "
            + String(batch)
        )
    if batch == 1:
        return "b1"
    if batch < 12:
        return "b2_11"
    return "b12p"


def type_name_of(type_id: Int) -> String:
    """The GGUF tensor type name for a type id, matching
    the names the loader and the census use. Unknown ids
    name themselves numerically so a dispatch key built
    from one still reads plainly in an alarm line."""
    if type_id == 0:
        return "F32"
    if type_id == 1:
        return "F16"
    if type_id == 12:
        return "Q4_K"
    if type_id == 13:
        return "Q5_K"
    if type_id == 14:
        return "Q6_K"
    return "type_" + String(type_id)


struct DispatchKey(Copyable, Movable):
    """One dispatch key: (site, tensor type, shape class,
    arch, batch class). All fields are text on purpose: the
    table is data, an operator table is text, and an alarm
    line must read exactly like the key that missed."""

    var site: String
    var tensor_type: String
    var shape_class: String
    var arch: String
    var batch_class: String

    def __init__(
        out self,
        site: String,
        tensor_type: String,
        shape_class: String,
        arch: String,
        batch_class: String,
    ):
        self.site = site
        self.tensor_type = tensor_type
        self.shape_class = shape_class
        self.arch = arch
        self.batch_class = batch_class

    def describe(self) -> String:
        """The key as one line, the form alarm lines use."""
        return (
            "site="
            + self.site
            + " type="
            + self.tensor_type
            + " shape="
            + self.shape_class
            + " arch="
            + self.arch
            + " batch="
            + self.batch_class
        )

    def matches(self, other: DispatchKey) -> Bool:
        return (
            self.site == other.site
            and self.tensor_type == other.tensor_type
            and self.shape_class == other.shape_class
            and self.arch == other.arch
            and self.batch_class == other.batch_class
        )


struct DispatchEntry(Copyable, Movable):
    """One table row: a key, the variant it selects, and
    the evidence for the row.

    selectable=False marks a measured loser: the row is in
    the table so the knowledge is data, and resolution
    treats it as a named loser alarm, never a selection.
    identity states the correctness claim the pairing test
    mode checks: True = byte-identical to the reference
    path; False = the wave's declared tolerance class,
    named in tolerance.
    """

    var key: DispatchKey
    var variant: String
    var selectable: Bool
    var identity: Bool
    var tolerance: String
    var citation: String
    var measured: String

    def __init__(
        out self,
        key: DispatchKey,
        variant: String,
        selectable: Bool,
        identity: Bool,
        tolerance: String,
        citation: String,
        measured: String,
    ):
        self.key = key.copy()
        self.variant = variant
        self.selectable = selectable
        self.identity = identity
        self.tolerance = tolerance
        self.citation = citation
        self.measured = measured


struct DispatchDecision(Copyable, Movable):
    """The outcome of one resolution.

    hit=True: variant names the selected kernel variant.
    hit=False: variant is the fallback actually taken and
    alarm carries the loud line (also emitted through the
    diag seam by resolve_and_log). loser=True distinguishes
    a measured-loser key from an unknown key; both fall
    back, but they are different operational facts and the
    alarm says which.
    """

    var hit: Bool
    var loser: Bool
    var variant: String
    var alarm: String
    var citation: String

    def __init__(
        out self,
        hit: Bool,
        loser: Bool,
        variant: String,
        alarm: String,
        citation: String,
    ):
        self.hit = hit
        self.loser = loser
        self.variant = variant
        self.alarm = alarm
        self.citation = citation


struct DispatchTable(Copyable, Movable):
    """An ordered list of entries; first match wins, so an
    operator table can shadow a seeded row by placing its
    row first (the parser preserves text order)."""

    var entries: List[DispatchEntry]

    def __init__(out self, var entries: List[DispatchEntry]):
        self.entries = entries^

    def resolve(self, key: DispatchKey) -> DispatchDecision:
        """Resolve one key. Pure: the alarm is returned, not
        printed; resolve_and_log is the emitting form.

        Two passes: a selectable row for the key wins over
        a loser row for the same key (the seeded table
        carries both for decode GEMV: VDR selectable, wave32
        loser). A key with only loser rows resolves as the
        loser alarm; a key with no rows resolves as a miss.
        """
        var loser_entry = -1
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            if e.key.matches(key):
                if e.selectable:
                    return DispatchDecision(
                        True, False, e.variant, "", e.citation
                    )
                if loser_entry < 0:
                    loser_entry = i
        if loser_entry >= 0:
            var e = self.entries[loser_entry].copy()
            return DispatchDecision(
                False,
                True,
                DISPATCH_FALLBACK,
                "dispatch_loser: "
                + key.describe()
                + " variant="
                + e.variant
                + " is a measured loser ("
                + e.measured
                + ", "
                + e.citation
                + "); fallback="
                + DISPATCH_FALLBACK,
                e.citation,
            )
        return DispatchDecision(
            False,
            False,
            DISPATCH_FALLBACK,
            "dispatch_miss: no tuned entry for "
            + key.describe()
            + "; fallback="
            + DISPATCH_FALLBACK,
            "",
        )

    def variant_decision(
        self, key: DispatchKey, variant: String
    ) -> DispatchDecision:
        """Resolve one key for ONE named variant: the
        answer to "what does the table say about running
        variant X here?" A selectable row for exactly that
        variant is a hit; a loser row for it is the loser
        alarm; no row for it is a miss. The flag seam uses
        this for wave32, whose question is variant-shaped,
        not key-shaped."""
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            if e.key.matches(key) and e.variant == variant:
                if e.selectable:
                    return DispatchDecision(
                        True, False, e.variant, "", e.citation
                    )
                return DispatchDecision(
                    False,
                    True,
                    DISPATCH_FALLBACK,
                    "dispatch_loser: "
                    + key.describe()
                    + " variant="
                    + e.variant
                    + " is a measured loser ("
                    + e.measured
                    + ", "
                    + e.citation
                    + "); fallback="
                    + DISPATCH_FALLBACK,
                    e.citation,
                )
        return DispatchDecision(
            False,
            False,
            DISPATCH_FALLBACK,
            "dispatch_miss: no tuned entry for "
            + key.describe()
            + " variant="
            + variant
            + "; fallback="
            + DISPATCH_FALLBACK,
            "",
        )

    def resolve_and_log(self, key: DispatchKey) -> DispatchDecision:
        """Resolve and emit through the diag seam: a hit
        logs its selection and citation, a miss or loser
        logs its alarm line. Either way the run record can
        say which path a run actually took (the record RAD
        never keeps, per its source study)."""
        var d = self.resolve(key)
        if d.hit:
            _ = log_debug(
                "dispatch",
                "dispatch_hit: "
                + key.describe()
                + " variant="
                + d.variant
                + " ("
                + d.citation
                + ")",
            )
        else:
            _ = log_debug("dispatch", d.alarm)
        return d^


def _entry(
    site: String,
    tensor_type: String,
    shape_class: String,
    batch_class: String,
    variant: String,
    selectable: Bool,
    identity: Bool,
    tolerance: String,
    citation: String,
    measured: String,
) -> DispatchEntry:
    return DispatchEntry(
        DispatchKey(site, tensor_type, shape_class, ARCH_GFX1100, batch_class),
        variant,
        selectable,
        identity,
        tolerance,
        citation,
        measured,
    )


def seeded_table() -> DispatchTable:
    """The seeded table: every row backed by a measurement
    filed in this repo on the RX 7900 XTX (gfx1100). The
    citation on each row is the bench note that measured
    it; the wave note for this lane
    (bench/mojo-engine-wave-h3-dispatch-2026-11-29.md)
    restates the numbers with their sessions.
    """
    var entries = List[DispatchEntry]()
    # Decode GEMV, batch 1: the VDR wider-load variants won
    # on all three K-quant GEMV types (the tuning wave ran
    # the flag across the layer's Q4_K/Q5_K/Q6_K GEMVs).
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        entries.append(
            _entry(
                SITE_DECODE_GEMV,
                t,
                SHAPE_ROW,
                "b1",
                VARIANT_VDR,
                True,
                False,
                "golden-gated card proof; host pairing via the"
                " verify twin's bit-identity to the reference GEMV",
                "bench/mojo-engine-wave-tuning-2026-11-29.md",
                "VDR decode 37.25 tok/s vs 36.14 same-session"
                " baseline (+3.0 percent), golden PASS",
            )
        )
    # Decode GEMV wave32 rows: measured losers, recorded
    # so the knowledge is data and the variant can never
    # be selected by this table.
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        entries.append(
            _entry(
                SITE_DECODE_GEMV,
                t,
                SHAPE_ROW,
                "b1",
                VARIANT_WAVE32,
                False,
                False,
                "golden-clean on card but slower; never selected",
                "bench/mojo-engine-wave-f1b-2026-11-29.md",
                "wave32 decode 29.46 tok/s vs 36.16 baseline"
                " (18.5 percent slower), golden PASS",
            )
        )
    # The fused gate+up FFN pair: two sessions agree.
    entries.append(
        _entry(
            SITE_DECODE_FFN_PAIR,
            SHAPE_ANY,
            SHAPE_ANY,
            "b1",
            VARIANT_FUSE_GATE_UP,
            True,
            False,
            "golden-gated card proof, two sessions",
            "bench/mojo-engine-wave-f1b-2026-11-29.md",
            "Gate/Up decode 37.55 tok/s (+3.8 percent, session 1)"
            " and 37.33 (+2.8 percent, session 2), golden PASS",
        )
    )
    # Beat-It Wave 9: the separate VDR pair, asked BY
    # NAME ahead of the fused row above. The F1-B fusion
    # evidence predates the VDR GEMV kernels; priced
    # against them on the production route, the fused
    # launch now loses: 189-192 us per layer against
    # 161-173 us for the two separate VDR launches
    # (layers 0 and 3, the wave-9 pricing harness at the
    # promoted defaults). The fused row stays in the
    # table: it is the resolution an operator table
    # without this row reproduces, and the operator's
    # explicit MOJO_ENGINE_FUSE_GATE_UP=1 is the named
    # opt-out that reads the fused route back.
    entries.append(
        _entry(
            SITE_DECODE_FFN_PAIR,
            SHAPE_ANY,
            SHAPE_ANY,
            "b1",
            VARIANT_GATE_UP_SEPARATE_VDR,
            True,
            False,
            "golden-gated card proof; the pair priced per"
            " stage at the promoted defaults, generated"
            " tokens identical across arms",
            "bench/mojo-engine-beat-it-decode9-2026-12-01.md",
            "fused gate/up launch 189-192 us/layer vs the"
            " separate VDR pair 161-173 us/layer (layers 0"
            " and 3 priced), golden PASS",
        )
    )
    # Beat-It Wave 11: the Q5_K head GEMV variant, asked
    # BY NAME ahead of the plain VDR resolution at the
    # decode.gemv Q5_K row key. The wave-9 pricing put
    # the head slot at 673 GB/s against 850-946 for the
    # Q4_K GEMVs; the wave-11 diagnosis instrument
    # (tests/server_proof_head_price11.mojo) convicted
    # the per-row thread mapping, not the per-half
    # header reload the wave was chartered on: the load
    # stubs price the reload at 0.15 percent and the
    # plain hoist kernel matches the VDR kernel (666.50
    # against 666.21 GB/s), while the 2-row tile runs
    # 779.11 and the composed hoist_r2 kernel 786.74
    # GB/s, HEAD_CMP 0 mismatches against the VDR
    # reference (bit-identical). The promoted route is
    # hoist_r2 at even row counts and the per-row hoist
    # kernel at odd counts (the r2 kernels read and
    # write row pairs unconditionally; both kernels are
    # bit-identical to the VDR kernel). The operator's
    # explicit MOJO_ENGINE_GEMV_Q5K_HOIST=0 is the
    # named opt-out that reads the plain VDR route
    # back, and an operator table without this row
    # resolves the head exactly as before.
    entries.append(
        _entry(
            SITE_DECODE_GEMV,
            "Q5_K",
            SHAPE_ROW,
            "b1",
            VARIANT_Q5K_VDR_HOIST,
            True,
            True,
            "bit-identical to the VDR kernel by"
            " construction; HEAD_CMP 0 mismatches at the"
            " real head shape on the card",
            "bench/mojo-engine-beat-it-head11-2026-12-01.md",
            "head shape 202,048 x 6,656 priced in"
            " isolation: vdr 666.21 GB/s, hoist 666.50,"
            " r2 779.11, hoist_r2 786.74 (promoted);"
            " golden PASS",
        )
    )
    # The fused QKV launch on uniformly Q6_K V checkpoints.
    entries.append(
        _entry(
            SITE_DECODE_QKV,
            "Q6_K",
            SHAPE_ROW,
            "b1",
            VARIANT_FUSE_QKV,
            True,
            False,
            "golden-gated card proof",
            "bench/mojo-engine-wave-f1b-2026-11-29.md",
            "fused QKV is the F1-B fusion leg; on the"
            " production file its V-type refusal is what the"
            " mixed-V row below answers",
        )
    )
    # The mixed-V fused QKV pair on the production file's
    # actual V census (26 Q6_K / 26 Q4_K across 52 layers).
    for t in ["Q4_K", "Q6_K"]:
        entries.append(
            _entry(
                SITE_DECODE_QKV,
                t,
                SHAPE_ROW,
                "b1",
                VARIANT_FUSE_QKV_MIXED_V,
                True,
                False,
                "golden-gated card proof",
                "bench/mojo-engine-wave-tuning-2026-11-29.md",
                "mixed-V fused QKV decode 36.64 tok/s (+1.4"
                " percent), golden PASS; with VDR 37.78"
                " (+4.5 percent), the best decode measured",
            )
        )
    # Prefill GEMM through the WMMA kernels, per measured
    # shape: the gain is shape-dependent, so the shape
    # class carries the token count class that was timed.
    # Each key carries THREE selectable rows: the wide tile
    # first (it beat the F2 tile at both shapes in the
    # 2026-11-30 card window, so plain resolution selects
    # it), the F2 row second (the fallback the flag seam
    # asks for by name when an operator explicitly opts
    # out of wide; see apply_dispatch), and the Beat-It
    # dequantize-once F16 row third (added 2026-12-01; it
    # beat wide at both shapes in its card window and is
    # resolved by name ahead of the wide/F2 story, so its
    # position never disturbs plain resolution; see
    # apply_dispatch for the precedence).
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_WMMA_WIDE,
                True,
                False,
                "fp16-class rel <= 5e-3 vs the f32 GEMM twins;"
                " argmax identical across the off/F2/wide arms"
                " on card; hidden_sum bit-identical to the F2 arm",
                "bench/mojo-engine-wave-w1-tiles-2026-11-29.md",
                "wide-tile prefill 66.76 tok/s at 512 tokens"
                " (2.17x the F2 arm's 30.74 in the same"
                " session), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_WMMA_WIDE,
                True,
                False,
                "fp16-class rel <= 5e-3 vs the f32 GEMM twins;"
                " argmax identical across the off/F2/wide arms"
                " on card; hidden_sum bit-identical to the F2 arm",
                "bench/mojo-engine-wave-w1-tiles-2026-11-29.md",
                "wide-tile prefill 63.38 tok/s at 1,022 tokens"
                " (1.99x the F2 arm's 31.84 in the same"
                " session), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_WMMA,
                True,
                False,
                "fp16-class rel <= 5e-3 vs the f32 GEMM twins;"
                " argmax identical to flags-off on card",
                "bench/mojo-engine-wave-f2-2026-11-29.md",
                "WMMA prefill 30.74 tok/s vs 30.18 baseline"
                " at 512 tokens (+1.9 percent), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_WMMA,
                True,
                False,
                "fp16-class rel <= 5e-3 vs the f32 GEMM twins;"
                " argmax identical to flags-off on card",
                "bench/mojo-engine-wave-f2-2026-11-29.md",
                "WMMA prefill 31.85 tok/s vs 29.41 baseline"
                " at 1,022 tokens (+8.3 percent), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_DEQUANT_F16,
                True,
                False,
                "operands bit-identical to the wide WMMA path"
                " (the dequant identity); device dequant"
                " buffer bit-exact vs the CPU mirrors; GEMM"
                " rel <= 1e-4 vs its mirror, fp16-class vs"
                " the f32 twins; argmax identical on card",
                "bench/mojo-engine-beat-it-prefill-2026-12-01.md",
                "dequantize-once F16 prefill 134.91 tok/s at"
                " 512 tokens (2.07x the wide arm's 65.28 in"
                " the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_DEQUANT_F16,
                True,
                False,
                "operands bit-identical to the wide WMMA path"
                " (the dequant identity); device dequant"
                " buffer bit-exact vs the CPU mirrors; GEMM"
                " rel <= 1e-4 vs its mirror, fp16-class vs"
                " the f32 twins; argmax identical on card",
                "bench/mojo-engine-beat-it-prefill-2026-12-01.md",
                "dequantize-once F16 prefill 116.76 tok/s at"
                " 1,022 tokens (1.89x the wide arm's 61.73 in"
                " the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_DEQUANT_F16_BIG,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the same dequantize-once buffer);"
                " device dequant buffer bit-exact vs the CPU"
                " mirrors; big GEMM rel <= 1e-4 vs its"
                " mirror, fp16-class vs the f32 twins;"
                " batch-vs-step route proof PASS on card",
                "bench/mojo-engine-beat-it-prefill2-2026-12-01.md",
                "big-tile dequant F16 prefill 209.58 tok/s at"
                " 512 tokens (1.55x the wave-1 dequant arm's"
                " 135.24 in the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_DEQUANT_F16_BIG,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the same dequantize-once buffer);"
                " device dequant buffer bit-exact vs the CPU"
                " mirrors; big GEMM rel <= 1e-4 vs its"
                " mirror, fp16-class vs the f32 twins;"
                " batch-vs-step route proof PASS on card",
                "bench/mojo-engine-beat-it-prefill2-2026-12-01.md",
                "big-tile dequant F16 prefill 188.01 tok/s at"
                " 1,022 tokens (1.61x the wave-1 dequant arm's"
                " 116.72 in the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_DEQUANT_F16_FAST,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the fast kernels fill the same F16"
                " buffer); device dequant buffer bit-exact vs"
                " the CPU mirrors (Gate D fast arms, all"
                " three types); whole-prefill hidden"
                " fingerprint identical to the wave-2 default"
                " arm on card",
                "bench/mojo-engine-beat-it-prefill3-2026-12-01.md",
                "vectorized dequant F16 prefill 235.08 tok/s"
                " at 512 tokens (1.13x the big-tile arm's"
                " 208.81 in the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_DEQUANT_F16_FAST,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the fast kernels fill the same F16"
                " buffer); device dequant buffer bit-exact vs"
                " the CPU mirrors (Gate D fast arms, all"
                " three types); whole-prefill hidden"
                " fingerprint identical to the wave-2 default"
                " arm on card",
                "bench/mojo-engine-beat-it-prefill3-2026-12-01.md",
                "vectorized dequant F16 prefill 198.79 tok/s"
                " at 1,022 tokens (1.06x the big-tile arm's"
                " 187.08 in the same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_DEQUANT_F16_DBUF,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the fast kernels fill the same F16"
                " buffer); device dequant buffer bit-exact vs"
                " the CPU mirrors (Gate D, all three types);"
                " dbuf GEMM rel <= 1e-4 vs its mirror,"
                " fp16-class vs the f32 twins; whole-prefill"
                " hidden fingerprint identical to the wave-3"
                " default arm on card; batch-vs-step route"
                " proof PASS on card",
                "bench/mojo-engine-beat-it-prefill4-2026-12-01.md",
                "double-buffered big-tile dequant F16 prefill"
                " 293.41 tok/s at 512 tokens (1.24x the"
                " wave-3 fast arm's 237.26 in the same"
                " window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_DEQUANT_F16_DBUF,
                True,
                False,
                "operands bit-identical to the wave-1 dequant"
                " path (the fast kernels fill the same F16"
                " buffer); device dequant buffer bit-exact vs"
                " the CPU mirrors (Gate D, all three types);"
                " dbuf GEMM rel <= 1e-4 vs its mirror,"
                " fp16-class vs the f32 twins; whole-prefill"
                " hidden fingerprint identical to the wave-3"
                " default arm on card; batch-vs-step route"
                " proof PASS on card",
                "bench/mojo-engine-beat-it-prefill4-2026-12-01.md",
                "double-buffered big-tile dequant F16 prefill"
                " 226.81 tok/s at 1,022 tokens (1.14x the"
                " wave-3 fast arm's 198.29 in the same"
                " window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_512,
                "b12p",
                VARIANT_DEQUANT_F16_ARENA,
                True,
                True,
                "bit-identical to the per-call provisioning:"
                " the arena changes only where the dequant"
                " route's F16 scratch lives (the runtime's"
                " one grow-only arena instead of a per-call"
                " allocation) and the route's output buffer"
                " skips a zero-fill its kernels provably"
                " overwrite in full (the full-write audit in"
                " model/gpu_layer_batch.mojo); operands,"
                " kernels, and launch order unchanged; arena"
                " reuse and grow-only semantics proven on"
                " device (tests/server_proof_prefill_arena"
                ".mojo); whole-prefill hidden fingerprint"
                " identical across arms on card",
                "bench/mojo-engine-beat-it-prefill8-2026-12-01.md",
                "arena-provisioned dequant F16 prefill"
                " 467.58 tok/s at 512 tokens (1.002x the"
                " per-call provisioning arm's 466.73 in the"
                " same window), golden PASS",
            )
        )
        entries.append(
            _entry(
                SITE_PREFILL_GEMM,
                t,
                SHAPE_PREFILL_1022,
                "b12p",
                VARIANT_DEQUANT_F16_ARENA,
                True,
                True,
                "bit-identical to the per-call provisioning:"
                " the arena changes only where the dequant"
                " route's F16 scratch lives (the runtime's"
                " one grow-only arena instead of a per-call"
                " allocation) and the route's output buffer"
                " skips a zero-fill its kernels provably"
                " overwrite in full (the full-write audit in"
                " model/gpu_layer_batch.mojo); operands,"
                " kernels, and launch order unchanged; arena"
                " reuse and grow-only semantics proven on"
                " device (tests/server_proof_prefill_arena"
                ".mojo); whole-prefill hidden fingerprint"
                " identical across arms on card",
                "bench/mojo-engine-beat-it-prefill8-2026-12-01.md",
                "arena-provisioned dequant F16 prefill"
                " 408.96 tok/s at 1,022 tokens (1.002x the"
                " per-call provisioning arm's 407.98 in the"
                " same window), golden PASS",
            )
        )
    # Beat-It Wave 5: the GQA-grouped attention variant
    # at both prefill shapes. The key's tensor type is
    # "any": the grouped kernel consumes the same Q rows
    # and cache layout whatever the projection types
    # are, so the row is not per-type. The identity
    # claim is byte identity, and it is a design
    # guarantee, not a tolerance: the grouped kernel
    # preserves the per-head float path operation for
    # operation.
    entries.append(
        _entry(
            SITE_PREFILL_ATTENTION,
            "any",
            SHAPE_PREFILL_512,
            "b12p",
            VARIANT_ATTN_GQA,
            True,
            True,
            "bit-identical to the Wave E per-head path:"
            " the grouped kernel preserves the per-head"
            " float path operation for operation; grouped"
            " CPU mirror partials exactly equal the"
            " per-head partials (host proof); device"
            " launches bit-identical on card"
            " (tests/server_proof_attention_gqa.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill5-2026-12-01.md",
            "GQA-grouped attention prefill 337.06 tok/s"
            " at 512 tokens (1.13x the per-head arm's"
            " 297.50 in the same window), golden PASS",
        )
    )
    entries.append(
        _entry(
            SITE_PREFILL_ATTENTION,
            "any",
            SHAPE_PREFILL_1022,
            "b12p",
            VARIANT_ATTN_GQA,
            True,
            True,
            "bit-identical to the Wave E per-head path:"
            " the grouped kernel preserves the per-head"
            " float path operation for operation; grouped"
            " CPU mirror partials exactly equal the"
            " per-head partials (host proof); device"
            " launches bit-identical on card"
            " (tests/server_proof_attention_gqa.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill5-2026-12-01.md",
            "GQA-grouped attention prefill 303.44 tok/s"
            " at 1,022 tokens (1.33x the per-head arm's"
            " 228.43 in the same window), golden PASS",
        )
    )
    # Beat-It Wave 12: the split-dot restructure of
    # the wave-5 grouped attention partials, at both
    # prefill shapes. The key's tensor type is "any",
    # as for the grouped rows it restructures. Unlike
    # every row above, the identity claim is FALSE,
    # honestly: the team dot regroups the partials'
    # floating-point summation, so the outputs are
    # not bit-identical to the grouped kernel's. The
    # tolerance names the price: the batch-invariance
    # gate's SECOND named exception, granted by David
    # on 2026-12-02 (the first is the split-KV merge,
    # 2.38e-07 against the same bound). The rows land
    # with the landing confirmation window's numbers
    # appended to the wave's filing.
    entries.append(
        _entry(
            SITE_PREFILL_ATTENTION,
            "any",
            SHAPE_PREFILL_512,
            "b12p",
            VARIANT_ATTN_GQA_SPLITDOT,
            True,
            False,
            "not bit-identical: the team-dot split"
            " regroups the attention partials'"
            " floating-point summation (each score's"
            " dot summed by a team of threads over"
            " strided slices of head_dim, combined in"
            " a fixed order; tile max and partial sum"
            " fold as strided lane partials). The"
            " divergence is the batch-invariance"
            " gate's second named exception (granted"
            " by David 2026-12-02): worst per-element"
            " drift 5.96e-07 on the production-"
            " geometry device fixture against the"
            " gate bound 1e-6, partial MAX exact at"
            " every measured depth, argmax and"
            " generated tokens unchanged on every"
            " measured arm; device proof at the"
            " CPU-twin bar (tests/server_proof_"
            " attention_splitdot.mojo) and the split-"
            " dot gate arm (tests/test_batch_"
            " invariance_splitdot.mojo) under the"
            " same bound",
            "bench/mojo-engine-beat-it-attn12-2026-12-01.md",
            "split-dot attention prefill 500.98 /"
            " 501.96 tok/s at 512 tokens (+6.5% over"
            " the grouped route's 471.02 in the same"
            " window), golden PASS",
        )
    )
    entries.append(
        _entry(
            SITE_PREFILL_ATTENTION,
            "any",
            SHAPE_PREFILL_1022,
            "b12p",
            VARIANT_ATTN_GQA_SPLITDOT,
            True,
            False,
            "not bit-identical: the team-dot split"
            " regroups the attention partials'"
            " floating-point summation (each score's"
            " dot summed by a team of threads over"
            " strided slices of head_dim, combined in"
            " a fixed order; tile max and partial sum"
            " fold as strided lane partials). The"
            " divergence is the batch-invariance"
            " gate's second named exception (granted"
            " by David 2026-12-02): worst per-element"
            " drift 5.96e-07 on the production-"
            " geometry device fixture against the"
            " gate bound 1e-6, partial MAX exact at"
            " every measured depth, argmax and"
            " generated tokens unchanged on every"
            " measured arm; device proof at the"
            " CPU-twin bar (tests/server_proof_"
            " attention_splitdot.mojo) and the split-"
            " dot gate arm (tests/test_batch_"
            " invariance_splitdot.mojo) under the"
            " same bound",
            "bench/mojo-engine-beat-it-attn12-2026-12-01.md",
            "split-dot attention prefill 452.41 /"
            " 453.82 tok/s at 1,022 tokens (+10.6%"
            " over the grouped route's 409.62 in the"
            " same window), golden PASS",
        )
    )
    # Beat-It Wave 6: the device-resident prefill route.
    # The wave-5 re-price (sync-bracket profile, re-run
    # on the wave-5 tree in the wave-6 diagnosis window)
    # put the host crossings at 5.760 ms per layer at
    # 512 tokens (upload 2.597 + download 3.163, 19.7
    # percent of the layer) and 10.503 ms per layer at
    # 1,022, plus the per-token embedding loop (61.5 us
    # per token at 512 in wave 5's pricing): the largest
    # removable block at 512 and the second at 1,022.
    # The resident route runs the same stages with the
    # batch on device end to end; the identity claim is
    # the wave's proof (device proof legs A/B exact,
    # leg C identical, whole-prefill fingerprint
    # identical across arms).
    entries.append(
        _entry(
            SITE_PREFILL_RESIDENCY,
            "any",
            SHAPE_PREFILL_512,
            "b12p",
            VARIANT_PREFILL_RESIDENT,
            True,
            True,
            "bit-identical to the host-chained route:"
            " every stage is the host route's own kernel"
            " over the same values and Float32 copies are"
            " exact (device proof legs A/B exact, leg C"
            " last row identical in sum and bit hash,"
            " tests/server_proof_prefill_resident.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill6-2026-12-01.md",
            "device-resident prefill 412.57 tok/s at 512"
            " tokens (1.24x the host-chained arm's 333.12"
            " in the same window), golden PASS",
        )
    )
    entries.append(
        _entry(
            SITE_PREFILL_RESIDENCY,
            "any",
            SHAPE_PREFILL_1022,
            "b12p",
            VARIANT_PREFILL_RESIDENT,
            True,
            True,
            "bit-identical to the host-chained route:"
            " every stage is the host route's own kernel"
            " over the same values and Float32 copies are"
            " exact (device proof legs A/B exact, leg C"
            " last row identical in sum and bit hash,"
            " tests/server_proof_prefill_resident.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill6-2026-12-01.md",
            "device-resident prefill 366.70 tok/s at"
            " 1,022 tokens (1.21x the host-chained arm's"
            " 303.26 in the same window), golden PASS",
        )
    )
    # Beat-It Wave 7: the batched KV append. The wave-7
    # re-price (sync-bracket profile on the wave-6 tree,
    # resident route) put the per-row append at 3.071 ms
    # per layer at 512 tokens and 5.832 ms at 1,022: two
    # launches per row, launch-bound, the largest
    # non-math stage at 512. The batched route plans the
    # whole append through the cache's own slot
    # validation and commit (identical host state), then
    # scatters every row in one launch per K/V when the
    # planned slots are consecutive, which the batch
    # step's no-wrap guarantee makes the prefill case;
    # the identity claim is the wave's proof (device
    # proof legs A/B/C exact against the per-row route,
    # whole-prefill fingerprint identical across arms).
    entries.append(
        _entry(
            SITE_PREFILL_KV_APPEND,
            "any",
            SHAPE_PREFILL_512,
            "b12p",
            VARIANT_PREFILL_KV_APPEND_BATCH,
            True,
            True,
            "bit-identical to the per-row append: the"
            " plan runs the cache's own _append_slot and"
            " _append_commit in append order and the"
            " batched kernel writes each row's elements"
            " to the same slot offsets the per-row kernel"
            " writes (device proof legs A/B/C exact,"
            " tests/server_proof_kv_append_batch.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill7-2026-12-01.md",
            "batched KV append prefill 464.19 tok/s at"
            " 512 tokens (1.12x the per-row arm's 413.90"
            " in the same window), golden PASS",
        )
    )
    entries.append(
        _entry(
            SITE_PREFILL_KV_APPEND,
            "any",
            SHAPE_PREFILL_1022,
            "b12p",
            VARIANT_PREFILL_KV_APPEND_BATCH,
            True,
            True,
            "bit-identical to the per-row append: the"
            " plan runs the cache's own _append_slot and"
            " _append_commit in append order and the"
            " batched kernel writes each row's elements"
            " to the same slot offsets the per-row kernel"
            " writes (device proof legs A/B/C exact,"
            " tests/server_proof_kv_append_batch.mojo);"
            " whole-prefill hidden fingerprint identical"
            " across arms on card",
            "bench/mojo-engine-beat-it-prefill7-2026-12-01.md",
            "batched KV append prefill 407.17 tok/s at"
            " 1,022 tokens (1.11x the per-row arm's 366.83"
            " in the same window), golden PASS",
        )
    )
    # The speculative verify band: the small-T verify GEMV
    # class serves T in 2..8 (config band), batch class
    # b2_11. Its host twin delegates per row to the decode
    # GEMV twin, so this row claims byte identity.
    for t in ["Q4_K", "Q5_K", "Q6_K"]:
        entries.append(
            _entry(
                SITE_SPEC_VERIFY,
                t,
                SHAPE_ROW,
                "b2_11",
                VARIANT_VERIFY_GEMV,
                True,
                True,
                "byte-identical to the reference GEMV per row"
                " (host twin proof)",
                "bench/mojo-engine-wave-spec-2026-11-29.md",
                "verify GEMV class built for T=2..8; host twin"
                " bit-identical to per-row decode GEMV",
            )
        )
    # Beat-It Wave 10: the device-resident verify route.
    # The wave-10 re-price (verify-round pricing on the
    # wave-9 tree, bench/mojo-engine-beat-it-verify10-
    # 2026-12-01.md) priced the host crossings of the
    # host-chained verify forward: an upload and a
    # synchronizing download at every one of the 52
    # layers, the per-token host embedding loop, and the
    # host round-trip of the embedding norm, around a
    # forward whose device stages are the verify GEMV
    # class and the batch layer machinery. The resident
    # route runs the same stages with the block on
    # device end to end; the identity claim is the
    # wave's proof (device proof legs A/B exact, the
    # session legs token-identical at 2,100 and 4,300
    # history tokens past the window wraps).
    entries.append(
        _entry(
            SITE_SPEC_VERIFY_RESIDENCY,
            "any",
            SHAPE_ANY,
            "b2_11",
            VARIANT_VERIFY_RESIDENT,
            True,
            True,
            "bit-identical to the host-chained route:"
            " every stage is the host route's own kernel"
            " over the same values and Float32 copies are"
            " exact (device proof legs A/B exact,"
            " tests/server_proof_verify_resident.mojo);"
            " session streams token-identical across"
            " arms on card, wrap legs included",
            "bench/mojo-engine-beat-it-verify10-2026-12-01.md",
            "device-resident verify forward; measured"
            " figures filed in the wave-10 bench note",
        )
    )
    return DispatchTable(entries^)


def empty_table() -> DispatchTable:
    """No entries: every key misses (loudly) and falls
    back. This is the table in force whenever the feature
    is off or an operator supplies an empty spec."""
    return DispatchTable(List[DispatchEntry]())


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
      fuse_gate_up on; QKV resolves per V type: uniformly
      Q6_K keys select the plain fusion, a Q4_K key
      selects the mixed-V pair (fuse_qkv AND
      fuse_qkv_mixed_v, the pair the tuning wave proved).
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
    sets one: dispatch advises from evidence, the operator
    flags remain the floor.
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
        elif dh11.loser:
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


def _split_fields(line: String) raises -> List[String]:
    """Split one spec line on '|'. Fields may not contain
    the separator; that is the spec format's one rule."""
    var fields = List[String]()
    var start = 0
    var bytes = line.as_bytes()
    for i in range(len(bytes) + 1):
        if i == len(bytes) or bytes[i] == 124:  # '|'
            fields.append(String(line[byte=start:i]))
            start = i + 1
    return fields^


def parse_dispatch_table(spec: String) raises -> DispatchTable:
    """Parse an operator dispatch table from text.

    Format: one entry per line, fields separated by '|':
    site|type|shape|arch|batch|variant|selectable|identity
    Blank lines and lines starting with '#' are skipped.
    selectable and identity are exactly "0" or "1". Parsed
    rows carry citation "operator table" and an empty
    measured string: an operator row is an instruction,
    not evidence, and the table never dresses it as a
    measurement. Any malformed line refuses BY NAME
    (dispatch_table_bad_entry) naming the line.
    """
    var entries = List[DispatchEntry]()
    var lines = spec.split("\n")
    for li in range(len(lines)):
        var line = String(lines[li])
        if line == "" or line.startswith("#"):
            continue
        var f = _split_fields(line)
        if len(f) != 8:
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " has "
                + String(len(f))
                + " fields, want 8: '"
                + line
                + "'"
            )
        if f[6] != "0" and f[6] != "1":
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " selectable must be 0 or 1, got '"
                + f[6]
                + "'"
            )
        if f[7] != "0" and f[7] != "1":
            raise Error(
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " identity must be 0 or 1, got '"
                + f[7]
                + "'"
            )
        entries.append(
            DispatchEntry(
                DispatchKey(f[0], f[1], f[2], f[3], f[4]),
                f[5],
                f[6] == "1",
                f[7] == "1",
                "operator-declared; no filed measurement",
                "operator table",
                "",
            )
        )
    return DispatchTable(entries^)
