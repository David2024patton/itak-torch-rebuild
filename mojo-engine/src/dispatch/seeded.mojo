# dispatch/seeded.mojo - the seeded table: every row
# backed by a measurement filed in this repo on the
# RX 7900 XTX (gfx1100), each carrying its citation and
# measured result; plus the empty table. Split from
# dispatch/table.mojo (cycle-1 fix L166); table.mojo
# re-exports the whole dispatch surface.

from dispatch.keys import (
    ARCH_GFX1100,
    SHAPE_ANY,
    SHAPE_PREFILL_1022,
    SHAPE_PREFILL_512,
    SHAPE_ROW,
    SITE_DECODE_FFN_PAIR,
    SITE_DECODE_GEMV,
    SITE_DECODE_QKV,
    SITE_PREFILL_ATTENTION,
    SITE_PREFILL_GEMM,
    SITE_PREFILL_KV_APPEND,
    SITE_PREFILL_RESIDENCY,
    SITE_SPEC_VERIFY,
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
    VARIANT_VERIFY_GEMV,
    VARIANT_VERIFY_RESIDENT,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    DispatchEntry,
    DispatchKey,
)
from dispatch.resolution import DispatchTable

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
    # Critic panel cycle 1, group L172: the Q6_K down
    # projection variant, asked BY NAME at the Q6_K
    # decode GEMV key ONLY when the operator's
    # MOJO_ENGINE_GEMV_Q6K_R2 knob is on (see
    # apply_dispatch): the row is the variant's data
    # record, not a promotion. The wave-9 pricing put
    # the Q6_K VDR kernel at 699-722 GB/s (73-75 percent
    # of the wire) on the largest single decode stage;
    # the r2 kernel (kernels/q6k_gemv_r2.mojo) applies
    # the two convicted fixes - shared-memory scale
    # staging (ggml's Vulkan Q6_K pattern) and the
    # 2-row workgroup tile (the wave-11 Q5_K pattern) -
    # with per-row arithmetic identical to the VDR
    # kernel's, so the variant is bit-identical by
    # construction. A table whose r2 row is a measured
    # loser vetoes the knob; a table with no r2 row
    # leaves the operator's knob standing (the floor
    # rule below).
    entries.append(
        _entry(
            SITE_DECODE_GEMV,
            "Q6_K",
            SHAPE_ROW,
            "b1",
            VARIANT_Q6K_VDR_R2,
            True,
            True,
            "bit-identical to the VDR kernel by"
            " construction; Q6K_CMP against the VDR"
            " kernel at the real down shape is the"
            " instrument's gate",
            "bench/mojo-engine-q6k-r2-2026-12-03.md",
            "837.85 GB/s against the standing VDR kernel's"
            " 703.96 at the down shape 6,656 x 19,968 (stream"
            " ceiling 888.81), Q6K_CMP 0 mismatches,"
            " whole-model decode +1.0 to +1.5 percent at"
            " stored depths 18/512/2,048, tokens identical,"
            " both fingerprint readings unchanged (card"
            " window 2026-12-03); knob-gated, not promoted",
        )
    )
    # The plain fused QKV launch (VARIANT_FUSE_QKV) is
    # deliberately NOT seeded here. Its only citation was
    # the F1-B filing, which recorded every QKV-fusion
    # configuration as REJECTED by named refusal with no
    # timing taken, so no measurement earns the row under
    # the seeding law (critic cycle 1, group L48, removed
    # 2026-12-03). The plain fusion stays reachable by the
    # operator knob (MOJO_ENGINE_FUSE_QKV) only, until a
    # filed measurement earns a row.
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
    # Each key carries SEVEN selectable rows: the wide tile
    # first (it beat the F2 tile at both shapes in the
    # 2026-11-30 card window, so plain resolution selects
    # it), the F2 row second (the fallback the flag seam
    # asks for by name when an operator explicitly opts
    # out of wide; see apply_dispatch), and the Beat-It
    # dequantize-once F16 row third (added 2026-12-01; it
    # beat wide at both shapes in its card window and is
    # resolved by name ahead of the wide/F2 story, so its
    # position never disturbs plain resolution; see
    # apply_dispatch for the precedence). The remaining
    # four rows (dequant_f16_big, dequant_f16_fast,
    # dequant_f16_dbuf, dequant_f16_arena, added by
    # Beat-It Waves 2, 3, 4, and 8) sit after the
    # dequantize-once row and are resolved by name in
    # the flag seam, so their position never disturbs
    # plain resolution.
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

