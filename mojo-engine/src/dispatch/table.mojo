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
# row's cited evidence proves the variant byte-identical
# to the reference path for that key (the definition in
# dispatch/keys.mojo, which the pairing test mode
# checks). A row whose evidence proves identity only to
# another non-reference variant, or only
# route/provisioning equivalence, carries identity=False
# with that evidence named in its tolerance. Everything else carries the
# tolerance class its wave declared (fp16-class for WMMA,
# golden-gated card proof for the fusions and VDR), and the
# pairing test mode (tests/test_dispatch_pairing.mojo)
# checks each entry against the reference path under
# exactly that claim.
# Cycle-1 fix L166: this file is now the facade. The
# four jobs it held live in their own modules -
# dispatch/keys.mojo (names, key/entry/decision types),
# dispatch/resolution.mojo (DispatchTable and its
# resolution), dispatch/seeded.mojo (the seeded and
# empty tables), dispatch/flags.mojo (EffectiveFlags
# and the flag-application seam), and
# dispatch/parser.mojo (the operator table text
# format) - and this module re-exports the whole
# surface, so `from dispatch.table import ...` keeps
# working unchanged for every caller.

from dispatch.flags import EffectiveFlags, apply_dispatch, dispatched_flags
from dispatch.keys import (
    ARCH_GFX1100,
    DISPATCH_FALLBACK,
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
    SITE_SPEC_VERIFY,
    SITE_SPEC_VERIFY_RESIDENCY,
    VARIANT_ATTN_F32,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_ATTN_UPSTREAM_BF16,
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
    VARIANT_REFERENCE,
    VARIANT_VDR,
    VARIANT_VERIFY_GEMV,
    VARIANT_VERIFY_RESIDENT,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    DispatchDecision,
    DispatchEntry,
    DispatchKey,
    batch_class_of,
    type_name_of,
)
from dispatch.parser import parse_dispatch_table
from dispatch.resolution import DispatchTable
from dispatch.seeded import empty_table, seeded_table
