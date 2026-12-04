# test_dispatch_pairing.mojo - Wave H3: the dispatch
# table's correctness-pairing test mode.
#
# Every seeded entry makes a correctness claim (its
# identity flag and tolerance text). This suite walks
# the seeded table in two tiers, and the tiers are not
# the same kind of proof (critic cycle 1, L46/M40,
# rescoped the claim to what the walker does):
#
#   EXECUTED pairings: entries with a host twin (the
#   WMMA family, the dequant compositions, the Q4_K
#   verify entry) run here against the reference path
#   under EXACTLY the claim they make, element for
#   element or at the declared bar.
#
#   CLAIM BOOKKEEPING: entries whose twins are device
#   kernels (the identity routes below) cannot execute
#   on host by construction. For those the walker checks
#   the TABLE's bookkeeping only: the identity flag is
#   stated, the tolerance text states the bit-identity
#   basis, and a filed citation exists. That is a check
#   that the claim is honestly recorded, NOT a proof of
#   the claim: each such entry's execution proof lives
#   in the named host mirror or device proof file, and
#   this suite does not re-prove it.
#
#   - WMMA entries (identity=False, fp16-class): the WMMA
#     CPU mirrors run against the f32 GEMM twins on
#     synthetic fixtures at the wave's declared bar
#     (rel <= 5e-3), plus a KL-divergence check between
#     the softmaxed outputs (KL <= 1e-2 per row) - the
#     distribution-level check, not just a max-error one.
#     The wide-tile rows (added by the dispatch-default
#     wave) pair the same way through the wide mirrors.
#   - dequant_f16 entries (identity=False, fp16-class;
#     added by Beat-It Wave 1): the composed host path
#     (dequant mirror -> F16 GEMM mirror) must equal the
#     F2 WMMA mirror EXACTLY (the dequant identity its
#     tolerance claims: bit-identical operands, same K
#     order), and sit inside the fp16 bar against the
#     f32 GEMM twins, distribution included.
#   - dequant_f16_big entries (identity=False,
#     fp16-class; added by Beat-It Wave 2): the same
#     pairing through the big-tile mirror - the tiling
#     changes no arithmetic, so the composed path must
#     again equal the F2 WMMA mirror EXACTLY, with the
#     same fp16 bar against the f32 twins.
#   - attn_gqa entries (identity=True): the grouped
#     kernel's merged output is bit-identical to the
#     per-head path's; the claim is proven by the CPU
#     mirror pair (tests/test_attention_gqa_cpu.mojo)
#     and the device proof
#     (tests/server_proof_attention_gqa.mojo), so the
#     walker asserts the identity claim is stated.
#   - attn_gqa_splitdot entries (identity=False,
#     added by Beat-It Wave 12, landed 2026-12-02):
#     the split-dot restructure regroups the grouped
#     kernel's summation, so the table claims no
#     identity; the claim is the batch-invariance
#     gate's second named exception (worst measured
#     drift inside the 1e-6 bound), proven by the
#     split-dot gate arm (tests/test_batch_invariance
#     _splitdot.mojo, asserted under the same bound)
#     and the device proof (tests/server_proof_
#     attention_splitdot.mojo), so the walker asserts
#     the entry is honestly non-identity and its
#     tolerance names the exception.
#   - prefill_resident entries (identity=True, added
#     by Beat-It Wave 6): the resident route's output
#     is bit-identical to the host-chained route's;
#     the claim is proven by the device proof
#     (tests/server_proof_prefill_resident.mojo: legs
#     A/B exact, leg C identical), so the walker
#     asserts the identity claim is stated.
#   - verify_resident entries (identity=True, added
#     by Beat-It Wave 10): the resident verify route's
#     output is bit-identical to the host-chained
#     verify route's; the claim is proven by the
#     device proof
#     (tests/server_proof_verify_resident.mojo: legs
#     A/B exact, the session legs token-identical),
#     so the walker asserts the identity claim is
#     stated.
#   - q5k_vdr_hoist entries (identity=True, added by
#     Beat-It Wave 11): the promoted head route
#     (hoist_r2 at even row counts, the per-row hoist
#     kernel at odd counts) is bit-identical to the
#     VDR kernel per row; the claim is proven by the
#     host proof (tests/test_q5k_gpu_helpers.mojo:
#     block_dot2 matches the block_dot pair exactly)
#     and the card pricing instrument
#     (tests/server_proof_head_price11.mojo: HEAD_CMP
#     0 mismatches at the real head shape), so the
#     walker asserts the identity claim is stated.
#   - q6k_vdr_r2 entries (identity=True, added by
#     critic cycle 1 group L172): the 2-row Q6_K VDR
#     variant (shared-memory scale staging, activation
#     quads shared across the row pair) is bit-identical
#     to the VDR kernel per row; the claim is proven by
#     the host proof (tests/test_q6k_r2_helpers.mojo:
#     the staging arithmetic reproduces every element's
#     signed scale) and the card pricing instrument
#     (tests/server_proof_q6k_price.mojo: Q6K_CMP 0
#     mismatches at the real down shape), so the walker
#     asserts the identity claim is stated. The row is
#     knob-gated, not promoted; the walker's concern is
#     the claim, not the gate.
#   - prefill_kv_append_batch entries (identity=True,
#     added by Beat-It Wave 7): the batched append
#     writes each row's elements to the same slot
#     offsets the per-row append writes; the claim is
#     proven by the device proof
#     (tests/server_proof_kv_append_batch.mojo: legs
#     A/B/C exact), so the walker asserts the identity
#     claim is stated.
#   - dequant_f16_arena entries (identity=True, added
#     by Beat-It Wave 8): the arena provisioning is
#     bit-identical to the per-call provisioning (only
#     the scratch's storage and a provably redundant
#     zero-fill change); the claim is proven by the
#     device proof (tests/server_proof_prefill_arena
#     .mojo) and the whole-prefill fingerprint, so the
#     walker asserts the identity claim is stated.
#   - verify_gemv entries (identity=True): the Q4_K host
#     twin must be BYTE-IDENTICAL to running the reference
#     decode GEMV per row; the Q5_K/Q6_K rows carry the
#     same claim, proven for their typed twins in
#     tests/test_verify_gemv_typed.mojo, and are asserted
#     here as claims on the table.
#   - VDR and fusion entries (identity=False, no host
#     twin): pairing on host is impossible by construction
#     (their twins are device kernels); the suite asserts
#     the table says so honestly - identity False, a
#     tolerance naming the golden-gated card proof, and a
#     filed citation - instead of claiming a host check
#     that does not exist. The gate_up_separate_vdr entry
#     (added by Beat-It Wave 9) is in this class: it
#     selects between two device routes (the separate
#     VDR pair over the F1-B fused launch), so its proof
#     is the card window's golden gate and token stream,
#     not a host twin.
#   - Loser entries: asserted non-selectable, always.
#
# Fixtures are SYNTHETIC (deterministic LCG bytes, tamed
# headers, the Wave A/F2 fixture discipline).

from std.math import exp, log
from std.testing import TestSuite, assert_true, assert_equal

from dispatch.table import (
    VARIANT_FUSE_GATE_UP,
    VARIANT_GATE_UP_SEPARATE_VDR,
    VARIANT_FUSE_QKV,
    VARIANT_FUSE_QKV_MIXED_V,
    VARIANT_VDR,
    VARIANT_VERIFY_GEMV,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    VARIANT_DEQUANT_F16,
    VARIANT_DEQUANT_F16_BIG,
    VARIANT_DEQUANT_F16_FAST,
    VARIANT_DEQUANT_F16_DBUF,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_PREFILL_RESIDENT,
    VARIANT_PREFILL_KV_APPEND_BATCH,
    VARIANT_DEQUANT_F16_ARENA,
    VARIANT_VERIFY_RESIDENT,
    VARIANT_Q5K_VDR_HOIST,
    VARIANT_Q6K_VDR_R2,
    seeded_table,
)
from kernels.gemm.gemm import q4k_gemm_cpu, q5k_gemm_cpu, q6k_gemm_cpu
from kernels.gemm.gemm_wmma import (
    q4k_gemm_wmma_cpu,
    q5k_gemm_wmma_cpu,
    q6k_gemm_wmma_cpu,
)
from kernels.gemm.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_cpu,
    q5k_gemm_wmma_wide_cpu,
    q6k_gemm_wmma_wide_cpu,
)
from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.verify_gemv.verify_gemv import verify_gemv_cpu
from kernels.dequant.dequant_f16 import (
    q4k_dequant_f16_cpu,
    q5k_dequant_f16_cpu,
    q6k_dequant_f16_cpu,
)
from kernels.gemm.gemm_f16_wmma import (
    f16_gemm_wmma_cpu,
    f16_gemm_wmma_big_cpu,
    f16_gemm_wmma_big_dbuf_cpu,
)


def _lcg(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def _fixture(
    rows: Int, cols: Int, row_bytes_per_sb: Int, seed: UInt32, kind: Int
) -> List[UInt8]:
    var sb_count = cols // 256
    var row_bytes = sb_count * row_bytes_per_sb
    var w = List[UInt8](capacity=rows * row_bytes)
    w.resize(rows * row_bytes, UInt8(0))
    var state = seed
    for i in range(len(w)):
        state = _lcg(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(rows):
        for sb in range(sb_count):
            var off = row * row_bytes + sb * row_bytes_per_sb
            if kind == 14:  # Q6_K: d at the block tail
                w[off + 208] = 0x00
                w[off + 209] = 0x1C
            else:  # Q4_K / Q5_K header discipline
                w[off] = 0x00
                w[off + 1] = 0x1C
                w[off + 2] = 0x00
                w[off + 3] = 0x18
    return w^


def _make_x(batch: Int, cols: Int, seed: UInt32) -> List[Float32]:
    var x = List[Float32](capacity=batch * cols)
    x.resize(batch * cols, Float32(0.0))
    var state = seed
    for i in range(len(x)):
        state = _lcg(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(64.0)
    return x^


def _rel_err(got: List[Float32], want: List[Float32]) -> Float64:
    var worst = Float64(0.0)
    var scale = Float64(1.0)
    for i in range(len(want)):
        var r = Float64(want[i])
        if r < 0:
            r = -r
        if r > scale:
            scale = r
        var d = Float64(got[i]) - Float64(want[i])
        if d < 0:
            d = -d
        if d > worst:
            worst = d
    return worst / scale


def _kl_rows_max(
    got: List[Float32], want: List[Float32], batch: Int, rows: Int
) -> Float64:
    """Worst per-row KL(softmax(want) || softmax(got))."""
    var worst = Float64(0.0)
    for b in range(batch):
        var base = b * rows
        var max_w = Float64(want[base])
        var max_g = Float64(got[base])
        for i in range(1, rows):
            if Float64(want[base + i]) > max_w:
                max_w = Float64(want[base + i])
            if Float64(got[base + i]) > max_g:
                max_g = Float64(got[base + i])
        var sum_w = Float64(0.0)
        var sum_g = Float64(0.0)
        for i in range(rows):
            sum_w += exp(Float64(want[base + i]) - max_w)
            sum_g += exp(Float64(got[base + i]) - max_g)
        var kl = Float64(0.0)
        for i in range(rows):
            var p = exp(Float64(want[base + i]) - max_w) / sum_w
            var q = exp(Float64(got[base + i]) - max_g) / sum_g
            if p > 0.0 and q > 0.0:
                kl += p * log(p / q)
        if kl > worst:
            worst = kl
    return worst


def _pair_wmma(tensor_type: String) raises:
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9100))
    var got: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(42), 12)
        got = q4k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(43), 14)
        got = q6k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(44), 13)
        got = q5k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "wmma pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "wmma pairing KL too large for " + tensor_type
    )


def _pair_wmma_wide(tensor_type: String) raises:
    # The wide tile's host mirrors delegate to the F2
    # mirrors (src/kernels/gemm_wmma_wide.mojo), so the
    # claim checked here is the same fp16-class claim
    # through the wide entry point itself: the wide rows
    # in the table name these mirrors, and their outputs
    # must sit inside the declared bar against the f32
    # GEMM twins, distribution included.
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9200))
    var got: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(52), 12)
        got = q4k_gemm_wmma_wide_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(53), 14)
        got = q6k_gemm_wmma_wide_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(54), 13)
        got = q5k_gemm_wmma_wide_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "wmma wide pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "wmma wide pairing KL too large for " + tensor_type
    )


def _pair_dequant_f16(tensor_type: String) raises:
    # The dequantize-once rows' host pairing: the composed
    # path (dequant mirror feeding the F16 GEMM mirror)
    # against the F2 WMMA mirror EXACTLY (the identity the
    # rows claim), and against the f32 GEMM twins at the
    # fp16 bar with the KL check, like the WMMA pairings.
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9300))
    var got: List[Float32]
    var f2: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(62), 12)
        got = f16_gemm_wmma_cpu(
            q4k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q4k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(63), 14)
        got = f16_gemm_wmma_cpu(
            q6k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q6k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(64), 13)
        got = f16_gemm_wmma_cpu(
            q5k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q5k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    assert_equal(len(got), len(f2))
    for i in range(len(f2)):
        assert_true(
            got[i] == f2[i],
            "dequant pairing broke the F2 identity for " + tensor_type,
        )
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "dequant pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "dequant pairing KL too large for " + tensor_type
    )


def _pair_dequant_f16_big(tensor_type: String) raises:
    # The big-tile rows' host pairing (Beat-It Wave 2):
    # the composed path through the big mirror against
    # the F2 WMMA mirror EXACTLY (the tiling changes no
    # arithmetic), and against the f32 GEMM twins at the
    # fp16 bar with the KL check, as the wave-1 pairing.
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9300))
    var got: List[Float32]
    var f2: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(62), 12)
        got = f16_gemm_wmma_big_cpu(
            q4k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q4k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(63), 14)
        got = f16_gemm_wmma_big_cpu(
            q6k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q6k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(64), 13)
        got = f16_gemm_wmma_big_cpu(
            q5k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q5k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    assert_equal(len(got), len(f2))
    for i in range(len(f2)):
        assert_true(
            got[i] == f2[i],
            "big pairing broke the F2 identity for " + tensor_type,
        )
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "big pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "big pairing KL too large for " + tensor_type
    )


def _pair_dequant_f16_fast(tensor_type: String) raises:
    # The fast rows' host pairing (Beat-It Wave 3): the
    # fast kernels have no CPU mirror of their own
    # because they produce the wave-1 mirror's buffer
    # bit for bit (Gate D fast arms hold that on the
    # device); the composed path the rows select is
    # therefore the dequant mirror feeding the big
    # GEMM mirror, walked here on independent fixtures:
    # EXACTLY the F2 WMMA mirror (the composition's
    # arithmetic is the wave-1 identity through the
    # big tiling), and the f32 GEMM twins at the fp16
    # bar with the KL check, as the wave-1/2 pairings.
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9300))
    var got: List[Float32]
    var f2: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(65), 12)
        got = f16_gemm_wmma_big_cpu(
            q4k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q4k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(66), 14)
        got = f16_gemm_wmma_big_cpu(
            q6k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q6k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(67), 13)
        got = f16_gemm_wmma_big_cpu(
            q5k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q5k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    assert_equal(len(got), len(f2))
    for i in range(len(f2)):
        assert_true(
            got[i] == f2[i],
            "fast pairing broke the F2 identity for " + tensor_type,
        )
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "fast pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "fast pairing KL too large for " + tensor_type
    )


def _pair_dequant_f16_dbuf(tensor_type: String) raises:
    # The dbuf rows' host pairing (Beat-It Wave 4): the
    # dbuf mirror delegates to the shared accumulation
    # (the schedule changes no arithmetic), so the
    # composed path the rows select is the dequant
    # mirror feeding the dbuf mirror, walked here on
    # independent fixtures: EXACTLY the F2 WMMA mirror
    # (the composition's arithmetic is the wave-1
    # identity through the big tiling), and the f32
    # GEMM twins at the fp16 bar with the KL check, as
    # the wave-1/2/3 pairings.
    comptime ROWS = 32
    comptime COLS = 512
    comptime BATCH = 17
    var x = _make_x(BATCH, COLS, UInt32(9400))
    var got: List[Float32]
    var f2: List[Float32]
    var want: List[Float32]
    if tensor_type == "Q4_K":
        var w = _fixture(ROWS, COLS, 144, UInt32(68), 12)
        got = f16_gemm_wmma_big_dbuf_cpu(
            q4k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q4k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q4k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    elif tensor_type == "Q6_K":
        var w = _fixture(ROWS, COLS, 210, UInt32(69), 14)
        got = f16_gemm_wmma_big_dbuf_cpu(
            q6k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q6k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q6k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    else:
        var w = _fixture(ROWS, COLS, 176, UInt32(70), 13)
        got = f16_gemm_wmma_big_dbuf_cpu(
            q5k_dequant_f16_cpu(w, ROWS, COLS), x, BATCH, ROWS, COLS
        )
        f2 = q5k_gemm_wmma_cpu(w, x, BATCH, ROWS, COLS)
        want = q5k_gemm_cpu(w, x, BATCH, ROWS, COLS)
    assert_equal(len(got), len(f2))
    for i in range(len(f2)):
        assert_true(
            got[i] == f2[i],
            "dbuf pairing broke the F2 identity for " + tensor_type,
        )
    var rel = _rel_err(got, want)
    assert_true(
        rel <= 5.0e-3,
        "dbuf pairing outside the fp16 bar for " + tensor_type,
    )
    var kl = _kl_rows_max(got, want, BATCH, ROWS)
    assert_true(
        kl <= 1.0e-2, "dbuf pairing KL too large for " + tensor_type
    )


def test_pairing_walks_every_seeded_entry() raises:
    var table = seeded_table()
    var wmma_checked = List[String]()
    var wide_checked = List[String]()
    var dequant_checked = List[String]()
    var big_checked = List[String]()
    var fast_checked = List[String]()
    var dbuf_checked = List[String]()
    var gqa_checked = 0
    var splitdot_checked = 0
    var resident_checked = 0
    var verify_resident_checked = 0
    var hoist_checked = 0
    var q6k_r2_checked = 0
    var kv_append_checked = 0
    var arena_checked = 0
    var card_only = 0
    var losers = 0
    var identity_claims = 0
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        assert_true(
            e.citation.startswith("bench/"),
            "every seeded entry cites a filed bench note",
        )
        # The citation must name a file that exists, not only
        # a string with the right prefix: open it (citations
        # are repo-root relative; the suite runs from the
        # engine root, so try the repo-root form first).
        var citation_ok = False
        try:
            var cf = open("../" + e.citation, "r")
            cf.close()
            citation_ok = True
        except:
            pass
        if not citation_ok:
            try:
                var cf2 = open(e.citation, "r")
                cf2.close()
                citation_ok = True
            except:
                pass
        assert_true(
            citation_ok,
            "seeded entry "
            + e.key.site
            + "/"
            + e.key.tensor_type
            + " cites a bench note that does not exist: "
            + e.citation,
        )
        if not e.selectable:
            losers += 1
            assert_equal(e.variant, VARIANT_WAVE32)
            continue
        if e.variant == VARIANT_WMMA_WIDE:
            assert_true(not e.identity)
            var seen_w = False
            for j in range(len(wide_checked)):
                if wide_checked[j] == e.key.tensor_type:
                    seen_w = True
            if not seen_w:
                _pair_wmma_wide(e.key.tensor_type)
                wide_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_WMMA:
            assert_true(not e.identity)
            var seen = False
            for j in range(len(wmma_checked)):
                if wmma_checked[j] == e.key.tensor_type:
                    seen = True
            if not seen:
                _pair_wmma(e.key.tensor_type)
                wmma_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_DEQUANT_F16:
            assert_true(not e.identity)
            var seen_d = False
            for j in range(len(dequant_checked)):
                if dequant_checked[j] == e.key.tensor_type:
                    seen_d = True
            if not seen_d:
                _pair_dequant_f16(e.key.tensor_type)
                dequant_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_DEQUANT_F16_BIG:
            assert_true(not e.identity)
            var seen_b = False
            for j in range(len(big_checked)):
                if big_checked[j] == e.key.tensor_type:
                    seen_b = True
            if not seen_b:
                _pair_dequant_f16_big(e.key.tensor_type)
                big_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_DEQUANT_F16_FAST:
            assert_true(not e.identity)
            var seen_f = False
            for j in range(len(fast_checked)):
                if fast_checked[j] == e.key.tensor_type:
                    seen_f = True
            if not seen_f:
                _pair_dequant_f16_fast(e.key.tensor_type)
                fast_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_DEQUANT_F16_DBUF:
            assert_true(not e.identity)
            var seen_u = False
            for j in range(len(dbuf_checked)):
                if dbuf_checked[j] == e.key.tensor_type:
                    seen_u = True
            if not seen_u:
                _pair_dequant_f16_dbuf(e.key.tensor_type)
                dbuf_checked.append(e.key.tensor_type)
        elif e.variant == VARIANT_ATTN_GQA:
            gqa_checked += 1
            assert_true(
                e.identity,
                "attn_gqa entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "attn_gqa tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_ATTN_GQA_SPLITDOT:
            splitdot_checked += 1
            assert_true(
                not e.identity,
                "attn_gqa_splitdot entries claim no identity",
            )
            assert_true(
                "second named exception" in e.tolerance,
                "attn_gqa_splitdot tolerance names the"
                " gate's second named exception",
            )
        elif e.variant == VARIANT_PREFILL_RESIDENT:
            resident_checked += 1
            assert_true(
                e.identity,
                "prefill_resident entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "prefill_resident tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_PREFILL_KV_APPEND_BATCH:
            kv_append_checked += 1
            assert_true(
                e.identity,
                "prefill_kv_append_batch entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "kv_append tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_DEQUANT_F16_ARENA:
            arena_checked += 1
            assert_true(
                e.identity,
                "dequant_f16_arena entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "arena tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_VERIFY_RESIDENT:
            verify_resident_checked += 1
            assert_true(
                e.identity,
                "verify_resident entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "verify_resident tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_Q5K_VDR_HOIST:
            hoist_checked += 1
            assert_true(
                e.identity,
                "q5k_vdr_hoist entries claim bit identity",
            )
            assert_true(
                "bit-identical" in e.tolerance,
                "hoist tolerance states the bit-identity basis",
            )
        elif e.variant == VARIANT_Q6K_VDR_R2:
            q6k_r2_checked += 1
            assert_true(
                e.identity,
                "q6k_vdr_r2 entries claim bit identity",
            )
        elif e.variant == VARIANT_VERIFY_GEMV:
            identity_claims += 1
            assert_true(
                e.identity, "verify entries claim byte identity"
            )
            assert_true(
                "bit-identical" in e.tolerance
                or "byte-identical" in e.tolerance,
                "verify tolerance states the identity basis",
            )
        elif (
            e.variant == VARIANT_VDR
            or e.variant == VARIANT_FUSE_GATE_UP
            or e.variant == VARIANT_GATE_UP_SEPARATE_VDR
            or e.variant == VARIANT_FUSE_QKV
            or e.variant == VARIANT_FUSE_QKV_MIXED_V
        ):
            card_only += 1
            assert_true(not e.identity)
            assert_true(
                "golden" in e.tolerance,
                "card-only entries name their golden card proof",
            )
        else:
            assert_true(False, "unknown seeded variant: " + e.variant)
    assert_equal(len(wmma_checked), 3)
    assert_equal(len(wide_checked), 3)
    assert_equal(len(dequant_checked), 3)
    assert_equal(len(big_checked), 3)
    assert_equal(len(fast_checked), 3)
    assert_equal(len(dbuf_checked), 3)
    assert_equal(gqa_checked, 2)
    assert_equal(splitdot_checked, 2)
    assert_equal(resident_checked, 2)
    assert_equal(verify_resident_checked, 1)
    assert_equal(hoist_checked, 1)
    assert_equal(q6k_r2_checked, 1)
    assert_equal(kv_append_checked, 2)
    assert_equal(arena_checked, 6)
    assert_equal(identity_claims, 3)
    assert_true(card_only > 0)
    assert_equal(losers, 3)


def test_verify_entry_byte_identical_to_reference() raises:
    # The Q4_K verify entry's identity claim, proven here
    # directly: the verify twin's output equals per-row
    # reference GEMV output exactly, element for element.
    var rows = 8
    var cols = 512
    var t_count = 4
    var w = _fixture(rows, cols, 144, UInt32(987654321), 12)
    # Retame the Q4_K headers to the verify fixture's
    # d/dmin (0.01 / 0.002) so the dots stay modest.
    var row_bytes = (cols // 256) * 144
    for row in range(rows):
        for sb in range(cols // 256):
            var off = row * row_bytes + sb * 144
            w[off] = UInt8(0x12)
            w[off + 1] = UInt8(0x23)
            w[off + 2] = UInt8(0xB8)
            w[off + 3] = UInt8(0x14)
    var xs = _make_x(t_count, cols, UInt32(12345))
    var got = verify_gemv_cpu(w, xs, rows, cols, t_count, 2, 8)
    for t in range(t_count):
        var xrow = List[Float32](capacity=cols)
        for c in range(cols):
            xrow.append(xs[t * cols + c])
        var want = k1_gemv_cpu(w, xrow, rows, cols)
        for r in range(rows):
            assert_equal(got[t * rows + r], want[r])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
