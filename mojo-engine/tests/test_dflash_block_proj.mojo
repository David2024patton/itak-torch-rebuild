# test_dflash_block_proj.mojo - Wave P2: the DFlash
# draft's block projection host twin
# (src/spec/dflash_block_proj.mojo).
#
# The block twin dispatches per slot to the GEMM CPU twins
# or the typed verify twin in chunks; both delegate per
# row to the same GEMV twins draft_proj calls, so the
# block output must be BIT-IDENTICAL to applying
# draft_proj row by row - asserted exactly here, per
# dtype, at batch widths 1, 3, 8, 9, 16 (8 and 9 straddle
# the verify class's chunk capacity). Fixtures are
# synthetic in the family style (LCG bytes, tamed scale
# headers, masked f16 patterns). The route table and the
# named refusals are asserted too. What this proves is the
# dispatch, the chunking, and the layout; the device
# launchers' parity against this twin is the kernel
# family bar and card work, compile-gated on host.

from std.testing import TestSuite, assert_true, assert_equal

from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    TensorSlot,
)
from spec.dflash_block_proj import (
    DFLASH_BLOCK_ROUTE_GEMM,
    DFLASH_BLOCK_ROUTE_VERIFY,
    dflash_block_chunks,
    dflash_block_proj_cpu,
    dflash_block_route,
)
from spec.dflash_model import draft_proj


def _lcg(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def _x(batch: Int, cols: Int, seed: UInt32) -> List[Float32]:
    var out = List[Float32](capacity=batch * cols)
    var state = seed
    for _ in range(batch * cols):
        state = _lcg(state)
        out.append(
            Float32(Int((state >> 16) & 0xFF) - 128) / Float32(64.0)
        )
    return out^


def _k_bytes(
    rows: Int, cols: Int, sb_bytes: Int, seed: UInt32, q6k: Bool
) -> List[UInt8]:
    """LCG bytes with tamed super-block scale headers, the
    test_gemm_cpu pattern (Q6_K's scale sits at the block
    tail; the K family header leads)."""
    var row_bytes = (cols // 256) * sb_bytes
    var w = List[UInt8](capacity=rows * row_bytes)
    w.resize(rows * row_bytes, UInt8(0))
    var state = seed
    for i in range(len(w)):
        state = _lcg(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(rows):
        for sb in range(cols // 256):
            var off = row * row_bytes + sb * sb_bytes
            if q6k:
                w[off + 208] = 0x00
                w[off + 209] = 0x1C
            else:
                w[off] = 0x00
                w[off + 1] = 0x1C
                w[off + 2] = 0x00
                w[off + 3] = 0x18
    return w^


def _f16_bytes(rows: Int, cols: Int, seed: UInt32) -> List[UInt8]:
    var w = List[UInt8](capacity=rows * cols * 2)
    var state = seed
    for _ in range(rows * cols):
        state = _lcg(state)
        var bits = (state >> 16) & 0x3BFF
        w.append(UInt8(bits & 0xFF))
        w.append(UInt8((bits >> 8) & 0xFF))
    return w^


def _check_block(
    slot: TensorSlot, batch: Int, seed: UInt32, label: String
) raises:
    var x = _x(batch, slot.cols, seed)
    var got = dflash_block_proj_cpu(slot, x, batch)
    assert_equal(len(got), batch * slot.rows)
    for b in range(batch):
        var row = List[Float32](capacity=slot.cols)
        for i in range(slot.cols):
            row.append(x[b * slot.cols + i])
        var want = draft_proj(slot, row)
        for r in range(slot.rows):
            assert_true(
                got[b * slot.rows + r] == want[r],
                label
                + " mismatch at batch "
                + String(b)
                + " row "
                + String(r),
            )


def test_route_table() raises:
    assert_equal(
        dflash_block_route("a", DT_Q4_K, 8, 512), DFLASH_BLOCK_ROUTE_GEMM
    )
    assert_equal(
        dflash_block_route("a", DT_Q5_K, 7, 512), DFLASH_BLOCK_ROUTE_GEMM
    )
    assert_equal(
        dflash_block_route("a", DT_Q6_K, 7, 512), DFLASH_BLOCK_ROUTE_GEMM
    )
    assert_equal(
        dflash_block_route("a", DT_F32, 8, 512), DFLASH_BLOCK_ROUTE_GEMM
    )
    # Q4_K output rows off the K1 tile (odd) take the
    # verify route, whose grid is one workgroup per row.
    assert_equal(
        dflash_block_route("a", DT_Q4_K, 7, 512), DFLASH_BLOCK_ROUTE_VERIFY
    )
    # F16 has no GEMM form at any shape.
    assert_equal(
        dflash_block_route("a", DT_F16, 8, 512), DFLASH_BLOCK_ROUTE_VERIFY
    )
    assert_equal(
        dflash_block_route("a", DT_F16, 8, 100), DFLASH_BLOCK_ROUTE_VERIFY
    )
    # F32 off the GEMM step takes the dense verify form,
    # which strides any cols.
    assert_equal(
        dflash_block_route("a", DT_F32, 8, 100), DFLASH_BLOCK_ROUTE_VERIFY
    )


def test_chunks_cover_exactly() raises:
    var c16 = dflash_block_chunks(16)
    assert_equal(len(c16), 2)
    assert_equal(c16[0], 8)
    assert_equal(c16[1], 8)
    var c9 = dflash_block_chunks(9)
    assert_equal(len(c9), 2)
    assert_equal(c9[0], 8)
    assert_equal(c9[1], 1)
    var c3 = dflash_block_chunks(3)
    assert_equal(len(c3), 1)
    assert_equal(c3[0], 3)
    assert_equal(len(dflash_block_chunks(0)), 0)


def test_block_q4k_bit_identical() raises:
    var slot = TensorSlot(
        String("blk.0.attn_q.weight"),
        DT_Q4_K,
        8,
        512,
        _k_bytes(8, 512, 144, UInt32(42), False),
        List[Float32](),
    )
    for batch in [1, 3, 8, 9, 16]:
        _check_block(slot, batch, UInt32(1000 + batch), "q4k gemm route")


def test_block_q4k_odd_rows_bit_identical() raises:
    var slot = TensorSlot(
        String("blk.0.attn_v.weight"),
        DT_Q4_K,
        7,
        512,
        _k_bytes(7, 512, 144, UInt32(43), False),
        List[Float32](),
    )
    for batch in [1, 9, 16]:
        _check_block(slot, batch, UInt32(2000 + batch), "q4k verify route")


def test_block_q6k_bit_identical() raises:
    var slot = TensorSlot(
        String("blk.0.attn_output.weight"),
        DT_Q6_K,
        8,
        512,
        _k_bytes(8, 512, 210, UInt32(44), True),
        List[Float32](),
    )
    for batch in [1, 3, 16]:
        _check_block(slot, batch, UInt32(3000 + batch), "q6k gemm route")


def test_block_q5k_bit_identical() raises:
    var slot = TensorSlot(
        String("blk.0.ffn_down.weight"),
        DT_Q5_K,
        8,
        512,
        _k_bytes(8, 512, 176, UInt32(45), False),
        List[Float32](),
    )
    for batch in [1, 3, 16]:
        _check_block(slot, batch, UInt32(4000 + batch), "q5k gemm route")


def test_block_f32_both_routes_bit_identical() raises:
    var vals = List[Float32](capacity=8 * 512)
    var state = UInt32(46)
    for _ in range(8 * 512):
        state = _lcg(state)
        vals.append(
            Float32(Int((state >> 16) & 0xFF) - 128) / Float32(256.0)
        )
    var gemm_slot = TensorSlot(
        String("blk.0.fc.weight"),
        DT_F32,
        8,
        512,
        List[UInt8](),
        vals.copy(),
    )
    for batch in [1, 3, 16]:
        _check_block(gemm_slot, batch, UInt32(5000 + batch), "f32 gemm route")
    var vals100 = List[Float32](capacity=8 * 100)
    for _ in range(8 * 100):
        state = _lcg(state)
        vals100.append(
            Float32(Int((state >> 16) & 0xFF) - 128) / Float32(256.0)
        )
    var verify_slot = TensorSlot(
        String("blk.0.fc.weight"),
        DT_F32,
        8,
        100,
        List[UInt8](),
        vals100^,
    )
    for batch in [1, 9, 16]:
        _check_block(
            verify_slot, batch, UInt32(6000 + batch), "f32 verify route"
        )


def test_block_f16_bit_identical() raises:
    var slot = TensorSlot(
        String("blk.0.attn_k.weight"),
        DT_F16,
        8,
        512,
        _f16_bytes(8, 512, UInt32(47)),
        List[Float32](),
    )
    for batch in [1, 3, 9, 16]:
        _check_block(slot, batch, UInt32(7000 + batch), "f16 verify route")


def test_block_refusals_are_named() raises:
    var names = List[String]()
    try:
        _ = dflash_block_route("bad", DT_Q4_K, 8, 100)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = dflash_block_route("bad", 99, 8, 512)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        _ = dflash_block_route("bad", DT_Q6_K, 0, 512)
        names.append("none")
    except e:
        names.append(String(e))
    var slot = TensorSlot(
        String("blk.0.attn_q.weight"),
        DT_Q6_K,
        8,
        512,
        _k_bytes(8, 512, 210, UInt32(48), True),
        List[Float32](),
    )
    try:
        _ = dflash_block_proj_cpu(slot, _x(2, 256, UInt32(1)), 2)
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("spec_dflash_block_shape") != -1,
        "K-quant cols refusal misnamed: " + names[0],
    )
    assert_true(
        names[1].find("spec_dflash_unsupported_dtype") != -1,
        "dtype refusal misnamed: " + names[1],
    )
    assert_true(
        names[2].find("spec_dflash_block_shape") != -1,
        "shape refusal misnamed: " + names[2],
    )
    assert_true(
        names[3].find("spec_dflash_bad_shape") != -1,
        "input length refusal misnamed: " + names[3],
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
