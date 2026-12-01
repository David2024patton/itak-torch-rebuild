# test_gpu_prefill_vm.mojo - VM tests for Wave D Lane D1's
# batched-prefill pure parts (src/model/gpu_layer_batch.mojo
# shape validators and row slicing, src/model/gpu_model.mojo's
# prefill row helpers).
#
# The device launches themselves are proven on the card by
# tests/server_proof_gemm.mojo, tests/server_proof_prefill.mojo
# and the golden window; what runs here, with no device, is
# the host-side shape discipline that can be wrong before a
# launch: the batched projection validator and its named
# refusals (including the F16 batch refusal), and the flat
# batch row slice/place round-trip the batch step is built on.

from std.testing import TestSuite, assert_true, assert_equal

from model.gpu_layer import DT_Q4_K, DT_Q6_K, DT_Q5_K, DT_F32, DT_F16
from model.gpu_layer_batch import (
    gpu_layer_check_proj_batch,
    gpu_layer_check_prefill_wmma,
    gpu_layer_check_prefill_wmma_wide,
    gpu_layer_check_prefill_dequant_f16,
    gpu_layer_check_prefill_dequant_f16_fast,
    gpu_layer_check_prefill_dequant_f16_dbuf,
    batch_row_slice,
    batch_row_place,
)


def test_check_proj_batch_accepts_glimmer_shapes() raises:
    gpu_layer_check_proj_batch("attn_q", DT_Q4_K, 4096, 6656, 6, 6 * 6656)
    gpu_layer_check_proj_batch(
        "ffn_down", DT_Q6_K, 6656, 19968, 256, 256 * 19968
    )
    gpu_layer_check_proj_batch("output", DT_Q5_K, 202048, 6656, 1, 6656)
    gpu_layer_check_proj_batch("normlike", DT_F32, 6656, 6656, 64, 64 * 6656)


def test_check_proj_batch_refuses_by_name() raises:
    var names = List[String]()
    try:
        gpu_layer_check_proj_batch("x", DT_Q4_K, 4096, 6656, 6, 123)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj_batch("x", DT_F16, 4096, 6656, 6, 6 * 6656)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj_batch("x", DT_Q4_K, 4095, 6656, 6, 6 * 6656)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj_batch("x", DT_Q6_K, 4096, 6656, 0, 0)
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("gpu_layer_bad_shape") != -1,
        "flat length refusal misnamed",
    )
    assert_true(
        names[1].find("gpu_layer_unsupported_dtype") != -1,
        "F16 batch refusal misnamed",
    )
    assert_true(
        names[2].find("gpu_layer_bad_shape") != -1,
        "odd Q4 rows refusal misnamed",
    )
    assert_true(
        names[3].find("gpu_layer_bad_shape") != -1,
        "zero batch refusal misnamed",
    )


def test_check_prefill_wmma_coverage() raises:
    # Covered: the three quantized shapes at super-block
    # cols, any positive rows/batch (partial WMMA tiles
    # are zero-filled by the kernels).
    gpu_layer_check_prefill_wmma("attn_q", DT_Q4_K, 4096, 6656, 1022)
    gpu_layer_check_prefill_wmma("ffn_down", DT_Q6_K, 6656, 19968, 16)
    gpu_layer_check_prefill_wmma("output", DT_Q5_K, 202048, 6656, 17)
    gpu_layer_check_prefill_wmma("odd_rows", DT_Q4_K, 4095, 6656, 6)
    # Refused by name: F32 slots, off-step cols, zero batch.
    var names = List[String]()
    try:
        gpu_layer_check_prefill_wmma("x", DT_F32, 4096, 6656, 6)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma("x", DT_Q4_K, 4096, 6657, 6)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma("x", DT_Q6_K, 4096, 6656, 0)
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find("gpu_layer_prefill_wmma_unsupported") != -1,
            "wmma refusal misnamed at case " + String(i),
        )


def test_check_prefill_wmma_wide_coverage() raises:
    # Covered: the three quantized shapes at super-block
    # cols with a batch of at least one full wide tile
    # (32), partial output tiles included.
    gpu_layer_check_prefill_wmma_wide("attn_q", DT_Q4_K, 4096, 6656, 1022)
    gpu_layer_check_prefill_wmma_wide("ffn_down", DT_Q6_K, 6656, 19968, 32)
    gpu_layer_check_prefill_wmma_wide("output", DT_Q5_K, 202048, 6656, 33)
    gpu_layer_check_prefill_wmma_wide("odd_rows", DT_Q4_K, 4095, 6656, 64)
    # Refused by name, all in the F2 family: F32 slots,
    # off-step cols, zero batch (the F2 checks), and the
    # wide-specific rule, a batch below one full wide
    # tile (16 and 31).
    var names = List[String]()
    try:
        gpu_layer_check_prefill_wmma_wide("x", DT_F32, 4096, 6656, 64)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma_wide("x", DT_Q4_K, 4096, 6657, 64)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma_wide("x", DT_Q6_K, 4096, 6656, 0)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma_wide("x", DT_Q4_K, 4096, 6656, 16)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_wmma_wide("x", DT_Q5_K, 4096, 6656, 31)
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(5):
        assert_true(
            names[i].find("gpu_layer_prefill_wmma_unsupported") != -1,
            "wide wmma refusal misnamed at case " + String(i),
        )


def test_check_prefill_dequant_f16_coverage() raises:
    # Covered (Beat-It Wave 1): the three quantized shapes
    # at super-block cols, any positive batch - the F16
    # kernel serves partial tiles, so there is no wide-
    # style minimum-batch rule (batch 16 and 17 stand).
    gpu_layer_check_prefill_dequant_f16("attn_q", DT_Q4_K, 4096, 6656, 1022)
    gpu_layer_check_prefill_dequant_f16("ffn_down", DT_Q6_K, 6656, 19968, 16)
    gpu_layer_check_prefill_dequant_f16("output", DT_Q5_K, 202048, 6656, 17)
    gpu_layer_check_prefill_dequant_f16("odd_rows", DT_Q4_K, 4095, 6656, 6)
    # Refused by name: F32 slots, off-step cols, zero batch.
    var names = List[String]()
    try:
        gpu_layer_check_prefill_dequant_f16("x", DT_F32, 4096, 6656, 6)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16("x", DT_Q4_K, 4096, 6657, 6)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16("x", DT_Q6_K, 4096, 6656, 0)
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find("gpu_layer_prefill_dequant_f16_unsupported") != -1,
            "dequant f16 refusal misnamed at case " + String(i),
        )


def test_check_prefill_dequant_f16_fast_coverage() raises:
    # Covered (Beat-It Wave 3): the same shapes as the
    # wave-1 check - the fast variant swaps only the
    # dequant kernels, so the coverage is the route's.
    gpu_layer_check_prefill_dequant_f16_fast(
        "attn_q", DT_Q4_K, 4096, 6656, 1022
    )
    gpu_layer_check_prefill_dequant_f16_fast(
        "ffn_down", DT_Q6_K, 6656, 19968, 16
    )
    gpu_layer_check_prefill_dequant_f16_fast(
        "output", DT_Q5_K, 202048, 6656, 17
    )
    gpu_layer_check_prefill_dequant_f16_fast(
        "odd_rows", DT_Q4_K, 4095, 6656, 6
    )
    # Refused by name, under the fast name: F32 slots,
    # off-step cols, zero batch.
    var names = List[String]()
    try:
        gpu_layer_check_prefill_dequant_f16_fast(
            "x", DT_F32, 4096, 6656, 6
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16_fast(
            "x", DT_Q4_K, 4096, 6657, 6
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16_fast(
            "x", DT_Q6_K, 4096, 6656, 0
        )
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find(
                "gpu_layer_prefill_dequant_f16_fast_unsupported"
            )
            != -1,
            "dequant f16 fast refusal misnamed at case " + String(i),
        )


def test_check_prefill_dequant_f16_dbuf_coverage() raises:
    # Covered (Beat-It Wave 4): the same shapes as the
    # wave-2 big check - the dbuf variant swaps only
    # the staging schedule inside the big kernel, so
    # the coverage is the kernel's.
    gpu_layer_check_prefill_dequant_f16_dbuf(
        "attn_q", DT_Q4_K, 4096, 6656, 1022
    )
    gpu_layer_check_prefill_dequant_f16_dbuf(
        "ffn_down", DT_Q6_K, 6656, 19968, 16
    )
    gpu_layer_check_prefill_dequant_f16_dbuf(
        "output", DT_Q5_K, 202048, 6656, 17
    )
    gpu_layer_check_prefill_dequant_f16_dbuf(
        "odd_rows", DT_Q4_K, 4095, 6656, 6
    )
    # Refused by name, under the dbuf name: F32 slots,
    # off-step cols, zero batch.
    var names = List[String]()
    try:
        gpu_layer_check_prefill_dequant_f16_dbuf(
            "x", DT_F32, 4096, 6656, 6
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16_dbuf(
            "x", DT_Q4_K, 4096, 6657, 6
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_prefill_dequant_f16_dbuf(
            "x", DT_Q6_K, 4096, 6656, 0
        )
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find(
                "gpu_layer_prefill_dequant_f16_dbuf_unsupported"
            )
            != -1,
            "dequant f16 dbuf refusal misnamed at case " + String(i),
        )


def test_batch_row_slice_place_roundtrip() raises:
    var width = 4
    var batch = 3
    var x = List[Float32](capacity=batch * width)
    x.resize(batch * width, Float32(0.0))
    for i in range(len(x)):
        x[i] = Float32(i)
    var row = batch_row_slice(x, 1, width)
    assert_equal(len(row), width)
    for j in range(width):
        assert_true(row[j] == Float32(width + j), "slice row wrong")
    var newrow = List[Float32](capacity=width)
    newrow.resize(width, Float32(-1.0))
    batch_row_place(x, 2, width, newrow)
    for j in range(width):
        assert_true(x[2 * width + j] == Float32(-1.0), "place row wrong")
        assert_true(x[j] == Float32(j), "place touched another row")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
