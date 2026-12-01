# test_gpu_embedding_vm.mojo - VM tests for Lane C2's device
# embedding pure parts (src/ops/gpu_embedding.mojo).
#
# The device dequant kernel is proven on the card by
# tests/server_proof_gpu_layer.mojo against
# GlimmerModel.embed_token; here, with no device: the
# super-block / row byte arithmetic for every served dtype
# and the named refusals for the unserved ones.
#
# For the coordinator: wire this file into run_tests.sh's
# TestSuite list (lane files are named in the lane report;
# run_tests.sh is coordinator-only).

from std.testing import TestSuite, assert_true, assert_equal

from ops.gpu_embedding import (
    embedding_sb_bytes,
    embedding_row_bytes,
    embed_batch_launch,
    EMB_THREADS,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    DT_F16,
    DT_F32,
)


def test_sb_and_row_bytes() raises:
    assert_equal(embedding_sb_bytes(DT_Q4_K), 144, "Q4_K super-block")
    assert_equal(embedding_sb_bytes(DT_Q6_K), 210, "Q6_K super-block")
    assert_equal(embedding_sb_bytes(DT_Q5_K), 176, "Q5_K super-block")
    assert_equal(embedding_sb_bytes(DT_F16), 0, "F16 has no super-blocks")
    # Glimmer hidden 6656 = 26 super-blocks.
    assert_equal(embedding_row_bytes(DT_Q4_K, 6656), 26 * 144, "Q4_K row")
    assert_equal(embedding_row_bytes(DT_Q6_K, 6656), 26 * 210, "Q6_K row")
    assert_equal(embedding_row_bytes(DT_Q5_K, 6656), 26 * 176, "Q5_K row")
    assert_equal(embedding_row_bytes(DT_F16, 6656), 6656 * 2, "F16 row")
    assert_equal(embedding_row_bytes(DT_F32, 6656), 6656 * 4, "F32 row")


def test_refusals_by_name() raises:
    var refused = False
    try:
        _ = embedding_sb_bytes(7)
    except e:
        refused = String(e).find("gpu_embedding_unsupported_dtype") != -1
    assert_true(refused, "unknown dtype must refuse by name")
    refused = False
    try:
        _ = embedding_row_bytes(DT_Q4_K, 6650)
    except e:
        refused = String(e).find("gpu_embedding_bad_shape") != -1
    assert_true(refused, "non-block hidden must refuse by name")
    refused = False
    try:
        _ = embedding_row_bytes(DT_Q4_K, 0)
    except e:
        refused = String(e).find("gpu_embedding_bad_shape") != -1
    assert_true(refused, "zero hidden must refuse by name")


def test_embed_batch_launch_plan() raises:
    # Beat-It Wave 6: the batched gather's launch plan -
    # total elements and grid blocks at EMB_THREADS per
    # block, ceiling division at the seam.
    var plan = embed_batch_launch(512, 6656)
    assert_equal(plan[0], 512 * 6656, "512-row gather total")
    assert_equal(
        plan[1], (512 * 6656 + EMB_THREADS - 1) // EMB_THREADS, "grid"
    )
    var one = embed_batch_launch(1, 6656)
    assert_equal(one[0], 6656)
    assert_equal(one[1], (6656 + EMB_THREADS - 1) // EMB_THREADS)
    var exact = embed_batch_launch(1, EMB_THREADS)
    assert_equal(exact[1], 1, "an exact block stays one block")
    var over = embed_batch_launch(1, EMB_THREADS + 1)
    assert_equal(over[1], 2, "one element over spills to two blocks")


def test_embed_batch_launch_refusals() raises:
    for bad in [Tuple[Int, Int](0, 6656), Tuple[Int, Int](512, 0), Tuple[Int, Int](-1, 8)]:
        var refused = False
        try:
            _ = embed_batch_launch(bad[0], bad[1])
        except e:
            refused = String(e).find("gpu_embedding_bad_shape") != -1
        assert_true(refused, "non-positive batch/hidden must refuse by name")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
