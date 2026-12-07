# test_gpu_layer_vm.mojo - VM tests for Lane C2's GPU layer
# assembly pure parts (src/model/gpu_layer.mojo).
#
# The device launches themselves are proven on the card by
# tests/server_proof_gpu_layer.mojo; what runs here, with no
# device, is everything host-side that can be wrong before a
# launch: the projection/norm shape validators and their
# named refusals, the rope launch-shape arithmetic (the
# kernel has no bounds guard, so the launch must cover the
# pair count EXACTLY), and the host twin of the new gate
# assembly kernel against the CPU model's sigmoid shape.
#
# Claimed in tests/lists/model.txt; run by run_tests.sh's
# TestSuite loop in the assembled order.

from std.testing import TestSuite, assert_true, assert_equal
from std.math import exp

from model.gpu_layer import (
    gpu_layer_check_proj,
    gpu_layer_check_norm,
    gpu_layer_check_fuse_gate_up,
    gpu_layer_check_fuse_qkv,
    rope_launch_shape,
    attn_gate_cpu,
    DT_Q4_K,
    DT_Q6_K,
    DT_F32,
)


def test_check_proj_accepts_glimmer_shapes() raises:
    # Q4_K: rows even, cols a 256 multiple.
    gpu_layer_check_proj("attn_q", DT_Q4_K, 4096, 6656, 6656)
    gpu_layer_check_proj("attn_k", DT_Q4_K, 256, 6656, 6656)
    # Q6_K / F32 shapes.
    gpu_layer_check_proj("ffn_down", DT_Q6_K, 6656, 19968, 19968)
    gpu_layer_check_proj("normlike", DT_F32, 6656, 6656, 6656)


def test_check_proj_refuses_by_name() raises:
    var names = List[String]()
    try:
        gpu_layer_check_proj("x", DT_Q4_K, 4096, 6656, 123)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj("x", 99, 4096, 6656, 6656)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj("x", DT_Q4_K, 4095, 6656, 6656)
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_layer_check_proj("x", DT_Q6_K, 4096, 6650, 6650)
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("gpu_layer_bad_shape") != -1,
        "input length refusal misnamed",
    )
    assert_true(
        names[1].find("gpu_layer_unsupported_dtype") != -1,
        "dtype refusal misnamed",
    )
    assert_true(
        names[2].find("gpu_layer_bad_shape") != -1,
        "odd Q4 rows refusal misnamed",
    )
    assert_true(
        names[3].find("gpu_layer_bad_shape") != -1,
        "cols multiple refusal misnamed",
    )


def test_check_fuse_gate_up() raises:
    # The real Glimmer pair passes.
    gpu_layer_check_fuse_gate_up(
        "ffn_gate", DT_Q4_K, 19968, 6656, "ffn_up", DT_Q4_K, 19968, 6656, 6656
    )
    var names = List[String]()
    # A Q6_K partner refuses by name (fusion is Q4_K only).
    try:
        gpu_layer_check_fuse_gate_up(
            "ffn_gate",
            DT_Q4_K,
            19968,
            6656,
            "ffn_up",
            DT_Q6_K,
            19968,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # Shape mismatch between the pair refuses by name.
    try:
        gpu_layer_check_fuse_gate_up(
            "ffn_gate",
            DT_Q4_K,
            19968,
            6656,
            "ffn_up",
            DT_Q4_K,
            19966,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # Wrong input width refuses by name.
    try:
        gpu_layer_check_fuse_gate_up(
            "ffn_gate",
            DT_Q4_K,
            19968,
            6656,
            "ffn_up",
            DT_Q4_K,
            19968,
            6656,
            6655,
        )
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find("gpu_layer_fuse_gate_up_unsupported") != -1,
            "fuse refusal misnamed at " + String(i),
        )


def test_check_fuse_qkv() raises:
    # The real Glimmer triple passes.
    gpu_layer_check_fuse_qkv(
        "attn_q",
        DT_Q4_K,
        4096,
        6656,
        "attn_k",
        DT_Q4_K,
        1024,
        6656,
        "attn_v",
        DT_Q6_K,
        1024,
        6656,
        6656,
    )
    var names = List[String]()
    # V in the wrong family refuses by name.
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            DT_Q4_K,
            1024,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # Q rows off the 4-row tile refuse by name.
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4098,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            DT_Q6_K,
            1024,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # A width mismatch refuses by name.
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6400,
            "attn_v",
            DT_Q6_K,
            1024,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find("gpu_layer_fuse_qkv_unsupported") != -1,
            "qkv fuse refusal misnamed at " + String(i),
        )


def test_check_fuse_qkv_mixed_v() raises:
    # Tuning wave C1: the census mix the real file proves
    # (Q6_K V per the Wave A census, Q4_K V at blk.6 per
    # the F1-B card refusal) - both types must validate
    # under the mixed-V flag, layer by layer.
    for layer in range(52):
        var v_type = DT_Q4_K if layer % 2 == 0 else DT_Q6_K
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            v_type,
            1024,
            6656,
            6656,
            True,
        )
    var names = List[String]()
    # Q4_K V without the mixed flag still refuses by name
    # (the F1-B behavior is unchanged with the flag off).
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            DT_Q4_K,
            1024,
            6656,
            6656,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # A V type with no implemented path (Q5_K, id 13)
    # refuses by name even with the mixed flag on.
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            13,
            1024,
            6656,
            6656,
            True,
        )
        names.append("none")
    except e:
        names.append(String(e))
    # Q4_K V rows off the 4-row tile refuse by name.
    try:
        gpu_layer_check_fuse_qkv(
            "attn_q",
            DT_Q4_K,
            4096,
            6656,
            "attn_k",
            DT_Q4_K,
            1024,
            6656,
            "attn_v",
            DT_Q4_K,
            1026,
            6656,
            6656,
            True,
        )
        names.append("none")
    except e:
        names.append(String(e))
    for i in range(3):
        assert_true(
            names[i].find("gpu_layer_fuse_qkv_unsupported") != -1,
            "mixed-v refusal misnamed at " + String(i),
        )


def test_check_norm() raises:
    gpu_layer_check_norm(6656, 6656, 6656)
    gpu_layer_check_norm(4096, 128, 128)
    var refused = False
    try:
        gpu_layer_check_norm(4096, 6656, 128)
    except e:
        refused = String(e).find("gpu_layer_bad_shape") != -1
    assert_true(refused, "norm weight width must refuse by name")
    refused = False
    try:
        gpu_layer_check_norm(4100, 128, 128)
    except e:
        refused = String(e).find("gpu_layer_bad_shape") != -1
    assert_true(refused, "non-whole rows must refuse by name")


def test_rope_launch_shape_exact_coverage() raises:
    # Glimmer Q row: 32 heads x 64 pairs = 2048 -> (8, 256).
    var q = rope_launch_shape(2048)
    assert_equal(q[0] * q[1], 2048, "Q rope launch must cover exactly")
    assert_equal(q[1], 256, "Q rope block")
    # Glimmer K row: 2 heads x 64 pairs = 128 -> rounds up
    # to one whole block of 256; the kernel bounds-guards
    # the threads past total_pairs (cycle-3 fix G302).
    var k = rope_launch_shape(128)
    assert_equal(k[0], 1, "K rope grid")
    assert_equal(k[1], 256, "K rope block rounds up to whole blocks")
    # A pair count not divisible by 64 rounds up instead of
    # refusing: 100 pairs -> (1, 256); 1031 -> (5, 256).
    var odd = rope_launch_shape(100)
    assert_equal(odd[0], 1, "100 pairs: one block")
    assert_equal(odd[1], 256, "100 pairs: block 256")
    var big = rope_launch_shape(1031)
    assert_equal(big[0], 5, "1031 pairs: ceiling grid")
    assert_equal(big[1], 256, "1031 pairs: block 256")
    var refused = False
    try:
        _ = rope_launch_shape(0)
    except e:
        refused = String(e).find("gpu_layer_bad_shape") != -1
    assert_true(refused, "zero pairs must refuse by name")


def test_attn_gate_cpu_matches_model_sigmoid() raises:
    var a = List[Float32]()
    var g = List[Float32]()
    for v in [
        Float32(-30.0),
        Float32(-1.5),
        Float32(0.0),
        Float32(0.75),
        Float32(25.0),
    ]:
        a.append(Float32(2.0))
        g.append(v)
    var got = attn_gate_cpu(a, g)
    for i in range(len(g)):
        var gv = g[i]
        var sig: Float32
        if gv >= Float32(0.0):
            sig = Float32(1.0) / (Float32(1.0) + exp(-gv))
        else:
            var e = exp(gv)
            sig = e / (Float32(1.0) + e)
        var expect = Float32(2.0) * sig
        var d = got[i] - expect
        if d < 0:
            d = -d
        assert_true(d <= Float32(1.0e-6), "gate assembly element off")
    var refused = False
    try:
        _ = attn_gate_cpu(a, List[Float32]())
    except e:
        refused = String(e).find("gpu_layer_bad_shape") != -1
    assert_true(refused, "gate length mismatch must refuse by name")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
