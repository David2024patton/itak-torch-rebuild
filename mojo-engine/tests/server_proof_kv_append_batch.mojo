# server_proof_kv_append_batch.mojo - server-card proof
# driver for Beat-It Wave 7's batched KV append.
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_kv_append_batch.mojo
#
# What it proves (all numbers printed, exits nonzero on
# any miss): _kv_append_batch_device with the batched
# route on lands the batch's K/V rows BIT-IDENTICALLY
# to the per-row route, at three depths:
#
#   leg A: a global layer, batch 64 from position 0 -
#          the plan is one consecutive run, so the rows
#          move in one launch per K/V. The full K and V
#          buffers of the two routes' caches must be
#          element-for-element equal, the landed rows
#          must equal the source rows exactly, and the
#          cache state (stored count, next position)
#          must agree.
#   leg B: a windowed layer (window 16) pre-filled to
#          position 14, then a batch of 4 crossing the
#          ring wrap - the plan is NOT one run, so the
#          batched route takes its per-row fallback
#          from the same plan. Buffers and the ring's
#          slot map must equal the per-row route's.
#   leg C: a windowed layer, batch 8 inside the ring -
#          one consecutive run on a windowed layer,
#          carried by the rows launch. Buffers equal.
#
# Bit-identity is the wave's correctness claim: the
# batched route changes only the launch shape - the
# plan is the cache's own slot validation and commit
# in append order, and the copies are exact - so any
# divergence is a bug, not rounding. On a GPU-less
# host GpuRuntime creation fails loudly; that is a
# host fact, not a pass.

from std.sys import exit

from gpu.context import GpuRuntime, download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from kv.cache import LayerKind
from model.gpu_layer_batch.resident import (
    _kv_append_batch_device,
    _kv_append_one_device,
)


def _det(i: Int) -> Float32:
    return Float32(((i * 41 + 7) % 29) - 14) / Float32(4.0)


def _batch_values(rows: Int, row: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=rows * row)
    x.resize(rows * row, Float32(0.0))
    for i in range(rows * row):
        x[i] = _det(i + seed * 7919)
    return x^


def _buffers_equal(
    mut rt: GpuRuntime,
    mut a: DeviceKvCache,
    mut b: DeviceKvCache,
    layer: Int,
    elems: Int,
) raises -> Bool:
    var ak = download_f32(rt, a.key_buffer(layer), elems)
    var bk = download_f32(rt, b.key_buffer(layer), elems)
    var av = download_f32(rt, a.value_buffer(layer), elems)
    var bv = download_f32(rt, b.value_buffer(layer), elems)
    for i in range(elems):
        if ak[i] != bk[i] or av[i] != bv[i]:
            return False
    return True


def _leg_a(mut rt: GpuRuntime) raises -> Bool:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    var row = 16
    var batch = 64
    var capacity = 128
    var k_src = _batch_values(batch, row, 1)
    var v_src = _batch_values(batch, row, 2)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var per_row = DeviceKvCache.build(rt, pattern, 2, 8, capacity)
    var batched = DeviceKvCache.build(rt, pattern, 2, 8, capacity)
    _kv_append_batch_device(rt, per_row, 0, k_buf, v_buf, batch, 0, False)
    _kv_append_batch_device(rt, batched, 0, k_buf, v_buf, batch, 0, True)
    var exact = _buffers_equal(rt, per_row, batched, 0, capacity * row)
    # The landed rows themselves, against the source:
    # slot s of a global layer holds source row s.
    var landed = download_f32(rt, batched.key_buffer(0), batch * row)
    for i in range(batch * row):
        if landed[i] != k_src[i]:
            exact = False
    if per_row.stored_len(0) != batched.stored_len(0):
        exact = False
    if per_row.next_position(0) != batched.next_position(0):
        exact = False
    print(
        "KV_APPEND_BATCH_PROOF leg_a global consecutive exact=",
        String(1 if exact else 0),
    )
    return exact


def _leg_b(mut rt: GpuRuntime) raises -> Bool:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(16))
    var row = 16
    var pre = 14
    var batch = 4
    var total = pre + batch
    var k_src = _batch_values(total, row, 3)
    var v_src = _batch_values(total, row, 4)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var per_row = DeviceKvCache.build(rt, pattern, 2, 8, 64)
    var batched = DeviceKvCache.build(rt, pattern, 2, 8, 64)
    for p in range(pre):
        _kv_append_one_device(rt, per_row, 0, k_buf, v_buf, p, p)
        _kv_append_one_device(rt, batched, 0, k_buf, v_buf, p, p)
    _kv_append_batch_device(rt, per_row, 0, k_buf, v_buf, batch, pre, False)
    _kv_append_batch_device(rt, batched, 0, k_buf, v_buf, batch, pre, True)
    var exact = _buffers_equal(rt, per_row, batched, 0, 16 * row)
    var a_map = per_row.layers[0].slot_position.copy()
    var b_map = batched.layers[0].slot_position.copy()
    if len(a_map) != len(b_map):
        exact = False
    else:
        for i in range(len(a_map)):
            if a_map[i] != b_map[i]:
                exact = False
    if per_row.stored_len(0) != batched.stored_len(0):
        exact = False
    if per_row.next_position(0) != batched.next_position(0):
        exact = False
    print(
        "KV_APPEND_BATCH_PROOF leg_b windowed wrap fallback exact=",
        String(1 if exact else 0),
    )
    return exact


def _leg_c(mut rt: GpuRuntime) raises -> Bool:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(16))
    var row = 16
    var batch = 8
    var k_src = _batch_values(batch, row, 5)
    var v_src = _batch_values(batch, row, 6)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var per_row = DeviceKvCache.build(rt, pattern, 2, 8, 64)
    var batched = DeviceKvCache.build(rt, pattern, 2, 8, 64)
    _kv_append_batch_device(rt, per_row, 0, k_buf, v_buf, batch, 0, False)
    _kv_append_batch_device(rt, batched, 0, k_buf, v_buf, batch, 0, True)
    var exact = _buffers_equal(rt, per_row, batched, 0, 16 * row)
    print(
        "KV_APPEND_BATCH_PROOF leg_c windowed consecutive exact=",
        String(1 if exact else 0),
    )
    return exact


def main() raises:
    var rt = GpuRuntime.create(1 << 30)
    var ok = True
    if not _leg_a(rt):
        ok = False
    if not _leg_b(rt):
        ok = False
    if not _leg_c(rt):
        ok = False
    if not ok:
        print("KV_APPEND_BATCH_PROOF FAIL")
        exit(1)
    print("KV_APPEND_BATCH_PROOF PASS")
