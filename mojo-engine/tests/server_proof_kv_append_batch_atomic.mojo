# server_proof_kv_append_batch_atomic.mojo - cycle-2 fix
# G025 server proof: append_batch_device on the BF16, F16
# and FP8 device stores is plan-then-scatter-then-commit.
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_kv_append_batch_atomic.mojo
#
# Per store, on one global layer of capacity 8:
# (a) a legal batch of 6 lands from position 0;
# (b) a batch of 4 at position 6 (rows 6,7 fit, rows 8,9
#     pass capacity) refuses gpu_kv_capacity_exceeded AND
#     stored_len / next_position are unchanged AND
#     read_key_row for position 6 still refuses
#     gpu_kv_position_not_written (no phantom rows);
# (c) a legal batch of 2 at position 6 then lands and its
#     rows read back exactly as the widening of the source
#     rows the per-row route would have written (compared
#     against a second store filled per-row).
#
# Exits nonzero on any miss.

from std.sys import exit

from gpu.context import GpuRuntime, upload_f32
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from kv.cache import LayerKind

comptime GPU_BUDGET_CAP = 24696061952


def _det(i: Int) -> Float32:
    return Float32(((i * 41 + 7) % 29) - 14) / Float32(4.0)


def _batch_values(rows: Int, row: Int, seed: Int) -> List[Float32]:
    var x = List[Float32](capacity=rows * row)
    x.resize(rows * row, Float32(0.0))
    for i in range(rows * row):
        x[i] = _det(i + seed * 7919)
    return x^


def _pattern() -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    return pattern^


def _check_bf16(mut rt: GpuRuntime) raises -> Bool:
    var row = 16
    var k_src = _batch_values(8, row, 1)
    var v_src = _batch_values(8, row, 2)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var store = DeviceKvCacheBf16.build(rt, _pattern(), 2, 8, 8)
    store.append_batch_device(rt, 0, k_buf, v_buf, 6, 0)
    if store.stored_len(0) != 6 or store.next_position(0) != 6:
        print("APPEND_ATOMIC bf16 prefill state wrong")
        return False
    var err = String("")
    try:
        store.append_batch_device(rt, 0, k_buf, v_buf, 4, 6)
        err = "no refusal"
    except e:
        err = String(e)
    if err.find("gpu_kv_capacity_exceeded") == -1:
        print("APPEND_ATOMIC bf16 wrong refusal:", err)
        return False
    if store.stored_len(0) != 6 or store.next_position(0) != 6:
        print("APPEND_ATOMIC bf16 state moved after refusal")
        return False
    var err2 = String("")
    try:
        var r = store.read_key_row(rt, 0, 6)
        err2 = "read back " + String(len(r)) + " elements"
    except e:
        err2 = String(e)
    if err2.find("gpu_kv_position_not_written") == -1:
        print("APPEND_ATOMIC bf16 phantom row readable:", err2)
        return False
    # (c) legal batch of 2 lands; rows match the per-row store.
    var per_row = DeviceKvCacheBf16.build(rt, _pattern(), 2, 8, 8)
    for p in range(8):
        var kr = List[Float32](capacity=row)
        var vr = List[Float32](capacity=row)
        for i in range(row):
            kr.append(k_src[p * row + i])
            vr.append(v_src[p * row + i])
        per_row.append(rt, 0, kr, vr, p)
    store.append_batch_device(rt, 0, k_buf, v_buf, 2, 6)
    for p in range(8):
        var got = store.read_key_row(rt, 0, p)
        var want = per_row.read_key_row(rt, 0, p)
        for i in range(row):
            if got[i] != want[i]:
                print("APPEND_ATOMIC bf16 row mismatch at", p, i)
                return False
    print("APPEND_ATOMIC bf16 OK")
    return True


def _check_f16(mut rt: GpuRuntime) raises -> Bool:
    var row = 16
    var k_src = _batch_values(8, row, 1)
    var v_src = _batch_values(8, row, 2)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var store = DeviceKvCacheF16.build(rt, _pattern(), 2, 8, 8)
    store.append_batch_device(rt, 0, k_buf, v_buf, 6, 0)
    var err = String("")
    try:
        store.append_batch_device(rt, 0, k_buf, v_buf, 4, 6)
        err = "no refusal"
    except e:
        err = String(e)
    if err.find("gpu_kv_capacity_exceeded") == -1:
        print("APPEND_ATOMIC f16 wrong refusal:", err)
        return False
    if store.stored_len(0) != 6 or store.next_position(0) != 6:
        print("APPEND_ATOMIC f16 state moved after refusal")
        return False
    var err2 = String("")
    try:
        var r = store.read_key_row(rt, 0, 6)
        err2 = "read back " + String(len(r)) + " elements"
    except e:
        err2 = String(e)
    if err2.find("gpu_kv_position_not_written") == -1:
        print("APPEND_ATOMIC f16 phantom row readable:", err2)
        return False
    var per_row = DeviceKvCacheF16.build(rt, _pattern(), 2, 8, 8)
    for p in range(8):
        var kr = List[Float32](capacity=row)
        var vr = List[Float32](capacity=row)
        for i in range(row):
            kr.append(k_src[p * row + i])
            vr.append(v_src[p * row + i])
        per_row.append(rt, 0, kr, vr, p)
    store.append_batch_device(rt, 0, k_buf, v_buf, 2, 6)
    for p in range(8):
        var got = store.read_key_row(rt, 0, p)
        var want = per_row.read_key_row(rt, 0, p)
        for i in range(row):
            if got[i] != want[i]:
                print("APPEND_ATOMIC f16 row mismatch at", p, i)
                return False
    print("APPEND_ATOMIC f16 OK")
    return True


def _check_fp8(mut rt: GpuRuntime) raises -> Bool:
    var row = 16
    var k_src = _batch_values(8, row, 1)
    var v_src = _batch_values(8, row, 2)
    var k_buf = upload_f32(rt, k_src)
    var v_buf = upload_f32(rt, v_src)
    var store = DeviceKvCacheFp8.build(rt, _pattern(), 2, 8, 8)
    store.append_batch_device(rt, 0, k_buf, v_buf, 6, 0)
    var err = String("")
    try:
        store.append_batch_device(rt, 0, k_buf, v_buf, 4, 6)
        err = "no refusal"
    except e:
        err = String(e)
    if err.find("gpu_kv_capacity_exceeded") == -1:
        print("APPEND_ATOMIC fp8 wrong refusal:", err)
        return False
    if store.stored_len(0) != 6 or store.next_position(0) != 6:
        print("APPEND_ATOMIC fp8 state moved after refusal")
        return False
    var err2 = String("")
    try:
        var r = store.read_key_row(rt, 0, 6)
        err2 = "read back " + String(len(r)) + " elements"
    except e:
        err2 = String(e)
    if err2.find("gpu_kv_position_not_written") == -1:
        print("APPEND_ATOMIC fp8 phantom row readable:", err2)
        return False
    var per_row = DeviceKvCacheFp8.build(rt, _pattern(), 2, 8, 8)
    for p in range(8):
        var kr = List[Float32](capacity=row)
        var vr = List[Float32](capacity=row)
        for i in range(row):
            kr.append(k_src[p * row + i])
            vr.append(v_src[p * row + i])
        per_row.append(rt, 0, kr, vr, p)
    store.append_batch_device(rt, 0, k_buf, v_buf, 2, 6)
    for p in range(8):
        var got = store.read_key_row(rt, 0, p)
        var want = per_row.read_key_row(rt, 0, p)
        for i in range(row):
            if got[i] != want[i]:
                print("APPEND_ATOMIC fp8 row mismatch at", p, i)
                return False
    print("APPEND_ATOMIC fp8 OK")
    return True


def main() raises:
    var rt = GpuRuntime.create(GPU_BUDGET_CAP)
    var ok = True
    ok = _check_bf16(rt) and ok
    ok = _check_f16(rt) and ok
    ok = _check_fp8(rt) and ok
    if not ok:
        print("APPEND_ATOMIC FAIL")
        exit(1)
    print("APPEND_ATOMIC PASS")
