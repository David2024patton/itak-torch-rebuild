# server_proof_kv_checkpoint_foreign.mojo - cycle-2 fix G164
# server proof for the checkpoint geometry guard in the
# four device KV stores. NOT a TestSuite file: run
# explicitly on a GPU host with
#   mojo run -I src tests/server_proof_kv_checkpoint_foreign.mojo
#
# What it proves:
# (a) two stores of different row_len, both with a live
#     checkpoint: rewind_to and release_checkpoint with
#     the crossed handles refuse
#     gpu_kv_checkpoint_layer_drift (f32 and fp8 routes;
#     the fp8 guard also compares scales_per_row);
# (b) both stores are left untouched by the crossed
#     calls: checkpoint_active still set, next_position
#     unchanged;
# (c) a checkpoint whose plan guards a layer the other
#     store does not have refuses the same way;
# (d) the same-store rewind and release still work.
#
# Exits nonzero on any miss.

from std.sys import exit

from gpu.context import GpuRuntime
from gpu.device_kv import DeviceKvCache
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from kv.cache import LayerKind

comptime GPU_BUDGET_CAP = 24696061952


def _pattern(layers: Int) raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    for _ in range(layers):
        pattern.append(LayerKind.make_windowed(4))
    return pattern^


def _row(v: Float32, n: Int) -> List[Float32]:
    var out = List[Float32]()
    for _ in range(n):
        out.append(v)
    return out^


def _expect_drift(name: String, err: String) -> Bool:
    if err.find("gpu_kv_checkpoint_layer_drift") == -1:
        print("FOREIGN PROOF MISS", name, "wrong refusal:", err)
        return False
    print("FOREIGN PROOF OK", name, "refused by name")
    return True


def main() raises:
    var ok = True
    var rt = GpuRuntime.create(GPU_BUDGET_CAP)

    # f32 route: row 8 vs row 16.
    var a = DeviceKvCache.build(rt, _pattern(1), 2, 4, 64)
    var b = DeviceKvCache.build(rt, _pattern(1), 2, 8, 64)
    for pos in range(4):
        var ra = _row(Float32(pos + 1), 8)
        a.append(rt, 0, ra, ra.copy(), pos)
        var rb = _row(Float32(pos + 1), 16)
        b.append(rt, 0, rb, rb.copy(), pos)
    var cp_a = a.checkpoint(rt, 2)
    var cp_b = b.checkpoint(rt, 2)
    var err = String("")
    try:
        a.rewind_to(rt, cp_b, 5)
    except e:
        err = String(e)
    ok = _expect_drift("f32 crossed rewind", err) and ok
    err = String("")
    try:
        a.release_checkpoint(cp_b)
    except e:
        err = String(e)
    ok = _expect_drift("f32 crossed release", err) and ok
    if not a.checkpoint_active or a.next_position(0) != 4:
        print("FOREIGN PROOF MISS f32 store a state changed")
        ok = False
    if not b.checkpoint_active or b.next_position(0) != 4:
        print("FOREIGN PROOF MISS f32 store b state changed")
        ok = False
    # Same-store operations still work.
    a.rewind_to(rt, cp_a, 5)
    a.release_checkpoint(cp_a)
    b.release_checkpoint(cp_b)

    # Layer-count crossing at equal row_len: c has 2
    # layers, d has 1; c's plan guards layer 1.
    var c = DeviceKvCache.build(rt, _pattern(2), 2, 4, 64)
    var d = DeviceKvCache.build(rt, _pattern(1), 2, 4, 64)
    for pos in range(4):
        var r = _row(Float32(pos + 1), 8)
        c.append(rt, 0, r, r.copy(), pos)
        c.append(rt, 1, r, r.copy(), pos)
        d.append(rt, 0, r, r.copy(), pos)
    var cp_c = c.checkpoint(rt, 2)
    var cp_d = d.checkpoint(rt, 2)
    err = String("")
    try:
        d.rewind_to(rt, cp_c, 5)
    except e:
        err = String(e)
    ok = _expect_drift("f32 layer-count crossed rewind", err) and ok
    if not d.checkpoint_active or d.next_position(0) != 4:
        print("FOREIGN PROOF MISS f32 store d state changed")
        ok = False
    if not c.checkpoint_active or c.next_position(0) != 4 or c.next_position(1) != 4:
        print("FOREIGN PROOF MISS f32 store c state changed")
        ok = False
    c.release_checkpoint(cp_c)
    d.release_checkpoint(cp_d)

    # fp8 route: row 8 vs row 16 (scales differ too).
    var a8 = DeviceKvCacheFp8.build(rt, _pattern(1), 2, 4, 64)
    var b8 = DeviceKvCacheFp8.build(rt, _pattern(1), 2, 8, 64)
    for pos in range(4):
        var ra = _row(Float32(pos + 1), 8)
        a8.append(rt, 0, ra, ra.copy(), pos)
        var rb = _row(Float32(pos + 1), 16)
        b8.append(rt, 0, rb, rb.copy(), pos)
    var cp_a8 = a8.checkpoint(rt, 2)
    var cp_b8 = b8.checkpoint(rt, 2)
    err = String("")
    try:
        a8.rewind_to(rt, cp_b8, 5)
    except e:
        err = String(e)
    ok = _expect_drift("fp8 crossed rewind", err) and ok
    err = String("")
    try:
        a8.release_checkpoint(cp_b8)
    except e:
        err = String(e)
    ok = _expect_drift("fp8 crossed release", err) and ok
    if not a8.checkpoint_active or a8.next_position(0) != 4:
        print("FOREIGN PROOF MISS fp8 store state changed")
        ok = False
    if not b8.checkpoint_active or b8.next_position(0) != 4:
        print("FOREIGN PROOF MISS fp8 store b state changed")
        ok = False
    a8.release_checkpoint(cp_a8)
    b8.release_checkpoint(cp_b8)

    if not ok:
        exit(1)
    print("FOREIGN PROOF PASS")
