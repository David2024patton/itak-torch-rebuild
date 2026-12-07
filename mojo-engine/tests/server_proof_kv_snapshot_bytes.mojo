# server_proof_kv_snapshot_bytes.mojo - cycle-2 fix G355
# server proof for the checkpoint snapshot_bytes one-row
# floor. NOT a TestSuite file: run explicitly on a GPU host
# with
#   mojo run -I src tests/server_proof_kv_snapshot_bytes.mojo
#
# What it proves, for each of the four device stores:
# (a) a checkpoint whose plan guards no slot (all-global
#     pattern) reports snapshot_bytes for the allocated
#     one-row floor (2 rows of codes/floats + 2 rows of
#     scales on the fp8 route), not 0;
# (b) a checkpoint with a non-empty plan reports exactly
#     the unfloored figure, unchanged.
#
# A host VM test cannot construct the checkpoint structs
# (their snapshot buffers are MAX DeviceBuffers, which
# need a DeviceContext), so the prescribed assertion runs
# here on the card instead.
#
# Exits nonzero on any miss.

from std.sys import exit

from gpu.context import GpuRuntime
from gpu.device_kv import DeviceKvCache
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from kv.cache import LayerKind

comptime GPU_BUDGET_CAP = 24696061952


def _global_pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    return pattern^


def _windowed_pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    return pattern^


def _row(v: Float32) -> List[Float32]:
    var out = List[Float32]()
    for _ in range(8):
        out.append(v)
    return out^


def _check(name: String, got: Int, want: Int) -> Bool:
    if got != want:
        print("SNAPSHOT BYTES MISS", name, "got", got, "want", want)
        return False
    print("SNAPSHOT BYTES OK", name, "=", got)
    return True


def main() raises:
    var ok = True
    var rt = GpuRuntime.create(GPU_BUDGET_CAP)

    # f32 route.
    var c32 = DeviceKvCache.build(rt, _global_pattern(), 2, 4, 64)
    var cp32 = c32.checkpoint(rt, 1)
    if cp32.plan.entries() != 0:
        print("SNAPSHOT BYTES MISS f32 plan not empty")
        ok = False
    ok = _check("f32 empty plan", cp32.snapshot_bytes(), 2 * cp32.row_len * 4) and ok
    c32.release_checkpoint(cp32)
    var w32 = DeviceKvCache.build(rt, _windowed_pattern(), 2, 4, 64)
    for pos in range(2):
        var r = _row(Float32(pos + 1))
        w32.append(rt, 0, r, r.copy(), pos)
    var wcp32 = w32.checkpoint(rt, 2)
    if wcp32.plan.entries() == 0:
        print("SNAPSHOT BYTES MISS f32 windowed plan empty")
        ok = False
    ok = _check(
        "f32 non-empty plan",
        wcp32.snapshot_bytes(),
        2 * wcp32.plan.entries() * wcp32.row_len * 4,
    ) and ok
    w32.release_checkpoint(wcp32)

    # bf16 route.
    var cb = DeviceKvCacheBf16.build(rt, _global_pattern(), 2, 4, 64)
    var cpb = cb.checkpoint(rt, 1)
    ok = _check("bf16 empty plan", cpb.snapshot_bytes(), 2 * cpb.row_len * 2) and ok
    cb.release_checkpoint(cpb)
    var wb = DeviceKvCacheBf16.build(rt, _windowed_pattern(), 2, 4, 64)
    for pos in range(2):
        var r = _row(Float32(pos + 1))
        wb.append(rt, 0, r, r.copy(), pos)
    var wcpb = wb.checkpoint(rt, 2)
    if wcpb.plan.entries() == 0:
        print("SNAPSHOT BYTES MISS bf16 windowed plan empty")
        ok = False
    ok = _check(
        "bf16 non-empty plan",
        wcpb.snapshot_bytes(),
        2 * wcpb.plan.entries() * wcpb.row_len * 2,
    ) and ok
    wb.release_checkpoint(wcpb)

    # f16 route.
    var cf = DeviceKvCacheF16.build(rt, _global_pattern(), 2, 4, 64)
    var cpf = cf.checkpoint(rt, 1)
    ok = _check("f16 empty plan", cpf.snapshot_bytes(), 2 * cpf.row_len * 2) and ok
    cf.release_checkpoint(cpf)
    var wf = DeviceKvCacheF16.build(rt, _windowed_pattern(), 2, 4, 64)
    for pos in range(2):
        var r = _row(Float32(pos + 1))
        wf.append(rt, 0, r, r.copy(), pos)
    var wcpf = wf.checkpoint(rt, 2)
    if wcpf.plan.entries() == 0:
        print("SNAPSHOT BYTES MISS f16 windowed plan empty")
        ok = False
    ok = _check(
        "f16 non-empty plan",
        wcpf.snapshot_bytes(),
        2 * wcpf.plan.entries() * wcpf.row_len * 2,
    ) and ok
    wf.release_checkpoint(wcpf)

    # fp8 route: codes at 1 B plus scales at 4 B.
    var c8 = DeviceKvCacheFp8.build(rt, _global_pattern(), 2, 4, 64)
    var cp8 = c8.checkpoint(rt, 1)
    if cp8.plan.entries() != 0:
        print("SNAPSHOT BYTES MISS fp8 plan not empty")
        ok = False
    ok = _check(
        "fp8 empty plan",
        cp8.snapshot_bytes(),
        2 * cp8.row_len * 1 + 2 * cp8.scales_per_row * 4,
    ) and ok
    c8.release_checkpoint(cp8)
    var w8 = DeviceKvCacheFp8.build(rt, _windowed_pattern(), 2, 4, 64)
    for pos in range(2):
        var r = _row(Float32(pos + 1))
        w8.append(rt, 0, r, r.copy(), pos)
    var wcp8 = w8.checkpoint(rt, 2)
    if wcp8.plan.entries() == 0:
        print("SNAPSHOT BYTES MISS fp8 windowed plan empty")
        ok = False
    ok = _check(
        "fp8 non-empty plan",
        wcp8.snapshot_bytes(),
        2 * wcp8.plan.entries() * wcp8.row_len
        + 2 * wcp8.plan.entries() * wcp8.scales_per_row * 4,
    ) and ok
    w8.release_checkpoint(wcp8)

    if not ok:
        exit(1)
    print("SNAPSHOT BYTES PROOF PASS")
