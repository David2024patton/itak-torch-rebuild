# server_proof_kv_checkpoint_route.mojo - cycle-2 fix G053
# server proof for the DeviceKvCheckpointRoute constructor
# validation. NOT a TestSuite file: run explicitly on a GPU
# host with
#   mojo run -I src tests/server_proof_kv_checkpoint_route.mojo
#
# What it proves:
# (a) each from_* constructor wraps its own route's
#     checkpoint successfully;
# (b) the raw constructor with is_bf16=True but only the
#     f32 slot filled refuses gpu_kv_checkpoint_route_mismatch;
# (c) two flags True refuses gpu_kv_checkpoint_route_mismatch;
# (d) all flags False with only the bf16 slot filled (the
#     docstring's f32-route shape, but the wrong slot)
#     refuses gpu_kv_checkpoint_route_mismatch.
#
# Exits nonzero on any miss.

from std.sys import exit

from gpu.context import GpuRuntime
from gpu.device_kv import DeviceKvCache, DeviceKvCheckpoint
from gpu.device_kv_bf16 import DeviceKvCacheBf16, DeviceKvCheckpointBf16
from gpu.device_kv_f16 import DeviceKvCacheF16, DeviceKvCheckpointF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8, DeviceKvCheckpointFp8
from gpu.kv_checkpoint_route import DeviceKvCheckpointRoute
from kv.cache import LayerKind

comptime GPU_BUDGET_CAP = 24696061952


def _pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_windowed(4))
    pattern.append(LayerKind.make_global())
    return pattern^


def _expect_mismatch(name: String, var err: String) -> Bool:
    if err.find("gpu_kv_checkpoint_route_mismatch") == -1:
        print("ROUTE PROOF MISS", name, "wrong refusal:", err)
        return False
    print("ROUTE PROOF OK", name, "refused by name")
    return True


def main() raises:
    var rt = GpuRuntime.create(GPU_BUDGET_CAP)
    var pattern = _pattern()
    var ok = True

    # (a) the four from_* routes construct.
    var store32 = DeviceKvCache.build(rt, pattern.copy(), 2, 4, 64)
    var cp32 = store32.checkpoint(rt, 1)
    var route32 = DeviceKvCheckpointRoute.from_f32(cp32^)
    if route32.is_bf16 or route32.is_f16 or route32.is_fp8:
        print("ROUTE PROOF MISS from_f32 flags set")
        ok = False
    print("ROUTE PROOF OK from_f32 is_bf16 =", route32.is_bf16)
    var storeb = DeviceKvCacheBf16.build(rt, pattern.copy(), 2, 4, 64)
    var cpb = storeb.checkpoint(rt, 1)
    var routeb = DeviceKvCheckpointRoute.from_bf16(cpb^)
    if not routeb.is_bf16 or routeb.is_f16 or routeb.is_fp8:
        print("ROUTE PROOF MISS from_bf16 flags wrong")
        ok = False
    print("ROUTE PROOF OK from_bf16 is_bf16 =", routeb.is_bf16)
    var storef = DeviceKvCacheF16.build(rt, pattern.copy(), 2, 4, 64)
    var cpf = storef.checkpoint(rt, 1)
    var routef = DeviceKvCheckpointRoute.from_f16(cpf^)
    if routef.is_bf16 or not routef.is_f16 or routef.is_fp8:
        print("ROUTE PROOF MISS from_f16 flags wrong")
        ok = False
    print("ROUTE PROOF OK from_f16 is_f16 =", routef.is_f16)
    var storep = DeviceKvCacheFp8.build(rt, pattern.copy(), 2, 4, 64)
    var cpp = storep.checkpoint(rt, 1)
    var routep = DeviceKvCheckpointRoute.from_fp8(cpp^)
    if routep.is_bf16 or routep.is_f16 or not routep.is_fp8:
        print("ROUTE PROOF MISS from_fp8 flags wrong")
        ok = False
    print("ROUTE PROOF OK from_fp8 is_fp8 =", routep.is_fp8)

    # (b) is_bf16=True with only the f32 slot filled.
    var store_b = DeviceKvCache.build(rt, pattern.copy(), 2, 4, 64)
    var cp_b = store_b.checkpoint(rt, 1)
    var err_b = String("")
    try:
        var bad = DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](cp_b^),
            Optional[DeviceKvCheckpointBf16](None),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](None),
            True,
            False,
            False,
        )
        err_b = "constructed without refusing"
    except e:
        err_b = String(e)
    ok = _expect_mismatch("flag-bf16-with-f32-slot", err_b^) and ok

    # (c) two flags True.
    var store_c = DeviceKvCacheBf16.build(rt, pattern.copy(), 2, 4, 64)
    var cp_c = store_c.checkpoint(rt, 1)
    var err_c = String("")
    try:
        var bad = DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](cp_c^),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](None),
            True,
            True,
            False,
        )
        err_c = "constructed without refusing"
    except e:
        err_c = String(e)
    ok = _expect_mismatch("two-flags-true", err_c^) and ok

    # (d) all flags False with only the bf16 slot filled.
    var store_d = DeviceKvCacheBf16.build(rt, pattern.copy(), 2, 4, 64)
    var cp_d = store_d.checkpoint(rt, 1)
    var err_d = String("")
    try:
        var bad = DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](cp_d^),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](None),
            False,
            False,
            False,
        )
        err_d = "constructed without refusing"
    except e:
        err_d = String(e)
    ok = _expect_mismatch("no-flags-with-bf16-slot", err_d^) and ok

    if not ok:
        print("ROUTE PROOF FAIL")
        exit(1)
    print("ROUTE PROOF PASS")
