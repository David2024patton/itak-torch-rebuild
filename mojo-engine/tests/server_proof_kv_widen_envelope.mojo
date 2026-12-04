# server_proof_kv_widen_envelope.mojo - cycle-2 fix G190
# server proof for the scratch-envelope check ported to
# the f16 and fp8 widening pairs. NOT a TestSuite file:
# run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_kv_widen_envelope.mojo
#
# The bf16 route refuses a widening-pair growth whose
# combined bytes pass GPU_SCRATCH_ENVELOPE_BYTES since
# cycle-1 fix L83; G190 ports the same check to the f16
# and fp8 routes. _widen_pair is called directly with a
# need whose f32 pair alone (need * 4 B * 2 buffers)
# passes the envelope: the refusal must land BEFORE any
# allocation, so a small store suffices.
#
# Exits nonzero on any miss.

from std.sys import exit

from gpu.context import GpuRuntime
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from kv.cache import LayerKind

comptime GPU_BUDGET_CAP = 24696061952
# 70M elements * 4 B * 2 buffers = 560,000,000 B, past
# the 536,870,912 B scratch envelope.
comptime OVER_ENVELOPE_NEED = 70000000


def _pattern() raises -> List[LayerKind]:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    return pattern^


def main() raises:
    var ok = True
    var rt = GpuRuntime.create(GPU_BUDGET_CAP)

    var f16_store = DeviceKvCacheF16.build(rt, _pattern(), 2, 4, 64)
    var refused = String("")
    try:
        _ = f16_store._widen_pair(rt, OVER_ENVELOPE_NEED)
    except e:
        refused = String(e)
    if refused.find("gpu_budget_exceeded") == -1 or refused.find("cache_f16") == -1:
        print("WIDEN ENVELOPE MISS f16 wrong refusal:", refused)
        ok = False
    else:
        print("WIDEN ENVELOPE OK f16 refused by name")
    if f16_store.wide_capacity != 0:
        print("WIDEN ENVELOPE MISS f16 pair grew despite refusal")
        ok = False

    var fp8_store = DeviceKvCacheFp8.build(rt, _pattern(), 2, 4, 64)
    refused = String("")
    try:
        _ = fp8_store._widen_pair(rt, OVER_ENVELOPE_NEED)
    except e:
        refused = String(e)
    if refused.find("gpu_budget_exceeded") == -1 or refused.find("cache_fp8") == -1:
        print("WIDEN ENVELOPE MISS fp8 wrong refusal:", refused)
        ok = False
    else:
        print("WIDEN ENVELOPE OK fp8 refused by name")
    if fp8_store.wide_capacity != 0:
        print("WIDEN ENVELOPE MISS fp8 pair grew despite refusal")
        ok = False

    if not ok:
        exit(1)
    print("WIDEN ENVELOPE PROOF PASS")
