# device_kv_fp8_plan.mojo - The pure host-side helpers of the FP8 device KV
# store (split from device_kv_fp8.mojo, cycle-2 fix G061: one feature per
# module, no behavior change). device_kv_fp8.mojo re-exports every name so
# existing imports keep working.

from kv.cache_fp8 import device_fp8_bytes_per_position
from telemetry import emit_span_oneshot


# ---------------------------------------------------------------------------
# Pure helpers (VM-testable, no device)
# ---------------------------------------------------------------------------


def device_kv_fp8_bytes_per_position(
    row_len: Int, num_kv_heads: Int
) raises -> Int:
    """One position's cost in one layer under cache_fp8
    (element bytes plus scale bytes): 528 B at
    Glimmer's row of 256 with 2 KV heads. The kv
    module's accounting, re-exported at the device
    seam. Cycle-1 fix L95: raises with the kv figure."""
    _ = emit_span_oneshot("kv plan fp8")
    return device_fp8_bytes_per_position(row_len, num_kv_heads)


