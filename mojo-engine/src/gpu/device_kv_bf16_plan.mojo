# device_kv_bf16_plan.mojo - The pure host-side helpers of the BF16 device KV
# store (split from device_kv_bf16.mojo, cycle-2 fix G061: one feature per
# module, no behavior change). device_kv_bf16.mojo re-exports every name so
# existing imports keep working.

from config.paths import cache_bytes_per_element
from kv.cache import checked_mul
from telemetry import emit_span_oneshot


# ---------------------------------------------------------------------------
# Pure helpers (VM-testable, no device)
# ---------------------------------------------------------------------------


def device_kv_bf16_bytes_per_position(row_len: Int) raises -> Int:
    """One position's cost in one layer under cache_bf16
    (row elements x the paths definition at bf16 x 2 for
    K and V): 1,024 B at Glimmer's row of 256. Cycle-1
    fix L95: checked arithmetic."""
    _ = emit_span_oneshot("kv plan bf16")
    return checked_mul(
        checked_mul(
            row_len,
            cache_bytes_per_element("bf16"),
            "bf16 row byte length",
        ),
        2,
        "bf16 position byte length (keys and values)",
    )


