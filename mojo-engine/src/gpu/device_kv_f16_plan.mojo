# device_kv_f16_plan.mojo - The pure host-side helpers of the FP16 device KV
# store (split from device_kv_f16.mojo, cycle-2 fix G061: one feature per
# module, no behavior change). device_kv_f16.mojo re-exports every name so
# existing imports keep working.

from config.paths import cache_bytes_per_element
from kv.cache import checked_mul
from telemetry import emit_span_oneshot


# ---------------------------------------------------------------------------
# Pure helpers (VM-testable, no device)
# ---------------------------------------------------------------------------


def device_kv_f16_bytes_per_position(row_len: Int) raises -> Int:
    """One position's cost in one layer under cache_f16
    (row elements x the paths definition at f16 x 2 for
    K and V): 1,024 B at Glimmer's row of 256. Cycle-1
    fix L95: checked arithmetic."""
    _ = emit_span_oneshot("kv plan f16")
    return checked_mul(
        checked_mul(
            row_len,
            cache_bytes_per_element("f16"),
            "f16 row byte length",
        ),
        2,
        "f16 position byte length (keys and values)",
    )


def f16_saturate(x: Float32) -> Float32:
    """Clamp an f32 to the FP16 finite range
    (+-65504): the saturation half of the codec's rule
    (kv/cache_f16.mojo's f32_to_f16_bits), kept for its
    re-export through device_kv_f16.mojo. Corrected
    claim (cycle-3 critic fix G021, S2-F2): NaN passes
    through this clamp unchanged (both comparisons are
    false for NaN), and a raw hardware cast of a
    low-payload NaN can narrow to the FP16 infinity
    pattern, NOT to a NaN - which is why the device
    scatter kernels no longer cast at all and narrow
    through f32_to_f16_bits, whose NaN rule stores a
    quiet NaN. This clamp alone changes exactly the
    finite values past the FP16 range, and no others."""
    if x > Float32(65504.0):
        return Float32(65504.0)
    if x < Float32(-65504.0):
        return Float32(-65504.0)
    return x


