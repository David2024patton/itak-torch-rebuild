# bench_kv_append_diag.mojo - cycle-2 fix G072 bench.
# NOT a TestSuite file: run explicitly with
#   mojo run -I src tests/bench_kv_append_diag.mojo
# once per MOJO_ENGINE_KV_APPEND_DIAG variant:
#   MOJO_ENGINE_KV_APPEND_DIAG=off   mojo run -I src tests/bench_kv_append_diag.mojo
#   MOJO_ENGINE_KV_APPEND_DIAG=every mojo run -I src tests/bench_kv_append_diag.mojo
# (MOJO_ENGINE_DEBUG unset for both, the prescribed bench
# condition: the every arm pays the string build, the off
# arm must not.)
#
# Shape: a prefill-1022 burst on the f32 cache: 8 global
# layers, 1022 positions each, best of 5 reps, printed as
# appends/sec.

from std.os import getenv
from std.time import perf_counter_ns

from kv.cache import KvCache, LayerKind


def main() raises:
    var pattern = List[LayerKind]()
    for _ in range(8):
        pattern.append(LayerKind.make_global())
    var row = List[Float32]()
    for i in range(8):
        row.append(Float32(i) * Float32(0.25))
    var best_ns = 0
    var reps = 5
    for rep in range(reps):
        var cache = KvCache.new(pattern.copy(), 2, 4)
        var t0 = perf_counter_ns()
        for pos in range(1022):
            for layer in range(8):
                cache.append(layer, row, row.copy(), pos)
        var dt = Int(perf_counter_ns() - t0)
        if best_ns == 0 or dt < best_ns:
            best_ns = dt
    var appends = 1022 * 8
    var per_sec = Float64(appends) * Float64(1000000000) / Float64(best_ns)
    print(
        "KV_APPEND_DIAG_BENCH mode="
        + getenv("MOJO_ENGINE_KV_APPEND_DIAG")
        + " appends="
        + String(appends)
        + " best_ns="
        + String(best_ns)
        + " appends_per_sec="
        + String(per_sec)
    )
