# bench_prefix_row_move.mojo - cycle-2 fix G245 timing pair.
# NOT a TestSuite file: run explicitly, once per variant:
#   MOJO_ENGINE_PREFIX_ROW_MOVE=seam mojo run -I src tests/bench_prefix_row_move.mojo
#   MOJO_ENGINE_PREFIX_ROW_MOVE=bulk mojo run -I src tests/bench_prefix_row_move.mojo
#
# Shape: a 512-token prefix over 52 global layers (row 8),
# block_tokens 16: store from a filled cache, then
# materialize into a fresh one; the best PAIR over 5
# reps is printed (that rep's own store and materialize
# ns, cycle-3 fix G214). The variant
# in force is resolved by each pool at construction from
# the env, exactly as in production.

from std.os import getenv
from std.time import perf_counter_ns

from kv.cache import KvCache, LayerKind
from kv.prefix import PrefixPool


def main() raises:
    var layers = 52
    var positions = 512
    var pattern = List[LayerKind]()
    for _ in range(layers):
        pattern.append(LayerKind.make_global())
    var source = KvCache.new(pattern.copy(), 2, 4)
    var row = List[Float32]()
    for i in range(8):
        row.append(Float32(i) * Float32(0.25) + Float32(1))
    for pos in range(positions):
        for layer in range(layers):
            source.append(layer, row, row.copy(), pos)
    var tokens = List[Int]()
    for i in range(positions):
        tokens.append(1000 + i)
    var salt = String("bench")

    # Cycle-3 fix G214: construction is hoisted out of
    # the timed region (the fresh cache is built beside
    # the pool, before t0), and the printed pair is ONE
    # rep's store+materialize: best_pair is tracked per
    # rep and the store/materialize values printed are
    # the best-pair rep's own, never the sum of two
    # different reps' bests.
    var best_pair = 0
    var best_store = 0
    var best_mat = 0
    for _ in range(5):
        var pool = PrefixPool.new(layers, 8, 16, 64)
        var fresh = KvCache.new(pattern.copy(), 2, 4)
        var t0 = perf_counter_ns()
        _ = pool.store(source, tokens, salt)
        var t1 = perf_counter_ns()
        _ = pool.materialize(fresh, tokens, salt)
        var t2 = perf_counter_ns()
        var ds = Int(t1 - t0)
        var dm = Int(t2 - t1)
        if best_pair == 0 or ds + dm < best_pair:
            best_pair = ds + dm
            best_store = ds
            best_mat = dm
    print(
        "PREFIX_ROW_MOVE_BENCH variant="
        + getenv("MOJO_ENGINE_PREFIX_ROW_MOVE")
        + " store_ns="
        + String(best_store)
        + " materialize_ns="
        + String(best_mat)
        + " pair_ns="
        + String(best_pair)
    )
