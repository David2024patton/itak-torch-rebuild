# microkernels/steps.mojo - the step-family hammers:
# attention, KV append, sampler.
#
# Same discipline as hammers.mojo: planted inputs
# built once, warmup then timed reps, rate from the
# median rep, checksum from one untimed call. The KV
# hammer is the one exception to "inputs built once":
# appends mutate the cache, so each rep builds a
# fresh cache OUTSIDE the timed span and times only
# the appends.

from std.time import perf_counter_ns

from attention.attention import attention_cpu
from kv.cache import KvCache, LayerKind
from sampler.sampler import SamplerConfig, sampler_distribution

from microkernels.mkconfig import (
    KernelShape,
    MkConfig,
    PLANTED_SEED,
    PLANTED_TEMPERATURE,
    PLANTED_TOP_K,
    PLANTED_TOP_P,
)
from microkernels.plant import plant_kv_rows, plant_logits, plant_q_row
from microkernels.timing import median_ns, rate_from_ns, sum_f32


def hammer_attention_step(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var row_len = shape.kv_heads * shape.head_dim
    var q = plant_q_row(shape.q_heads, shape.head_dim)
    var keys = plant_kv_rows(shape.stored, row_len, 1)
    var values = plant_kv_rows(shape.stored, row_len, 2)
    var check = attention_cpu(
        q,
        keys,
        values,
        0,
        shape.stored,
        shape.q_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.stored - 1,
        Float32(0.0),
    )
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(
                attention_cpu(
                    q,
                    keys,
                    values,
                    0,
                    shape.stored,
                    shape.q_heads,
                    shape.kv_heads,
                    shape.head_dim,
                    shape.stored - 1,
                    Float32(0.0),
                )[0]
            )
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(
                attention_cpu(
                    q,
                    keys,
                    values,
                    0,
                    shape.stored,
                    shape.q_heads,
                    shape.kv_heads,
                    shape.head_dim,
                    shape.stored - 1,
                    Float32(0.0),
                )[0]
            )
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (
        rate_from_ns(Float64(1.0), shape.inner, median_ns(samples), 1.0),
        sum_f32(check),
    )


def _fresh_cache(shape: KernelShape) raises -> KvCache:
    var pattern = List[LayerKind]()
    pattern.append(LayerKind.make_global())
    return KvCache.new(pattern^, shape.kv_heads, shape.head_dim)


def hammer_kv_append(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var row_len = shape.kv_heads * shape.head_dim
    var k_row = plant_kv_rows(1, row_len, 3)
    var v_row = plant_kv_rows(1, row_len, 4)
    # Verification build (untimed): the checksum is
    # the stored count plus the last appended key
    # row's sum, read back through the cache itself.
    var cache = _fresh_cache(shape)
    for pos in range(shape.appends):
        cache.append(0, k_row, v_row, pos)
    var checksum = Float64(cache.stored_len(0)) + sum_f32(
        cache.key_row(0, shape.appends - 1)
    )
    # Warmup: one full build-and-append cycle.
    for _ in range(cfg.warmup):
        var warm = _fresh_cache(shape)
        for pos in range(shape.appends):
            warm.append(0, k_row, v_row, pos)
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var rep_cache = _fresh_cache(shape)
        var t0 = perf_counter_ns()
        for pos in range(shape.appends):
            rep_cache.append(0, k_row, v_row, pos)
        samples.append(Int(perf_counter_ns() - t0))
    return (
        rate_from_ns(Float64(shape.appends), 1, median_ns(samples), 1.0),
        checksum,
    )


def hammer_sampler_step(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var logits = plant_logits(shape.vocab)
    var sampler_cfg = SamplerConfig(
        PLANTED_TEMPERATURE,
        PLANTED_TOP_K,
        PLANTED_TOP_P,
        PLANTED_SEED,
        Float32(0.0),
    )
    var check = sampler_distribution(logits, sampler_cfg)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(sampler_distribution(logits, sampler_cfg)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(sampler_distribution(logits, sampler_cfg)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (
        rate_from_ns(Float64(1.0), shape.inner, median_ns(samples), 1.0),
        sum_f32(check),
    )
