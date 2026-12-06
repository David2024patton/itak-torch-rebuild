# microkernels/hammers.mojo - the GEMV, GEMM and
# dequant hammers.
#
# Each hammer times ONLY its module's own CPU twin
# over planted inputs built once, outside the timed
# loop: warmup reps, then timed reps, rate from the
# median rep (timing.mojo). The checksum is one
# untimed call's output sum, computed before timing,
# so the filed line proves the math ran on the plant.
# The step-family hammers (attention, KV, sampler)
# live in steps.mojo.

from std.time import perf_counter_ns

from kernels.dequant.dequant import (
    dequant_f16_row,
    dequant_iq4_nl_row,
    dequant_q2_k_row,
    dequant_q3_k_row,
    dequant_q4_0_row,
    dequant_q8_0_row,
)
from kernels.f32_gemv.f32_gemv import f32_gemv_cpu
from kernels.gemm.gemm import f32_gemm_cpu, q4k_gemm_cpu
from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu

from microkernels.mkconfig import KernelShape, MkConfig
from microkernels.plant import (
    plant_f16_bytes,
    plant_f32_weights,
    plant_iq4nl_lcg,
    plant_q2k_lcg,
    plant_q3k_lcg,
    plant_q4_0,
    plant_q4k_weights,
    plant_q5k_lcg,
    plant_q6k_lcg,
    plant_q8_0,
    plant_x,
)
from microkernels.timing import median_ns, rate_from_ns, sum_f32



def hammer_gemv_f32(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_f32_weights(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var check = f32_gemv_cpu(w, x, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(f32_gemv_cpu(w, x, shape.rows, shape.cols)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(f32_gemv_cpu(w, x, shape.rows, shape.cols)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    var work = Float64(shape.rows * shape.cols * 4)
    return (
        rate_from_ns(work, shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def hammer_gemv_q4k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q4k_weights(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var check = k1_gemv_cpu(w, x, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(k1_gemv_cpu(w, x, shape.rows, shape.cols)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(k1_gemv_cpu(w, x, shape.rows, shape.cols)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (
        rate_from_ns(Float64(len(w)), shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def hammer_gemv_q5k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q5k_lcg(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var check = q5k_gemv_cpu(w, x, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(q5k_gemv_cpu(w, x, shape.rows, shape.cols)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(q5k_gemv_cpu(w, x, shape.rows, shape.cols)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (
        rate_from_ns(Float64(len(w)), shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def hammer_gemv_q6k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q6k_lcg(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var check = q6k_gemv_cpu(w, x, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(q6k_gemv_cpu(w, x, shape.rows, shape.cols)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(q6k_gemv_cpu(w, x, shape.rows, shape.cols)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (
        rate_from_ns(Float64(len(w)), shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def hammer_gemm_f32(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_f32_weights(shape.rows, shape.cols)
    var x = plant_x(shape.batch * shape.cols)
    var check = f32_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(
                f32_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)[0]
            )
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(
                f32_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)[0]
            )
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    var flops = Float64(2 * shape.batch * shape.rows * shape.cols)
    return (
        rate_from_ns(flops, shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def hammer_gemm_q4k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q4k_weights(shape.rows, shape.cols)
    var x = plant_x(shape.batch * shape.cols)
    var check = q4k_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(
                q4k_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)[0]
            )
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(
                q4k_gemm_cpu(w, x, shape.batch, shape.rows, shape.cols)[0]
            )
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    var flops = Float64(2 * shape.batch * shape.rows * shape.cols)
    return (
        rate_from_ns(flops, shape.inner, median_ns(samples), 1000000000.0),
        sum_f32(check),
    )


def _dequant_rate(
    samples: List[Int], w_len: Int, inner: Int
) -> Float64:
    return rate_from_ns(
        Float64(w_len), inner, median_ns(samples), 1000000000.0
    )


def hammer_dequant_f16(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_f16_bytes(shape.elements)
    var check = dequant_f16_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_f16_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_f16_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))


def hammer_dequant_q8_0(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q8_0(shape.elements)
    var check = dequant_q8_0_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_q8_0_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_q8_0_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))


def hammer_dequant_q4_0(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q4_0(shape.elements)
    var check = dequant_q4_0_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_q4_0_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_q4_0_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))


def hammer_dequant_q2_k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q2k_lcg(shape.elements)
    var check = dequant_q2_k_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_q2_k_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_q2_k_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))


def hammer_dequant_q3_k(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_q3k_lcg(shape.elements)
    var check = dequant_q3_k_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_q3_k_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_q3_k_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))


def hammer_dequant_iq4_nl(
    cfg: MkConfig, shape: KernelShape
) raises -> Tuple[Float64, Float64]:
    var w = plant_iq4nl_lcg(shape.elements)
    var check = dequant_iq4_nl_row(w, shape.elements)
    var sink = Float64(0.0)
    for _ in range(cfg.warmup):
        for _ in range(shape.inner):
            sink += Float64(dequant_iq4_nl_row(w, shape.elements)[0])
    var samples = List[Int]()
    for _ in range(cfg.reps):
        var t0 = perf_counter_ns()
        for _ in range(shape.inner):
            sink += Float64(dequant_iq4_nl_row(w, shape.elements)[0])
        samples.append(Int(perf_counter_ns() - t0))
    _ = sink
    return (_dequant_rate(samples, len(w), shape.inner), sum_f32(check))
