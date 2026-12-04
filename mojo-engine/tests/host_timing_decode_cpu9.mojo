# host_timing_decode_cpu9.mojo - Beat-It Wave 9 CPU side
# of the decode pricing pair. NOT a TestSuite file: run
# explicitly on a GPU-less host with
#   mojo run -I src tests/host_timing_decode_cpu9.mojo
#
# Times the CPU GEMV twins (the correctness twins the
# GPU kernels mirror) at the production decode shapes on
# synthetic pattern weights, so the wave's filing can
# state the CPU/GPU pair for the GEMV stage class. The
# twins are sequential per-element dequant loops; their
# times are the honest CPU floor for this stage, not a
# tuned CPU implementation. A full CPU decode step is
# not re-measured here: the translator floor study
# measured ~230 to 250 s per full CPU forward step on
# this file (its harness is built on these same twins),
# which is the filed CPU side for the whole step.

from std.sys import exit
from std.time import perf_counter_ns

from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu


def _median(mut values: List[Int]) -> Int:
    for i in range(1, len(values)):
        var j = i
        while j > 0 and values[j - 1] > values[j]:
            var tmp = values[j - 1]
            values[j - 1] = values[j]
            values[j] = tmp
            j -= 1
    return values[len(values) // 2]


def _weights(bytes: Int, seed: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=bytes)
    out.resize(bytes, UInt8(0))
    for i in range(bytes):
        out[i] = UInt8(((i * 31 + seed * 17) % 251))
    return out^


def _x(n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    for i in range(n):
        out[i] = Float32(((i * 7) % 13) - 6) * Float32(0.01)
    return out^


def _gbps(bytes: Int, us: Int) -> Float64:
    if us <= 0:
        return Float64(0.0)
    return Float64(bytes) / (Float64(us) / 1000.0) / 1000000.0


def run() raises:
    # Q4_K at the Q projection shape (4096 x 6656) and
    # the FFN gate shape (19968 x 6656; the width comes
    # from the file's own slot byte counts, priced in
    # the wave-9 filing).
    for rows in [4096, 19968]:
        var cols = 6656
        var bytes = rows * (cols // 256) * 144
        var w = _weights(bytes, rows)
        var x = _x(cols)
        var times = List[Int]()
        for _ in range(3):
            var t0 = perf_counter_ns()
            var y = k1_gemv_cpu(w, x, rows, cols)
            _ = y
            times.append(Int(perf_counter_ns() - t0) // 1000)
        var med = _median(times)
        print(
            "CPU_GEMV q4k rows="
            + String(rows)
            + " cols="
            + String(cols)
            + " us="
            + String(med)
            + " bytes="
            + String(bytes)
            + " gbps="
            + String(_gbps(bytes, med))
        )
    _time_q6k()
    _time_q5k_head()
    print("CPU_GEMV DONE")


def _time_q6k() raises:
    # Q6_K at the K/V shape (256 x 6656).
    var rows = 256
    var cols = 6656
    var bytes = rows * (cols // 256) * 210
    var w = _weights(bytes, 6)
    var x = _x(cols)
    var times = List[Int]()
    for _ in range(3):
        var t0 = perf_counter_ns()
        var y = q6k_gemv_cpu(w, x, rows, cols)
        _ = y
        times.append(Int(perf_counter_ns() - t0) // 1000)
    var med = _median(times)
    print(
        "CPU_GEMV q6k rows="
        + String(rows)
        + " cols="
        + String(cols)
        + " us="
        + String(med)
        + " bytes="
        + String(bytes)
        + " gbps="
        + String(_gbps(bytes, med))
    )


def _time_q5k_head() raises:
    # Q5_K at the head shape (202048 x 6656), one rep:
    # the twin is sequential and this is ~0.93 GB of
    # weights; one honest pass is the measurement.
    var rows = 202048
    var cols = 6656
    var bytes = rows * (cols // 256) * 176
    var w = _weights(bytes, 5)
    var x = _x(cols)
    var t0 = perf_counter_ns()
    var y = q5k_gemv_cpu(w, x, rows, cols)
    _ = y
    var us = Int(perf_counter_ns() - t0) // 1000
    print(
        "CPU_GEMV q5k rows="
        + String(rows)
        + " cols="
        + String(cols)
        + " us="
        + String(us)
        + " bytes="
        + String(bytes)
        + " gbps="
        + String(_gbps(bytes, us))
    )


def main():
    try:
        run()
    except e:
        print("REFUSAL", e)
        exit(2)
