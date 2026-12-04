# microkernels/timing.mojo - the timing math every
# hammer shares: median-of-reps over perf_counter_ns
# samples, and rate conversion. One job: turn timed
# loops into rates, the same way for every kernel, so
# two kernels' numbers are always comparable.


def median_ns(samples: List[Int]) -> Int:
    """The median sample (upper middle on an even
    count). The median, not the mean: one interrupted
    rep must not move a filed rate."""
    var sorted = List[Int](capacity=len(samples))
    for i in range(len(samples)):
        sorted.append(samples[i])
    for i in range(1, len(sorted)):
        var j = i
        while j > 0 and sorted[j - 1] > sorted[j]:
            var tmp = sorted[j - 1]
            sorted[j - 1] = sorted[j]
            sorted[j] = tmp
            j -= 1
    return sorted[len(sorted) // 2]


def rate_from_ns(work_per_call: Float64, inner: Int, ns: Int, scale: Float64) -> Float64:
    """Achieved rate for `inner` calls of `work_per_call`
    units each in `ns` nanoseconds, divided by `scale`
    (1e9 for GB/s and Gop/s, 1.0 for per-second units).
    A zero sample is a broken clock, reported as 0 so
    the line still files and the defect is visible."""
    if ns <= 0:
        return 0.0
    var seconds = Float64(ns) / 1000000000.0
    return work_per_call * Float64(inner) / seconds / scale


def sum_f32(values: List[Float32]) -> Float64:
    """The checksum accumulation every hammer uses:
    the output's Float64 sum, so a run record shows
    the math actually happened and two runs of one
    plant can be compared exactly."""
    var acc = Float64(0.0)
    for i in range(len(values)):
        acc += Float64(values[i])
    return acc
