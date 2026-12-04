# server_proof_sampler_upstream.mojo - adoption lane
# (2026-12-01) device proof for the upstream MAX sampler
# delegation (src/sampler/upstream_gpu.mojo over the
# compiled nn.sampling package). NOT a TestSuite file:
# run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_sampler_upstream.mojo
#
# Legs, in order:
#   1. MASKED_AGREE: upstream_masked_probs vs the host
#      sampler_distribution on fixed rows at corpus
#      shapes (d=4 temp/top-p, d=8192, d=200064 from the
#      upstream fuzz corpus topk_topp_sampling_dist
#      family), max abs diff printed, tolerance 5e-3.
#   2. GREEDY_IDENTICAL: upstream_sample_token with a
#      greedy config (delegated as top_k 1) vs
#      greedy_argmax on fixed rows, tied rows, and an
#      LCG row at the Glimmer vocab width 202048.
#   3. SAMPLE_SUPPORT: sampled picks stay inside the
#      filtered support (top_k 2 row; a min_p row whose
#      distribution collapses to the argmax).
#   4. TIMING: masked_probs vs host distribution at
#      d=8192, average ns per call printed for both.
#
# Verdict lines: UPSTREAM_MASKED_AGREE, UPSTREAM_GREEDY_
# IDENTICAL, UPSTREAM_SAMPLE_SUPPORT (1/0), plus the
# numeric detail lines. Exits nonzero on any failure.
# On a GPU-less host DeviceContext construction refuses
# and this proof exits nonzero: a host fact, not a pass.

from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from generate.sampler import greedy_argmax
from sampler.sampler import SamplerConfig, sampler_distribution
from sampler.upstream_gpu import upstream_masked_probs, upstream_sample_token


def _row(values: List[Float32]) -> List[Float32]:
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):
        out.append(values[i])
    return out^


def _lcg_row(n: Int, seed: UInt32) -> List[Float32]:
    var out = List[Float32](capacity=n)
    var state = seed
    for _ in range(n):
        state = state * 1664525 + 1013904223
        out.append(
            Float32(Int((state >> 16) & 0xFFFF) - 32768) / Float32(8192.0)
        )
    return out^


def _max_abs_diff(a: List[Float32], b: List[Float32]) -> Float32:
    if len(a) != len(b):
        print(
            "SAMPLER_COMPARE_LENGTH_MISMATCH len_a=",
            len(a),
            " len_b=",
            len(b),
            sep="",
        )
        exit(1)
    var m = Float32(0.0)
    for i in range(len(a)):
        var d = a[i] - b[i]
        if d < Float32(0.0):
            d = -d
        if d > m:
            m = d
    return m


def run() raises:
    var ctx = DeviceContext()
    var ok_all = True

    # Leg 1: masked distribution agreement.
    var cfg_a = SamplerConfig(temperature=Float32(1.0), top_p=Float32(0.7))
    var row_a = _row([Float32(2.0), Float32(1.0), Float32(0.0), Float32(-1.0)])
    var gpu_a = upstream_masked_probs(ctx, row_a, cfg_a)
    var host_a = sampler_distribution(row_a, cfg_a)
    var diff_a = _max_abs_diff(gpu_a, host_a)
    print("MASKED_DIFF d=4 diff=" + String(diff_a))
    if diff_a > Float32(0.005):
        ok_all = False

    var cfg_b = SamplerConfig(
        temperature=Float32(0.8), top_k=64, top_p=Float32(0.95)
    )
    var row_b = _lcg_row(8192, UInt32(12345))
    var gpu_b = upstream_masked_probs(ctx, row_b, cfg_b)
    var host_b = sampler_distribution(row_b, cfg_b)
    var diff_b = _max_abs_diff(gpu_b, host_b)
    print("MASKED_DIFF d=8192 diff=" + String(diff_b))
    if diff_b > Float32(0.005):
        ok_all = False

    var row_c = _lcg_row(200064, UInt32(777))
    var gpu_c = upstream_masked_probs(ctx, row_c, cfg_b)
    var host_c = sampler_distribution(row_c, cfg_b)
    var diff_c = _max_abs_diff(gpu_c, host_c)
    print("MASKED_DIFF d=200064 diff=" + String(diff_c))
    if diff_c > Float32(0.005):
        ok_all = False
    print("UPSTREAM_MASKED_AGREE", "1" if ok_all else "0")

    # Leg 2: greedy identity, including the vocab width.
    var greedy_ok = True
    var rows = List[List[Float32]]()
    rows.append(_row([Float32(1.0), Float32(3.0), Float32(3.0), Float32(2.0)]))
    rows.append(_row([Float32(-5.0), Float32(-9.0), Float32(-5.0)]))
    rows.append(_row([Float32(0.0)]))
    rows.append(_lcg_row(202048, UInt32(4242)))
    var gcfg = SamplerConfig()
    for r in range(len(rows)):
        var want = greedy_argmax(rows[r])
        var got = upstream_sample_token(ctx, rows[r], gcfg, UInt64(0))
        print(
            "GREEDY_ROW "
            + String(r)
            + " width="
            + String(len(rows[r]))
            + " want="
            + String(want)
            + " got="
            + String(got)
        )
        if got != want:
            greedy_ok = False
    print("UPSTREAM_GREEDY_IDENTICAL", "1" if greedy_ok else "0")
    if not greedy_ok:
        ok_all = False

    # Leg 3: sampled support.
    var support_ok = True
    var cfg_k2 = SamplerConfig(
        temperature=Float32(1.0), top_k=2, seed=UInt64(7)
    )
    var row_k2 = _row(
        [
            Float32(3.0),
            Float32(2.0),
            Float32(1.0),
            Float32(0.0),
            Float32(-1.0),
            Float32(-2.0),
        ]
    )
    for off in range(16):
        var tok = upstream_sample_token(ctx, row_k2, cfg_k2, UInt64(off))
        if tok != 0 and tok != 1:
            support_ok = False
            print("SAMPLE_SUPPORT_FAIL topk tok=" + String(tok))
    var cfg_minp = SamplerConfig(
        temperature=Float32(0.5),
        top_p=Float32(0.951),
        seed=UInt64(0),
        min_p=Float32(0.149),
    )
    var row_minp = _row([Float32(2.0), Float32(1.0), Float32(0.0)])
    for off in range(16):
        var tok2 = upstream_sample_token(ctx, row_minp, cfg_minp, UInt64(off))
        if tok2 != 0:
            support_ok = False
            print("SAMPLE_SUPPORT_FAIL minp tok=" + String(tok2))
    print("UPSTREAM_SAMPLE_SUPPORT", "1" if support_ok else "0")
    if not support_ok:
        ok_all = False

    # Leg 4: timing at d=8192 (device masked probs vs the
    # host distribution), average over 20 calls each.
    var reps = 20
    var t0 = perf_counter_ns()
    for _ in range(reps):
        _ = upstream_masked_probs(ctx, row_b, cfg_b)
    var t1 = perf_counter_ns()
    for _ in range(reps):
        _ = sampler_distribution(row_b, cfg_b)
    var t2 = perf_counter_ns()
    print(
        "TIMING_MASKED d=8192 gpu_ns_per_call="
        + String((t1 - t0) // reps)
        + " host_ns_per_call="
        + String((t2 - t1) // reps)
    )

    if not ok_all:
        exit(1)


def main():
    try:
        run()
    except e:
        print("REFUSAL", e)
        exit(2)
