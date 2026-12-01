# server_proof_sampler_upstream_generate.mojo -
# adoption lane (2026-12-01): the golden gate with the
# swapped sampler in the real model path. NOT a
# TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_sampler_upstream_generate.mojo
#
# Same construction as tests/server_proof_gpu_generate
# .mojo (the pre-swap golden gate): build the GPU model
# on the real Glimmer file, step the prompt
# [200000, 954, 7963, 323, 11698, 373], and walk the
# golden stream [13796, 26, 1573, 373, 290, 2167, 26899,
# 1212]. The one change: every prediction is taken by
# the upstream MAX sampler delegation
# (sampler.upstream_gpu.upstream_sample_token with a
# greedy config, delegated as top_k 1) instead of the
# host greedy_argmax. The walk must still land 8/8, and
# a free run feeding its own delegated picks must
# reproduce the golden first 8 token for token
# (GOLDEN_FIRST8_MATCH 1) - the delegated greedy pick
# is bit-identical to the pre-swap engine's pick on the
# real model path, or this proof fails by name.
#
# Each walk lives in its own function scope and opens
# its own model instance: two resident GpuGlimmerModel
# instances do not fit the card (the second open failed
# with hipErrorOutOfMemory in the adoption window's
# second run), and a second prefill on the walked
# instance refuses by name (gpu_kv_out_of_order_
# position, the first run). Scope exit frees the first
# model before the second opens.
#
# Decode timing: each walk's total time is printed for
# the before/after spot comparison in the bench note
# (the pre-swap numbers come from the same gate on the
# base tree: TEACHER_FORCED_GPU total_ms).
#
# Exits nonzero on any mismatch. On a GPU-less host the
# GPU model construction refuses by name (gpu_no_device)
# and this proof exits nonzero with that REFUSAL line.

from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from config import EngineConfig
from generate.sampler import golden_first_match
from model.gpu_model import GpuGlimmerModel
from sampler.sampler import SamplerConfig
from sampler.upstream_gpu import upstream_sample_token

comptime PROOF_CONTEXT_LEN = 4096


def _prompt() -> List[Int]:
    var prompt = List[Int]()
    for t in [200000, 954, 7963, 323, 11698, 373]:
        prompt.append(t)
    return prompt^


def _expected() -> List[Int]:
    var expected = List[Int]()
    for t in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        expected.append(t)
    return expected^


def teacher_walk(path: String, budget: Int) raises -> Int:
    """Teacher-forced walk with delegated picks; returns
    the pass count. Own model instance, freed on return."""
    var model = GpuGlimmerModel.open(path, PROOF_CONTEXT_LEN, budget)
    var ctx = DeviceContext()
    var gcfg = SamplerConfig()
    var prompt = _prompt()
    var expected = _expected()
    var hidden = model.forward_rows(prompt.copy())
    var passed = 0
    var t_walk = perf_counter_ns()
    for gi in range(len(expected)):
        var logits = model.logits(hidden)
        var pred = upstream_sample_token(ctx, logits, gcfg, UInt64(gi))
        var ok = 1 if pred == expected[gi] else 0
        passed += ok
        print(
            "TEACHER_FORCED_UPSTREAM idx="
            + String(gi)
            + " pred="
            + String(pred)
            + " expected="
            + String(expected[gi])
            + " ok="
            + String(ok)
        )
        if gi < len(expected) - 1:
            hidden = model.step(expected[gi], len(prompt) + gi)
    print(
        "TEACHER_FORCED_UPSTREAM "
        + String(passed)
        + "/8 total_ms="
        + String((perf_counter_ns() - t_walk) // 1_000_000)
    )
    return passed


def free_run(path: String, budget: Int) raises -> Bool:
    """Free run feeding the delegated picks back; True
    when the first 8 match the golden stream. Own model
    instance, freed on return."""
    var model = GpuGlimmerModel.open(path, PROOF_CONTEXT_LEN, budget)
    var ctx = DeviceContext()
    var gcfg = SamplerConfig()
    var prompt = _prompt()
    var expected = _expected()
    var hidden = model.forward_rows(prompt.copy())
    var got = List[Int]()
    var t_free = perf_counter_ns()
    for gi in range(len(expected)):
        var logits = model.logits(hidden)
        var pred = upstream_sample_token(ctx, logits, gcfg, UInt64(gi))
        got.append(pred)
        if gi < len(expected) - 1:
            hidden = model.step(pred, len(prompt) + gi)
    var free_ms = (perf_counter_ns() - t_free) // 1_000_000
    var gmatch = golden_first_match(got, expected)
    var ids = String("[")
    for i in range(len(got)):
        if i > 0:
            ids += ", "
        ids += String(got[i])
    ids += "]"
    print("DELEGATED_TOKENS", ids)
    print("GOLDEN_FIRST8_MATCH", "1" if gmatch else "0")
    print("DELEGATED_DECODE_MS total=" + String(free_ms))
    return gmatch


def run() raises:
    var config = EngineConfig.load()
    var path = config.model.model_path
    print("UPSTREAM_GENERATE_PROOF model_path", path)
    var budget = config.model.gpu_budget_bytes
    var passed = teacher_walk(path, budget)
    var gmatch = free_run(path, budget)
    if passed != 8 or not gmatch:
        exit(1)


def main():
    try:
        run()
    except e:
        print("REFUSAL", e)
        exit(2)
