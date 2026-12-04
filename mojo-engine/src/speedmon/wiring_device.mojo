# speedmon/wiring_device.mojo - the monitored
# generation loops, device-resident seam:
# generate_device()'s and generate_device_sampled()'s
# exact loops (same refusals, same position accounting,
# EOS excluded and never fed back) with the speed
# monitor fed at the step boundary.
#
# The same contract as wiring.mojo (which see): the
# twins live with the feature, the standing loops stay
# untouched, the runners choose these only when
# MOJO_ENGINE_SPEED_MONITOR is on, and the monitor's
# slices cover the decode loop only (it opens after
# prefill, with the hidden row resident).

from std.time import perf_counter_ns

from diag import log_debug
from generate.generate import ResidentForwardModel
from generate.sampler import greedy_argmax
from sampler.sampler import Sampler, SamplerConfig
from speedmon.monitor import SpeedMonitor
from speedmon.source import MetricsSource


def generate_device_monitored[
    M: ResidentForwardModel, S: MetricsSource
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    mut monitor: SpeedMonitor[S],
) raises -> List[Int]:
    """Greedy generation on the resident seam with the
    speed monitor fed per token: generate_device()'s
    loop, statement for statement, plus the monitor
    calls."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    var n = len(prompt_ids)
    var hidden = model.prefill(prompt_ids)
    _ = log_debug(
        "generate.prefill",
        "prompt ids " + String(n) + " positions 0.." + String(n - 1),
    )
    var out = List[Int]()
    var hidden_dev = model.hidden_device(hidden)
    monitor.begin(Int64(perf_counter_ns()))
    while True:
        var row = model.logits_device(hidden_dev^)
        var next_id = greedy_argmax(row)
        if next_id == eos_id:
            _ = log_debug(
                "generate.decode",
                "eos id "
                + String(next_id)
                + " picked at position "
                + String(n + len(out))
                + "; stop, eos excluded from output",
            )
            break
        out.append(next_id)
        monitor.record_step(Int64(perf_counter_ns()))
        _ = log_debug(
            "generate.decode",
            "token id "
            + String(next_id)
            + " position "
            + String(n + len(out) - 1),
        )
        if len(out) >= max_tokens:
            break
        hidden_dev = model.step_device(next_id, n + len(out) - 1)
    monitor.finish(Int64(perf_counter_ns()))
    return out^


def generate_device_sampled_monitored[
    M: ResidentForwardModel, S: MetricsSource
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    sampler_cfg: SamplerConfig,
    mut monitor: SpeedMonitor[S],
) raises -> List[Int]:
    """Sampled generation on the resident seam with the
    speed monitor fed per token:
    generate_device_sampled()'s loop, statement for
    statement, plus the monitor calls."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    var n = len(prompt_ids)
    var sampler = Sampler(sampler_cfg)
    var hidden = model.prefill(prompt_ids)
    _ = log_debug(
        "generate.prefill",
        "prompt ids " + String(n) + " positions 0.." + String(n - 1),
    )
    var out = List[Int]()
    var hidden_dev = model.hidden_device(hidden)
    monitor.begin(Int64(perf_counter_ns()))
    while True:
        var row = model.logits_device(hidden_dev^)
        var next_id = sampler.pick(row)
        if next_id == eos_id:
            _ = log_debug(
                "generate.decode",
                "eos id "
                + String(next_id)
                + " picked at position "
                + String(n + len(out))
                + "; stop, eos excluded from output",
            )
            break
        out.append(next_id)
        monitor.record_step(Int64(perf_counter_ns()))
        _ = log_debug(
            "generate.decode",
            "token id "
            + String(next_id)
            + " position "
            + String(n + len(out) - 1),
        )
        if len(out) >= max_tokens:
            break
        hidden_dev = model.step_device(next_id, n + len(out) - 1)
    monitor.finish(Int64(perf_counter_ns()))
    return out^
