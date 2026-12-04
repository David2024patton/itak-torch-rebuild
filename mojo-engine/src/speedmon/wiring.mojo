# speedmon/wiring.mojo - the monitored generation
# loops, host seam: generate()'s and
# generate_sampled()'s exact loops (same refusals, same
# position accounting, EOS excluded and never fed back)
# with the speed monitor fed at the step boundary.
#
# The twins live in the speedmon module, not in
# generate.mojo, by the grid-and-tiles law: the feature
# owns its wiring, and the standing loops stay untouched
# for every caller that does not opt in. The runners
# choose these twins only when MOJO_ENGINE_SPEED_MONITOR
# is on; with the switch off they call the standing
# loops and no monitor is constructed and no record call
# is made (the off cost is the runners' one unexecuted
# branch on the config flag).
#
# The monitor opens after prefill and closes at the
# loop's end, so its slices cover the decode loop only:
# prefill is priced by the runners' existing PREFILL_MS
# figures, and folding it into the first slice would
# state a decode rate no decode produced. Each token
# the loop commits is reported with the perf_counter_ns
# reading at its commit, the monitor's stated crediting
# rule (speedmon/monitor.mojo).

from std.time import perf_counter_ns

from diag import log_debug
from generate.generate import ForwardModel
from generate.sampler import greedy_argmax
from sampler.sampler import Sampler, SamplerConfig
from speedmon.monitor import SpeedMonitor
from speedmon.source import MetricsSource


def generate_monitored[
    M: ForwardModel, S: MetricsSource
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    mut monitor: SpeedMonitor[S],
) raises -> List[Int]:
    """Greedy generation with the speed monitor fed per
    token: generate()'s loop, statement for statement,
    plus the monitor calls named in the header."""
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
    monitor.begin(Int64(perf_counter_ns()))
    while True:
        var row = model.logits(hidden)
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
        hidden = model.step(next_id, n + len(out) - 1)
    monitor.finish(Int64(perf_counter_ns()))
    return out^


def generate_sampled_monitored[
    M: ForwardModel, S: MetricsSource
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    sampler_cfg: SamplerConfig,
    mut monitor: SpeedMonitor[S],
) raises -> List[Int]:
    """Sampled generation with the speed monitor fed
    per token: generate_sampled()'s loop, statement for
    statement, plus the monitor calls named in the
    header."""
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
    monitor.begin(Int64(perf_counter_ns()))
    while True:
        var row = model.logits(hidden)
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
        hidden = model.step(next_id, n + len(out) - 1)
    monitor.finish(Int64(perf_counter_ns()))
    return out^
