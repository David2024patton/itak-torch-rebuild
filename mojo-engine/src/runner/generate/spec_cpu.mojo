# runner/generate/spec_cpu.mojo - the CPU speculative
# arm: DFlash draft over the CPU target (Wave PL-SPEC).

from std.time import perf_counter_ns
from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from telemetry import (
    Attr,
    Telemetry,
    attr_int,
    attr_string,
    fnv1a64_hex,
    report_refusal_oneshot,
)
from generate.generate import (
    generate,
    generate_device,
    generate_device_sampled,
    generate_sampled,
)
from model.model import GlimmerForwardAdapter, GlimmerModel
from sampler.sampler import SamplerConfig
from spec.dflash_speculator import DflashSpeculator
from spec.session import SpecSession
from tokenizer.tokenizer import Tokenizer
from runner.generate.helpers import EOS_ID, MAX_TOKENS
from runner.generate.report import _report_prefill, _report_results

def _run_spec(
    config: EngineConfig,
    path: String,
    tok: Tokenizer,
    prompt: List[Int],
    sampler_cfg: SamplerConfig,
    mut tel: Telemetry,
) raises:
    """The Wave PL-SPEC path (MOJO_ENGINE_SPEC_DFLASH=1): the
    speculative session over the CPU target with the DFlash
    draft. Same result prints as the plain paths; the spec
    stream starts with the prefill's pending token exactly
    where plain generate()'s first output token sits, and
    the stop rule is the session's (a stop token is emitted
    inclusively - see spec/session). Extra prints name the
    route and the round stats. Prefill timing uses the same
    second-fresh-model construction as the CPU path."""
    print("SPEC_DFLASH", "1")
    print("SPEC_DRAFT_PATH", config.spec.draft_path)
    var t0 = perf_counter_ns()
    var model = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var m_layers = model.cfg.layers
    var m_hidden = model.cfg.hidden
    var m_vocab = model.cfg.vocab
    var speculator = DflashSpeculator.open(config.spec.draft_path, model)
    var layers = speculator.model.cfg.target_layers.copy()
    var session = SpecSession[DflashSpeculator].from_engine_config(
        model^,
        speculator^,
        layers,
        config,
        sampler_cfg.temperature,
        sampler_cfg.top_p,
        sampler_cfg.seed,
    )
    var t_load = perf_counter_ns()
    print("LOAD_MS", String((t_load - t0) // 1_000_000))
    tel.model_load(
        "cpu_spec_dflash",
        Int((t_load - t0) // 1_000_000),
        m_layers,
        m_hidden,
        m_vocab,
        List[Attr](),
    )
    tel.flush()

    var t_gen0 = perf_counter_ns()
    session.begin(prompt)
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    var t_gen1 = perf_counter_ns()
    var generate_ms = (t_gen1 - t_gen0) // 1_000_000
    _report_results(
        tok,
        out,
        generate_ms,
        tel,
        "cpu_spec_dflash",
        len(prompt),
        "greedy" if sampler_cfg.is_greedy() else "sampled",
    )
    print("SPEC_ROUNDS", String(session.stats.rounds))
    print("SPEC_PROPOSED", String(session.stats.proposed))
    print("SPEC_ACCEPTED", String(session.stats.accepted))
    print(
        "SPEC_ACCEPTANCE_RATE", String(session.stats.acceptance_rate())
    )
    tel.spec_verdict(
        "cpu_spec_dflash",
        session.stats.rounds,
        session.stats.proposed,
        session.stats.accepted,
        Float64(session.stats.acceptance_rate()),
    )
    tel.flush()

    var fresh = GlimmerModel.open_configured(
        path, config.kernels.dequant_iq_grid, config.kernels.iq_tables_dir
    )
    var t_pf0 = perf_counter_ns()
    _ = fresh.forward_rows(prompt.copy())
    var t_pf1 = perf_counter_ns()
    var prefill_ms = (t_pf1 - t_pf0) // 1_000_000
    _report_prefill(prefill_ms, generate_ms, len(out) - 1)
