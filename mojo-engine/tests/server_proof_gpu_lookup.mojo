# server_proof_gpu_lookup.mojo - Wave L1-GPU card proof,
# run on the server against the real Glimmer file. NOT a
# TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_gpu_lookup.mojo
# with MOJO_ENGINE_MODEL_PATH set to the real file and
# MOJO_ENGINE_DEBUG=1 to surface the spec.lookup.propose
# diagnostics (the hit-rate surface).
#
# The proof drives the runner's own construction -
# GpuSpecSession over LookupDraftSource with an empty
# capture list, knobs from EngineConfig - on two prompts
# the fixed-prompt runner cannot express:
#
#   LEG A (repeating passage): BOS plus a 7-token cycle
#   repeated to 20 tokens, the window-5 staging shape.
#   The lookup's home ground: proposals must engage
#   (SPEC_PROPOSED > 0) and the spec stream must equal
#   the plain device stream token for token.
#
#   LEG B (long history): the same cycle repeated to
#   2,100 tokens. The search-cost leg: begin + generate
#   wall time against the plain leg's, with the propose
#   diagnostics showing the match lengths the long
#   history produces at the configured search window.
#
# Each leg also runs the plain device generate on a
# second, phased model build (two resident device
# models do not fit the card) and prints
# STREAM_IDENTICAL 1 only when the streams match
# exactly: the speculative path is lossless or the
# proof says so. Verdict line per leg:
#   GPU_LOOKUP_PROOF leg=<A|B> identical=<0/1>
#       proposed=<n> accepted=<n>
# and a final GPU_LOOKUP_PROOF PASS only when both legs
# are identical and leg A proposed at least one token.
# Exits nonzero otherwise. On a GPU-less host the GPU
# model construction refuses by name (gpu_no_device) and
# this proof exits nonzero with that REFUSAL line: a
# host fact, not a pass.
#
# Context length: PROOF_CONTEXT_LEN positions, not the
# configured 131,072 - the legs touch about 2,100
# positions, and full-context residency is the runner
# window's question, not this proof's. Stated plainly so
# the smaller residency is never mistaken for the
# budget figure.

from std.sys import exit
from std.time import perf_counter_ns

from config import EngineConfig
from generate.generate import generate_device
from model.gpu_model import GpuGlimmerModel
from spec.gpu_session import GpuSpecSession
from spec.lookup_source import LookupConfig, LookupDraftSource

comptime PROOF_CONTEXT_LEN = 4096
comptime MAX_TOKENS = 16
comptime EOS_ID = 200001


def _cycle_prompt(total: Int) -> List[Int]:
    """BOS, one lead token, then the 7-token cycle
    [7963, 323, 11698, 373, 13796, 26, 589] repeated to
    exactly `total` tokens: the repeating passage of the
    window-5 staging proof, built programmatically so
    both legs share it."""
    var cycle = List[Int]()
    for t in [7963, 323, 11698, 373, 13796, 26, 589]:
        cycle.append(t)
    var prompt = List[Int]()
    prompt.append(200000)
    prompt.append(954)
    var i = 0
    while len(prompt) < total:
        prompt.append(cycle[i % len(cycle)])
        i += 1
    return prompt^


def _run_leg(
    name: String, prompt: List[Int], config: EngineConfig, path: String
) raises -> Tuple[List[Int], Int, Int]:
    """One spec leg: returns (stream, proposed, accepted).
    The session and its device model are destroyed on
    return, freeing the card for the plain build."""
    var model = GpuGlimmerModel.open(
        path, PROOF_CONTEXT_LEN, config.model.gpu_budget_bytes
    )
    var source = LookupDraftSource.open(
        model.cpu, LookupConfig.from_engine_config(config)
    )
    var layers = List[Int]()
    var session = GpuSpecSession[LookupDraftSource].from_engine_config(
        model^, source^, layers, config
    )
    session.begin(prompt)
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    return (out^, session.stats.proposed, session.stats.accepted)


def run() raises:
    var config = EngineConfig.load()
    var path = config.model.model_path
    print("GPU_LOOKUP_PROOF model_path", path)
    print("GPU_LOOKUP_PROOF context_len", String(PROOF_CONTEXT_LEN))

    var legs = List[Tuple[String, List[Int], Bool]]()
    legs.append((String("A"), _cycle_prompt(20), True))
    legs.append((String("B"), _cycle_prompt(2100), False))
    var all_ok = True
    for li in range(len(legs)):
        var name = legs[li][0]
        var prompt = legs[li][1].copy()
        var t0 = perf_counter_ns()
        var spec = _run_leg(name, prompt, config, path)
        var t_spec = perf_counter_ns()
        var plain_model = GpuGlimmerModel.open(
            path, PROOF_CONTEXT_LEN, config.model.gpu_budget_bytes
        )
        var plain = generate_device(
            plain_model, prompt.copy(), MAX_TOKENS, EOS_ID
        )
        var t_plain = perf_counter_ns()
        var identical = len(spec[0]) == len(plain)
        if identical:
            for i in range(len(plain)):
                if spec[0][i] != plain[i]:
                    identical = False
                    break
        print(
            "GPU_LOOKUP_PROOF leg=" + name,
            "identical=" + String(1 if identical else 0),
            "proposed=" + String(spec[1]),
            "accepted=" + String(spec[2]),
            "spec_ms=" + String((t_spec - t0) // 1_000_000),
            "plain_ms=" + String((t_plain - t_spec) // 1_000_000),
        )
        if not identical:
            all_ok = False
        if name == "A" and spec[1] == 0:
            print("GPU_LOOKUP_PROOF leg A proposed nothing: FAIL")
            all_ok = False
    if all_ok:
        print("GPU_LOOKUP_PROOF PASS")
    else:
        print("GPU_LOOKUP_PROOF FAIL")
        exit(1)


def main() raises:
    try:
        run()
    except e:
        print("REFUSAL", String(e))
        exit(2)
