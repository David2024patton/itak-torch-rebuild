# runner/generate/report.mojo - the result and prefill
# timing prints shared by every generate arm, in Wave B
# order and formats (the telemetry generate.complete
# span rides at the same point).

from diag import debug_value_enabled, log_debug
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
from generate.sampler import golden_first_match
from tokenizer.tokenizer import Tokenizer
from runner.generate.helpers import _golden, _ids_string, _strict_ok

def _report_results(
    tok: Tokenizer,
    tokens_out: List[Int],
    generate_ms: Int,
    mut tel: Telemetry,
    route: String,
    prompt_tokens: Int,
    sampler_mode: String,
) raises:
    """The result prints shared by both paths, in Wave B
    order and formats: GENERATE_MS, TOKENS_COUNT, TOKENS,
    TEXT, TEXT_STRICT_OK, GOLDEN_FIRST8_MATCH. The OTEL
    lane adds the generate.complete span at the same
    point (same figures, second throat: the telemetry
    sink); a disabled sink makes the call a no-op and
    every print above is unchanged."""
    print("GENERATE_MS", String(generate_ms))
    print("TOKENS_COUNT", String(len(tokens_out)))
    print("TOKENS", _ids_string(tokens_out))

    var text = tok.decode_lossy(tokens_out.copy())
    print("TEXT", text)
    print(
        "TEXT_STRICT_OK",
        String(1 if _strict_ok(tok, tokens_out.copy()) else 0),
    )

    var golden = _golden()
    # The comparison itself is generate.sampler's
    # golden_first_match, the same function the suite's
    # poison gates exercise with a flipped 8th token.
    var gmatch = 1 if golden_first_match(tokens_out, golden) else 0
    print("GOLDEN_FIRST8_MATCH", String(gmatch))
    _ = log_debug(
        "runner",
        "generated "
        + String(len(tokens_out))
        + " tokens, match "
        + String(gmatch),
    )
    tel.generate_complete(
        route, prompt_tokens, len(tokens_out), generate_ms, gmatch, sampler_mode
    )
    tel.flush()


def _report_prefill(prefill_ms: Int, generate_ms: Int, decode_tokens: Int):
    """The prefill timing prints, Wave B order and formats.

    Cycle-2 fix G013: the decode rate divides by the run's
    REAL decode token count (callers pass len(out) - 1: the
    first token is produced by prefill, each further token
    is one decode step), never a hardcoded 15 - a run that
    stops early at EOS ran fewer steps, and the old divisor
    overstated its rate by the step ratio. Nothing prints
    when decode_tokens <= 0."""
    print("PREFILL_MS", String(prefill_ms))
    var decode_ms = generate_ms - prefill_ms
    if decode_ms > 0 and decode_tokens > 0:
        var step_ms = Float64(decode_ms) / Float64(decode_tokens)
        print("DECODE_STEP_MS_APPROX", String(step_ms))
        print("DECODE_TOK_S_APPROX", String(1000.0 / step_ms))
    print("RUNNER_DONE")
