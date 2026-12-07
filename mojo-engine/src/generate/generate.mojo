# generate.mojo - the prefill/decode generation loop, Lane B4.
#
# Semantic references (Rust, branch main):
#   crates/itak-engine/src/engine.rs generate_inner: prefill
#   once over the whole prompt, then one forward per sampled
#   token (no full re-forward anywhere). The picked token is
#   checked against EOS BEFORE it is counted or emitted:
#   EOS ends the run with finish_reason "stop" and the EOS
#   token itself is NOT in the generated output and NOT in
#   the generated count. This loop mirrors that exactly:
#   EOS is EXCLUDED from the returned ids.
#   crates/itak-spec/src/session.rs begin/generate: the same
#   prefill-then-decode boundary stated for the speculative
#   session (its stop truncation is inclusive there by the
#   spec's own Section 4 step 6; the plain engine loop in
#   engine.rs is the twin this module follows, and it
#   excludes EOS).
#
# THE SEAM (read this before integrating B3): the brief's
# first shape, a pair of function parameters
#   step(token_id, position) -> hidden, logits(hidden) -> row
# does not compile in Mojo 1.2: function values carry a
# `thin` calling convention that mismatches a declared
# fn-type parameter (probed 2026-11-07, both `fn` and `def`
# spellings), there are no capturing closures, and there are
# no mutable module globals for a mock to record calls in.
# The seam as built is therefore a small trait the model
# adapter implements as a struct:
#
#   trait ForwardModel:
#       def step(mut self, token_id: Int, position: Int)
#           raises -> List[Float32]   # one position through
#           # the model; appends to the KV cache internally;
#           # returns the final hidden row for that position
#       def logits(mut self, hidden: List[Float32])
#           raises -> List[Float32]   # finished logits (after
#           # final norm, head, final_logit transform) for one
#           # hidden row
#
# and generate() is generic over it:
#   def generate[M: ForwardModel](mut model: M, ...)
# The mock in tests/test_generate.mojo implements the trait
# on a plain struct and records every (token, position) call
# in its own fields. At integration the coordinator wraps
# B3's forward/logits_last in one such struct; nothing else
# in this module changes. logits() takes mut self in the
# trait as built: it is a pure read of one hidden row in
# every current adapter, but the signature keeps the mut
# the B3 integration needed, so an adapter holding
# mutable state behind a handle implements it directly.
#
# Position accounting (provable from the loop below): a
# prompt of n ids is fed at positions 0..n-1. The first
# generated id is picked from the logits of position n-1's
# hidden row and, if generation continues, is fed back
# through step() at position n. Generated id k (0-based) is
# consumed at position n + k. No id is ever fed at a
# position the prompt already used.
#
# Wave F (Lane F1-A, item 1) adds the resident seam beside
# the trait: ResidentForwardModel extends ForwardModel with
# device-buffer step/logits methods, and generate_device()
# runs this module's exact loop over it (see the trait's
# docstring). Models opt in by implementing the extension;
# generate() itself is unchanged for every existing model.
#
# Wave S1 (PL-SAMPLER) adds the sampled twins beside the
# greedy loops: generate_sampled() and
# generate_device_sampled() run this module's exact loops
# (same refusals, same position accounting, EOS excluded)
# with the per-token pick taken by one seeded
# sampler.Sampler per run. generate() and generate_device()
# are untouched, and with a greedy SamplerConfig the sampled
# twins' picks are greedy_argmax itself, so their streams
# are bit-identical to the greedy loops' (proven in
# tests/test_generate.mojo over the mock).
#
# Named refusals: generate_empty_prompt,
# generate_bad_max_tokens, generate_bad_sample_path (a
# sample_path other than host / device). Shape discipline: greedy_argmax
# refuses an empty logits row by name, and the model's own
# logits() is the shape authority for hidden rows - if it
# reports a hidden-row mismatch it raises by name and this
# loop propagates that refusal untouched (proven in the
# tests with a mock whose logits refuses a short hidden row
# as generate_hidden_shape). This loop adds no shape guess
# of its own: hidden width is B3's business, vocab width is
# whatever row logits() returns.
#
# Sizes arrive as parameters: max_tokens and eos_id are the
# caller's (config wiring is integration work). No vocab or
# context literal appears in this module.

from diag import log_debug, log_debug_enabled

from max.gpu.host import DeviceBuffer

from generate.sampler import greedy_argmax
from sampler.sampler import Sampler, SamplerConfig


trait ForwardModel:
    """One-position model forward plus the head, the B4 seam.

    See the module header for why this is a trait on a struct
    and not a pair of function parameters in Mojo 1.2.

    Wave D (Lane D1) adds ONE defaulted method, prefill():
    the default is exactly the step loop generate() ran
    through Wave C, so every existing implementer (the CPU
    adapter, the test mock) keeps byte-identical behavior
    without defining anything new. A model with a batched
    prefill path (the GPU model, whose projections run as
    GEMMs over the whole prompt) overrides it; the override
    must return the same last hidden row the step loop would
    (same tokens out - the trait surface does not change
    observably).
    """

    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        """Run token_id at position, append to the cache
        internally, return that position's final hidden row."""
        ...

    def logits(mut self, hidden: List[Float32]) raises -> List[Float32]:
        """Finished logits for one hidden row."""
        ...

    def prefill(mut self, prompt_ids: List[Int]) raises -> List[Float32]:
        """Feed the prompt at positions 0..n-1 and return the
        last position's hidden row. Default: the per-position
        step loop (Wave B/C semantics, statement for
        statement). Models may override with a batched path
        whose per-position semantics are identical."""
        if len(prompt_ids) == 0:
            raise Error("generate_empty_prompt: prompt has no token ids")
        var hidden = self.step(prompt_ids[0], 0)
        for i in range(1, len(prompt_ids)):
            hidden = self.step(prompt_ids[i], i)
        return hidden^


trait ResidentForwardModel(ForwardModel):
    """A ForwardModel whose decode step can stay on device
    (Wave F, Lane F1-A item 1).

    step_device runs one position keeping the hidden row in
    a device buffer; hidden_device lifts a host hidden row
    (a prefill's last row) into one; logits_device finishes
    a resident row into host logits. generate_device below
    drives exactly this surface, so the decode loop's only
    per-token host crossing is the logits row the argmax
    needs. The CPU adapter does not implement this trait and
    keeps the plain generate() loop; the two loops' pick
    semantics are identical (same prefill contract, EOS
    excluded, never fed back).
    """

    def step_device(
        mut self, token_id: Int, position: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """Run token_id at position, append to the cache
        internally, return that position's final hidden row
        as a device buffer the caller owns."""
        ...

    def hidden_device(
        mut self, hidden: List[Float32]
    ) raises -> DeviceBuffer[DType.float32]:
        """Lift a host hidden row into a caller-owned device
        buffer (the prefill seam for the resident loop)."""
        ...

    def logits_device(
        mut self, var hidden: DeviceBuffer[DType.float32]
    ) raises -> List[Float32]:
        """Finished logits for a resident hidden row;
        consumes the buffer."""
        ...

    def pick_device(
        mut self,
        var hidden: DeviceBuffer[DType.float32],
        mut sampler: Sampler,
    ) raises -> Int:
        """Pick the next token for a resident hidden row
        (cycle-2 fix G116, the MOJO_ENGINE_SAMPLE_PATH=
        device surface); consumes the buffer. Default:
        exactly the standing host pick - logits_device
        crosses the row and the sampler consumes it - so
        every existing adapter is launch-for-launch
        unchanged. An adapter with a device-resident pick
        overrides this one method."""
        var row = self.logits_device(hidden^)
        return sampler.pick(row)


def generate_device[
    M: ResidentForwardModel
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    sample_path: String = "host",
) raises -> List[Int]:
    """Greedy generation on the resident seam: generate()'s
    exact loop (same refusals, same position accounting, EOS
    excluded and never fed back) with the decode steps
    running resident - prefill through the trait (its last
    row crosses to the host once, a per-REQUEST cost), then
    per generated token: step_device keeps the hidden row on
    device through every layer and logits_device brings back
    only the logits row.

    sample_path (cycle-2 fix G116, MOJO_ENGINE_SAMPLE_PATH)
    selects the pick: "host" is the standing route above;
    "device" drives the adapter's pick_device with a greedy
    Sampler (whose pick is greedy_argmax and draws nothing,
    so the token stream is the host route's). Any other
    value refuses generate_bad_sample_path."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    if sample_path != "host" and sample_path != "device":
        raise Error(
            "generate_bad_sample_path: sample_path must be host or"
            " device, got '"
            + sample_path
            + "'"
        )
    var n = len(prompt_ids)
    var hidden = model.prefill(prompt_ids)
    _ = log_debug(
        "generate.prefill",
        "prompt ids " + String(n) + " positions 0.." + String(n - 1),
    )
    var out = List[Int]()
    var hidden_dev = model.hidden_device(hidden)
    var sampler = Sampler(SamplerConfig())
    var dbg_decode = log_debug_enabled("generate.decode")
    while True:
        # The pick consumes the buffer on both routes;
        # step_device replaces it when generation continues.
        var next_id: Int
        if sample_path == "device":
            next_id = model.pick_device(hidden_dev^, sampler)
        else:
            var row = model.logits_device(hidden_dev^)
            next_id = greedy_argmax(row)
        if next_id == eos_id:
            if dbg_decode:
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
        if dbg_decode:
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
    return out^


def generate[
    M: ForwardModel
](
    mut model: M, prompt_ids: List[Int], max_tokens: Int, eos_id: Int
) raises -> List[Int]:
    """Greedy generation: prefill the prompt, then decode.

    Returns the generated ids, EOS excluded (see header).
    Stops when the pick is eos_id or max_tokens ids have
    been generated, whichever comes first.
    """
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    var n = len(prompt_ids)
    # Prefill: feed the prompt at positions 0..n-1, discarding
    # every hidden row except the last. The trait's default
    # prefill is the per-position step loop; a model with a
    # batched prefill path overrides it (same last row out).
    var hidden = model.prefill(prompt_ids)
    _ = log_debug(
        "generate.prefill",
        "prompt ids " + String(n) + " positions 0.." + String(n - 1),
    )
    var out = List[Int]()
    var dbg_decode = log_debug_enabled("generate.decode")
    while True:
        var row = model.logits(hidden)
        var next_id = greedy_argmax(row)
        if next_id == eos_id:
            if dbg_decode:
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
        if dbg_decode:
            _ = log_debug(
                "generate.decode",
                "token id "
                + String(next_id)
                + " position "
                + String(n + len(out) - 1),
            )
        if len(out) >= max_tokens:
            break
        # Feed the just-generated id back at the next
        # position: generated id k is consumed at n + k, and
        # len(out) - 1 is k for the id just appended.
        hidden = model.step(next_id, n + len(out) - 1)
    return out^


def generate_sampled[
    M: ForwardModel
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    sampler_cfg: SamplerConfig,
) raises -> List[Int]:
    """Sampled generation (Wave S1): generate()'s exact loop
    with the pick taken by a seeded Sampler built once per
    run from sampler_cfg, so a (config, prompt) pair fully
    determines the stream. Same refusals, same position
    accounting, EOS excluded and never fed back. With a
    greedy config the stream is bit-identical to
    generate()'s."""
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
    var dbg_decode = log_debug_enabled("generate.decode")
    while True:
        var row = model.logits(hidden)
        var next_id = sampler.pick(row)
        if next_id == eos_id:
            if dbg_decode:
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
        if len(out) >= max_tokens:
            break
        hidden = model.step(next_id, n + len(out) - 1)
    return out^


def generate_device_sampled[
    M: ResidentForwardModel
](
    mut model: M,
    prompt_ids: List[Int],
    max_tokens: Int,
    eos_id: Int,
    sampler_cfg: SamplerConfig,
    sample_path: String = "host",
) raises -> List[Int]:
    """Sampled generation on the resident seam (Wave S1):
    generate_device()'s exact loop with the pick taken by a
    seeded Sampler. On the standing sample_path "host" the
    pick happens on the host: logits_device returns the
    logits row and Sampler.pick consumes it. With
    sample_path "device" (cycle-2 fix G116) the run's
    Sampler is handed to the adapter's pick_device
    instead; the trait default is the host pick itself, so
    an adapter without a device pick produces the identical
    stream on both routes."""
    if len(prompt_ids) == 0:
        raise Error("generate_empty_prompt: prompt has no token ids")
    if max_tokens <= 0:
        raise Error(
            "generate_bad_max_tokens: max_tokens must be positive, got "
            + String(max_tokens)
        )
    if sample_path != "host" and sample_path != "device":
        raise Error(
            "generate_bad_sample_path: sample_path must be host or"
            " device, got '"
            + sample_path
            + "'"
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
    var dbg_decode = log_debug_enabled("generate.decode")
    while True:
        var next_id: Int
        if sample_path == "device":
            next_id = model.pick_device(hidden_dev^, sampler)
        else:
            var row = model.logits_device(hidden_dev^)
            next_id = sampler.pick(row)
        if next_id == eos_id:
            if dbg_decode:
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
        if len(out) >= max_tokens:
            break
        hidden_dev = model.step_device(next_id, n + len(out) - 1)
    return out^
