# gpu_session.mojo - Wave GPU-SPEC: the speculative
# session over the DEVICE target.
#
# GpuSpecSession is SpecSession (spec/session.mojo) with
# the target on device: the same round logic, statement
# for statement - propose, checkpoint the verify span,
# verify in ONE capturing block forward, stage the
# captures, correct (greedy prefix match or rejection
# sampling, the shared sampler_walk), rewind to the
# accepted end, commit exactly the accepted tokens - with
# every target call swapped for its device twin:
#
#   forward_block_capturing      -> forward_block_capturing_device
#   cache.checkpoint/rewind_to   -> DeviceKvCache.checkpoint/rewind_to
#   cache_position()             -> cache_position_device()
#
# The invariants are the CPU session's: stream = committed
# + pending; the draft cache holds exactly the committed
# tokens; the target device cache position equals the
# accepted end of the last verify block; the stop rule is
# inclusive. The session is generic over DraftSource
# exactly as the CPU session is; the device DFlash source
# (spec/gpu_dflash_speculator) is the first implementation.
# Wave L1-GPU: the history lookup source (spec/lookup_
# source) is the second. It needs no generalization of
# this session: the source holds no device state and runs
# no forward, it only answers propose/commit from its
# host-side history, so the same session drives it with an
# empty capture list (its note_captures keeps the trait
# default ignore). The hard binding to DFlash was never
# here; it was the runner's construction arm, and that is
# where this wave wires the second source.
#
# TWO DEVICE-ONLY FACTS, handled openly:
# - begin() chunks the prompt through the verify forward:
#   the device block forward is T-banded by the verify
#   kernel class (spec_verify_min_t..max_t), so a long
#   prompt goes through in band-sized chunks (spec_begin_
#   chunks, pure and host-tested) whose captures are
#   reassembled into the session layout. Chunked causal
#   blocks are the step loop's semantics, so the chunking
#   changes nothing the draft or the walk can observe. A
#   prompt shorter than the band's minimum never reaches
#   the forward: spec_begin_chunks refuses it by name
#   (spec_begin_chunk_band) before any forward runs,
#   because no in-band split exists for it - the device
#   path's honest edge.
# - The target's device KV checkpoint is the span
#   snapshot from gpu/device_kv.mojo; its bound discipline
#   (span must fit the smallest sliding window) is the CPU
#   checkpoint's, enforced by the same plan code family.
# - Wave P2: in GREEDY sessions the verify finish is the
#   device argmax (forward_block_capturing_argmax_device):
#   the walk consumes only per-row target argmaxes, so the
#   [T][vocab] logits block never leaves the device. The
#   device argmax equals spec_argmax_row exactly (the
#   combine is a total order with the scan's tie and NaN
#   rules; spec/gpu_argmax.mojo), so the token stream is
#   unchanged - a device-only divergence from the CPU
#   session's shape, with token identity preserved.
#   Sampled sessions keep the full-logits finish: the
#   rejection walk consumes whole distributions.
#
# Creation validation is factored into the pure
# gpu_spec_check_creation so host tests pin every refusal
# without a device. gpu_spec_route is the runner's pure
# arm choice.
#
# Refusals: the CPU session's set (spec_depth_out_of_
# range, spec_verify_t_out_of_range, spec_dflash_target_
# mismatch, spec_session_state, spec_verify_refused,
# spec_cache_out_of_sync) plus the device cache's gpu_kv_*
# names, propagated untouched. Diag: the CPU session's
# event names under spec.gpu_session / spec.round.

from std.math import isinf, isnan

from config import EngineConfig
from diag import log_debug
from telemetry import emit_span_oneshot
from kernels.verify_gemv.verify_gemv import verify_check_t
from model.gpu_model import GpuGlimmerModel
from spec.draft_source import DraftSource
from spec.sampler_walk import (
    SpecRng,
    correct_greedy,
    correct_sampled,
    spec_argmax_row,
    spec_distribution,
    spec_sample_from,
)
from spec.session import RoundOutcome, SpecStats, burst_next


def gpu_spec_route(spec_dflash: Bool, use_gpu: Bool) -> String:
    """The runner's construction arm as a pure choice:
    gpu_spec when speculation is on and the target runs on
    device, cpu_spec when speculation is on and it does
    not, plain otherwise."""
    if spec_dflash and use_gpu:
        return String("gpu_spec")
    if spec_dflash:
        return String("cpu_spec")
    return String("plain")


def lookup_spec_route(spec_lookup: Bool, use_gpu: Bool) -> String:
    """The runner's lookup arm as a pure choice, beside
    gpu_spec_route: gpu_lookup when the lookup source is
    on and the target runs on device (the host source
    drives this device session), cpu_lookup when it is on
    and the target does not, plain otherwise."""
    if spec_lookup and use_gpu:
        return String("gpu_lookup")
    if spec_lookup:
        return String("cpu_lookup")
    return String("plain")


def gpu_spec_check_creation(
    depth: Int,
    burst_min: Int,
    burst_max: Int,
    source_max_depth: Int,
    source_mode: String,
    verify_min_t: Int,
    verify_max_t: Int,
    capture_layers: List[Int],
    target_layer_count: Int,
) raises:
    """SpecSession's creation validation, verbatim, as a
    pure function of the facts: depth inside the burst
    range and the source's own depth, the verify block
    (depth + 1) inside the small-T kernel class range,
    capture layers inside the target stack."""
    if depth < burst_min or depth > burst_max:
        raise Error(
            "spec_depth_out_of_range: depth "
            + String(depth)
            + " outside the burst range ["
            + String(burst_min)
            + ", "
            + String(burst_max)
            + "]"
        )
    if depth > source_max_depth:
        raise Error(
            "spec_depth_out_of_range: depth "
            + String(depth)
            + " exceeds the "
            + source_mode
            + " source's maximum "
            + String(source_max_depth)
        )
    _ = verify_check_t(depth + 1, verify_min_t, verify_max_t)
    for i in range(len(capture_layers)):
        if capture_layers[i] < 0 or capture_layers[i] >= target_layer_count:
            raise Error(
                "spec_dflash_target_mismatch: capture layer "
                + String(capture_layers[i])
                + " outside the target stack of "
                + String(target_layer_count)
            )


def spec_begin_chunks(
    prompt_len: Int, min_t: Int, max_t: Int
) raises -> List[Int]:
    """Split a prompt length into verify-band chunks for
    begin(), computed arithmetically before any forward
    runs (cycle-1 fix T7): n_chunks = ceil(prompt_len /
    max_t); sizes differ by at most one, larger first, so
    every chunk is inside [min_t, max_t] - or the split
    refuses by name (spec_begin_chunk_band) when no
    in-band split exists (the smallest size, prompt_len
    // n_chunks, is below min_t). The greedy split this
    replaces could emit an out-of-band trailing chunk
    (only a remainder of 1 was rebalanced), and begin()
    discovered it only after earlier chunks had already
    advanced the device cache. An empty prompt splits to
    no chunks; begin() refuses it by name itself."""
    var chunks = List[Int]()
    if prompt_len <= 0:
        return chunks^
    if max_t < 1 or min_t < 1 or min_t > max_t:
        raise Error(
            "spec_begin_chunk_band: verify band ["
            + String(min_t)
            + ", "
            + String(max_t)
            + "] is not a usable band"
        )
    var n_chunks = (prompt_len + max_t - 1) // max_t
    var base = prompt_len // n_chunks
    if base < min_t:
        raise Error(
            "spec_begin_chunk_band: prompt of "
            + String(prompt_len)
            + " cannot split into the verify band ["
            + String(min_t)
            + ", "
            + String(max_t)
            + "]: smallest chunk would be "
            + String(base)
        )
    var rem = prompt_len % n_chunks
    for i in range(n_chunks):
        if i < rem:
            chunks.append(base + 1)
        else:
            chunks.append(base)
    return chunks^


struct GpuSpecSession[S: DraftSource](Movable):
    var target: GpuGlimmerModel
    var source: Self.S
    var capture_layers: List[Int]
    var depth: Int
    var burst_min: Int
    var burst_max: Int
    var verify_min_t: Int
    var verify_max_t: Int
    var temperature: Float32
    var top_p: Float32
    var rng: SpecRng
    var pending: Int
    var begun: Bool
    var ended: Bool
    var stats: SpecStats

    def __init__(
        out self,
        var target: GpuGlimmerModel,
        var source: Self.S,
        capture_layers: List[Int],
        depth: Int,
        burst_min: Int,
        burst_max: Int,
        verify_min_t: Int,
        verify_max_t: Int,
        temperature: Float32,
        top_p: Float32,
        seed: UInt64,
    ) raises:
        gpu_spec_check_creation(
            depth,
            burst_min,
            burst_max,
            source.max_depth(),
            source.mode_name(),
            verify_min_t,
            verify_max_t,
            capture_layers,
            target.cpu.cfg.layers,
        )
        # Cycle-2 fix G104: same temperature / top_p
        # validation as the CPU session (see session.mojo).
        if (
            isnan(Float64(temperature))
            or isinf(Float64(temperature))
            or temperature < Float32(0.0)
        ):
            raise Error(
                "spec_sampler_contract: session temperature "
                + String(temperature)
                + " is not a finite value >= 0"
            )
        if (
            isnan(Float64(top_p))
            or isinf(Float64(top_p))
            or top_p <= Float32(0.0)
            or top_p > Float32(1.0)
        ):
            raise Error(
                "spec_sampler_contract: session top_p "
                + String(top_p)
                + " is outside (0, 1]"
            )
        self.target = target^
        self.source = source^
        self.capture_layers = capture_layers.copy()
        self.depth = depth
        self.burst_min = burst_min
        self.burst_max = burst_max
        self.verify_min_t = verify_min_t
        self.verify_max_t = verify_max_t
        self.temperature = temperature
        self.top_p = top_p
        self.rng = SpecRng(seed)
        self.pending = 0
        self.begun = False
        self.ended = False
        self.stats = SpecStats()

    @staticmethod
    def from_engine_config(
        var target: GpuGlimmerModel,
        var source: Self.S,
        capture_layers: List[Int],
        engine: EngineConfig,
        temperature: Float32 = 0.0,
        top_p: Float32 = 1.0,
        seed: UInt64 = 0,
    ) raises -> Self:
        return Self(
            target^,
            source^,
            capture_layers,
            engine.spec.depth,
            engine.spec.burst_min,
            engine.spec.burst_max,
            engine.spec.verify_min_t,
            engine.spec.verify_max_t,
            temperature,
            top_p,
            seed,
        )

    def _greedy(self) -> Bool:
        return self.temperature <= Float32(0.0)

    def _draw(mut self, logits: List[Float32], start: Int) raises -> Int:
        if self._greedy():
            return spec_argmax_row(logits, start, self.target.cpu.cfg.vocab)
        var dist = spec_distribution(
            logits,
            start,
            self.target.cpu.cfg.vocab,
            self.temperature,
            self.top_p,
        )
        return spec_sample_from(dist, self.rng.next_f64())

    def begin(mut self, prompt: List[Int]) raises:
        """Prefill the prompt through the capturing device
        forward (chunked to the verify band, see the module
        header), stage + commit it into the draft, and draw
        the first pending token."""
        if self.begun:
            raise Error("spec_session_state: begin called twice")
        if len(prompt) == 0:
            raise Error("spec_session_state: begin with an empty prompt")
        var chunks = spec_begin_chunks(
            len(prompt), self.verify_min_t, self.verify_max_t
        )
        var n_layers = len(self.capture_layers)
        var hidden = self.target.cpu.cfg.hidden
        var captures = List[Float32](
            capacity=n_layers * len(prompt) * hidden
        )
        captures.resize(n_layers * len(prompt) * hidden, Float32(0.0))
        var last_logits = List[Float32]()
        var last_argmax = List[Int]()
        var last_len = 0
        var off = 0
        for ci in range(len(chunks)):
            var part = List[Int](capacity=chunks[ci])
            for i in range(chunks[ci]):
                part.append(prompt[off + i])
            var part_captures: List[Float32]
            if self._greedy():
                var got_a = self.target.forward_block_capturing_argmax_device(
                    part,
                    self.capture_layers,
                    self.verify_min_t,
                    self.verify_max_t,
                )
                last_argmax = got_a[0].copy()
                part_captures = got_a[1].copy()
            else:
                var got = self.target.forward_block_capturing_device(
                    part,
                    self.capture_layers,
                    self.verify_min_t,
                    self.verify_max_t,
                )
                last_logits = got[0].copy()
                part_captures = got[1].copy()
            if len(part_captures) != n_layers * chunks[ci] * hidden:
                raise Error(
                    "spec_dflash_conditioning_width: begin chunk captures have "
                    + String(len(part_captures))
                    + " floats, expected layers * chunk * hidden = "
                    + String(n_layers * chunks[ci] * hidden)
                )
            for li in range(n_layers):
                var dst = (li * len(prompt) + off) * hidden
                var src = li * chunks[ci] * hidden
                for j in range(chunks[ci] * hidden):
                    captures[dst + j] = part_captures[src + j]
            last_len = chunks[ci]
            off += chunks[ci]
        var first_pending: Int
        if self._greedy():
            # The pending draw is the last chunk's last-row
            # argmax, computed on device (Wave P2).
            if len(last_argmax) != last_len:
                raise Error(
                    "spec_argmax_bad_shape: begin argmax finish returned "
                    + String(len(last_argmax))
                    + " rows for a final chunk of "
                    + String(last_len)
                )
            first_pending = last_argmax[last_len - 1]
        else:
            var vocab = self.target.cpu.cfg.vocab
            first_pending = self._draw(last_logits, (last_len - 1) * vocab)
        self.source.note_captures(0, captures, len(prompt))
        self.source.commit(prompt)
        self.pending = first_pending
        self.begun = True
        _ = emit_span_oneshot("begin")
        _ = emit_span_oneshot("spec_begin_chunks")
        _ = log_debug(
            "spec.gpu_session.begin",
            "prompt=" + String(len(prompt)) + " pending=" + String(self.pending),
        )

    def round(
        mut self, cap: Int, stop_tokens: List[Int]
    ) raises -> RoundOutcome:
        """One draft-verify round on device: SpecSession.
        round with the device checkpoint/verify/rewind
        calls (see the module header)."""
        if not self.begun or self.ended:
            raise Error("spec_session_state: round outside a live session")
        var base = self.target.cache_position_device()
        var n = self.depth
        if n > self.source.max_depth():
            n = self.source.max_depth()
        if cap >= 0 and n > cap:
            n = cap
        _ = emit_span_oneshot("round")
        _ = log_debug(
            "spec.round.begin",
            "base=" + String(base) + " depth=" + String(n),
        )
        var proposal: List[Int]
        var proposal_dists: List[Float32]
        if self._greedy():
            proposal = self.source.propose_block(self.pending, n)
            proposal_dists = List[Float32]()
        else:
            var got = self.source.propose_sampled(
                self.pending, n, self.temperature, self.rng
            )
            proposal = got[0].copy()
            proposal_dists = got[1].copy()
        _ = log_debug(
            "spec.propose.end",
            "proposed=" + String(len(proposal)),
        )
        var cp = self.target.kv_checkpoint_session(
            len(proposal) + 1
        )
        var verify_tokens = List[Int]()
        verify_tokens.append(self.pending)
        for i in range(len(proposal)):
            verify_tokens.append(proposal[i])
        var logits: List[Float32]
        var targets: List[Int]
        var captures: List[Float32]
        try:
            if self._greedy():
                var got_a = self.target.forward_block_capturing_argmax_device(
                    verify_tokens,
                    self.capture_layers,
                    self.verify_min_t,
                    self.verify_max_t,
                )
                targets = got_a[0].copy()
                captures = got_a[1].copy()
                logits = List[Float32]()
            else:
                var got = self.target.forward_block_capturing_device(
                    verify_tokens,
                    self.capture_layers,
                    self.verify_min_t,
                    self.verify_max_t,
                )
                logits = got[0].copy()
                captures = got[1].copy()
                targets = List[Int]()
        except e:
            self.target.kv_rewind_session(cp, base)
            self.target.kv_release_session_checkpoint(cp)
            raise Error("spec_verify_refused: " + String(e))
        _ = log_debug(
            "spec.verify.end",
            "tokens=" + String(len(verify_tokens)),
        )
        try:
            self.source.note_captures(base, captures, len(verify_tokens))
        except e:
            self.target.kv_rewind_session(cp, base)
            self.target.kv_release_session_checkpoint(cp)
            raise Error("spec_verify_refused: " + String(e))
        var walk_token: Int
        var accepted: Int
        var first_rejection: Int
        try:
            var vocab = self.target.cpu.cfg.vocab
            if self._greedy():
                # targets came from the device argmax finish
                # (Wave P2): the same per-row winners
                # spec_argmax_row would read off the logits,
                # without the logits leaving the device.
                var walk = correct_greedy(targets, proposal)
                accepted = walk.accepted
                first_rejection = walk.first_rejection
                walk_token = walk.token
            else:
                var target_dists = List[Float32]()
                for i in range(len(verify_tokens)):
                    var row = spec_distribution(
                        logits, i * vocab, vocab, self.temperature, self.top_p
                    )
                    for j in range(len(row)):
                        target_dists.append(row[j])
                var walk = correct_sampled(
                    target_dists, proposal_dists, vocab, proposal, self.rng
                )
                accepted = walk.accepted
                first_rejection = walk.first_rejection
                walk_token = walk.token
        except e:
            self.target.kv_rewind_session(cp, base)
            self.target.kv_release_session_checkpoint(cp)
            self.source.discard_staged()
            raise e
        # Cycle-2 fix G165 (site 1 twin): the grown-depth
        # verify check runs BEFORE the rewind and commit
        # below, not after them (the cycle-1 fix L23
        # placement ran it at the tail, after the session
        # had advanced): a refusal here - reachable when
        # burst_max == verify_max_t - restores the cache
        # to the round's base, releases the checkpoint,
        # and propagates, leaving the draft, the stats,
        # and the depth exactly as the round found them.
        var next_depth = burst_next(
            self.depth,
            first_rejection < 0,
            first_rejection,
            self.burst_min,
            self.burst_max,
        )
        try:
            _ = verify_check_t(
                next_depth + 1, self.verify_min_t, self.verify_max_t
            )
        except e:
            self.target.kv_rewind_session(cp, base)
            self.target.kv_release_session_checkpoint(cp)
            self.source.discard_staged()
            raise e
        var keep = base + 1 + accepted
        self.target.kv_rewind_session(cp, keep)
        self.target.kv_release_session_checkpoint(cp)
        _ = log_debug(
            "spec.cache.rewind",
            "from="
            + String(base + len(verify_tokens))
            + " to="
            + String(keep),
        )
        if self.target.cache_position_device() != keep:
            raise Error(
                "spec_cache_out_of_sync: cache at "
                + String(self.target.cache_position_device())
                + " after rewind, expected "
                + String(keep)
            )
        var committed = List[Int]()
        for i in range(1 + accepted):
            committed.append(verify_tokens[i])
        self.source.commit(committed)
        _ = log_debug(
            "spec.cache.commit",
            "tokens=" + String(len(committed)),
        )
        var emitted = List[Int]()
        for i in range(accepted):
            emitted.append(proposal[i])
        emitted.append(walk_token)
        var stopped = False
        var cut = len(emitted)
        for i in range(len(emitted)):
            for s in range(len(stop_tokens)):
                if emitted[i] == stop_tokens[s]:
                    cut = i + 1
                    stopped = True
                    break
            if stopped:
                break
        if stopped:
            var trimmed = List[Int]()
            for i in range(cut):
                trimmed.append(emitted[i])
            emitted = trimmed^
            self.ended = True
        self.pending = walk_token
        self.stats.rounds += 1
        self.stats.proposed += len(proposal)
        self.stats.accepted += accepted
        if first_rejection >= 0:
            self.stats.rejections += 1
        if accepted < len(proposal):
            self.stats.rollbacks += 1
        self.stats.tokens_emitted += len(emitted)
        # Cycle-1 fix L23: creation checks the verify
        # band for the initial depth; the grown depth was
        # never re-checked, so a burst could push the
        # verify width past the priced band mid-session.
        # The same check (verify_check_t, refusing
        # spec_verify_t_out_of_range) runs on the
        # candidate depth before it is committed - since
        # cycle-2 fix G165 (site 1 twin) it runs before
        # the rewind, above; only the assignment remains
        # here.
        self.depth = next_depth
        _ = log_debug(
            "spec.round.accept",
            "accepted="
            + String(accepted)
            + "/"
            + String(len(proposal))
            + " next_depth="
            + String(self.depth),
        )
        return RoundOutcome(
            emitted^,
            len(proposal),
            accepted,
            first_rejection,
            keep,
            stopped,
        )

    def generate(
        mut self, max_new_tokens: Int, stop_tokens: List[Int]
    ) raises -> List[Int]:
        """Drive rounds until the token budget is spent or
        a stop token lands: SpecSession.generate, verbatim
        (the stream starts with the pending token; a stop
        token is included)."""
        if not self.begun:
            raise Error("spec_session_state: generate before begin")
        var stream = List[Int]()
        if max_new_tokens <= 0:
            return stream^
        stream.append(self.pending)
        self.stats.tokens_emitted += 1
        for s in range(len(stop_tokens)):
            if self.pending == stop_tokens[s]:
                self.ended = True
                return stream^
        while len(stream) < max_new_tokens and not self.ended:
            var cap = max_new_tokens - len(stream) - 1
            var outcome = self.round(cap, stop_tokens)
            for i in range(len(outcome.emitted)):
                stream.append(outcome.emitted[i])
        return stream^
