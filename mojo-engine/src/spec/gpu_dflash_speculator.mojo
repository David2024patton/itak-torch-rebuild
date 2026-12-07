# gpu_dflash_speculator.mojo - Wave GPU-SPEC: the DFlash
# DraftSource ON DEVICE.
#
# DeviceDflashSpeculator is DflashSpeculator
# (spec/dflash_speculator.mojo) with the draft model
# replaced by its device twin: same staging discipline
# (captures staged on host by note_captures, commit
# injects exactly the newly committed positions, the
# stage is consumed either way), same row semantics
# (block row k is the distribution for block position
# k + 1), same pairing validation at open. It implements
# the SAME DraftSource trait, so the session machinery
# above it does not learn which side of the device line
# the draft runs on.
#
# The speculator owns its GpuRuntime: the device draft
# model is self-contained in that context (its resolved
# embedding and head upload beside its weights), and the
# session passes only host data between the draft context
# and the target context. The runtime's budget cap is a
# construction parameter; the total device bytes
# (dflash_device_total_bytes, pure) are reserved against
# it BEFORE the build allocates, and an over-cap build
# refuses spec_dflash_device_budget by name.
#
# Refusals: spec_draft_not_loaded, spec_dflash_target_
# mismatch, spec_dflash_device_budget, spec_session_state,
# spec_dflash_conditioning_width, plus the device model's
# own spec_dflash_* / gpu_* names, propagated untouched.
# Diag: the CPU speculator's event names under
# spec.gpu_dflash.

from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import GPU_SCRATCH_ENVELOPE_BYTES, GpuRuntime
from model.model import GlimmerModel, TensorSlot
from spec.dflash_config import DflashConfig
from spec.dflash_model import DflashModel
from spec.draft_source import DraftSource
from spec.gpu_dflash_cache import dflash_device_cache_bytes
from spec.gpu_dflash_model import DeviceDflashModel
from spec.sampler_walk import SpecRng, spec_distribution, spec_sample_from


def _slot_bytes(slot: TensorSlot) -> Int:
    """One CPU slot's device footprint: its raw bytes when
    the loader kept them, else its F32 values."""
    if len(slot.bytes) > 0:
        return len(slot.bytes)
    return len(slot.values) * 4


def dflash_device_total_bytes(cpu: DflashModel, cache_capacity: Int) -> Int:
    """The draft's whole device footprint at a cache
    capacity: every slot (fc, resolved embedding and
    output, all layer slots), every norm's values, and the
    device cache. Pure; the open path reserves exactly
    this before allocating."""
    var total = _slot_bytes(cpu.fc) + _slot_bytes(cpu.embd) + _slot_bytes(
        cpu.output
    )
    total += len(cpu.enc_output_norm) * 4 + len(cpu.output_norm) * 4
    for i in range(len(cpu.layer_weights)):
        total += _slot_bytes(cpu.layer_weights[i])
    for layer in range(cpu.cfg.block_count):
        if cpu.has_post_attn[layer]:
            total += len(cpu.post_attn_norms[layer]) * 4
        if cpu.has_post_ffw[layer]:
            total += len(cpu.post_ffw_norms[layer]) * 4
    total += dflash_device_cache_bytes(cpu.cfg, cache_capacity)
    return total


struct DeviceDflashSpeculator(DraftSource, Movable):
    var rt: GpuRuntime
    var model: DeviceDflashModel
    var staged: List[Float32]
    var staged_from: Int
    var staged_rows: Int

    def __init__(out self, var rt: GpuRuntime, var model: DeviceDflashModel):
        self.rt = rt^
        self.model = model^
        self.staged = List[Float32]()
        self.staged_from = -1
        self.staged_rows = 0

    @staticmethod
    def open_device(
        draft_path: String,
        target: GlimmerModel,
        cache_capacity: Int,
        budget_cap_bytes: Int,
        wmma: Bool = False,
    ) raises -> DeviceDflashSpeculator:
        """Build a device speculator from a draft file and
        the target it borrows from: the CPU open's pairing
        validation, then the byte ledger against the
        budget cap, then the device build in a fresh
        runtime whose cap is the construction parameter.
        wmma is the engine's prefill WMMA flag, threaded
        to the device model's block projections."""
        if draft_path == "":
            raise Error(
                "spec_draft_not_loaded: speculation was"
                " requested but no draft path is configured"
                " (MOJO_ENGINE_SPEC_DRAFT_PATH)"
            )
        var cpu_model = DflashModel.open(
            draft_path, target.embd.copy(), target.output.copy()
        )
        if cpu_model.cfg.vocab_size != target.cfg.vocab:
            raise Error(
                "spec_dflash_target_mismatch: vocab_size - target has "
                + String(target.cfg.vocab)
                + ", draft has "
                + String(cpu_model.cfg.vocab_size)
            )
        for i in range(len(cpu_model.cfg.target_layers)):
            var layer = cpu_model.cfg.target_layers[i]
            if layer < 0 or layer >= target.cfg.layers:
                raise Error(
                    "spec_dflash_target_mismatch: target_layer -"
                    " target has "
                    + String(target.cfg.layers)
                    + " layers, draft names layer "
                    + String(layer)
                )
        if cpu_model.cfg.hidden != target.cfg.hidden:
            raise Error(
                "spec_dflash_target_mismatch: hidden - target has "
                + String(target.cfg.hidden)
                + ", draft has "
                + String(cpu_model.cfg.hidden)
                + " (the borrowed embedding requires equality)"
            )
        if cpu_model.target_hidden != target.cfg.hidden:
            raise Error(
                "spec_dflash_target_mismatch: conditioning"
                " target_hidden - fc implies "
                + String(cpu_model.target_hidden)
                + ", target hidden is "
                + String(target.cfg.hidden)
            )
        # Cycle-1 fix L24: an over-long request refuses
        # by name instead of silently clamping to the
        # draft's context length - the clamp made the
        # device cache build's own
        # spec_dflash_sequence_too_long refusal
        # unreachable and ran the session against a
        # smaller cache than the caller asked for.
        if cache_capacity > cpu_model.cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: requested cache"
                " capacity "
                + String(cache_capacity)
                + " exceeds the draft context_length "
                + String(cpu_model.cfg.context_length)
            )
        var capacity = cache_capacity
        var total_bytes = dflash_device_total_bytes(cpu_model, capacity)
        if total_bytes + GPU_SCRATCH_ENVELOPE_BYTES > budget_cap_bytes:
            raise Error(
                "spec_dflash_device_budget: the draft needs "
                + String(total_bytes)
                + " device bytes plus the "
                + String(GPU_SCRATCH_ENVELOPE_BYTES)
                + " scratch envelope, over the budget cap "
                + String(budget_cap_bytes)
            )
        var rt = GpuRuntime.create(budget_cap_bytes)
        var cache_bytes = dflash_device_cache_bytes(cpu_model.cfg, capacity)
        rt.reserve_weights(total_bytes - cache_bytes)
        rt.reserve_kv(cache_bytes)
        var model = DeviceDflashModel.build(rt, cpu_model^, capacity, wmma)
        _ = emit_span_oneshot("device speculator")
        _ = emit_span_oneshot("device speculator")
        _ = log_debug(
            "spec.gpu_dflash",
            "device speculator built: bytes="
            + String(total_bytes)
            + " capacity="
            + String(capacity),
        )
        return DeviceDflashSpeculator(rt^, model^)

    def config(self) -> DflashConfig:
        return self.model.cpu.cfg.copy()

    def mode_name(self) -> String:
        return String("dflash")

    def max_depth(self) -> Int:
        return self.model.cpu.cfg.max_drafts()

    def committed_len(self) -> Int:
        return self.model.cache.len()

    def _forward_logits(mut self, pending: Int) raises -> List[Float32]:
        var block = self.model.cpu.noise_block(pending)
        return self.model.forward_block_device(
            self.rt, block, self.model.cache.len()
        )

    def _forward_argmax(mut self, pending: Int) raises -> List[Int]:
        """The greedy propose's forward: per-row argmax
        computed on device (Wave P2). Row k + 1 of the
        result is the draft token for block position
        k + 1 - the same row semantics the logits path
        argmaxed on host, with no [rows][vocab] download.
        """
        var block = self.model.cpu.noise_block(pending)
        return self.model.forward_block_argmax_device(
            self.rt, block, self.model.cache.len()
        )

    def propose_block(
        mut self, pending: Int, n: Int
    ) raises -> List[Int]:
        var want = n
        if want > self.max_depth():
            want = self.max_depth()
        if want < 0:
            want = 0
        var argmaxes = self._forward_argmax(pending)
        if len(argmaxes) < want + 1:
            raise Error(
                "spec_argmax_bad_shape: draft argmax finish returned "
                + String(len(argmaxes))
                + " rows, propose needs "
                + String(want + 1)
                + " (anchor row plus one per draft token)"
            )
        var tokens = List[Int](capacity=want)
        for k in range(want):
            tokens.append(argmaxes[k + 1])
        _ = emit_span_oneshot("propose_block")
        _ = log_debug(
            "spec.gpu_dflash.propose",
            "pending="
            + String(pending)
            + " proposed="
            + String(len(tokens))
            + " committed="
            + String(self.model.cache.len()),
        )
        return tokens^

    def propose_sampled(
        mut self, pending: Int, n: Int, temperature: Float32, mut rng: SpecRng
    ) raises -> Tuple[List[Int], List[Float32]]:
        var want = n
        if want > self.max_depth():
            want = self.max_depth()
        if want < 0:
            want = 0
        var logits = self._forward_logits(pending)
        var vocab = self.model.cpu.cfg.vocab_size
        var tokens = List[Int](capacity=want)
        var dists = List[Float32]()
        for k in range(want):
            var dist = spec_distribution(
                logits, (k + 1) * vocab, vocab, temperature, Float32(1.0)
            )
            tokens.append(spec_sample_from(dist, rng.next_f64()))
            for i in range(len(dist)):
                dists.append(dist[i])
        return (tokens^, dists^)

    def note_captures(
        mut self,
        base_position: Int,
        captures: List[Float32],
        rows: Int,
    ) raises:
        """The CPU speculator's staging, verbatim: captures
        arrive flat [layers][rows][target_hidden] in
        target_layers order; the stage is stored per
        position as the concatenated conditioning row."""
        if self.staged_from != -1:
            raise Error(
                "spec_session_state: captures staged twice"
                " without a commit between them"
            )
        if rows == 0:
            return
        var n_layers = len(self.model.cpu.cfg.target_layers)
        var th = self.model.cpu.target_hidden
        var width = self.model.cpu.conditioning_width
        if len(captures) != n_layers * rows * th:
            raise Error(
                "spec_dflash_conditioning_width: captures have "
                + String(len(captures))
                + " floats, expected layers * rows * target_hidden = "
                + String(n_layers * rows * th)
            )
        var staged = List[Float32](capacity=rows * width)
        for r in range(rows):
            for layer in range(n_layers):
                var src = (layer * rows + r) * th
                for j in range(th):
                    staged.append(captures[src + j])
        self.staged = staged^
        self.staged_from = base_position
        self.staged_rows = rows
        _ = emit_span_oneshot("staged")
        _ = log_debug(
            "spec.gpu_dflash.stage",
            "staged rows="
            + String(rows)
            + " from="
            + String(base_position)
            + " width="
            + String(width),
        )

    def discard_staged(mut self) raises:
        self.staged = List[Float32]()
        self.staged_from = -1
        self.staged_rows = 0

    def commit(mut self, tokens: List[Int]) raises:
        """The CPU speculator's commit, verbatim except the
        injection runs on device: inject the staged rows
        for exactly the newly committed tokens."""
        var from_pos = self.model.cache.len()
        if len(tokens) == 0:
            self.staged = List[Float32]()
            self.staged_from = -1
            self.staged_rows = 0
            return
        if self.staged_from == -1:
            raise Error(
                "spec_session_state: draft commit of "
                + String(len(tokens))
                + " tokens at position "
                + String(from_pos)
                + " has no staged captures"
            )
        if self.staged_from != from_pos or self.staged_rows < len(tokens):
            raise Error(
                "spec_session_state: draft commit at position "
                + String(from_pos)
                + " needs "
                + String(len(tokens))
                + " staged rows from "
                + String(from_pos)
                + ", stage holds "
                + String(self.staged_rows)
                + " rows from "
                + String(self.staged_from)
            )
        var width = self.model.cpu.conditioning_width
        var features = List[Float32](capacity=len(tokens) * width)
        for i in range(len(tokens)):
            for j in range(width):
                features.append(self.staged[i * width + j])
        var positions = List[Int](capacity=len(tokens))
        for i in range(len(tokens)):
            positions.append(from_pos + i)
        self.staged = List[Float32]()
        self.staged_from = -1
        self.staged_rows = 0
        self.model.inject_device(self.rt, features, positions)
        _ = emit_span_oneshot("commit")
        _ = log_debug(
            "spec.gpu_dflash.commit",
            "committed="
            + String(len(tokens))
            + " cache_len="
            + String(self.model.cache.len()),
        )
