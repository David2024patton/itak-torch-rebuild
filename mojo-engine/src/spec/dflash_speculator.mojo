# dflash_speculator.mojo - the DFlash DraftSource
# (Wave PL-SPEC).
#
# Mirror of crates/itak-spec/src/speculator.rs's
# DflashSpeculator (CPU arm): the draft model, its private
# cache, and the staging area for captured conditioning
# rows, behind the DraftSource trait (spec/draft_source).
#
# Draft sync contract (itak-spec Section 4 step 7, settled
# Q1/Q2 there): the draft's cache holds exactly the
# committed positions 0..len. Captures from a target forward
# are staged by note_captures keyed to their absolute
# positions; commit() injects the staged rows for exactly
# the newly committed positions and drops the rest of the
# stage. The draft cache is never checkpointed by the
# target's machinery; this staging is its whole rollback
# story, and it is exact because a position's conditioning
# row depends only on the committed prefix that produced it.
#
# Row semantics (settled by the Rust E3 run): block row k is
# the draft distribution for the draft token at block
# position k + 1, with the anchor (pending) at block
# position 0; propose reads rows 1..=want.
#
# Named refusals: spec_session_state (staging/commit
# discipline, the Rust SessionState mirror),
# spec_dflash_target_mismatch (draft vs target geometry at
# build), plus the model's own spec_dflash_* refusals,
# propagated untouched.

from diag import log_debug
from telemetry import emit_span_oneshot
from model.model import GlimmerModel
from spec.dflash_config import DflashConfig
from spec.dflash_model import DflashModel
from spec.dflash_cache import DflashCache
from spec.draft_source import DraftSource
from spec.sampler_walk import (
    SpecRng,
    spec_argmax_row,
    spec_distribution,
    spec_sample_from,
)


struct DflashSpeculator(DraftSource, Movable):
    var model: DflashModel
    var cache: DflashCache
    var staged: List[Float32]
    var staged_from: Int
    var staged_rows: Int

    def __init__(out self, var model: DflashModel):
        self.cache = DflashCache(
            model.cfg.block_count,
            model.cfg.k_width(),
            model.cfg.v_width(),
        )
        self.model = model^
        self.staged = List[Float32]()
        self.staged_from = -1
        self.staged_rows = 0

    @staticmethod
    def open(draft_path: String, target: GlimmerModel) raises -> DflashSpeculator:
        """Build a speculator from a draft file and the
        target it borrows from, validating the pairing up
        front (the itak-spec session-creation discipline):
        vocabularies must agree, every target layer must
        exist on the target, and the draft hidden must equal
        the target hidden (the borrowed embedding rows feed
        the draft layers directly)."""
        if draft_path == "":
            raise Error(
                "spec_draft_not_loaded: speculation was"
                " requested but no draft path is configured"
                " (MOJO_ENGINE_SPEC_DRAFT_PATH)"
            )
        var model = DflashModel.open(
            draft_path, target.embd.copy(), target.output.copy()
        )
        if model.cfg.vocab_size != target.cfg.vocab:
            raise Error(
                "spec_dflash_target_mismatch: vocab_size - target has "
                + String(target.cfg.vocab)
                + ", draft has "
                + String(model.cfg.vocab_size)
            )
        for i in range(len(model.cfg.target_layers)):
            var layer = model.cfg.target_layers[i]
            if layer < 0 or layer >= target.cfg.layers:
                raise Error(
                    "spec_dflash_target_mismatch: target_layer -"
                    " target has "
                    + String(target.cfg.layers)
                    + " layers, draft names layer "
                    + String(layer)
                )
        if model.cfg.hidden != target.cfg.hidden:
            raise Error(
                "spec_dflash_target_mismatch: hidden - target has "
                + String(target.cfg.hidden)
                + ", draft has "
                + String(model.cfg.hidden)
                + " (the borrowed embedding requires equality)"
            )
        if model.target_hidden != target.cfg.hidden:
            raise Error(
                "spec_dflash_target_mismatch: conditioning"
                " target_hidden - fc implies "
                + String(model.target_hidden)
                + ", target hidden is "
                + String(target.cfg.hidden)
            )
        _ = emit_span_oneshot("open")
        _ = log_debug(
            "spec.dflash",
            "speculator built: block_size="
            + String(model.cfg.block_size)
            + " conditioning_width="
            + String(model.conditioning_width),
        )
        return DflashSpeculator(model^)

    def config(self) -> DflashConfig:
        return self.model.cfg.copy()

    def mode_name(self) -> String:
        return String("dflash")

    def max_depth(self) -> Int:
        return self.model.cfg.max_drafts()

    def committed_len(self) -> Int:
        return self.cache.len()

    def _forward_logits(self, pending: Int) raises -> List[Float32]:
        var block = self.model.noise_block(pending)
        return self.model.forward_block(
            self.cache, block, self.cache.len()
        )

    def propose_block(
        mut self, pending: Int, n: Int
    ) raises -> List[Int]:
        var want = n
        if want > self.max_depth():
            want = self.max_depth()
        if want < 0:
            want = 0
        # The block always runs whole (its attention is
        # non-causal; a truncated block would change the
        # earlier rows' distributions) - the caller slices.
        var logits = self._forward_logits(pending)
        var vocab = self.model.cfg.vocab_size
        var tokens = List[Int](capacity=want)
        for k in range(want):
            tokens.append(spec_argmax_row(logits, (k + 1) * vocab, vocab))
        _ = emit_span_oneshot("propose_block")
        _ = log_debug(
            "spec.dflash.propose",
            "pending="
            + String(pending)
            + " proposed="
            + String(len(tokens))
            + " committed="
            + String(self.cache.len()),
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
        var vocab = self.model.cfg.vocab_size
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
        """Stage captured rows for the next commit. Captures
        arrive flat [layers][rows][target_hidden] in
        target_layers order; the stage is stored per position
        as the concatenated conditioning row
        [rows][conditioning_width], the layout inject()
        consumes."""
        if self.staged_from != -1:
            raise Error(
                "spec_session_state: captures staged twice"
                " without a commit between them"
            )
        if rows == 0:
            return
        var n_layers = len(self.model.cfg.target_layers)
        var th = self.model.target_hidden
        var width = self.model.conditioning_width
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
            "spec.dflash.stage",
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
        """Inject the staged rows for exactly the newly
        committed tokens (see the module header)."""
        var from_pos = self.cache.len()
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
        var width = self.model.conditioning_width
        var features = List[Float32](capacity=len(tokens) * width)
        for i in range(len(tokens)):
            for j in range(width):
                features.append(self.staged[i * width + j])
        var positions = List[Int](capacity=len(tokens))
        for i in range(len(tokens)):
            positions.append(from_pos + i)
        # The stage is consumed either way: a failed
        # injection leaves the draft desynced, which the
        # session surfaces as a refusal rather than retrying
        # against stale rows.
        self.staged = List[Float32]()
        self.staged_from = -1
        self.staged_rows = 0
        self.model.inject(self.cache, features, positions)
        _ = emit_span_oneshot("commit")
        _ = log_debug(
            "spec.dflash.commit",
            "committed="
            + String(len(tokens))
            + " cache_len="
            + String(self.cache.len()),
        )
