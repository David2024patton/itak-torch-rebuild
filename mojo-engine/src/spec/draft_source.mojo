# draft_source.mojo - the DraftSource seam (Wave PL-SPEC).
#
# telemetry is emitted by implementations (the draft
# sources and the session that drives them), not by
# this declaration module (cycle-2 fix G078).
#
# The drafting side of the speculative loop sits behind ONE
# trait, shaped after crates/itak-spec's Speculator trait +
# the session's DraftSource dispatch (which already carries
# two sources there: DflashSpeculator and NgramProposer).
# The session (spec/session.mojo) is generic over this trait
# and never learns which drafter it runs; every source owns
# its own state and answers the same five questions:
#
#   mode_name()      which drafting mode this source is
#   max_depth()      the most tokens one block can propose
#   propose_block()  up to n greedy draft tokens after the
#                    pending (last emitted) token
#   propose_sampled()  the sampled arm: tokens drawn from the
#                    source's per-position distributions at a
#                    temperature, PLUS the flat [n][vocab]
#                    distributions the correction walk divides
#                    by (greedy proposals need no dists)
#   note_captures()  hand the source the target layer-input
#                    rows a forward just captured, tagged by
#                    absolute base position. DEFAULT: ignore
#                    (sources that condition on tokens only).
#                    DFlash overrides: it stages the rows for
#                    commit(). Captures arrive flat:
#                    [layers][rows][target_hidden], layers in
#                    the source's own conditioning order.
#   commit()         tell the source exactly these tokens
#                    were committed, in order, so its state
#                    equals having processed exactly the
#                    committed sequence
#   committed_len()  how many committed positions the
#                    source's state currently holds
#
# HOW MEDUSA PLUGS IN LATER (the seam's design constraint,
# stated once here): a Medusa source is a heads artifact on
# the TARGET model - no separate draft file, no conditioning
# captures, no private KV cache. It plugs in as one new
# struct implementing this trait: mode_name() = "medusa",
# max_depth() = its head count, propose_*() run the heads
# over the target's last hidden row (the session hands
# hidden rows to sources only through propose's pending
# token today; a Medusa landing adds ONE defaulted trait
# method, note_hidden(rows), exactly the note_captures
# pattern, so existing sources do not change),
# note_captures() stays the default ignore, commit() just
# advances its committed counter (heads are stateless across
# rounds), committed_len() returns that counter. The
# session, the walk, the checkpoint machinery, and the
# config surface do not change: session creation gains one
# constructor arm beside the DFlash one, the same shape as
# itak-spec's SpecSession::new / new_ngram pair. The
# itak-spec error table already reserves the Medusa refusal
# names (ArtifactVersionUnsupported, ZeroInitializedHeads);
# the Mojo names are spec_medusa_* when that lane lands.
#
# Named refusals live with each implementation
# (spec_dflash_* for the first source); the trait itself
# refuses nothing.

from spec.sampler_walk import SpecRng


trait DraftSource(Movable, Deinitable):
    """One drafting source for the speculative loop. See the
    module header for the contract each method keeps and how
    a second source (Medusa heads) plugs in."""

    def mode_name(self) -> String:
        """The drafting mode this source implements."""
        ...

    def max_depth(self) -> Int:
        """Maximum draft tokens one block can propose."""
        ...

    def propose_block(
        mut self, pending: Int, n: Int
    ) raises -> List[Int]:
        """Propose up to n greedy draft tokens after pending,
        the last emitted token."""
        ...

    def propose_sampled(
        mut self, pending: Int, n: Int, temperature: Float32, mut rng: SpecRng
    ) raises -> Tuple[List[Int], List[Float32]]:
        """Propose up to n tokens sampled from this source's
        per-position distributions at temperature, returning
        (tokens, flat [tokens][vocab] distributions)."""
        ...

    def note_captures(
        mut self,
        base_position: Int,
        captures: List[Float32],
        rows: Int,
    ) raises:
        """Hand the source captured target layer-input rows
        (flat [layers][rows][target_hidden]) starting at
        base_position. Default: ignore - sources that
        condition on tokens only (n-gram, Medusa) need no
        captures."""
        pass

    def discard_staged(mut self) raises:
        """Drop any staged captures without committing them
        (round aborted after note_captures). Default: no-op -
        sources that stage nothing need nothing."""
        pass

    def commit(mut self, tokens: List[Int]) raises:
        """Tell the source exactly these tokens were
        committed, in order."""
        ...

    def committed_len(self) -> Int:
        """Committed positions the source's state holds."""
        ...
