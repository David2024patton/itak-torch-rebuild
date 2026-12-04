# affinity.mojo - slot affinity for prefix reuse (Wave H5,
# 2026-11-29).
#
# RAD's pick_best_slot, adopted at the level this engine's
# session shape allows: a finished conversation leaves its
# token history sitting in its sequence slot. When a new
# request arrives, each slot's history is scored by the
# length of the common token prefix it shares with the new
# prompt, and the best-scoring slot gets the job, so a
# follow-up turn lands back on the slot that already holds
# its prefix and resumes from live KV with no copying at
# all. This module is the scoring half, pure host logic over
# token histories: the serve layer owns the slots and their
# liveness, and calls choose_slot when it places a request.
#
# The choice is data, not a verdict: slot -1 with
# matched_tokens 0 means no slot shares any prefix, and the
# caller places the request on any free slot. Ties go to the
# lowest slot index, so the choice is deterministic for a
# given set of histories. choose_slot_or_refuse adds the one
# refusal: with no slots at all there is nothing to choose,
# named prefix_no_slot_available.
#
# Every choice emits on the diag seam (phase kv.prefix) with
# the winning slot, the matched length, and the candidate
# count.

from diag import log_debug


struct SlotAffinityChoice(Copyable, Movable):
    """The chooser's answer: a slot index (-1 for no
    affinity) and how many prompt tokens that slot's history
    already holds as a prefix."""

    var slot: Int
    var matched_tokens: Int

    def __init__(out self, slot: Int, matched_tokens: Int):
        self.slot = slot
        self.matched_tokens = matched_tokens


def common_prefix_len(a: List[Int], b: List[Int]) -> Int:
    """Tokens two sequences share from position 0."""
    var n = len(a)
    if len(b) < n:
        n = len(b)
    var i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def choose_slot(
    histories: List[List[Int]], prompt: List[Int]
) -> SlotAffinityChoice:
    """Score every slot's history against the prompt and
    name the best: the longest common prefix wins, the
    lowest index breaks ties, and a field of zero matches
    (or no slots at all) answers slot -1, matched 0."""
    var best = -1
    var best_len = 0
    for s in range(len(histories)):
        var m = common_prefix_len(histories[s], prompt)
        if m > best_len:
            best = s
            best_len = m
    _ = log_debug(
        "kv.prefix",
        "slot_affinity slot="
        + String(best)
        + " matched="
        + String(best_len)
        + " candidates="
        + String(len(histories)),
    )
    return SlotAffinityChoice(best, best_len)


def choose_slot_or_refuse(
    histories: List[List[Int]], prompt: List[Int]
) raises -> SlotAffinityChoice:
    """choose_slot for callers that cannot place a request
    without a slot: an empty slot field refuses BY NAME."""
    if len(histories) == 0:
        var _refusal_msg_1 = (
            "prefix_no_slot_available: no sequence slots to"
            " choose from"
        )
        _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_1)
        raise Error(_refusal_msg_1)
    return choose_slot(histories, prompt)
