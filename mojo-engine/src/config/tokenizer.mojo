# config/tokenizer.mojo - the tokenizer module's knobs:
# the BPE merge strategy (cycle-2 fix G118,
# src/tokenizer/).
#
# Owns: TokenizerKnobs, its defaults, its parse_* defs,
# and load_tokenizer. No cross-knob validation.
#
# MOJO_ENGINE_TOKENIZER_MERGE picks the merge loop the
# tokenizer's two BPE encoders run: rescan is the
# standing route (each round rescans every adjacent
# pair for the best one); queued keeps a priority
# queue of candidate pairs so a merge round costs a
# pop, not a full rescan. Both variants are proven
# bit-identical on the parity corpus (tests/
# test_tokenizer.mojo); the default stays rescan -
# promoting queued is a separate gate call, not this
# knob's landing.

from config.core import EnvView

comptime DEFAULT_TOKENIZER_MERGE = "rescan"


struct TokenizerKnobs(Copyable, Movable):
    """The tokenizer module's values."""

    var merge: String

    def __init__(
        out self,
        merge: String = DEFAULT_TOKENIZER_MERGE,
    ):
        self.merge = merge


def parse_tokenizer_merge(raw: String) raises -> String:
    """MOJO_ENGINE_TOKENIZER_MERGE: the BPE merge
    strategy (cycle-2 fix G118). rescan is the standing
    per-round full rescan; queued is the priority-queue
    merge loop, bit-identical by the parity proof."""
    if raw == "rescan" or raw == "queued":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_TOKENIZER_MERGE value '"
        + raw
        + "' is not a merge variant (legal: rescan, queued)"
    )


def load_tokenizer(view: EnvView) raises -> TokenizerKnobs:
    """The tokenizer module's values: the recorded
    default, overridden by its env value when the view
    has one."""
    var knobs = TokenizerKnobs()
    var raw_merge = view.get("MOJO_ENGINE_TOKENIZER_MERGE")
    if raw_merge:
        knobs.merge = parse_tokenizer_merge(raw_merge.value())
    return knobs^
