# runner/generate/helpers.mojo - the generate runner's
# shared small pieces: the golden prompt constants and
# the id/text helpers every arm uses.

from std.os import getenv
from diag import debug_value_enabled, log_debug
from tokenizer.tokenizer import Tokenizer

comptime PROMPT_TEXT = "The capital of France is"


comptime MAX_TOKENS = 16


comptime EOS_ID = 200001


def _strict_ok(tok: Tokenizer, ids: List[Int]) -> Bool:
    try:
        _ = tok.decode(ids)
        return True
    except:
        return False


def _golden() -> List[Int]:
    var g = List[Int]()
    for t in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        g.append(t)
    return g^


def _ids_string(ids: List[Int]) -> String:
    var out = String("[")
    for i in range(len(ids)):
        if i > 0:
            out += ", "
        out += String(ids[i])
    out += "]"
    return out


def _use_gpu() -> Bool:
    """True when MOJO_ENGINE_GPU selects the GPU path: any
    value other than "" and "0", the diag seam's convention."""
    return debug_value_enabled(getenv("MOJO_ENGINE_GPU"))
