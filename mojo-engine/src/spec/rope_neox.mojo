# rope_neox.mojo - NEOX (half-split) RoPE, the DFlash
# draft's pairing (Wave PL-SPEC).
#
# THE RECORDED TRAP, stated plainly: the target Glimmer
# model rotates with the NORM (interleaved, adjacent-pair)
# pairing - src/ops/rope.mojo rope_cpu, ggml
# GGML_ROPE_TYPE_NORM. The DFlash draft rotates with the
# NEOX (half-split) pairing: pair i joins channels
# (i, i + head_dim/2), ggml GGML_ROPE_TYPE_NEOX, which
# llama.cpp maps LLM_ARCH_DFLASH to (crates/dflash model.rs,
# crates/torch-math rope.rs - the half-split twin whose
# header records the layer-by-layer proof against llama.cpp
# on qwen2). Using the target's rope_cpu for the draft
# would pair different channels at different angles and
# silently corrupt every draft distribution, so the draft
# module carries its own twin here and NEVER calls
# ops.rope.rope_cpu. Pair i rotates by
# position * base^(-2i / head_dim), angles in Float64, the
# torch-math convention.
#
# Named refusals: rope_neox_bad_shape / rope_neox_bad_base.

from std.math import sin, cos, pow, isnan, isinf

from diag import log_debug
from telemetry import emit_span_oneshot


def rope_neox_cpu(
    x: List[Float32], positions: List[Int], head_dim: Int, base: Float32
) raises -> List[Float32]:
    """Rotate every head vector in x by its position, NEOX
    half-split pairing. x is flat [vectors * head_dim];
    positions holds one position per vector."""
    if head_dim < 2 or head_dim % 2 != 0:
        var _diag_msg_1 = (
"rope_neox_bad_shape: head_dim must be even and >= 2, got "
            + String(head_dim)
        )
        _ = emit_span_oneshot("rope_neox_cpu")
        _ = log_debug("spec.rope_neox.cpu", _diag_msg_1)
        raise Error(_diag_msg_1)
    if len(x) == 0 or len(x) % head_dim != 0:
        var _diag_msg_2 = (
"rope_neox_bad_shape: input has "
            + String(len(x))
            + " elements, not a whole number of head_dim "
            + String(head_dim)
            + " vectors"
        )
        _ = log_debug("spec.rope_neox.cpu", _diag_msg_2)
        raise Error(_diag_msg_2)
    var vectors = len(x) // head_dim
    if len(positions) != vectors:
        var _diag_msg_3 = (
"rope_neox_bad_shape: positions has "
            + String(len(positions))
            + " entries for "
            + String(vectors)
            + " vectors"
        )
        _ = log_debug("spec.rope_neox.cpu", _diag_msg_3)
        raise Error(_diag_msg_3)
    if isnan(base) or isinf(base) or base <= Float32(1.0):
        var _diag_msg_4 = (
"rope_neox_bad_base: base must be finite and > 1, got "
            + String(base)
        )
        _ = log_debug("spec.rope_neox.cpu", _diag_msg_4)
        raise Error(_diag_msg_4)
    for v in range(vectors):
        if positions[v] < 0:
            var _diag_msg_5 = (
"rope_neox_bad_shape: position must be >= 0, got "
                + String(positions[v])
            )
            _ = log_debug("spec.rope_neox.cpu", _diag_msg_5)
            raise Error(_diag_msg_5)
    var out = List[Float32](capacity=len(x))
    out.resize(len(x), Float32(0.0))
    var half = head_dim // 2
    var base64 = Float64(base)
    for v in range(vectors):
        var off = v * head_dim
        var pos = Float64(positions[v])
        for i in range(half):
            var exponent = -(Float64(2 * i) / Float64(head_dim))
            var angle = pos * pow(base64, exponent)
            var c = cos(angle)
            var s = sin(angle)
            var a = Float64(x[off + i])
            var b = Float64(x[off + i + half])
            out[off + i] = Float32(a * c - b * s)
            out[off + i + half] = Float32(a * s + b * c)
    _ = log_debug(
        "spec.rope_neox.cpu",
        "vectors " + String(vectors) + " head_dim " + String(head_dim),
    )
    return out^
