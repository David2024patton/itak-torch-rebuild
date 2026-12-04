# gpu_layer/gate.mojo - the sigmoid gate assembly (attn * sigmoid(gate)).
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Leaf slice: kernel, CPU twin, and their one helper.
#

from diag import log_debug
from max.gpu import (
    block_dim,
    block_idx,
    thread_idx,
)
from std.math import exp




# ---- the sigmoid gate assembly -------------------------------


def _sigmoid(v: Float32) -> Float32:
    """Branch-stable sigmoid, model.mojo's shape."""
    if v >= Float32(0.0):
        return Float32(1.0) / (Float32(1.0) + exp(-v))
    var e = exp(v)
    return e / (Float32(1.0) + e)


def attn_gate_kernel(
    a: Pointer[Float32, MutAnyOrigin],
    g: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    n: Int32,
):
    """GPU gate assembly: y[i] = a[i] * sigmoid(g[i]).
    One thread per element, bounds-guarded."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = a[unsafe_offset=i] * _sigmoid(g[unsafe_offset=i])


def attn_gate_cpu(a: List[Float32], g: List[Float32]) raises -> List[Float32]:
    """Host twin of attn_gate_kernel (VM tests + parity)."""
    if len(a) != len(g):
        var _diag_msg_1 = (
"gpu_layer_bad_shape: gate assembly rows differ: attn "
            + String(len(a))
            + " gate "
            + String(len(g))
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)
    var out = List[Float32](capacity=len(a))
    out.resize(len(a), Float32(0.0))
    for i in range(len(a)):
        out[i] = a[i] * _sigmoid(g[i])
    return out^
