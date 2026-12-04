# rope.mojo - rotary position embedding (RoPE), Lane A4.
#
# Semantic reference (Rust, branch main):
#   crates/torch-math/src/rope_interleaved.rs::rope_interleaved
#     Glimmer uses the INTERLEAVED (adjacent) pairing, ggml
#     GGML_ROPE_TYPE_NORM: pair i joins channels (2i, 2i+1) and
#     rotates by position * base^(-2i / head_dim). This is NOT
#     the half-split NEOX pairing of crates/torch-math/src/rope.rs
#     (that one is qwen2's); the two pair different channels at
#     the same rates and are not interchangeable. Glimmer's
#     converter unpermutes Q/K into the NORM layout, so the
#     stored weights assume this pairing.
#   crates/muse-glimmer/src/config.rs: RoPE base 500000, read
#     from muse-glimmer.rope.freq_base (the SWA key falls back to
#     it; the real file carries no separate SWA key, so the SWA
#     base also equals 500000). Head dim 128.
#
# WHERE ROPE APPLIES (by design, no flags): RoPE runs on the
# SLIDING-window layers only, at the SWA base; global layers are
# NoPE (crates/muse-glimmer/src/compute.rs, Compute::attention:
# "RoPE runs on the SWA layers, NoPE on full ones"). That split
# is expressed by the CALLER simply not calling this op for a
# global layer. This module deliberately has no skip flag, no
# layer-kind argument, and no identity shortcut for global
# layers: absence is the mechanism.
#
# base is a PARAMETER sourced from config / GGUF metadata, never
# a literal in the math. Positions are an input (one per vector),
# because prefill and decode assign positions per position, not
# per call. Angles are computed in Float64 on the CPU twin, as
# the Rust reference does (long contexts lose f32 precision).
#
# Named refusals: rope_cpu_bad_shape / rope_cpu_bad_base /
# rope_cpu_angle_table_mismatch (the G359 table source).

from std.math import sin, cos, pow, isnan, isinf
from max.gpu import thread_idx, block_idx, block_dim

from diag import log_debug

# Wave E (Lane E3): the recorded Glimmer defaults that used
# to live here as GLIMMER_ROPE_BASE / GLIMMER_HEAD_DIM now
# live in src/config/model.mojo as DEFAULT_ROPE_BASE /
# DEFAULT_HEAD_DIM (EngineConfig.rope_base / .head_dim, env
# MOJO_ENGINE_ROPE_BASE / MOJO_ENGINE_HEAD_DIM); base and
# head_dim stay parameters of the ops below, as they always
# were.


def _rope_cpu_validate(
    x: List[Float32], positions: List[Int], head_dim: Int, base: Float32
) raises -> Int:
    """rope_cpu's named-refusal surface, shared verbatim
    by the compute and table angle sources (cycle-2 fix
    G359): returns the vector count."""
    if head_dim < 2 or head_dim % 2 != 0:
        raise Error(
            "rope_cpu_bad_shape: head_dim must be even and >= 2, got "
            + String(head_dim)
        )
    if len(x) == 0 or len(x) % head_dim != 0:
        raise Error(
            "rope_cpu_bad_shape: input has "
            + String(len(x))
            + " elements, not a whole number of head_dim "
            + String(head_dim)
            + " vectors"
        )
    var vectors = len(x) // head_dim
    if len(positions) != vectors:
        raise Error(
            "rope_cpu_bad_shape: positions has "
            + String(len(positions))
            + " entries for "
            + String(vectors)
            + " vectors"
        )
    if isnan(base) or isinf(base) or base <= Float32(1.0):
        raise Error(
            "rope_cpu_bad_base: base must be finite and > 1, got "
            + String(base)
        )
    for v in range(vectors):
        if positions[v] < 0:
            raise Error(
                "rope_cpu_bad_shape: position must be >= 0, got "
                + String(positions[v])
            )
    return vectors


struct RopeAngleTable(Copyable, Movable):
    """Caller-owned per-position RoPE angle cache
    (cycle-2 fix G359, the MOJO_ENGINE_ROPE_ANGLE_SOURCE
    `table` variant): for each position asked for, the
    (cos, sin) pair of every pair index, computed ONCE
    with the standing Float64 formula (angle = position
    * base^(-2i/head_dim)) and reused on every later
    call. The table stores the formula's own results, so
    a tabled rotation is bit-identical to the computed
    one; any difference is a bug, not a tolerance case.
    The table is keyed to one (head_dim, base) pair and
    refuses a call under any other by name."""

    var head_dim: Int
    var base: Float64
    var positions: List[Int]
    var cosines: List[Float64]
    var sines: List[Float64]

    def __init__(out self, head_dim: Int, base: Float32):
        self.head_dim = head_dim
        self.base = Float64(base)
        self.positions = List[Int]()
        self.cosines = List[Float64]()
        self.sines = List[Float64]()

    def row_of(self, position: Int) -> Int:
        """The table row holding `position`, or -1."""
        for r in range(len(self.positions)):
            if self.positions[r] == position:
                return r
        return -1

    def ensure(mut self, position: Int) -> Int:
        """The row for `position`, building it with the
        standing formula on first use."""
        var r = self.row_of(position)
        if r >= 0:
            return r
        var half = self.head_dim // 2
        var pos = Float64(position)
        for i in range(half):
            var exponent = -(Float64(2 * i) / Float64(self.head_dim))
            var angle = pos * pow(self.base, exponent)
            self.cosines.append(cos(angle))
            self.sines.append(sin(angle))
        self.positions.append(position)
        return len(self.positions) - 1

    def built_positions(self) -> Int:
        """Positions built so far (the cache's size)."""
        return len(self.positions)


def rope_cpu(
    x: List[Float32], positions: List[Int], head_dim: Int, base: Float32
) raises -> List[Float32]:
    """Rotate every head vector in x by its position.

    x is flat [vectors * head_dim]; positions holds one position
    per vector (a Q or K projection flattened head-by-head is the
    intended input). Interleaved pairing, see the module doc.
    This is the `compute` angle source: pow/sin/cos are
    evaluated per pair per call.
    """
    var vectors = _rope_cpu_validate(x, positions, head_dim, base)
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
            var a = Float64(x[off + 2 * i])
            var b = Float64(x[off + 2 * i + 1])
            out[off + 2 * i] = Float32(a * c - b * s)
            out[off + 2 * i + 1] = Float32(a * s + b * c)
    _ = log_debug(
        "ops.rope.cpu",
        "vectors " + String(vectors) + " head_dim " + String(head_dim),
    )
    return out^


def rope_cpu_tabled(
    x: List[Float32],
    positions: List[Int],
    head_dim: Int,
    base: Float32,
    mut table: RopeAngleTable,
) raises -> List[Float32]:
    """rope_cpu with the `table` angle source (cycle-2
    fix G359): identical validation, identical rotation
    arithmetic; the (cos, sin) pairs come from the
    caller-owned table, which builds each position's
    row with the identical Float64 formula on first
    use, so the output is bit-identical to rope_cpu's.
    A table built for another head_dim or base refuses
    by name (rope_cpu_angle_table_mismatch) instead of
    rotating with the wrong angles."""
    var vectors = _rope_cpu_validate(x, positions, head_dim, base)
    if table.head_dim != head_dim or table.base != Float64(base):
        raise Error(
            "rope_cpu_angle_table_mismatch: table is for head_dim "
            + String(table.head_dim)
            + " base "
            + String(table.base)
            + ", call has head_dim "
            + String(head_dim)
            + " base "
            + String(Float64(base))
        )
    var out = List[Float32](capacity=len(x))
    out.resize(len(x), Float32(0.0))
    var half = head_dim // 2
    for v in range(vectors):
        var off = v * head_dim
        var row = table.ensure(positions[v])
        for i in range(half):
            var c = table.cosines[row * half + i]
            var s = table.sines[row * half + i]
            var a = Float64(x[off + 2 * i])
            var b = Float64(x[off + 2 * i + 1])
            out[off + 2 * i] = Float32(a * c - b * s)
            out[off + 2 * i + 1] = Float32(a * s + b * c)
    _ = log_debug(
        "ops.rope.cpu",
        "vectors "
        + String(vectors)
        + " head_dim "
        + String(head_dim)
        + " angle_source table rows "
        + String(table.built_positions()),
    )
    return out^


def rope_kernel(
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    positions: Pointer[Int32, MutAnyOrigin],
    head_dim: Int32,
    base: Float32,
    total_pairs: Int32,
):
    """GPU RoPE, interleaved pairing: one thread per pair.

    Host validates shapes before launch (CPU twin refusals are
    the named surface). Angles in f32 on device; CPU twin (f64
    angles) is the parity reference. Threads past total_pairs
    (the launch grid rounds up to whole blocks) return without
    touching memory (cycle-1 fix T19, the
    embedding_dequant_kernel guard shape).
    """
    var pair = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if pair >= Int(total_pairs):
        return
    var half = Int(head_dim) // 2
    var vec = pair // half
    var i = pair % half
    var exponent = -(Float32(2 * i) / Float32(head_dim))
    var angle = Float32(positions[unsafe_offset=vec]) * pow(base, exponent)
    var c = cos(angle)
    var s = sin(angle)
    var off = vec * Int(head_dim) + 2 * i
    var a = x[unsafe_offset=off]
    var b = x[unsafe_offset=off + 1]
    y[unsafe_offset=off] = a * c - b * s
    y[unsafe_offset=off + 1] = a * s + b * c


def rope_kernel_scalar_pos(
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    head_dim: Int32,
    base: Float32,
    total_pairs: Int32,
    start_position: Int32,
    vectors_per_batch: Int32,
):
    """GPU RoPE with the position computed in-kernel
    (cycle-2 fix G324): identical rotation math to
    rope_kernel, but vector v's position is
    start_position + v / vectors_per_batch from two
    scalar parameters instead of a positions buffer.
    The verify path's positions are exactly that
    arithmetic progression, so no buffer is built,
    uploaded, or shared - the private-buffer refill
    race the standing route dodges cannot occur here
    because there is nothing to refill."""
    var pair = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if pair >= Int(total_pairs):
        return
    var half = Int(head_dim) // 2
    var vec = pair // half
    var i = pair % half
    var exponent = -(Float32(2 * i) / Float32(head_dim))
    var pos = start_position + Int32(vec) // vectors_per_batch
    var angle = Float32(pos) * pow(base, exponent)
    var c = cos(angle)
    var s = sin(angle)
    var off = vec * Int(head_dim) + 2 * i
    var a = x[unsafe_offset=off]
    var b = x[unsafe_offset=off + 1]
    y[unsafe_offset=off] = a * c - b * s
    y[unsafe_offset=off + 1] = a * s + b * c
