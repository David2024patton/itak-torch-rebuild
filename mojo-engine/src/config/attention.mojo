# config/attention.mojo - the attention module's knobs:
# the GPU attention occupancy sizes (Wave D, Lane D2).
#
# Owns: AttentionKnobs, its defaults, its parse_* defs,
# and load_attention. No cross-knob validation: the
# attention module validates the tile against its
# compiled instantiations by name at use
# (attention_tiled_bad_tile, attention_split_bad_config).

from config.core import EnvView, _parse_positive, parse_flag

# Attention occupancy knobs (Wave D, Lane D2): the GPU
# attention path stages K/V in shared-memory tiles of
# DEFAULT_ATTN_TILE_POSITIONS positions and, once the stored
# sequence grows past one split span, splits the KV sequence
# across workgroups (split-KV) up to DEFAULT_ATTN_MAX_SPLITS
# partials merged by exact logsumexp rescaling. These are the
# operator-tunable defaults; the attention module validates
# the tile against its compiled instantiations by name
# (attention_tiled_bad_tile) and the split chooser's inputs
# by name (attention_split_bad_config). Trial record:
# bench/mojo-engine-wave-d-2026-11-07.md.
comptime DEFAULT_ATTN_TILE_POSITIONS = 32
comptime DEFAULT_ATTN_MAX_SPLITS = 8
# Span 512 (not the 1024 first cut): the recorded card
# trials (bench/mojo-engine-wave-d-2026-11-07.md) show the
# split path still gaining at 8 splits on the 4,096-position
# fixture (tile 32: 512 us at 8 splits vs 896 us at 4), so
# the chooser reaches 8 splits at 4,096 stored; at or below
# 512 stored the launch stays single-split.
comptime DEFAULT_ATTN_SPLIT_SPAN_POSITIONS = 512
# MOJO_ENGINE_UPSTREAM_SCRATCH (cycle-2 fix G121): the
# upstream BF16 attention route's scratch ownership.
# per_call is the standing route (fresh device buffers
# and a zero-filled output per call); pooled draws the
# Q/O BF16 buffers from two grow-only runtime arenas
# and creates the widened output uninitialized (the
# widen kernel writes every element).
comptime DEFAULT_UPSTREAM_SCRATCH = "per_call"
# MOJO_ENGINE_ATTN_REDUCE (cycle-2 fix G309): how the
# tiled attention kernels reduce each tile's scores.
# serial0 is the standing route (thread 0 walks the
# staged tile serially for the tile max and the prob
# sum); tree reduces both through the shared-memory
# tree the Wave B kernel already uses. The tile max is
# order-invariant, so partial maxes are bit-identical
# under both; the prob sum's accumulation order
# changes, so tree partial sums drift within the CPU
# twin's bar (measured in the G309 proof). Making tree
# the default is a gate call, not part of the fix.
comptime DEFAULT_ATTN_REDUCE = "serial0"
# MOJO_ENGINE_ATTN_RING_DIRECT (cycle-2 fix G128): the
# resident attention launches read K/V straight from
# the f32 store's ring buffers (slot = (first_slot +
# visible) % capacity computed in-kernel) instead of
# gathering the visible rows into a scratch copy first.
# Off is the standing gather route, launch for launch.
comptime DEFAULT_ATTN_RING_DIRECT = False
# MOJO_ENGINE_ATTN_WIDEN (cycle-2 fix G064): how the
# resident attention reads a narrowing store's rows.
# gather (the standing default) materializes the
# widened f32 rows first (the stores' gather_visible);
# fused widens each staged K/V tile element inside the
# widen attention kernels, so no full-size f32 copy is
# written or re-read. bf16/f16 widening is exact and
# the accumulation order is unchanged, so fused is
# bit-identical to gather; fp8 applies the same
# per-head scales the gather applies.
comptime DEFAULT_ATTN_WIDEN = "gather"
comptime ATTN_WIDEN_GATHER = "gather"
comptime ATTN_WIDEN_FUSED = "fused"


struct AttentionKnobs(Copyable, Movable):
    """The attention module's values."""

    var tile_positions: Int
    var max_splits: Int
    var split_span_positions: Int
    var upstream_scratch: String
    var attn_reduce: String
    var attn_ring_direct: Bool
    var attn_widen: String

    def __init__(
        out self,
        tile_positions: Int = DEFAULT_ATTN_TILE_POSITIONS,
        max_splits: Int = DEFAULT_ATTN_MAX_SPLITS,
        split_span_positions: Int = DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
        upstream_scratch: String = DEFAULT_UPSTREAM_SCRATCH,
        attn_reduce: String = DEFAULT_ATTN_REDUCE,
        attn_ring_direct: Bool = DEFAULT_ATTN_RING_DIRECT,
        attn_widen: String = DEFAULT_ATTN_WIDEN,
    ):
        self.tile_positions = tile_positions
        self.max_splits = max_splits
        self.split_span_positions = split_span_positions
        self.upstream_scratch = upstream_scratch
        self.attn_reduce = attn_reduce
        self.attn_ring_direct = attn_ring_direct
        self.attn_widen = attn_widen


def parse_attn_tile_positions(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_TILE_POSITIONS: positions per shared-
    memory K/V tile in the GPU attention kernels."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_TILE_POSITIONS")


def parse_attn_max_splits(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_MAX_SPLITS: the split-KV cap."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_MAX_SPLITS")


def parse_attn_split_span(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS: stored positions
    per split-KV partial (splits engage past one span)."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS")


def parse_upstream_scratch(raw: String) raises -> String:
    """MOJO_ENGINE_UPSTREAM_SCRATCH: the upstream BF16
    attention route's scratch ownership (cycle-2 fix
    G121). per_call is the standing allocation route;
    pooled draws Q/O from the runtime's grow-only BF16
    arenas."""
    if raw == "per_call" or raw == "pooled":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_UPSTREAM_SCRATCH value '"
        + raw
        + "' is not a scratch variant (legal: per_call, pooled)"
    )


def parse_attn_reduce(raw: String) raises -> String:
    """MOJO_ENGINE_ATTN_REDUCE: the tiled attention
    kernels' per-tile reduction shape (cycle-2 fix
    G309). serial0 is the standing thread-0 serial
    walk; tree is the shared-memory tree reduction."""
    if raw == "serial0" or raw == "tree":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_ATTN_REDUCE value '"
        + raw
        + "' is not a reduction variant (legal: serial0, tree)"
    )


def parse_attn_widen(raw: String) raises -> String:
    """MOJO_ENGINE_ATTN_WIDEN: gather | fused."""
    if raw == ATTN_WIDEN_GATHER or raw == ATTN_WIDEN_FUSED:
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_ATTN_WIDEN must be"
        " gather or fused, got '" + raw + "'"
    )


def parse_attn_ring_direct(raw: String) raises -> Bool:
    """MOJO_ENGINE_ATTN_RING_DIRECT: the ring-direct
    resident attention route (cycle-2 fix G128)."""
    return parse_flag(raw, "MOJO_ENGINE_ATTN_RING_DIRECT")


def load_attention(view: EnvView) raises -> AttentionKnobs:
    """The attention module's values: the recorded
    defaults, each overridden by its env value when the
    view has one."""
    var knobs = AttentionKnobs()
    var raw_tile = view.get("MOJO_ENGINE_ATTN_TILE_POSITIONS")
    if raw_tile:
        knobs.tile_positions = parse_attn_tile_positions(raw_tile.value())
    var raw_splits = view.get("MOJO_ENGINE_ATTN_MAX_SPLITS")
    if raw_splits:
        knobs.max_splits = parse_attn_max_splits(raw_splits.value())
    var raw_span = view.get("MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS")
    if raw_span:
        knobs.split_span_positions = parse_attn_split_span(raw_span.value())
    var raw_scratch = view.get("MOJO_ENGINE_UPSTREAM_SCRATCH")
    if raw_scratch:
        knobs.upstream_scratch = parse_upstream_scratch(raw_scratch.value())
    var raw_reduce = view.get("MOJO_ENGINE_ATTN_REDUCE")
    if raw_reduce:
        knobs.attn_reduce = parse_attn_reduce(raw_reduce.value())
    var raw_ring = view.get("MOJO_ENGINE_ATTN_RING_DIRECT")
    if raw_ring:
        knobs.attn_ring_direct = parse_attn_ring_direct(raw_ring.value())
    var raw_widen = view.get("MOJO_ENGINE_ATTN_WIDEN")
    if raw_widen:
        knobs.attn_widen = parse_attn_widen(raw_widen.value())
    return knobs^
