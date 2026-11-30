# config/attention.mojo - the attention module's knobs:
# the GPU attention occupancy sizes (Wave D, Lane D2).
#
# Owns: AttentionKnobs, its defaults, its parse_* defs,
# and load_attention. No cross-knob validation: the
# attention module validates the tile against its
# compiled instantiations by name at use
# (attention_tiled_bad_tile, attention_split_bad_config).

from config.core import EnvView, _parse_positive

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


struct AttentionKnobs(Copyable, Movable):
    """The attention module's values."""

    var tile_positions: Int
    var max_splits: Int
    var split_span_positions: Int

    def __init__(
        out self,
        tile_positions: Int = DEFAULT_ATTN_TILE_POSITIONS,
        max_splits: Int = DEFAULT_ATTN_MAX_SPLITS,
        split_span_positions: Int = DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    ):
        self.tile_positions = tile_positions
        self.max_splits = max_splits
        self.split_span_positions = split_span_positions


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
    return knobs^
