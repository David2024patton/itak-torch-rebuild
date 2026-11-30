# config/prefix.mojo - the prefix module's knobs: prefix
# caching with per-request isolation (Wave H5,
# src/kv/prefix.mojo).
#
# Owns: PrefixKnobs, its defaults, its parse_* defs, and
# load_prefix. No cross-knob validation.

from config.core import EnvView, _parse_positive, parse_flag

# Wave H5 knobs (2026-11-29): prefix caching with per-request
# isolation (src/kv/prefix.mojo). Everything off / inert by
# default under the same earning-a-default rule as the F1-B
# and PL-SPEC flags: MOJO_ENGINE_PREFIX_CACHE enables the
# prefix pool; with it off, no pool is built and generation
# is byte-identical to the pre-H5 tree. PREFIX_BLOCK_TOKENS
# is the pool's block size in tokens (the block is the unit
# of content hashing, sharing, and eviction; 16 matches the
# block size the field converged on, vLLM and RAD alike).
# PREFIX_MAX_BLOCKS caps the pool in blocks; past the cap
# the pool evicts least-recently-used unpinned blocks, and a
# store that finds nothing evictable refuses BY NAME
# (prefix_pool_full) instead of growing without bound.
# PREFIX_TOOL_CACHE_MAX caps the verbatim tool_call_id cache
# (src/kv/tool_calls.mojo) in entries; past the cap the
# oldest entry is evicted FIFO (RAD's 512-entry shape).
comptime DEFAULT_PREFIX_CACHE = False
comptime DEFAULT_PREFIX_BLOCK_TOKENS = 16
comptime DEFAULT_PREFIX_MAX_BLOCKS = 4096
comptime DEFAULT_PREFIX_TOOL_CACHE_MAX = 512


struct PrefixKnobs(Copyable, Movable):
    """The prefix module's values."""

    var enabled: Bool
    var block_tokens: Int
    var max_blocks: Int
    var tool_cache_max: Int

    def __init__(
        out self,
        enabled: Bool = DEFAULT_PREFIX_CACHE,
        block_tokens: Int = DEFAULT_PREFIX_BLOCK_TOKENS,
        max_blocks: Int = DEFAULT_PREFIX_MAX_BLOCKS,
        tool_cache_max: Int = DEFAULT_PREFIX_TOOL_CACHE_MAX,
    ):
        self.enabled = enabled
        self.block_tokens = block_tokens
        self.max_blocks = max_blocks
        self.tool_cache_max = tool_cache_max


def parse_prefix_cache(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFIX_CACHE: enable the content-hashed
    prefix pool with per-request salt isolation (Wave H5)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFIX_CACHE")


def parse_prefix_block_tokens(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_BLOCK_TOKENS: tokens per prefix
    block (the hashing / sharing / eviction unit)."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_BLOCK_TOKENS")


def parse_prefix_max_blocks(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_MAX_BLOCKS: pool capacity in
    blocks; past it, LRU eviction of unpinned blocks."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_MAX_BLOCKS")


def parse_prefix_tool_cache_max(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX: verbatim
    tool_call_id cache capacity in entries (FIFO eviction)."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")


def load_prefix(view: EnvView) raises -> PrefixKnobs:
    """The prefix module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = PrefixKnobs()
    var raw_prefix_cache = view.get("MOJO_ENGINE_PREFIX_CACHE")
    if raw_prefix_cache:
        knobs.enabled = parse_prefix_cache(raw_prefix_cache.value())
    var raw_block_tokens = view.get("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")
    if raw_block_tokens:
        knobs.block_tokens = parse_prefix_block_tokens(
            raw_block_tokens.value()
        )
    var raw_max_blocks = view.get("MOJO_ENGINE_PREFIX_MAX_BLOCKS")
    if raw_max_blocks:
        knobs.max_blocks = parse_prefix_max_blocks(raw_max_blocks.value())
    var raw_tool_max = view.get("MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")
    if raw_tool_max:
        knobs.tool_cache_max = parse_prefix_tool_cache_max(
            raw_tool_max.value()
        )
    return knobs^
