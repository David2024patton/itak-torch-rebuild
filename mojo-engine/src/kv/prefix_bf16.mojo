# prefix_bf16.mojo - The prefix pool of the bf16 cache route,
# split out of kv/cache_bf16.mojo (cycle-2 fix G115: the prefix-pool
# feature lives in the prefix module family, one feature per
# module, no behavior change). kv/cache_bf16.mojo re-exports the
# pool names so existing imports keep working.

from std.collections import Dict
from diag import log_debug
from kv.prefix import (
    PREFIX_ROOT_PARENT,
    PrefixMatch,
    PrefixStats,
    check_prefix_cache_dtype,
    prefix_block_hash,
    prefix_content_hash,
    resolve_prefix_row_move,
)
from kv.cache_bf16 import KvCacheBf16, bf16_bits_to_f32




# ---------------------------------------------------------------------------
# The BF16 prefix pool (PrefixPool's contract, BF16 rows)
# ---------------------------------------------------------------------------


struct PrefixBlockBf16(Copyable, Movable):
    """One pooled block under the BF16 route: identity,
    tokens, and the per-layer K/V rows as stored BF16
    bit patterns, flat as [layer][position in
    block][row]. refcount / last_touch carry
    kv.prefix's PrefixBlock semantics."""

    var hash: UInt64
    var content_hash: UInt64
    var salt: String
    var tokens: List[Int]
    var keys: List[UInt16]
    var values: List[UInt16]
    var refcount: Int
    var last_touch: Int

    def __init__(
        out self,
        hash: UInt64,
        content_hash: UInt64,
        salt: String,
        var tokens: List[Int],
        var keys: List[UInt16],
        var values: List[UInt16],
        last_touch: Int,
    ):
        self.hash = hash
        self.content_hash = content_hash
        self.salt = salt
        self.tokens = tokens^
        self.keys = keys^
        self.values = values^
        self.refcount = 1
        self.last_touch = last_touch


struct PrefixPoolBf16(Copyable, Movable):
    """A pool of prefix blocks for one BF16 KV geometry,
    built over KvCacheBf16: kv.prefix's PrefixPool
    contract (salted chained identity, cross-salt
    isolation refusal, copy-on-write stats, config-capped
    LRU eviction, the prefix_* refusal family) with rows
    stored as BF16 bit patterns.

    The pool records its dtype: cache_dtype is "bf16",
    and store / materialize check it against the
    cache's own answer through
    kv.prefix.check_prefix_cache_dtype, so this pool can
    never serve an f32 cache (or the reverse) without
    the path_combo_prefix_dtype_mismatch refusal.
    """

    var num_layers: Int
    var row_len: Int
    var block_tokens: Int
    var max_blocks: Int
    var cache_dtype: String
    var blocks: List[PrefixBlockBf16]
    var index: Dict[UInt64, Int]
    var clock: Int
    var stats: PrefixStats
    # Cycle-2 fix G245: the row-move variant,
    # resolved once in new() (True = bulk transfers).
    var row_move_bulk: Bool

    def __init__(
        out self,
        num_layers: Int,
        row_len: Int,
        block_tokens: Int,
        max_blocks: Int,
        var blocks: List[PrefixBlockBf16],
        var index: Dict[UInt64, Int],
    ):
        self.num_layers = num_layers
        self.row_len = row_len
        self.block_tokens = block_tokens
        self.max_blocks = max_blocks
        self.cache_dtype = "bf16"
        self.blocks = blocks^
        self.index = index^
        self.clock = 0
        self.stats = PrefixStats()
        self.row_move_bulk = False

    @staticmethod
    def new(
        num_layers: Int, row_len: Int, block_tokens: Int, max_blocks: Int
    ) raises -> PrefixPoolBf16:
        """Build an empty BF16 pool. Every dimension
        must be positive; a zero anywhere refuses as
        prefix_zero_dimension (the PrefixPool rule)."""
        if num_layers <= 0:
            var _refusal_msg_13 = (
                "prefix_zero_dimension: num_layers must be positive, got "
                + String(num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if row_len <= 0:
            var _refusal_msg_12 = (
                "prefix_zero_dimension: row_len must be positive, got "
                + String(row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if block_tokens <= 0:
            var _refusal_msg_11 = (
                "prefix_zero_dimension: block_tokens must be positive, got "
                + String(block_tokens)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_11)
            raise Error(_refusal_msg_11)
        if max_blocks <= 0:
            var _refusal_msg_10 = (
                "prefix_zero_dimension: max_blocks must be positive, got "
                + String(max_blocks)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        var pool = PrefixPoolBf16(
            num_layers,
            row_len,
            block_tokens,
            max_blocks,
            List[PrefixBlockBf16](),
            Dict[UInt64, Int](),
        )
        pool.row_move_bulk = resolve_prefix_row_move()
        _ = log_debug(
            "kv.prefix",
            "prefix pool built route=cache_bf16 layers="
            + String(num_layers)
            + " row_len="
            + String(row_len)
            + " block_tokens="
            + String(block_tokens)
            + " max_blocks="
            + String(max_blocks),
        )
        return pool^

    # -- inventory ----------------------------------------------------

    def block_count(self) -> Int:
        return len(self.blocks)

    def get_stats(self) -> PrefixStats:
        return self.stats.copy()

    def _tick(mut self) -> Int:
        self.clock += 1
        return self.clock

    def _find(self, hash: UInt64) -> Int:
        return self.index.get(hash, -1)

    def _check_geometry(self, cache: KvCacheBf16) raises:
        if cache.layer_count() != self.num_layers:
            var _refusal_msg_9 = (
                "prefix_shape_mismatch: cache has "
                + String(cache.layer_count())
                + " layers, pool serves "
                + String(self.num_layers)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)
        if cache.row_len() != self.row_len:
            var _refusal_msg_8 = (
                "prefix_shape_mismatch: cache row_len is "
                + String(cache.row_len())
                + ", pool serves "
                + String(self.row_len)
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_8)
            raise Error(_refusal_msg_8)

    def _verify_block_tokens(
        self, idx: Int, tokens: List[Int], start: Int, salt: String
    ) raises:
        var block = self.blocks[idx].copy()
        if block.salt != salt:
            var _refusal_msg_7 = (
                "prefix_hash_collision: block salt disagrees with"
                " the lookup salt under one hash; refusing to serve"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_7)
            raise Error(_refusal_msg_7)
        for i in range(self.block_tokens):
            if block.tokens[i] != tokens[start + i]:
                var _refusal_msg_6 = (
                    "prefix_hash_collision: block tokens disagree"
                    " with the lookup tokens under one hash;"
                    " refusing to serve"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_6)
                raise Error(_refusal_msg_6)

    # -- match / release ----------------------------------------------

    def match(
        mut self, tokens: List[Int], salt: String
    ) raises -> PrefixMatch:
        """Pin the longest pooled prefix of `tokens`
        under `salt`, whole blocks only: PrefixPool's
        match, including the cross-salt isolation
        refusal (counted and emitted, never served)."""
        self.stats.lookups += 1
        var hashes = List[UInt64]()
        var shared = List[Bool]()
        var parent = PREFIX_ROOT_PARENT
        var content_parent = PREFIX_ROOT_PARENT
        var matched = 0
        var full_blocks = len(tokens) // self.block_tokens
        # Cycle-2 fix G082: the f32 pool's cycle-1 fix L31
        # rollback, ported: the walk pins as it goes; a
        # collision refusal mid-walk must not leak the
        # pins taken for earlier blocks. On any raise the
        # pins taken so far come back off (release()'s
        # rule: decrement only above 1) and the refusal
        # propagates unchanged.
        var walk_error = String("")
        try:
            for b in range(full_blocks):
                var start = b * self.block_tokens
                var hash = prefix_block_hash(
                    parent, salt, tokens, start, self.block_tokens
                )
                var idx = self._find(hash)
                if idx < 0:
                    var content = prefix_content_hash(
                        content_parent, tokens, start, self.block_tokens
                    )
                    for j in range(len(self.blocks)):
                        if (
                            self.blocks[j].content_hash == content
                            and self.blocks[j].salt != salt
                        ):
                            self.stats.isolation_refusals += 1
                            _ = log_debug(
                                "kv.prefix",
                                "prefix_isolation_refused route=cache_bf16"
                                " block="
                                + String(b)
                                + " held_salt_len="
                                + String(self.blocks[j].salt.byte_length())
                                + " lookup_salt_len="
                                + String(salt.byte_length()),
                            )
                            break
                    break
                self._verify_block_tokens(idx, tokens, start, salt)
                self.blocks[idx].refcount += 1
                self.blocks[idx].last_touch = self._tick()
                hashes.append(hash)
                shared.append(self.blocks[idx].refcount > 1)
                parent = hash
                content_parent = prefix_content_hash(
                    content_parent, tokens, start, self.block_tokens
                )
                matched += self.block_tokens
        except e:
            walk_error = String(e)
        if walk_error != "":
            for i in range(len(hashes)):
                var idx = self._find(hashes[i])
                if idx >= 0 and self.blocks[idx].refcount > 1:
                    self.blocks[idx].refcount -= 1
            raise Error(walk_error)
        if matched > 0:
            self.stats.hits += 1
            _ = log_debug(
                "kv.prefix",
                "prefix hit route=cache_bf16 tokens="
                + String(matched)
                + " blocks="
                + String(len(hashes))
                + " salt_len="
                + String(salt.byte_length()),
            )
        else:
            self.stats.misses += 1
            _ = log_debug(
                "kv.prefix",
                "prefix miss route=cache_bf16 tokens=0 salt_len="
                + String(salt.byte_length()),
            )
        return PrefixMatch(matched, hashes^, matched > 0, shared^)

    def release(mut self, mut found: PrefixMatch) raises:
        """Unpin a live match's blocks (PrefixPool's
        release; a dead match refuses as
        prefix_match_not_live)."""
        if not found.live:
            var _refusal_msg_5 = (
                "prefix_match_not_live: release against a match"
                " that is not live"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_5)
            raise Error(_refusal_msg_5)
        for i in range(len(found.hashes)):
            var idx = self._find(found.hashes[i])
            if idx >= 0 and self.blocks[idx].refcount > 1:
                self.blocks[idx].refcount -= 1
        found.live = False
        _ = log_debug(
            "kv.prefix",
            "prefix release route=cache_bf16 tokens="
            + String(found.matched_tokens),
        )

    # -- store ----------------------------------------------------------

    def _evict_one(mut self) -> Bool:
        """Evict the least recently touched block the
        pool alone holds (PrefixPool's rule)."""
        var victim = -1
        var victim_touch = 0
        for i in range(len(self.blocks)):
            if self.blocks[i].refcount > 1:
                continue
            if victim < 0 or self.blocks[i].last_touch < victim_touch:
                victim = i
                victim_touch = self.blocks[i].last_touch
        if victim < 0:
            return False
        var evicted_hash = self.blocks[victim].hash
        var last = self.blocks.pop()
        if victim < len(self.blocks):
            self.blocks[victim] = last^
            self.index[self.blocks[victim].hash] = victim
        self.index[evicted_hash] = -1
        self.stats.blocks_evicted += 1
        _ = log_debug(
            "kv.prefix",
            "prefix evict route=cache_bf16 blocks="
            + String(len(self.blocks)),
        )
        return True

    def store(
        mut self, cache: KvCacheBf16, tokens: List[Int], salt: String
    ) raises -> Int:
        """Pool every full block of the prefix `cache`
        holds, reading the STORED BF16 bit rows (never
        widened and re-narrowed: pooled rows are the
        cache's bits exactly). PrefixPool.store's
        contract and refusals."""
        check_prefix_cache_dtype(self.cache_dtype, cache.cache_dtype())
        self._check_geometry(cache)
        var appended = cache.next_position(0)
        for layer in range(self.num_layers):
            if cache.next_position(layer) != appended:
                var _refusal_msg_4 = (
                    "prefix_layer_drift: layer "
                    + String(layer)
                    + " is at position "
                    + String(cache.next_position(layer))
                    + ", layer 0 is at "
                    + String(appended)
                    + "; one prefix cannot span drifted layers"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_4)
                raise Error(_refusal_msg_4)
        if len(tokens) != appended:
            var _refusal_msg_3 = (
                "prefix_shape_mismatch: token list has "
                + String(len(tokens))
                + " tokens, cache holds "
                + String(appended)
                + " appended positions"
            )
            _ = log_debug("kv.cache", "refusing: " + _refusal_msg_3)
            raise Error(_refusal_msg_3)
        var added = 0
        var parent = PREFIX_ROOT_PARENT
        var content_parent = PREFIX_ROOT_PARENT
        var full_blocks = appended // self.block_tokens
        for b in range(full_blocks):
            var start = b * self.block_tokens
            var hash = prefix_block_hash(
                parent, salt, tokens, start, self.block_tokens
            )
            var content = prefix_content_hash(
                content_parent, tokens, start, self.block_tokens
            )
            var existing = self._find(hash)
            if existing >= 0:
                self._verify_block_tokens(existing, tokens, start, salt)
                self.blocks[existing].last_touch = self._tick()
                self.stats.blocks_shared += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix share route=cache_bf16 block=" + String(b),
                )
            else:
                while len(self.blocks) >= self.max_blocks:
                    if not self._evict_one():
                        var _refusal_msg_2 = (
                            "prefix_pool_full: pool holds "
                            + String(len(self.blocks))
                            + " blocks (cap "
                            + String(self.max_blocks)
                            + ") and every block is pinned by a"
                            " live match; refusing to evict live"
                            " state or grow past the cap"
                        )
                        _ = log_debug("kv.cache", "refusing: " + _refusal_msg_2)
                        raise Error(_refusal_msg_2)
                var block_token_list = List[Int](capacity=self.block_tokens)
                for i in range(self.block_tokens):
                    block_token_list.append(tokens[start + i])
                var keys = List[UInt16](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                var values = List[UInt16](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                if self.row_move_bulk:
                    for layer in range(self.num_layers):
                        for p in range(self.block_tokens):
                            cache._prefix_rows_into(
                                layer, start + p, keys, values
                            )
                else:
                    for layer in range(self.num_layers):
                        for p in range(self.block_tokens):
                            var k_row = cache.key_row_bits(
                                layer, start + p
                            )
                            var v_row = cache.value_row_bits(
                                layer, start + p
                            )
                            for i in range(self.row_len):
                                keys.append(k_row[i])
                                values.append(v_row[i])
                var block = PrefixBlockBf16(
                    hash,
                    content,
                    salt,
                    block_token_list^,
                    keys^,
                    values^,
                    self._tick(),
                )
                self.index[hash] = len(self.blocks)
                self.blocks.append(block^)
                self.stats.blocks_stored += 1
                added += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix store route=cache_bf16 block="
                    + String(b)
                    + " pool_blocks="
                    + String(len(self.blocks)),
                )
            parent = hash
            content_parent = content
        return added

    # -- materialize ----------------------------------------------------

    def materialize(
        mut self, mut cache: KvCacheBf16, tokens: List[Int], salt: String
    ) raises -> Int:
        """Copy the longest pooled prefix of `tokens`
        under `salt` into a FRESH BF16 cache, through
        the cache's append seam (pooled bits widen to
        f32 and append re-narrows them, which is exact
        for every pattern this codec can store: all
        finite patterns, the infinity patterns, and
        the canonical NaN patterns 0x7FC0 / 0xFFC0.
        It is NOT the identity for other NaN payloads,
        which the codec never stores).
        PrefixPool.materialize's
        contract and refusals; the dtype door is
        checked first."""
        check_prefix_cache_dtype(self.cache_dtype, cache.cache_dtype())
        self._check_geometry(cache)
        for layer in range(self.num_layers):
            if cache.next_position(layer) != 0:
                var _refusal_msg_1 = (
                    "prefix_target_not_empty: layer "
                    + String(layer)
                    + " already holds "
                    + String(cache.next_position(layer))
                    + " positions; a prefix materializes into a"
                    " fresh cache only"
                )
                _ = log_debug("kv.cache", "refusing: " + _refusal_msg_1)
                raise Error(_refusal_msg_1)
        var found = self.match(tokens, salt)
        if found.matched_tokens == 0:
            return 0
        for b in range(len(found.hashes)):
            var idx = self._find(found.hashes[b])
            if found.shared[b]:
                self.stats.cow_copies += 1
            var base = b * self.block_tokens
            for p in range(self.block_tokens):
                var pos = base + p
                for layer in range(self.num_layers):
                    var off = (layer * self.block_tokens + p) * self.row_len
                    if self.row_move_bulk:
                        cache._prefix_put_row(
                            layer,
                            pos,
                            self.blocks[idx].keys,
                            self.blocks[idx].values,
                            off,
                        )
                    else:
                        var k_row = List[Float32](capacity=self.row_len)
                        var v_row = List[Float32](capacity=self.row_len)
                        for i in range(self.row_len):
                            k_row.append(
                                bf16_bits_to_f32(self.blocks[idx].keys[off + i])
                            )
                            v_row.append(
                                bf16_bits_to_f32(
                                    self.blocks[idx].values[off + i]
                                )
                            )
                        cache.append(layer, k_row, v_row, pos)
                self.stats.positions_copied += 1
        _ = log_debug(
            "kv.prefix",
            "prefix materialize route=cache_bf16 tokens="
            + String(found.matched_tokens)
            + " blocks="
            + String(len(found.hashes)),
        )
        var filled = found.matched_tokens
        self.release(found)
        return filled
