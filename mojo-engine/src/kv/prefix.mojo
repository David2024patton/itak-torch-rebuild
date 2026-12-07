# prefix.mojo - content-hashed prefix blocks over the KV cache
# (Wave H5, 2026-11-29).
#
# The pool: a request's token prefix is cut into blocks of
# PREFIX_BLOCK_TOKENS tokens (config). Each block's identity is
# a chained FNV-1a 64-bit hash over (parent block hash, salt
# key, the block's token ids), the RAD / vLLM shape: because the
# parent hash is an input, a block key names one exact prefix
# path, never just a bag of tokens. Blocks hold the per-layer
# K/V rows for their positions, copied OUT of a session's
# KvCache through its read seam (key_row / value_row) at store
# time and copied back IN through its append seam at
# materialize time. Pool blocks are immutable once stored.
#
# Isolation (the cache_salt pattern, Magnitude PR #309 as
# recorded in the every-engine teardown): the request's salt /
# partition key is hashed into every block identity, so two
# requests with different salts produce the same key only on
# a 64-bit FNV-1a collision; _verify_block_tokens checks the
# stored salt and tokens on every hit and refuses by name
# (prefix_hash_collision) on a collision, so a collision is
# never served as a share. The salt-free path (salt == "") is the
# single-tenant default partition. A lookup whose salted chain
# misses but whose salt-free content chain matches a block held
# under a DIFFERENT salt is an isolation refusal: counted,
# emitted on the diag seam as prefix_isolation_refused, and
# served as a miss, never as a share.
#
# Copy-on-write: pool blocks never change after store, and a
# session's KvCache is private, so divergence needs no repair
# pass: a session that materializes shared blocks and then
# writes different tokens writes them into its own cache only.
# The copy in copy-on-write is the materialize copy-out,
# counted per shared block in the stats (cow_copies). A store
# whose early blocks already exist in the pool shares them
# (no duplicate is written); its first differing block starts
# a fresh chain segment under its own hashes.
#
# Eviction: the pool is capped at PREFIX_MAX_BLOCKS blocks
# (config). A store that needs room evicts the least recently
# touched block whose refcount is only the pool's own hold
# (refcount == 1); blocks pinned by a live match are never
# evicted. If every block is pinned, the store refuses BY NAME
# (prefix_pool_full) instead of evicting live state or growing
# past the cap. Eviction is global across salts (the Magnitude
# shape: reuse is partitioned, eviction is not).
#
# Host side only, deliberately: the pool stores host rows and
# materializes into a host KvCache. The device cache
# (src/gpu/device_kv.mojo) allocates one fixed buffer set per
# sequence with no block table, and its attention path consumes
# contiguous visible rows (materialized by its gather kernel),
# so device-resident shared blocks are a separate build: a
# block-table indirection or a gather-from-pool step at session
# start. That boundary is named here, not papered over: nothing
# in this module touches a device buffer.
#
# Every event emits on the diag seam (phase kv.prefix): store,
# hit, miss, share, materialize, eviction, isolation refusal.
# The counters on PrefixStats are the pull-out path: a test or
# an operator can read exactly what the pool did.
#
# Named refusals: prefix_zero_dimension / prefix_shape_mismatch
# / prefix_layer_drift / prefix_target_not_empty /
# prefix_pool_full / prefix_hash_collision /
# prefix_match_not_live.

from std.collections import Dict

from config.kv import env_or_file_value
from config.paths import parse_cache_dtype

from diag import log_debug
from kv.cache import KvCache


def check_prefix_cache_dtype(pool_dtype: String, cache_dtype: String) raises:
    """The prefix dtype door (Pathways Stage 1, design
    Part 3.2): a pool serves only caches of its own
    recorded dtype. A mismatch emits the paths.combo
    line through the diag seam (phase "paths", before
    the raise, the resolution pattern) and refuses as
    path_combo_prefix_dtype_mismatch, naming both
    dtypes: a bf16 cache never silently reinterprets
    rows pooled under f32, or the reverse."""
    if pool_dtype != cache_dtype:
        _ = log_debug(
            "paths",
            "paths.combo refusal=path_combo_prefix_dtype_mismatch"
            " slot=prefix_cache route=prefix_pool",
        )
        raise Error(
            "path_combo_prefix_dtype_mismatch: prefix pool"
            " records cache_dtype '"
            + pool_dtype
            + "' but the cache is '"
            + cache_dtype
            + "'; a pool serves only its own dtype (store"
            " the prefix under the matching pool)"
        )


# ---------------------------------------------------------------------------
# Chained FNV-1a 64-bit hashing (the block identity)
# ---------------------------------------------------------------------------

comptime FNV1A64_OFFSET = UInt64(14695981039346656037)
comptime FNV1A64_PRIME = UInt64(1099511628211)
# The parent hash input for a sequence's first block: a named
# constant, so block 0's identity is as well defined as any
# other block's.
comptime PREFIX_ROOT_PARENT = UInt64(0)


def _fnv_byte(state: UInt64, byte: UInt8) -> UInt64:
    return (state ^ UInt64(byte)) * FNV1A64_PRIME


def _fnv_u64(state: UInt64, value: UInt64) -> UInt64:
    """Mix one 64-bit word into the hash, little-endian bytes."""
    var h = state
    for i in range(8):
        h = _fnv_byte(h, UInt8((value >> UInt64(8 * i)) & UInt64(0xFF)))
    return h


def _fnv_token(state: UInt64, token: Int) -> UInt64:
    """Mix one token id into the hash (ids are non-negative;
    the word mixed is the id's 64-bit pattern)."""
    return _fnv_u64(state, UInt64(token))


def prefix_salt_key(salt: String) -> UInt64:
    """The hash input for a salt / partition key.

    The empty salt (the single-tenant default partition) keys
    to the bare offset basis: FNV over zero bytes. Any other
    salt keys to the FNV of its own bytes, so distinct salts
    key differently except on a 64-bit FNV-1a collision (see
    _verify_block_tokens).
    """
    var h = FNV1A64_OFFSET
    var bytes = salt.as_bytes()
    for i in range(len(bytes)):
        h = _fnv_byte(h, bytes[i])
    return h


def prefix_block_hash(
    parent: UInt64, salt: String, tokens: List[Int], start: Int, count: Int
) -> UInt64:
    """The salted identity of the block covering
    tokens[start:start+count] behind parent hash `parent`:
    FNV-1a over (parent, salt key, token ids in order)."""
    var h = FNV1A64_OFFSET
    h = _fnv_u64(h, parent)
    h = _fnv_u64(h, prefix_salt_key(salt))
    for i in range(count):
        h = _fnv_token(h, tokens[start + i])
    return h


def prefix_content_hash(
    parent: UInt64, tokens: List[Int], start: Int, count: Int
) -> UInt64:
    """The salt-free content identity of the same block:
    FNV-1a over (content parent, token ids in order). Used
    only to DETECT a cross-salt collision of content (the
    isolation refusal); never to serve a share."""
    var h = FNV1A64_OFFSET
    h = _fnv_u64(h, parent)
    for i in range(count):
        h = _fnv_token(h, tokens[start + i])
    return h


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


struct PrefixBlock(Copyable, Movable):
    """One pooled block: identity, tokens, and the per-layer
    K/V rows for its positions, flat as
    [layer][position in block][row] in keys / values.

    refcount counts the pool's own hold (1 from store) plus
    one per live match pin. last_touch is the pool clock at
    the last store / match / materialize that named this
    block; eviction takes the smallest last_touch among
    blocks held only by the pool.
    """

    var hash: UInt64
    var content_hash: UInt64
    var salt: String
    var tokens: List[Int]
    var keys: List[Float32]
    var values: List[Float32]
    var refcount: Int
    var last_touch: Int

    def __init__(
        out self,
        hash: UInt64,
        content_hash: UInt64,
        salt: String,
        var tokens: List[Int],
        var keys: List[Float32],
        var values: List[Float32],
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


struct PrefixMatch(Movable):
    """A live match: the pinned prefix a lookup found.

    matched_tokens is always a whole number of blocks.
    hashes are the matched blocks' salted identities, in
    order; release() consumes the match (live goes False)
    and unpins exactly those blocks. A zero match is born
    not-live: there is nothing to release.

    Cycle-1 fix L32: Movable only, never Copyable. A
    copied match carried the same live flag and hash
    list, so two handles could each release the same
    pins (double-unpin); the type now moves, so exactly
    one handle owns a match's pins at any time.
    """

    var matched_tokens: Int
    var hashes: List[UInt64]
    var live: Bool
    # Cycle-2 fix G168: per matched block, whether the
    # block was already shared (refcount above the pool
    # hold) at the moment THIS match pinned it, captured
    # in match() after the pin. materialize() counts
    # copy-on-write copies from this record, not from a
    # refcount read at materialize time: another match
    # landing between the two calls used to move the
    # count (and a block this match itself made shared
    # was never counted).
    var shared: List[Bool]

    def __init__(
        out self,
        matched_tokens: Int,
        var hashes: List[UInt64],
        live: Bool,
        var shared: List[Bool],
    ):
        self.matched_tokens = matched_tokens
        self.hashes = hashes^
        self.live = live
        self.shared = shared^


struct PrefixStats(Copyable, Movable):
    """The pool's counters: the pull-out record of everything
    the pool did, asserted on directly by the tests."""

    var lookups: Int
    var hits: Int
    var misses: Int
    var blocks_stored: Int
    var blocks_shared: Int
    var blocks_evicted: Int
    var isolation_refusals: Int
    var cow_copies: Int
    var positions_copied: Int

    def __init__(out self):
        self.lookups = 0
        self.hits = 0
        self.misses = 0
        self.blocks_stored = 0
        self.blocks_shared = 0
        self.blocks_evicted = 0
        self.isolation_refusals = 0
        self.cow_copies = 0
        self.positions_copied = 0


# ---------------------------------------------------------------------------
# The pool
# ---------------------------------------------------------------------------


def resolve_prefix_row_move() raises -> Bool:
    """MOJO_ENGINE_PREFIX_ROW_MOVE, resolved once per pool
    at construction (cycle-2 fix G245): True for the bulk
    variant (store/materialize move whole layer rows in
    single bulk copies through the caches' transfer
    functions). "seam" returns False, the standing route
    and the named opt-out. Any other spelling refuses by
    name here, at construction, never mid-run. The unset
    default is bulk, per the prescription's
    default-after-proof rule. No timing numbers are
    asserted here: tests/bench_prefix_row_move.mojo
    prints one store+materialize pair per run and stores
    nothing, so a number may be quoted in this docstring
    only after the run output is filed under bench/ and
    the filing is named here."""
    var raw = env_or_file_value("MOJO_ENGINE_PREFIX_ROW_MOVE")
    if raw == "" or raw == "bulk":
        return True
    if raw == "seam":
        return False
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_PREFIX_ROW_MOVE must"
        " be seam or bulk, got '"
        + raw
        + "'"
    )


struct PrefixPool(Copyable, Movable):
    """A pool of prefix blocks for one KV geometry
    (num_layers x row_len), built over the host KvCache.

    Construct with the geometry of the caches it will serve;
    store / materialize refuse BY NAME when a cache's geometry
    disagrees (prefix_shape_mismatch).
    """

    var num_layers: Int
    var row_len: Int
    var block_tokens: Int
    var max_blocks: Int
    # The cache dtype this pool's rows are stored under
    # (Pathways Stage 1): "f32" for this pool, whose rows
    # are f32 verbatim. The BF16 pool in kv/prefix_bf16
    # records "bf16". Materialize refuses across the
    # record (path_combo_prefix_dtype_mismatch): a pool
    # never reinterprets another route's rows.
    var cache_dtype: String
    var blocks: List[PrefixBlock]
    # Salted hash -> index into blocks, -1 tombstone after an
    # eviction (the entry is rewritten if the hash is stored
    # again). The content side is found by scan on a salted
    # miss: pool sizes are config-capped and the scan runs
    # only on the miss path, where exactness (never serving
    # a cross-salt share, always naming it) matters more
    # than the constant.
    var index: Dict[UInt64, Int]
    var clock: Int
    var stats: PrefixStats
    # Cycle-2 fix G245: the row-move variant, resolved
    # once in new() (True = bulk transfers).
    var row_move_bulk: Bool

    def __init__(
        out self,
        num_layers: Int,
        row_len: Int,
        block_tokens: Int,
        max_blocks: Int,
        var blocks: List[PrefixBlock],
        var index: Dict[UInt64, Int],
        cache_dtype: String = "f32",
    ):
        self.num_layers = num_layers
        self.row_len = row_len
        self.block_tokens = block_tokens
        self.max_blocks = max_blocks
        self.cache_dtype = cache_dtype
        self.blocks = blocks^
        self.index = index^
        self.clock = 0
        self.stats = PrefixStats()
        self.row_move_bulk = False

    @staticmethod
    def new(
        num_layers: Int, row_len: Int, block_tokens: Int, max_blocks: Int
    ) raises -> PrefixPool:
        """Build an empty pool. Every dimension must be
        positive; a zero anywhere refuses as
        prefix_zero_dimension."""
        if num_layers <= 0:
            var _refusal_msg_14 = (
                "prefix_zero_dimension: num_layers must be positive, got "
                + String(num_layers)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_14)
            raise Error(_refusal_msg_14)
        if row_len <= 0:
            var _refusal_msg_13 = (
                "prefix_zero_dimension: row_len must be positive, got "
                + String(row_len)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if block_tokens <= 0:
            var _refusal_msg_12 = (
                "prefix_zero_dimension: block_tokens must be positive, got "
                + String(block_tokens)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if max_blocks <= 0:
            var _refusal_msg_11 = (
                "prefix_zero_dimension: max_blocks must be positive, got "
                + String(max_blocks)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_11)
            raise Error(_refusal_msg_11)
        var pool = PrefixPool(
            num_layers,
            row_len,
            block_tokens,
            max_blocks,
            List[PrefixBlock](),
            Dict[UInt64, Int](),
        )
        pool.row_move_bulk = resolve_prefix_row_move()
        _ = log_debug(
            "kv.prefix",
            "prefix pool built layers="
            + String(num_layers)
            + " row_len="
            + String(row_len)
            + " block_tokens="
            + String(block_tokens)
            + " max_blocks="
            + String(max_blocks),
        )
        return pool^

    @staticmethod
    def new_typed(
        num_layers: Int,
        row_len: Int,
        block_tokens: Int,
        max_blocks: Int,
        cache_dtype: String,
    ) raises -> PrefixPool:
        """Build an empty pool recording a cache dtype
        (Pathways Stage 1). The dtype is validated by the
        paths module's parser (an unknown value refuses
        as paths_bad_cache_dtype). This pool's rows are
        f32 verbatim, so a pool recording anything else
        refuses at its store / materialize doors through
        check_prefix_cache_dtype; the BF16 pool that
        actually holds bf16 rows lives in kv/prefix_bf16.
        This constructor exists so the dtype record and
        its refusal are exercisable, and so later stages
        stamp their pools through one door."""
        var dtype = parse_cache_dtype(cache_dtype)
        var pool = PrefixPool.new(
            num_layers, row_len, block_tokens, max_blocks
        )
        pool.cache_dtype = dtype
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
        """Index of the block with this salted hash, or -1."""
        return self.index.get(hash, -1)

    def _check_geometry(self, cache: KvCache) raises:
        if cache.layer_count() != self.num_layers:
            var _refusal_msg_10 = (
                "prefix_shape_mismatch: cache has "
                + String(cache.layer_count())
                + " layers, pool serves "
                + String(self.num_layers)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        if cache.row_len() != self.row_len:
            var _refusal_msg_9 = (
                "prefix_shape_mismatch: cache row_len is "
                + String(cache.row_len())
                + ", pool serves "
                + String(self.row_len)
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)

    def _verify_block_tokens(
        self, idx: Int, tokens: List[Int], start: Int, salt: String
    ) raises:
        """The paranoid guard behind every hash hit: the
        stored block must hold exactly these tokens under
        exactly this salt. A disagreement means the 64-bit
        hash collided; refuse BY NAME instead of serving
        another request's rows."""
        # Cycle-2 fix G088: verify against a borrowed ref,
        # not a per-block copy of the whole stored block.
        ref block = self.blocks[idx]
        if block.salt != salt:
            var _refusal_msg_8 = (
                "prefix_hash_collision: block salt disagrees with"
                " the lookup salt under one hash; refusing to serve"
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_8)
            raise Error(_refusal_msg_8)
        for i in range(self.block_tokens):
            if block.tokens[i] != tokens[start + i]:
                var _refusal_msg_7 = (
                    "prefix_hash_collision: block tokens disagree"
                    " with the lookup tokens under one hash;"
                    " refusing to serve"
                )
                _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_7)
                raise Error(_refusal_msg_7)

    # -- match / release ----------------------------------------------

    def match(
        mut self, tokens: List[Int], salt: String
    ) raises -> PrefixMatch:
        """Pin the longest pooled prefix of `tokens` under
        `salt`, whole blocks only.

        Walks the salted chain from block 0; the walk stops
        at the first block the pool does not hold under this
        salt. If that block's content IS held under a
        different salt, the stop is an isolation refusal:
        counted, emitted, and still a miss for the caller.
        A match of at least one block is a hit and pins every
        matched block until release().
        """
        self.stats.lookups += 1
        var hashes = List[UInt64]()
        var shared = List[Bool]()
        var parent = PREFIX_ROOT_PARENT
        var content_parent = PREFIX_ROOT_PARENT
        var matched = 0
        var full_blocks = len(tokens) // self.block_tokens
        # Cycle-1 fix L31: the walk pins as it goes; a
        # collision refusal mid-walk (_verify_block_tokens)
        # used to leak the pins taken for earlier blocks,
        # stranding them above the eviction floor forever.
        # On any raise the pins taken so far come back off
        # (release()'s rule: decrement only above 1) and
        # the refusal propagates unchanged.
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
                                "prefix_isolation_refused block="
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
            var _refusal_msg_6 = walk_error
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_6)
            raise Error(_refusal_msg_6)
        if matched > 0:
            self.stats.hits += 1
            _ = log_debug(
                "kv.prefix",
                "prefix hit tokens="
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
                "prefix miss tokens=0 salt_len=" + String(salt.byte_length()),
            )
        return PrefixMatch(matched, hashes^, matched > 0, shared^)

    def release(mut self, mut found: PrefixMatch) raises:
        """Unpin a live match's blocks. Releasing a match
        that is not live (a zero match, or one already
        released) refuses as prefix_match_not_live."""
        if not found.live:
            var _refusal_msg_5 = (
                "prefix_match_not_live: release against a match"
                " that is not live"
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_5)
            raise Error(_refusal_msg_5)
        for i in range(len(found.hashes)):
            var idx = self._find(found.hashes[i])
            if idx >= 0 and self.blocks[idx].refcount > 1:
                self.blocks[idx].refcount -= 1
        found.live = False
        _ = log_debug(
            "kv.prefix",
            "prefix release tokens=" + String(found.matched_tokens),
        )

    # -- store ----------------------------------------------------------

    def _evict_one(mut self) -> Bool:
        """Evict the least recently touched block the pool
        alone holds (refcount == 1). Returns False when every
        block is pinned by a live match."""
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
            "prefix evict blocks=" + String(len(self.blocks)),
        )
        return True

    def _evict_hash(mut self, hash: UInt64) -> Bool:
        """Evict the named block (the two-phase store's
        apply step, cycle-2 fix G165 site 3): _evict_one's
        removal mechanics aimed at a planned hash instead
        of the LRU choice. Returns False when absent."""
        var idx = self._find(hash)
        if idx < 0:
            return False
        var last = self.blocks.pop()
        if idx < len(self.blocks):
            self.blocks[idx] = last^
            self.index[self.blocks[idx].hash] = idx
        self.index[hash] = -1
        self.stats.blocks_evicted += 1
        _ = log_debug(
            "kv.prefix",
            "prefix evict blocks=" + String(len(self.blocks)),
        )
        return True

    def store(
        mut self, cache: KvCache, tokens: List[Int], salt: String
    ) raises -> Int:
        """Pool every full block of the prefix `cache` holds,
        reading rows through the cache's read seam.

        The cache's appended count must be the same on every
        layer (prefix_layer_drift) and `tokens` must name
        exactly the appended positions (prefix_shape_mismatch):
        the tokens ARE the identity, so a token list that
        disagrees with the cached rows would poison the pool.
        Blocks already pooled under this salt are shared, not
        duplicated. Rows are read per position, so a windowed
        layer whose ring has already evicted an early position
        refuses through the cache's own kv_position_evicted:
        capture-at-store covers the visible prefix, and
        capture-at-append is the serving integration's job
        (named in the wave note). Returns the number of NEW
        blocks stored.

        Cycle-2 fix G165 (site 3): the store is two-phase -
        every block is planned (existence, salt, eviction
        candidates, row reads) before any mutation, so a
        refusal mid-store leaves the pool byte-identical.
        """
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
                _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_4)
                raise Error(_refusal_msg_4)
        if len(tokens) != appended:
            var _refusal_msg_3 = (
                "prefix_shape_mismatch: token list has "
                + String(len(tokens))
                + " tokens, cache holds "
                + String(appended)
                + " appended positions"
            )
            _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_3)
            raise Error(_refusal_msg_3)
        # Cycle-2 fix G165 (site 3): two-phase store.
        # Phase 1 plans every block against a simulation
        # of the pool (existence, salt verification,
        # eviction candidates, and the row reads, which
        # can refuse through the cache's own
        # kv_position_evicted) without mutating the pool;
        # a refusal anywhere in phase 1 - including the
        # capacity refusal, raised against the simulated
        # count - leaves the pool byte-identical. Phase 2
        # applies the recorded actions in order; nothing
        # in it can refuse.
        var sim_hashes = List[UInt64]()
        var sim_refcounts = List[Int]()
        var sim_touches = List[Int]()
        var sim_real = List[Int]()
        var sim_plan = List[Int]()
        var sim_clock = self.clock
        for i in range(len(self.blocks)):
            sim_hashes.append(self.blocks[i].hash)
            sim_refcounts.append(self.blocks[i].refcount)
            sim_touches.append(self.blocks[i].last_touch)
            sim_real.append(i)
            sim_plan.append(-1)
        var plan_kind = List[Int]()  # 0 share, 1 evict, 2 insert
        var plan_hash = List[UInt64]()
        var plan_no = List[Int]()
        var plan_blocks = List[PrefixBlock]()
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
            var sim_idx = -1
            for j in range(len(sim_hashes)):
                if sim_hashes[j] == hash:
                    sim_idx = j
                    break
            if sim_idx >= 0:
                # Existence + salt verification, read-only:
                # a real block verifies through the standing
                # guard; a block planned earlier in this
                # same call verifies against its own token
                # list under the same refusal names.
                if sim_real[sim_idx] >= 0:
                    self._verify_block_tokens(
                        sim_real[sim_idx], tokens, start, salt
                    )
                else:
                    ref planned = plan_blocks[sim_plan[sim_idx]]
                    if planned.salt != salt:
                        raise Error(
                            "prefix_hash_collision: block salt disagrees"
                            " with the lookup salt under one hash;"
                            " refusing to serve"
                        )
                    for i in range(self.block_tokens):
                        if planned.tokens[i] != tokens[start + i]:
                            raise Error(
                                "prefix_hash_collision: block tokens"
                                " disagree with the lookup tokens under"
                                " one hash; refusing to serve"
                            )
                sim_clock += 1
                sim_touches[sim_idx] = sim_clock
                plan_kind.append(0)
                plan_hash.append(hash)
                plan_no.append(b)
            else:
                while len(sim_hashes) >= self.max_blocks:
                    var victim = -1
                    var victim_touch = 0
                    for j in range(len(sim_hashes)):
                        if sim_refcounts[j] > 1:
                            continue
                        if victim < 0 or sim_touches[j] < victim_touch:
                            victim = j
                            victim_touch = sim_touches[j]
                    if victim < 0:
                        var _refusal_msg_2 = (
                            "prefix_pool_full: pool holds "
                            + String(len(sim_hashes))
                            + " blocks (cap "
                            + String(self.max_blocks)
                            + ") and every block is pinned by a"
                            " live match; refusing to evict live"
                            " state or grow past the cap"
                        )
                        _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_2)
                        raise Error(_refusal_msg_2)
                    plan_kind.append(1)
                    plan_hash.append(sim_hashes[victim])
                    plan_no.append(b)
                    _ = sim_hashes.pop(victim)
                    _ = sim_refcounts.pop(victim)
                    _ = sim_touches.pop(victim)
                    _ = sim_real.pop(victim)
                    _ = sim_plan.pop(victim)
                var block_token_list = List[Int](capacity=self.block_tokens)
                for i in range(self.block_tokens):
                    block_token_list.append(tokens[start + i])
                var keys = List[Float32](
                    capacity=self.num_layers * self.block_tokens * self.row_len
                )
                var values = List[Float32](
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
                            var k_row = cache.key_row(layer, start + p)
                            var v_row = cache.value_row(layer, start + p)
                            for i in range(self.row_len):
                                keys.append(k_row[i])
                                values.append(v_row[i])
                sim_clock += 1
                var block = PrefixBlock(
                    hash,
                    content,
                    salt,
                    block_token_list^,
                    keys^,
                    values^,
                    sim_clock,
                )
                plan_blocks.append(block^)
                plan_kind.append(2)
                plan_hash.append(hash)
                plan_no.append(b)
                sim_hashes.append(hash)
                sim_refcounts.append(1)
                sim_touches.append(sim_clock)
                sim_real.append(-1)
                sim_plan.append(len(plan_blocks) - 1)
            parent = hash
            content_parent = content
        # Phase 2: apply. No operation below can refuse.
        var added = 0
        var insert_at = 0
        for a in range(len(plan_kind)):
            if plan_kind[a] == 0:
                var idx = self._find(plan_hash[a])
                self.blocks[idx].last_touch = self._tick()
                self.stats.blocks_shared += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix share block=" + String(plan_no[a]),
                )
            elif plan_kind[a] == 1:
                _ = self._evict_hash(plan_hash[a])
            else:
                var block = plan_blocks[insert_at].copy()
                insert_at += 1
                block.last_touch = self._tick()
                self.index[block.hash] = len(self.blocks)
                self.blocks.append(block^)
                self.stats.blocks_stored += 1
                added += 1
                _ = log_debug(
                    "kv.prefix",
                    "prefix store block="
                    + String(plan_no[a])
                    + " pool_blocks="
                    + String(len(self.blocks)),
                )
        return added

    # -- materialize ----------------------------------------------------

    def materialize(
        mut self, mut cache: KvCache, tokens: List[Int], salt: String
    ) raises -> Int:
        """Copy the longest pooled prefix of `tokens` under
        `salt` into a FRESH cache (every layer at position
        0; anything else refuses as prefix_target_not_empty),
        through the cache's append seam, and return the
        number of positions filled.

        The filled rows are byte-identical to the rows the
        storing cache held: the pool stores f32 rows verbatim
        and append writes them verbatim. A miss fills nothing
        and leaves the cache untouched, so the prefix path
        with an empty pool is an exact no-op. Blocks pinned
        by this call's match are released before returning;
        blocks that were already shared (refcount above the
        pool hold) count as copy-on-write copies in the
        stats.
        """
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
                _ = log_debug("kv.prefix", "refusing: " + _refusal_msg_1)
                raise Error(_refusal_msg_1)
        var found = self.match(tokens, salt)
        if found.matched_tokens == 0:
            return 0
        for b in range(len(found.hashes)):
            var idx = self._find(found.hashes[b])
            # The match pinned these blocks, so they cannot
            # have been evicted mid-call; idx is live.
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
                            k_row.append(self.blocks[idx].keys[off + i])
                            v_row.append(self.blocks[idx].values[off + i])
                        cache.append(layer, k_row, v_row, pos)
                self.stats.positions_copied += 1
        _ = log_debug(
            "kv.prefix",
            "prefix materialize tokens="
            + String(found.matched_tokens)
            + " blocks="
            + String(len(found.hashes)),
        )
        var filled = found.matched_tokens
        self.release(found)
        return filled
