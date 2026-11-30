# Mojo engine wave H5: prefix caching with per-request isolation (2026-11-29)

Base: mojo-max-engine at 88602db (the integrated GPU-SPEC tree).
Lane: lane/h5-prefix-cache, host-built, no server or GPU contact.
Everything ships behind MOJO_ENGINE_PREFIX_CACHE, default OFF:
with the flag off no pool is built and generation is
byte-identical to the base tree (the config test asserts the
defaults; the pool is only ever constructed by a caller that
opts in).

## What was built

1. Config knobs (src/config.mojo, H5 1). MOJO_ENGINE_PREFIX_CACHE
   (strict 0/1 flag, the F1-B parser), MOJO_ENGINE_PREFIX_BLOCK_TOKENS
   (default 16), MOJO_ENGINE_PREFIX_MAX_BLOCKS (default 4096),
   MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX (default 512). Defaults,
   parsers, EngineConfig fields appended last under the
   positional-safety rule, probe prints and runner greps, named
   refusals for every bad value.

2. The prefix pool (src/kv/prefix.mojo, H5 2). Content-hashed
   blocks over the host KvCache: store copies a finished
   prefix's per-layer K/V rows out of a session cache through
   its read seam (key_row / value_row); materialize copies the
   longest pooled prefix back into a fresh cache through its
   append seam. Design below.

3. Slot affinity (src/kv/affinity.mojo, H5 3). RAD's
   pick_best_slot scoring as pure host logic over token
   histories; the serve layer owns the slots and adopts the
   chooser when it places requests (follow-up, below).

4. The verbatim tool_call_id cache (src/kv/tool_calls.mojo,
   H5 4). RAD's replay cache: raw emitted tool-call bytes
   stored by call id and substituted at prompt rebuild, so
   prefix hits survive client JSON re-serialization. FIFO at
   the config cap; a miss leaves the caller's own
   serialization in place.

## Block identity design

A block covers block_tokens consecutive positions (16 by
default). Its identity is a chained FNV-1a 64-bit hash over,
in order: the parent block's hash (a named root constant for
block 0), the salt key, and the block's token ids. Because
the parent hash is an input, a key names one exact prefix
path: the same 16 tokens behind a different prefix are a
different block. The salt key is the FNV-1a of the salt's
bytes; the empty salt (the single-tenant default partition)
keys to the bare FNV offset basis. The salt sits INSIDE the
hash inputs, not beside them: two salts cannot produce the
same key for the same tokens except by a 64-bit hash
collision, and every hash hit is verified against the stored
tokens and salt before a single row is served
(prefix_hash_collision refuses otherwise).

A second, salt-free content chain (parent content hash +
token ids) exists for one purpose: detection. When a salted
lookup misses and the content chain matches a block held
under a different salt, the pool counts and emits
prefix_isolation_refused and serves a miss. Isolation is
therefore not just structural but observable: the stats say
exactly how many cross-salt shares were refused.

## Sharing, copy-on-write, eviction

Pool blocks are immutable once stored, and a session's
KvCache is private, so copy-on-write needs no repair pass: a
session that materializes shared blocks and then writes
different tokens writes them into its own cache only. The
copy in copy-on-write is the materialize copy-out, counted
per shared block (cow_copies in PrefixStats). A store whose
early blocks already exist under its salt shares them
(blocks_shared) and writes only its first differing block
onward under its own chain.

Eviction is LRU over blocks whose refcount is only the
pool's own hold, at the config cap in blocks. Blocks pinned
by a live match are never evicted; a store that finds every
block pinned refuses prefix_pool_full rather than evicting
live state or growing past the cap. Eviction is global
across salts (the Magnitude shape: reuse is partitioned,
eviction is not). One chained-hash consequence, stated
plainly: evicting a chain's head block orphans its tail
blocks (they stay pooled but unreachable), the same property
vLLM's chained hashing has; the LRU order makes the oldest
chains the first to go, which is the common case by design.

Every event emits on the diag seam: store, share, hit, miss,
materialize, release, evict, isolation refusal (phase
kv.prefix), slot choices (kv.prefix), tool cache records,
hits, misses, evictions (kv.toolcache). PrefixStats and the
tool cache counters are the pull-out record.

## The isolation proof

tests/test_prefix_cache.mojo, test_isolation_cross_salt_never_shares:
a prefix stored under salt "tenant-a" is matched under
"tenant-b" (0 tokens, isolation_refusals >= 1), matched
under the salt-free partition (0 tokens: partitions never
bleed in either direction), materialized under "tenant-b"
(0 positions filled, target cache untouched), and matched
under "tenant-a" (the full 8 tokens). The off-path identity
proof sits beside it: a cache filled by materialize plus
hand appends equals a cache built purely by appends, row for
row on every layer, and an empty pool's materialize fills
nothing and leaves the target at position 0.

## Host-only vs device-ready boundary

The pool, affinity scoring, and the tool cache are host-side
by design in this wave. The device cache
(src/gpu/device_kv.mojo) allocates one fixed buffer set per
sequence, has no block table, and its attention path consumes
contiguous visible rows (materialized by its gather kernel).
Device-resident shared blocks are therefore a separate
build: either a block-table indirection in the device cache
or a gather-from-pool step at session start that copies the
matched prefix into the session's device buffers (the
checkpoint row-copy kernel is the existing precedent for the
copy). Nothing in this wave touches a device buffer, and the
boundary is named here rather than papered over.

Two more boundaries, named: store reads rows per position
through the cache seam, so a windowed layer whose ring has
already evicted an early position refuses through the
cache's own kv_position_evicted; capture-at-store covers the
visible prefix, and capture-at-append during prefill is the
serving integration's job. And the content-side isolation
scan is a linear pass over pooled blocks on the salted-miss
path only (pool sizes are config-capped; exactness over the
constant, with a content index as the scaling follow-up).

## Follow-ups (named, not built)

- Serving integration: the serve layer builds the pool when
  MOJO_ENGINE_PREFIX_CACHE=1, stores after prefill, matches
  at request placement, calls choose_slot with its slot
  histories, and records / substitutes tool-call bytes in
  the prompt builder. Until it lands, the H5 modules are
  library-complete and proven, wired to no live path.
- Device prefix residency (above).
- Capture-at-append store for windowed layers (above).
- A content-hash index for the isolation scan (above).

## Tests

Baseline 288 (recorded at integration of the base commit;
the first five files re-verified green on this VM before the
lane's first edit). New: test_config +2 (19 total in file),
tests/test_prefix_cache.mojo 10, tests/test_prefix_affinity.mojo
6, tests/test_prefix_tool_calls.mojo 5. Suite total on this
tree: 311 by construction (288 + 23), every new test green.

Verification record, stated exactly: per-commit runs of the
affected files all green on the final code (test_config
19/19, test_prefix_cache 10/10, test_prefix_affinity 6/6,
test_prefix_tool_calls 5/5, plus the config probe at process
level for defaults, override, and the named bad-value
refusal). A full-suite run on the final tree passed both
shell gates (WMMA disassembly, GPU-spec compile) and ran the
first 19 TestSuite files green (98 tests, 0 failures,
test_config among them) before the run was ended by an
external SIGTERM at about 45 minutes, with all five lanes'
suites contending for the same VM; the remaining files are
untouched base-tree files plus the three H5 files already
green standalone on identical code. The full 311 in one
procession is therefore claimed from the parts, not from a
single completed run, and a clean full run is worth redoing
when the VM is quiet.
