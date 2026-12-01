# Adoption study, lane 5 of 5: KV cache (2026-12-01)

Order: David Patton, 2026-12-01 08:36 EST. Adopt upstream MAX kernel
packages instead of rebuilding the wheel, with ONE explicit exception:
the KV cache. His cache is contiguous with his own per-request salt
isolation on top; upstream is paged. This note is the comparison study
for that exception. It changes no engine code, swaps nothing, and
recommends nothing be swapped now. David decides.

Standing approval on record (David, 2026-11-30 18:15 EST) covers
reading and studying the engine tree for this work.

## Sources read for this study

His side, in this repo at base 0e1f40e (branch mojo-max-engine):

- `mojo-engine/src/kv/cache.mojo` (host cache, 829 lines): `KvCache`,
  `LayerCache`, `LayerKind`, `kv_size_accounting`,
  `glimmer_layer_pattern`, and the speculative checkpoint machinery
  (`KvCheckpoint`, `checkpoint`, `rewind_to`, `release_checkpoint`).
- `mojo-engine/src/kv/prefix.mojo` (689 lines): the H5 prefix pool,
  `PrefixPool`, `PrefixBlock`, `prefix_block_hash`,
  `prefix_content_hash`, `prefix_salt_key`.
- `mojo-engine/src/kv/affinity.mojo`: RAD-style slot affinity
  (`choose_slot`), the serve layer's other prefix-reuse mechanism.
- `mojo-engine/src/config/prefix.mojo`: the H5 knobs and defaults.
- `mojo-engine/src/gpu/device_kv.mojo` (1,188 lines): `DeviceKvCache`,
  `kv_capacity_positions`, `kv_slot_of`, `kv_total_bytes`,
  `kv_visible_gather_kernel` (via `gather_visible`), and the device
  checkpoint plan (`device_kv_checkpoint_plan`,
  `device_kv_checkpoint_restore_indices`).
- `mojo-engine/src/gpu/load_plan.mojo`: the H2 load plan, which prices
  KV through `kv_total_bytes`.
- `bench/mojo-engine-wave-h5-prefix-2026-11-29.md`: the H5 design and
  proof note.
- `bench/mojo-engine-wave-verify-wrap-2026-11-30.md`: the verify-wrap
  proof, completed on the card 2026-11-30 (see section 3).
- `bench/mojo-engine-card-windows-2026-11-30.md`: the H2 plan figures
  as printed on the card: weights 16,743,567,360 B, KV 3,653,238,784 B,
  total 20,933,677,056 B at context 131,072.
- `bench/f16-kv-2026-11-07.md`: the f16 KV figure, 1,826,619,392 B.

Upstream side, github.com/modular/modular at commit
0308bd254f4598eadadd99201e450360b870f0bd, plus the local MAX 26.7
install. Described by file, symbol name, and behavior only; no
upstream source text is reproduced in this note (license law for
these adoption lanes).

- `max/kernels/src/kv_cache/types.mojo` (about 9,266 lines, read in
  the load-bearing spans): the traits `KVCacheT` and `KVCollectionT`;
  the paged types `PagedKVCache` and `PagedKVCacheCollection`; the
  non-paged sibling `ContinuousBatchingKVCache` and
  `ContinuousBatchingKVCacheCollection`; the row-index machinery
  (`PagedRowIndices`, `kv_sub_tile_rows`); the TMA descriptor builders
  for paged and flat pools.
- `max/python/max/nn/kv_cache/` (package init and the documented
  `KVCacheParams` surface): `page_size`, `enable_prefix_caching`,
  `kv_hash_algo`, `kv_hash_seed`, `window_size`, `KVCacheContextParallel`,
  `PagedKVLeafRegion`, `MultiKVCacheParams`, `compute_num_device_blocks`.
- `max/pipelines/kv_cache` (documented manager surface):
  `PagedKVCacheManager` with `claim`, `alloc`, `step`, `release`,
  `runtime_inputs`; the `JengaKVCacheManager` successor backed by one
  fungible slab; the checkpointer hooks (`with_checkpointer`,
  `populate_checkpointer`) on the manager interface.
- `max/python/max/pipelines/architectures/muse_glimmer/hybrid_kv_params.py`
  (per the ingest report): builds upstream Glimmer's sliding plus full
  KV mix as separate cache groups.
- The one `.mojo` source shipped in his install,
  `lib/python3.13/site-packages/max/_kv_cache_ops/kv_cache_ops.mojo`
  (read locally in a lane pixi env): it is only a Python binding shim
  exporting two decode-partition helpers (`mha_decode_num_partitions`,
  `mla_dispatch_args_scalar`). It contains no cache storage at all.
  The real upstream cache types ship as compiled `.mojoc` packages
  under `lib/mojo/` (the `kv_cache` package among the 33 listed in the
  ingest report), importable from his install today.
- Ingest report: `~/workspace/research_notes/max-mojo-repo-ingest-2026-12-01/REPORT.md`,
  row 14 (KV cache) and its license key.

One honesty flag: the ingest report names `context_parallel` and
`hisparse` as facilities of the upstream kv_cache area. In the spans
of `types.mojo` read for this study, neither name appears in that
file; `KVCacheContextParallel` is confirmed in the Python
`max/nn/kv_cache` package init. Nothing in this study's verdict
depends on either facility.

## 1. Shape of each design

### 1.1 His design: contiguous per sequence, ring for windowed layers

Two implementations of one layout, host and device twins:

- Host (`src/kv/cache.mojo`): one `KvCache` per sequence. Per layer,
  flat f32 rows in two lists (keys, values). One row is one position:
  `[num_kv_heads][head_dim]`. Global layers grow by append, one row
  per position, unbounded by anything except the caller's context.
  Windowed layers are a ring allocated once at construction, exactly
  `window` slots; the slot for a position is `position % window`, and
  `slot_position` records which absolute position each slot holds.
- Device (`src/gpu/device_kv.mojo`): the same layout in device
  buffers, byte for byte the host twin. Capacity is fixed at
  construction: `kv_capacity_positions` returns the window (2,048 on
  Glimmer) for windowed layers and the full configured context length
  for global layers. Appends scatter one row into its slot
  (`kv_scatter_kernel`); whole-buffer copies on the append path are
  forbidden by the module's own rule. A global append past the
  configured context refuses by name (`gpu_kv_capacity_exceeded`);
  the device buffer cannot grow.
- Layer pattern (`glimmer_layer_pattern`, the only place the Glimmer
  numbers live in `src/`): 52 layers, global at indices 3, 7, ... 51
  (13 layers), sliding window 2,048 on the other 39.
- Positions are absolute everywhere. Reads refuse by name below the
  first visible position (`kv_position_evicted`), at or past the
  appended count (`kv_position_not_written`), and when a ring slot's
  recorded holder disagrees with the requested position. There is no
  silent wrong row anywhere in the design.
- The sliding-window wrap on the reader side: attention consumes
  visible rows in absolute-position order, which equals raw slot
  order only before the first wrap. Past a wrap, the device path
  materializes the visible rows in absolute order into a scratch
  buffer (`gather_visible` over `kv_visible_gather_kernel`) and the
  attention kernel consumes that unchanged.
- Configurability: sizes are parameters everywhere (layer pattern,
  KV head count, head dim, context). The dtype is f32 in the host
  accounting, with an f16 device variant proven separately (the
  f16-kv bench note). There is no block or page size in the storage
  design at all, because there is no allocator: one sequence owns
  one fixed set of buffers.

### 1.2 His prefix layer: paged in spirit, host only, salted

The H5 pool (`src/kv/prefix.mojo`) is, notably, already a block
design, just not a device storage design:

- A request's token prefix is cut into blocks of
  `PREFIX_BLOCK_TOKENS` tokens (config, default 16; cap
  `PREFIX_MAX_BLOCKS`, default 4,096 blocks; both in
  `src/config/prefix.mojo`). At Glimmer geometry one such block
  holds 16 tokens x 52 layers x 2,048 B = 1,703,936 B of f32 rows.
- Block identity is a chained FNV-1a 64-bit hash over, in order: the
  parent block's hash, the salt key, and the block's token ids
  (`prefix_block_hash`). The parent input makes a key name one exact
  prefix path. The salt key (`prefix_salt_key`) is the FNV-1a of the
  request's salt bytes; the empty salt is the single-tenant default
  partition and keys to the bare offset basis.
- Isolation is structural and observable. The salt sits inside the
  hash inputs, so two salts cannot produce the same key for the same
  tokens short of a 64-bit collision, and every hash hit is verified
  against the stored tokens and salt before any row is served
  (`prefix_hash_collision` refuses otherwise). A second, salt-free
  content chain (`prefix_content_hash`) exists only to detect the
  cross-salt case: a salted miss whose content matches a block held
  under a different salt is counted, emitted on the diag seam as
  `prefix_isolation_refused`, and served as a miss, never as a share.
- Sharing is copy-on-write by construction: pool blocks are immutable
  once stored, a session cache is private, and materialize copies
  pooled rows into a fresh session cache through its append seam
  (counted as `cow_copies`). Eviction is LRU over blocks held only by
  the pool, global across salts; pinned blocks are never evicted,
  and a store that finds everything pinned refuses by name
  (`prefix_pool_full`).
- The boundary is named in the module itself: the pool is host side
  only. The device cache has no block table and its attention path
  consumes contiguous visible rows, so device-resident shared blocks
  are a separate build (a block-table indirection, or a
  gather-from-pool copy at session start). Nothing in H5 touches a
  device buffer. Serving integration was likewise filed as a
  follow-up in the H5 note: the modules are library-complete and
  proven, behind `MOJO_ENGINE_PREFIX_CACHE`, default off.
- The second reuse mechanism, slot affinity (`src/kv/affinity.mojo`),
  needs no copies at all: a follow-up turn is placed back on the
  sequence slot whose token history shares the longest prefix with
  the new prompt, and resumes from live KV.

### 1.3 Upstream design: one shared paged pool, lookup table, Python manager

- Kernel types (`max/kernels/src/kv_cache/types.mojo`): `PagedKVCache`
  is a per-layer view; `PagedKVCacheCollection` is the pair. Both K
  and V for every layer live in ONE 6D block tensor shaped
  `[total_num_blocks, 2, num_layers, page_size, num_heads, head_size]`
  (the 2 collapses to 1 for MLA). `page_size` is a compile-time
  parameter of the type. A per-layer view is the 4D slice
  `[total_num_blocks, page_size, num_heads, head_size]` with a runtime
  outer stride, because the block stride folds in the layer count.
- Addressing: a token's logical position resolves by splitting it
  with divmod by `page_size` into a logical page number and an
  offset in the page; the logical page number indexes a lookup table
  (a uint32 tensor, batch rows by page columns) to get the physical
  block; the encoded physical index is `physical_block * page_size +
  offset`. Per-request lengths live in a `cache_lengths` uint32
  tensor. There is no ring and no `position % window` anywhere in
  the paged type: positions are logical, pages are wherever the
  table says, and reuse or eviction is the manager's decision, not
  an overwrite.
- Page size and configurability (Python side,
  `max/nn/kv_cache` `KVCacheParams` and `max/pipelines` `KVCacheConfig`):
  `page_size` defaults to 128 tokens, and the documented constraint
  is that it must be a multiple of 128 and at least 128. It is a
  config value on the Python params and a compile-time parameter in
  the Mojo types, so changing it recompiles the kernels. The params
  also carry `window_size` (the sliding window, as a retention and
  masking concern above the storage), `enable_prefix_caching`
  (default off in `KVCacheParams`, default on in the pipeline
  `KVCacheConfig`), `kv_hash_algo` (`ahash64` or `sha256`), and
  `kv_hash_seed`. Hybrid models are handled as multiple cache groups
  or leaves (`MultiKVCacheParams`, `PagedKVLeafRegion`); upstream's
  own Glimmer params build the sliding and full layers as separate
  groups, so a windowed leaf need not allocate past its window.
- Prefix reuse lives in the Python manager
  (`max/pipelines/kv_cache`): `PagedKVCacheManager` claims a request,
  allocates pages, hands the graph its runtime inputs (the block
  tensor views, cache lengths, and lookup table), and on `step`
  commits newly written blocks to the prefix cache, keyed by the
  block hash chain. Shared prefix pages are served to later requests
  by pointing their lookup tables at the same physical blocks, with
  reference counts instead of copies. The newer `JengaKVCacheManager`
  runs the same idea over one fungible memory slab with a two-level
  huge and little page strategy, plus a disk tier in the occupancy
  accounting.
- Checkpointing: the manager interface carries checkpointer hooks
  (`with_checkpointer`, `populate_checkpointer`), and the Jenga
  manager's `step` checkpoints state onto its successor before
  committing, on exact page boundaries, only when prefix caching is
  on. This is block publication and persistence machinery (including
  a host and disk tier), a different thing from his speculative
  rewind checkpoint (section 3.3).
- Where per-request isolation would live in the paged design: there
  is no per-request salt in the upstream design as read. Block
  identity is a hash chain over tokens, parameterized by ONE
  pool-wide hash seed (`kv_hash_seed`) and one algorithm choice.
  A seed is global: it partitions nothing between requests sharing
  the pool. Salt isolation would have to be added at the manager
  layer, either as separate pools or leaf ids per tenant (giving up
  cross-tenant page sharing entirely and multiplying pool
  bookkeeping), or by folding a per-request salt into the manager's
  hash chain inputs, which is a change to upstream manager behavior,
  in Python, on the MAX runtime. The kernel types themselves have
  no identity concept at all; they are views plus a lookup table.
- The same file also ships the non-paged sibling,
  `ContinuousBatchingKVCache`: one contiguous buffer per batch slot,
  laid out `[num_blocks, num_layers, seq_len, num_heads, head_size]`.
  Worth naming because it proves upstream itself keeps a contiguous
  design for the continuous-batching case; paged is upstream's
  answer to many-request serving, not a universal replacement.

### 1.4 Side by side

| Question | His | Upstream paged |
|---|---|---|
| Allocation unit | Whole sequence, fixed at build | One page, on demand |
| Page / block size | None in storage; 16 tokens in the host prefix pool | 128 tokens, compile-time in the Mojo types, multiple-of-128 rule in the Python params |
| Layout | Per layer, per sequence, K and V separate flat row buffers | One 6D tensor: blocks x K/V x layers x page x heads x head_dim |
| Position to row | Global: the position itself. Windowed: `position % window`, holder recorded per slot | divmod by page size, then lookup table to a physical block |
| Sliding window | Storage itself: a ring of exactly `window` rows | A param (`window_size`) above storage; pages allocated and freed by the manager |
| Wrap behavior | Ring overwrite plus a visible-order gather; proven on device (section 3.2) | No wrap exists; old pages are freed or retained by policy |
| Prefix reuse | Host pool, salted hash chain, copy-out materialize; plus slot affinity | Manager-level, hash chain over tokens, shared physical pages by lookup table |
| Per-request isolation | Salt inside every block identity; cross-salt share refused and counted | No per-request salt found; one pool-wide hash seed |
| Speculative rewind | Built into both caches (checkpoint / rewind / release) | Not a cache-type feature; manager checkpointing is publication, not rewind |
| Who manages it | His Mojo code, host and device twins | A Python manager feeding a compiled graph; the Mojo types are views |

## 2. What a swap would buy

All arithmetic at Glimmer's shapes from the tasking: head_dim 128,
2 KV heads, window 2,048, context up to 131,072, 52 layers (13 global,
39 windowed). One position in one layer costs 2 heads x 128 dim x
4 B (f32) x 2 (K and V) = 2,048 B. His full-context figure is
(13 x 131,072 + 39 x 2,048) x 2,048 B = 3,653,238,784 B, matching
`kv_total_bytes` and the H2 plan exactly (half that, 1,826,619,392 B,
in f16).

### 2.1 Memory efficiency under concurrency: the real buy

His device cache reserves the full context for a sequence whether
the sequence uses it or not. A 600-token request and a 131,072-token
request hold the same 3,653,238,784 B (f32) of device KV. The H2
plan's total of 20,933,677,056 B against a 24 GB card is, in effect,
a one-full-context-sequence plan; concurrency today comes from
host-side slots and session shapes, not from sharing one device KV
budget across live requests.

Paged allocation pays for what a request actually holds, plus at
most one partial page per cache group:

- One upstream page spanning all 52 layers costs 128 x 52 x 2,048 B
  = 13,631,488 B (f32). Split as upstream's own Glimmer hybrid params
  split it, a global-leaf page costs 3,407,872 B and a windowed-leaf
  page 10,223,616 B.
- Partial-page waste is bounded by the last page of each group:
  average half a page of tokens (63.5) is about 6.8 MB per request
  across all layers, worst case 127 tokens is about 13.5 MB. Against
  a multi-gigabyte reservation, the waste is noise.
- Worked totals (payload plus page rounding, windowed leaf capped
  at its 2,048-token window, f32): a 512-token request needs about
  54.5 MB where his reservation is 3,653 MB (67x less); a 2,100-token
  request about 221.5 MB (16.5x less, so roughly 16 such requests
  fit inside one of his current single-sequence reservations);
  8,192 tokens about 381.7 MB; 32,768 tokens about 1,036 MB. Only at
  the full 131,072 does the paged total converge to his figure, plus
  the bounded page waste and the lookup table (1,024 page entries
  for the global leaf at full context; trivial bytes).
- Fragmentation: his design has zero external fragmentation and zero
  flexibility; a freed sequence frees one huge contiguous span, and
  a new sequence needs the whole span again. The paged pool's pages
  are interchangeable, so free space is usable by any request in
  page units; the cost is internal waste (the partial pages above)
  and table bookkeeping. This is the classic paged trade, and at
  many concurrent requests it is one-sided in paging's favor.

Honest limit on the buy: it only pays when the serving shape is
actually many concurrent device-resident requests with lengths well
under the reserved context. For a single-user engine whose proven
card windows run one sequence at a time, the reservation costs
nothing that is currently missed; the memory sits unused either
way. The buy is a serving-scale buy, not a single-stream buy.

### 2.2 Upstream maintenance

The paged types are maintained, heavily parameterized (dtype,
quantized scales with their own page pool, MLA and split-KV shapes,
tensor-parallel and context-parallel groupings), and exercised by
every MAX pipeline upstream ships. Adopting them would retire his
storage code as a maintenance surface and inherit fixes for edge
cases his tests have not met yet. This is the same argument as the
other four adoption lanes, and it is real, with the section 3.4
license and runtime caveats attached.

### 2.3 Capabilities his design lacks

- Demand allocation and pool sharing across requests (2.1). His
  design has no allocator at all.
- Device-resident prefix sharing. His H5 pool is host only and
  materializes by copying; upstream shares physical pages on device
  by lookup table, with no copy and no per-request duplication of
  the shared prefix's memory.
- Tiered residency: the manager's occupancy accounting includes a
  host tier and a disk tier, and the checkpointer machinery
  publishes blocks for reuse beyond the live request. His pool is
  one host memory tier with LRU eviction.
- Quantized KV with a parallel scales pool (FP8 in the Python
  params; scales pages in the Mojo types). His KV is f32 with an f16
  variant; there is no quantized-KV path.
- A second, authoritative statement of Glimmer's hybrid KV geometry
  to audit his loader and pattern against (the ingest report's
  point about the upstream Glimmer pipeline generally).

What is NOT on this list: speculative rewind. Upstream's
checkpointing is block publication for prefix reuse, not a
bounded verify-block snapshot and restore. His checkpoint machinery
would not be replaced by an upstream twin; it would have to be
rebuilt on top of the paged layout (3.3).

## 3. What a swap would cost

### 3.1 Interface churn: this is the deepest cut in the engine

His KV layout is not a leaf; it is a load-bearing assumption across
the model, GPU, spec, and serve layers:

- `src/model/gpu_layer.mojo`, `src/model/gpu_layer_batch.mojo`, and
  `src/model/gpu_model.mojo` hold the bulk of the `DeviceKvCache`
  references outside the cache module itself; `src/spec/gpu_verify.mojo`
  drives it for the verify forward; the runner and serve paths build
  sessions on top of those. The attention kernels consume contiguous
  visible rows produced by the visible-order gather, a contract the
  H5 note already named as the reason device prefix residency is a
  separate build.
- The upstream types do not slot into that contract. They are
  `TileTensor` views parameterized by `KVCacheStaticParams`,
  origins, and tensor engines, and they expect their lookup table,
  cache lengths, and block tensor to be built and fed per step as
  graph runtime inputs by the Python manager. His engine today
  imports only `std` plus `max.gpu` primitives (per the ingest
  report) and runs a Mojo-native resident model loop; it has no MAX
  graph, no `InferenceSession`, and no Python in the serving path.
  Adopting the types therefore means one of two real projects, not
  a refactor: (a) re-express his attention kernels against the paged
  views and build a Mojo-side page manager that produces the lookup
  tables the types expect, or (b) move the model's execution onto
  the MAX graph runtime so the upstream manager can feed it. Option
  (b) contradicts the engine's reason to exist (a Mojo-native engine
  for his GGUF, which upstream MAX does not run; ingest row 17).
  Option (a) keeps the runtime but rebuilds the manager, the
  attention interface, and the gather contract in one move.
- The load plan reprices: `src/gpu/load_plan.mojo` delegates its KV
  figure to `kv_total_bytes`, which delegates to the host cache's
  `kv_size_accounting`. A paged pool changes the plan's question
  from "does one sequence at this context fit" to "how many pages
  does the pool get", and the H2 ledger, its yield ladder (shrink
  context, then draft, then scratch), and its named refusals all
  have to be re-derived against pool sizing.

### 3.2 Re-proving the wrap behavior the verify-wrap lane just proved

The contiguous ring's wrap behavior is not an assumption; it is a
closed proof, filed in
`bench/mojo-engine-wave-verify-wrap-2026-11-30.md` and completed on
the card the same day:

- The diagnosis showed the refusal it removed (`gpu_kv_window_wrapped`)
  protected the causal sets themselves, not a layout quirk: past a
  wrap, a block's own appends evict rows its earlier elements still
  attend to, and the exact fix was a per-row append and attend
  interleave in the verify forward, using the resident step's
  attention over the visible-order gather.
- Host proofs: route boundary exact at the window, the eviction
  signature pinned, fixture sessions token-identical to the step-loop
  reference across five wraps at depths 1 to 4, greedy and sampled,
  rewind accounting exact after every run.
- Card proofs (RX 7900 XTX, the real Glimmer file): the verify
  forward crossed layer 0's 2,048 window at 2,100 history tokens and
  twice at 4,300, streams token-identical to the plain device
  generate, 12 of 12 proposed tokens accepted at both depths.

A paged swap deletes the ring, and with it the thing proved. The
wrap problem disappears (there is no wrap), but every proof that
touched it has to be re-earned in the new shape: token identity
against the step-loop reference across window boundaries, now
through page-boundary crossings (a 2,048 window is 16 pages; a
verify block crosses page boundaries constantly, and the sliding
window becomes a manager retention policy whose eviction timing
must be shown to match the mask semantics position by position),
plus the batch-invariance and golden gates on the new attention
path. None of that is impossible; all of it is weeks of the same
proof discipline that just closed, spent to stand in the same
place on correctness while gaining the section 2 serving wins.

### 3.3 Re-implementing salt isolation and prefix caching on a paged layout

- His salt design (1.2) has no upstream twin (ingest row 14, and
  confirmed in the params read for this study: one pool-wide
  `kv_hash_seed`, no per-request salt). Porting it means changing
  the upstream manager's block identity to fold a per-request salt
  into the hash chain, exactly the shape his `prefix_block_hash`
  already implements (parent hash, salt key, token ids), plus his
  detection chain that names a cross-salt content match as an
  isolation refusal instead of a share, plus the verify-before-serve
  check against stored tokens and salt. All of that lives in the
  Python manager layer upstream, which his Mojo-native serve path
  does not run; a Mojo re-implementation of the manager (option (a)
  in 3.1) would have to carry it instead. Either way it is new,
  security-bearing code in the one place a mistake silently serves
  one request's rows to another.
- His H5 pool's other semantics also need new homes: LRU eviction
  that never evicts pinned blocks and refuses by name when
  everything is pinned, eviction global across salts while reuse is
  partitioned, the orphaned-tail property of chained hashes, and
  the diag-seam counters (`PrefixStats`) that make the pool's
  behavior pull-out-able. Upstream has its own eviction and metrics;
  matching his observability and refusal discipline is work, not a
  default.
- The speculative checkpoint is a third re-implementation: his
  `checkpoint` snapshots exactly the ring slots a bounded verify
  block can overwrite and refuses when the bound exceeds the window
  (a slot overwritten twice could not be restored). On a paged
  layout the equivalent is copy-on-write page pinning for the
  block's pages plus length rollback, a different mechanism with
  its own failure shapes (a shared page written by a verify block
  must be privatized first, or the rewind corrupts another
  request's prefix). The device checkpoint plan and its wrap proofs
  (`test_device_kv_checkpoint`, including the past-ring-wrap cases)
  retire with the ring.

### 3.4 License boundary

Per the ingest report's verified license key: the kernel library
(`max/kernels`, including `kv_cache/types.mojo`) and the MAX Python
pipeline files carry Apache 2.0 with LLVM exceptions; the MAX
runtime internals they run on (graph compiler, runtime, driver
core) are MAX License: source-available, free to use and build on,
but modified MAX source may not be published except as contribution
forks, and MAX source may not be fed to an AI to produce a
reimplementation of MAX.

Applied here, in layers:

- Depending on the compiled `kv_cache` package from his install
  (Apache kernel library) is the clean case, the same posture as
  the other adoption lanes.
- The paged design's manager, prefix cache, and checkpointer live
  in Python pipeline files (Apache) that only do their job on top
  of the MAX License runtime (`InferenceSession` and the graph
  execution that consumes `runtime_inputs`). A swap that uses the
  manager inherits a runtime dependency his engine has deliberately
  never taken, and any modification he needed in that stack (the
  salt change in 3.3 is exactly such a modification) sits on the
  MAX License side of the line for publication.
- His standing rule binds regardless: read to learn, refactor his
  own code to match, never paste upstream code. A Mojo page manager
  written from the paged pattern (option (a) in 3.1) is his code;
  a port that crosses into reimplementing MAX's manager from its
  source would not be.

### 3.5 Test and proof burden, totaled

Retired or invalidated by a swap, by name: the host cache and
device cache test families around `kv/cache.mojo` and
`device_kv.mojo` (visibility refusals, ring wrap, checkpoint plan
and restore indices), `tests/server_proof_gpu_kv_wrap.mojo`, the
verify-wrap suite (`tests/test_verify_wrap.mojo` and its card
window), the H5 prefix suite (`tests/test_prefix_cache.mojo`,
including `test_isolation_cross_salt_never_shares`, plus the
affinity and tool-call suites that assume the session shape), the
load-plan accounting tests that pin the 3,653,238,784 B figure, and
every golden and teacher-forced gate whose numbers were produced
through the current attention-over-gather contract. Each needs a
paged counterpart or a argued retirement, and the card windows
need re-running under the standing RUNBOOK discipline. This is
the largest single proof reset available in the engine, which is
the honest reason the cache was excepted from the adoption order
in the first place.

## 4. Recommendation: keep, with a named hybrid trigger

**Keep his contiguous cache and his salt-isolated prefix design.
Do not swap to the upstream paged cache now.** The exception in
David's order is, on the evidence above, correctly placed:

- The paged design's decisive win (2.1) is concurrency economics:
  many device-resident requests at lengths far under the reserved
  context. His engine's proven serving shape today is one sequence
  at a time on one card, where the reservation costs nothing.
- The paged design's costs (section 3) land exactly on his
  engine's proven ground: the just-closed verify-wrap proof, the
  salt isolation that has no upstream twin, the speculative rewind
  that has no upstream twin, and the Mojo-native, no-MAX-runtime
  architecture that is the engine's reason to exist.
- His design is not the naive version of contiguous: windowed
  layers already cap at the window (the 3.65 GB figure is the
  hybrid-aware sum, not the 13.9 GB all-global bound his accounting
  also computes), and his host prefix layer already thinks in
  blocks, hash chains, and copy-on-write. The conceptual distance
  to paging is smaller than the code distance.

**Hybrid path, adopted as the standing plan instead of a swap:**
keep the contiguous device cache as the execution layout; if and
when device memory must be shared across requests, grow his own
block discipline downward (the H5 pool's 16-token blocks and salted
chain are already his), rather than importing the upstream types.
The upstream paged sources stay what the ingest report recommended
for this row: the pattern reference to study before his next KV
change, in particular the lookup-table addressing and the manager's
claim / alloc / step / release lifecycle.

**Triggers that reopen this study and justify pricing a real swap
(or a homegrown paged allocator) at that time, any one of them:**

1. Concurrency trigger: the serve layer takes a requirement for
   more than one device-resident sequence at a time on the card, or
   a measured workload where typical total lengths stay under about
   a quarter of the reserved context while requests queue. At that
   point the 16x memory multiple in 2.1 is real money.
2. Device prefix trigger: device-resident prefix sharing becomes a
   requirement (the H5 note's named separate build), rather than
   host materialize plus slot affinity sufficing. A block table
   enters the device cache either way at that point; the swap
   question should be re-priced then, with the salt port (3.3) as
   its first line item.
3. Upstream RDNA trigger: the upstream paged attention path is
   proven on gfx1100 with a 2,048 sliding window at Glimmer's
   geometry (the same open check the ingest report filed for the
   RDNA attention family). Until a paged kernel runs on his card,
   a swap is a port, not an adoption.
4. Runtime trigger: a separate decision puts any part of the engine
   on the MAX graph runtime for other reasons. The manager and its
   prefix cache come with that runtime; re-pricing the cache swap
   inside that decision is nearly free, and deciding it before
   that decision is paying twice.

Until a trigger fires: no code changes, no new dependency, and the
upstream `kv_cache` package stays unimported by the engine, by
design rather than by omission.

## Filing notes

- Docs-only note. No engine code was changed, no suite was run for
  this note, and no claim in it depends on a run: every number is
  arithmetic from the cited code, and every proof cited is a filed
  note from its own lane.
- Figures are f32 unless marked f16, matching the H2 plan's
  accounting basis in `kv_size_accounting`.
