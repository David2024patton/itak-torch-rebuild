# config/prefill.mojo - the prefill module's knobs: the
# GEMM routing thresholds (Wave D / Wave E) and the WMMA
# prefill flags (Wave F2, Wave W1, Beat-It Waves 1-2).
#
# Owns: PrefillKnobs, its defaults, its parse_* defs,
# prefill_uses_batch, load_prefill, and validate_prefill
# (the wide-requires-WMMA rule: both knobs are this
# module's own).

from config.core import EnvView, _parse_positive, parse_flag

# Prefill GEMM knobs (Wave D, Lane D1): a prompt batch at or
# above PREFILL_GEMM_MIN_BATCH rows takes the batched GEMM
# projection path on device (below it the per-row GEMV path is
# kept - at one or two rows the GEMV launches are already the
# cheap shape, and decode always uses GEMV); at or above
# GEMM_TILED_MIN_BATCH rows the register-tiled GEMM structure
# is used instead of the straightforward batched one. Setting
# PREFILL_GEMM_MIN_BATCH above any real prompt length disables
# the GEMM path entirely (the A/B control the Wave D timing
# harness uses). Both are positive whole numbers, refused by
# name like every other value here.
comptime DEFAULT_PREFILL_GEMM_MIN_BATCH = 2
comptime DEFAULT_GEMM_TILED_MIN_BATCH = 8

# Cycle-2 critic fix G085 flag (S5 S01-F1), under the
# same law as every experiment flag here: GEMM_BLOCKDECODE
# routes the Q6_K / Q5_K register-tiled prefill GEMMs
# through the block-major variants in kernels/gemm.mojo
# (q6k_gemm_tiled_bd_kernel / q5k_gemm_tiled_bd_kernel:
# each super-block's header decoded once into LDS per
# workgroup instead of per element; bit-identical to the
# standing tiled kernels by construction). Off by
# default; 0 reads back the standing *_gemm_tiled_kernel
# route exactly.
comptime DEFAULT_GEMM_BLOCKDECODE = False

# Prefill routing knob (Wave E, Lane E1): a prompt at or
# above PREFILL_BATCH_MIN_TOKENS tokens takes the batched
# prefill route (GEMM projections + resident batch layer
# step + batched tiled attention); below it, prefill runs
# the per-row resident step loop. The route is taken only
# when BOTH this knob and PREFILL_GEMM_MIN_BATCH admit the
# prompt, so the Wave D A/B control (raising the GEMM
# minimum above any prompt length) still forces the
# per-row arm on its own. The default is the measured
# batch-vs-per-row crossover on the real model
# (2026-11-08, RX 7900 XTX, interleaved fresh-model
# arms): at 6 tokens the batch arm loses (286 ms vs the
# per-row arm's 218 ms); at 16 tokens it wins (364 ms vs
# 557 ms) and it stays ahead at every larger measured
# length (32/64/128/256/512/1022). So prompts below 16
# tokens prefill per-row and prompts at or above 16 take
# the batch route. The trial record is
# bench/mojo-engine-wave-e1-batch-2026-11-08.md.
comptime DEFAULT_PREFILL_BATCH_MIN_TOKENS = 16

# Wave F2 experiment flag (2026-11-29): the WMMA prefill
# GEMM path (src/kernels/gemm_wmma.mojo). Same law as the
# F1-B flags: off by default, the strict "0"/"1" spellings
# only, and a default is earned only with card proof filed
# in this repo. With the flag off, prefill is
# launch-for-launch the pre-F2 tree.
comptime DEFAULT_PREFILL_WMMA = False

# Wave W1 experiment flag (2026-11-29): the wide-tile
# variant of the Wave F2 WMMA prefill path
# (src/kernels/gemm_wmma_wide.mojo: one workgroup of four
# wavefronts owns a 32x32 output tile over one staged
# activation block, instead of F2's one wavefront per
# 16x16 tile). Same law as every experiment flag here: off
# by default, the strict "0"/"1" spellings only, and a
# default is earned only with card proof filed in this
# repo. The flag is a VARIANT selector, not a path of its
# own: it requires MOJO_ENGINE_PREFILL_WMMA, and
# validate_prefill refuses the combination without it by
# name. With either flag off, prefill is launch-for-launch
# the pre-W1 tree.
comptime DEFAULT_PREFILL_WMMA_WIDE = False

# Cycle-2 critic fix G193 flag (S5 S01-F2), under the
# same law: PREFILL_WMMA_HDRCACHE routes the F2 WMMA
# prefill GEMMs through the header-cache variants in
# kernels/gemm_wmma.mojo (each output row's super-block
# header decoded once per K-step into LDS instead of
# per staged element; bit-identical staged values).
# A variant of the WMMA route: it engages only when
# MOJO_ENGINE_PREFILL_WMMA is on. Off by default; 0
# reads back the standing F2 kernels exactly.
comptime DEFAULT_PREFILL_WMMA_HDRCACHE = False

# Beat-It Wave 1 experiment flag (2026-12-01): run the
# batched prefill projections through the dequantize-once
# F16 WMMA path (src/kernels/dequant_f16.mojo +
# src/kernels/gemm_f16_wmma.mojo): each byte-quantized
# slot is dequantized once per GEMM call into an F16
# scratch buffer, and the wide-tile WMMA GEMM stages
# plain F16 loads from it, instead of the F2/W1 kernels'
# in-kernel per-tile dequant. The 2026-12-01 diagnosis
# convicted that in-kernel dequant (prefill GEMM family
# at ~5.2 TFLOP/s effective; bench/mojo-engine-beat-it-
# prefill-2026-12-01.md). Same law as every experiment
# flag here: off by default, the strict "0"/"1"
# spellings only, and a default is earned only with
# card proof filed in this repo. The flag is a full
# route of its own at the GEMM seam (it does not
# require the F2/W1 flags; where it resolves on, it
# supersedes them for byte slots). With the flag off,
# prefill is launch-for-launch the pre-Beat-It tree.
comptime DEFAULT_PREFILL_DEQUANT_F16 = False

# Beat-It Wave 2 experiment flag (2026-12-01): the
# big-tile variant of the dequant-F16 prefill route -
# same dequantize-once pass, then the 128x64-tile
# vec4-staged F16 WMMA kernel (src/kernels/
# gemm_f16_wmma.mojo) instead of the wave-1 32x32 wide
# kernel. The wave-2 diagnosis convicted the wave-1
# kernel's staging path (its WMMA work runs at ~118
# TFLOP/s with staging hoisted out; the full kernel
# reads 8.8), and the big geometry stages each operand
# element once per 128-row batch tile with 4-wide
# loads (bench/mojo-engine-beat-it-prefill2-2026-12-
# 01.md). The flag is a VARIANT of the dequant route,
# not a path of its own: it is reachable only while
# the dequant route itself is not opted out of
# (MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks it in the
# dispatch precedence), and the wave-1 kernel is the
# named fallback (MOJO_ENGINE_PREFILL_DEQUANT_F16_
# BIG=0). Same law as every experiment flag here: off
# by default, the strict "0"/"1" spellings only, and a
# default is earned only with card proof filed in
# this repo.
comptime DEFAULT_PREFILL_DEQUANT_F16_BIG = False

# Beat-It Wave 3 experiment flag (2026-12-01): the
# vectorized variant of the dequantize-once pass itself
# (src/kernels/dequant_f16.mojo, the fast kernels): 32
# threads per super-block own 8 elements each inside
# one scale group, so the (d*scale, dmin*min) pair is
# computed once per group instead of per element, the
# packed quants load four bytes at a time, and the F16
# stores go four wide. The wave-3 diagnosis priced the
# wave-1 pass at 143-197 GB/s against an 820 GB/s
# streaming copy and the restructure at 307-525 GB/s
# with bit-identical output (bench/mojo-engine-beat-
# it-prefill3-2026-12-01.md). The flag is a VARIANT of
# the dequant pass, not a path of its own: it composes
# with either GEMM kernel of the route (the wave-1
# wide kernel or the wave-2 big kernel), it is
# reachable only while the dequant route itself is not
# opted out of (MOJO_ENGINE_PREFILL_DEQUANT_F16=0
# blocks it in the dispatch precedence), and the
# wave-1 pass is the named fallback
# (MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0). Same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_PREFILL_DEQUANT_F16_FAST = False

# Beat-It Wave 4 experiment flag (2026-12-01): the
# double-buffered variant of the wave-2 big-tile GEMM
# kernel (src/kernels/gemm_f16_wmma.mojo,
# f16_gemm_wmma_big_dbuf_kernel): same 128x64 tile,
# same vec4 staging values, but two LDS buffer sets in
# a ping-pong - the next K step's global loads are
# issued into registers before the current step's WMMA
# block and stored into the alternate set after it, so
# the staging latency hides behind the math and the
# kernel crosses one barrier per K step instead of
# two. The wave-2 diagnosis convicted the staging path
# (~74 percent of the big kernel's time at the FFN
# gate shape even after the tile grew), and wave 3
# left the GEMM staging as the largest single block in
# the layer (bench/mojo-engine-beat-it-prefill4-2026-
# 12-01.md). The flag is a VARIANT of the big-tile
# kernel, not a path of its own: it composes with
# either dequant pass of the route (the wave-1 pass or
# the wave-3 fast pass fills the same scratch), it is
# reachable only while neither the dequant route nor
# the big variant is opted out of
# (MOJO_ENGINE_PREFILL_DEQUANT_F16=0 and
# MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 both block it
# in the dispatch precedence), and the wave-2 big
# kernel is the named fallback
# (MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF=0). Same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_PREFILL_DEQUANT_F16_DBUF = False

# Beat-It Wave 5 experiment flag (2026-12-01): the
# GQA-grouped variant of the batched tiled prefill
# attention (src/model/gpu_layer_batch.mojo,
# attention_batch_tiled_gqa_kernel): one block per
# (batch element, KV head, split) stages each K/V
# tile once and runs every Q head of the group
# against it, where the Wave E kernel's block per
# (element, Q head, split) re-reads the span once
# per head. The wave-5 diagnosis priced the
# per-head shape (attention 9.14 ms of the 33.44
# ms layer at 512 tokens, 39.23 of 85.78 ms at
# 1,022; bench/mojo-engine-beat-it-prefill5-2026-
# 12-01.md). The flag is a VARIANT of the batched
# attention launch, not a path of its own: the
# per-head float path is unchanged operation for
# operation (the partials are bit-identical, the
# merge kernel untouched), coverage is refused by
# name (gpu_layer_attention_gqa_unsupported), and
# the Wave E kernel is the named fallback
# (MOJO_ENGINE_PREFILL_ATTN_GQA=0). Same law as
# every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default
# is earned only with card proof filed in this
# repo.
comptime DEFAULT_PREFILL_ATTN_GQA = False

# Beat-It Wave 12 experiment flag (2026-12-01): the
# split-dot restructure of the GQA-grouped batched
# attention partials (src/model/gpu_layer_batch.mojo,
# attention_batch_tiled_gqa_splitdot_kernel): the
# score dot over head_dim is computed by a team of
# threads, each summing a strided slice of the dims,
# combined in a fixed order through shared memory,
# and the tile max / partial sum folds run as
# parallel strided reductions instead of one thread's
# serial walk - the shape of Modular's RDNA attention
# reduction (the dim axis consumed cooperatively in
# strips, row max/sum by lane-group reduction),
# mirrored in this engine's Float32 scalar idiom.
# Unlike the wave-5 variant, this one REGROUPS
# floating-point summation: the partials are not
# bit-identical to the grouped kernel's, and the
# standing whole-prefill fingerprint moved when the
# route was promoted. The drift and the speed were
# priced on the card first (bench/mojo-engine-beat-
# it-attn12-2026-12-01.md: worst per-element drift
# 5.96e-07 on the production-geometry fixture;
# engaged prefill +6.5 percent at 512 tokens and
# +10.6 percent at 1,022), and David granted the
# batch-invariance gate's second named exception
# for the regrouping on 2026-12-02; the variant is
# seeded in the dispatch table, so the tuned
# default resolves to it. The config default stays
# off (the table is what turns it on, as with every
# dispatch promotion), and the grouped kernel is
# the named fallback: an explicit
# MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT=0 vetoes
# the seeded rows and reads the grouped route back
# exactly. Same law as every flag here: the strict
# "0"/"1" spellings only.
comptime DEFAULT_PREFILL_ATTN_GQA_SPLITDOT = False

# Pathways Stage 1 Half B flag (2026-12-02): route the
# batched prefill attention through Modular's compiled
# RDNA flash attention (nn.attention.gpu.mha's
# flash_attention, the attn_upstream_bf16 dispatch
# variant) instead of this engine's own tiled kernels.
# The upstream family accepts BF16 (or FP8) operands
# only, so the route exists only on the cache_bf16
# or cache_fp8 combinations: the K/V operands are the BF16 store's
# own rows (native, no hot-path conversion of the KV
# span; Q narrows at the call and the output widens
# back, both O(batch x hidden) elementwise passes in
# attention/upstream_bf16.mojo). Selecting this flag
# with any other cache route refuses at resolution as
# path_combo_upstream_attn_needs_bf16_or_fp8_cache
# (config/paths.mojo owns the combination law).
# The route's math is BF16 attention: NOT bit-identical
# to the F32 reference route, and not claimed to be
# (the drift class is measured on host fixtures in the
# Half B filing and frozen by its card stage). The
# config default stays off and the dispatch table
# seeds NO rows for the variant: selection is this
# knob only, until the route's card filing measures
# it (the seeding law, design Part 2.3). An explicit
# MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16=0 is the
# named opt-out: the standing grouped/split-dot route
# reads back exactly. Same law as every flag here:
# the strict "0"/"1" spellings only.
comptime DEFAULT_PREFILL_ATTN_UPSTREAM_BF16 = False

# Beat-It Wave 6 experiment flag (2026-12-01): run the
# batched prefill FULLY DEVICE-RESIDENT - the embedding
# gather fills the [batch][hidden] buffer with one
# launch (ops/gpu_embedding.mojo's gpu_embed_batch_
# device), the embedding norm runs on device, the layer
# chain runs buffer to buffer
# (model/gpu_layer_batch.mojo's gpu_layer_step_batch_
# buf_cfg), and the finished batch downloads once at
# the end, where the pre-wave-6 chain round-trips the
# batch through the host at every layer (an upload and
# a synchronizing download per layer) and loops the
# embedding per token. The wave-5 price table put the
# crossings at 17.3 percent of the layer at 512 tokens
# and the embed loop at 61.5 us per token (bench/
# mojo-engine-beat-it-prefill5-2026-12-01.md); the
# wave-6 diagnosis (bench/mojo-engine-beat-it-
# prefill6-2026-12-01.md) made them the largest single
# stage at 512. The flag is a ROUTE of its own at the
# prefill seam: it changes where the batch lives,
# never the arithmetic (every stage is the same kernel
# over the same values; copies of Float32 are exact),
# so its outputs are bit-identical to the host-chained
# route's. The host-chained route is the named
# fallback (MOJO_ENGINE_PREFILL_RESIDENT=0). Same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_PREFILL_RESIDENT = False

# MOJO_ENGINE_PREFILL_KV_APPEND_BATCH (Beat-It Wave 7):
# move the batched prefill's KV append in ONE launch
# per K/V instead of two launches per row. The wave-6
# re-price (bench/mojo-engine-beat-it-prefill6-2026-
# 12-01.md) put the append at 2.880 ms per layer at
# 512 tokens and 5.740 at 1,022 on the wave-5 tree -
# two kv_batch_scatter_kernel launches per row, about
# 5.64 us per row, launch-bound, not bandwidth-bound -
# and on the resident route it is the largest single
# non-math stage at 512 after the FFN projections. The
# flag changes only the launch shape: the batch is
# planned through the cache's own slot validation and
# commit in append order, and one consecutive slot run
# is carried by kv_batch_scatter_rows_kernel; the
# copies are exact, so the device result is
# bit-identical to the per-row route's. The per-row
# route is the named fallback
# (MOJO_ENGINE_PREFILL_KV_APPEND_BATCH=0). Same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_PREFILL_KV_APPEND_BATCH = False

# MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA (Beat-It
# Wave 8): provision the dequantize-once route's
# buffers from the runtime's one grow-only F16 arena
# instead of a fresh driver allocation per GEMM call,
# and skip the output buffer's zero-fill. The wave-7
# re-price (bench/mojo-engine-beat-it-prefill7-2026-
# 12-01.md) counted 416 fresh F16 scratch allocations
# plus zero-fill launches per prefill in the GEMM
# stage, the zero-fills priced at about 26 ms per
# prefill at 512 tokens in aggregate, and the deeper
# GEMM pipelining priced ahead of it in the same
# re-ranking measured out in wave 8's diagnosis (the
# two candidate schedules net to a wash across the FFN
# shapes; bench/mojo-engine-beat-it-prefill8-2026-
# 12-01.md). The flag changes no operand, kernel, or
# launch: the scratch is dead once its GEMM is
# enqueued (queue order makes one shared buffer safe),
# and the route's three WMMA kernels write every
# output element before any read (the full-write audit
# is on _gemm_u8_buf_batch in src/model/
# gpu_layer_batch.mojo), so the product is
# bit-identical with the flag on or off. The flag is a
# provisioning variant OF the dequant route: it is
# reachable only while the route itself is not opted
# out of (MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks it
# in the dispatch precedence), and the per-call route
# is the named fallback
# (MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA=0). Same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_PREFILL_DEQUANT_F16_ARENA = False
# MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE (cycle-2 fix
# G084): the dequantize-once route's F16 scratch becomes
# a persistent per-slot cache on the runtime: each
# weight slot is dequantized on its first prefill only
# and reused by every later one. Legal only with
# MOJO_ENGINE_PREFILL_DEQUANT_F16 on (validate_prefill
# refuses the combination by name); when both the arena
# and the cache are on, the cache takes precedence.
comptime DEFAULT_PREFILL_DEQUANT_F16_CACHE = False


struct PrefillKnobs(Copyable, Movable):
    """The prefill module's values.

    wmma_wide_set records whether the operator set
    MOJO_ENGINE_PREFILL_WMMA_WIDE at all (dispatch-default
    wave, 2026-11-30): the flag's value alone cannot tell
    an explicit 0 from the unset default, and the dispatch
    precedence rule needs the difference: an explicit 0 is
    an opt-out of the table's wide rows.
    dequant_f16_set is the same record for
    MOJO_ENGINE_PREFILL_DEQUANT_F16 (Beat-It Wave 1).
    dequant_f16_big_set is the same record for
    MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG (Beat-It
    Wave 2).
    dequant_f16_fast_set is the same record for
    MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST (Beat-It
    Wave 3).
    dequant_f16_dbuf_set is the same record for
    MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF (Beat-It
    Wave 4).
    attn_gqa_set is the same record for
    MOJO_ENGINE_PREFILL_ATTN_GQA (Beat-It Wave 5).
    attn_gqa_splitdot_set is the same record for
    MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT (Beat-It
    Wave 12).
    resident_set is the same record for
    MOJO_ENGINE_PREFILL_RESIDENT (Beat-It Wave 6).
    kv_append_batch_set is the same record for
    MOJO_ENGINE_PREFILL_KV_APPEND_BATCH (Beat-It
    Wave 7).
    dequant_f16_arena_set is the same record for
    MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA (Beat-It
    Wave 8).
    attn_upstream_bf16_set is the same record for
    MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16 (Pathways
    Stage 1 Half B).
    """

    var gemm_min_batch: Int
    var gemm_tiled_min_batch: Int
    var gemm_blockdecode: Bool
    var batch_min_tokens: Int
    var wmma: Bool
    var wmma_hdrcache: Bool
    var wmma_wide: Bool
    var wmma_wide_set: Bool
    var dequant_f16: Bool
    var dequant_f16_set: Bool
    var dequant_f16_big: Bool
    var dequant_f16_big_set: Bool
    var dequant_f16_fast: Bool
    var dequant_f16_fast_set: Bool
    var dequant_f16_dbuf: Bool
    var dequant_f16_dbuf_set: Bool
    var attn_gqa: Bool
    var attn_gqa_set: Bool
    var attn_gqa_splitdot: Bool
    var attn_gqa_splitdot_set: Bool
    var resident: Bool
    var resident_set: Bool
    var kv_append_batch: Bool
    var kv_append_batch_set: Bool
    var dequant_f16_arena: Bool
    var dequant_f16_arena_set: Bool
    var dequant_f16_cache: Bool
    var dequant_f16_cache_set: Bool
    var attn_upstream_bf16: Bool
    var attn_upstream_bf16_set: Bool

    def __init__(
        out self,
        gemm_min_batch: Int = DEFAULT_PREFILL_GEMM_MIN_BATCH,
        gemm_tiled_min_batch: Int = DEFAULT_GEMM_TILED_MIN_BATCH,
        gemm_blockdecode: Bool = DEFAULT_GEMM_BLOCKDECODE,
        batch_min_tokens: Int = DEFAULT_PREFILL_BATCH_MIN_TOKENS,
        wmma: Bool = DEFAULT_PREFILL_WMMA,
        wmma_hdrcache: Bool = DEFAULT_PREFILL_WMMA_HDRCACHE,
        wmma_wide: Bool = DEFAULT_PREFILL_WMMA_WIDE,
        wmma_wide_set: Bool = False,
        dequant_f16: Bool = DEFAULT_PREFILL_DEQUANT_F16,
        dequant_f16_set: Bool = False,
        dequant_f16_big: Bool = DEFAULT_PREFILL_DEQUANT_F16_BIG,
        dequant_f16_big_set: Bool = False,
        dequant_f16_fast: Bool = DEFAULT_PREFILL_DEQUANT_F16_FAST,
        dequant_f16_fast_set: Bool = False,
        dequant_f16_dbuf: Bool = DEFAULT_PREFILL_DEQUANT_F16_DBUF,
        dequant_f16_dbuf_set: Bool = False,
        attn_gqa: Bool = DEFAULT_PREFILL_ATTN_GQA,
        attn_gqa_set: Bool = False,
        attn_gqa_splitdot: Bool = DEFAULT_PREFILL_ATTN_GQA_SPLITDOT,
        attn_gqa_splitdot_set: Bool = False,
        resident: Bool = DEFAULT_PREFILL_RESIDENT,
        resident_set: Bool = False,
        kv_append_batch: Bool = DEFAULT_PREFILL_KV_APPEND_BATCH,
        kv_append_batch_set: Bool = False,
        dequant_f16_arena: Bool = DEFAULT_PREFILL_DEQUANT_F16_ARENA,
        dequant_f16_arena_set: Bool = False,
        dequant_f16_cache: Bool = DEFAULT_PREFILL_DEQUANT_F16_CACHE,
        dequant_f16_cache_set: Bool = False,
        attn_upstream_bf16: Bool = DEFAULT_PREFILL_ATTN_UPSTREAM_BF16,
        attn_upstream_bf16_set: Bool = False,
    ):
        self.gemm_min_batch = gemm_min_batch
        self.gemm_tiled_min_batch = gemm_tiled_min_batch
        self.gemm_blockdecode = gemm_blockdecode
        self.batch_min_tokens = batch_min_tokens
        self.wmma = wmma
        self.wmma_hdrcache = wmma_hdrcache
        self.wmma_wide = wmma_wide
        self.wmma_wide_set = wmma_wide_set
        self.dequant_f16 = dequant_f16
        self.dequant_f16_set = dequant_f16_set
        self.dequant_f16_big = dequant_f16_big
        self.dequant_f16_big_set = dequant_f16_big_set
        self.dequant_f16_fast = dequant_f16_fast
        self.dequant_f16_fast_set = dequant_f16_fast_set
        self.dequant_f16_dbuf = dequant_f16_dbuf
        self.dequant_f16_dbuf_set = dequant_f16_dbuf_set
        self.attn_gqa = attn_gqa
        self.attn_gqa_set = attn_gqa_set
        self.attn_gqa_splitdot = attn_gqa_splitdot
        self.attn_gqa_splitdot_set = attn_gqa_splitdot_set
        self.resident = resident
        self.resident_set = resident_set
        self.kv_append_batch = kv_append_batch
        self.kv_append_batch_set = kv_append_batch_set
        self.dequant_f16_arena = dequant_f16_arena
        self.dequant_f16_arena_set = dequant_f16_arena_set
        self.dequant_f16_cache = dequant_f16_cache
        self.dequant_f16_cache_set = dequant_f16_cache_set
        self.attn_upstream_bf16 = attn_upstream_bf16
        self.attn_upstream_bf16_set = attn_upstream_bf16_set


def parse_prefill_gemm_min_batch(raw: String) raises -> Int:
    """Parse and validate a prefill GEMM minimum batch value.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    return _parse_positive(raw, "MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH")


def parse_gemm_tiled_min_batch(raw: String) raises -> Int:
    """Parse and validate a tiled-GEMM minimum batch value.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    return _parse_positive(raw, "MOJO_ENGINE_GEMM_TILED_MIN_BATCH")


def parse_gemm_blockdecode(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMM_BLOCKDECODE: run the Q6_K / Q5_K
    register-tiled prefill GEMMs through the block-major
    header-caching variants (cycle-2 critic fix G085).
    An explicit 0 is the named opt-out that reads the
    standing tiled kernels back exactly."""
    return parse_flag(raw, "MOJO_ENGINE_GEMM_BLOCKDECODE")


def parse_prefill_batch_min_tokens(raw: String) raises -> Int:
    """Parse and validate a prefill batch-route minimum
    token count (Wave E): prompts at or above it take the
    batched prefill route."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS")


def prefill_uses_batch(
    prompt_len: Int, gemm_min_batch: Int, batch_min_tokens: Int
) -> Bool:
    """The prefill routing rule (pure, VM-testable): the
    batched route serves a prompt only when its length
    reaches BOTH the GEMM minimum batch (the Wave D A/B
    control) and the batch-route minimum token count (the
    Wave E crossover knob)."""
    return prompt_len >= gemm_min_batch and prompt_len >= batch_min_tokens


def parse_prefill_wmma(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_WMMA: run the batched prefill
    projections through the WMMA GEMM kernels (Wave F2)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_WMMA")


def parse_prefill_wmma_hdrcache(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_WMMA_HDRCACHE: run the F2 WMMA
    prefill GEMMs through the header-cache variants
    (cycle-2 critic fix G193). An explicit 0 is the
    named opt-out that reads the standing F2 kernels
    back exactly."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_WMMA_HDRCACHE")


def parse_prefill_wmma_wide(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_WMMA_WIDE: run the batched
    prefill projections through the wide-tile WMMA GEMM
    kernels (Wave W1; requires MOJO_ENGINE_PREFILL_WMMA)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_WMMA_WIDE")


def parse_prefill_dequant_f16(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16: run the batched
    prefill projections through the dequantize-once F16
    WMMA GEMM path (Beat-It Wave 1)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16")


def parse_prefill_dequant_f16_big(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG: run the
    dequantize-once prefill projections through the
    big-tile (128x64) F16 WMMA kernel instead of the
    wave-1 wide kernel (Beat-It Wave 2)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG")


def parse_prefill_dequant_f16_fast(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST: run the
    dequantize-once pass through the vectorized fast
    kernels (32 threads per super-block, 8 elements
    per thread inside one scale group) instead of the
    wave-1 per-element kernels (Beat-It Wave 3)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST")


def parse_prefill_dequant_f16_dbuf(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF: run the
    dequantize-once prefill projections through the
    double-buffered big-tile (128x64, two LDS buffer
    sets) F16 WMMA kernel instead of the wave-2 big
    kernel (Beat-It Wave 4)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF")


def parse_prefill_attn_gqa(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_ATTN_GQA: run the batched
    prefill attention through the GQA-grouped tiled
    kernel (one block per (batch element, KV head,
    split), each K/V tile staged once for the whole
    Q-head group) instead of the Wave E per-head
    kernel (Beat-It Wave 5)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_ATTN_GQA")


def parse_prefill_attn_gqa_splitdot(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT: run the
    batched prefill attention through the split-dot
    restructure of the GQA-grouped tiled kernel (score
    dots computed by a thread team over strided dim
    slices, tile folds as parallel reductions) instead
    of the grouped kernel's per-thread serial score
    loop (Beat-It Wave 12: the variant regroups
    summation; seeded in the dispatch table since
    the 2026-12-02 landing, with this knob's
    explicit 0 as the named opt-out)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT")


def parse_prefill_attn_upstream_bf16(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16: run the
    batched prefill attention through Modular's compiled
    RDNA flash attention over the BF16 cache's own rows
    (the attn_upstream_bf16 route, Pathways Stage 1
    Half B) instead of this engine's tiled kernels.
    Legal only on the cache_bf16 or cache_fp8
    combinations: selecting it with another cache route
    refuses at resolution
    as path_combo_upstream_attn_needs_bf16_or_fp8_cache.
    Not seeded in the dispatch table; this knob is the
    route's only selector until its card filing."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16")


def parse_prefill_resident(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_RESIDENT: run the batched
    prefill fully device-resident (one embedding gather
    launch, the embedding norm on device, the layer
    chain buffer to buffer, one download of the
    finished batch) instead of the host-chained route
    (a per-token embedding loop, a host round trip for
    the norm, and an upload plus a synchronizing
    download at every layer) (Beat-It Wave 6)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_RESIDENT")


def parse_prefill_kv_append_batch(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_KV_APPEND_BATCH: move the
    batched prefill's KV append in one launch per K/V
    (kv_batch_scatter_rows_kernel over the planned
    consecutive slot run) instead of two launches per
    row (Beat-It Wave 7)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_KV_APPEND_BATCH")


def parse_prefill_dequant_f16_arena(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA: provision
    the dequantize-once route's F16 scratch from the
    runtime's grow-only arena and skip the output
    zero-fill, instead of a per-call allocation and a
    zero-filled output (Beat-It Wave 8)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA")


def parse_prefill_dequant_f16_cache(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE: cache the
    dequantize-once route's F16 scratch per weight slot
    on the runtime, dequantizing each slot on its first
    prefill only (cycle-2 fix G084)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE")


def load_prefill(view: EnvView) raises -> PrefillKnobs:
    """The prefill module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = PrefillKnobs()
    var raw_min = view.get("MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH")
    if raw_min:
        knobs.gemm_min_batch = parse_prefill_gemm_min_batch(raw_min.value())
    var raw_tiled = view.get("MOJO_ENGINE_GEMM_TILED_MIN_BATCH")
    if raw_tiled:
        knobs.gemm_tiled_min_batch = parse_gemm_tiled_min_batch(
            raw_tiled.value()
        )
    var raw_blockdecode = view.get("MOJO_ENGINE_GEMM_BLOCKDECODE")
    if raw_blockdecode:
        knobs.gemm_blockdecode = parse_gemm_blockdecode(
            raw_blockdecode.value()
        )
    var raw_route = view.get("MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS")
    if raw_route:
        knobs.batch_min_tokens = parse_prefill_batch_min_tokens(
            raw_route.value()
        )
    var raw_prefill_wmma = view.get("MOJO_ENGINE_PREFILL_WMMA")
    if raw_prefill_wmma:
        knobs.wmma = parse_prefill_wmma(raw_prefill_wmma.value())
    var raw_prefill_wmma_hdrcache = view.get(
        "MOJO_ENGINE_PREFILL_WMMA_HDRCACHE"
    )
    if raw_prefill_wmma_hdrcache:
        knobs.wmma_hdrcache = parse_prefill_wmma_hdrcache(
            raw_prefill_wmma_hdrcache.value()
        )
    var raw_prefill_wmma_wide = view.get("MOJO_ENGINE_PREFILL_WMMA_WIDE")
    if raw_prefill_wmma_wide:
        knobs.wmma_wide_set = True
        knobs.wmma_wide = parse_prefill_wmma_wide(
            raw_prefill_wmma_wide.value()
        )
    var raw_prefill_dequant_f16 = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16"
    )
    if raw_prefill_dequant_f16:
        knobs.dequant_f16_set = True
        knobs.dequant_f16 = parse_prefill_dequant_f16(
            raw_prefill_dequant_f16.value()
        )
    var raw_prefill_dequant_f16_big = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG"
    )
    if raw_prefill_dequant_f16_big:
        knobs.dequant_f16_big_set = True
        knobs.dequant_f16_big = parse_prefill_dequant_f16_big(
            raw_prefill_dequant_f16_big.value()
        )
    var raw_prefill_dequant_f16_fast = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST"
    )
    if raw_prefill_dequant_f16_fast:
        knobs.dequant_f16_fast_set = True
        knobs.dequant_f16_fast = parse_prefill_dequant_f16_fast(
            raw_prefill_dequant_f16_fast.value()
        )
    var raw_prefill_dequant_f16_dbuf = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF"
    )
    if raw_prefill_dequant_f16_dbuf:
        knobs.dequant_f16_dbuf_set = True
        knobs.dequant_f16_dbuf = parse_prefill_dequant_f16_dbuf(
            raw_prefill_dequant_f16_dbuf.value()
        )
    var raw_prefill_attn_gqa = view.get(
        "MOJO_ENGINE_PREFILL_ATTN_GQA"
    )
    if raw_prefill_attn_gqa:
        knobs.attn_gqa_set = True
        knobs.attn_gqa = parse_prefill_attn_gqa(
            raw_prefill_attn_gqa.value()
        )
    var raw_prefill_attn_gqa_splitdot = view.get(
        "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT"
    )
    if raw_prefill_attn_gqa_splitdot:
        knobs.attn_gqa_splitdot_set = True
        knobs.attn_gqa_splitdot = parse_prefill_attn_gqa_splitdot(
            raw_prefill_attn_gqa_splitdot.value()
        )
    var raw_prefill_attn_upstream_bf16 = view.get(
        "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16"
    )
    if raw_prefill_attn_upstream_bf16:
        knobs.attn_upstream_bf16_set = True
        knobs.attn_upstream_bf16 = parse_prefill_attn_upstream_bf16(
            raw_prefill_attn_upstream_bf16.value()
        )
    var raw_prefill_resident = view.get(
        "MOJO_ENGINE_PREFILL_RESIDENT"
    )
    if raw_prefill_resident:
        knobs.resident_set = True
        knobs.resident = parse_prefill_resident(
            raw_prefill_resident.value()
        )
    var raw_prefill_kv_append_batch = view.get(
        "MOJO_ENGINE_PREFILL_KV_APPEND_BATCH"
    )
    if raw_prefill_kv_append_batch:
        knobs.kv_append_batch_set = True
        knobs.kv_append_batch = parse_prefill_kv_append_batch(
            raw_prefill_kv_append_batch.value()
        )
    var raw_prefill_dequant_f16_arena = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA"
    )
    if raw_prefill_dequant_f16_arena:
        knobs.dequant_f16_arena_set = True
        knobs.dequant_f16_arena = parse_prefill_dequant_f16_arena(
            raw_prefill_dequant_f16_arena.value()
        )
    var raw_prefill_dequant_f16_cache = view.get(
        "MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE"
    )
    if raw_prefill_dequant_f16_cache:
        knobs.dequant_f16_cache_set = True
        knobs.dequant_f16_cache = parse_prefill_dequant_f16_cache(
            raw_prefill_dequant_f16_cache.value()
        )
    return knobs^


def validate_prefill(knobs: PrefillKnobs) raises:
    """The prefill module's cross-knob rule: the wide
    tiles are a variant of the WMMA path, not a path of
    their own; wide without WMMA refuses by name rather
    than silently doing nothing."""
    if knobs.dequant_f16_cache and not knobs.dequant_f16:
        raise Error(
            "prefill_dequant_f16_cache_requires_dequant_f16:"
            " MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE caches the"
            " dequantize-once route's scratch; it stands only"
            " with MOJO_ENGINE_PREFILL_DEQUANT_F16 on"
        )
    if knobs.wmma_wide and not knobs.wmma:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_PREFILL_WMMA_WIDE"
            " requires MOJO_ENGINE_PREFILL_WMMA (the wide tiles"
            " are a variant of the WMMA prefill path)"
        )
