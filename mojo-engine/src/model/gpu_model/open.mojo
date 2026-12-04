# gpu_model/open.mojo - GpuGlimmerModel: the struct,
# its construction, and the open/session surface
# (cycle-2 fix G063 split of gpu_model.mojo; the
# decode, prefill, and capture method bodies live in
# the sibling slices as free functions the struct's
# one-line methods delegate to).

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    DEFAULT_GEMM_TILED_MIN_BATCH,
    DEFAULT_PREFILL_BATCH_MIN_TOKENS,
    DEFAULT_PREFILL_GEMM_MIN_BATCH,
    prefill_uses_batch,
)
from max.gpu.host import DeviceBuffer

from diag import log_debug
from generate.generate import ForwardModel, ResidentForwardModel
from gpu.context import (
    GpuRuntime,
)
from gpu.device_kv import DeviceKvCache, kv_row_copy_kernel
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from gpu.kv_checkpoint_route import DeviceKvCheckpointRoute
from gpu.kv_store import cache_store_route_refusal
from attention.upstream_bf16 import attention_upstream_check_store
from gpu.weights import DeviceWeights
from model.model import GlimmerModel
from ops.rms_norm import RMS_THREADS, rms_norm_kernel

# The capture staging copies' block width (Beat-It
# Wave 10): kv_row_copy_kernel strides the row from one
# block; 256 is the device KV module's own _KV_BLOCK
# width, the same choice spec/gpu_verify.mojo makes for
# its row copies.
from model.gpu_model.decode import _plain_rms_norm_impl, _embed_ones_impl, step_device_impl, logits_device_impl, hidden_device_impl, step_impl, logits_impl
from model.gpu_model.prefill import _plain_rms_norm_batch_impl, _plain_rms_norm_batch_device_impl, prefill_batch_resident_impl, prefill_batch_impl, prefill_impl, forward_rows_impl
from model.gpu_model.capture import _forward_block_capturing_device_core_impl, _forward_block_capturing_device_core_resident_impl, forward_block_capturing_device_impl, forward_block_capturing_argmax_device_impl

struct GpuGlimmerModel(Movable, ResidentForwardModel):
    """The device-resident Glimmer forward.
    Holds the CPU model (config, captures, fallback, loader of
    record) plus the device trio built from it at construction.
    """
    var cpu: GlimmerModel
    var rt: GpuRuntime
    var weights: DeviceWeights
    var kv: DeviceKvCache
    # Pathways Stage 1 (card stage, item 11): the second
    # cache store and the resolved route that selects it.
    # Construction builds exactly ONE store - the one the
    # resolved cache route (cache_dtype, the __init__'s
    # last parameter) names - and the other slots hold
    # those stores' empty() placeholders, never read.
    # Every forward below branches on cache_dtype at its
    # layer loops and hands the layer machinery (generic
    # over gpu.kv_store.DeviceKvStore) the built store.
    # On the standing f32 route the branch always takes
    # the kv side and behavior is the landed one, bit
    # for bit. Stage 2 (2026-12-02) added the third
    # store, kv_f16, on the same shape.
    var kv_bf16: DeviceKvCacheBf16
    var kv_f16: DeviceKvCacheF16
    # Pathways Stage 3: the fourth cache store, same
    # construction law (built only on the cache_fp8
    # route, empty() placeholder otherwise, never read).
    var kv_fp8: DeviceKvCacheFp8
    var cache_dtype: String
    # Wave D attention knobs (config seam): tile positions,
    # split-KV cap, split span; threaded into every layer's
    # resident attention launch.
    var attn_tile_positions: Int
    var attn_max_splits: Int
    var attn_split_span_positions: Int
    # Cycle-2 fix G309: the resolved ATTN_REDUCE variant
    # for this model's layer steps (True = tree).
    var attn_reduce_tree: Bool
    # Cycle-2 fix G052: the resolved DECODE_FUSE_ADDNORM
    # flag for this model's layer steps.
    var fuse_addnorm: Bool
    # Cycle-2 fix G128: the resolved ATTN_RING_DIRECT flag.
    var attn_ring_direct: Bool
    # Cycle-2 fix G084: the resolved PREFILL_DEQUANT_F16_CACHE flag.
    var prefill_dequant_f16_cache: Bool
    # Cycle-2 fix G064: the resolved ATTN_WIDEN fused flag.
    var attn_widen: Bool
    # Wave D prefill GEMM knobs (config seam): the prompt
    # batch size that takes the batched GEMM prefill path and
    # the batch size that takes its register-tiled structure.
    var prefill_gemm_min_batch: Int
    var gemm_tiled_min_batch: Int
    # Wave E prefill routing knob (config seam): the prompt
    # length at or above which prefill takes the batched
    # route (see config.prefill_uses_batch for the rule).
    # LAST field and LAST __init__ parameter, deliberately:
    # appending at the end keeps every existing positional
    # construction site landing its arguments in the same
    # parameters (the Wave D positional-slip lesson).
    var prefill_batch_min_tokens: Int
    # Wave F1-B kernel-variant knob (config seam): route the
    # decode GEMVs through the wave32-striped variants.
    # Appended after the Wave E field, before the
    # struct-internal embed_ones, with its __init__ parameter
    # appended last for the same positional-safety rule.
    var gemv_wave32: Bool
    # Wave F1-B: the fused gate+up knob (default off; same
    # plumbing and promotion law as the striping knob).
    var fuse_gate_up: Bool
    # Wave F1-B: the fused QKV knob (default off; same
    # plumbing and promotion law).
    var fuse_qkv: Bool
    # Tuning wave C1: the mixed-V fused QKV knob (default
    # off; same plumbing and promotion law).
    var fuse_qkv_mixed_v: Bool
    # Tuning wave C2: the VDR GEMV knob (default off; same
    # plumbing and promotion law).
    var gemv_vdr: Bool
    # Wave F2: the WMMA prefill knob (default off; same
    # plumbing and promotion law). Routes the batched
    # prefill projections through kernels/gemm_wmma.mojo.
    var prefill_wmma: Bool
    # Wave W1: the wide-tile WMMA variant knob (default
    # off; same plumbing and promotion law). Selects
    # kernels/gemm_wmma_wide.mojo when prefill_wmma is on.
    var prefill_wmma_wide: Bool
    # Beat-It Wave 1: the dequantize-once F16 WMMA knob
    # (default off; same plumbing and promotion law).
    # Routes the batched prefill projections through
    # kernels/dequant_f16.mojo + kernels/gemm_f16_wmma.mojo,
    # superseding the F2/W1 routes for byte slots.
    var prefill_dequant_f16: Bool
    # Beat-It Wave 2: the big-tile variant of the
    # dequantize-once knob (default off; same plumbing
    # and promotion law). Selects the 128x64-tile kernel
    # in kernels/gemm_f16_wmma.mojo when the dequant
    # route is taken; the wave-1 wide F16 kernel is the
    # fallback when it is off.
    var prefill_dequant_f16_big: Bool
    # Beat-It Wave 3: the vectorized dequant pass
    # variant of the same knob family (default off;
    # same plumbing and promotion law). Selects the
    # fast kernels in kernels/dequant_f16.mojo to fill
    # the route's F16 scratch; the wave-1 per-element
    # kernels are the fallback when it is off.
    var prefill_dequant_f16_fast: Bool
    # Beat-It Wave 4: the double-buffered staging
    # variant of the wave-2 big-tile kernel (default
    # off; same plumbing and promotion law). Selects
    # f16_gemm_wmma_big_dbuf_kernel in kernels/
    # gemm_f16_wmma.mojo for the route's projections;
    # the wave-2 big kernel is the fallback when it
    # is off.
    var prefill_dequant_f16_dbuf: Bool
    # Beat-It Wave 5: the GQA-grouped prefill
    # attention knob (default off; same plumbing and
    # promotion law). Routes the batched prefill
    # attention through the grouped tiled kernel in
    # model/gpu_layer_batch.mojo.
    var prefill_attn_gqa: Bool
    # Beat-It Wave 12: the split-dot restructure of
    # the grouped prefill attention (config default
    # off; seeded in the dispatch table since the
    # 2026-12-02 landing, so the tuned default
    # resolves it on). Routes the
    # batched prefill attention through the split-dot
    # kernel in model/gpu_layer_batch.mojo, whose
    # partials regroup summation against the grouped
    # kernel's.
    var prefill_attn_gqa_splitdot: Bool
    # Pathways Stage 1 Half B: the upstream RDNA
    # attention knob (default off; same plumbing and
    # promotion law). Routes the batched prefill
    # attention through Modular's compiled flash
    # attention over the BF16 cache's rows
    # (attention/upstream_bf16.mojo); its combination
    # law refuses it over any other cache route at
    # construction, below.
    var prefill_attn_upstream_bf16: Bool
    var upstream_scratch_pooled: Bool
    # Beat-It Wave 6: the device-resident prefill
    # knob (default off; same plumbing and promotion
    # law). Routes prefill_batch through
    # prefill_batch_resident: one embedding gather
    # launch, the embedding norm on device, the layer
    # chain buffer to buffer, one download at the end.
    var prefill_resident: Bool
    # Beat-It Wave 7: the batched KV append knob
    # (default off; same plumbing and promotion law).
    # Threads into the batch layer step, whose append
    # then plans the batch and moves it in one launch
    # per K/V when the planned slots are consecutive.
    var prefill_kv_append_batch: Bool
    # Beat-It Wave 8: the dequant route's arena
    # provisioning knob (default off; same plumbing
    # and promotion law). Provisions the route's F16
    # scratch from the runtime's grow-only arena and
    # skips the output zero-fill in model/
    # gpu_layer_batch.mojo; operands and kernels are
    # unchanged.
    var prefill_dequant_f16_arena: Bool
    # Beat-It Wave 10: the device-resident verify
    # knob (default off; same plumbing and promotion
    # law). Routes the capturing device forwards
    # through _forward_block_capturing_device_core_
    # resident: the block lives on device end to end
    # and only the captures and the finish cross.
    var verify_resident: Bool
    var verify_rope_scalar_pos: Bool
    # Beat-It Wave 11: the hoisted-header Q5_K head GEMV
    # knob (default off; same plumbing and promotion
    # law). Routes the output projection's Q5_K GEMV
    # through q5k_gemv_kernel_vdr_hoist when the VDR
    # route stands; bit-identical to the VDR kernel.
    var gemv_q5k_hoist: Bool
    # Critic cycle-1 lane (group L172): the Q6_K r2
    # route's knob (default off; same plumbing and
    # promotion law). Routes the layer projections'
    # Q6_K GEMVs through q6k_gemv_kernel_vdr_r2 when
    # the VDR route stands and the knob is on;
    # bit-identical to the VDR kernel.
    var gemv_q6k_r2: Bool
    # Critic cycle-2 fix round (Batch C integration):
    # the three kernel-route flags wired to their
    # launch sites in this round - fuse_qkv_vdr (G196),
    # gemm_blockdecode (G085), prefill_wmma_hdrcache
    # (G193); all default off, off reads back the
    # standing kernels exactly.
    var fuse_qkv_vdr: Bool
    var gemm_blockdecode: Bool
    var prefill_wmma_hdrcache: Bool
    # Wave F: the resident ones row for the embedding norm
    # (step_device's plain rms_norm weight), built lazily on
    # the first resident step and held for the model's life;
    # empty list = not built. Struct-internal (no __init__
    # parameter), so construction sites are untouched.
    var embed_ones: List[DeviceBuffer[DType.float32]]
    def __init__(
        out self,
        var cpu_model: GlimmerModel,
        context_len: Int,
        budget_bytes: Int,
        attn_tile_positions: Int = DEFAULT_ATTN_TILE_POSITIONS,
        attn_max_splits: Int = DEFAULT_ATTN_MAX_SPLITS,
        attn_split_span_positions: Int = DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
        prefill_gemm_min_batch: Int = DEFAULT_PREFILL_GEMM_MIN_BATCH,
        gemm_tiled_min_batch: Int = DEFAULT_GEMM_TILED_MIN_BATCH,
        prefill_batch_min_tokens: Int = DEFAULT_PREFILL_BATCH_MIN_TOKENS,
        gemv_wave32: Bool = False,
        fuse_gate_up: Bool = False,
        fuse_qkv: Bool = False,
        fuse_qkv_mixed_v: Bool = False,
        gemv_vdr: Bool = False,
        prefill_wmma: Bool = False,
        prefill_wmma_wide: Bool = False,
        prefill_dequant_f16: Bool = False,
        prefill_dequant_f16_big: Bool = False,
        prefill_dequant_f16_fast: Bool = False,
        prefill_dequant_f16_dbuf: Bool = False,
        prefill_attn_gqa: Bool = False,
        prefill_resident: Bool = False,
        prefill_kv_append_batch: Bool = False,
        prefill_dequant_f16_arena: Bool = False,
        verify_resident: Bool = False,
        gemv_q5k_hoist: Bool = False,
        prefill_attn_gqa_splitdot: Bool = False,
        cache_dtype: String = "f32",
        prefill_attn_upstream_bf16: Bool = False,
        upstream_scratch_pooled: Bool = False,
        gemv_q6k_r2: Bool = False,
        verify_rope_scalar_pos: Bool = False,
        fuse_qkv_vdr: Bool = False,
        gemm_blockdecode: Bool = False,
        prefill_wmma_hdrcache: Bool = False,
        attn_reduce_tree: Bool = False,
        fuse_addnorm: Bool = False,
        attn_ring_direct: Bool = False,
        prefill_dequant_f16_cache: Bool = False,
        attn_widen: Bool = False,
    ) raises:
        # Pathways Stage 1 (card stage, item 11): the
        # cache route is validated BEFORE anything is
        # built, so an unbuilt or unknown route refuses
        # by name with no device work spent. The table is
        # the seam's own (gpu.kv_store.
        # cache_store_route_refusal): f32 is the standing
        # reference route, bf16 the Stage 1 cache_bf16
        # route, f16 the Stage 2 cache_f16 route, fp8
        # the Stage 3 cache_fp8 route, the
        # other named slots refuse path_route_unbuilt
        # until their stages land.
        var route_refusal = cache_store_route_refusal(cache_dtype)
        if route_refusal != "":
            raise Error(route_refusal)
        # Pathways Stage 1 Half B: the upstream
        # attention route's combination law, checked at
        # the same pre-build position (resolution refuses
        # it first; a direct construction hears the same
        # name, config.paths owns the text).
        if prefill_attn_upstream_bf16:
            attention_upstream_check_store(cache_dtype)
        if prefill_gemm_min_batch <= 0 or gemm_tiled_min_batch <= 0:
            raise Error(
                "gpu_model_bad_shape: prefill GEMM batch thresholds must"
                " be positive, got "
                + String(prefill_gemm_min_batch)
                + "/"
                + String(gemm_tiled_min_batch)
            )
        if prefill_batch_min_tokens <= 0:
            raise Error(
                "gpu_model_bad_shape: prefill batch-route minimum tokens"
                " must be positive, got "
                + String(prefill_batch_min_tokens)
            )
        if prefill_wmma_wide and not prefill_wmma:
            raise Error(
                "gpu_model_bad_shape: prefill_wmma_wide requires"
                " prefill_wmma (the wide tiles are a variant of"
                " the WMMA prefill path, not a path of their own)"
            )
        # Build the device trio from the borrowed CPU model
        # BEFORE it moves into the struct: weights upload from
        # its cached bytes, the KV cache from its layer pattern
        # at the configured context length.
        var rt = GpuRuntime.create(budget_bytes)
        var weights = DeviceWeights.build(rt, cpu_model)
        # The cache construction switch (Pathways Stage 1,
        # item 11; Stage 2 added the f16 arm, Stage 3
        # the fp8 arm): exactly one
        # store is built - the one the resolved route
        # names, at its own repriced reservation - and the
        # other slots are their empty() placeholders. On
        # the f32 route this is the standing
        # DeviceKvCache.build, unchanged.
        var kv: DeviceKvCache
        var kv_bf16: DeviceKvCacheBf16
        var kv_f16: DeviceKvCacheF16
        var kv_fp8: DeviceKvCacheFp8
        if cache_dtype == "bf16":
            kv_bf16 = DeviceKvCacheBf16.build(
                rt,
                cpu_model.cfg.kinds.copy(),
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv = DeviceKvCache.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_f16 = DeviceKvCacheF16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_fp8 = DeviceKvCacheFp8.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
        elif cache_dtype == "f16":
            kv_f16 = DeviceKvCacheF16.build(
                rt,
                cpu_model.cfg.kinds.copy(),
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv = DeviceKvCache.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_bf16 = DeviceKvCacheBf16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_fp8 = DeviceKvCacheFp8.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
        elif cache_dtype == "fp8":
            kv_fp8 = DeviceKvCacheFp8.build(
                rt,
                cpu_model.cfg.kinds.copy(),
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv = DeviceKvCache.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_bf16 = DeviceKvCacheBf16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_f16 = DeviceKvCacheF16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
        else:
            kv = DeviceKvCache.build(
                rt,
                cpu_model.cfg.kinds.copy(),
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_bf16 = DeviceKvCacheBf16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_f16 = DeviceKvCacheF16.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
            kv_fp8 = DeviceKvCacheFp8.empty(
                cpu_model.cfg.kv_heads,
                cpu_model.cfg.head_dim,
                context_len,
            )
        self.cpu = cpu_model^
        self.rt = rt^
        self.weights = weights^
        self.kv = kv^
        self.kv_bf16 = kv_bf16^
        self.kv_f16 = kv_f16^
        self.kv_fp8 = kv_fp8^
        self.cache_dtype = cache_dtype
        self.attn_tile_positions = attn_tile_positions
        self.attn_max_splits = attn_max_splits
        self.attn_split_span_positions = attn_split_span_positions
        self.prefill_gemm_min_batch = prefill_gemm_min_batch
        self.gemm_tiled_min_batch = gemm_tiled_min_batch
        self.prefill_batch_min_tokens = prefill_batch_min_tokens
        self.gemv_wave32 = gemv_wave32
        self.fuse_gate_up = fuse_gate_up
        self.fuse_qkv = fuse_qkv
        self.fuse_qkv_mixed_v = fuse_qkv_mixed_v
        self.gemv_vdr = gemv_vdr
        self.prefill_wmma = prefill_wmma
        self.prefill_wmma_wide = prefill_wmma_wide
        self.prefill_dequant_f16 = prefill_dequant_f16
        self.prefill_dequant_f16_big = prefill_dequant_f16_big
        self.prefill_dequant_f16_fast = prefill_dequant_f16_fast
        self.prefill_dequant_f16_dbuf = prefill_dequant_f16_dbuf
        self.prefill_attn_gqa = prefill_attn_gqa
        self.prefill_resident = prefill_resident
        self.prefill_kv_append_batch = prefill_kv_append_batch
        self.prefill_dequant_f16_arena = prefill_dequant_f16_arena
        self.verify_resident = verify_resident
        self.verify_rope_scalar_pos = verify_rope_scalar_pos
        self.gemv_q5k_hoist = gemv_q5k_hoist
        self.gemv_q6k_r2 = gemv_q6k_r2
        self.fuse_qkv_vdr = fuse_qkv_vdr
        self.gemm_blockdecode = gemm_blockdecode
        self.prefill_wmma_hdrcache = prefill_wmma_hdrcache
        self.attn_reduce_tree = attn_reduce_tree
        self.fuse_addnorm = fuse_addnorm
        self.attn_ring_direct = attn_ring_direct
        self.prefill_dequant_f16_cache = prefill_dequant_f16_cache
        self.attn_widen = attn_widen
        self.prefill_attn_gqa_splitdot = prefill_attn_gqa_splitdot
        self.prefill_attn_upstream_bf16 = prefill_attn_upstream_bf16
        self.upstream_scratch_pooled = upstream_scratch_pooled
        self.embed_ones = List[DeviceBuffer[DType.float32]]()
        _ = log_debug(
            "model",
            "gpu model built layers="
            + String(self.cpu.cfg.layers)
            + " hidden="
            + String(self.cpu.cfg.hidden)
            + " context_len="
            + String(context_len)
            + " attn_tile="
            + String(attn_tile_positions)
            + " attn_max_splits="
            + String(attn_max_splits)
            + " attn_split_span="
            + String(attn_split_span_positions),
        )
        # Route selection at construction, on the diag
        # seam (Pathways Stage 1, item 11): the resolved
        # cache route and the KV reservation it priced.
        _ = log_debug(
            "model",
            "gpu model cache route="
            + self.cache_dtype
            + " kv_bytes="
            + String(self.kv_total_bytes()),
        )
    def kv_total_bytes(self) -> Int:
        """The built store's total KV reservation: the
        f32 store's on the reference route, a 16-bit
        store's (exactly half, at the one bytes-per-
        element definition) on the cache_bf16 and
        cache_f16 routes, the FP8 store's (elements
        plus its scale side data, the honest total) on
        the cache_fp8 route."""
        if self.cache_dtype == "bf16":
            return self.kv_bf16.total_bytes
        if self.cache_dtype == "f16":
            return self.kv_f16.total_bytes
        if self.cache_dtype == "fp8":
            return self.kv_fp8.total_bytes
        return self.kv.total_bytes
    def kv_next_position(self) raises -> Int:
        """The built store's next append position (layer
        0's, the model's position of record)."""
        if self.cache_dtype == "bf16":
            return self.kv_bf16.next_position(0)
        if self.cache_dtype == "f16":
            return self.kv_f16.next_position(0)
        if self.cache_dtype == "fp8":
            return self.kv_fp8.next_position(0)
        return self.kv.next_position(0)
    def kv_checkpoint_session(
        mut self, rows: Int
    ) raises -> DeviceKvCheckpointRoute:
        """A speculative-session checkpoint on the BUILT
        store, wrapped in the route handle
        (gpu.kv_checkpoint_route) so the session layer
        (spec/gpu_session.mojo) never names a concrete
        cache type. rows is the session's rollback
        depth, as DeviceKvCache.checkpoint takes it."""
        if self.cache_dtype == "bf16":
            var cp = self.kv_bf16.checkpoint(self.rt, rows)
            return DeviceKvCheckpointRoute.from_bf16(cp^)
        if self.cache_dtype == "f16":
            var cp = self.kv_f16.checkpoint(self.rt, rows)
            return DeviceKvCheckpointRoute.from_f16(cp^)
        if self.cache_dtype == "fp8":
            var cp = self.kv_fp8.checkpoint(self.rt, rows)
            return DeviceKvCheckpointRoute.from_fp8(cp^)
        var cp = self.kv.checkpoint(self.rt, rows)
        return DeviceKvCheckpointRoute.from_f32(cp^)
    def kv_rewind_session(
        mut self, cp: DeviceKvCheckpointRoute, to: Int
    ) raises:
        """Rewind the built store to a session checkpoint
        (the route handle's own route decides which
        store; a handle from another route refuses
        through the store's own snapshot checks)."""
        if cp.is_fp8:
            self.kv_fp8.rewind_to(self.rt, cp.fp8_cp.value(), to)
        elif cp.is_bf16:
            self.kv_bf16.rewind_to(self.rt, cp.bf16_cp.value(), to)
        elif cp.is_f16:
            self.kv_f16.rewind_to(self.rt, cp.f16_cp.value(), to)
        else:
            self.kv.rewind_to(self.rt, cp.f32_cp.value(), to)
    def kv_release_session_checkpoint(
        mut self, cp: DeviceKvCheckpointRoute
    ) raises:
        """Release a session checkpoint's reservation on
        the built store."""
        if cp.is_fp8:
            self.kv_fp8.release_checkpoint(cp.fp8_cp.value())
        elif cp.is_bf16:
            self.kv_bf16.release_checkpoint(cp.bf16_cp.value())
        elif cp.is_f16:
            self.kv_f16.release_checkpoint(cp.f16_cp.value())
        else:
            self.kv.release_checkpoint(cp.f32_cp.value())
    @staticmethod
    def open(
        path: String,
        context_len: Int,
        budget_bytes: Int,
        prefill_gemm_min_batch: Int = DEFAULT_PREFILL_GEMM_MIN_BATCH,
        gemm_tiled_min_batch: Int = DEFAULT_GEMM_TILED_MIN_BATCH,
        prefill_batch_min_tokens: Int = DEFAULT_PREFILL_BATCH_MIN_TOKENS,
    ) raises -> GpuGlimmerModel:
        """Open the CPU model at path (loader of record) and
        build the device model over it under the given budget
        cap (callers hand in EngineConfig.gpu_budget_bytes, so
        MOJO_ENGINE_GPU_BUDGET_BYTES is honored end to end).
        Mirrors GlimmerModel.open's shape. Attention knobs
        take their config defaults; open_attn is the explicit
        form. The GEMM batch thresholds default from
        the config package; the runner hands in EngineConfig's
        values so the MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH /
        MOJO_ENGINE_GEMM_TILED_MIN_BATCH overrides are
        honored end to end."""
        var cpu_model = GlimmerModel.open(path)
        return GpuGlimmerModel(
            cpu_model^,
            context_len,
            budget_bytes,
            DEFAULT_ATTN_TILE_POSITIONS,
            DEFAULT_ATTN_MAX_SPLITS,
            DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
            prefill_gemm_min_batch,
            gemm_tiled_min_batch,
            prefill_batch_min_tokens,
        )
    @staticmethod
    def open_attn(
        path: String,
        context_len: Int,
        budget_bytes: Int,
        attn_tile_positions: Int,
        attn_max_splits: Int,
        attn_split_span_positions: Int,
    ) raises -> GpuGlimmerModel:
        """open() with explicit Wave D attention knobs (the
        runner hands in EngineConfig's attn fields, so the
        MOJO_ENGINE_ATTN_* env vars are honored end to end)."""
        var cpu_model = GlimmerModel.open(path)
        return GpuGlimmerModel(
            cpu_model^,
            context_len,
            budget_bytes,
            attn_tile_positions,
            attn_max_splits,
            attn_split_span_positions,
        )
    def release_reservations(mut self) raises:
        """Teardown path for the budget ledger (Wave E, owed
        since Wave C): return this model's weights and KV
        reservations to its runtime, so a model built later in
        the same process/runtime reserves against the true free
        room instead of double-counting a destroyed model. Call
        when the model is being torn down; using the model
        after this call is a caller error (its buffers' room is
        no longer accounted). Releasing twice refuses
        gpu_budget_exceeded by name, through the structures'
        own release checks."""
        if self.cache_dtype == "bf16":
            self.kv_bf16.release_reservation(self.rt)
        elif self.cache_dtype == "f16":
            self.kv_f16.release_reservation(self.rt)
        elif self.cache_dtype == "fp8":
            self.kv_fp8.release_reservation(self.rt)
        else:
            self.kv.release_reservation(self.rt)
        self.weights.release_reservation(self.rt)
        _ = log_debug(
            "model",
            "gpu model reservations released weights="
            + String(self.weights.total_resident_bytes)
            + " kv="
            + String(self.kv_total_bytes()),
        )
    def _plain_rms_norm( mut self, x: List[Float32], eps: Float32 ) raises -> List[Float32]:
        return _plain_rms_norm_impl(self, x, eps)
    def _embed_ones(mut self) raises -> DeviceBuffer[DType.float32]:
        return _embed_ones_impl(self)
    def step_device( mut self, token_id: Int, position: Int ) raises -> DeviceBuffer[DType.float32]:
        return step_device_impl(self, token_id, position)
    def logits_device( mut self, var hidden_dev: DeviceBuffer[DType.float32] ) raises -> List[Float32]:
        return logits_device_impl(self, hidden_dev)
    def hidden_device( mut self, hidden: List[Float32] ) raises -> DeviceBuffer[DType.float32]:
        return hidden_device_impl(self, hidden)
    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        return step_impl(self, token_id, position)
    def logits(mut self, hidden: List[Float32]) raises -> List[Float32]:
        return logits_impl(self, hidden)
    def _plain_rms_norm_batch( mut self, x: List[Float32], batch: Int, eps: Float32 ) raises -> List[Float32]:
        return _plain_rms_norm_batch_impl(self, x, batch, eps)
    def _plain_rms_norm_batch_device( mut self, x_buf: DeviceBuffer[DType.float32], batch: Int, eps: Float32, ) raises -> DeviceBuffer[DType.float32]:
        return _plain_rms_norm_batch_device_impl(self, x_buf, batch, eps)
    def prefill_batch_resident( mut self, tokens: List[Int], start_position: Int ) raises -> List[Float32]:
        return prefill_batch_resident_impl(self, tokens, start_position)
    def prefill_batch( mut self, tokens: List[Int], start_position: Int ) raises -> List[Float32]:
        return prefill_batch_impl(self, tokens, start_position)
    def prefill(mut self, prompt_ids: List[Int]) raises -> List[Float32]:
        return prefill_impl(self, prompt_ids)
    def forward_rows(mut self, tokens: List[Int]) raises -> List[Float32]:
        return forward_rows_impl(self, tokens)
    def cache_position_device(self) raises -> Int:
        """The committed device-cache position (positions
        appended and not rewound), the GPU speculative
        session's base: the device twin of GlimmerModel.
        cache_position over the DeviceKvCache."""
        return self.kv_next_position()
    def _forward_block_capturing_device_core( mut self, tokens: List[Int], capture_layers: List[Int], verify_min_t: Int, verify_max_t: Int, ) raises -> Tuple[List[Float32], List[Float32]]:
        return _forward_block_capturing_device_core_impl(self, tokens, capture_layers, verify_min_t, verify_max_t)
    def _forward_block_capturing_device_core_resident( mut self, tokens: List[Int], capture_layers: List[Int], verify_min_t: Int, verify_max_t: Int, mut captures_out: List[Float32], ) raises -> DeviceBuffer[DType.float32]:
        return _forward_block_capturing_device_core_resident_impl(self, tokens, capture_layers, verify_min_t, verify_max_t, captures_out)
    def forward_block_capturing_device( mut self, tokens: List[Int], capture_layers: List[Int], verify_min_t: Int, verify_max_t: Int, ) raises -> Tuple[List[Float32], List[Float32]]:
        return forward_block_capturing_device_impl(self, tokens, capture_layers, verify_min_t, verify_max_t)
    def forward_block_capturing_argmax_device( mut self, tokens: List[Int], capture_layers: List[Int], verify_min_t: Int, verify_max_t: Int, ) raises -> Tuple[List[Int], List[Float32]]:
        return forward_block_capturing_argmax_device_impl(self, tokens, capture_layers, verify_min_t, verify_max_t)