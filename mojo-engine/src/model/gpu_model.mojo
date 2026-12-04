# gpu_model.mojo - the Glimmer transformer forward on device,
# Lane C3 (Wave C). The GPU twin of model.mojo's CPU path.
#
# Contract: mojo-engine/WAVE_C_INTERFACES.md, Lane C3.
# GpuGlimmerModel implements the SAME ForwardModel trait
# (generate/generate.mojo) as GlimmerForwardAdapter, so B4's
# generate() drives it unmodified: prefill is the step loop,
# there is no batched prefill, exactly as Wave B.
#
# Construction: the CPU GlimmerModel is opened first and stays
# the loader of record (its cached bytes are the upload
# source), the config source, the captures holder, and the
# documented fallback (the runner's CPU path). DeviceWeights
# uploads every slot ONCE from those bytes; DeviceKvCache is
# built at the configured context length (EngineConfig's
# context_len, handed in by the caller - this module reads no
# env vars, the config package's law). The budget cap comes from
# GpuRuntime's construction (Lane C1 owns the
# MOJO_ENGINE_GPU_BUDGET_BYTES config value; the runner hands
# EngineConfig.gpu_budget_bytes in (config field: Lane C1).
#
# Wave D (Lane D4): gpu_layer_step is now the resident chain
# (activations stay on device inside each layer) and windowed
# layers run past the 2,048 wrap on device (ring appends +
# visible-order gather in DeviceKvCache); the CPU fallback is
# no longer the only path past the window.
#
# step() mirrors GlimmerModel.step statement for statement:
#   1. embedding row on device (gpu_embed_token, C2);
#   2. the weightless embedding norm as a PLAIN rms_norm via
#      rms_norm_kernel (grid = 1 row, block = RMS_THREADS,
#      ones as the weight row - the kernel's weighted formula
#      with ones is the plain form, the same arithmetic-path
#      argument rms_norm_plain_cpu makes on the CPU side);
#   3. gpu_layer_step_cfg for all layers in order (C2; Wave
#      D reconciliation threads the attention tile/split
#      knobs through, pointed at the resident step), which
#      appends to the DeviceKvCache as it goes.
# Captures: the CPU model's captures remain the isolation tool
# (the contract says so for C2; the same holds here). What
# this file wires: when the CPU model's capture_enabled flag
# is set, step() records capture_embed (the post-norm
# embedding row, the CPU step's capture point) into the CPU
# model. The GPU layer step (C2's gpu_layer_step) adds no
# capture hooks of its own; per-layer captures exist only on
# the CPU model's step. A divergence hunt uses CPU captures
# plus C2's per-layer server proof; stated plainly so nobody
# expects device-side layer captures from this file.
#
# logits() is C2's gpu_logits over the resident head weights.
#
# Wave D (Lane D1): prefill() / prefill_batch() add the
# batched GEMM prefill path (projections via
# src/kernels/gemm.mojo through gpu_layer_step_batch);
# step() and logits() - the decode path - are untouched, and
# prefill returns the same last hidden row step() would.
#
# Beat-It Wave 6 (2026-12-01): prefill_batch_resident()
# is prefill_batch with the batch resident on device end
# to end (one embedding gather launch, the embedding
# norm on device, gpu_layer_step_batch_buf_cfg per
# layer, one download at the end), selected by the
# prefill_resident knob. The stages are the host route's
# own kernels over the same values, so the last row is
# bit-identical; the verify forward below keeps the
# host-chained embedding stage, exactly as Wave 5 kept
# the spec path on the per-head attention kernel.
#
# Wave F (Lane F1-A, item 1): step-level activation
# residency. step_device() runs one whole decode step with
# the hidden row ON DEVICE from the embedding to the last
# layer: gpu_embed_token_device, the plain embedding norm
# over a resident ones row (built once, lazily, and held in
# embed_ones below - step() used to rebuild and re-upload
# that row on every call), then gpu_layer_step_buf per
# layer, buffer to buffer. logits_device() finishes the
# step through gpu_logits_buf, so a decode step's only host
# crossing is the final logits download the argmax needs.
# step() is now download(step_device(...)) and keeps the
# trait surface (and its results) unchanged. The resident
# decode loop that consumes the pair lives in
# generate/generate.mojo (generate_device) and is what the
# runners drive; the trait's generate() still works over
# step()/logits() for the CPU-shaped callers and proofs.
#
# Named refusals: gpu_model_bad_token (token outside vocab,
# checked before any device work, mirroring
# model_bad_token), gpu_model_bad_shape (hidden row width at
# logits time, mirroring model_bad_shape), plus whatever the
# C1/C2 surfaces refuse by name underneath (gpu_no_device,
# gpu_budget_exceeded, gpu_kv_capacity_exceeded, ...), propagated
# untouched. Diag seam: phase `model`, model.mojo's phase.

from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
    DEFAULT_GEMM_TILED_MIN_BATCH,
    DEFAULT_GPU_BUDGET_BYTES,
    DEFAULT_PREFILL_BATCH_MIN_TOKENS,
    DEFAULT_PREFILL_GEMM_MIN_BATCH,
    prefill_uses_batch,
)
from max.gpu.host import DeviceBuffer

from diag import log_debug
from generate.generate import ForwardModel, ResidentForwardModel
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
    download_f32,
    upload_f32,
)
from gpu.device_kv import DeviceKvCache, kv_row_copy_kernel
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.device_kv_f16 import DeviceKvCacheF16
from gpu.device_kv_fp8 import DeviceKvCacheFp8
from gpu.kv_checkpoint_route import DeviceKvCheckpointRoute
from gpu.kv_store import cache_store_route_refusal
from attention.upstream_bf16 import attention_upstream_check_store
from gpu.weights import DeviceWeights
from model.gpu_layer import (
    gpu_layer_step_buf,
    gpu_layer_step_cfg,
    gpu_logits,
    gpu_logits_buf,
)
from kernels.verify_gemv.verify_gemv import verify_check_t
from model.gpu_layer_batch import (
    gpu_layer_step_batch_cfg,
    gpu_layer_step_batch_buf_cfg,
    batch_row_slice,
)
from model.model import GlimmerModel
from ops.gpu_embedding import (
    gpu_embed_token,
    gpu_embed_token_device,
    gpu_embed_batch_device,
)
from ops.rms_norm import RMS_THREADS, rms_norm_kernel
from spec.gpu_verify import (
    gpu_layer_step_verify,
    gpu_layer_step_verify_buf,
    spec_capture_layer_index,
    verify_logits_argmax_buf_device,
    verify_logits_argmax_device,
    verify_logits_buf_device,
    verify_logits_device,
)

# The capture staging copies' block width (Beat-It
# Wave 10): kv_row_copy_kernel strides the row from one
# block; 256 is the device KV module's own _KV_BLOCK
# width, the same choice spec/gpu_verify.mojo makes for
# its row copies.
comptime _CAPTURE_ROW_THREADS = 256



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
    # Cycle-2 fix G128: the resolved ATTN_RING_DIRECT
    # flag for this model's layer steps.
    var attn_ring_direct: Bool
    # Cycle-2 fix G084: the resolved
    # PREFILL_DEQUANT_F16_CACHE flag for this model's
    # batch steps.
    var prefill_dequant_f16_cache: Bool
    # Cycle-2 fix G064: the resolved ATTN_WIDEN fused
    # flag for this model's layer steps.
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

    def _plain_rms_norm(
        mut self, x: List[Float32], eps: Float32
    ) raises -> List[Float32]:
        """The CPU step's weightless embedding norm, on device:
        rms_norm_kernel with a ones weight row, grid = 1 row.
        """
        var n = len(x)
        if n == 0:
            raise Error("gpu_model_bad_shape: embedding norm got an empty row")
        var ones = List[Float32](capacity=n)
        ones.resize(n, Float32(1.0))
        var x_dev = upload_f32(self.rt, x)
        var w_dev = upload_f32(self.rt, ones)
        var y_dev = self.rt.ctx.enqueue_create_buffer[DType.float32](n)
        self.rt.ctx.enqueue_function[rms_norm_kernel](
            x_dev,
            w_dev,
            y_dev,
            Int32(n),
            eps,
            grid_dim=1,
            block_dim=RMS_THREADS,
        )
        self.rt.ctx.synchronize()
        return download_f32(self.rt, y_dev, n)

    def _embed_ones(mut self) raises -> DeviceBuffer[DType.float32]:
        """The resident ones row (hidden floats of 1.0) that
        the plain embedding norm uses as its weight, built and
        uploaded ONCE per model (Wave F; step() used to build
        and upload it on every call). Returns a view; the
        model owns the buffer for its whole life - callers
        must never release it."""
        if len(self.embed_ones) == 0:
            var n = self.cpu.cfg.hidden
            var ones = List[Float32](capacity=n)
            ones.resize(n, Float32(1.0))
            self.embed_ones.append(upload_f32(self.rt, ones))
            _ = log_debug("model", "embed ones row built hidden=" + String(n))
        return self.embed_ones[0].copy()

    def step_device(
        mut self, token_id: Int, position: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """One token at one absolute position through the whole
        stack, the hidden row RESIDENT on device end to end
        (Wave F, Lane F1-A item 1): embedding dequant on
        device, the plain embedding norm on device over the
        resident ones row, then gpu_layer_step_buf for all
        layers in order, buffer to buffer, appending to the
        device KV cache as it goes. Returns the final hidden
        row as a device buffer (the caller owns it: feed it
        to logits_device, or release it with
        rt.release_f32(buf, hidden)). Mirrors step()
        statement for statement, including the capture point:
        with captures enabled the post-norm embedding row is
        downloaded into the CPU model, the step's only extra
        crossing, and only in capture mode."""
        var cfg = self.cpu.cfg.copy()
        if token_id < 0 or token_id >= cfg.vocab:
            raise Error(
                "gpu_model_bad_token: token "
                + String(token_id)
                + " outside vocab "
                + String(cfg.vocab)
            )
        if position < 0:
            raise Error(
                "gpu_model_bad_shape: negative position " + String(position)
            )
        var x = gpu_embed_token_device(self.rt, self.weights, token_id)
        var normed = self.rt.acquire_f32(cfg.hidden)
        self.rt.ctx.enqueue_function[rms_norm_kernel](
            x,
            self._embed_ones(),
            normed,
            Int32(cfg.hidden),
            cfg.rms_eps,
            grid_dim=1,
            block_dim=RMS_THREADS,
        )
        self.rt.release_f32(x^, cfg.hidden)
        x = normed^
        if self.cpu.capture_enabled:
            self.cpu.capture_embed = download_f32(self.rt, x, cfg.hidden)
        for layer in range(cfg.layers):
            if self.cache_dtype == "bf16":
                x = gpu_layer_step_buf(
                    self.rt,
                    self.weights,
                    self.kv_bf16,
                    self.cpu,
                    x^,
                    layer,
                    position,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.gemv_wave32,
                    self.fuse_gate_up,
                    self.fuse_qkv,
                    self.fuse_qkv_mixed_v,
                    self.gemv_vdr,
                    self.gemv_q6k_r2,
                    self.fuse_qkv_vdr,
                    self.attn_reduce_tree,
                    self.fuse_addnorm,
                    self.attn_ring_direct,
                    self.attn_widen,
                )
            elif self.cache_dtype == "f16":
                x = gpu_layer_step_buf(
                    self.rt,
                    self.weights,
                    self.kv_f16,
                    self.cpu,
                    x^,
                    layer,
                    position,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.gemv_wave32,
                    self.fuse_gate_up,
                    self.fuse_qkv,
                    self.fuse_qkv_mixed_v,
                    self.gemv_vdr,
                    self.gemv_q6k_r2,
                    self.fuse_qkv_vdr,
                    self.attn_reduce_tree,
                    self.fuse_addnorm,
                    self.attn_ring_direct,
                    self.attn_widen,
                )
            elif self.cache_dtype == "fp8":
                x = gpu_layer_step_buf(
                    self.rt,
                    self.weights,
                    self.kv_fp8,
                    self.cpu,
                    x^,
                    layer,
                    position,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.gemv_wave32,
                    self.fuse_gate_up,
                    self.fuse_qkv,
                    self.fuse_qkv_mixed_v,
                    self.gemv_vdr,
                    self.gemv_q6k_r2,
                    self.fuse_qkv_vdr,
                    self.attn_reduce_tree,
                    self.fuse_addnorm,
                    self.attn_ring_direct,
                    self.attn_widen,
                )
            else:
                x = gpu_layer_step_buf(
                    self.rt,
                    self.weights,
                    self.kv,
                    self.cpu,
                    x^,
                    layer,
                    position,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.gemv_wave32,
                    self.fuse_gate_up,
                    self.fuse_qkv,
                    self.fuse_qkv_mixed_v,
                    self.gemv_vdr,
                    self.gemv_q6k_r2,
                    self.fuse_qkv_vdr,
                    self.attn_reduce_tree,
                    self.fuse_addnorm,
                    self.attn_ring_direct,
                    self.attn_widen,
                )
        _ = log_debug(
            "model",
            "gpu step resident token="
            + String(token_id)
            + " position="
            + String(position),
        )
        return x^

    def logits_device(
        mut self, var hidden_dev: DeviceBuffer[DType.float32]
    ) raises -> List[Float32]:
        """Finished logits for a RESIDENT hidden row (the
        output of step_device): gpu_logits_buf's head chain
        on buffers, one download of the logits row - the
        decode step's only host crossing, and the one the
        host-side argmax genuinely needs. Consumes the
        hidden buffer (the head chain releases it)."""
        var y_dev = gpu_logits_buf(
            self.rt,
            self.weights,
            self.cpu,
            hidden_dev^,
            self.gemv_wave32,
            self.gemv_vdr,
            self.gemv_q5k_hoist,
        )
        var raw_len = self.cpu.output.rows
        var out = download_f32(self.rt, y_dev, raw_len)
        self.rt.release_f32(y_dev^, raw_len)
        return out^

    def hidden_device(
        mut self, hidden: List[Float32]
    ) raises -> DeviceBuffer[DType.float32]:
        """Upload a host hidden row into a pooled device
        buffer (the resident decode loop's entry point for a
        prefill's last row, which the trait prefill returns
        on the host). The caller owns the buffer."""
        var cfg = self.cpu.cfg.copy()
        if len(hidden) != cfg.hidden:
            raise Error(
                "gpu_model_bad_shape: hidden row of "
                + String(len(hidden))
                + ", hidden is "
                + String(cfg.hidden)
            )
        var buf = self.rt.acquire_f32(cfg.hidden)
        var host = self.rt.ctx.enqueue_create_host_buffer[DType.float32](
            cfg.hidden
        )
        for i in range(cfg.hidden):
            host[i] = hidden[i]
        self.rt.ctx.enqueue_copy(src_buf=host, dst_buf=buf)
        return buf^

    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        """One token at one absolute position through the whole
        stack on device; appends to the device KV cache (inside
        gpu_layer_step_buf); returns the final hidden row.
        Mirrors GlimmerModel.step statement for statement.
        Wave F: the body is step_device's; this method is its
        host surface (resident step + the one download), so
        the trait's callers get the resident path too."""
        var x = self.step_device(token_id, position)
        var out = download_f32(self.rt, x, self.cpu.cfg.hidden)
        self.rt.release_f32(x^, self.cpu.cfg.hidden)
        _ = log_debug(
            "model",
            "gpu step token="
            + String(token_id)
            + " position="
            + String(position),
        )
        return out^

    def logits(mut self, hidden: List[Float32]) raises -> List[Float32]:
        """Finished logits for one hidden row: C2's gpu_logits
        (final norm, head GEMV, scale-then-softcap on device).
        """
        var cfg = self.cpu.cfg.copy()
        if len(hidden) != cfg.hidden:
            raise Error(
                "gpu_model_bad_shape: logits got hidden row of "
                + String(len(hidden))
                + ", hidden is "
                + String(cfg.hidden)
            )
        return gpu_logits(
            self.rt,
            self.weights,
            self.cpu,
            hidden,
            self.gemv_wave32,
            self.gemv_vdr,
            self.gemv_q5k_hoist,
        )

    def _plain_rms_norm_batch(
        mut self, x: List[Float32], batch: Int, eps: Float32
    ) raises -> List[Float32]:
        """The embedding norm over a flat batch: rms_norm_kernel
        with a ones weight row, grid = batch rows. The batched
        twin of _plain_rms_norm (same arithmetic per row)."""
        var cfg = self.cpu.cfg.copy()
        var n = cfg.hidden
        if len(x) != batch * n or batch <= 0:
            raise Error(
                "gpu_model_bad_shape: embedding norm batch has "
                + String(len(x))
                + " elements, expected "
                + String(batch * n)
            )
        var ones = List[Float32](capacity=n)
        ones.resize(n, Float32(1.0))
        var x_dev = upload_f32(self.rt, x)
        var w_dev = upload_f32(self.rt, ones)
        var y_dev = self.rt.ctx.enqueue_create_buffer[DType.float32](len(x))
        self.rt.ctx.enqueue_function[rms_norm_kernel](
            x_dev,
            w_dev,
            y_dev,
            Int32(n),
            eps,
            grid_dim=batch,
            block_dim=RMS_THREADS,
        )
        self.rt.ctx.synchronize()
        return download_f32(self.rt, y_dev, len(x))

    def _plain_rms_norm_batch_device(
        mut self,
        x_buf: DeviceBuffer[DType.float32],
        batch: Int,
        eps: Float32,
    ) raises -> DeviceBuffer[DType.float32]:
        """The embedding norm over a RESIDENT flat batch
        (Beat-It Wave 6): _plain_rms_norm_batch's own
        launch - rms_norm_kernel, grid = batch rows, the
        ones weight row - over a device buffer, with the
        resident ones row (_embed_ones) standing in for
        the host version's per-call upload of the same
        ones. Same kernel, same grid, same values: the
        outputs are bit-identical. No synchronize: the
        queue orders the launch against the chain that
        consumes the result."""
        var cfg = self.cpu.cfg.copy()
        var n = cfg.hidden
        if batch <= 0:
            raise Error(
                "gpu_model_bad_shape: embedding norm batch must be"
                " positive, got "
                + String(batch)
            )
        var y_dev = self.rt.ctx.enqueue_create_buffer[DType.float32](
            batch * n
        )
        self.rt.ctx.enqueue_function[rms_norm_kernel](
            x_buf,
            self._embed_ones(),
            y_dev,
            Int32(n),
            eps,
            grid_dim=batch,
            block_dim=RMS_THREADS,
        )
        return y_dev^

    def prefill_batch_resident(
        mut self, tokens: List[Int], start_position: Int
    ) raises -> List[Float32]:
        """Batched prefill, FULLY DEVICE-RESIDENT
        (Beat-It Wave 6): prefill_batch's stages with the
        batch living on device end to end - one embedding
        gather launch (gpu_embed_batch_device) instead of
        the per-token loop, the plain embedding norm on
        device, one gpu_layer_step_batch_buf_cfg per
        layer instead of the host-chained step, and ONE
        download of the finished batch, where
        prefill_batch's chain crosses to the host at
        every stage boundary (52 synchronizing downloads
        in the layer loop alone). Every stage is the
        host route's own kernel over the same values, and
        Float32 copies are exact, so the returned last
        row is bit-identical to prefill_batch's; the
        wave-6 device proof holds the two routes to
        exactly that. Validation matches prefill_batch's
        refusals, checked for the whole batch before any
        device work. With captures enabled the post-norm
        batch downloads once for the capture point, as in
        prefill_batch; the capture is the only extra
        crossing, and only in capture mode."""
        var cfg = self.cpu.cfg.copy()
        var batch = len(tokens)
        if batch == 0:
            raise Error("gpu_model_bad_shape: prefill batch is empty")
        if start_position < 0:
            raise Error(
                "gpu_model_bad_shape: negative start position "
                + String(start_position)
            )
        for i in range(batch):
            if tokens[i] < 0 or tokens[i] >= cfg.vocab:
                raise Error(
                    "gpu_model_bad_token: token id "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(cfg.vocab)
                )
        var x = gpu_embed_batch_device(self.rt, self.weights, tokens)
        x = self._plain_rms_norm_batch_device(x, batch, cfg.rms_eps)
        if self.cpu.capture_enabled:
            var host_batch = download_f32(
                self.rt, x, batch * cfg.hidden
            )
            self.cpu.capture_embed = batch_row_slice(
                host_batch, batch - 1, cfg.hidden
            )
        for layer in range(cfg.layers):
            if self.cache_dtype == "bf16":
                x = gpu_layer_step_batch_buf_cfg(
                    self.rt,
                    self.weights,
                    self.kv_bf16,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    self.prefill_attn_upstream_bf16,
                    self.upstream_scratch_pooled,
                    self.gemm_blockdecode,
                    self.prefill_wmma_hdrcache,
                    self.attn_ring_direct,
                    self.prefill_dequant_f16_cache,
                )
            elif self.cache_dtype == "f16":
                x = gpu_layer_step_batch_buf_cfg(
                    self.rt,
                    self.weights,
                    self.kv_f16,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    attn_ring_direct=self.attn_ring_direct,
                    prefill_dequant_f16_cache=self.prefill_dequant_f16_cache,
                )
            elif self.cache_dtype == "fp8":
                x = gpu_layer_step_batch_buf_cfg(
                    self.rt,
                    self.weights,
                    self.kv_fp8,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    attn_ring_direct=self.attn_ring_direct,
                    prefill_dequant_f16_cache=self.prefill_dequant_f16_cache,
                )
            else:
                x = gpu_layer_step_batch_buf_cfg(
                    self.rt,
                    self.weights,
                    self.kv,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    self.prefill_attn_upstream_bf16,
                    self.upstream_scratch_pooled,
                    self.gemm_blockdecode,
                    self.prefill_wmma_hdrcache,
                    self.attn_ring_direct,
                    self.prefill_dequant_f16_cache,
                )
        var out = download_f32(self.rt, x, batch * cfg.hidden)
        _ = log_debug(
            "model",
            "gpu prefill_batch resident tokens="
            + String(batch)
            + " start="
            + String(start_position),
        )
        return batch_row_slice(out, batch - 1, cfg.hidden)

    def prefill_batch(
        mut self, tokens: List[Int], start_position: Int
    ) raises -> List[Float32]:
        """Batched prefill (Wave D, Lane D1): the whole prompt
        through the stack with GEMM projections, returning the
        LAST hidden row. Per-position semantics are
        gpu_layer_step's, batched by gpu_layer_step_batch:
        embeddings gathered per token (the gather has no
        projection to batch), the plain embedding norm as one
        launch over the flat batch, then one batched layer
        step per layer. Token/position validation matches
        step()'s refusals, checked for the whole batch before
        any device work."""
        var cfg = self.cpu.cfg.copy()
        var batch = len(tokens)
        if batch == 0:
            raise Error("gpu_model_bad_shape: prefill batch is empty")
        if start_position < 0:
            raise Error(
                "gpu_model_bad_shape: negative start position "
                + String(start_position)
            )
        for i in range(batch):
            if tokens[i] < 0 or tokens[i] >= cfg.vocab:
                raise Error(
                    "gpu_model_bad_token: token id "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(cfg.vocab)
                )
        if self.prefill_resident:
            # Beat-It Wave 6: the device-resident route -
            # same stages, same values, the batch never
            # leaves the device between them.
            return self.prefill_batch_resident(tokens, start_position)
        var x = List[Float32](capacity=batch * cfg.hidden)
        x.resize(batch * cfg.hidden, Float32(0.0))
        for i in range(batch):
            var row = gpu_embed_token(self.rt, self.weights, tokens[i])
            for j in range(cfg.hidden):
                x[i * cfg.hidden + j] = row[j]
        x = self._plain_rms_norm_batch(x, batch, cfg.rms_eps)
        if self.cpu.capture_enabled:
            self.cpu.capture_embed = batch_row_slice(x, batch - 1, cfg.hidden)
        for layer in range(cfg.layers):
            if self.cache_dtype == "bf16":
                x = gpu_layer_step_batch_cfg(
                    self.rt,
                    self.weights,
                    self.kv_bf16,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    self.prefill_attn_upstream_bf16,
                    self.upstream_scratch_pooled,
                    self.gemm_blockdecode,
                    self.prefill_wmma_hdrcache,
                    self.attn_ring_direct,
                    self.prefill_dequant_f16_cache,
                )
            elif self.cache_dtype == "f16":
                x = gpu_layer_step_batch_cfg(
                    self.rt,
                    self.weights,
                    self.kv_f16,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    attn_ring_direct=self.attn_ring_direct,
                    prefill_dequant_f16_cache=self.prefill_dequant_f16_cache,
                )
            elif self.cache_dtype == "fp8":
                x = gpu_layer_step_batch_cfg(
                    self.rt,
                    self.weights,
                    self.kv_fp8,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    attn_ring_direct=self.attn_ring_direct,
                    prefill_dequant_f16_cache=self.prefill_dequant_f16_cache,
                )
            else:
                x = gpu_layer_step_batch_cfg(
                    self.rt,
                    self.weights,
                    self.kv,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start_position,
                    self.gemm_tiled_min_batch,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    self.prefill_wmma,
                    self.prefill_wmma_wide,
                    self.prefill_dequant_f16,
                    self.prefill_dequant_f16_big,
                    self.prefill_dequant_f16_fast,
                    self.prefill_dequant_f16_dbuf,
                    self.prefill_attn_gqa,
                    self.prefill_kv_append_batch,
                    self.prefill_dequant_f16_arena,
                    self.prefill_attn_gqa_splitdot,
                    self.prefill_attn_upstream_bf16,
                    self.upstream_scratch_pooled,
                    self.gemm_blockdecode,
                    self.prefill_wmma_hdrcache,
                    self.attn_ring_direct,
                    self.prefill_dequant_f16_cache,
                )
        _ = log_debug(
            "model",
            "gpu prefill_batch tokens="
            + String(batch)
            + " start="
            + String(start_position),
        )
        return batch_row_slice(x, batch - 1, cfg.hidden)

    def prefill(mut self, prompt_ids: List[Int]) raises -> List[Float32]:
        """The ForwardModel prefill seam (Wave D, routing
        rule Wave E): the batched route serves the prompt
        only when its length reaches BOTH the configured
        GEMM minimum batch and the configured batch-route
        minimum token count (config.prefill_uses_batch -
        the measured crossover knob,
        MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS); below either,
        the per-row resident step loop. Both arms start at
        the cache's next position (kv_next_position), so a
        prefill on a non-empty cache continues where the
        cache stands; an empty prompt refuses by name.
        Returns the last hidden row either way."""
        if len(prompt_ids) == 0:
            raise Error("gpu_model_bad_shape: prefill prompt is empty")
        var pos = self.kv_next_position()
        if prefill_uses_batch(
            len(prompt_ids),
            self.prefill_gemm_min_batch,
            self.prefill_batch_min_tokens,
        ):
            return self.prefill_batch(prompt_ids, pos)
        var hidden = self.step(prompt_ids[0], pos)
        for i in range(1, len(prompt_ids)):
            hidden = self.step(prompt_ids[i], pos + i)
        return hidden^

    def forward_rows(mut self, tokens: List[Int]) raises -> List[Float32]:
        """The token list from layer 0's next device-cache
        position; returns the LAST hidden row. The GPU twin of
        GlimmerModel.forward_rows, present so the runner's
        prefill-measurement construction keeps the identical
        shape on both paths. Wave D: this IS the prefill seam
        (prefill() above) - the measurement now times the
        batched path, and the Wave C per-row path remains
        reachable by raising MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH
        above the prompt length."""
        return self.prefill(tokens)

    def cache_position_device(self) raises -> Int:
        """The committed device-cache position (positions
        appended and not rewound), the GPU speculative
        session's base: the device twin of GlimmerModel.
        cache_position over the DeviceKvCache."""
        return self.kv_next_position()

    def _forward_block_capturing_device_core(
        mut self,
        tokens: List[Int],
        capture_layers: List[Int],
        verify_min_t: Int,
        verify_max_t: Int,
    ) raises -> Tuple[List[Float32], List[Float32]]:
        """The shared body of the two device capturing
        forwards: validate, embed, run the verify layer
        stack, and return (final hidden rows [T][hidden],
        captures [layers][T][hidden]). The finishes differ
        only in how the logits leave the device (Wave P2):
        forward_block_capturing_device downloads the full
        [T][vocab] logits; forward_block_capturing_argmax_
        device reduces them on device."""
        var cfg = self.cpu.cfg.copy()
        if len(tokens) == 0:
            raise Error(
                "model_empty_block: forward_block_capturing_device got"
                " no tokens"
            )
        for ci in range(len(capture_layers)):
            if capture_layers[ci] < 0 or capture_layers[ci] >= cfg.layers:
                raise Error(
                    "model_capture_layer_out_of_range: layer "
                    + String(capture_layers[ci])
                    + " outside the stack of "
                    + String(cfg.layers)
                )
        _ = verify_check_t(len(tokens), verify_min_t, verify_max_t)
        var batch = len(tokens)
        var start = self.kv_next_position()
        for i in range(batch):
            if tokens[i] < 0 or tokens[i] >= cfg.vocab:
                raise Error(
                    "gpu_model_bad_token: token id "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(cfg.vocab)
                )
        var x = List[Float32](capacity=batch * cfg.hidden)
        x.resize(batch * cfg.hidden, Float32(0.0))
        for i in range(batch):
            var row = gpu_embed_token(self.rt, self.weights, tokens[i])
            for j in range(cfg.hidden):
                x[i * cfg.hidden + j] = row[j]
        x = self._plain_rms_norm_batch(x, batch, cfg.rms_eps)
        var captures = List[Float32](
            capacity=len(capture_layers) * batch * cfg.hidden
        )
        captures.resize(
            len(capture_layers) * batch * cfg.hidden, Float32(0.0)
        )
        for layer in range(cfg.layers):
            var ci = spec_capture_layer_index(capture_layers, layer)
            if ci >= 0:
                var dst = ci * batch * cfg.hidden
                for i in range(batch * cfg.hidden):
                    captures[dst + i] = x[i]
            if self.cache_dtype == "bf16":
                x = gpu_layer_step_verify(
                    self.rt,
                    self.weights,
                    self.kv_bf16,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                )
            elif self.cache_dtype == "f16":
                x = gpu_layer_step_verify(
                    self.rt,
                    self.weights,
                    self.kv_f16,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                )
            elif self.cache_dtype == "fp8":
                x = gpu_layer_step_verify(
                    self.rt,
                    self.weights,
                    self.kv_fp8,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                )
            else:
                x = gpu_layer_step_verify(
                    self.rt,
                    self.weights,
                    self.kv,
                    self.cpu,
                    x,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                )
        _ = log_debug(
            "model.verify.device",
            "block tokens="
            + String(batch)
            + " base="
            + String(start)
            + " capture_layers="
            + String(len(capture_layers)),
        )
        return (x^, captures^)

    def _forward_block_capturing_device_core_resident(
        mut self,
        tokens: List[Int],
        capture_layers: List[Int],
        verify_min_t: Int,
        verify_max_t: Int,
        mut captures_out: List[Float32],
    ) raises -> DeviceBuffer[DType.float32]:
        """The RESIDENT shared body of the two capturing
        forwards (Beat-It Wave 10): the host core's stages
        with the block living on device end to end - one
        embedding gather launch (gpu_embed_batch_device)
        instead of the per-token host loop, the plain
        embedding norm on device, one
        gpu_layer_step_verify_buf per layer instead of
        the host-chained step (52 upload/download pairs),
        the captures staged into a device buffer with row
        copies at each captured layer's input point and
        downloaded ONCE at the end, and the final hidden
        block returned still on device for the caller's
        finish. Every stage is the host core's own kernel
        over the same values, and Float32 copies are
        exact, so the returned block and captures are
        bit-identical to the host core's; the wave-10
        device proof holds the two routes to exactly
        that. Validation matches the host core's
        refusals, checked for the whole block before any
        device work."""
        var cfg = self.cpu.cfg.copy()
        if len(tokens) == 0:
            raise Error(
                "model_empty_block: forward_block_capturing_device got"
                " no tokens"
            )
        for ci in range(len(capture_layers)):
            if capture_layers[ci] < 0 or capture_layers[ci] >= cfg.layers:
                raise Error(
                    "model_capture_layer_out_of_range: layer "
                    + String(capture_layers[ci])
                    + " outside the stack of "
                    + String(cfg.layers)
                )
        _ = verify_check_t(len(tokens), verify_min_t, verify_max_t)
        var batch = len(tokens)
        var start = self.kv_next_position()
        for i in range(batch):
            if tokens[i] < 0 or tokens[i] >= cfg.vocab:
                raise Error(
                    "gpu_model_bad_token: token id "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(cfg.vocab)
                )
        var x = gpu_embed_batch_device(self.rt, self.weights, tokens)
        x = self._plain_rms_norm_batch_device(x, batch, cfg.rms_eps)
        var cap_len = len(capture_layers) * batch * cfg.hidden
        var cap_buf = create_zero_f32(
            self.rt, cap_len if cap_len > 0 else 1
        )
        for layer in range(cfg.layers):
            var ci = spec_capture_layer_index(capture_layers, layer)
            if ci >= 0:
                for i in range(batch):
                    self.rt.ctx.enqueue_function[kv_row_copy_kernel](
                        cap_buf,
                        x,
                        Int32(cfg.hidden),
                        Int32((ci * batch + i) * cfg.hidden),
                        Int32(i * cfg.hidden),
                        grid_dim=1,
                        block_dim=_CAPTURE_ROW_THREADS,
                    )
            if self.cache_dtype == "bf16":
                x = gpu_layer_step_verify_buf(
                    self.rt,
                    self.weights,
                    self.kv_bf16,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                    True,
                    self.verify_rope_scalar_pos,
                )
            elif self.cache_dtype == "f16":
                x = gpu_layer_step_verify_buf(
                    self.rt,
                    self.weights,
                    self.kv_f16,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                    True,
                    self.verify_rope_scalar_pos,
                )
            elif self.cache_dtype == "fp8":
                x = gpu_layer_step_verify_buf(
                    self.rt,
                    self.weights,
                    self.kv_fp8,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                    True,
                    self.verify_rope_scalar_pos,
                )
            else:
                x = gpu_layer_step_verify_buf(
                    self.rt,
                    self.weights,
                    self.kv,
                    self.cpu,
                    x^,
                    batch,
                    layer,
                    start,
                    self.attn_tile_positions,
                    self.attn_max_splits,
                    self.attn_split_span_positions,
                    verify_min_t,
                    verify_max_t,
                    True,
                    self.verify_rope_scalar_pos,
                )
        if cap_len > 0:
            captures_out = download_f32(self.rt, cap_buf, cap_len)
        _ = log_debug(
            "model.verify.device",
            "block resident tokens="
            + String(batch)
            + " base="
            + String(start)
            + " capture_layers="
            + String(len(capture_layers)),
        )
        return x^

    def forward_block_capturing_device(
        mut self,
        tokens: List[Int],
        capture_layers: List[Int],
        verify_min_t: Int,
        verify_max_t: Int,
    ) raises -> Tuple[List[Float32], List[Float32]]:
        """The speculative verify/prefill forward ON DEVICE
        (Wave GPU-SPEC): forward `tokens` as one block from
        the device cache's next position, returning (logits,
        captures) in GlimmerModel.forward_block_capturing's
        exact layouts (see spec/gpu_verify.mojo for the
        construction, including its route past a sliding
        layer's window wrap). The block width is gated by the
        verify class's T validator (spec_verify_t_out_of_
        range) before any device work; the embedding stage
        is prefill_batch's (per-token rows + the plain batch
        norm), the layer stack is the verify layer step, the
        finish is the verify logits chain. Capture rows are
        the layer INPUT rows, read off the host-side batch
        exactly where the batch path holds them, so the
        captures are the same values the CPU forward
        captures, up to device arithmetic.

        Beat-It Wave 10: with the resident route on
        (verify_resident), the core is the resident one
        and the finish is verify_logits_buf_device over
        its device block; the outputs are bit-identical
        to the host-chained route's."""
        if self.verify_resident:
            var captures = List[Float32]()
            var hidden = self._forward_block_capturing_device_core_resident(
                tokens, capture_layers, verify_min_t, verify_max_t, captures
            )
            var rlogits = verify_logits_buf_device(
                self.rt,
                self.weights,
                self.cpu,
                hidden^,
                len(tokens),
                verify_min_t,
                verify_max_t,
            )
            return (rlogits^, captures^)
        var core = self._forward_block_capturing_device_core(
            tokens, capture_layers, verify_min_t, verify_max_t
        )
        var logits = verify_logits_device(
            self.rt,
            self.weights,
            self.cpu,
            core[0],
            len(tokens),
            verify_min_t,
            verify_max_t,
        )
        return (logits^, core[1].copy())

    def forward_block_capturing_argmax_device(
        mut self,
        tokens: List[Int],
        capture_layers: List[Int],
        verify_min_t: Int,
        verify_max_t: Int,
    ) raises -> Tuple[List[Int], List[Float32]]:
        """Wave P2: the capturing forward with the greedy
        finish - (per-row target argmax, captures) instead
        of (full logits, captures). The device argmax
        equals spec_argmax_row exactly (see
        spec/gpu_argmax.mojo), so the greedy correction
        walk sees the same targets while the [T][vocab]
        logits block never leaves the device. The sampled
        walk keeps forward_block_capturing_device: it
        consumes the full distributions.

        Beat-It Wave 10: with the resident route on
        (verify_resident), the core is the resident one
        and the finish is verify_logits_argmax_buf_
        device over its device block; the argmaxes are
        the host-chained route's exactly."""
        if self.verify_resident:
            var captures = List[Float32]()
            var hidden = self._forward_block_capturing_device_core_resident(
                tokens, capture_layers, verify_min_t, verify_max_t, captures
            )
            var rargmaxes = verify_logits_argmax_buf_device(
                self.rt,
                self.weights,
                self.cpu,
                hidden^,
                len(tokens),
                verify_min_t,
                verify_max_t,
            )
            return (rargmaxes^, captures^)
        var core = self._forward_block_capturing_device_core(
            tokens, capture_layers, verify_min_t, verify_max_t
        )
        var argmaxes = verify_logits_argmax_device(
            self.rt,
            self.weights,
            self.cpu,
            core[0],
            len(tokens),
            verify_min_t,
            verify_max_t,
        )
        return (argmaxes^, core[1].copy())
