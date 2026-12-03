# gpu_layer_batch.mojo - the batched-prefill GPU layer
# assembly. Wave D Lane D1 built the multi-row twin of
# gpu_layer.mojo's gpu_layer_step over a flat batch of
# prompt rows (GEMM projections, host-chained ops, Wave B
# attention per position). Wave E Lane E1 rewires the
# batch step onto the Wave D resident shape:
#
#   gpu_layer_step_batch_cfg(rt, weights, kv, cpu_model,
#       x_flat, batch, layer, start_position, tiled_min_batch,
#       attn_tile, attn_max_splits, attn_split_span)
#
# x_flat is [batch][hidden] row-major; the return is the
# same shape. Batch element i is processed at absolute
# position start_position + i, exactly as gpu_layer_step
# would process it alone.
#
# RESIDENCY (Wave E): activations stay in device buffers
# across the whole layer, the way gpu_layer_step_resident
# chains the per-row path: the input batch uploads once,
# the residual stream, norm outputs, projection outputs,
# the attention output and the MLP intermediates are
# device buffers passed op to op, the KV appends are
# device-to-device scatters from the resident K/V batch
# buffers, the residual adds are device adds, and the
# output batch downloads once. The only host crossings
# are those two boundary crossings (plus the small RoPE
# positions buffer, exactly as the resident step builds
# it). The Wave D host-chained form is gone from this
# file; the per-row hostchain baseline in gpu_layer.mojo
# is the A/B surface that remains.
#
# ATTENTION (Wave E): the per-position Wave B attention
# launches are replaced by a batched twin of Lane D2's
# tiled split-KV pair (attention_batch_tiled_kernel +
# attention_batch_merge_kernel below): the same shared-
# memory K/V tile staging, one block per (batch element,
# Q head, split), the same online-softmax partials, and
# the merge kernel's exact logsumexp rescaling - no
# approximation. Causality is per batch element: element
# i's blocks partition [0, start_position + i + 1) stored
# rows, which is exactly the row set the per-position
# steps would have seen (the whole batch is appended
# before the layer's attention launch, as in Wave D, and
# each element reads only its causal prefix of the
# visible-order buffers). Split count is chosen once per
# layer from the LAST element's stored count via
# attn_split_count; earlier elements get proportionally
# smaller ranges from the same chooser arithmetic, with
# trailing empty splits merging as no-ops, exactly as
# the split CPU twin treats splits > stored. The KV
# buffers are read through DeviceKvCache.gather_visible,
# like the resident step. The pre-wrap guard is kept:
# a windowed batch whose last position would reach the
# window refuses gpu_kv_window_wrapped, and attention
# refuses by the same name if the visible rows do not
# start at position 0 (the prefix arithmetic above is
# stated for the no-wrap layout, as the Wave D batch
# step's per-position launch was).
#
# Shape/dtype discipline mirrors gpu_layer.mojo: every
# slot is cross-checked against the CPU model's slot
# before launch (gpu_layer_shape_mismatch), bad shapes
# refuse gpu_layer_bad_shape, and dtypes outside the
# GEMM family's set refuse gpu_layer_unsupported_dtype -
# that includes F16: Glimmer carries no F16 weight
# tensors (Wave A census) and the GEMM family builds
# only the shapes prefill dispatches (Q4_K, Q6_K, Q5_K,
# F32); an F16 projection slot in a batch refuses by
# name here while single rows keep the GEMV path.
#
# Beat-It Wave 1 (2026-12-01) adds a third WMMA route
# beside F2 and W1: with prefill_dequant_f16 set, each
# byte slot is dequantized ONCE per projection into an
# F16 scratch buffer (kernels/dequant_f16.mojo) and the
# wide-tile F16 WMMA kernel (kernels/gemm_f16_wmma.mojo)
# runs over it, replacing the F2/W1 kernels' in-kernel
# per-batch-tile dequant - the structure the 2026-12-01
# diagnosis convicted (prefill GEMMs at ~5.2 TFLOP/s
# effective; bench/mojo-engine-beat-it-prefill-2026-
# 12-01.md). The staged values are bit-identical to the
# WMMA paths' operands, so the route changes where the
# dequant runs, never what it produces. Coverage is the
# F2 coverage, refused by name as
# gpu_layer_prefill_dequant_f16_unsupported.
#
# Beat-It Wave 2 (2026-12-01) adds the big-tile variant
# of that route: with prefill_dequant_f16_big also set,
# the same F16 scratch feeds the 128x64-tile vec4-staged
# kernel in the same kernels/gemm_f16_wmma.mojo instead
# of the wave-1 32x32 kernel - the wave-2 diagnosis
# convicted the wave-1 kernel's staging path (bench/
# mojo-engine-beat-it-prefill2-2026-12-01.md). Coverage
# is the wave-1 coverage, refused by name as
# gpu_layer_prefill_dequant_f16_big_unsupported.
#
# Beat-It Wave 5 (2026-12-01) adds the GQA-grouped
# variant of the batched tiled attention beside the
# Wave E kernel: one block per (batch element, KV
# head, split) stages each K/V tile once and runs
# every Q head of the group against it, where the
# Wave E kernel's block per (element, Q head, split)
# re-reads the span once per head. The Wave 5
# diagnosis priced the per-head shape (attention
# 27 percent of the layer at 512 tokens, 46 percent
# at 1,022; bench/mojo-engine-beat-it-prefill5-2026-
# 12-01.md). The per-head float path is unchanged
# operation for operation, so the partials are
# bit-identical and the merge kernel is untouched;
# coverage is refused by name as
# gpu_layer_attention_gqa_unsupported.
#
# Beat-It Wave 6 (2026-12-01) adds the resident
# boundary form of the batch step,
# gpu_layer_step_batch_buf_cfg: the step's own body
# with a device buffer in and a device buffer out,
# where gpu_layer_step_batch_cfg uploads a host list
# at the layer's start and downloads one (with a
# synchronize) at its end. The wave-5 price table put
# those two crossings at 17.3 percent of the layer at
# 512 tokens, and the wave-6 diagnosis (bench/
# mojo-engine-beat-it-prefill6-2026-12-01.md) made
# them the largest single stage at 512. The cfg form
# is now the buf form's host wrapper, so the two can
# never drift apart.
#
# Diag seam: phase `gpu.layer`, as gpu_layer.mojo.

#
# SPLIT (modularity restructure step 4, 2026-12-02):
# this file was src/model/gpu_layer_batch.mojo; it is now the
# model/gpu_layer_batch/ package. The header above is the
# original module doc, kept verbatim. Each submodule
# owns one slice; this __init__ re-exports every name
# the single file exposed, so every standing import
# path (from model.gpu_layer_batch import ...) is unchanged.

from model.gpu_layer_batch.attn_gqa import (
    ATTN_GQA_MAX_GROUP,
    _launch_batch_tiled_gqa,
    attention_batch_gqa_partials_cpu,
    attention_batch_tiled_gqa_kernel,
    attention_gqa_lds_bytes,
    gpu_layer_check_attention_gqa,
    gqa_block_parts,
)
from model.gpu_layer_batch.attn_splitdot import (
    ATTN_SPLITDOT_FOLD,
    _launch_batch_tiled_gqa_splitdot,
    attention_batch_gqa_splitdot_causal_cpu,
    attention_batch_gqa_splitdot_partials_cpu,
    attention_batch_tiled_gqa_splitdot_kernel,
    attention_gqa_splitdot_lds_bytes,
    attn_splitdot_team,
    gpu_layer_check_attention_gqa_splitdot,
)
from model.gpu_layer_batch.attn_wave_e import (
    _launch_batch_tiled,
    attention_batch_merge_kernel,
    attention_batch_tiled_kernel,
)
from model.gpu_layer_batch.helpers import (
    attention_batch_causal_cpu,
    batch_attention_stored,
    batch_row_place,
    batch_row_slice,
    gpu_layer_check_prefill_dequant_f16,
    gpu_layer_check_prefill_dequant_f16_big,
    gpu_layer_check_prefill_dequant_f16_dbuf,
    gpu_layer_check_prefill_dequant_f16_fast,
    gpu_layer_check_prefill_wmma,
    gpu_layer_check_prefill_wmma_wide,
    gpu_layer_check_proj_batch,
    kv_scatter_rows_cpu,
)
from model.gpu_layer_batch.resident import (
    _attention_batch_tiled_buf,
    _attn_gate_buf_batch,
    _batch_ffn_width,
    _check_view_batch,
    _gemm_f32_buf_batch,
    _gemm_u8_buf_batch,
    _kv_append_batch_device,
    _kv_append_one_device,
    _kv_scatter_row_at_slot,
    _norm_buffer_batch,
    _proj_layer_buf_batch,
    _residual_add_buf_batch,
    _rms_norm_buf_batch,
    _rope_buf_batch,
    _swiglu_buf_batch,
)
from model.gpu_layer_batch.step import (
    gpu_layer_step_batch,
    gpu_layer_step_batch_buf_cfg,
    gpu_layer_step_batch_cfg,
)
from model.model import (
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
)
from gpu.device_kv import (
    kv_append_slots_consecutive,
    kv_batch_scatter_kernel,
    kv_batch_scatter_rows_kernel,
)
