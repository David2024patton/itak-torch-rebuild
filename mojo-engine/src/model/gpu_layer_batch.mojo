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

from std.math import sqrt, exp
from std.memory import stack_allocation

from max.gpu import thread_idx, block_idx, block_dim, barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceBuffer

from diag import log_debug
from gpu.context import GpuRuntime, upload_f32, download_f32, create_zero_f32
from gpu.weights import DeviceWeights, DeviceSlotU8, DeviceSlotF32
from gpu.device_kv import DeviceKvCache
from model.model import (
    GlimmerModel,
    POST_NORM_EPS,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    LAYER_SUFFIX_COUNT,
)
from model.gpu_layer import (
    gpu_layer_check_norm,
    rope_launch_shape,
    attn_gate_kernel,
    GATE_THREADS,
)
from kernels.gemm import (
    k1_gemm_kernel,
    k1_gemm_tiled_kernel,
    q6k_gemm_kernel,
    q6k_gemm_tiled_kernel,
    q5k_gemm_kernel,
    q5k_gemm_tiled_kernel,
    f32_gemm_kernel,
    f32_gemm_tiled_kernel,
    gemm_plain_grid,
    gemm_tiled_grid,
    gemm_k1_grid,
    gemm_k1_tiled_grid,
    BATCH_TILE,
)
from kernels.gemm_wmma import (
    q4k_gemm_wmma_kernel,
    q6k_gemm_wmma_kernel,
    q5k_gemm_wmma_kernel,
    wmma_grid,
    WMMA_THREADS,
)
from kernels.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_kernel,
    q6k_gemm_wmma_wide_kernel,
    q5k_gemm_wmma_wide_kernel,
    wmma_wide_grid,
    WMMA_WIDE_THREADS,
    WMMA_WIDE_MIN_BATCH,
)
from kernels.dequant_f16 import (
    q4k_dequant_f16_kernel,
    q6k_dequant_f16_kernel,
    q5k_dequant_f16_kernel,
    q4k_dequant_f16_fast_kernel,
    q6k_dequant_f16_fast_kernel,
    q5k_dequant_f16_fast_kernel,
    dequant_f16_grid,
    DEQUANT_F16_THREADS,
    DEQUANT_F16_FAST_THREADS,
)
from kernels.gemm_f16_wmma import (
    f16_gemm_wmma_wide_kernel,
    f16_gemm_wmma_big_kernel,
    f16_gemm_wmma_big_dbuf_kernel,
    wmma_big_grid,
    WMMA_BIG_THREADS,
)
from kernels.k1_gemv import THREADS as K1_THREADS, ROWS_PER_WG as K1_RPW
from kernels.q6k_gemv import THREADS as Q6_THREADS
from kernels.f32_gemv import THREADS as F_THREADS
from ops.rms_norm import rms_norm_kernel, RMS_THREADS
from ops.rope import rope_kernel
from ops.swiglu import swiglu_kernel
from ops.residual import residual_add_kernel
from attention.attention import (
    ATTN_THREADS,
    ATTN_MAX_HEAD_DIM,
    ATTN_NEG_INF,
    attention_merge_partials_cpu,
    attention_split_cpu,
    attn_split_count,
    attn_split_range,
    attn_validate_tile,
)
from config import (
    DEFAULT_ATTN_MAX_SPLITS,
    DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    DEFAULT_ATTN_TILE_POSITIONS,
)

comptime _KV_SCATTER_BLOCK = 256


# ---- pure shape helpers (VM-testable, no device) -------------


def gpu_layer_check_proj_batch(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int, x_len: Int
) raises:
    """Validate one batched projection launch against its
    slot shape and the GEMM family's launch rules, by name."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_bad_shape: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if x_len != batch * cols:
        raise Error(
            "gpu_layer_bad_shape: "
            + name
            + " expects a flat batch input of "
            + String(batch * cols)
            + " elements, got "
            + String(x_len)
        )
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F32
    ):
        raise Error(
            "gpu_layer_unsupported_dtype: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the prefill GEMM family covers Q4_K/Q6_K/Q5_K/F32"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_bad_shape: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element kernel step"
        )
    if type_id == DT_Q4_K and rows % K1_RPW != 0:
        raise Error(
            "gpu_layer_bad_shape: "
            + name
            + " rows "
            + String(rows)
            + " is not a multiple of the K1 workgroup tile "
            + String(K1_RPW)
        )


def gpu_layer_check_prefill_wmma(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Wave F2 WMMA
    prefill path's coverage, BY NAME: the WMMA kernels
    cover the quantized byte shapes (Q4_K / Q6_K / Q5_K)
    whose cols walk whole 256-element super-blocks (the
    in-kernel dequant's step, already the batch family's
    rule). Anything else refuses as
    gpu_layer_prefill_wmma_unsupported; the WMMA path
    never silently falls back to the scalar GEMM."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_prefill_wmma_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        raise Error(
            "gpu_layer_prefill_wmma_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the WMMA prefill path covers Q4_K/Q6_K/Q5_K only"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_prefill_wmma_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )


def gpu_layer_check_prefill_wmma_wide(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Wave W1
    wide-tile WMMA variant's coverage, BY NAME: the F2
    coverage (gpu_layer_check_prefill_wmma: Q4_K / Q6_K /
    Q5_K at super-block cols, positive shapes) plus the
    one wide-specific rule, a batch of at least
    WMMA_WIDE_MIN_BATCH (one full 32-row batch tile). A
    smaller batch under the wide flag refuses as
    gpu_layer_prefill_wmma_unsupported rather than
    silently running the F2 kernels: the operator asked
    for the wide variant, and the F2 path is one flag
    away (MOJO_ENGINE_PREFILL_WMMA without WIDE)."""
    gpu_layer_check_prefill_wmma(name, type_id, rows, cols, batch)
    if batch < WMMA_WIDE_MIN_BATCH:
        raise Error(
            "gpu_layer_prefill_wmma_unsupported: "
            + name
            + " batch "
            + String(batch)
            + " is below the wide WMMA tile's "
            + String(WMMA_WIDE_MIN_BATCH)
            + " batch rows; the wide variant serves full wide"
            + " tiles only (MOJO_ENGINE_PREFILL_WMMA without"
            + " MOJO_ENGINE_PREFILL_WMMA_WIDE covers small batches)"
        )


def gpu_layer_check_prefill_dequant_f16(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Beat-It
    Wave 1 dequantize-once F16 WMMA path's coverage,
    BY NAME: the same coverage as the F2 WMMA check
    (Q4_K / Q6_K / Q5_K at super-block cols, positive
    shapes) - the dequant kernels walk whole
    256-element super-blocks and the F16 GEMM consumes
    the buffer they fill. Anything else refuses as
    gpu_layer_prefill_dequant_f16_unsupported; the
    path never silently falls back to another GEMM.
    Unlike the wide variant there is no minimum-batch
    rule: the F16 kernel serves partial tiles, so any
    positive batch the batch route admits runs."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        raise Error(
            "gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )


def gpu_layer_check_prefill_dequant_f16_big(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Beat-It
    Wave 2 big-tile variant's coverage, BY NAME: the
    coverage is the wave-1 dequant path's exactly (the
    variant swaps only the GEMM kernel; the dequant
    pass and its super-block rule are shared, and the
    big kernel serves partial tiles like the wide F16
    kernel, so any positive batch the batch route
    admits runs). Anything else refuses as
    gpu_layer_prefill_dequant_f16_big_unsupported; the
    path never silently falls back to another GEMM."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        raise Error(
            "gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )


def gpu_layer_check_prefill_dequant_f16_fast(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Beat-It
    Wave 3 vectorized dequant pass's coverage, BY NAME:
    the coverage is the wave-1 dequant path's exactly
    (the variant swaps only the dequant kernels; the
    super-block rule, the F16 scratch, and both GEMM
    kernels of the route are shared, and partial tiles
    are served, so any positive batch the batch route
    admits runs). Anything else refuses as
    gpu_layer_prefill_dequant_f16_fast_unsupported;
    the path never silently falls back to another
    dequant pass."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        raise Error(
            "gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )


def gpu_layer_check_prefill_dequant_f16_dbuf(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int
) raises:
    """Validate one projection against the Beat-It
    Wave 4 double-buffered big-tile GEMM variant's
    coverage, BY NAME: the coverage is the wave-2 big
    kernel's exactly (the variant swaps only the
    staging schedule inside the kernel; the tile, the
    F16 scratch, the dequant passes that fill it, and
    the partial-tile rules are shared, so any positive
    batch the batch route admits runs). Anything else
    refuses as
    gpu_layer_prefill_dequant_f16_dbuf_unsupported;
    the path never silently falls back to another
    kernel."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        raise Error(
            "gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
    if cols % 256 != 0:
        raise Error(
            "gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )


def batch_row_slice(x: List[Float32], i: Int, width: Int) -> List[Float32]:
    """Batch element i's row of a flat [batch][width] list."""
    var out = List[Float32](capacity=width)
    out.resize(width, Float32(0.0))
    for j in range(width):
        out[j] = x[i * width + j]
    return out^


def batch_row_place(
    mut x: List[Float32], i: Int, width: Int, row: List[Float32]
):
    for j in range(width):
        x[i * width + j] = row[j]


def batch_attention_stored(start_position: Int, index: Int) raises -> Int:
    """The causal stored-row count for batch element
    `index`: it attends to every position appended up to
    and including its own, start_position + index + 1 in
    the no-wrap layout this module's attention reads."""
    if start_position < 0 or index < 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention stored count needs"
            " start_position >= 0 and index >= 0, got "
            + String(start_position)
            + "/"
            + String(index)
        )
    return start_position + index + 1


def attention_batch_causal_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> List[Float32]:
    """CPU twin of the batched tiled attention: per batch
    element, Lane D2's attention_split_cpu over that
    element's causal prefix of the PRE-ROTATED flat stores
    (keys/values hold every batch element's rows in
    visible order; element i reads the first
    batch_attention_stored rows). The VM-side proof
    surface for the causal prefix arithmetic; the GPU
    kernels below mirror the same per-element ranges."""
    var q_width = num_q_heads * head_dim
    var kv_width = num_kv_heads * head_dim
    if q_width <= 0 or kv_width <= 0 or len(q_rows) % q_width != 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        raise Error(
            "gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
    var out = List[Float32](capacity=len(q_rows))
    out.resize(len(q_rows), Float32(0.0))
    for i in range(batch):
        var stored = batch_attention_stored(first_stored - 1, i)
        var q_row = batch_row_slice(q_rows, i, q_width)
        var k_sub = List[Float32](capacity=stored * kv_width)
        k_sub.resize(stored * kv_width, Float32(0.0))
        var v_sub = List[Float32](capacity=stored * kv_width)
        v_sub.resize(stored * kv_width, Float32(0.0))
        for j in range(stored * kv_width):
            k_sub[j] = keys[j]
            v_sub[j] = values[j]
        var row = attention_split_cpu(
            q_row,
            k_sub,
            v_sub,
            stored,
            num_q_heads,
            num_kv_heads,
            head_dim,
            splits,
            tile,
        )
        batch_row_place(out, i, q_width, row)
    return out^


# ---- batched attention kernels (Wave E) ----------------------
#
# attention_batch_tiled_kernel is attention_tiled_kernel
# (attention/attention.mojo, Lane D2) with one added
# dimension: the block index decomposes as
# ((batch element) * q_heads + head) * splits + split, the
# Q row and the partial slot are offset by the batch
# element, and each element's split ranges partition its
# OWN causal stored count (first_stored + element). The
# tile staging, online softmax, and partial layout per
# element are D2's, statement for statement; the merge
# kernel is attention_merge_kernel with the same batch
# offset on its input partials and output row.


def attention_batch_tiled_kernel[
    TILE: Int
](
    q: Pointer[Float32, MutAnyOrigin],
    keys: Pointer[Float32, MutAnyOrigin],
    values: Pointer[Float32, MutAnyOrigin],
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    first_stored: Int32,
    num_kv_heads: Int32,
    num_q_heads: Int32,
    head_dim: Int32,
    group: Int32,
    scale: Float32,
    splits: Int32,
):
    var n_splits = Int(splits)
    var qh = Int(num_q_heads)
    var idx = Int(block_idx.x)
    var split = idx % n_splits
    var head = (idx // n_splits) % qh
    var b = idx // (n_splits * qh)
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var kv_head = head // Int(group)
    var row = Int(num_kv_heads) * hd
    var nstored = Int(first_stored) + b
    var base_chunk = nstored // n_splits
    var rem = nstored % n_splits
    var start: Int
    var length: Int
    if split < rem:
        start = split * (base_chunk + 1)
        length = base_chunk + 1
    else:
        start = rem * (base_chunk + 1) + (split - rem) * base_chunk
        length = base_chunk
    var end = start + length
    var tile_buf = stack_allocation[
        TILE * ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var scores = stack_allocation[
        TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var q_sh = stack_allocation[
        ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var red = stack_allocation[
        ATTN_THREADS, Float32, address_space=AddressSpace.SHARED
    ]()
    if tid < hd:
        q_sh[unsafe_offset=tid] = q[unsafe_offset=b * qh * hd + head * hd + tid]
    barrier()
    var d = tid
    var acc = Float32(0.0)
    var run_max = ATTN_NEG_INF
    var run_sum = Float32(0.0)
    var tile_start = start
    while tile_start < end:
        var tcount = TILE
        if end - tile_start < tcount:
            tcount = end - tile_start
        var e = tid
        while e < tcount * hd:
            var t = e // hd
            var dd = e % hd
            tile_buf[unsafe_offset=e] = keys[
                unsafe_offset=(tile_start + t) * row + kv_head * hd + dd
            ]
            e += ATTN_THREADS
        barrier()
        if tid < tcount:
            var s = Float32(0.0)
            for dd2 in range(hd):
                s += (
                    q_sh[unsafe_offset=dd2]
                    * tile_buf[unsafe_offset=tid * hd + dd2]
                )
            scores[unsafe_offset=tid] = s * scale
        barrier()
        if tid == 0:
            var m = run_max
            for t2 in range(tcount):
                if scores[unsafe_offset=t2] > m:
                    m = scores[unsafe_offset=t2]
            red[unsafe_offset=0] = m
        barrier()
        var new_max = red[unsafe_offset=0]
        var alpha = Float32(0.0)
        if run_sum != Float32(0.0):
            alpha = exp(run_max - new_max)
        if tid < tcount:
            scores[unsafe_offset=tid] = exp(scores[unsafe_offset=tid] - new_max)
        barrier()
        e = tid
        while e < tcount * hd:
            var t3 = e // hd
            var dd3 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t3) * row + kv_head * hd + dd3
            ]
            e += ATTN_THREADS
        barrier()
        if tid == 0:
            var psum = Float32(0.0)
            for t4 in range(tcount):
                psum += scores[unsafe_offset=t4]
            red[unsafe_offset=1] = psum
        if d < hd:
            var a = acc * alpha
            for t5 in range(tcount):
                a += (
                    scores[unsafe_offset=t5]
                    * tile_buf[unsafe_offset=t5 * hd + d]
                )
            acc = a
        barrier()
        run_sum = run_sum * alpha + red[unsafe_offset=1]
        run_max = new_max
        tile_start += TILE
    var p_base = ((b * n_splits + split) * qh + head) * hd
    if d < hd:
        p_out[unsafe_offset=p_base + d] = acc
    if tid == 0:
        p_max[unsafe_offset=(b * n_splits + split) * qh + head] = run_max
        p_sum[unsafe_offset=(b * n_splits + split) * qh + head] = run_sum


def attention_batch_merge_kernel(
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    num_q_heads: Int32,
    head_dim: Int32,
    splits: Int32,
):
    """Batched split-KV merge: one block per (batch
    element, Q head); splits combined in order with the
    exact logsumexp rescaling of attention_merge_kernel,
    including the empty-partial skip and the first-non-
    empty adoption."""
    var qh = Int(num_q_heads)
    var idx = Int(block_idx.x)
    var head = idx % qh
    var b = idx // qh
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var d = tid
    var acc = Float32(0.0)
    var run_max = ATTN_NEG_INF
    var run_sum = Float32(0.0)
    for s in range(Int(splits)):
        var slot = (b * Int(splits) + s) * qh + head
        var ps = p_sum[unsafe_offset=slot]
        if ps != Float32(0.0):
            var pm = p_max[unsafe_offset=slot]
            var base = slot * hd
            if run_sum == Float32(0.0):
                run_max = pm
                run_sum = ps
                if d < hd:
                    acc = p_out[unsafe_offset=base + d]
            else:
                var new_max = run_max if run_max > pm else pm
                var a1 = exp(run_max - new_max)
                var a2 = exp(pm - new_max)
                if d < hd:
                    acc = acc * a1 + p_out[unsafe_offset=base + d] * a2
                run_sum = run_sum * a1 + ps * a2
                run_max = new_max
    if d < hd:
        y[unsafe_offset=b * qh * hd + head * hd + d] = acc / run_sum


# ---- Beat-It Wave 5: GQA-grouped batched attention --------
#
# attention_batch_tiled_gqa_kernel is the Wave E tiled
# kernel reorganized around the GQA group: one block owns
# (batch element, KV head, split) instead of (batch
# element, Q head, split), stages each K/V tile ONCE, and
# runs every Q head of the group against the staged tile.
# The Wave 5 diagnosis (bench/mojo-engine-beat-it-
# prefill5-2026-12-01.md) priced the per-head shape: the
# attention stage is 9.14 ms of the 33.44 ms layer at 512
# tokens (27 percent) and 39.23 of 85.78 ms at 1,022 (46
# percent), because each element's causal K/V span is
# re-read from device memory once per Q head - group
# times redundantly. The grouped block reads it once per
# KV head.
#
# The per-head float path is the Wave E kernel's,
# operation for operation: same tile order, same
# ascending-dim score dots, same tile-max fold, same
# rescale points, same ascending-t partial sums, so each
# head's partial (acc, max, sum) is bit-identical to the
# per-head kernel's, and the merge kernel and the
# partial layout are untouched. Only the block's
# assignment of work changed: which block computes a
# head, and how many heads share a staged tile.

comptime ATTN_GQA_MAX_GROUP = 16


def gqa_block_parts(
    idx: Int, splits: Int, kv_heads: Int
) -> Tuple[Int, Int, Int]:
    """(batch element, KV head, split) of one grouped
    attention block index: idx decomposes as
    ((b * kv_heads) + kv_head) * splits + split, the
    launch geometry of attention_batch_tiled_gqa_kernel.
    Pure; the kernel recomputes the same arithmetic
    inline and the tests walk the full grid through
    this one definition."""
    var split = idx % splits
    var kv_head = (idx // splits) % kv_heads
    var b = idx // (splits * kv_heads)
    return (b, kv_head, split)


def attention_gqa_lds_bytes(tile: Int) -> Int:
    """Shared-memory bytes one grouped attention block
    allocates at the staged-head cap: the K/V tile
    (tile x ATTN_MAX_HEAD_DIM), the staged Q rows and
    the accumulators (ATTN_GQA_MAX_GROUP x
    ATTN_MAX_HEAD_DIM each), the per-tile scores
    (ATTN_GQA_MAX_GROUP x tile), and five per-head
    control arrays (ATTN_GQA_MAX_GROUP each). Pure
    accounting over the grouped kernel's
    stack_allocation sizes; the tests hold the largest
    compiled tile inside the device limit."""
    var floats = (
        tile * ATTN_MAX_HEAD_DIM
        + 2 * ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM
        + ATTN_GQA_MAX_GROUP * tile
        + 5 * ATTN_GQA_MAX_GROUP
    )
    return floats * 4


def gpu_layer_check_attention_gqa(
    q_heads: Int, kv_heads: Int, head_dim: Int
) raises:
    """The grouped attention kernel's coverage, refused
    by name: the Q heads must divide into KV heads, the
    group must fit the staged-head cap (the block stages
    every Q row of the group in shared memory), and the
    head dim must fit the shared tile width the whole
    attention family stages."""
    if kv_heads <= 0 or q_heads <= 0 or q_heads % kv_heads != 0:
        raise Error(
            "gpu_layer_attention_gqa_unsupported: q heads "
            + String(q_heads)
            + " do not divide into kv heads "
            + String(kv_heads)
        )
    var group = q_heads // kv_heads
    if group > ATTN_GQA_MAX_GROUP:
        raise Error(
            "gpu_layer_attention_gqa_unsupported: GQA group "
            + String(group)
            + " exceeds the grouped kernel's staged-head cap "
            + String(ATTN_GQA_MAX_GROUP)
        )
    if head_dim > ATTN_MAX_HEAD_DIM:
        raise Error(
            "gpu_layer_attention_gqa_unsupported: head_dim "
            + String(head_dim)
            + " exceeds the staged tile width "
            + String(ATTN_MAX_HEAD_DIM)
        )


def attention_batch_gqa_partials_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """CPU mirror of attention_batch_tiled_gqa_kernel:
    the grouped partials over the whole batch.

    Same contract as attention_batch_causal_cpu (flat
    pre-rotated stores; element i reads the first
    first_stored + i rows), but instead of the merged
    rows it returns the partial buffers in the device
    layout, [batch][splits][num_q_heads][head_dim] and
    [batch][splits][num_q_heads], computed in the
    grouped kernel's own loop order: element, KV head,
    split, head-in-group, tile. The per-(head, split)
    arithmetic is attention_split_partials_cpu's tile
    body statement for statement, so on the same
    fixtures the grouped partials equal the per-head
    partials exactly - the reorganization the device
    kernel claims, proven on host before any card run.
    """
    var q_width = num_q_heads * head_dim
    var kv_width = num_kv_heads * head_dim
    if q_width <= 0 or kv_width <= 0 or len(q_rows) % q_width != 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        raise Error(
            "gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
    attn_validate_tile(tile)
    var group = num_q_heads // num_kv_heads
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var p_out = List[Float32](
        capacity=batch * splits * num_q_heads * head_dim
    )
    p_out.resize(batch * splits * num_q_heads * head_dim, Float32(0.0))
    var p_max = List[Float32](capacity=batch * splits * num_q_heads)
    p_max.resize(batch * splits * num_q_heads, ATTN_NEG_INF)
    var p_sum = List[Float32](capacity=batch * splits * num_q_heads)
    p_sum.resize(batch * splits * num_q_heads, Float32(0.0))
    for b in range(batch):
        var stored = first_stored + b
        for kvh in range(num_kv_heads):
            for s in range(splits):
                var rng = attn_split_range(stored, splits, s)
                var start = rng[0]
                var end = start + rng[1]
                for h in range(group):
                    var head = kvh * group + h
                    var acc = List[Float32](capacity=head_dim)
                    acc.resize(head_dim, Float32(0.0))
                    var run_max = ATTN_NEG_INF
                    var run_sum = Float32(0.0)
                    var ts = start
                    while ts < end:
                        var tcount = tile
                        if end - ts < tcount:
                            tcount = end - ts
                        var scores = List[Float32](capacity=tcount)
                        scores.resize(tcount, Float32(0.0))
                        for t in range(tcount):
                            var k_off = (ts + t) * kv_width + kvh * head_dim
                            var dot = Float32(0.0)
                            for d in range(head_dim):
                                dot += (
                                    q_rows[
                                        b * q_width + head * head_dim + d
                                    ]
                                    * keys[k_off + d]
                                )
                            scores[t] = dot * scale
                        var new_max = run_max
                        for t in range(tcount):
                            if scores[t] > new_max:
                                new_max = scores[t]
                        var alpha = Float32(0.0)
                        if run_sum != Float32(0.0):
                            alpha = exp(run_max - new_max)
                        var probs = List[Float32](capacity=tcount)
                        probs.resize(tcount, Float32(0.0))
                        var psum = Float32(0.0)
                        for t in range(tcount):
                            probs[t] = exp(scores[t] - new_max)
                            psum += probs[t]
                        for d in range(head_dim):
                            var a = acc[d] * alpha
                            for t in range(tcount):
                                var v_off = (
                                    (ts + t) * kv_width + kvh * head_dim
                                )
                                a += probs[t] * values[v_off + d]
                            acc[d] = a
                        run_sum = run_sum * alpha + psum
                        run_max = new_max
                        ts += tile
                    var base = (
                        (b * splits + s) * num_q_heads + head
                    ) * head_dim
                    for d in range(head_dim):
                        p_out[base + d] = acc[d]
                    p_max[(b * splits + s) * num_q_heads + head] = run_max
                    p_sum[(b * splits + s) * num_q_heads + head] = run_sum
    return (p_out^, p_max^, p_sum^)


def attention_batch_tiled_gqa_kernel[
    TILE: Int
](
    q: Pointer[Float32, MutAnyOrigin],
    keys: Pointer[Float32, MutAnyOrigin],
    values: Pointer[Float32, MutAnyOrigin],
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    first_stored: Int32,
    num_kv_heads: Int32,
    num_q_heads: Int32,
    head_dim: Int32,
    group: Int32,
    scale: Float32,
    splits: Int32,
):
    """GQA-grouped batched tiled attention (Beat-It
    Wave 5): one block per (batch element, KV head,
    split); the block stages each K/V tile once and
    runs all `group` Q heads of the KV head against it.

    Buffers and partial layout are the Wave E kernel's
    exactly (the merge kernel consumes them unchanged).
    Per head, the float path is the Wave E kernel's:
    tiles ascend over the split's range, score dots
    ascend over the head dim, the tile max folds into
    the running max, one rescale by exp(old - new) (0
    on the first tile), probs exp(score - new max),
    the accumulator updates in ascending-t order, and
    the partial sum ascends over the tile. The grouped
    phases below compute those same values with the
    heads interleaved; no per-head operation order
    changes, so the partials are bit-identical to the
    per-head launch's. Host validates before launch
    (gpu_layer_check_attention_gqa): group <=
    ATTN_GQA_MAX_GROUP, head_dim <= ATTN_MAX_HEAD_DIM,
    TILE a compiled size."""
    var n_splits = Int(splits)
    var qh = Int(num_q_heads)
    var kvh = Int(num_kv_heads)
    var grp = Int(group)
    var idx = Int(block_idx.x)
    var parts = gqa_block_parts(idx, n_splits, kvh)
    var b = parts[0]
    var kv_head = parts[1]
    var split = parts[2]
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var row = kvh * hd
    var nstored = Int(first_stored) + b
    var base_chunk = nstored // n_splits
    var rem = nstored % n_splits
    var start: Int
    var length: Int
    if split < rem:
        start = split * (base_chunk + 1)
        length = base_chunk + 1
    else:
        start = rem * (base_chunk + 1) + (split - rem) * base_chunk
        length = base_chunk
    var end = start + length
    var tile_buf = stack_allocation[
        TILE * ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var scores = stack_allocation[
        ATTN_GQA_MAX_GROUP * TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var q_sh = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var acc = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var rmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var rsum = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var nmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var alpha_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var psum_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    # Stage every Q row of the group; zero the per-head
    # state (accumulators in shared, running max/sum in
    # their own arrays).
    var e = tid
    while e < grp * hd:
        var h = e // hd
        var d = e % hd
        q_sh[unsafe_offset=e] = q[
            unsafe_offset=b * qh * hd + (kv_head * grp + h) * hd + d
        ]
        acc[unsafe_offset=e] = Float32(0.0)
        e += ATTN_THREADS
    if tid < grp:
        rmax[unsafe_offset=tid] = ATTN_NEG_INF
        rsum[unsafe_offset=tid] = Float32(0.0)
    barrier()
    var tile_start = start
    while tile_start < end:
        var tcount = TILE
        if end - tile_start < tcount:
            tcount = end - tile_start
        e = tid
        while e < tcount * hd:
            var t = e // hd
            var dd = e % hd
            tile_buf[unsafe_offset=e] = keys[
                unsafe_offset=(tile_start + t) * row + kv_head * hd + dd
            ]
            e += ATTN_THREADS
        barrier()
        # Scores for every head of the group against the
        # staged K tile: one (head, position) task per
        # thread stride, each an ascending-dim dot - the
        # per-head kernel's own accumulation order.
        var task = tid
        while task < grp * tcount:
            var h2 = task // tcount
            var t2 = task % tcount
            var s = Float32(0.0)
            for dd2 in range(hd):
                s += (
                    q_sh[unsafe_offset=h2 * hd + dd2]
                    * tile_buf[unsafe_offset=t2 * hd + dd2]
                )
            scores[unsafe_offset=h2 * TILE + t2] = s * scale
            task += ATTN_THREADS
        barrier()
        # Per-head serial folds, one head per thread:
        # the tile max and the rescale, in the per-head
        # kernel's order (max folds run_max in, alpha is
        # exp(old - new) or 0 while the sum is still 0).
        if tid < grp:
            var m = rmax[unsafe_offset=tid]
            for t3 in range(tcount):
                var sc = scores[unsafe_offset=tid * TILE + t3]
                if sc > m:
                    m = sc
            nmax[unsafe_offset=tid] = m
            var al = Float32(0.0)
            if rsum[unsafe_offset=tid] != Float32(0.0):
                al = exp(rmax[unsafe_offset=tid] - m)
            alpha_a[unsafe_offset=tid] = al
        barrier()
        # Probs in place, then V replaces K in the tile
        # buffer (disjoint writes; one barrier covers
        # both before the accumulate phase reads either).
        task = tid
        while task < grp * tcount:
            var h3 = task // tcount
            var t4 = task % tcount
            scores[unsafe_offset=h3 * TILE + t4] = exp(
                scores[unsafe_offset=h3 * TILE + t4]
                - nmax[unsafe_offset=h3]
            )
            task += ATTN_THREADS
        e = tid
        while e < tcount * hd:
            var t5 = e // hd
            var dd5 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t5) * row + kv_head * hd + dd5
            ]
            e += ATTN_THREADS
        barrier()
        # Partial sums (one head per thread, ascending t)
        # and the accumulator updates (one (head, dim)
        # task per thread stride, ascending t) - the
        # per-head kernel's two phases, interleaved
        # across heads but never reordered within one.
        if tid < grp:
            var ps = Float32(0.0)
            for t6 in range(tcount):
                ps += scores[unsafe_offset=tid * TILE + t6]
            psum_a[unsafe_offset=tid] = ps
        task = tid
        while task < grp * hd:
            var h4 = task // hd
            var d4 = task % hd
            var a = acc[unsafe_offset=task] * alpha_a[unsafe_offset=h4]
            for t7 in range(tcount):
                a += (
                    scores[unsafe_offset=h4 * TILE + t7]
                    * tile_buf[unsafe_offset=t7 * hd + d4]
                )
            acc[unsafe_offset=task] = a
            task += ATTN_THREADS
        barrier()
        if tid < grp:
            rsum[unsafe_offset=tid] = (
                rsum[unsafe_offset=tid] * alpha_a[unsafe_offset=tid]
                + psum_a[unsafe_offset=tid]
            )
            rmax[unsafe_offset=tid] = nmax[unsafe_offset=tid]
        tile_start += TILE
    # Partials out, in the per-head kernel's layout and
    # slot arithmetic: the merge kernel cannot tell the
    # two launches apart.
    var wtask = tid
    while wtask < grp * hd:
        var h5 = wtask // hd
        var d5 = wtask % hd
        var head = kv_head * grp + h5
        var p_base = ((b * n_splits + split) * qh + head) * hd
        p_out[unsafe_offset=p_base + d5] = acc[unsafe_offset=wtask]
        wtask += ATTN_THREADS
    if tid < grp:
        var head2 = kv_head * grp + tid
        var slot = (b * n_splits + split) * qh + head2
        p_max[unsafe_offset=slot] = rmax[unsafe_offset=tid]
        p_sum[unsafe_offset=slot] = rsum[unsafe_offset=tid]


def _launch_batch_tiled_gqa(
    mut rt: GpuRuntime,
    tile: Int,
    q_buf: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    first_stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    batch: Int,
) raises:
    """One attention_batch_tiled_gqa_kernel launch at
    the compiled instantiation for `tile`
    (attn_validate_tile and gpu_layer_check_attention_
    gqa have already gated the geometry): grid = batch
    * kv_heads * splits blocks, block = ATTN_THREADS,
    the grouped twin of _launch_batch_tiled."""
    var grid = batch * kv_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[8]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 16:
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[16]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 32:
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[32]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    else:
        rt.ctx.enqueue_function[attention_batch_tiled_gqa_kernel[64]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )


# ---- split-dot grouped attention (Beat-It Wave 12) --------
#
# attention_batch_tiled_gqa_splitdot_kernel is the Wave 5
# grouped kernel with its three serial folds restructured
# into collective reductions, mirroring the shape of
# Modular's RDNA attention family (max/kernels/src/nn/
# attention/gpu/amd_rdna at the 2026-12-01 ingest commit
# 0308bd25): there the QK product consumes the head dim
# in strips of BK=32 through a wave-wide 16x16x16 WMMA,
# so no lane ever walks the dim axis alone; the row max
# and row sum are lane-group shuffle reductions finished
# through shared memory; split-K partitions the span
# across blocks with a separate reduce; and the output
# accumulator lives in registers across the span tiles,
# rescaled per tile by the online-softmax correction.
# This engine is Float32 end to end and RDNA has no F32
# WMMA, so the mirror is structural, in the grouped
# kernel's own scalar idiom:
#
# - Scores: a team of SD threads per (head, position)
#   score; thread j sums the dims d = j, j+SD, ... in
#   ascending order, and the SD partials combine in
#   ascending j through shared memory. The dot is a
#   collective reduction, never one thread's serial
#   walk over head_dim.
# - Tile max and tile partial sum: strided partial
#   folds (ATTN_SPLITDOT_FOLD lanes per head, lane l
#   covers positions t = l, l+FOLD, ...) combined in
#   ascending lane order through shared memory - the
#   lane-group-plus-SMEM shape, with block threads
#   standing in for lanes.
# - Everything else is the grouped kernel's, statement
#   for statement: tile staging, tile order, the split
#   ranges, the rescale points, the probs, the
#   ascending-t accumulator update (the register-
#   fragment accumulation of the mirror), the partial
#   layout, and the merge kernel.
#
# The regrouping is the point and the cost: the score
# and partial-sum additions combine in a different
# order than the grouped kernel's serial folds, so the
# partials are NOT bit-identical to its, and the
# standing whole-prefill fingerprint moves with them.
# The route's drift is priced by tests/
# test_attention_splitdot_cpu.mojo, tests/
# test_batch_invariance_splitdot.mojo and tests/
# server_proof_attention_splitdot.mojo; the variant
# is seeded in the dispatch table since the
# 2026-12-02 landing, under the batch-invariance
# gate's second named exception.

comptime ATTN_SPLITDOT_FOLD = 8


def attn_splitdot_team(tile: Int) -> Int:
    """Threads cooperating on one score in the split-dot
    kernel at a compiled tile: 4 at tiles up to 32, 2 at
    tile 64, sized so the score-partials scratch (group
    x tile x team floats at the staged-head cap) is the
    same 2,048 floats at every tile. Pure; the launcher
    instantiates exactly the (tile, team) pairs this
    returns, and the CPU mirror sums in the same team
    shape."""
    if tile <= 32:
        return 4
    return 2


def attention_gqa_splitdot_lds_bytes(tile: Int) -> Int:
    """Shared-memory bytes one split-dot grouped block
    allocates: the grouped kernel's own budget
    (attention_gqa_lds_bytes) plus the score-partials
    scratch (ATTN_GQA_MAX_GROUP x tile x team) and the
    fold scratch (ATTN_GQA_MAX_GROUP x
    ATTN_SPLITDOT_FOLD). Pure accounting over the
    kernel's stack_allocation sizes."""
    var floats = (
        tile * ATTN_MAX_HEAD_DIM
        + 2 * ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM
        + ATTN_GQA_MAX_GROUP * tile
        + 5 * ATTN_GQA_MAX_GROUP
        + ATTN_GQA_MAX_GROUP * tile * attn_splitdot_team(tile)
        + ATTN_GQA_MAX_GROUP * ATTN_SPLITDOT_FOLD
    )
    return floats * 4


def gpu_layer_check_attention_gqa_splitdot(tile: Int) raises:
    """The split-dot kernel's own coverage, refused by
    name: its shared-memory budget (the grouped
    kernel's plus the two reduction scratches) must fit
    the device's 64 KiB per-block shared-memory limit
    at the staged-head cap. The geometry coverage is
    the grouped kernel's own
    (gpu_layer_check_attention_gqa)."""
    attn_validate_tile(tile)
    if attention_gqa_splitdot_lds_bytes(tile) > 65536:
        raise Error(
            "gpu_layer_attention_gqa_splitdot_unsupported: tile "
            + String(tile)
            + " needs "
            + String(attention_gqa_splitdot_lds_bytes(tile))
            + " shared bytes, over the 65536 device limit"
        )


def attention_batch_gqa_splitdot_partials_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """CPU mirror of attention_batch_tiled_gqa_
    splitdot_kernel: the grouped partials over the
    whole batch, in the split-dot kernel's own loop
    order.

    Same contract and layout as
    attention_batch_gqa_partials_cpu; the arithmetic
    differs exactly where the device kernel's does:
    each score is the ascending-lane combine of the
    team's strided dim partials (team =
    attn_splitdot_team(tile)), the tile max folds
    ATTN_SPLITDOT_FOLD strided lane partials (max is
    exact under any fold order, so this leg matches
    the grouped mirror's), and the tile partial sum
    is the ascending-lane combine of strided partial
    sums. The probs, the rescale points, and the
    ascending-t accumulator update are the grouped
    mirror's statement for statement. On the same
    fixtures the split-dot partials therefore differ
    from the grouped partials only by the regrouped
    additions - the drift the wave exists to price,
    computable on host before any card run.
    """
    var q_width = num_q_heads * head_dim
    var kv_width = num_kv_heads * head_dim
    if q_width <= 0 or kv_width <= 0 or len(q_rows) % q_width != 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        raise Error(
            "gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        raise Error(
            "gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
    attn_validate_tile(tile)
    var group = num_q_heads // num_kv_heads
    var team = attn_splitdot_team(tile)
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    var p_out = List[Float32](
        capacity=batch * splits * num_q_heads * head_dim
    )
    p_out.resize(batch * splits * num_q_heads * head_dim, Float32(0.0))
    var p_max = List[Float32](capacity=batch * splits * num_q_heads)
    p_max.resize(batch * splits * num_q_heads, ATTN_NEG_INF)
    var p_sum = List[Float32](capacity=batch * splits * num_q_heads)
    p_sum.resize(batch * splits * num_q_heads, Float32(0.0))
    for b in range(batch):
        var stored = first_stored + b
        for kvh in range(num_kv_heads):
            for s in range(splits):
                var rng = attn_split_range(stored, splits, s)
                var start = rng[0]
                var end = start + rng[1]
                for h in range(group):
                    var head = kvh * group + h
                    var acc = List[Float32](capacity=head_dim)
                    acc.resize(head_dim, Float32(0.0))
                    var run_max = ATTN_NEG_INF
                    var run_sum = Float32(0.0)
                    var ts = start
                    while ts < end:
                        var tcount = tile
                        if end - ts < tcount:
                            tcount = end - ts
                        var scores = List[Float32](capacity=tcount)
                        scores.resize(tcount, Float32(0.0))
                        for t in range(tcount):
                            var k_off = (ts + t) * kv_width + kvh * head_dim
                            var dot = Float32(0.0)
                            for j in range(team):
                                var part = Float32(0.0)
                                var d = j
                                while d < head_dim:
                                    part += (
                                        q_rows[
                                            b * q_width
                                            + head * head_dim
                                            + d
                                        ]
                                        * keys[k_off + d]
                                    )
                                    d += team
                                dot += part
                            scores[t] = dot * scale
                        var new_max = run_max
                        for lane in range(ATTN_SPLITDOT_FOLD):
                            var m = ATTN_NEG_INF
                            var t = lane
                            while t < tcount:
                                if scores[t] > m:
                                    m = scores[t]
                                t += ATTN_SPLITDOT_FOLD
                            if m > new_max:
                                new_max = m
                        var alpha = Float32(0.0)
                        if run_sum != Float32(0.0):
                            alpha = exp(run_max - new_max)
                        var probs = List[Float32](capacity=tcount)
                        probs.resize(tcount, Float32(0.0))
                        for t in range(tcount):
                            probs[t] = exp(scores[t] - new_max)
                        var psum = Float32(0.0)
                        for lane in range(ATTN_SPLITDOT_FOLD):
                            var part = Float32(0.0)
                            var t = lane
                            while t < tcount:
                                part += probs[t]
                                t += ATTN_SPLITDOT_FOLD
                            psum += part
                        for d in range(head_dim):
                            var a = acc[d] * alpha
                            for t in range(tcount):
                                var v_off = (
                                    (ts + t) * kv_width + kvh * head_dim
                                )
                                a += probs[t] * values[v_off + d]
                            acc[d] = a
                        run_sum = run_sum * alpha + psum
                        run_max = new_max
                        ts += tile
                    var base = (
                        (b * splits + s) * num_q_heads + head
                    ) * head_dim
                    for d in range(head_dim):
                        p_out[base + d] = acc[d]
                    p_max[(b * splits + s) * num_q_heads + head] = run_max
                    p_sum[(b * splits + s) * num_q_heads + head] = run_sum
    return (p_out^, p_max^, p_sum^)


def attention_batch_gqa_splitdot_causal_cpu(
    q_rows: List[Float32],
    keys: List[Float32],
    values: List[Float32],
    first_stored: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    splits: Int,
    tile: Int,
) raises -> List[Float32]:
    """The split-dot route's merged rows on host: the
    split-dot partials combined per element by the
    shared merge twin (attention_merge_partials_cpu),
    in the causal twin's contract (element i reads the
    first first_stored + i rows of the pre-rotated
    stores). The batch-invariance harness's attention
    for the wave-12 route."""
    var parts = attention_batch_gqa_splitdot_partials_cpu(
        q_rows,
        keys,
        values,
        first_stored,
        num_q_heads,
        num_kv_heads,
        head_dim,
        splits,
        tile,
    )
    var q_width = num_q_heads * head_dim
    var batch = len(q_rows) // q_width
    var out = List[Float32](capacity=len(q_rows))
    out.resize(len(q_rows), Float32(0.0))
    for b in range(batch):
        var g_out = List[Float32](capacity=splits * q_width)
        g_out.resize(splits * q_width, Float32(0.0))
        var g_max = List[Float32](capacity=splits * num_q_heads)
        g_max.resize(splits * num_q_heads, Float32(0.0))
        var g_sum = List[Float32](capacity=splits * num_q_heads)
        g_sum.resize(splits * num_q_heads, Float32(0.0))
        for i in range(splits * q_width):
            g_out[i] = parts[0][b * splits * q_width + i]
        for i in range(splits * num_q_heads):
            g_max[i] = parts[1][b * splits * num_q_heads + i]
            g_sum[i] = parts[2][b * splits * num_q_heads + i]
        var merged = attention_merge_partials_cpu(
            g_out, g_max, g_sum, splits, num_q_heads, head_dim
        )
        for i in range(q_width):
            out[b * q_width + i] = merged[i]
    return out^


def attention_batch_tiled_gqa_splitdot_kernel[
    TILE: Int, SD: Int
](
    q: Pointer[Float32, MutAnyOrigin],
    keys: Pointer[Float32, MutAnyOrigin],
    values: Pointer[Float32, MutAnyOrigin],
    p_out: Pointer[Float32, MutAnyOrigin],
    p_max: Pointer[Float32, MutAnyOrigin],
    p_sum: Pointer[Float32, MutAnyOrigin],
    first_stored: Int32,
    num_kv_heads: Int32,
    num_q_heads: Int32,
    head_dim: Int32,
    group: Int32,
    scale: Float32,
    splits: Int32,
):
    """Split-dot GQA-grouped batched tiled attention
    (Beat-It Wave 12): the Wave 5 grouped kernel's
    block assignment, staging, tile order, rescale
    points, partial layout, and ascending-t
    accumulator update, with its three serial folds
    restructured into collective reductions.

    The score for (head, position) is computed by a
    team of SD threads: thread j sums the dims
    d = j, j+SD, ... ascending into a shared partial,
    and one thread combines the SD partials in
    ascending j. The tile max and the tile partial
    sum fold ATTN_SPLITDOT_FOLD strided lane partials
    per head through shared memory, combined in
    ascending lane order. Both regroup the grouped
    kernel's serial additions - deliberately: the
    partials are not bit-identical to the grouped
    kernel's, and the route exists to price that
    difference. Host validates before launch
    (gpu_layer_check_attention_gqa and
    gpu_layer_check_attention_gqa_splitdot): group
    <= ATTN_GQA_MAX_GROUP, head_dim <=
    ATTN_MAX_HEAD_DIM, TILE a compiled size, SD the
    tile's attn_splitdot_team."""
    var n_splits = Int(splits)
    var qh = Int(num_q_heads)
    var kvh = Int(num_kv_heads)
    var grp = Int(group)
    var idx = Int(block_idx.x)
    var parts = gqa_block_parts(idx, n_splits, kvh)
    var b = parts[0]
    var kv_head = parts[1]
    var split = parts[2]
    var tid = Int(thread_idx.x)
    var hd = Int(head_dim)
    var row = kvh * hd
    var nstored = Int(first_stored) + b
    var base_chunk = nstored // n_splits
    var rem = nstored % n_splits
    var start: Int
    var length: Int
    if split < rem:
        start = split * (base_chunk + 1)
        length = base_chunk + 1
    else:
        start = rem * (base_chunk + 1) + (split - rem) * base_chunk
        length = base_chunk
    var end = start + length
    var tile_buf = stack_allocation[
        TILE * ATTN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED
    ]()
    var scores = stack_allocation[
        ATTN_GQA_MAX_GROUP * TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var q_sh = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var acc = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_MAX_HEAD_DIM,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var rmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var rsum = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var nmax = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var alpha_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var psum_a = stack_allocation[
        ATTN_GQA_MAX_GROUP, Float32, address_space=AddressSpace.SHARED
    ]()
    var dot_part = stack_allocation[
        ATTN_GQA_MAX_GROUP * TILE * SD,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    var fold_part = stack_allocation[
        ATTN_GQA_MAX_GROUP * ATTN_SPLITDOT_FOLD,
        Float32,
        address_space=AddressSpace.SHARED,
    ]()
    # Stage every Q row of the group; zero the per-head
    # state (the grouped kernel's preamble, unchanged).
    var e = tid
    while e < grp * hd:
        var h = e // hd
        var d = e % hd
        q_sh[unsafe_offset=e] = q[
            unsafe_offset=b * qh * hd + (kv_head * grp + h) * hd + d
        ]
        acc[unsafe_offset=e] = Float32(0.0)
        e += ATTN_THREADS
    if tid < grp:
        rmax[unsafe_offset=tid] = ATTN_NEG_INF
        rsum[unsafe_offset=tid] = Float32(0.0)
    barrier()
    var tile_start = start
    while tile_start < end:
        var tcount = TILE
        if end - tile_start < tcount:
            tcount = end - tile_start
        e = tid
        while e < tcount * hd:
            var t = e // hd
            var dd = e % hd
            tile_buf[unsafe_offset=e] = keys[
                unsafe_offset=(tile_start + t) * row + kv_head * hd + dd
            ]
            e += ATTN_THREADS
        barrier()
        # Score partials: one (score, team lane) task
        # per thread stride; lane j sums the dims
        # j, j+SD, ... ascending.
        var slot = tid
        while slot < grp * tcount * SD:
            var sidx = slot // SD
            var j = slot % SD
            var h2 = sidx // tcount
            var t2 = sidx % tcount
            var part = Float32(0.0)
            var dd2 = j
            while dd2 < hd:
                part += (
                    q_sh[unsafe_offset=h2 * hd + dd2]
                    * tile_buf[unsafe_offset=t2 * hd + dd2]
                )
                dd2 += SD
            dot_part[unsafe_offset=(h2 * TILE + t2) * SD + j] = part
            slot += ATTN_THREADS
        barrier()
        # Combine the team partials in ascending lane
        # order into the scores array.
        var task = tid
        while task < grp * tcount:
            var h3 = task // tcount
            var t3 = task % tcount
            var s = Float32(0.0)
            for j2 in range(SD):
                s += dot_part[unsafe_offset=(h3 * TILE + t3) * SD + j2]
            scores[unsafe_offset=h3 * TILE + t3] = s * scale
            task += ATTN_THREADS
        barrier()
        # Tile max, fold stage 1: strided partial
        # maxes, ATTN_SPLITDOT_FOLD lanes per head.
        slot = tid
        while slot < grp * ATTN_SPLITDOT_FOLD:
            var h4 = slot // ATTN_SPLITDOT_FOLD
            var lane = slot % ATTN_SPLITDOT_FOLD
            var m = ATTN_NEG_INF
            var t4 = lane
            while t4 < tcount:
                var sc = scores[unsafe_offset=h4 * TILE + t4]
                if sc > m:
                    m = sc
                t4 += ATTN_SPLITDOT_FOLD
            fold_part[unsafe_offset=slot] = m
            slot += ATTN_THREADS
        barrier()
        # Fold stage 2: one head per thread folds its
        # lanes into the running max and the rescale
        # (the grouped kernel's fold, over the lane
        # partials instead of the raw tile).
        if tid < grp:
            var m2 = rmax[unsafe_offset=tid]
            for lane2 in range(ATTN_SPLITDOT_FOLD):
                var fm = fold_part[
                    unsafe_offset=tid * ATTN_SPLITDOT_FOLD + lane2
                ]
                if fm > m2:
                    m2 = fm
            nmax[unsafe_offset=tid] = m2
            var al = Float32(0.0)
            if rsum[unsafe_offset=tid] != Float32(0.0):
                al = exp(rmax[unsafe_offset=tid] - m2)
            alpha_a[unsafe_offset=tid] = al
        barrier()
        # Probs in place, then V replaces K in the tile
        # buffer (the grouped kernel's phase, unchanged).
        task = tid
        while task < grp * tcount:
            var h5 = task // tcount
            var t5 = task % tcount
            scores[unsafe_offset=h5 * TILE + t5] = exp(
                scores[unsafe_offset=h5 * TILE + t5]
                - nmax[unsafe_offset=h5]
            )
            task += ATTN_THREADS
        e = tid
        while e < tcount * hd:
            var t6 = e // hd
            var dd6 = e % hd
            tile_buf[unsafe_offset=e] = values[
                unsafe_offset=(tile_start + t6) * row + kv_head * hd + dd6
            ]
            e += ATTN_THREADS
        barrier()
        # Partial-sum fold stage 1: strided partial
        # sums, ATTN_SPLITDOT_FOLD lanes per head.
        slot = tid
        while slot < grp * ATTN_SPLITDOT_FOLD:
            var h6 = slot // ATTN_SPLITDOT_FOLD
            var lane3 = slot % ATTN_SPLITDOT_FOLD
            var ps = Float32(0.0)
            var t7 = lane3
            while t7 < tcount:
                ps += scores[unsafe_offset=h6 * TILE + t7]
                t7 += ATTN_SPLITDOT_FOLD
            fold_part[unsafe_offset=slot] = ps
            slot += ATTN_THREADS
        barrier()
        # Fold stage 2 (one head per thread) and the
        # accumulator updates (one (head, dim) task per
        # thread stride, ascending t - the grouped
        # kernel's own order).
        if tid < grp:
            var ps2 = Float32(0.0)
            for lane4 in range(ATTN_SPLITDOT_FOLD):
                ps2 += fold_part[
                    unsafe_offset=tid * ATTN_SPLITDOT_FOLD + lane4
                ]
            psum_a[unsafe_offset=tid] = ps2
        task = tid
        while task < grp * hd:
            var h7 = task // hd
            var d7 = task % hd
            var a = acc[unsafe_offset=task] * alpha_a[unsafe_offset=h7]
            for t8 in range(tcount):
                a += (
                    scores[unsafe_offset=h7 * TILE + t8]
                    * tile_buf[unsafe_offset=t8 * hd + d7]
                )
            acc[unsafe_offset=task] = a
            task += ATTN_THREADS
        barrier()
        if tid < grp:
            rsum[unsafe_offset=tid] = (
                rsum[unsafe_offset=tid] * alpha_a[unsafe_offset=tid]
                + psum_a[unsafe_offset=tid]
            )
            rmax[unsafe_offset=tid] = nmax[unsafe_offset=tid]
        tile_start += TILE
    # Partials out, in the grouped kernel's layout and
    # slot arithmetic: the merge kernel cannot tell the
    # two launches apart.
    var wtask = tid
    while wtask < grp * hd:
        var h8 = wtask // hd
        var d8 = wtask % hd
        var head = kv_head * grp + h8
        var p_base = ((b * n_splits + split) * qh + head) * hd
        p_out[unsafe_offset=p_base + d8] = acc[unsafe_offset=wtask]
        wtask += ATTN_THREADS
    if tid < grp:
        var head2 = kv_head * grp + tid
        var slot2 = (b * n_splits + split) * qh + head2
        p_max[unsafe_offset=slot2] = rmax[unsafe_offset=tid]
        p_sum[unsafe_offset=slot2] = rsum[unsafe_offset=tid]


def _launch_batch_tiled_gqa_splitdot(
    mut rt: GpuRuntime,
    tile: Int,
    q_buf: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    first_stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    batch: Int,
) raises:
    """One attention_batch_tiled_gqa_splitdot_kernel
    launch at the compiled (tile, team) instantiation
    for `tile` (attn_validate_tile,
    gpu_layer_check_attention_gqa and
    gpu_layer_check_attention_gqa_splitdot have already
    gated the geometry): grid = batch * kv_heads *
    splits blocks, block = ATTN_THREADS, the split-dot
    twin of _launch_batch_tiled_gqa."""
    var grid = batch * kv_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[8, 4]
        ](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 16:
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[16, 4]
        ](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 32:
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[32, 4]
        ](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    else:
        rt.ctx.enqueue_function[
            attention_batch_tiled_gqa_splitdot_kernel[64, 2]
        ](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )


def kv_batch_scatter_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row between a resident batch buffer and its
    slot in a resident KV buffer, both at explicit
    offsets: the batched twin of device_kv's
    kv_scatter_kernel (which carries no source offset,
    because the per-row path's K/V buffers hold exactly
    one row). Threads stride the row, same shape."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_SCATTER_BLOCK


def kv_batch_scatter_rows_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    base_slot: Int32,
):
    """Every row of a resident batch buffer into
    consecutive slots of a resident KV buffer in ONE
    launch (Beat-It Wave 7): block b carries row b to
    slot base_slot + b, its threads striding the row
    exactly as kv_batch_scatter_kernel strides one row.
    Pure copies: each destination element is written
    once, from exactly one source element, so the
    result is bit-identical to the per-row launches it
    replaces whenever the batch's slots are the
    consecutive run base_slot .. base_slot + grid - 1.
    The host plan (kv_append_slots_consecutive over
    the cache's own _append_slot results) guarantees
    that shape before this launch is ever chosen; a
    plan of any other shape takes the per-row launches
    instead."""
    var b = Int(block_idx.x)
    var row = Int(row_len)
    var dst_offset = (Int(base_slot) + b) * row
    var src_offset = b * row
    var i = Int(thread_idx.x)
    while i < row:
        dst[unsafe_offset=dst_offset + i] = src[
            unsafe_offset=src_offset + i
        ]
        i += _KV_SCATTER_BLOCK


def kv_append_slots_consecutive(slots: List[Int]) -> Bool:
    """True when a planned batch's storage slots form
    one consecutive ascending run (slots[i] ==
    slots[0] + i for every i): the only shape the
    one-launch rows scatter may carry. Pure; the
    batched append checks its authoritative
    _append_slot plan against this before choosing
    the launch shape. An empty plan is not a run."""
    if len(slots) == 0:
        return False
    for i in range(len(slots)):
        if slots[i] != slots[0] + i:
            return False
    return True


def kv_scatter_rows_cpu(
    mut dst: List[Float32],
    src: List[Float32],
    row_len: Int,
    base_slot: Int,
    rows: Int,
):
    """Host mirror of kv_batch_scatter_rows_kernel:
    row b lands at slot base_slot + b, element for
    element, nothing else in dst touched. The tests
    hold it exactly equal to the per-row scatter's
    semantics over the same plan."""
    for b in range(rows):
        for j in range(row_len):
            dst[(base_slot + b) * row_len + j] = src[b * row_len + j]


# ---- device-resident launch helpers --------------------------
#
# The Wave D batch step's launches, chained on DeviceBuffers:
# no upload, no download, no per-op sync (the context's single
# queue orders the launches; the one sync happens in
# download_f32 at the layer boundary). Launch geometry mirrors
# the Wave D host helpers of this file site for site (GEMM
# grids/block dims, rms_norm grid = row count, gate/SwiGLU
# grids from GATE_THREADS) - the kernels did not change.


def _rms_norm_buf_batch(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    w_buf: DeviceBuffer[DType.float32],
    row_len: Int,
    eps: Float32,
) raises -> DeviceBuffer[DType.float32]:
    gpu_layer_check_norm(n, row_len, row_len)
    var rows = n // row_len
    var y_dev = create_zero_f32(rt, n)
    rt.ctx.enqueue_function[rms_norm_kernel](
        x_buf,
        w_buf,
        y_dev,
        Int32(row_len),
        eps,
        grid_dim=rows,
        block_dim=RMS_THREADS,
    )
    return y_dev^


def _gemm_u8_buf_batch(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
    wmma: Bool = False,
    wmma_wide: Bool = False,
    dequant_f16: Bool = False,
    dequant_f16_big: Bool = False,
    dequant_f16_fast: Bool = False,
    dequant_f16_dbuf: Bool = False,
    dequant_f16_arena: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """One GEMM launch for a byte-stored slot over the whole
    resident batch; tiled structure at or above
    tiled_min_batch. Launch geometry as the Wave D
    _gemm_u8_batch site. With wmma=True (Wave F2, config
    MOJO_ENGINE_PREFILL_WMMA) the launch is the WMMA kernel
    for the slot's shape instead, validated by name first;
    with wmma_wide=True as well (Wave W1, config
    MOJO_ENGINE_PREFILL_WMMA_WIDE) it is the wide-tile
    WMMA kernel, validated by the wide validator (which
    includes the F2 checks plus the full-wide-tile batch
    rule). With dequant_f16=True (Beat-It Wave 1, config
    MOJO_ENGINE_PREFILL_DEQUANT_F16) the slot is first
    dequantized ONCE into an F16 scratch buffer (kernels/
    dequant_f16.mojo) and the wide-tile F16 WMMA kernel
    (kernels/gemm_f16_wmma.mojo) runs over it; the route
    supersedes the wmma flags for byte slots and is
    validated by gpu_layer_check_prefill_dequant_f16.
    With dequant_f16_big=True as well (Beat-It Wave 2,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG) the same
    dequantized scratch feeds the big-tile (128x64) F16
    WMMA kernel instead, validated by
    gpu_layer_check_prefill_dequant_f16_big.
    With dequant_f16_fast=True (Beat-It Wave 3, config
    MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST) the scratch
    itself is filled by the vectorized fast dequant
    kernels instead of the wave-1 per-element kernels
    (bit-identical operands), composing with either
    GEMM kernel of the route, validated by
    gpu_layer_check_prefill_dequant_f16_fast when the
    big check does not already cover the slot.
    With dequant_f16_dbuf=True as well (Beat-It Wave 4,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF) the
    same dequantized scratch feeds the double-buffered
    big-tile F16 WMMA kernel instead (two LDS buffer
    sets, the next K step's loads issued before the
    current step's WMMA block), validated by
    gpu_layer_check_prefill_dequant_f16_dbuf; it stands
    only with dequant_f16_big and is selected ahead of
    it here.
    The scratch buffer is per call: rows*cols F16,
    allocated on the context and released with the call.
    With dequant_f16_arena=True as well (Beat-It Wave 8,
    config MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA) the
    route's buffer provisioning changes and nothing
    else: the scratch is the runtime's one grow-only
    arena buffer (GpuRuntime.dequant_f16_scratch)
    instead of a per-call allocation, and the output
    buffer is created uninitialized instead of
    zero-filled. The output half is safe by the
    full-write audit of the three F16 WMMA kernels this
    route launches: their grids cover every (batch,
    output) tile and their epilogues store every
    in-range element, suppressing stores only outside
    the output's own extent, so no element of the
    output is ever read before the GEMM writes it (the
    ScratchPool full-write law, gpu/scratch.mojo, is
    the same contract on the decode side). The arena
    half is safe by queue order: the scratch is dead
    once its GEMM launch is enqueued, and the next
    call's dequant writes are enqueued after that GEMM
    on the context's single in-order queue. Operands,
    kernels, and launch order are unchanged, so the
    route's product is bit-identical with the arena on
    or off. The arena stands only inside the dequant
    route; outside it the flag has no effect.
    All defaults False are launch-for-launch the pre-F2
    tree.
    """
    gpu_layer_check_proj_batch(
        view.name, view.type_id, view.rows, view.cols, batch, batch * view.cols
    )
    var y_dev: DeviceBuffer[DType.float32]
    if dequant_f16 and dequant_f16_arena:
        y_dev = rt.ctx.enqueue_create_buffer[DType.float32](
            batch * view.rows
        )
    else:
        y_dev = create_zero_f32(rt, batch * view.rows)
    if dequant_f16:
        if dequant_f16_dbuf:
            gpu_layer_check_prefill_dequant_f16_dbuf(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        elif dequant_f16_big:
            gpu_layer_check_prefill_dequant_f16_big(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        elif dequant_f16_fast:
            gpu_layer_check_prefill_dequant_f16_fast(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        else:
            gpu_layer_check_prefill_dequant_f16(
                view.name, view.type_id, view.rows, view.cols, batch
            )
        var scratch: DeviceBuffer[DType.float16]
        if dequant_f16_arena:
            scratch = rt.dequant_f16_scratch(view.rows * view.cols)
        else:
            scratch = rt.ctx.enqueue_create_buffer[DType.float16](
                view.rows * view.cols
            )
        var dq_grid = dequant_f16_grid(view.rows, view.cols)
        if dequant_f16_fast:
            if view.type_id == DT_Q4_K:
                rt.ctx.enqueue_function[q4k_dequant_f16_fast_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_FAST_THREADS,
                )
            elif view.type_id == DT_Q6_K:
                rt.ctx.enqueue_function[q6k_dequant_f16_fast_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_FAST_THREADS,
                )
            else:
                rt.ctx.enqueue_function[q5k_dequant_f16_fast_kernel](
                    view.buffer,
                    scratch,
                    Int32(view.cols),
                    grid_dim=dq_grid,
                    block_dim=DEQUANT_F16_FAST_THREADS,
                )
        elif view.type_id == DT_Q4_K:
            rt.ctx.enqueue_function[q4k_dequant_f16_kernel](
                view.buffer,
                scratch,
                Int32(view.cols),
                grid_dim=dq_grid,
                block_dim=DEQUANT_F16_THREADS,
            )
        elif view.type_id == DT_Q6_K:
            rt.ctx.enqueue_function[q6k_dequant_f16_kernel](
                view.buffer,
                scratch,
                Int32(view.cols),
                grid_dim=dq_grid,
                block_dim=DEQUANT_F16_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_dequant_f16_kernel](
                view.buffer,
                scratch,
                Int32(view.cols),
                grid_dim=dq_grid,
                block_dim=DEQUANT_F16_THREADS,
            )
        if dequant_f16_dbuf:
            rt.ctx.enqueue_function[f16_gemm_wmma_big_dbuf_kernel](
                scratch,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_big_grid(view.rows, batch),
                block_dim=WMMA_BIG_THREADS,
            )
            _ = log_debug(
                "gpu.layer",
                "gemm resident dequant f16 wmma big dbuf "
                + view.name
                + " batch="
                + String(batch)
                + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
            )
            return y_dev^
        if dequant_f16_big:
            rt.ctx.enqueue_function[f16_gemm_wmma_big_kernel](
                scratch,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_big_grid(view.rows, batch),
                block_dim=WMMA_BIG_THREADS,
            )
            _ = log_debug(
                "gpu.layer",
                "gemm resident dequant f16 wmma big "
                + view.name
                + " batch="
                + String(batch)
                + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
            )
            return y_dev^
        rt.ctx.enqueue_function[f16_gemm_wmma_wide_kernel](
            scratch,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=wmma_wide_grid(view.rows, batch),
            block_dim=WMMA_WIDE_THREADS,
        )
        _ = log_debug(
            "gpu.layer",
            "gemm resident dequant f16 wmma "
            + view.name
            + " batch="
            + String(batch)
            + (" dqfast=1" if dequant_f16_fast else "")
                + (" arena=1" if dequant_f16_arena else ""),
        )
        return y_dev^
    if wmma and wmma_wide:
        gpu_layer_check_prefill_wmma_wide(
            view.name, view.type_id, view.rows, view.cols, batch
        )
        if view.type_id == DT_Q4_K:
            rt.ctx.enqueue_function[q4k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        elif view.type_id == DT_Q6_K:
            rt.ctx.enqueue_function[q6k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_gemm_wmma_wide_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_wide_grid(view.rows, batch),
                block_dim=WMMA_WIDE_THREADS,
            )
        _ = log_debug(
            "gpu.layer",
            "gemm resident wmma wide "
            + view.name
            + " batch="
            + String(batch),
        )
        return y_dev^
    if wmma:
        gpu_layer_check_prefill_wmma(
            view.name, view.type_id, view.rows, view.cols, batch
        )
        if view.type_id == DT_Q4_K:
            rt.ctx.enqueue_function[q4k_gemm_wmma_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_grid(view.rows, batch),
                block_dim=WMMA_THREADS,
            )
        elif view.type_id == DT_Q6_K:
            rt.ctx.enqueue_function[q6k_gemm_wmma_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_grid(view.rows, batch),
                block_dim=WMMA_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_gemm_wmma_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=wmma_grid(view.rows, batch),
                block_dim=WMMA_THREADS,
            )
        _ = log_debug(
            "gpu.layer",
            "gemm resident wmma "
            + view.name
            + " batch="
            + String(batch),
        )
        return y_dev^
    var tiled = batch >= tiled_min_batch
    if view.type_id == DT_Q4_K:
        if tiled:
            rt.ctx.enqueue_function[k1_gemm_tiled_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_k1_tiled_grid(view.rows, batch),
                block_dim=K1_THREADS,
            )
        else:
            rt.ctx.enqueue_function[k1_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_k1_grid(view.rows, batch),
                block_dim=K1_THREADS,
            )
    elif view.type_id == DT_Q6_K:
        if tiled:
            rt.ctx.enqueue_function[q6k_gemm_tiled_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_tiled_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q6k_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_plain_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
    elif view.type_id == DT_Q5_K:
        if tiled:
            rt.ctx.enqueue_function[q5k_gemm_tiled_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_tiled_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
        else:
            rt.ctx.enqueue_function[q5k_gemm_kernel](
                view.buffer,
                x_buf,
                y_dev,
                Int32(view.cols),
                Int32(batch),
                Int32(view.rows),
                grid_dim=gemm_plain_grid(view.rows, batch),
                block_dim=Q6_THREADS,
            )
    else:
        raise Error(
            "gpu_layer_unsupported_dtype: "
            + view.name
            + " reached the byte GEMM path with ggml type id "
            + String(view.type_id)
        )
    _ = log_debug(
        "gpu.layer",
        "gemm resident "
        + view.name
        + " batch="
        + String(batch)
        + " tiled="
        + String(tiled),
    )
    return y_dev^


def _gemm_f32_buf_batch(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
) raises -> DeviceBuffer[DType.float32]:
    """One GEMM launch for an F32 slot's resident buffer
    over the resident batch."""
    gpu_layer_check_proj_batch(
        view.name, view.type_id, view.rows, view.cols, batch, batch * view.cols
    )
    var y_dev = create_zero_f32(rt, batch * view.rows)
    if batch >= tiled_min_batch:
        rt.ctx.enqueue_function[f32_gemm_tiled_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=gemm_tiled_grid(view.rows, batch),
            block_dim=F_THREADS,
        )
    else:
        rt.ctx.enqueue_function[f32_gemm_kernel](
            view.buffer,
            x_buf,
            y_dev,
            Int32(view.cols),
            Int32(batch),
            Int32(view.rows),
            grid_dim=gemm_plain_grid(view.rows, batch),
            block_dim=F_THREADS,
        )
    _ = log_debug("gpu.layer", "gemm f32 resident " + view.name)
    return y_dev^


def _check_view_batch(
    name: String,
    type_id: Int,
    rows: Int,
    cols: Int,
    cpu_type: Int,
    cpu_rows: Int,
    cpu_cols: Int,
) raises:
    if type_id != cpu_type or rows != cpu_rows or cols != cpu_cols:
        raise Error(
            "gpu_layer_shape_mismatch: "
            + name
            + " device slot (type "
            + String(type_id)
            + ", "
            + String(rows)
            + "x"
            + String(cols)
            + ") disagrees with the CPU slot (type "
            + String(cpu_type)
            + ", "
            + String(cpu_rows)
            + "x"
            + String(cpu_cols)
            + ")"
        )


def _norm_buffer_batch(
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    row_len: Int,
) raises -> DeviceBuffer[DType.float32]:
    """A per-layer norm's RESIDENT float32 buffer, validated
    as in gpu_layer._norm_buffer."""
    var idx = layer * LAYER_SUFFIX_COUNT + suffix_index
    if layer < 0 or idx < 0 or idx >= len(cpu_model.layer_weights):
        raise Error(
            "gpu_layer_bad_shape: norm slot layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " outside the CPU model's slots"
        )
    if cpu_model.layer_weights[idx].type_id != DT_F32:
        raise Error(
            "gpu_layer_unsupported_dtype: norm slot "
            + cpu_model.layer_weights[idx].name
            + " has ggml type id "
            + String(cpu_model.layer_weights[idx].type_id)
            + ", expected F32 values"
        )
    var view = weights.slot_f32(layer, suffix_index)
    if view.cols != row_len or view.rows != 1:
        raise Error(
            "gpu_layer_shape_mismatch: norm slot "
            + view.name
            + " device shape "
            + String(view.rows)
            + "x"
            + String(view.cols)
            + " is not a row of "
            + String(row_len)
        )
    return view.buffer.copy()


def _proj_layer_buf_batch(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    cpu_model: GlimmerModel,
    layer: Int,
    suffix_index: Int,
    x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    tiled_min_batch: Int,
    wmma: Bool = False,
    wmma_wide: Bool = False,
    dequant_f16: Bool = False,
    dequant_f16_big: Bool = False,
    dequant_f16_fast: Bool = False,
    dequant_f16_dbuf: Bool = False,
    dequant_f16_arena: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """One per-layer projection over the whole resident
    batch against the resident weight buffer, cross-checked
    like _proj_layer_batch. wmma (Wave F2) routes byte
    slots to the WMMA GEMM; wmma_wide (Wave W1) selects
    its wide-tile variant; dequant_f16 (Beat-It Wave 1)
    routes byte slots to the dequantize-once F16 WMMA
    GEMM, with dequant_f16_big (Beat-It Wave 2) selecting
    its big-tile kernel and dequant_f16_dbuf (Beat-It
    Wave 4) selecting the big kernel's double-buffered
    staging variant; dequant_f16_arena (Beat-It Wave 8)
    changes only the dequant route's buffer provisioning
    (the runtime's shared F16 arena, no output
    zero-fill); an F32 slot under wmma or
    dequant_f16 refuses by name (gpu_layer_prefill_wmma_
    unsupported / gpu_layer_prefill_dequant_f16_
    unsupported)."""
    var idx = layer * LAYER_SUFFIX_COUNT + suffix_index
    if layer < 0 or idx < 0 or idx >= len(cpu_model.layer_weights):
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " suffix "
            + String(suffix_index)
            + " outside the CPU model's slots"
        )
    var cpu_type = cpu_model.layer_weights[idx].type_id
    var cpu_rows = cpu_model.layer_weights[idx].rows
    var cpu_cols = cpu_model.layer_weights[idx].cols
    var name = cpu_model.layer_weights[idx].name.copy()
    if cpu_type == DT_F32:
        var fview = weights.slot_f32(layer, suffix_index)
        _check_view_batch(
            name,
            fview.type_id,
            fview.rows,
            fview.cols,
            cpu_type,
            cpu_rows,
            cpu_cols,
        )
        if wmma:
            gpu_layer_check_prefill_wmma(
                name, fview.type_id, fview.rows, fview.cols, batch
            )
        if dequant_f16:
            if dequant_f16_dbuf:
                gpu_layer_check_prefill_dequant_f16_dbuf(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            elif dequant_f16_big:
                gpu_layer_check_prefill_dequant_f16_big(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            elif dequant_f16_fast:
                gpu_layer_check_prefill_dequant_f16_fast(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
            else:
                gpu_layer_check_prefill_dequant_f16(
                    name, fview.type_id, fview.rows, fview.cols, batch
                )
        return _gemm_f32_buf_batch(rt, fview, x_buf, batch, tiled_min_batch)
    var view = weights.slot_u8(layer, suffix_index)
    _check_view_batch(
        name, view.type_id, view.rows, view.cols, cpu_type, cpu_rows, cpu_cols
    )
    return _gemm_u8_buf_batch(
        rt,
        view,
        x_buf,
        batch,
        tiled_min_batch,
        wmma,
        wmma_wide,
        dequant_f16,
        dequant_f16_big,
        dequant_f16_fast,
        dequant_f16_dbuf,
        dequant_f16_arena,
    )


def _rope_buf_batch(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    n: Int,
    batch: Int,
    vectors_per_batch: Int,
    head_dim: Int,
    start_position: Int,
    base: Float32,
) raises -> DeviceBuffer[DType.float32]:
    """rope_kernel over a resident flat [batch][vectors]
    [head_dim] batch; the positions buffer carries each
    element's own absolute position, served by a PRIVATE
    span buffer per call (GpuRuntime.
    rope_positions_span_private, Wave P1).

    This path read the runtime's SHARED span from Wave F
    item 4 until Wave P1. The sharing raced: this step's
    K and Q ropes carry different span keys (kv_heads vs
    q_heads per row), so the shared buffer refilled on
    every call, and the GPU-SPEC card windows proved on
    device that a rope kernel could read the previous
    fill when its refill copy had not landed (the verify
    path hit it first and went private in GPU-SPEC 9;
    bench/mojo-engine-wave-gpu-spec-2026-11-29.md,
    defect 3a). A private buffer is written once and
    never refilled, so no ordering assumption remains.
    The contents are the shared span's exactly
    (rope_span_position is the one definition both fills
    write) and the launch geometry is unchanged; only
    the buffer's ownership changed."""
    var vectors = batch * vectors_per_batch
    if n != vectors * head_dim:
        raise Error(
            "gpu_layer_bad_shape: rope batch input has "
            + String(n)
            + " elements, expected "
            + String(vectors * head_dim)
        )
    var shape = rope_launch_shape(vectors * (head_dim // 2))
    var y_dev = create_zero_f32(rt, n)
    var pos_dev = rt.rope_positions_span_private(
        start_position, vectors, vectors_per_batch
    )
    rt.ctx.enqueue_function[rope_kernel](
        x_buf,
        y_dev,
        pos_dev,
        Int32(head_dim),
        base,
        grid_dim=shape[0],
        block_dim=shape[1],
    )
    return y_dev^


def _kv_scatter_row_at_slot(
    mut rt: GpuRuntime,
    mut kv: DeviceKvCache,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    src_row: Int,
    slot: Int,
) raises:
    """The two scatter launches of one append at a KNOWN
    slot (the caller has already validated the append
    with _append_slot and owns the commit): the launch
    body of _kv_append_one_device, factored out so the
    batched append's non-consecutive fallback issues
    the identical launches from its plan. The key/value
    buffer handles are fetched per call; they are
    host-side accessors and change no launch."""
    var row = kv.row_len()
    var k_dst = kv.key_buffer(layer)
    var v_dst = kv.value_buffer(layer)
    var dst_offset = slot * row
    var src_offset = src_row * row
    rt.ctx.enqueue_function[kv_batch_scatter_kernel](
        k_dst,
        k_buf,
        Int32(row),
        Int32(dst_offset),
        Int32(src_offset),
        grid_dim=1,
        block_dim=_KV_SCATTER_BLOCK,
    )
    rt.ctx.enqueue_function[kv_batch_scatter_kernel](
        v_dst,
        v_buf,
        Int32(row),
        Int32(dst_offset),
        Int32(src_offset),
        grid_dim=1,
        block_dim=_KV_SCATTER_BLOCK,
    )


def _kv_append_one_device(
    mut rt: GpuRuntime,
    mut kv: DeviceKvCache,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    src_row: Int,
    position: Int,
) raises:
    """Append ONE row (row `src_row` of the resident batch
    buffers) at `position`: the per-element body of
    _kv_append_batch_device, factored out so the verify
    forward's wrap interleave (spec/gpu_verify.mojo) can
    append a single row between two attention launches
    with the identical slot validation, scatter launches,
    and commit."""
    var row = kv.row_len()
    var slot = kv._append_slot(layer, position, row, row)
    _kv_scatter_row_at_slot(rt, kv, layer, k_buf, v_buf, src_row, slot)
    kv._append_commit(layer, slot, position)


def _kv_append_batch_device(
    mut rt: GpuRuntime,
    mut kv: DeviceKvCache,
    layer: Int,
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    batched: Bool = False,
) raises:
    """Append the whole batch's K/V rows from the RESIDENT
    batch buffers into the layer's KV buffers, device to
    device: per element, the cache's own slot validation
    and commit (DeviceKvCache._append_slot/_append_commit,
    the exact calls append_device makes for one row) with
    kv_batch_scatter_kernel carrying the batch row at its
    source offset. No host crossing, no per-row sync - the
    queue orders the scatters and the host-side commits
    mirror append order. The per-element body is
    _kv_append_one_device; this loop is launch for launch
    what it was before the factor-out.

    batched (Beat-It Wave 7): when set, the batch is
    planned first - every row validated by _append_slot
    and committed by _append_commit in append order,
    exactly the per-row route's host state transitions
    and refusals - and the launches are chosen from the
    plan: one consecutive slot run moves in ONE launch
    per K/V (kv_batch_scatter_rows_kernel); any other
    shape (a windowed batch crossing its ring wrap)
    issues the per-row launches from the same plan, in
    row order. The copies are exact under either shape,
    so the device result is bit-identical to the
    per-row route's. With batched unset the loop below
    is the original, launch for launch."""
    if not batched:
        for i in range(batch):
            _kv_append_one_device(
                rt, kv, layer, k_buf, v_buf, i, start_position + i
            )
        return
    var row = kv.row_len()
    var slots = List[Int](capacity=batch)
    for i in range(batch):
        var slot = kv._append_slot(layer, start_position + i, row, row)
        kv._append_commit(layer, slot, start_position + i)
        slots.append(slot)
    if kv_append_slots_consecutive(slots):
        var k_dst = kv.key_buffer(layer)
        var v_dst = kv.value_buffer(layer)
        rt.ctx.enqueue_function[kv_batch_scatter_rows_kernel](
            k_dst,
            k_buf,
            Int32(row),
            Int32(slots[0]),
            grid_dim=batch,
            block_dim=_KV_SCATTER_BLOCK,
        )
        rt.ctx.enqueue_function[kv_batch_scatter_rows_kernel](
            v_dst,
            v_buf,
            Int32(row),
            Int32(slots[0]),
            grid_dim=batch,
            block_dim=_KV_SCATTER_BLOCK,
        )
        _ = log_debug(
            "gpu.layer",
            "kv append batched layer="
            + String(layer)
            + " rows="
            + String(batch)
            + " base_slot="
            + String(slots[0])
            + " launches=2",
        )
    else:
        for i in range(batch):
            _kv_scatter_row_at_slot(
                rt, kv, layer, k_buf, v_buf, i, slots[i]
            )
        _ = log_debug(
            "gpu.layer",
            "kv append batched fallback per-row layer="
            + String(layer)
            + " rows="
            + String(batch)
            + " (slots not one consecutive run)",
        )


def _launch_batch_tiled(
    mut rt: GpuRuntime,
    tile: Int,
    q_buf: DeviceBuffer[DType.float32],
    k_buf: DeviceBuffer[DType.float32],
    v_buf: DeviceBuffer[DType.float32],
    p_out: DeviceBuffer[DType.float32],
    p_max: DeviceBuffer[DType.float32],
    p_sum: DeviceBuffer[DType.float32],
    first_stored: Int,
    kv_heads: Int,
    q_heads: Int,
    head_dim: Int,
    scale: Float32,
    splits: Int,
    batch: Int,
) raises:
    """One attention_batch_tiled_kernel launch at the
    compiled instantiation for `tile` (attn_validate_tile
    has already gated the value): grid = batch * q_heads *
    splits blocks, block = ATTN_THREADS, mirroring
    gpu_layer._launch_tiled's geometry for the pair."""
    var grid = batch * q_heads * splits
    if tile == 8:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[8]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 16:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[16]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    elif tile == 32:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[32]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )
    else:
        rt.ctx.enqueue_function[attention_batch_tiled_kernel[64]](
            q_buf,
            k_buf,
            v_buf,
            p_out,
            p_max,
            p_sum,
            Int32(first_stored),
            Int32(kv_heads),
            Int32(q_heads),
            Int32(head_dim),
            Int32(q_heads // kv_heads),
            scale,
            Int32(splits),
            grid_dim=grid,
            block_dim=ATTN_THREADS,
        )


def _attention_batch_tiled_buf(
    mut rt: GpuRuntime,
    mut kv: DeviceKvCache,
    layer: Int,
    q_buf: DeviceBuffer[DType.float32],
    batch: Int,
    start_position: Int,
    q_heads: Int,
    kv_heads: Int,
    head_dim: Int,
    tile: Int,
    max_splits: Int,
    split_span: Int,
    attn_gqa: Bool = False,
    attn_splitdot: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """Batched tiled split-KV attention over the layer's
    visible rows, Q resident: one tiled launch and one
    merge launch for the whole batch. The K/V sources are
    DeviceKvCache.gather_visible buffers (the raw buffers
    when their order already is the visible order), and
    element i reads only its causal prefix of them.
    attn_gqa (Beat-It Wave 5) routes the partials
    launch through the GQA-grouped kernel, which
    stages each K/V tile once per KV head instead of
    once per Q head; the partials and the merge are
    unchanged. attn_splitdot (Beat-It Wave 12)
    routes the partials launch
    through the split-dot restructure of the grouped
    kernel instead: same partials layout and merge,
    regrouped summation inside the partials."""
    var stored_total = kv.stored_len(layer)
    if stored_total <= 0:
        raise Error(
            "gpu_layer_bad_shape: attention on layer "
            + String(layer)
            + " with no stored positions"
        )
    var first_vis = kv.first_visible_position(layer)
    if first_vis != 0:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " first visible position is "
            + String(first_vis)
            + "; the batch attention prefix layout covers the"
            " pre-wrap layout only"
        )
    var stored_max = batch_attention_stored(start_position, batch - 1)
    if stored_max > stored_total:
        raise Error(
            "gpu_layer_bad_shape: batch attention last element needs "
            + String(stored_max)
            + " stored rows on layer "
            + String(layer)
            + ", cache holds "
            + String(stored_total)
        )
    attn_validate_tile(tile)
    if attn_gqa or attn_splitdot:
        gpu_layer_check_attention_gqa(q_heads, kv_heads, head_dim)
    if attn_splitdot:
        gpu_layer_check_attention_gqa_splitdot(tile)
    var splits = attn_split_count(stored_max, split_span, max_splits)
    var y_dev = create_zero_f32(rt, batch * q_heads * head_dim)
    var k_vis = kv.gather_visible(rt, layer, False)
    var v_vis = kv.gather_visible(rt, layer, True)
    var p_out = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads * head_dim
    )
    var p_max = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads
    )
    var p_sum = rt.ctx.enqueue_create_buffer[DType.float32](
        splits * batch * q_heads
    )
    var scale = Float32(1.0) / sqrt(Float32(head_dim))
    if attn_splitdot:
        _launch_batch_tiled_gqa_splitdot(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    elif attn_gqa:
        _launch_batch_tiled_gqa(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    else:
        _launch_batch_tiled(
            rt,
            tile,
            q_buf,
            k_vis,
            v_vis,
            p_out,
            p_max,
            p_sum,
            start_position + 1,
            kv_heads,
            q_heads,
            head_dim,
            scale,
            splits,
            batch,
        )
    rt.ctx.enqueue_function[attention_batch_merge_kernel](
        p_out,
        p_max,
        p_sum,
        y_dev,
        Int32(q_heads),
        Int32(head_dim),
        Int32(splits),
        grid_dim=batch * q_heads,
        block_dim=ATTN_THREADS,
    )
    _ = log_debug(
        "gpu.layer",
        "attention batch tiled stored_max="
        + String(stored_max)
        + " batch="
        + String(batch)
        + " tile="
        + String(tile)
        + " splits="
        + String(splits)
        + (" gqa=1" if attn_gqa else "")
        + (" splitdot=1" if attn_splitdot else ""),
    )
    return y_dev^


def _attn_gate_buf_batch(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    g_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[attn_gate_kernel](
        a_buf,
        g_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _swiglu_buf_batch(
    mut rt: GpuRuntime,
    g_buf: DeviceBuffer[DType.float32],
    u_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[swiglu_kernel](
        g_buf,
        u_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _residual_add_buf_batch(
    mut rt: GpuRuntime,
    a_buf: DeviceBuffer[DType.float32],
    b_buf: DeviceBuffer[DType.float32],
    n: Int,
) raises -> DeviceBuffer[DType.float32]:
    var y_dev = create_zero_f32(rt, n)
    var grid = (n + GATE_THREADS - 1) // GATE_THREADS
    rt.ctx.enqueue_function[residual_add_kernel](
        a_buf,
        b_buf,
        y_dev,
        Int32(n),
        grid_dim=grid,
        block_dim=GATE_THREADS,
    )
    return y_dev^


def _batch_ffn_width(cpu_model: GlimmerModel, layer: Int) -> Int:
    """The FFN intermediate width: the ffn_gate slot's rows
    (suffix 10), as gpu_layer._ffn_width reads it."""
    var idx = layer * LAYER_SUFFIX_COUNT + 10
    return cpu_model.layer_weights[idx].rows


# ---- public surface ------------------------------------------


def gpu_layer_step_batch_buf_cfg(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: DeviceKvCache,
    cpu_model: GlimmerModel,
    var x_buf: DeviceBuffer[DType.float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    prefill_wmma: Bool = False,
    prefill_wmma_wide: Bool = False,
    prefill_dequant_f16: Bool = False,
    prefill_dequant_f16_big: Bool = False,
    prefill_dequant_f16_fast: Bool = False,
    prefill_dequant_f16_dbuf: Bool = False,
    prefill_attn_gqa: Bool = False,
    prefill_kv_append_batch: Bool = False,
    prefill_dequant_f16_arena: Bool = False,
    prefill_attn_gqa_splitdot: Bool = False,
) raises -> DeviceBuffer[DType.float32]:
    """A batch of prompt rows through one layer, RESIDENT
    at both boundaries (Beat-It Wave 6): the input batch
    arrives as a device buffer and the output batch
    leaves as one, where gpu_layer_step_batch_cfg
    uploads a host list in and downloads a host list out
    at every layer. The body is the cfg step's own,
    statement for statement - the same launches in the
    same order over the same values (an upload/download
    round trip copies Float32 exactly), so the two
    forms' outputs are bit-identical; the wave-6 device
    proof holds them to exactly that. The caller owns
    the returned buffer and guarantees x_buf holds
    batch*hidden elements (the cfg form's host-length
    check has no device twin; every other validation
    below is the cfg form's own). Positions are
    start_position .. start_position + batch - 1."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if batch <= 0:
        raise Error(
            "gpu_layer_bad_shape: layer batch must be"
            " positive, got "
            + String(batch)
        )
    if start_position < 0:
        raise Error(
            "gpu_layer_bad_shape: start position must be >= 0, got "
            + String(start_position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    if sliding and start_position + batch - 1 >= kind.window:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " batch positions "
            + String(start_position)
            + ".."
            + String(start_position + batch - 1)
            + " would wrap its window "
            + String(kind.window)
            + "; the CPU path is the fallback beyond the window (Wave C limit)"
        )
    # The attention knobs gate BEFORE any KV append, so a
    # bad knob refuses without mutating the cache (the
    # resident step validates inside its attention launch,
    # after its single append; a batch appends batch rows,
    # so the batch step checks up front instead).
    attn_validate_tile(attn_tile)
    _ = attn_split_count(
        batch_attention_stored(start_position, batch - 1),
        attn_split_span,
        attn_max_splits,
    )
    _ = log_debug(
        "gpu.layer",
        "step_batch resident layer="
        + String(layer)
        + " start="
        + String(start_position)
        + " batch="
        + String(batch),
    )
    var qkv_w = cfg.kv_heads * cfg.head_dim
    var q_w = cfg.q_heads * cfg.head_dim
    var ffn_w = _batch_ffn_width(cpu_model, layer)
    var residual = x_buf^
    var h = _rms_norm_buf_batch(
        rt,
        residual,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 0, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var q = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 1, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    var k = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 2, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    var v = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 3, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    q = _rms_norm_buf_batch(
        rt,
        q,
        batch * q_w,
        _norm_buffer_batch(weights, cpu_model, layer, 4, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    k = _rms_norm_buf_batch(
        rt,
        k,
        batch * qkv_w,
        _norm_buffer_batch(weights, cpu_model, layer, 5, cfg.head_dim),
        cfg.head_dim,
        cfg.rms_eps,
    )
    var q_for_attn = q.copy()
    if sliding:
        k = _rope_buf_batch(
            rt,
            k,
            batch * qkv_w,
            batch,
            cfg.kv_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
        )
        q_for_attn = _rope_buf_batch(
            rt,
            q,
            batch * q_w,
            batch,
            cfg.q_heads,
            cfg.head_dim,
            start_position,
            cfg.rope_base_swa,
        )
    _kv_append_batch_device(
        rt, kv, layer, k, v, batch, start_position, prefill_kv_append_batch
    )
    var attn = _attention_batch_tiled_buf(
        rt,
        kv,
        layer,
        q_for_attn,
        batch,
        start_position,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        prefill_attn_gqa,
        prefill_attn_gqa_splitdot,
    )
    var gate = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 7, h, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    var gated = _attn_gate_buf_batch(rt, attn, gate, batch * q_w)
    var out = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 6, gated, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    out = _rms_norm_buf_batch(
        rt,
        out,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 8, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    var residual2 = _residual_add_buf_batch(
        rt, residual, out, batch * cfg.hidden
    )
    var h2 = _rms_norm_buf_batch(
        rt,
        residual2,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 9, cfg.hidden),
        cfg.hidden,
        cfg.rms_eps,
    )
    var gate_ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 10, h2, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    var up_ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 11, h2, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    var act = _swiglu_buf_batch(rt, gate_ffn, up_ffn, batch * ffn_w)
    var ffn = _proj_layer_buf_batch(
        rt, weights, cpu_model, layer, 12, act, batch, tiled_min_batch, prefill_wmma, prefill_wmma_wide, prefill_dequant_f16, prefill_dequant_f16_big, prefill_dequant_f16_fast, prefill_dequant_f16_dbuf, prefill_dequant_f16_arena
    )
    ffn = _rms_norm_buf_batch(
        rt,
        ffn,
        batch * cfg.hidden,
        _norm_buffer_batch(weights, cpu_model, layer, 13, cfg.hidden),
        cfg.hidden,
        POST_NORM_EPS,
    )
    var result = _residual_add_buf_batch(rt, residual2, ffn, batch * cfg.hidden)
    return result^


def gpu_layer_step_batch_cfg(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: DeviceKvCache,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
    attn_tile: Int,
    attn_max_splits: Int,
    attn_split_span: Int,
    prefill_wmma: Bool = False,
    prefill_wmma_wide: Bool = False,
    prefill_dequant_f16: Bool = False,
    prefill_dequant_f16_big: Bool = False,
    prefill_dequant_f16_fast: Bool = False,
    prefill_dequant_f16_dbuf: Bool = False,
    prefill_attn_gqa: Bool = False,
    prefill_kv_append_batch: Bool = False,
    prefill_dequant_f16_arena: Bool = False,
    prefill_attn_gqa_splitdot: Bool = False,
) raises -> List[Float32]:
    """A batch of prompt rows through one layer on device,
    activations RESIDENT across the layer's ops and the
    batched tiled split-KV attention (see the module
    header). Positions are start_position ..
    start_position + batch - 1. Statement for statement
    gpu_layer_step_cfg per element. Beat-It Wave 6: the
    body lives in gpu_layer_step_batch_buf_cfg; this form
    is its host wrapper (upload, resident step, download),
    exactly as gpu_embed_token wraps
    gpu_embed_token_device."""
    var cfg = cpu_model.cfg.copy()
    if layer < 0 or layer >= cfg.layers:
        raise Error(
            "gpu_layer_bad_shape: layer "
            + String(layer)
            + " outside 0.."
            + String(cfg.layers)
        )
    if batch <= 0 or len(x) != batch * cfg.hidden:
        raise Error(
            "gpu_layer_bad_shape: layer batch input has "
            + String(len(x))
            + " elements, expected batch*hidden "
            + String(batch * cfg.hidden)
        )
    if start_position < 0:
        raise Error(
            "gpu_layer_bad_shape: start position must be >= 0, got "
            + String(start_position)
        )
    var kind = cfg.kinds[layer].copy()
    var sliding = not kind.is_global
    if sliding and start_position + batch - 1 >= kind.window:
        raise Error(
            "gpu_kv_window_wrapped: layer "
            + String(layer)
            + " batch positions "
            + String(start_position)
            + ".."
            + String(start_position + batch - 1)
            + " would wrap its window "
            + String(kind.window)
            + "; the CPU path is the fallback beyond the window (Wave C limit)"
        )
    # The attention knobs gate BEFORE any KV append, so a
    # bad knob refuses without mutating the cache (the
    # resident step validates inside its attention launch,
    # after its single append; a batch appends batch rows,
    # so the batch step checks up front instead).
    attn_validate_tile(attn_tile)
    _ = attn_split_count(
        batch_attention_stored(start_position, batch - 1),
        attn_split_span,
        attn_max_splits,
    )
    var result = gpu_layer_step_batch_buf_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        upload_f32(rt, x),
        batch,
        layer,
        start_position,
        tiled_min_batch,
        attn_tile,
        attn_max_splits,
        attn_split_span,
        prefill_wmma,
        prefill_wmma_wide,
        prefill_dequant_f16,
        prefill_dequant_f16_big,
        prefill_dequant_f16_fast,
        prefill_dequant_f16_dbuf,
        prefill_attn_gqa,
        prefill_kv_append_batch,
        prefill_dequant_f16_arena,
        prefill_attn_gqa_splitdot,
    )
    return download_f32(rt, result, batch * cfg.hidden)


def gpu_layer_step_batch(
    mut rt: GpuRuntime,
    weights: DeviceWeights,
    mut kv: DeviceKvCache,
    cpu_model: GlimmerModel,
    x: List[Float32],
    batch: Int,
    layer: Int,
    start_position: Int,
    tiled_min_batch: Int,
) raises -> List[Float32]:
    """The batch step with the config-default attention
    knobs (the Wave D signature, kept for its existing
    callers); the body lives in gpu_layer_step_batch_cfg."""
    return gpu_layer_step_batch_cfg(
        rt,
        weights,
        kv,
        cpu_model,
        x,
        batch,
        layer,
        start_position,
        tiled_min_batch,
        DEFAULT_ATTN_TILE_POSITIONS,
        DEFAULT_ATTN_MAX_SPLITS,
        DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
    )
