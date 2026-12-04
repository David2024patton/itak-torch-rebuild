# gpu_layer_batch/helpers.mojo - the pure shape helpers and CPU twins (no device).
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Imported by every sibling; imports nothing from the package.
#

from diag import log_debug
from attention.attention import attention_split_cpu
from kernels.gemm.gemm_wmma_wide import WMMA_WIDE_MIN_BATCH
from kernels.k1_gemv.k1_gemv import (
    ROWS_PER_WG as K1_RPW,
)
from model.model import (
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
)


# ---- pure shape helpers (VM-testable, no device) -------------


def gpu_layer_check_proj_batch(
    name: String, type_id: Int, rows: Int, cols: Int, batch: Int, x_len: Int
) raises:
    """Validate one batched projection launch against its
    slot shape and the GEMM family's launch rules, by name."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        var _diag_msg_1 = (
"gpu_layer_bad_shape: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)
    if x_len != batch * cols:
        var _diag_msg_2 = (
"gpu_layer_bad_shape: "
            + name
            + " expects a flat batch input of "
            + String(batch * cols)
            + " elements, got "
            + String(x_len)
        )
        _ = log_debug("gpu.layer", _diag_msg_2)
        raise Error(_diag_msg_2)
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F32
    ):
        var _diag_msg_3 = (
"gpu_layer_unsupported_dtype: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the prefill GEMM family covers Q4_K/Q6_K/Q5_K/F32"
        )
        _ = log_debug("gpu.layer", _diag_msg_3)
        raise Error(_diag_msg_3)
    if cols % 256 != 0:
        var _diag_msg_4 = (
"gpu_layer_bad_shape: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element kernel step"
        )
        _ = log_debug("gpu.layer", _diag_msg_4)
        raise Error(_diag_msg_4)
    if type_id == DT_Q4_K and rows % K1_RPW != 0:
        var _diag_msg_5 = (
"gpu_layer_bad_shape: "
            + name
            + " rows "
            + String(rows)
            + " is not a multiple of the K1 workgroup tile "
            + String(K1_RPW)
        )
        _ = log_debug("gpu.layer", _diag_msg_5)
        raise Error(_diag_msg_5)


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
        var _diag_msg_6 = (
"gpu_layer_prefill_wmma_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_6)
        raise Error(_diag_msg_6)
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        var _diag_msg_7 = (
"gpu_layer_prefill_wmma_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the WMMA prefill path covers Q4_K/Q6_K/Q5_K only"
        )
        _ = log_debug("gpu.layer", _diag_msg_7)
        raise Error(_diag_msg_7)
    if cols % 256 != 0:
        var _diag_msg_8 = (
"gpu_layer_prefill_wmma_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )
        _ = log_debug("gpu.layer", _diag_msg_8)
        raise Error(_diag_msg_8)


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
        var _diag_msg_9 = (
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
        _ = log_debug("gpu.layer", _diag_msg_9)
        raise Error(_diag_msg_9)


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
        var _diag_msg_10 = (
"gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_10)
        raise Error(_diag_msg_10)
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        var _diag_msg_11 = (
"gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
        _ = log_debug("gpu.layer", _diag_msg_11)
        raise Error(_diag_msg_11)
    if cols % 256 != 0:
        var _diag_msg_12 = (
"gpu_layer_prefill_dequant_f16_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )
        _ = log_debug("gpu.layer", _diag_msg_12)
        raise Error(_diag_msg_12)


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
        var _diag_msg_13 = (
"gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_13)
        raise Error(_diag_msg_13)
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        var _diag_msg_14 = (
"gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
        _ = log_debug("gpu.layer", _diag_msg_14)
        raise Error(_diag_msg_14)
    if cols % 256 != 0:
        var _diag_msg_15 = (
"gpu_layer_prefill_dequant_f16_big_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )
        _ = log_debug("gpu.layer", _diag_msg_15)
        raise Error(_diag_msg_15)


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
        var _diag_msg_16 = (
"gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_16)
        raise Error(_diag_msg_16)
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        var _diag_msg_17 = (
"gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
        _ = log_debug("gpu.layer", _diag_msg_17)
        raise Error(_diag_msg_17)
    if cols % 256 != 0:
        var _diag_msg_18 = (
"gpu_layer_prefill_dequant_f16_fast_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )
        _ = log_debug("gpu.layer", _diag_msg_18)
        raise Error(_diag_msg_18)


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
        var _diag_msg_19 = (
"gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " has non-positive batch/shape "
            + String(batch)
            + "/"
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_19)
        raise Error(_diag_msg_19)
    if type_id != DT_Q4_K and type_id != DT_Q6_K and type_id != DT_Q5_K:
        var _diag_msg_20 = (
"gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " has ggml type id "
            + String(type_id)
            + "; the dequantize-once F16 prefill path covers"
            + " Q4_K/Q6_K/Q5_K only"
        )
        _ = log_debug("gpu.layer", _diag_msg_20)
        raise Error(_diag_msg_20)
    if cols % 256 != 0:
        var _diag_msg_21 = (
"gpu_layer_prefill_dequant_f16_dbuf_unsupported: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element super-block step"
        )
        _ = log_debug("gpu.layer", _diag_msg_21)
        raise Error(_diag_msg_21)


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
        var _diag_msg_22 = (
"gpu_layer_bad_shape: batch attention stored count needs"
            " start_position >= 0 and index >= 0, got "
            + String(start_position)
            + "/"
            + String(index)
        )
        _ = log_debug("gpu.layer", _diag_msg_22)
        raise Error(_diag_msg_22)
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
        var _diag_msg_23 = (
"gpu_layer_bad_shape: batch attention Q rows have "
            + String(len(q_rows))
            + " elements, not a whole number of "
            + String(q_width)
            + "-wide rows"
        )
        _ = log_debug("gpu.layer", _diag_msg_23)
        raise Error(_diag_msg_23)
    var batch = len(q_rows) // q_width
    var total_stored = first_stored + batch - 1
    if batch <= 0 or first_stored <= 0:
        var _diag_msg_24 = (
"gpu_layer_bad_shape: batch attention needs a positive batch"
            " and first_stored, got "
            + String(batch)
            + "/"
            + String(first_stored)
        )
        _ = log_debug("gpu.layer", _diag_msg_24)
        raise Error(_diag_msg_24)
    if len(keys) != total_stored * kv_width or len(values) != len(keys):
        var _diag_msg_25 = (
"gpu_layer_bad_shape: batch attention stores have "
            + String(len(keys))
            + "/"
            + String(len(values))
            + " elements, expected "
            + String(total_stored * kv_width)
            + " each"
        )
        _ = log_debug("gpu.layer", _diag_msg_25)
        raise Error(_diag_msg_25)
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


# kv_batch_scatter_kernel, kv_batch_scatter_rows_kernel,
# and kv_append_slots_consecutive moved to gpu/device_kv.
# mojo in the Pathways Stage 1 card stage: the scatters
# are the cache's own data movement, issued by the
# store's scatter_row_at_slot / scatter_batch_planned.
# The names are imported at the top of this module and
# re-exported from here for their standing importers
# (spec/gpu_dflash_cache.mojo, the kv append tests).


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
