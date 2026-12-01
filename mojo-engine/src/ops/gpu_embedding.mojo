# gpu_embedding.mojo - the device embedding row, Lane C2
# (Wave C). Public surface (WAVE_C_INTERFACES.md):
#   gpu_embed_token(rt, weights, token) -> List[Float32]
#
# One token's embedding row, dequantized ON DEVICE from the
# resident embedding table buffer held by DeviceWeights. The
# CPU twin is GlimmerModel.embed_token; the element math here
# mirrors it term for term:
#   Q4_K: 144-byte super-blocks of 256 elements, value =
#         d * sc * q - dmin * m (model.mojo's _q4k_element,
#         device flavour via kernels/dequant's pointer
#         helpers: read_f16_ptr + scale_min_k4_ptr).
#   Q6_K: q6k_element_ptr.  Q5_K: q5k_element_ptr.
#   F16:  read_f16_ptr gather.
#   F32:  REFUSED BY NAME (gpu_embedding_unsupported_dtype):
#         an F32 table is resident as a float32 buffer, not
#         the uint8 buffer this kernel launches against, and
#         the Wave A census says this file's F32 tensors are
#         the norms, so no live model hits the refusal. Any
#         other type id refuses the same way.
#
# Dequant is exact arithmetic per element (no accumulation),
# so the parity bar against the CPU twin is element-exact
# class (proof bar: max abs <= 1e-6).
#
# Wave F (Lane F1-A, item 1): gpu_embed_token_device is the
# resident form - same validation, same kernel launch, but
# the row stays on device (pool buffer, no synchronize, no
# download) for the resident step chain. gpu_embed_token is
# now its host wrapper (device form + download), so the two
# can never drift apart.
#
# Beat-It Wave 6 (2026-12-01): gpu_embed_batch_device is
# the batched gather - ONE launch fills a whole
# [batch][hidden] buffer from the resident table, row per
# token, where the batched prefill used to loop
# gpu_embed_token per token (a launch, a download, and a
# synchronize each; the wave-5 price table put that loop
# at 61.5 us per token). The per-element math is
# embedding_element, factored out of
# embedding_dequant_kernel so the single-row launch and
# the batched gather share it term for term and can never
# drift apart: a gathered row is bit-identical to the
# per-token row.
#
# C1 surface used (gpu package, Lane C1 as built):
#   gpu.context: GpuRuntime (incl. acquire_f32 for the
#     resident form's row), download_f32.
#   gpu.weights: DeviceWeights.embedding_meta() for the
#     slot's type/rows/cols and .embedding_u8() for the
#     resident byte buffer view.
#
# Named refusals: gpu_embedding_bad_token,
# gpu_embedding_bad_shape, gpu_embedding_unsupported_dtype.

from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceBuffer

from diag import log_debug
from gpu.context import GpuRuntime, download_f32
from gpu.weights import DeviceWeights
from kernels.dequant import (
    read_f16_ptr,
    scale_min_k4_ptr,
    q6k_element_ptr,
    q5k_element_ptr,
)

# ggml type ids (gguf/loader.mojo ggml_type_name; same values
# as model.mojo's DT_ constants).
comptime DT_F32 = 0
comptime DT_F16 = 1
comptime DT_Q4_K = 12
comptime DT_Q5_K = 13
comptime DT_Q6_K = 14

comptime EMB_THREADS = 256
comptime SB_ELEMS = 256


def embedding_sb_bytes(type_id: Int) raises -> Int:
    """Super-block byte size for a quantized embedding dtype.
    F16 has no super-blocks (0); anything else refuses."""
    if type_id == DT_Q4_K:
        return 144
    if type_id == DT_Q6_K:
        return 210
    if type_id == DT_Q5_K:
        return 176
    if type_id == DT_F16:
        return 0
    raise Error(
        "gpu_embedding_unsupported_dtype: ggml type id "
        + String(type_id)
        + " has no embedding super-block layout this path serves"
    )


def embedding_row_bytes(type_id: Int, hidden: Int) raises -> Int:
    """Bytes of one embedding row for the table's dtype."""
    if hidden <= 0:
        raise Error(
            "gpu_embedding_bad_shape: hidden must be positive, got "
            + String(hidden)
        )
    if type_id == DT_F16:
        return hidden * 2
    if type_id == DT_F32:
        return hidden * 4
    var sb = embedding_sb_bytes(type_id)
    if hidden % SB_ELEMS != 0:
        raise Error(
            "gpu_embedding_bad_shape: hidden "
            + String(hidden)
            + " is not a whole number of 256-element super-blocks"
        )
    return (hidden // SB_ELEMS) * sb


def embedding_element(
    w: Pointer[UInt8, MutAnyOrigin],
    token: Int,
    idx: Int,
    hidden: Int,
    type_id: Int,
) -> Float32:
    """One dequantized embedding element: element idx of
    token's row, the exact arithmetic the single-row
    kernel has always run (Beat-It Wave 6 factored it out
    of embedding_dequant_kernel so the single-row launch
    and the batched gather launch share it term for
    term). Host validates dtype and shape before launch
    (the named refusals live host-side)."""
    if type_id == DT_F16:
        return read_f16_ptr(w, (token * hidden + idx) * 2)
    var within = idx & 255
    var blk = idx >> 8
    if type_id == DT_Q4_K:
        var sb_off = token * (hidden // SB_ELEMS) * 144 + blk * 144
        var d = read_f16_ptr(w, sb_off)
        var dmin = read_f16_ptr(w, sb_off + 2)
        var g = within >> 6
        var p = within & 63
        var sc: Float32
        var m: Float32
        var q: Float32
        if p < 32:
            var sm = scale_min_k4_ptr(2 * g, w, sb_off)
            sc = sm[0]
            m = sm[1]
            q = Float32(Int(w[unsafe_offset=sb_off + 16 + g * 32 + p]) & 0xF)
        else:
            var sm2 = scale_min_k4_ptr(2 * g + 1, w, sb_off)
            sc = sm2[0]
            m = sm2[1]
            q = Float32(
                Int(w[unsafe_offset=sb_off + 16 + g * 32 + (p - 32)]) >> 4
            )
        return d * sc * q - dmin * m
    if type_id == DT_Q6_K:
        var sb6 = token * (hidden // SB_ELEMS) * 210 + blk * 210
        return q6k_element_ptr(w, sb6, within)
    # DT_Q5_K (the only remaining validated dtype).
    var sb5 = token * (hidden // SB_ELEMS) * 176 + blk * 176
    return q5k_element_ptr(w, sb5, within)


def embedding_dequant_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    token: Int32,
    hidden: Int32,
    type_id: Int32,
):
    """One thread per output element: dequantize element idx
    of the token's row (embedding_element). Host validates
    dtype and shape before launch (the named refusals
    live host-side)."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= Int(hidden):
        return
    y[unsafe_offset=idx] = embedding_element(
        w, Int(token), idx, Int(hidden), Int(type_id)
    )


def gpu_embed_token_device(
    mut rt: GpuRuntime, weights: DeviceWeights, token: Int
) raises -> DeviceBuffer[DType.float32]:
    """Device-resident embedding row for one token (Wave F,
    Lane F1-A item 1): gpu_embed_token's validation and
    dequant launch, but the row stays on device - a scratch
    pool buffer (the kernel writes every element, so the
    pool's undefined contents are safe), no synchronize, no
    download. The caller owns the buffer: release it with
    rt.release_f32(buf, hidden) at its last use or let it die
    at scope exit."""
    var meta = weights.embedding_meta()
    var type_id = meta.type_id
    var rows = meta.rows
    var cols = meta.cols
    if token < 0 or token >= rows:
        raise Error(
            "gpu_embedding_bad_token: token "
            + String(token)
            + " outside vocab 0.."
            + String(rows)
        )
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F16
    ):
        raise Error(
            "gpu_embedding_unsupported_dtype: token_embd.weight has"
            " ggml type id "
            + String(type_id)
            + "; this path serves Q4_K/Q6_K/Q5_K/F16 byte tables"
            " (F32 refuses here by design, see the module header)"
        )
    _ = embedding_row_bytes(type_id, cols)
    var view = weights.embedding_u8()
    var out_dev = rt.acquire_f32(cols)
    var grid = (cols + EMB_THREADS - 1) // EMB_THREADS
    rt.ctx.enqueue_function[embedding_dequant_kernel](
        view.buffer,
        out_dev,
        Int32(token),
        Int32(cols),
        Int32(type_id),
        grid_dim=grid,
        block_dim=EMB_THREADS,
    )
    _ = log_debug(
        "gpu.embedding",
        "token " + String(token) + " hidden " + String(cols) + " resident",
    )
    return out_dev^


def gpu_embed_token(
    mut rt: GpuRuntime, weights: DeviceWeights, token: Int
) raises -> List[Float32]:
    """Device-dequantized embedding row for one token,
    downloaded to the host: the resident form
    (gpu_embed_token_device) plus the download, whose own
    synchronize orders the read - the explicit pre-download
    synchronize the Wave C form carried was redundant with
    it and is gone."""
    var meta = weights.embedding_meta()
    var type_id = meta.type_id
    var rows = meta.rows
    var cols = meta.cols
    if token < 0 or token >= rows:
        raise Error(
            "gpu_embedding_bad_token: token "
            + String(token)
            + " outside vocab 0.."
            + String(rows)
        )
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F16
    ):
        raise Error(
            "gpu_embedding_unsupported_dtype: token_embd.weight has"
            " ggml type id "
            + String(type_id)
            + "; this path serves Q4_K/Q6_K/Q5_K/F16 byte tables"
            " (F32 refuses here by design, see the module header)"
        )
    _ = embedding_row_bytes(type_id, cols)
    var view = weights.embedding_u8()
    var out_dev = gpu_embed_token_device(rt, weights, token)
    return download_f32(rt, out_dev, cols)


def embed_batch_launch(batch: Int, hidden: Int) raises -> Tuple[Int, Int]:
    """The batched gather's launch plan (pure, VM-testable):
    (total elements, grid blocks) for a [batch][hidden]
    gather at EMB_THREADS per block. Non-positive shapes
    refuse gpu_embedding_bad_shape."""
    if batch <= 0 or hidden <= 0:
        raise Error(
            "gpu_embedding_bad_shape: embed batch needs positive"
            " batch/hidden, got "
            + String(batch)
            + "/"
            + String(hidden)
        )
    var total = batch * hidden
    return (total, (total + EMB_THREADS - 1) // EMB_THREADS)


def embedding_gather_batch_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    ids: Pointer[Int32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    hidden: Int32,
    type_id: Int32,
    total: Int32,
):
    """One thread per element of the flat [batch][hidden]
    gather: element e is element (e mod hidden) of the
    row for token ids[e // hidden], valued by
    embedding_element - the single-row kernel's own math,
    so a gathered row is bit-identical to the row
    gpu_embed_token_device produces for that token."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var h = Int(hidden)
    var row = e // h
    var idx = e - row * h
    y[unsafe_offset=e] = embedding_element(
        w, Int(ids[unsafe_offset=row]), idx, h, Int(type_id)
    )


def gpu_embed_batch_device(
    mut rt: GpuRuntime, weights: DeviceWeights, tokens: List[Int]
) raises -> DeviceBuffer[DType.float32]:
    """Device-resident embedding rows for a whole token
    batch (Beat-It Wave 6): ONE gather launch fills the
    [batch][hidden] buffer from the resident table, where
    the batched prefill used to loop gpu_embed_token per
    token (a launch, a download, and a synchronize per
    token). Validation is gpu_embed_token_device's, run
    for the whole batch before any device work: token
    range (gpu_embedding_bad_token), dtype
    (gpu_embedding_unsupported_dtype), shape
    (gpu_embedding_bad_shape). The caller owns the
    buffer."""
    var meta = weights.embedding_meta()
    var type_id = meta.type_id
    var rows = meta.rows
    var cols = meta.cols
    var batch = len(tokens)
    if batch == 0:
        raise Error("gpu_embedding_bad_shape: embed batch is empty")
    for i in range(batch):
        if tokens[i] < 0 or tokens[i] >= rows:
            raise Error(
                "gpu_embedding_bad_token: token "
                + String(tokens[i])
                + " outside vocab 0.."
                + String(rows)
            )
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F16
    ):
        raise Error(
            "gpu_embedding_unsupported_dtype: token_embd.weight has"
            " ggml type id "
            + String(type_id)
            + "; this path serves Q4_K/Q6_K/Q5_K/F16 byte tables"
            " (F32 refuses here by design, see the module header)"
        )
    _ = embedding_row_bytes(type_id, cols)
    var plan = embed_batch_launch(batch, cols)
    var total = plan[0]
    var grid = plan[1]
    var view = weights.embedding_u8()
    var ids_dev = rt.ctx.enqueue_create_buffer[DType.int32](batch)
    var ids_host = rt.ctx.enqueue_create_host_buffer[DType.int32](batch)
    for i in range(batch):
        ids_host[i] = Int32(tokens[i])
    rt.ctx.enqueue_copy(src_buf=ids_host, dst_buf=ids_dev)
    var out_dev = rt.ctx.enqueue_create_buffer[DType.float32](total)
    rt.ctx.enqueue_function[embedding_gather_batch_kernel](
        view.buffer,
        ids_dev,
        out_dev,
        Int32(cols),
        Int32(type_id),
        Int32(total),
        grid_dim=grid,
        block_dim=EMB_THREADS,
    )
    _ = log_debug(
        "gpu.embedding",
        "batch gather tokens "
        + String(batch)
        + " hidden "
        + String(cols)
        + " resident",
    )
    return out_dev^
