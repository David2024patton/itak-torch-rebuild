# device_kv_kernels.mojo - The seven device kernels of the
# device KV cache (split from device_kv.mojo, cycle-2 fix
# G061: one feature per module, no behavior change): the
# scatter / gather / visible-gather / row-copy / batch
# scatter kernels, plus kv_append_slots_consecutive, the
# host helper that gates the one-launch rows scatter.
# device_kv.mojo re-exports every name so existing imports
# keep working.

from max.gpu import thread_idx, block_idx, block_dim

comptime _KV_BLOCK = 256
comptime _KV_SCATTER_BLOCK = 256


# ---------------------------------------------------------------------------
# Scatter / gather kernels: one row between a staging buffer
# and its slot in a resident buffer. One block, threads stride
# the row; rows are at most kv_heads x head_dim = 256 floats
# on Glimmer.
# ---------------------------------------------------------------------------


def kv_scatter_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
):
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[unsafe_offset=i]
        i += _KV_BLOCK


def kv_gather_kernel(
    src: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    src_offset: Int32,
):
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=i] = src[unsafe_offset=Int(src_offset) + i]
        i += _KV_BLOCK


def kv_visible_gather_kernel(
    src: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather: one block per visible row.
    Block i copies storage row kv_visible_slot(first_visible,
    i) into output row i, so dst is the layer's visible rows
    in absolute-position order ([stored][row] flat), the exact
    layout attention_kernel consumes. window is the layer's
    ring size, or 0 for a global layer (slots are then the
    absolute positions themselves, first_slot = first_visible).
    Threads stride the row, as in the scatter/gather pair."""
    var vis = Int(block_idx.x)
    var slot: Int
    if Int(window) == 0:
        slot = Int(first_slot) + vis
    else:
        slot = (Int(first_slot) + vis) % Int(window)
    var src_off = slot * Int(row_len)
    var dst_off = vis * Int(row_len)
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=dst_off + i] = src[unsafe_offset=src_off + i]
        i += _KV_BLOCK


def kv_row_copy_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row between two resident buffers at explicit
    offsets (the checkpoint snapshot/restore copy; the
    scatter/gather pair above each pin one side to offset 0,
    which a snapshot buffer shared by many slots cannot).
    Threads stride the row, same shape as the pair."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_BLOCK


def kv_batch_scatter_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row between a resident batch buffer and its
    slot in a resident KV buffer, both at explicit
    offsets: the batched twin of kv_scatter_kernel (which
    carries no source offset, because the per-row path's
    K/V buffers hold exactly one row). Threads stride the
    row, same shape. (Moved here from model/
    gpu_layer_batch.mojo in the card stage of Pathways
    Stage 1: the scatter is the cache's own data movement,
    issued by DeviceKvCache.scatter_row_at_slot /
    scatter_batch_planned below; gpu_layer_batch re-exports
    the name for its remaining importers.)"""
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
    instead. (Moved here with kv_batch_scatter_kernel;
    see its note.)"""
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
    one-launch rows scatter may carry. Pure; host-tested.
    (Moved here with the scatter kernels.) Cycle-3 fix
    G057 (seat S5-12): no emit_span_oneshot here - this
    pure predicate runs per layer per batched append, and
    the oneshot pays a getenv (and, with OTEL on, a
    synchronous HTTP POST) per call."""
    if len(slots) == 0:
        return False
    for i in range(len(slots)):
        if slots[i] != slots[0] + i:
            return False
    return True

