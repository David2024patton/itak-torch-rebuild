# device_kv_fp8_kernels.mojo - The device kernels of the FP8 device KV store
# telemetry: these are device kernels; they cannot emit
# host-side spans. telemetry for the operations they
# serve is emitted by the host store and launchers that
# enqueue them (device_kv_fp8.mojo, cycle-2 fix G078).
# (split from device_kv_fp8.mojo, cycle-2 fix G061: one feature per module, no
# behavior change). device_kv_fp8.mojo re-exports every name so existing
# imports keep working.

from std.memory import stack_allocation
from max.gpu import (
    barrier,
    block_idx,
    thread_idx,
)
from max.gpu.memory import AddressSpace
from gpu.device_kv import (
    kv_row_copy_kernel,
    kv_visible_slot,
)
from kv.cache_fp8 import (
    f32_to_fp8_code,
    fp8_block_scale,
    fp8_code_to_f32,
)
comptime _KV_FP8_BLOCK = 256


# ---------------------------------------------------------------------------
# Kernels: conversion at the boundary. The narrowing
# scatter is one block per KV head (the scale layout's
# block): the block reduces its head's finite max
# through shared memory, thread 0 derives and stores
# the scale, and every thread encodes its elements
# with the host codec's own functions.
# ---------------------------------------------------------------------------


def _fp8_finite_mag(x: Float32) -> Float32:
    """|x| for finite x, else 0: the host codec's
    block-max rule (kv.cache_fp8.fp8_block_max_abs)
    stated on raw bits, so a NaN or an infinity never
    sets its block's scale on device either."""
    var cell = stack_allocation[
        1, Float32, address_space=AddressSpace.LOCAL
    ]()
    cell[unsafe_offset=0] = x
    var mag = cell.unsafe_bitcast[UInt32]()[unsafe_offset=0] & UInt32(
        0x7FFFFFFF
    )
    if mag >= UInt32(0x7F800000):
        return Float32(0.0)
    return x if x >= 0 else -x


def _scatter_one_head_fp8(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    head_dim: Int,
    src_base: Int,
    dst_base: Int,
    scale_idx: Int,
):
    """Narrow one head block of head_dim f32 elements
    at src_base into codes at dst_base, storing the
    block's scale at scales[scale_idx]. One thread
    block per head block; threads stride the block,
    reduce the finite max through shared memory, and
    encode with kv.cache_fp8's codec functions."""
    var tid = Int(thread_idx.x)
    var shared = stack_allocation[
        _KV_FP8_BLOCK, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = Float32(0.0)
    var j = tid
    while j < head_dim:
        var m = _fp8_finite_mag(src[unsafe_offset=src_base + j])
        if m > acc:
            acc = m
        j += _KV_FP8_BLOCK
    shared[unsafe_offset=tid] = acc
    barrier()
    var stride = _KV_FP8_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var other = shared[unsafe_offset=tid + stride]
            if other > shared[unsafe_offset=tid]:
                shared[unsafe_offset=tid] = other
        barrier()
        stride //= 2
    if tid == 0:
        var scale = fp8_block_scale(shared[unsafe_offset=0])
        scales[unsafe_offset=scale_idx] = scale
        shared[unsafe_offset=0] = scale
    barrier()
    var scale = shared[unsafe_offset=0]
    j = tid
    while j < head_dim:
        codes[unsafe_offset=dst_base + j] = f32_to_fp8_code(
            src[unsafe_offset=src_base + j], scale
        )
        j += _KV_FP8_BLOCK


def kv_scatter_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    head_dim: Int32,
    dst_offset: Int32,
    dst_scale_offset: Int32,
    src_offset: Int32,
):
    """One f32 row into its FP8 slot, narrowing at
    write: block h narrows head h of the row (grid is
    one block per KV head)."""
    var head = Int(block_idx.x)
    var hd = Int(head_dim)
    _scatter_one_head_fp8(
        codes,
        scales,
        src,
        hd,
        Int(src_offset) + head * hd,
        Int(dst_offset) + head * hd,
        Int(dst_scale_offset) + head,
    )


def kv_scatter_rows_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    num_heads: Int32,
    base_slot: Int32,
):
    """Every row of a resident f32 batch buffer into
    consecutive FP8 slots in ONE launch (the wave-7
    rows shape, narrowing at write): the grid is one
    block per (row, head) pair, block b carrying head
    b % num_heads of row b // num_heads to slot
    base_slot + row. Bit-identical to the per-row
    launches it replaces whenever the batch's slots
    are the consecutive run (the host plan guarantees
    that shape before this launch is chosen)."""
    var b = Int(block_idx.x)
    var heads = Int(num_heads)
    var r = b // heads
    var head = b % heads
    var row = Int(row_len)
    var hd = Int(head_dim)
    _scatter_one_head_fp8(
        codes,
        scales,
        src,
        hd,
        r * row + head * hd,
        (Int(base_slot) + r) * row + head * hd,
        (Int(base_slot) + r) * heads + head,
    )


def kv_gather_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    src_offset: Int32,
    src_scale_offset: Int32,
):
    """One FP8 slot out into an f32 staging buffer,
    widening at read: each element widens under its
    own head's scale (element i's scale index is
    i // head_dim, the layout's read seam)."""
    var hd = Int(head_dim)
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        var scale = scales[
            unsafe_offset=Int(src_scale_offset) + i // hd
        ]
        dst[unsafe_offset=i] = fp8_code_to_f32(
            codes[unsafe_offset=Int(src_offset) + i], scale
        )
        i += _KV_FP8_BLOCK


def kv_visible_gather_fp8_kernel(
    codes: Pointer[UInt8, MutAnyOrigin],
    scales: Pointer[Float32, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    head_dim: Int32,
    scales_per_row: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather WITH widening: one block
    per visible row; block i widens storage row
    kv_visible_slot(first_visible, i) into f32 output
    row i, so dst is the layer's visible rows in
    absolute-position order as f32, the exact layout
    the f32 attention kernels consume. window is the
    layer's ring size, or 0 for a global layer."""
    var vis = Int(block_idx.x)
    var slot: Int
    if Int(window) == 0:
        slot = Int(first_slot) + vis
    else:
        slot = (Int(first_slot) + vis) % Int(window)
    var row = Int(row_len)
    var hd = Int(head_dim)
    var src_off = slot * row
    var src_scale_off = slot * Int(scales_per_row)
    var dst_off = vis * row
    var i = Int(thread_idx.x)
    while i < row:
        var scale = scales[unsafe_offset=src_scale_off + i // hd]
        dst[unsafe_offset=dst_off + i] = fp8_code_to_f32(
            codes[unsafe_offset=src_off + i], scale
        )
        i += _KV_FP8_BLOCK


def kv_row_copy_u8_kernel(
    dst: Pointer[UInt8, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One row of FP8 codes between two resident
    buffers at explicit offsets (the checkpoint
    snapshot/restore copy: no conversion, snapshots
    hold the stored codes; the scales ride the f32
    row copy, gpu.device_kv.kv_row_copy_kernel)."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_FP8_BLOCK




