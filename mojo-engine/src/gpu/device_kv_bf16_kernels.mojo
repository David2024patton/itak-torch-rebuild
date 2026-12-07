# device_kv_bf16_kernels.mojo - The device kernels of the BF16 device KV store
# (split from device_kv_bf16.mojo, cycle-2 fix G061: one feature per module, no
# behavior change). device_kv_bf16.mojo re-exports every name so existing
# imports keep working.

from std.memory import stack_allocation

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from max.gpu.memory import AddressSpace
from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import (
    GpuRuntime,
    create_zero_f32,
)
from gpu.device_kv import kv_visible_slot
from kv.cache_bf16 import f32_to_bf16_bits
comptime _KV_BF16_BLOCK = 256
comptime _ZERO_BF16_BLOCK = 256


# ---------------------------------------------------------------------------
# Kernels: conversion at the boundary, one row between an
# f32 staging / resident buffer and its BF16 slot (or the
# reverse). One block, threads stride the row, the
# device_kv kernel shape.
# ---------------------------------------------------------------------------


def zero_bf16_kernel(buf: Pointer[BFloat16, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = BFloat16(0.0)


def create_zero_bf16(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.bfloat16]:
    """A zero-filled device bfloat16 buffer of n
    elements (gpu.context's create_zero_f32 shape)."""
    if n <= 0:
        raise Error(
            "gpu_copy_shape: zero bfloat16 buffer length must be"
            " positive, got "
            + String(n)
        )
    if n > 2147483647:
        raise Error(
            "gpu_copy_shape: zero bfloat16 buffer length exceeds the"
            " Int32 kernel-argument width, got "
            + String(n)
        )
    var dev = rt.ctx.enqueue_create_buffer[DType.bfloat16](n)
    var grid = (n + _ZERO_BF16_BLOCK - 1) // _ZERO_BF16_BLOCK
    rt.ctx.enqueue_function[zero_bf16_kernel](
        dev, Int32(n), grid_dim=grid, block_dim=_ZERO_BF16_BLOCK
    )
    _ = emit_span_oneshot("zero_bf16")
    _ = log_debug("gpu", "zero_bf16 elems=" + String(n))
    return dev^


def _bf16_from_bits(bits: UInt16) -> BFloat16:
    """The BFloat16 with the given bit pattern (the
    stack-cell bitcast, cache_fp8's _f32_from_bits
    pattern): the device scatter stores the host
    codec's pattern bit for bit (cycle-3 critic fix
    G021, S2-F1)."""
    var cell = stack_allocation[
        1, UInt16, address_space=AddressSpace.LOCAL
    ]()
    cell[unsafe_offset=0] = bits
    return cell.unsafe_bitcast[BFloat16]()[unsafe_offset=0]


def kv_scatter_bf16_kernel(
    dst: Pointer[BFloat16, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One f32 row into its BF16 slot, narrowing
    through the host bit codec (kv.cache_bf16's
    f32_to_bf16_bits) at write, so a low-payload NaN
    stores the codec's quiet NaN and never an infinity
    (cycle-3 critic fix G021, S2-F1)."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = _bf16_from_bits(
            f32_to_bf16_bits(src[unsafe_offset=Int(src_offset) + i])
        )
        i += _KV_BF16_BLOCK


def kv_scatter_rows_bf16_kernel(
    dst: Pointer[BFloat16, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    base_slot: Int32,
):
    """Every row of a resident f32 batch buffer into
    consecutive BF16 slots in ONE launch (the wave-7
    rows kernel's shape, narrowing at write): block b
    carries row b to slot base_slot + b. Bit-identical
    to the per-row launches it replaces whenever the
    batch's slots are the consecutive run (the host
    plan guarantees that shape before this launch is
    chosen)."""
    var b = Int(block_idx.x)
    var row = Int(row_len)
    var dst_offset = (Int(base_slot) + b) * row
    var src_offset = b * row
    var i = Int(thread_idx.x)
    while i < row:
        dst[unsafe_offset=dst_offset + i] = _bf16_from_bits(
            f32_to_bf16_bits(src[unsafe_offset=src_offset + i])
        )
        i += _KV_BF16_BLOCK


def kv_gather_bf16_kernel(
    src: Pointer[BFloat16, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    src_offset: Int32,
):
    """One BF16 slot out into an f32 staging buffer,
    widening at read (cast-on-read)."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=i] = src[
            unsafe_offset=Int(src_offset) + i
        ].cast[DType.float32]()
        i += _KV_BF16_BLOCK


def kv_visible_gather_bf16_kernel(
    src: Pointer[BFloat16, MutAnyOrigin],
    dst: Pointer[Float32, MutAnyOrigin],
    row_len: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather WITH widening: one block per
    visible row; block i widens storage row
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
    var src_off = slot * Int(row_len)
    var dst_off = vis * Int(row_len)
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=dst_off + i] = src[
            unsafe_offset=src_off + i
        ].cast[DType.float32]()
        i += _KV_BF16_BLOCK


def kv_visible_gather_native_bf16_kernel(
    src: Pointer[BFloat16, MutAnyOrigin],
    dst: Pointer[BFloat16, MutAnyOrigin],
    row_len: Int32,
    first_slot: Int32,
    window: Int32,
):
    """Visible-order gather WITHOUT widening (Half B):
    one block per visible row; block i copies storage
    row kv_visible_slot(first_visible, i) into BF16
    output row i, bit for bit - the stored values move,
    no value changes. The output is the upstream
    attention route's operand: the layer's visible rows
    in absolute-position order, still BF16. window is
    the layer's ring size, or 0 for a global layer."""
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
        dst[unsafe_offset=dst_off + i] = src[
            unsafe_offset=src_off + i
        ]
        i += _KV_BF16_BLOCK


def kv_row_copy_bf16_kernel(
    dst: Pointer[BFloat16, MutAnyOrigin],
    src: Pointer[BFloat16, MutAnyOrigin],
    row_len: Int32,
    dst_offset: Int32,
    src_offset: Int32,
):
    """One BF16 row between two resident BF16 buffers at
    explicit offsets (the checkpoint snapshot/restore
    copy: no conversion, snapshots hold the stored
    bits)."""
    var i = Int(thread_idx.x)
    while i < Int(row_len):
        dst[unsafe_offset=Int(dst_offset) + i] = src[
            unsafe_offset=Int(src_offset) + i
        ]
        i += _KV_BF16_BLOCK


