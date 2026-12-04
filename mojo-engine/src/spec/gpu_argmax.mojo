# gpu_argmax.mojo - Wave P2: per-row argmax ON DEVICE
# for the speculative paths.
#
# The greedy correction walk consumes exactly one thing
# from each logits row: its argmax (spec_argmax_row,
# lowest id on ties). The GPU-SPEC path nevertheless
# downloaded every logits row to the host to compute it:
# [16][vocab] floats (~12.9 MB at Glimmer's vocab) per
# draft propose and [T][vocab] per target verify, each
# download a full queue synchronize. This module computes
# the argmax where the logits already live and downloads
# one Int32 per row instead.
#
# SEMANTICS ARE spec_argmax_row's, EXACTLY, including its
# NaN edges - the speculative stream's token identity
# depends on it:
#   - ties break to the lowest token id;
#   - a NaN at row position 0 poisons the row (the host
#     scan's best starts there and nothing is ever > NaN,
#     so the answer is 0);
#   - a NaN at any later position never wins (it is never
#     > the running best).
# The combine (argmax_better) encodes those rules as a
# total order over (value, index) pairs: a NaN whose
# index is not 0 always loses; a NaN at index 0 always
# wins; otherwise the greater value wins and equal values
# break to the smaller index. A total order folds to the
# same winner under ANY grouping, which is what makes the
# kernel's tree reduction equal to the host's sequential
# scan; the host fold below mirrors the kernel's grouping
# and the host tests assert fold == spec_argmax_row on
# adversarial rows (ties, NaN at 0, NaN mid-row, -inf) at
# several strides.
#
# Refusals: spec_argmax_bad_shape (non-positive rows /
# row_len, or a host row outside the logits list).
# Diag: spec.gpu_argmax events.

from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from max.gpu.memory import AddressSpace
from std.memory import stack_allocation

from diag import log_debug
from telemetry import emit_span_oneshot
from gpu.context import GpuRuntime

comptime ARGMAX_THREADS = 256


def argmax_better(
    av: Float32, ai: Int, bv: Float32, bi: Int
) -> Tuple[Float32, Int]:
    """The better of two (value, index) candidates under
    spec_argmax_row's rules (see the module header): a
    non-zero-index NaN always loses, an index-0 NaN always
    wins, greater value wins, ties break to the smaller
    index. Pure; the kernel and the host fold share it."""
    if ai != 0 and av != av:
        return (bv, bi)
    if bi != 0 and bv != bv:
        return (av, ai)
    if bv > av:
        return (bv, bi)
    if av > bv:
        return (av, ai)
    if ai < bi:
        return (av, ai)
    return (bv, bi)


def row_argmax_grouped(
    x: List[Float32], start: Int, row_len: Int, stride: Int
) raises -> Int:
    """One row's argmax by the kernel's grouping: `stride`
    strided partial folds (partial t takes elements t,
    t + stride, ...) combined in partial order with
    argmax_better. Must equal spec_argmax_row for every
    stride; the host tests assert that."""
    if row_len <= 0 or stride <= 0:
        raise Error(
            "spec_argmax_bad_shape: grouped argmax needs"
            " positive row_len and stride, got "
            + String(row_len)
            + " / "
            + String(stride)
        )
    if start < 0 or start + row_len > len(x):
        raise Error(
            "spec_argmax_bad_shape: row ["
            + String(start)
            + ", "
            + String(start + row_len)
            + ") outside the logits list of "
            + String(len(x))
        )
    var best_val = Float32(0.0)
    var best_idx = -1
    for t in range(stride):
        var pv = Float32(0.0)
        var pi = -1
        var i = t
        while i < row_len:
            var v = x[start + i]
            if pi < 0:
                pv = v
                pi = i
            else:
                var got = argmax_better(pv, pi, v, i)
                pv = got[0]
                pi = got[1]
            i += stride
        if pi >= 0:
            if best_idx < 0:
                best_val = pv
                best_idx = pi
            else:
                var got = argmax_better(best_val, best_idx, pv, pi)
                best_val = got[0]
                best_idx = got[1]
    return best_idx


def row_argmax_fold(
    x: List[Float32], rows: Int, row_len: Int
) raises -> List[Int]:
    """Every row's argmax at the kernel's own grouping
    (ARGMAX_THREADS partials): the host twin of
    row_argmax_device, row for row."""
    if rows <= 0 or row_len <= 0:
        raise Error(
            "spec_argmax_bad_shape: argmax fold needs"
            " positive rows and row_len, got "
            + String(rows)
            + " / "
            + String(row_len)
        )
    if len(x) != rows * row_len:
        raise Error(
            "spec_argmax_bad_shape: argmax fold input has "
            + String(len(x))
            + " elements, expected rows * row_len = "
            + String(rows * row_len)
        )
    var out = List[Int](capacity=rows)
    for r in range(rows):
        out.append(row_argmax_grouped(x, r * row_len, row_len, ARGMAX_THREADS))
    return out^


def row_argmax_kernel(
    x: Pointer[Float32, MutAnyOrigin],
    out_idx: Pointer[Int32, MutAnyOrigin],
    row_len: Int32,
):
    # One workgroup per row. Each thread folds its strided
    # elements with argmax_better, then a shared-memory
    # tree folds the per-thread winners with the same
    # combine (empty threads carry index -1 and always
    # yield). The combine is a total order, so the tree's
    # winner is the sequential scan's winner.
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var base = row * Int(row_len)
    var best_val = Float32(0.0)
    var best_idx = -1
    var i = tid
    while i < Int(row_len):
        var v = x[unsafe_offset=base + i]
        if best_idx < 0:
            best_val = v
            best_idx = i
        else:
            var got = argmax_better(best_val, best_idx, v, i)
            best_val = got[0]
            best_idx = got[1]
        i += ARGMAX_THREADS
    var svals = stack_allocation[
        ARGMAX_THREADS, Float32, address_space=AddressSpace.SHARED
    ]()
    var sidx = stack_allocation[
        ARGMAX_THREADS, Int32, address_space=AddressSpace.SHARED
    ]()
    svals[unsafe_offset=tid] = best_val
    sidx[unsafe_offset=tid] = Int32(best_idx)
    barrier()
    var stride = ARGMAX_THREADS // 2
    while stride > 0:
        if tid < stride:
            var ai = Int(sidx[unsafe_offset=tid])
            var bi = Int(sidx[unsafe_offset=tid + stride])
            if ai < 0:
                svals[unsafe_offset=tid] = svals[unsafe_offset=tid + stride]
                sidx[unsafe_offset=tid] = Int32(bi)
            elif bi >= 0:
                var got = argmax_better(
                    svals[unsafe_offset=tid],
                    ai,
                    svals[unsafe_offset=tid + stride],
                    bi,
                )
                svals[unsafe_offset=tid] = got[0]
                sidx[unsafe_offset=tid] = Int32(got[1])
        barrier()
        stride //= 2
    if tid == 0:
        out_idx[unsafe_offset=row] = sidx[unsafe_offset=0]


def row_argmax_device(
    mut rt: GpuRuntime,
    x_buf: DeviceBuffer[DType.float32],
    rows: Int,
    row_len: Int,
) raises -> List[Int]:
    """The argmax of every row of a resident [rows]
    [row_len] logits buffer, as host ints: one kernel
    launch and one Int32-per-row download (the download
    this module exists to shrink). The caller keeps
    owning x_buf."""
    if rows <= 0 or row_len <= 0:
        raise Error(
            "spec_argmax_bad_shape: device argmax needs"
            " positive rows and row_len, got "
            + String(rows)
            + " / "
            + String(row_len)
        )
    var out_dev = rt.ctx.enqueue_create_buffer[DType.int32](rows)
    rt.ctx.enqueue_function[row_argmax_kernel](
        x_buf,
        out_dev,
        Int32(row_len),
        grid_dim=rows,
        block_dim=ARGMAX_THREADS,
    )
    var host = rt.ctx.enqueue_create_host_buffer[DType.int32](rows)
    rt.ctx.enqueue_copy(src_buf=out_dev, dst_buf=host)
    rt.ctx.synchronize()
    var out = List[Int](capacity=rows)
    for i in range(rows):
        out.append(Int(host[i]))
    _ = emit_span_oneshot("row_argmax_device")
    _ = log_debug(
        "spec.gpu_argmax",
        "rows=" + String(rows) + " row_len=" + String(row_len),
    )
    return out^
