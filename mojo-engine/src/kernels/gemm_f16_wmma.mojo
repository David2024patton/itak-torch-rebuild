# gemm_f16_wmma.mojo - the wide-tile WMMA GEMM over a
# pre-dequantized F16 weight buffer (Beat-It Wave 1,
# mojo-engine/src/kernels/).
#
# The consumer half of kernels/dequant_f16.mojo: where
# the Wave W1 kernels (kernels/gemm_wmma_wide.mojo)
# dequantize every weight element inside the GEMM, once
# per 32-row batch tile, this kernel reads the slot's
# weights from a plain row-major F16 buffer that the
# dequant pass filled ONCE for the whole GEMM call. The
# 2026-12-01 diagnosis (bench/mojo-engine-beat-it-
# prefill-2026-12-01.md) convicted that in-kernel
# dequant: the prefill GEMM family ran at ~5.2 TFLOP/s
# effective, FFN projections taking 62 percent of layer
# time at batch 512.
#
# Tile shape, launch geometry, fragment maps, and
# accumulation are the W1 wide kernel's, unchanged: one
# 128-thread workgroup per 32x32 output tile, four
# wavefronts on the four 16x16 sub-tiles, per K-step the
# workgroup stages the 32x16 activation block and the
# 16x32 weight block into four 16x16 F16 LDS tiles,
# f16 operands, f32 accumulation in K order. The staged
# weight VALUES are bit-identical to W1's (the dequant
# pass writes exactly the f16 operands W1's staging
# computes; kernels/dequant_f16.mojo states the
# identity), so the product is the W1 product; only the
# staging source differs.
#
# ONE deliberate staging difference from W1: the weight
# staging assigns consecutive threads to consecutive K
# columns of one output row (b_k = j % 16 fastest), so a
# warp's global loads are consecutive F16 addresses.
# W1's assignment (output row fastest) strides a warp
# across 16 weight rows, which cost nothing when the
# load was a dequant gather but wastes sectors on a
# plain buffer. The LDS slot each element lands in is
# unchanged ([k][out] at b_k * 16 + b_out); only the
# thread-to-element assignment moved.
#
# Correctness bar: the CPU mirror below runs the same
# arithmetic (f16-rounded operands, f32 accumulation in
# K order) and the host tests hold it EXACTLY against
# the F2 WMMA mirrors fed through the dequant mirrors -
# the operand identity makes the products the same
# sequential sum. Device-vs-mirror agreement is the
# card window's server proof (tests/server_proof_wmma_
# f16.mojo). The Trap 2 gate (tests/wmma_disasm_gate.sh)
# enqueues this kernel alongside F2's and W1's and
# counts its v_wmma_* opcodes; zero fails the suite.
#
# Named refusals: gemm_f16_wmma_bad_shape (non-positive
# dims, cols not a multiple of the 16-wide K tile,
# operand length mismatches). The layer dispatch
# refuses uncovered slots by name before launch
# (gpu_layer_prefill_dequant_f16_unsupported, src/model/
# gpu_layer_batch.mojo).
# Diag seam: phase `gemm.f16.wmma`, via src/diag.mojo.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.compute.arch.mma_amd_rdna import (
    load_matrix_a_amd_rdna16x16x16,
    load_matrix_b_amd_rdna16x16x16,
)
from max.gpu.compute.mma import mma
from std.memory import stack_allocation

from diag import log_debug
from kernels.gemm_wmma import (
    WMMA_TILE,
    WMMA_THREADS,
    WMMA_ACC_ELEMS,
    wmma_c_row,
    wmma_c_col,
    _round_f16,
)
from kernels.gemm_wmma_wide import (
    WMMA_WIDE_TILE_M,
    WMMA_WIDE_TILE_N,
    WMMA_WIDE_THREADS,
    wmma_wide_grid,
    wmma_wide_wave_m,
    wmma_wide_wave_n,
)


# ---- pure shape helpers (VM-testable, no device) -------------


def check_gemm_f16_dims(
    name: String, batch: Int, rows: Int, cols: Int
) raises:
    """The dims every F16 WMMA shape shares: all
    positive, and cols a multiple of the 16-wide K
    tile."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gemm_f16_wmma_bad_shape: "
            + name
            + " got batch/rows/cols "
            + String(batch)
            + "/"
            + String(rows)
            + "/"
            + String(cols)
            + ", all must be positive"
        )
    if cols % WMMA_TILE != 0:
        raise Error(
            "gemm_f16_wmma_bad_shape: "
            + name
            + " cols must be a multiple of the WMMA K tile "
            + String(WMMA_TILE)
            + ", got "
            + String(cols)
        )


# ---- CPU mirror (host reference) ------------------------------


def f16_gemm_wmma_cpu(
    w16: List[Float32], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Wide-tile F16 WMMA mirror on the host: w16 holds
    the pre-dequantized weights as f16-rounded values in
    row-major [rows][cols] order (the dequant mirrors'
    output read as Float32); activations are f16-rounded
    here, exactly as the kernel's staging rounds them;
    accumulation is f32 in K order, the kernel's order."""
    check_gemm_f16_dims("f16_gemm_wmma", batch, rows, cols)
    if len(w16) != rows * cols:
        raise Error(
            "gemm_f16_wmma_bad_shape: f16_gemm_wmma weight buffer has "
            + String(len(w16))
            + " elements, expected rows*cols "
            + String(rows * cols)
        )
    if len(x) != batch * cols:
        raise Error(
            "gemm_f16_wmma_bad_shape: f16_gemm_wmma input has "
            + String(len(x))
            + " f32, expected batch*cols "
            + String(batch * cols)
        )
    var y = List[Float32](capacity=batch * rows)
    y.resize(batch * rows, Float32(0.0))
    for b in range(batch):
        for r in range(rows):
            var acc = Float32(0.0)
            for c in range(cols):
                acc += w16[r * cols + c] * _round_f16(x[b * cols + c])
            y[b * rows + r] = acc
    _ = log_debug(
        "gemm.f16.wmma",
        "mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return y^


# ---- device kernel --------------------------------------------
#
# The W1 wide kernel with the weight staging reading a
# plain F16 buffer (see the header for the one staging
# assignment difference). Partial tiles: out-of-range
# batch rows / output rows stage zeros and their stores
# are suppressed, so any positive batch/rows works
# (cols must be a multiple of the K tile, checked
# host-side).


def f16_gemm_wmma_wide_kernel(
    w16: Pointer[Float16, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_WIDE_TILE_M - 1) // WMMA_WIDE_TILE_M
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_WIDE_TILE_N
    var b0 = (idx % batch_tiles) * WMMA_WIDE_TILE_M
    var tid = Int(thread_idx.x)
    var wave = tid // WMMA_THREADS
    var lane_tid = tid % WMMA_THREADS
    var wm = wmma_wide_wave_m(wave)
    var wn = wmma_wide_wave_n(wave)
    var lds_a0 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a1 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b0 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b1 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        for i in range(tid, 2 * WMMA_TILE * WMMA_TILE, WMMA_WIDE_THREADS):
            var half = i // (WMMA_TILE * WMMA_TILE)
            var j = i % (WMMA_TILE * WMMA_TILE)
            var a_row = j // WMMA_TILE
            var a_col = j % WMMA_TILE
            var v = Float32(0.0)
            var grow = b0 + half * WMMA_TILE + a_row
            if grow < Int(batch):
                v = x[unsafe_offset=grow * Int(cols) + k0 + a_col]
            if half == 0:
                lds_a0[unsafe_offset=j] = v.cast[DType.float16]()
            else:
                lds_a1[unsafe_offset=j] = v.cast[DType.float16]()
            # Weight staging: consecutive threads take
            # consecutive K columns of one output row
            # (header note); the LDS slot is [k][out].
            var b_out = j // WMMA_TILE
            var b_k = j % WMMA_TILE
            var orow = row0 + half * WMMA_TILE + b_out
            if orow < Int(rows):
                var wv = w16[unsafe_offset=orow * Int(cols) + k0 + b_k]
                if half == 0:
                    lds_b0[unsafe_offset=b_k * WMMA_TILE + b_out] = wv
                else:
                    lds_b1[unsafe_offset=b_k * WMMA_TILE + b_out] = wv
            else:
                if half == 0:
                    lds_b0[unsafe_offset=b_k * WMMA_TILE + b_out] = Float16(
                        0.0
                    )
                else:
                    lds_b1[unsafe_offset=b_k * WMMA_TILE + b_out] = Float16(
                        0.0
                    )
        barrier()
        var a_tile = lds_a0
        if wm == 1:
            a_tile = lds_a1
        var b_tile = lds_b0
        if wn == 1:
            b_tile = lds_b1
        var afrag = load_matrix_a_amd_rdna16x16x16(
            a_tile.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            b_tile.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(lane_tid)
    var out_row = row0 + wn * WMMA_TILE + lane
    if out_row < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wm * WMMA_TILE + wmma_c_row(ele, lane_tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + out_row] = acc[ele]
