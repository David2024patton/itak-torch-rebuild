# gemm_f16_wmma.mojo - the wide-tile WMMA GEMM over a
# pre-dequantized F16 weight buffer (Beat-It Wave 1,
# mojo-engine/src/kernels/).
#
# The consumer half of kernels/dequant_f16.mojo: where
# the Wave W1 kernels (kernels/gemm/gemm_wmma_wide.mojo)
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
# identity), so the operands are the W1 operands; the
# device product is the W1 product only up to the WMMA
# reduction order, under the same fp16-class bar
# (rel <= 5e-3) and the same PENDING card proof
# (tests/server_proof_wmma_f16.mojo) stated in
# gemm_wmma.mojo; only the staging source differs.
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
#
# Beat-It Wave 2 (2026-12-01) adds the BIG-tile sibling
# below (f16_gemm_wmma_big_kernel): a 128x64 output
# tile with vec4 staging loads. Beat-It Wave 4 adds the
# double-buffered staging schedule of that big kernel
# (f16_gemm_wmma_big_dbuf_kernel) at the end of this
# file. The wave-1 kernel's
# diagnosis (bench/mojo-engine-beat-it-prefill2-2026-
# 12-01.md) convicted the staging path, not the tensor
# math: with staging hoisted out of the K loop the wide
# kernel's WMMA work runs at ~118 TFLOP/s, while the
# full kernel reads 8.8 - so ~92 percent of its time is
# staging rounds. The big kernel stages each operand
# element once per 128-row batch tile (half the wide
# kernel's re-reads), feeds each staged element to 8
# WMMA per K step in its wavefront (vs 1), and loads
# global memory 4 elements at a time. It computes the
# same product: same f16 operands, same K-order f32
# accumulation, so the CPU mirror below serves both
# kernels unchanged.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.compute.arch.mma_amd_rdna import (
    load_matrix_a_amd_rdna16x16x16,
    load_matrix_b_amd_rdna16x16x16,
)
from max.gpu.compute.mma import mma
from std.memory import stack_allocation

from diag import log_debug
from kernels.gemm.gemm_wmma import (
    WMMA_TILE,
    WMMA_THREADS,
    WMMA_ACC_ELEMS,
    wmma_c_row,
    wmma_c_col,
    _round_f16,
)
from kernels.gemm.gemm_wmma_wide import (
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


# ---- Beat-It Wave 2: the big-tile F16 WMMA GEMM ----------------
#
# One 128-thread workgroup per 128x64 output tile (128
# batch rows x 64 output rows), K-tile 16. Each of the
# four wavefronts owns a 64x32 quadrant (4 row sub-tiles
# x 2 col sub-tiles = 8 WMMA per K step) over the staged
# 128x16 activation block and 16x64 weight block (eight
# + four 16x16 F16 LDS tiles, 6 KB total).
#
# Staging is vec4: A groups of 4 consecutive K columns
# in one batch row load as one f32x4; B groups of 4
# consecutive K columns in one output row load as one
# f16x4. Element offsets are multiples of 4 by
# construction (cols and the K offset are multiples of
# the 16-wide K tile), so the vector loads are aligned.
# The LDS layouts are the wide kernel's ([row][k] for
# A, [k][out] for B), one 16x16 tile per sub-block.
#
# Partial tiles: out-of-range batch rows / output rows
# stage zeros and their stores are suppressed, so any
# positive batch/rows works (cols must be a multiple
# of the K tile, checked host-side by the same
# check_gemm_f16_dims the wide kernel uses).

comptime WMMA_BIG_TILE_M = 128
comptime WMMA_BIG_TILE_N = 64
comptime WMMA_BIG_THREADS = 128


def wmma_big_tiles(n: Int, tile: Int) raises -> Int:
    """Tiles of `tile` needed to cover n elements
    (partial final tiles are zero-filled by the
    kernel)."""
    if n <= 0:
        raise Error(
            "gemm_f16_wmma_bad_shape: tile count needs a positive"
            " length, got "
            + String(n)
        )
    return (n + tile - 1) // tile


def wmma_big_grid(rows: Int, batch: Int) raises -> Int:
    """Workgroups for a big-tile WMMA launch: one
    4-wavefront workgroup per (64 output rows) x (128
    batch rows) tile pair."""
    return wmma_big_tiles(rows, WMMA_BIG_TILE_N) * wmma_big_tiles(
        batch, WMMA_BIG_TILE_M
    )


def wmma_big_lds_bytes() -> Int:
    """Shared-memory bytes staged per workgroup per
    K-step: twelve 16x16 f16 tiles (eight A row blocks,
    four B column blocks)."""
    return 12 * WMMA_TILE * WMMA_TILE * 2


def f16_gemm_wmma_big_cpu(
    w16: List[Float32], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Big-tile F16 WMMA mirror on the host: the tiling
    changes no arithmetic (same f16 operands, same
    K-order f32 accumulation as the wide kernel), so
    this validates the big shape rules and runs the
    shared mirror, exactly the wide mirrors' pattern
    over the F2 mirrors."""
    check_gemm_f16_dims("f16_gemm_wmma_big", batch, rows, cols)
    _ = log_debug(
        "gemm.f16.wmma",
        "big mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return f16_gemm_wmma_cpu(w16, x, batch, rows, cols)


def f16_gemm_wmma_big_kernel(
    w16: Pointer[Float16, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_BIG_TILE_M - 1) // WMMA_BIG_TILE_M
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_BIG_TILE_N
    var b0 = (idx % batch_tiles) * WMMA_BIG_TILE_M
    var tid = Int(thread_idx.x)
    var wave = tid // WMMA_THREADS
    var lane_tid = tid % WMMA_THREADS
    var wm = wave // 2
    var wn = wave % 2
    var cols_i = Int(cols)
    var batch_i = Int(batch)
    var rows_i = Int(rows)
    var lds_a0 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a1 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a2 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a3 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a4 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a5 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a6 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_a7 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b0 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b1 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b2 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b3 = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var a_p0 = lds_a0
    var a_p1 = lds_a1
    var a_p2 = lds_a2
    var a_p3 = lds_a3
    if wm == 1:
        a_p0 = lds_a4
        a_p1 = lds_a5
        a_p2 = lds_a6
        a_p3 = lds_a7
    var b_p0 = lds_b0
    var b_p1 = lds_b1
    if wn == 1:
        b_p0 = lds_b2
        b_p1 = lds_b3
    var acc00 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc01 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc10 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc11 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc20 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc21 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc30 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc31 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = cols_i // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        # A staging: 512 vec4 groups over the 128x16
        # activation block (4 consecutive K columns of
        # one batch row per group).
        for g in range(tid, 512, WMMA_BIG_THREADS):
            var a_row = g // 4
            var kbase = (g % 4) * 4
            var dst_a = lds_a0
            var aq = a_row // WMMA_TILE
            if aq == 1:
                dst_a = lds_a1
            elif aq == 2:
                dst_a = lds_a2
            elif aq == 3:
                dst_a = lds_a3
            elif aq == 4:
                dst_a = lds_a4
            elif aq == 5:
                dst_a = lds_a5
            elif aq == 6:
                dst_a = lds_a6
            elif aq == 7:
                dst_a = lds_a7
            var grow = b0 + a_row
            var v4 = SIMD[DType.float32, 4](0.0)
            if grow < batch_i:
                v4 = x.unsafe_load[width=4](grow * cols_i + k0 + kbase)
            var h4 = v4.cast[DType.float16]()
            var slot = (a_row % WMMA_TILE) * WMMA_TILE + kbase
            for j in range(4):
                dst_a[unsafe_offset=slot + j] = h4[j]
        # B staging: 256 vec4 groups over the 16x64
        # weight block (4 consecutive K columns of one
        # output row per group); the LDS slot is [k][out]
        # as in the wide kernel.
        for g in range(tid, 256, WMMA_BIG_THREADS):
            var b_out = g // 4
            var kbase = (g % 4) * 4
            var dst_b = lds_b0
            var bq = b_out // WMMA_TILE
            if bq == 1:
                dst_b = lds_b1
            elif bq == 2:
                dst_b = lds_b2
            elif bq == 3:
                dst_b = lds_b3
            var orow = row0 + b_out
            var w4 = SIMD[DType.float16, 4](0.0)
            if orow < rows_i:
                w4 = w16.unsafe_load[width=4](orow * cols_i + k0 + kbase)
            var out_in_tile = b_out % WMMA_TILE
            for j in range(4):
                dst_b[unsafe_offset=(kbase + j) * WMMA_TILE + out_in_tile] = w4[
                    j
                ]
        barrier()
        var af0 = load_matrix_a_amd_rdna16x16x16(
            a_p0.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var af1 = load_matrix_a_amd_rdna16x16x16(
            a_p1.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var af2 = load_matrix_a_amd_rdna16x16x16(
            a_p2.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var af3 = load_matrix_a_amd_rdna16x16x16(
            a_p3.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bf0 = load_matrix_b_amd_rdna16x16x16(
            b_p0.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bf1 = load_matrix_b_amd_rdna16x16x16(
            b_p1.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc00, af0, bf0, acc00)
        mma(acc01, af0, bf1, acc01)
        mma(acc10, af1, bf0, acc10)
        mma(acc11, af1, bf1, acc11)
        mma(acc20, af2, bf0, acc20)
        mma(acc21, af2, bf1, acc21)
        mma(acc30, af3, bf0, acc30)
        mma(acc31, af3, bf1, acc31)
        barrier()
    var lane = wmma_c_col(lane_tid)
    for j in range(2):
        var out_row = row0 + wn * 32 + j * WMMA_TILE + lane
        if out_row < rows_i:
            for i in range(4):
                for ele in range(WMMA_ACC_ELEMS):
                    var brow = (
                        b0
                        + wm * 64
                        + i * WMMA_TILE
                        + wmma_c_row(ele, lane_tid)
                    )
                    if brow < batch_i:
                        var val = acc00[ele]
                        if i == 0 and j == 1:
                            val = acc01[ele]
                        elif i == 1 and j == 0:
                            val = acc10[ele]
                        elif i == 1 and j == 1:
                            val = acc11[ele]
                        elif i == 2 and j == 0:
                            val = acc20[ele]
                        elif i == 2 and j == 1:
                            val = acc21[ele]
                        elif i == 3 and j == 0:
                            val = acc30[ele]
                        elif i == 3 and j == 1:
                            val = acc31[ele]
                        y[unsafe_offset=brow * rows_i + out_row] = val


# ---- Beat-It Wave 4: the double-buffered big-tile GEMM --------
#
# f16_gemm_wmma_big_dbuf_kernel: the wave-2 big kernel's
# geometry, operands, fragment map, and K-order f32
# accumulation, with the staging schedule rebuilt as a
# two-set ping-pong. The wave-2 diagnosis convicted the
# staging path (even at the big geometry, ~74 percent
# of the kernel's time is global-to-LDS staging rounds
# at the FFN gate shape), and wave 3 removed the
# dequant pass from the first-order terms, leaving the
# big kernel's staging as the largest single block in
# the layer. This kernel stages into TWO LDS buffer
# sets (24 tiles, 12 KB): the prologue stages K step 0
# into set 0; each K step then (a) issues the NEXT
# step's global loads into registers, (b) runs the
# current step's fragment loads and 8 WMMA out of the
# current set, (c) stores the held register loads into
# the alternate set, and (d) crosses ONE barrier, which
# separates both the alternate set's stores from their
# reads (the next step) and the current set's reads
# from their overwrite (two steps later). The next
# step's global loads are therefore in flight across
# the current step's whole WMMA block, instead of the
# workgroup paying a staging round and a barrier
# before every step's math (the big kernel pays two
# barriers per step; this one pays one).
#
# The schedule changes no arithmetic: the same f16
# operands (the wave-3 fast dequant output, untouched),
# the same staged values in the same per-set LDS slots,
# the same fragment loads, the same mma order per K
# step and the same K order, so the product is the big
# kernel's product bit for bit and the shared CPU
# mirror serves all three F16 GEMM kernels. Partial
# tiles stage zeros and suppress their stores exactly
# as the big kernel's do. The per-set LDS layout is
# the big kernel's ([row][k] for A, [k][out] for B,
# one 16x16 tile per sub-block); set s sits at element
# offset s * 2048 in the A allocation (8 tiles) and
# s * 1024 in the B allocation (4 tiles).
#
# Named refusals: the shared gemm_f16_wmma_bad_shape
# (check_gemm_f16_dims, host-side); the layer dispatch
# refuses uncovered slots by name before launch
# (gpu_layer_prefill_dequant_f16_dbuf_unsupported,
# src/model/gpu_layer_batch.mojo).
# Diag seam: phase `gemm.f16.wmma`, via src/diag.mojo.

comptime WMMA_BIG_DBUF_A_ELEMS = 2 * 8 * WMMA_TILE * WMMA_TILE
comptime WMMA_BIG_DBUF_B_ELEMS = 2 * 4 * WMMA_TILE * WMMA_TILE


def wmma_big_dbuf_lds_bytes() -> Int:
    """Shared-memory bytes staged per workgroup: two
    buffer sets of the big kernel's twelve 16x16 f16
    tiles (24 tiles total)."""
    return (WMMA_BIG_DBUF_A_ELEMS + WMMA_BIG_DBUF_B_ELEMS) * 2


def f16_gemm_wmma_big_dbuf_cpu(
    w16: List[Float32], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Double-buffered big-tile F16 WMMA mirror on the
    host: the ping-pong schedule changes no arithmetic
    (same f16 operands, same K-order f32 accumulation,
    same mma sequence per K step as the big kernel), so
    this validates the big shape rules under the dbuf
    name and runs the shared mirror, exactly the big
    mirror's pattern."""
    check_gemm_f16_dims("f16_gemm_wmma_big_dbuf", batch, rows, cols)
    _ = log_debug(
        "gemm.f16.wmma",
        "big dbuf mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return f16_gemm_wmma_cpu(w16, x, batch, rows, cols)


def f16_gemm_wmma_big_dbuf_kernel(
    w16: Pointer[Float16, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_BIG_TILE_M - 1) // WMMA_BIG_TILE_M
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_BIG_TILE_N
    var b0 = (idx % batch_tiles) * WMMA_BIG_TILE_M
    var tid = Int(thread_idx.x)
    var wave = tid // WMMA_THREADS
    var lane_tid = tid % WMMA_THREADS
    var wm = wave // 2
    var wn = wave % 2
    var cols_i = Int(cols)
    var batch_i = Int(batch)
    var rows_i = Int(rows)
    var lds_a = stack_allocation[
        WMMA_BIG_DBUF_A_ELEMS, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_BIG_DBUF_B_ELEMS, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc00 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc01 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc10 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc11 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc20 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc21 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc30 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var acc31 = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = cols_i // WMMA_TILE
    if k_steps > 0:
        # Prologue: stage K step 0 into set 0 (direct
        # global-to-LDS; the big kernel's staging loops
        # at set offset 0, over the single allocations).
        for g in range(tid, 512, WMMA_BIG_THREADS):
            var a_row = g // 4
            var kbase = (g % 4) * 4
            var grow = b0 + a_row
            var v4 = SIMD[DType.float32, 4](0.0)
            if grow < batch_i:
                v4 = x.unsafe_load[width=4](grow * cols_i + kbase)
            var h4 = v4.cast[DType.float16]()
            var slot = (
                (a_row // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                + (a_row % WMMA_TILE) * WMMA_TILE
                + kbase
            )
            for j in range(4):
                lds_a[unsafe_offset=slot + j] = h4[j]
        for g in range(tid, 256, WMMA_BIG_THREADS):
            var b_out = g // 4
            var kbase = (g % 4) * 4
            var orow = row0 + b_out
            var w4 = SIMD[DType.float16, 4](0.0)
            if orow < rows_i:
                w4 = w16.unsafe_load[width=4](orow * cols_i + kbase)
            var slot = (
                (b_out // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                + kbase * WMMA_TILE
                + (b_out % WMMA_TILE)
            )
            for j in range(4):
                lds_b[unsafe_offset=slot + j * WMMA_TILE] = w4[j]
        barrier()
        for ks in range(k_steps):
            var cur = ks % 2
            var nxt = 1 - cur
            var nk0 = (ks + 1) * WMMA_TILE
            var has_next = ks + 1 < k_steps
            # This thread's staging groups are fixed by
            # its id: A groups tid, tid+128, tid+256,
            # tid+384 (batch rows tid//4 + 32 per group,
            # one shared K base (tid % 4) * 4); B groups
            # tid, tid+128 (output rows likewise).
            var a_row0 = tid // 4
            var b_out0 = tid // 4
            var kbase = (tid % 4) * 4
            # Phase 1: issue the next step's global loads
            # into registers. They stay in flight across
            # phase 2's WMMA block; the stores land in
            # phase 3, after the math.
            var av0 = SIMD[DType.float32, 4](0.0)
            var av1 = SIMD[DType.float32, 4](0.0)
            var av2 = SIMD[DType.float32, 4](0.0)
            var av3 = SIMD[DType.float32, 4](0.0)
            var bv0 = SIMD[DType.float16, 4](0.0)
            var bv1 = SIMD[DType.float16, 4](0.0)
            if has_next:
                if b0 + a_row0 < batch_i:
                    av0 = x.unsafe_load[width=4](
                        (b0 + a_row0) * cols_i + nk0 + kbase
                    )
                if b0 + a_row0 + 32 < batch_i:
                    av1 = x.unsafe_load[width=4](
                        (b0 + a_row0 + 32) * cols_i + nk0 + kbase
                    )
                if b0 + a_row0 + 64 < batch_i:
                    av2 = x.unsafe_load[width=4](
                        (b0 + a_row0 + 64) * cols_i + nk0 + kbase
                    )
                if b0 + a_row0 + 96 < batch_i:
                    av3 = x.unsafe_load[width=4](
                        (b0 + a_row0 + 96) * cols_i + nk0 + kbase
                    )
                if row0 + b_out0 < rows_i:
                    bv0 = w16.unsafe_load[width=4](
                        (row0 + b_out0) * cols_i + nk0 + kbase
                    )
                if row0 + b_out0 + 32 < rows_i:
                    bv1 = w16.unsafe_load[width=4](
                        (row0 + b_out0 + 32) * cols_i + nk0 + kbase
                    )
            # Phase 2: the current step's math, out of
            # the current set (fragment offsets: A set
            # base cur * 2048 + this wavefront's four
            # tiles at wm * 1024; B set base cur * 1024 +
            # its two tiles at wn * 512).
            var a_base = cur * 2048 + wm * 1024
            var af0 = load_matrix_a_amd_rdna16x16x16(
                lds_a.unsafe_offset(a_base).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            var af1 = load_matrix_a_amd_rdna16x16x16(
                lds_a.unsafe_offset(a_base + 256).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            var af2 = load_matrix_a_amd_rdna16x16x16(
                lds_a.unsafe_offset(a_base + 512).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            var af3 = load_matrix_a_amd_rdna16x16x16(
                lds_a.unsafe_offset(a_base + 768).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            var b_base = cur * 1024 + wn * 512
            var bf0 = load_matrix_b_amd_rdna16x16x16(
                lds_b.unsafe_offset(b_base).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            var bf1 = load_matrix_b_amd_rdna16x16x16(
                lds_b.unsafe_offset(b_base + 256).unsafe_address_space_cast[
                    AddressSpace.GENERIC
                ](),
                0,
                0,
                WMMA_TILE,
            )
            mma(acc00, af0, bf0, acc00)
            mma(acc01, af0, bf1, acc01)
            mma(acc10, af1, bf0, acc10)
            mma(acc11, af1, bf1, acc11)
            mma(acc20, af2, bf0, acc20)
            mma(acc21, af2, bf1, acc21)
            mma(acc30, af3, bf0, acc30)
            mma(acc31, af3, bf1, acc31)
            # Phase 3: store the held loads into the
            # alternate set (the big kernel's LDS slots
            # at the set's base).
            if has_next:
                var na = nxt * 2048
                var h0 = av0.cast[DType.float16]()
                var s0 = (
                    na
                    + (a_row0 // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + (a_row0 % WMMA_TILE) * WMMA_TILE
                    + kbase
                )
                for j in range(4):
                    lds_a[unsafe_offset=s0 + j] = h0[j]
                var h1 = av1.cast[DType.float16]()
                var s1 = (
                    na
                    + ((a_row0 + 32) // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + ((a_row0 + 32) % WMMA_TILE) * WMMA_TILE
                    + kbase
                )
                for j in range(4):
                    lds_a[unsafe_offset=s1 + j] = h1[j]
                var h2 = av2.cast[DType.float16]()
                var s2 = (
                    na
                    + ((a_row0 + 64) // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + ((a_row0 + 64) % WMMA_TILE) * WMMA_TILE
                    + kbase
                )
                for j in range(4):
                    lds_a[unsafe_offset=s2 + j] = h2[j]
                var h3 = av3.cast[DType.float16]()
                var s3 = (
                    na
                    + ((a_row0 + 96) // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + ((a_row0 + 96) % WMMA_TILE) * WMMA_TILE
                    + kbase
                )
                for j in range(4):
                    lds_a[unsafe_offset=s3 + j] = h3[j]
                var nb = nxt * 1024
                var t0 = (
                    nb
                    + (b_out0 // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + kbase * WMMA_TILE
                    + (b_out0 % WMMA_TILE)
                )
                for j in range(4):
                    lds_b[unsafe_offset=t0 + j * WMMA_TILE] = bv0[j]
                var t1 = (
                    nb
                    + ((b_out0 + 32) // WMMA_TILE) * (WMMA_TILE * WMMA_TILE)
                    + kbase * WMMA_TILE
                    + ((b_out0 + 32) % WMMA_TILE)
                )
                for j in range(4):
                    lds_b[unsafe_offset=t1 + j * WMMA_TILE] = bv1[j]
            barrier()
    var lane = wmma_c_col(lane_tid)
    for j in range(2):
        var out_row = row0 + wn * 32 + j * WMMA_TILE + lane
        if out_row < rows_i:
            for i in range(4):
                for ele in range(WMMA_ACC_ELEMS):
                    var brow = (
                        b0
                        + wm * 64
                        + i * WMMA_TILE
                        + wmma_c_row(ele, lane_tid)
                    )
                    if brow < batch_i:
                        var val = acc00[ele]
                        if i == 0 and j == 1:
                            val = acc01[ele]
                        elif i == 1 and j == 0:
                            val = acc10[ele]
                        elif i == 1 and j == 1:
                            val = acc11[ele]
                        elif i == 2 and j == 0:
                            val = acc20[ele]
                        elif i == 2 and j == 1:
                            val = acc21[ele]
                        elif i == 3 and j == 0:
                            val = acc30[ele]
                        elif i == 3 and j == 1:
                            val = acc31[ele]
                        y[unsafe_offset=brow * rows_i + out_row] = val
