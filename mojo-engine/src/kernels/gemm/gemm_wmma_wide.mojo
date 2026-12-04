# gemm_wmma_wide.mojo - the wide-tile WMMA prefill GEMM
# variant (Wave W1, mojo-engine/src/kernels/).
#
# Why this module exists: the Wave F2 WMMA path
# (kernels/gemm_wmma.mojo) puts ONE wavefront on one 16x16
# output tile. Per K-step, that workgroup stages its 16
# activation rows and dequantizes its 16x16 weight tile;
# the next workgroup over (the next 16 output rows, same
# batch rows) stages the SAME activations again, and the
# workgroup below (same output rows, next batch tile)
# dequantizes the SAME weight tile again. At prefill
# batches (512 / 1,022 tokens) that re-staging is the
# dominant overhead the F2 card window measured around
# its +1.9% / +8.3% gains, and the F2 note's harvested
# design note (a) names the fix: a wider tile, multiple
# output tiles per workgroup sharing the staged tiles.
#
# The wide shape: ONE workgroup of FOUR wavefronts
# (128 threads) owns a 32x32 output tile: 32 batch rows
# against 32 output rows. Per K-step the workgroup stages
# the 32x16 activation block ONCE and the 16x32 weight
# block ONCE (dequantized in-kernel, exactly the F2
# element helpers), held as four 16x16 f16 LDS tiles:
# two A halves (batch rows 0-15 / 16-31) and two B halves
# (output rows 0-15 / 16-31, stored [k][out] as the WMMA
# B operand requires). Wavefront w computes the 16x16
# sub-tile (wm, wn) = (w // 2, w % 2): batch half wm,
# output half wn. Every staged A element feeds two WMMA
# ops (both output halves) and every staged B element
# feeds two (both batch halves), so the staging and
# dequant cost per output element halves against F2.
#
# LDS budget, shown: 4 tiles x 16x16 f16 x 2 bytes =
# 2,048 bytes per workgroup (wmma_wide_lds_bytes). The
# RDNA3 LDS is 64 KiB per compute unit, so LDS is not
# the occupancy limiter at this shape; the accumulator
# cost is unchanged from F2 (8 f32 per thread).
#
# Why four separate LDS tiles instead of one 32-wide
# tile plus loader offsets: every fragment load below
# keeps F2's exact proven call form (a pointer to one
# 16x16 tile, tile_row 0, tile_col 0, ldm 16). The
# (tile_row, tile_col) offset semantics of the MAX 26.7
# RDNA loaders are not recorded in this repo's compiler
# probes (the 2026-11-08 probe verified the signatures,
# not offset addressing), and this wave rests no
# correctness claim on an unrecorded semantic: each
# wavefront simply selects the A and B tile pointers of
# its sub-tile.
#
# Correctness bar: IDENTICAL to F2's, stated once for
# both modules. The wide path consumes the same
# f16-rounded operands (same dequant helpers, same
# activation rounding) and accumulates in f32, so the
# product it computes is the F2 product; only the device
# tiling differs. The CPU mirrors below therefore
# validate the wide shape rules and then run the F2
# mirrors: that delegation is the honest statement that
# the arithmetic is shared, and the host tests hold the
# wide mirrors against the Wave D GEMM CPU twins at the
# fp16 class (rel <= 5e-3) and against the F2 mirrors
# exactly. Device-vs-mirror agreement is the card
# window's server proof (tests/server_proof_wmma_wide
# .mojo, PENDING at this landing).
#
# NO WMMA CLAIM WITHOUT THE GATE: the Trap 2 gate
# (tests/wmma_disasm_gate.sh) enqueues these kernels in
# its probe alongside F2's and counts v_wmma_* opcodes
# per kernel sidecar; a wide kernel emitting zero fails
# the suite.
#
# Named refusals: gemm_wmma_wide_bad_shape (non-positive
# dims, cols not a multiple of the 16-wide K tile). The
# layer dispatch refuses uncovered shapes by name
# (gpu_layer_prefill_wmma_unsupported, src/model/
# gpu_layer_batch.mojo), including batches below one
# full wide batch tile; never a silent fallback.
# Diag seam: phase `gemm.wmma.wide`, via src/diag.mojo.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.compute.arch.mma_amd_rdna import (
    load_matrix_a_amd_rdna16x16x16,
    load_matrix_b_amd_rdna16x16x16,
)
from max.gpu.compute.mma import mma
from std.memory import stack_allocation

from diag import log_debug
from kernels.dequant.dequant import q6k_element_ptr, q5k_element_ptr
from kernels.dequant.dequant import q4k_element_ptr
from kernels.gemm.gemm_wmma import (
    WMMA_TILE,
    WMMA_THREADS,
    WMMA_ACC_ELEMS,
    SB_ELEMS,
    Q4_SB_BYTES,
    Q6_SB_BYTES,
    Q5_SB_BYTES,
    wmma_c_row,
    wmma_c_col,
    q4k_gemm_wmma_cpu,
    q6k_gemm_wmma_cpu,
    q5k_gemm_wmma_cpu,
)

comptime WMMA_WIDE_TILE_M = 32
comptime WMMA_WIDE_TILE_N = 32
comptime WMMA_WIDE_WAVES = 4
comptime WMMA_WIDE_THREADS = 128
# The smallest batch the wide dispatch serves: one full
# wide batch tile. Below it the F2 path (flag without
# wide) is the operator's route; the layer validator
# refuses smaller batches by name under the wide flag.
comptime WMMA_WIDE_MIN_BATCH = WMMA_WIDE_TILE_M


# ---- pure shape helpers (VM-testable, no device) -------------


def check_wmma_wide_dims(
    name: String, batch: Int, rows: Int, cols: Int
) raises:
    """The dims every wide WMMA shape shares: all
    positive, and cols a multiple of the 16-wide K tile
    (the super-block multiple is the mirrors' own check,
    inherited from the F2 mirrors)."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gemm_wmma_wide_bad_shape: "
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
            "gemm_wmma_wide_bad_shape: "
            + name
            + " cols must be a multiple of the WMMA K tile "
            + String(WMMA_TILE)
            + ", got "
            + String(cols)
        )


def wmma_wide_tiles(n: Int) raises -> Int:
    """32-wide tiles needed to cover n elements (partial
    final tiles are zero-filled by the kernels)."""
    if n <= 0:
        raise Error(
            "gemm_wmma_wide_bad_shape: tile count needs a positive"
            " length, got "
            + String(n)
        )
    return (n + WMMA_WIDE_TILE_M - 1) // WMMA_WIDE_TILE_M


def wmma_wide_grid(rows: Int, batch: Int) raises -> Int:
    """Workgroups for a wide WMMA launch: one 4-wavefront
    workgroup per (32 output rows) x (32 batch rows) tile
    pair."""
    return wmma_wide_tiles(rows) * wmma_wide_tiles(batch)


def wmma_wide_lds_bytes() -> Int:
    """Shared-memory bytes staged per workgroup per
    K-step: four 16x16 f16 tiles (two A halves, two B
    halves)."""
    return 4 * WMMA_TILE * WMMA_TILE * 2


def wmma_wide_wave_m(wave: Int) -> Int:
    """Batch half (0 or 1) of wavefront `wave`'s 16x16
    sub-tile inside the 32x32 wide tile."""
    return wave // 2


def wmma_wide_wave_n(wave: Int) -> Int:
    """Output half (0 or 1) of wavefront `wave`'s 16x16
    sub-tile inside the 32x32 wide tile."""
    return wave % 2


# ---- CPU mirrors (host reference for the wide math) ----------
#
# The wide tiling changes no arithmetic (see the header):
# each mirror validates the wide shape rules, then runs
# the F2 mirror, whose f16-rounded operands and f32
# accumulation are the arithmetic the wide device path
# performs. The host tests hold these mirrors against
# the F2 mirrors exactly and against the Wave D GEMM
# CPU twins at the fp16-class bar.


def q4k_gemm_wmma_wide_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q4_K wide WMMA mirror on the host."""
    check_wmma_wide_dims("q4k_gemm_wmma_wide", batch, rows, cols)
    _ = log_debug(
        "gemm.wmma.wide",
        "q4k mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return q4k_gemm_wmma_cpu(w, x, batch, rows, cols)


def q6k_gemm_wmma_wide_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q6_K wide WMMA mirror on the host."""
    check_wmma_wide_dims("q6k_gemm_wmma_wide", batch, rows, cols)
    _ = log_debug(
        "gemm.wmma.wide",
        "q6k mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return q6k_gemm_wmma_cpu(w, x, batch, rows, cols)


def q5k_gemm_wmma_wide_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q5_K wide WMMA mirror on the host."""
    check_wmma_wide_dims("q5k_gemm_wmma_wide", batch, rows, cols)
    _ = log_debug(
        "gemm.wmma.wide",
        "q5k mirror batch=" + String(batch) + " rows=" + String(rows),
    )
    return q5k_gemm_wmma_cpu(w, x, batch, rows, cols)


# ---- device kernels ------------------------------------------
#
# One workgroup (WMMA_WIDE_THREADS) per 32x32 output
# tile. Grid decomposes as idx = row_tile * batch_tiles
# + batch_tile, the F2 convention at the wide pitch.
# The three kernels share the tile walk; each stages its
# own shape's dequantized B halves. Partial tiles:
# out-of-range batch rows / output rows stage zeros and
# their stores are suppressed, so any positive
# batch/rows works (cols must be a multiple of the K
# tile, checked host-side).


def q4k_gemm_wmma_wide_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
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
    var row_bytes = (Int(cols) // SB_ELEMS) * Q4_SB_BYTES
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
            var b_k = j // WMMA_TILE
            var b_out = j % WMMA_TILE
            var wv = Float32(0.0)
            var orow = row0 + half * WMMA_TILE + b_out
            if orow < Int(rows):
                var col = k0 + b_k
                var base = orow * row_bytes
                var sb_off = base + (col >> 8) * Q4_SB_BYTES
                wv = q4k_element_ptr(w, sb_off, col & 255)
            if half == 0:
                lds_b0[unsafe_offset=j] = wv.cast[DType.float16]()
            else:
                lds_b1[unsafe_offset=j] = wv.cast[DType.float16]()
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


def q6k_gemm_wmma_wide_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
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
    var row_bytes = (Int(cols) // SB_ELEMS) * Q6_SB_BYTES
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
            var b_k = j // WMMA_TILE
            var b_out = j % WMMA_TILE
            var wv = Float32(0.0)
            var orow = row0 + half * WMMA_TILE + b_out
            if orow < Int(rows):
                var col = k0 + b_k
                var base = orow * row_bytes
                var sb_off = base + (col >> 8) * Q6_SB_BYTES
                wv = q6k_element_ptr(w, sb_off, col & 255)
            if half == 0:
                lds_b0[unsafe_offset=j] = wv.cast[DType.float16]()
            else:
                lds_b1[unsafe_offset=j] = wv.cast[DType.float16]()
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


def q5k_gemm_wmma_wide_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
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
    var row_bytes = (Int(cols) // SB_ELEMS) * Q5_SB_BYTES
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
            var b_k = j // WMMA_TILE
            var b_out = j % WMMA_TILE
            var wv = Float32(0.0)
            var orow = row0 + half * WMMA_TILE + b_out
            if orow < Int(rows):
                var col = k0 + b_k
                var base = orow * row_bytes
                var sb_off = base + (col >> 8) * Q5_SB_BYTES
                wv = q5k_element_ptr(w, sb_off, col & 255)
            if half == 0:
                lds_b0[unsafe_offset=j] = wv.cast[DType.float16]()
            else:
                lds_b1[unsafe_offset=j] = wv.cast[DType.float16]()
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
