# gemm_wmma.mojo - the WMMA prefill GEMM path (Wave F2,
# mojo-engine/src/kernels/).
#
# Why this module exists: the Wave D batched GEMM (kernels/
# gemm.mojo) multiplies the prompt batch against the resident
# quantized weights with scalar f32 math per element. This
# module is the same product computed on the gfx1100 WMMA
# (Wave Matrix Multiply Accumulate) units: RDNA3
# v_wmma_f32_16x16x16_f16 instructions, one 16x16x16 tile per
# instruction, f16 inputs, f32 accumulation. It serves ONLY
# the batched prefill projections, behind the config flag
# MOJO_ENGINE_PREFILL_WMMA (default off; see
# src/config/prefill.mojo
# and the dispatch in src/model/gpu_layer_batch/). Decode
# is untouched (GEMV family), and with the flag off the
# prefill launches are launch-for-launch the Wave D tree.
#
# Layouts: identical to kernels/gemm/gemm.mojo. X is flat
# row-major [batch][cols], W is the slot's raw quantized
# storage ([rows][cols], super-blocks inline), Y is flat
# row-major [batch][rows]. One workgroup is ONE wavefront
# (32 threads) owning one 16x16 output tile: 16 batch rows
# against 16 output rows. The K axis walks in 16-wide steps;
# per step the workgroup stages two f16 tiles in shared
# memory (LDS):
#   A tile: the batch rows' activations, f32 -> f16 rounded,
#           partial tiles zero-filled.
#   B tile: the weight tile DEQUANTIZED in-kernel from the
#           quantized super-blocks (Q4_K / Q6_K / Q5_K, the
#           same per-element helpers the GEMV/GEMM family
#           uses), f32 -> f16 rounded, stored TRANSPOSED
#           (B[k][out]) because the WMMA B operand is the
#           [K][N] factor of the product.
# The fragments are formed by MAX's RDNA loaders
# (max.gpu.compute.arch.mma_amd_rdna, 16x16x16, (pointer,
# tile_row, tile_col, ldm) signatures - the surface the
# 2026-11-08 compiler probe verified in MAX 26.7) and the
# product accumulates through the generic max.gpu.compute
# .mma op, which dispatches to the RDNA WMMA implementation
# on this target. The loaders take generic-address-space
# pointers, so the LDS tiles are handed over through
# unsafe_address_space_cast (the non-deprecated spelling,
# per the Mojo 1.3 migration guidance).
#
# Fragment store map (RDNA3 WMMA wave32, GPUOpen's WMMA
# reference for v_wmma_f32_16x16x16_f16): thread t holds 8
# f32 accumulator elements; element ele of thread t is
# C[2*ele + t//16][t%16] of the 16x16 tile. wmma_c_row /
# wmma_c_col below are that map, and the host tests prove
# the map is a bijection over the tile.
#
# NO WMMA CLAIM WITHOUT THE GATE: the claim that this
# module emits WMMA instructions stands only because
# tests/wmma_disasm_gate.sh compiles the launch probe
# (tests/wmma_gate_probe.mojo) for gfx1100 with --emit asm
# and COUNTS v_wmma_* opcodes in the per-kernel .amdgcn
# sidecars; zero (or a missing kernel) fails the suite.
# The gate is wired into tests/run_tests.sh.
#
# Correctness bar: WMMA consumes f16-rounded operands, so
# this path is NOT bit-identical to the f32 GEMM twins and
# does not claim to be. Its bar is the fp16 class: the CPU
# mirrors below compute the same product from f16-rounded
# dequantized weights and f16-rounded activations with f32
# accumulation, and the host tests hold the mirrors against
# the Wave D GEMM CPU twins at rel <= 5e-3 on the tamed
#
# Relative-error definition for every bar stated in this
# module: rel = max_i |got_i - ref_i| / max(1.0, max_i |ref_i|),
# computed in Float64 over the whole output row. A bar
# "rel <= B" means exactly this quantity <= B. Per-element
# relative error is never used (it is undefined at ref_i = 0).
#
# fixtures (f16 has ~3 decimal digits; the recorded GEMV
# f32 bars near 1e-7 do not transfer to an f16-operand
# path, stated plainly). Device-vs-mirror agreement is the
# card window's server proof (tests/server_proof_wmma
# .mojo), PENDING at this landing.
#
# Named refusals: gemm_wmma_bad_shape (non-positive dims,
# cols not a multiple of the 16-wide K tile). The layer
# dispatch refuses uncovered shapes by name
# (gpu_layer_prefill_wmma_unsupported, src/model/
# gpu_layer_batch.mojo); never a silent fallback.
# Diag seam: phase `gemm.wmma`, via src/diag.mojo.

from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.compute.arch.mma_amd_rdna import (
    load_matrix_a_amd_rdna16x16x16,
    load_matrix_b_amd_rdna16x16x16,
)
from max.gpu.compute.mma import mma
from std.memory import stack_allocation

from diag import log_debug
from kernels.dequant.dequant import (
    q4k_element_list,
    q4k_element_ptr,
    q6k_element_ptr,
    q5k_element_ptr,
    q6k_element_list,
    q5k_element_list,
    read_f16_ptr,
    scale_min_k4_ptr,
    signed_byte,
)

comptime WMMA_TILE = 16
comptime WMMA_THREADS = 32
comptime WMMA_ACC_ELEMS = 8
comptime SB_ELEMS = 256
comptime Q4_SB_BYTES = 144
comptime Q6_SB_BYTES = 210
comptime Q5_SB_BYTES = 176


# ---- pure shape helpers (VM-testable, no device) -------------


def check_wmma_dims(name: String, batch: Int, rows: Int, cols: Int) raises:
    """The dims every WMMA shape shares: all positive, and
    cols a multiple of the 16-wide K tile."""
    if batch <= 0 or rows <= 0 or cols <= 0:
        raise Error(
            "gemm_wmma_bad_shape: "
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
            "gemm_wmma_bad_shape: "
            + name
            + " cols must be a multiple of the WMMA K tile "
            + String(WMMA_TILE)
            + ", got "
            + String(cols)
        )


def wmma_tiles(n: Int) raises -> Int:
    """16-wide tiles needed to cover n elements (partial
    final tiles are zero-filled by the kernels)."""
    if n <= 0:
        raise Error(
            "gemm_wmma_bad_shape: tile count needs a positive length, got "
            + String(n)
        )
    return (n + WMMA_TILE - 1) // WMMA_TILE


def wmma_grid(rows: Int, batch: Int) raises -> Int:
    """Workgroups for a WMMA launch: one wavefront per
    (16 output rows) x (16 batch rows) tile pair."""
    return wmma_tiles(rows) * wmma_tiles(batch)


def wmma_c_row(ele: Int, tid: Int) -> Int:
    """Tile row of accumulator element `ele` held by thread
    `tid` (RDNA3 WMMA wave32 fragment map)."""
    return 2 * ele + tid // 16


def wmma_c_col(tid: Int) -> Int:
    """Tile column of every accumulator element held by
    thread `tid` (RDNA3 WMMA wave32 fragment map)."""
    return tid % 16


# ---- Q4_K per-element dequant (device + host flavours) -------
#
# Cycle-1 fix L161: q4k_element_ptr / q4k_element_list
# live in kernels/dequant.mojo now (the shared dequant
# home, with Q5_K and Q6_K); this module imports them
# like the other element readers. The K1 kernel
# consumes Q4_K in packed vector form; the WMMA
# staging loop needs one element at a time.


def _round_f16(v: Float32) -> Float32:
    """Round a host f32 to the nearest f16 and back: the
    operand rounding the WMMA path applies in-kernel."""
    return v.cast[DType.float16]().cast[DType.float32]()


# ---- CPU mirrors (host reference for the WMMA math) ----------
#
# Each mirror runs its shape's GEMM product with BOTH
# operands f16-rounded (dequantized weight, activation) and
# f32 accumulation in K order - the arithmetic the device
# path performs, at host precision for the accumulation.
# These are the references the card proof measures the
# device kernels against; the host tests hold them against
# the Wave D GEMM CPU twins at the fp16-class bar.


def q4k_gemm_wmma_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q4_K WMMA mirror on the host."""
    check_wmma_dims("q4k_gemm_wmma", batch, rows, cols)
    if cols % SB_ELEMS != 0:
        raise Error(
            "gemm_wmma_bad_shape: q4k cols must be a multiple of 256, got "
            + String(cols)
        )
    if len(x) != batch * cols:
        raise Error(
            "gemm_wmma_bad_shape: q4k input has "
            + String(len(x))
            + " f32, expected batch*cols "
            + String(batch * cols)
        )
    var row_bytes = (cols // SB_ELEMS) * Q4_SB_BYTES
    var y = List[Float32](capacity=batch * rows)
    y.resize(batch * rows, Float32(0.0))
    for b in range(batch):
        for r in range(rows):
            var base = r * row_bytes
            var acc = Float32(0.0)
            for c in range(cols):
                var sb_off = base + (c >> 8) * Q4_SB_BYTES
                var wv = _round_f16(q4k_element_list(w, sb_off, c & 255))
                acc += wv * _round_f16(x[b * cols + c])
            y[b * rows + r] = acc
    _ = log_debug(
        "gemm.wmma", "q4k mirror batch=" + String(batch) + " rows=" + String(rows)
    )
    return y^


def q6k_gemm_wmma_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q6_K WMMA mirror on the host."""
    check_wmma_dims("q6k_gemm_wmma", batch, rows, cols)
    if cols % SB_ELEMS != 0:
        raise Error(
            "gemm_wmma_bad_shape: q6k cols must be a multiple of 256, got "
            + String(cols)
        )
    if len(x) != batch * cols:
        raise Error(
            "gemm_wmma_bad_shape: q6k input has "
            + String(len(x))
            + " f32, expected batch*cols "
            + String(batch * cols)
        )
    var row_bytes = (cols // SB_ELEMS) * Q6_SB_BYTES
    var y = List[Float32](capacity=batch * rows)
    y.resize(batch * rows, Float32(0.0))
    for b in range(batch):
        for r in range(rows):
            var base = r * row_bytes
            var acc = Float32(0.0)
            for c in range(cols):
                var sb_off = base + (c >> 8) * Q6_SB_BYTES
                var wv = _round_f16(q6k_element_list(w, sb_off, c & 255))
                acc += wv * _round_f16(x[b * cols + c])
            y[b * rows + r] = acc
    _ = log_debug(
        "gemm.wmma", "q6k mirror batch=" + String(batch) + " rows=" + String(rows)
    )
    return y^


def q5k_gemm_wmma_cpu(
    w: List[UInt8], x: List[Float32], batch: Int, rows: Int, cols: Int
) raises -> List[Float32]:
    """Q5_K WMMA mirror on the host."""
    check_wmma_dims("q5k_gemm_wmma", batch, rows, cols)
    if cols % SB_ELEMS != 0:
        raise Error(
            "gemm_wmma_bad_shape: q5k cols must be a multiple of 256, got "
            + String(cols)
        )
    if len(x) != batch * cols:
        raise Error(
            "gemm_wmma_bad_shape: q5k input has "
            + String(len(x))
            + " f32, expected batch*cols "
            + String(batch * cols)
        )
    var row_bytes = (cols // SB_ELEMS) * Q5_SB_BYTES
    var y = List[Float32](capacity=batch * rows)
    y.resize(batch * rows, Float32(0.0))
    for b in range(batch):
        for r in range(rows):
            var base = r * row_bytes
            var acc = Float32(0.0)
            for c in range(cols):
                var sb_off = base + (c >> 8) * Q5_SB_BYTES
                var wv = _round_f16(q5k_element_list(w, sb_off, c & 255))
                acc += wv * _round_f16(x[b * cols + c])
            y[b * rows + r] = acc
    _ = log_debug(
        "gemm.wmma", "q5k mirror batch=" + String(batch) + " rows=" + String(rows)
    )
    return y^


# ---- device kernels ------------------------------------------
#
# One wavefront (WMMA_THREADS) per 16x16 output tile. Grid
# decomposes as idx = row_tile * batch_tiles + batch_tile.
# The three kernels share the tile walk; each stages its own
# shape's dequantized B tile. Partial tiles: out-of-range
# batch rows / output rows stage zeros and their stores are
# suppressed, so any positive batch/rows works (cols must be
# a multiple of the K tile, checked host-side).


def q4k_gemm_wmma_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q4_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q4_SB_BYTES
                wv = q4k_element_ptr(w, sb_off, col & 255)
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]


def q6k_gemm_wmma_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q6_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q6_SB_BYTES
                wv = q6k_element_ptr(w, sb_off, col & 255)
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]


def q5k_gemm_wmma_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q5_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q5_SB_BYTES
                wv = q5k_element_ptr(w, sb_off, col & 255)
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]


# ---- device kernels: header-cache variants -------------------
#
# Cycle-2 critic fix G193 (S5 S01-F2), behind
# MOJO_ENGINE_PREFILL_WMMA_HDRCACHE (default off; 0 reads
# back the standing F2 kernels exactly). The standing
# kernels' B staging re-decodes the weight header (two
# loop-based f16 conversions plus a scale unpack through
# q4k_element_ptr and its siblings) for every staged
# element, every K-step, every tile. These variants
# decode the header ONCE per (output row, K-step): before
# the staging loop, threads 0..15 each decode one output
# row's header for that row's 16-element K segment (the
# segment starts at a multiple of 16 and is 16 long, so
# it never crosses a 32-element half boundary and uses
# exactly one (scale, min) pair per row), storing d,
# dmin, sc, m into LDS arrays of 16 entries; one barrier;
# the B staging then computes each element from the
# cached header with the quant byte read exactly as the
# per-element helpers read it, producing bit-identical
# staged F16 values. Accumulation order and fragment
# maps are untouched.

def q4k_gemm_wmma_hdrcache_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q4_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var hd_d = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_dmin = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_sc = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_m = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        if tid < WMMA_TILE:
            var d = Float32(0.0)
            var dmin = Float32(0.0)
            var sc = Float32(0.0)
            var m = Float32(0.0)
            if row0 + tid < Int(rows):
                var sb_off = (row0 + tid) * row_bytes + (k0 >> 8) * Q4_SB_BYTES
                d = read_f16_ptr(w, sb_off)
                dmin = read_f16_ptr(w, sb_off + 2)
                var sm = scale_min_k4_ptr((k0 & 255) >> 5, w, sb_off)
                sc = sm[0]
                m = sm[1]
            hd_d[unsafe_offset=tid] = d
            hd_dmin[unsafe_offset=tid] = dmin
            hd_sc[unsafe_offset=tid] = sc
            hd_m[unsafe_offset=tid] = m
        barrier()
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q4_SB_BYTES
                var within = col & 255
                var g = within >> 6
                var pp = within & 63
                var q: Float32
                if pp < 32:
                    q = Float32(
                        Int(w[unsafe_offset=sb_off + 16 + g * 32 + pp]) & 0xF
                    )
                else:
                    q = Float32(
                        Int(w[unsafe_offset=sb_off + 16 + g * 32 + (pp - 32)])
                        >> 4
                    )
                wv = (
                    hd_d[unsafe_offset=b_out] * hd_sc[unsafe_offset=b_out] * q
                    - hd_dmin[unsafe_offset=b_out] * hd_m[unsafe_offset=b_out]
                )
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]

def q6k_gemm_wmma_hdrcache_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q6_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var hd_d = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_sc = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        if tid < WMMA_TILE:
            var d = Float32(0.0)
            var sc = Float32(0.0)
            if row0 + tid < Int(rows):
                var sb_off = (row0 + tid) * row_bytes + (k0 >> 8) * Q6_SB_BYTES
                var within0 = k0 & 255
                var half0 = within0 >> 7
                var r0 = within0 & 127
                var sc_idx = half0 * 8 + (r0 >> 5) * 2 + ((r0 & 31) >> 4)
                d = read_f16_ptr(w, sb_off + 208)
                sc = Float32(signed_byte(w[unsafe_offset=sb_off + 192 + sc_idx]))
            hd_d[unsafe_offset=tid] = d
            hd_sc[unsafe_offset=tid] = sc
        barrier()
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q6_SB_BYTES
                var within = col & 255
                var half = within >> 7
                var r = within & 127
                var stream = r >> 5
                var l = r & 31
                var ql_base = sb_off + half * 64
                var qh_byte = Int(w[unsafe_offset=sb_off + 128 + half * 32 + l])
                var ql_byte: Int
                var hq: Int
                if stream == 0:
                    ql_byte = Int(w[unsafe_offset=ql_base + l])
                    hq = qh_byte & 3
                elif stream == 1:
                    ql_byte = Int(w[unsafe_offset=ql_base + 32 + l])
                    hq = (qh_byte >> 2) & 3
                elif stream == 2:
                    ql_byte = Int(w[unsafe_offset=ql_base + l])
                    hq = (qh_byte >> 4) & 3
                else:
                    ql_byte = Int(w[unsafe_offset=ql_base + 32 + l])
                    hq = (qh_byte >> 6) & 3
                var nib = (ql_byte & 0xF) if stream < 2 else (ql_byte >> 4)
                var q = nib | (hq << 4)
                wv = (
                    hd_d[unsafe_offset=b_out]
                    * hd_sc[unsafe_offset=b_out]
                    * Float32(q - 32)
                )
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]

def q5k_gemm_wmma_hdrcache_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    batch: Int32,
    rows: Int32,
):
    var batch_tiles = (Int(batch) + WMMA_TILE - 1) // WMMA_TILE
    var idx = Int(block_idx.x)
    var row0 = (idx // batch_tiles) * WMMA_TILE
    var b0 = (idx % batch_tiles) * WMMA_TILE
    var tid = Int(thread_idx.x)
    var row_bytes = (Int(cols) // SB_ELEMS) * Q5_SB_BYTES
    var lds_a = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var lds_b = stack_allocation[
        WMMA_TILE * WMMA_TILE, Float16, address_space=AddressSpace.SHARED
    ]()
    var hd_d = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_dmin = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_sc = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var hd_m = stack_allocation[
        WMMA_TILE, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, WMMA_ACC_ELEMS](0.0)
    var k_steps = Int(cols) // WMMA_TILE
    for ks in range(k_steps):
        var k0 = ks * WMMA_TILE
        if tid < WMMA_TILE:
            var d = Float32(0.0)
            var dmin = Float32(0.0)
            var sc = Float32(0.0)
            var m = Float32(0.0)
            if row0 + tid < Int(rows):
                var sb_off = (row0 + tid) * row_bytes + (k0 >> 8) * Q5_SB_BYTES
                d = read_f16_ptr(w, sb_off)
                dmin = read_f16_ptr(w, sb_off + 2)
                var sm = scale_min_k4_ptr((k0 & 255) >> 5, w, sb_off)
                sc = sm[0]
                m = sm[1]
            hd_d[unsafe_offset=tid] = d
            hd_dmin[unsafe_offset=tid] = dmin
            hd_sc[unsafe_offset=tid] = sc
            hd_m[unsafe_offset=tid] = m
        barrier()
        for i in range(tid, WMMA_TILE * WMMA_TILE, WMMA_THREADS):
            var a_row = i // WMMA_TILE
            var a_col = i % WMMA_TILE
            var v = Float32(0.0)
            if b0 + a_row < Int(batch):
                v = x[unsafe_offset=(b0 + a_row) * Int(cols) + k0 + a_col]
            lds_a[unsafe_offset=i] = v.cast[DType.float16]()
            var b_k = i // WMMA_TILE
            var b_out = i % WMMA_TILE
            var wv = Float32(0.0)
            if row0 + b_out < Int(rows):
                var col = k0 + b_k
                var base = (row0 + b_out) * row_bytes
                var sb_off = base + (col >> 8) * Q5_SB_BYTES
                var within = col & 255
                var g = within >> 6
                var pp = within & 63
                var l = pp & 31
                var byte = Int(w[unsafe_offset=sb_off + 48 + g * 32 + l])
                var qh = Int(w[unsafe_offset=sb_off + 16 + l])
                var pair = within >> 5
                var q: Int
                if pp < 32:
                    q = (byte & 0xF) + (16 if qh & (1 << pair) != 0 else 0)
                else:
                    q = (byte >> 4) + (16 if qh & (1 << pair) != 0 else 0)
                wv = (
                    hd_d[unsafe_offset=b_out] * hd_sc[unsafe_offset=b_out] * Float32(q)
                    - hd_dmin[unsafe_offset=b_out] * hd_m[unsafe_offset=b_out]
                )
            lds_b[unsafe_offset=i] = wv.cast[DType.float16]()
        barrier()
        var afrag = load_matrix_a_amd_rdna16x16x16(
            lds_a.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        var bfrag = load_matrix_b_amd_rdna16x16x16(
            lds_b.unsafe_address_space_cast[AddressSpace.GENERIC](),
            0,
            0,
            WMMA_TILE,
        )
        mma(acc, afrag, bfrag, acc)
        barrier()
    var lane = wmma_c_col(tid)
    if row0 + lane < Int(rows):
        for ele in range(WMMA_ACC_ELEMS):
            var brow = b0 + wmma_c_row(ele, tid)
            if brow < Int(batch):
                y[unsafe_offset=brow * Int(rows) + row0 + lane] = acc[ele]
