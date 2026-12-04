# server_proof_wmma_f16.mojo - Beat-It Wave 1 server
# proof for the dequantize-once F16 WMMA prefill path
# (src/kernels/dequant_f16.mojo + src/kernels/
# gemm_f16_wmma.mojo). NOT a TestSuite file: run
# explicitly on a GPU host with
#   mojo run -I src tests/server_proof_wmma_f16.mojo
#
# Two gates per shape, at batch counts {32, 33, 64}
# (full wide tile, full tile plus partial, two tiles),
# rows 32, cols 512, on the same SYNTHETIC tamed
# fixtures the host tests use (same seeds as the F2/W1
# proofs):
#   Gate D (the dequant pass itself): the device F16
#     buffer read back element for element against the
#     dequant CPU mirrors - EXACT equality required.
#     The device kernel and the mirror compose the same
#     proven element helper with the same f16 rounding,
#     so any difference is a defect, not a tolerance.
#   Gate M (the composed GEMM vs the F16 GEMM CPU
#     mirror fed the mirror's dequant output): rel <=
#     1e-4 and cosine >= 0.999999 (compare.py metrics) -
#     device and mirror differ only in accumulation
#     order, so the f32-class bar applies.
#   Gate F (vs the Wave D f32 GEMM CPU twins): ASSERTED
#     at the fp16 class (rel <= 5e-3) - a miss fails
#     this proof; the honest cost of f16 operands.
# The end-to-end prefill check (dequant flag on vs off
# on the real model) belongs to the card window's
# timing runs, not this file.
# On a GPU-less host DeviceContext creation fails
# loudly; that is a host fact, not a pass.
#
# Beat-It Wave 3 extends Gate D to the vectorized
# fast dequant kernels: in both check functions the
# fast kernel fills its own scratch from the same
# fixture bytes and the readback must equal the same
# CPU mirror EXACTLY (Gate D fast) - the operands the
# fast pass feeds either GEMM kernel are bit-identical
# to the wave-1 pass's, or the proof fails.
#
# Beat-It Wave 2 extends the proof to the big-tile
# kernel (f16_gemm_wmma_big_kernel): Gate D is shared
# (the same dequant pass feeds both kernels), and
# Gate M runs against the big mirror at batch counts
# {32, 33, 64, 128, 129} (partial tiles, the full
# 128-row batch tile, tile plus one) plus one shape
# crossing the 64-row output tile as well (rows 96,
# batch 130, Q4_K). Same bars: mirror rel <= 1e-4,
# cosine >= 0.999999, f32-twin rel <= 5e-3.
#
# Beat-It Wave 4 extends the proof to the
# double-buffered big-tile kernel
# (f16_gemm_wmma_big_dbuf_kernel): Gate D is shared
# (the same dequant passes feed all three kernels),
# and Gate M runs against the dbuf mirror - which
# delegates to the shared accumulation, so the mirror
# bar is the same statement about the same arithmetic
# - at the big kernel's batch set {32, 33, 64, 128,
# 129} plus the rows 96 x batch 130 shape. Same bars.

from std.math import sqrt
from std.sys import exit

from max.gpu.host import DeviceBuffer

from config import DEFAULT_GPU_BUDGET_BYTES
from gpu.context import (
    GpuRuntime,
    upload_u8,
    upload_f32,
    download_f32,
    create_zero_f32,
)
from kernels.gemm.gemm import q4k_gemm_cpu, q6k_gemm_cpu, q5k_gemm_cpu
from kernels.dequant.dequant_f16 import (
    q4k_dequant_f16_kernel,
    q6k_dequant_f16_kernel,
    q5k_dequant_f16_kernel,
    q4k_dequant_f16_fast_kernel,
    q6k_dequant_f16_fast_kernel,
    q5k_dequant_f16_fast_kernel,
    q4k_dequant_f16_cpu,
    q6k_dequant_f16_cpu,
    q5k_dequant_f16_cpu,
    dequant_f16_grid,
    DEQUANT_F16_THREADS,
    DEQUANT_F16_FAST_THREADS,
)
from kernels.gemm.gemm_f16_wmma import (
    f16_gemm_wmma_cpu,
    f16_gemm_wmma_wide_kernel,
    f16_gemm_wmma_big_kernel,
    f16_gemm_wmma_big_cpu,
    f16_gemm_wmma_big_dbuf_kernel,
    f16_gemm_wmma_big_dbuf_cpu,
    wmma_big_grid,
    WMMA_BIG_THREADS,
)
from kernels.gemm.gemm_wmma_wide import wmma_wide_grid, WMMA_WIDE_THREADS


def lcg_next(state: UInt32) -> UInt32:
    return state * 1664525 + 1013904223


def make_x(batch: Int, cols: Int, seed: UInt32) -> List[Float32]:
    var x = List[Float32](capacity=batch * cols)
    x.resize(batch * cols, Float32(0.0))
    var state = seed
    for i in range(len(x)):
        state = lcg_next(state)
        x[i] = Float32(Int((state >> 16) & 0xFF) - 128) / Float32(64.0)
    return x^


def make_w(
    rows: Int, cols: Int, sb_bytes: Int, seed: UInt32, q6: Bool
) -> List[UInt8]:
    var row_bytes = (cols // 256) * sb_bytes
    var w = List[UInt8](capacity=rows * row_bytes)
    w.resize(rows * row_bytes, UInt8(0))
    var state = seed
    for i in range(len(w)):
        state = lcg_next(state)
        w[i] = UInt8((state >> 16) & 0xFF)
    for row in range(rows):
        for sb in range(cols // 256):
            var off = row * row_bytes + sb * sb_bytes
            if q6:
                w[off + 208] = 0x00
                w[off + 209] = 0x1C
            else:
                w[off] = 0x00
                w[off + 1] = 0x1C
                w[off + 2] = 0x00
                w[off + 3] = 0x18
    return w^


def rel_and_cos(
    got: List[Float32], want: List[Float32]
) -> Tuple[Float64, Float64]:
    var worst = Float64(0.0)
    var scale = Float64(1.0)
    var dot = Float64(0.0)
    var ng = Float64(0.0)
    var nr = Float64(0.0)
    for i in range(len(want)):
        var r = Float64(want[i])
        var g = Float64(got[i])
        var ar = r
        if ar < 0:
            ar = -ar
        if ar > scale:
            scale = ar
        var d = g - r
        if d < 0:
            d = -d
        if d > worst:
            worst = d
        dot += g * r
        ng += g * g
        nr += r * r
    var cos = Float64(0.0)
    if ng > 0 and nr > 0:
        cos = dot / (sqrt(ng) * sqrt(nr))
    return (worst / scale, cos)


def download_f16_as_f32(
    mut rt: GpuRuntime, dev: DeviceBuffer[DType.float16], n: Int
) raises -> List[Float32]:
    var host = rt.ctx.enqueue_create_host_buffer[DType.float16](n)
    rt.ctx.enqueue_copy(dst_buf=host, src_buf=dev)
    rt.ctx.synchronize()
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    var ptr = host.unsafe_ptr()
    for i in range(n):
        out[i] = ptr[unsafe_offset=i].cast[DType.float32]()
    return out^


def fast_dequant_exact(
    mut rt: GpuRuntime,
    w_dev: DeviceBuffer[DType.uint8],
    w16_mirror: List[Float32],
    rows: Int,
    cols: Int,
    dq_kind: Int,
) raises -> Bool:
    """Gate D, fast arm (Beat-It Wave 3): the vectorized
    fast kernel fills its own scratch from the same
    fixture bytes; the readback must equal the CPU
    mirror element for element, exactly."""
    var scratch = rt.ctx.enqueue_create_buffer[DType.float16](rows * cols)
    var grid = dequant_f16_grid(rows, cols)
    if dq_kind == 0:
        rt.ctx.enqueue_function[q4k_dequant_f16_fast_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_FAST_THREADS,
        )
    elif dq_kind == 1:
        rt.ctx.enqueue_function[q6k_dequant_f16_fast_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_FAST_THREADS,
        )
    else:
        rt.ctx.enqueue_function[q5k_dequant_f16_fast_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_FAST_THREADS,
        )
    var got = download_f16_as_f32(rt, scratch, rows * cols)
    if len(got) != len(w16_mirror):
        return False
    for i in range(len(w16_mirror)):
        if got[i] != w16_mirror[i]:
            return False
    return True


def check_shape(
    mut rt: GpuRuntime,
    name: String,
    w: List[UInt8],
    w16_mirror: List[Float32],
    x: List[Float32],
    batch: Int,
    rows: Int,
    cols: Int,
    twin: List[Float32],
    dq_kind: Int,
) raises -> Bool:
    var x_dev = upload_f32(rt, x)
    var w_dev = upload_u8(rt, w)
    var scratch = rt.ctx.enqueue_create_buffer[DType.float16](rows * cols)
    var grid = dequant_f16_grid(rows, cols)
    if dq_kind == 0:
        rt.ctx.enqueue_function[q4k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    elif dq_kind == 1:
        rt.ctx.enqueue_function[q6k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    else:
        rt.ctx.enqueue_function[q5k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    var dq_got = download_f16_as_f32(rt, scratch, rows * cols)
    var dq_exact = len(dq_got) == len(w16_mirror)
    if dq_exact:
        for i in range(len(w16_mirror)):
            if dq_got[i] != w16_mirror[i]:
                dq_exact = False
    var fast_exact = fast_dequant_exact(
        rt, w_dev, w16_mirror, rows, cols, dq_kind
    )
    var y_dev = create_zero_f32(rt, batch * rows)
    rt.ctx.enqueue_function[f16_gemm_wmma_wide_kernel](
        scratch,
        x_dev,
        y_dev,
        Int32(cols),
        Int32(batch),
        Int32(rows),
        grid_dim=wmma_wide_grid(rows, batch),
        block_dim=WMMA_WIDE_THREADS,
    )
    var got = download_f32(rt, y_dev, batch * rows)
    var mir = f16_gemm_wmma_cpu(w16_mirror, x, batch, rows, cols)
    var m = rel_and_cos(got, mir)
    var f = rel_and_cos(got, twin)
    print(
        "WMMA_F16_PROOF",
        name,
        "batch",
        batch,
        "dequant_exact",
        dq_exact,
        "fast_dequant_exact",
        fast_exact,
        "mirror rel",
        m[0],
        "cos",
        m[1],
        "f32twin rel",
        f[0],
        "cos",
        f[1],
    )
    return dq_exact and fast_exact and m[0] <= 1.0e-4 and m[1] >= 0.999999 and f[0] <= 5.0e-3


def check_shape_big(
    mut rt: GpuRuntime,
    name: String,
    w: List[UInt8],
    w16_mirror: List[Float32],
    x: List[Float32],
    batch: Int,
    rows: Int,
    cols: Int,
    twin: List[Float32],
    dq_kind: Int,
) raises -> Bool:
    # Beat-It Wave 2: check_shape with the big-tile
    # kernel and the big mirror. Gate D is the same
    # dequant pass (shared with the wave-1 kernel), so
    # it is re-proven here on the same fixtures.
    var x_dev = upload_f32(rt, x)
    var w_dev = upload_u8(rt, w)
    var scratch = rt.ctx.enqueue_create_buffer[DType.float16](rows * cols)
    var grid = dequant_f16_grid(rows, cols)
    if dq_kind == 0:
        rt.ctx.enqueue_function[q4k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    elif dq_kind == 1:
        rt.ctx.enqueue_function[q6k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    else:
        rt.ctx.enqueue_function[q5k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    var dq_got = download_f16_as_f32(rt, scratch, rows * cols)
    var dq_exact = len(dq_got) == len(w16_mirror)
    if dq_exact:
        for i in range(len(w16_mirror)):
            if dq_got[i] != w16_mirror[i]:
                dq_exact = False
    var fast_exact = fast_dequant_exact(
        rt, w_dev, w16_mirror, rows, cols, dq_kind
    )
    var y_dev = create_zero_f32(rt, batch * rows)
    rt.ctx.enqueue_function[f16_gemm_wmma_big_kernel](
        scratch,
        x_dev,
        y_dev,
        Int32(cols),
        Int32(batch),
        Int32(rows),
        grid_dim=wmma_big_grid(rows, batch),
        block_dim=WMMA_BIG_THREADS,
    )
    var got = download_f32(rt, y_dev, batch * rows)
    var mir = f16_gemm_wmma_big_cpu(w16_mirror, x, batch, rows, cols)
    var m = rel_and_cos(got, mir)
    var f = rel_and_cos(got, twin)
    print(
        "WMMA_F16_PROOF",
        "big",
        name,
        "batch",
        batch,
        "rows",
        rows,
        "dequant_exact",
        dq_exact,
        "fast_dequant_exact",
        fast_exact,
        "mirror rel",
        m[0],
        "cos",
        m[1],
        "f32twin rel",
        f[0],
        "cos",
        f[1],
    )
    return dq_exact and fast_exact and m[0] <= 1.0e-4 and m[1] >= 0.999999 and f[0] <= 5.0e-3


def check_shape_dbuf(
    mut rt: GpuRuntime,
    name: String,
    w: List[UInt8],
    w16_mirror: List[Float32],
    x: List[Float32],
    batch: Int,
    rows: Int,
    cols: Int,
    twin: List[Float32],
    dq_kind: Int,
) raises -> Bool:
    # Beat-It Wave 4: check_shape_big with the
    # double-buffered kernel and the dbuf mirror. Gate
    # D is the same dequant pass (shared with both
    # earlier kernels), re-proven here on the same
    # fixtures; the dbuf mirror delegates to the shared
    # accumulation, so Gate M measures the device
    # kernel's staging schedule against the same
    # arithmetic.
    var x_dev = upload_f32(rt, x)
    var w_dev = upload_u8(rt, w)
    var scratch = rt.ctx.enqueue_create_buffer[DType.float16](rows * cols)
    var grid = dequant_f16_grid(rows, cols)
    if dq_kind == 0:
        rt.ctx.enqueue_function[q4k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    elif dq_kind == 1:
        rt.ctx.enqueue_function[q6k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    else:
        rt.ctx.enqueue_function[q5k_dequant_f16_kernel](
            w_dev, scratch, Int32(cols), grid_dim=grid,
            block_dim=DEQUANT_F16_THREADS,
        )
    var dq_got = download_f16_as_f32(rt, scratch, rows * cols)
    var dq_exact = len(dq_got) == len(w16_mirror)
    if dq_exact:
        for i in range(len(w16_mirror)):
            if dq_got[i] != w16_mirror[i]:
                dq_exact = False
    var fast_exact = fast_dequant_exact(
        rt, w_dev, w16_mirror, rows, cols, dq_kind
    )
    var y_dev = create_zero_f32(rt, batch * rows)
    rt.ctx.enqueue_function[f16_gemm_wmma_big_dbuf_kernel](
        scratch,
        x_dev,
        y_dev,
        Int32(cols),
        Int32(batch),
        Int32(rows),
        grid_dim=wmma_big_grid(rows, batch),
        block_dim=WMMA_BIG_THREADS,
    )
    var got = download_f32(rt, y_dev, batch * rows)
    var mir = f16_gemm_wmma_big_dbuf_cpu(w16_mirror, x, batch, rows, cols)
    var m = rel_and_cos(got, mir)
    var f = rel_and_cos(got, twin)
    print(
        "WMMA_F16_PROOF",
        "dbuf",
        name,
        "batch",
        batch,
        "rows",
        rows,
        "dequant_exact",
        dq_exact,
        "fast_dequant_exact",
        fast_exact,
        "mirror rel",
        m[0],
        "cos",
        m[1],
        "f32twin rel",
        f[0],
        "cos",
        f[1],
    )
    return dq_exact and fast_exact and m[0] <= 1.0e-4 and m[1] >= 0.999999 and f[0] <= 5.0e-3


def main() raises:
    comptime ROWS = 32
    comptime COLS = 512
    var rt = GpuRuntime.create(DEFAULT_GPU_BUDGET_BYTES)
    var ok = True
    for batch in [32, 33, 64]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var w4 = make_w(ROWS, COLS, 144, UInt32(42), False)
        var w4_16 = q4k_dequant_f16_cpu(w4, ROWS, COLS)
        var ref4 = q4k_gemm_cpu(w4, x, batch, ROWS, COLS)
        if not check_shape(
            rt, "q4k", w4, w4_16, x, batch, ROWS, COLS, ref4, 0
        ):
            ok = False
        var w6 = make_w(ROWS, COLS, 210, UInt32(43), True)
        var w6_16 = q6k_dequant_f16_cpu(w6, ROWS, COLS)
        var ref6 = q6k_gemm_cpu(w6, x, batch, ROWS, COLS)
        if not check_shape(
            rt, "q6k", w6, w6_16, x, batch, ROWS, COLS, ref6, 1
        ):
            ok = False
        var w5 = make_w(ROWS, COLS, 176, UInt32(44), False)
        var w5_16 = q5k_dequant_f16_cpu(w5, ROWS, COLS)
        var ref5 = q5k_gemm_cpu(w5, x, batch, ROWS, COLS)
        if not check_shape(
            rt, "q5k", w5, w5_16, x, batch, ROWS, COLS, ref5, 2
        ):
            ok = False
    # Beat-It Wave 2: the big-tile kernel over the same
    # fixtures, at batch counts crossing its 128-row
    # batch tile, plus one shape crossing the 64-row
    # output tile too.
    for batch in [32, 33, 64, 128, 129]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var w4 = make_w(ROWS, COLS, 144, UInt32(42), False)
        var w4_16 = q4k_dequant_f16_cpu(w4, ROWS, COLS)
        var ref4 = q4k_gemm_cpu(w4, x, batch, ROWS, COLS)
        if not check_shape_big(
            rt, "q4k", w4, w4_16, x, batch, ROWS, COLS, ref4, 0
        ):
            ok = False
        var w6 = make_w(ROWS, COLS, 210, UInt32(43), True)
        var w6_16 = q6k_dequant_f16_cpu(w6, ROWS, COLS)
        var ref6 = q6k_gemm_cpu(w6, x, batch, ROWS, COLS)
        if not check_shape_big(
            rt, "q6k", w6, w6_16, x, batch, ROWS, COLS, ref6, 1
        ):
            ok = False
        var w5 = make_w(ROWS, COLS, 176, UInt32(44), False)
        var w5_16 = q5k_dequant_f16_cpu(w5, ROWS, COLS)
        var ref5 = q5k_gemm_cpu(w5, x, batch, ROWS, COLS)
        if not check_shape_big(
            rt, "q5k", w5, w5_16, x, batch, ROWS, COLS, ref5, 2
        ):
            ok = False
    comptime BIG_ROWS = 96
    var xb = make_x(130, COLS, UInt32(5130))
    var wb4 = make_w(BIG_ROWS, COLS, 144, UInt32(42), False)
    var wb4_16 = q4k_dequant_f16_cpu(wb4, BIG_ROWS, COLS)
    var refb4 = q4k_gemm_cpu(wb4, xb, 130, BIG_ROWS, COLS)
    if not check_shape_big(
        rt, "q4k", wb4, wb4_16, xb, 130, BIG_ROWS, COLS, refb4, 0
    ):
        ok = False
    # Beat-It Wave 4: the double-buffered kernel over
    # the same fixtures and batch set as the big arm,
    # plus the same tile-crossing shape.
    for batch in [32, 33, 64, 128, 129]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var w4 = make_w(ROWS, COLS, 144, UInt32(42), False)
        var w4_16 = q4k_dequant_f16_cpu(w4, ROWS, COLS)
        var ref4 = q4k_gemm_cpu(w4, x, batch, ROWS, COLS)
        if not check_shape_dbuf(
            rt, "q4k", w4, w4_16, x, batch, ROWS, COLS, ref4, 0
        ):
            ok = False
        var w6 = make_w(ROWS, COLS, 210, UInt32(43), True)
        var w6_16 = q6k_dequant_f16_cpu(w6, ROWS, COLS)
        var ref6 = q6k_gemm_cpu(w6, x, batch, ROWS, COLS)
        if not check_shape_dbuf(
            rt, "q6k", w6, w6_16, x, batch, ROWS, COLS, ref6, 1
        ):
            ok = False
        var w5 = make_w(ROWS, COLS, 176, UInt32(44), False)
        var w5_16 = q5k_dequant_f16_cpu(w5, ROWS, COLS)
        var ref5 = q5k_gemm_cpu(w5, x, batch, ROWS, COLS)
        if not check_shape_dbuf(
            rt, "q5k", w5, w5_16, x, batch, ROWS, COLS, ref5, 2
        ):
            ok = False
    if not check_shape_dbuf(
        rt, "q4k", wb4, wb4_16, xb, 130, BIG_ROWS, COLS, refb4, 0
    ):
        ok = False
    if ok:
        print("WMMA_F16_PROOF PASS")
    else:
        print("WMMA_F16_PROOF FAIL")
        exit(1)
