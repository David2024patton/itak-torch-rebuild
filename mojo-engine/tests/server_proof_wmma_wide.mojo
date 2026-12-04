# server_proof_wmma_wide.mojo - Wave W1 server proof for
# the wide-tile WMMA prefill GEMM kernels
# (src/kernels/gemm_wmma_wide.mojo). NOT a TestSuite
# file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_wmma_wide.mojo
#
# Correctness gate FIRST, per shape, at batch counts
# {32, 33, 64} (32 = one full wide batch tile, 33 = a
# full tile plus a partial, 64 = two full tiles), rows
# 32, cols 512, on the same SYNTHETIC tamed fixtures
# the host tests use (tests/test_gemm_wmma_wide_cpu
# .mojo, same seeds as the F2 proof). Two metrics per
# check, both printed (compare.py definitions):
#   rel    = max_abs_err / max(1.0, max |reference|)
#   cosine = Float64 dot / norms over the whole output.
# Gate M (vs the wide CPU mirrors, the same f16-rounded
# arithmetic): rel <= 1e-4 and cosine >= 0.999999 - the
# device and the mirror differ only in accumulation
# order, so the f32-class bar applies to THIS gate.
# Gate F (vs the Wave D f32 GEMM CPU twins): ASSERTED
# at the fp16 class (rel <= 5e-3) - a miss fails this
# proof; it is the honest cost of f16 operands, stated
# not hidden.
# The end-to-end prefill check (wide flag on vs off
# token streams on the fixture model) belongs to the
# card window's prefill proof run, not this file.
# On a GPU-less host DeviceContext creation fails
# loudly; that is a host fact, not a pass.

from std.math import sqrt
from std.sys import exit

from config import DEFAULT_GPU_BUDGET_BYTES
from gpu.context import (
    GpuRuntime,
    upload_u8,
    upload_f32,
    download_f32,
    create_zero_f32,
)
from kernels.gemm.gemm import q4k_gemm_cpu, q6k_gemm_cpu, q5k_gemm_cpu
from kernels.gemm.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_kernel,
    q6k_gemm_wmma_wide_kernel,
    q5k_gemm_wmma_wide_kernel,
    q4k_gemm_wmma_wide_cpu,
    q6k_gemm_wmma_wide_cpu,
    q5k_gemm_wmma_wide_cpu,
    wmma_wide_grid,
    WMMA_WIDE_THREADS,
)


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


def main() raises:
    comptime ROWS = 32
    comptime COLS = 512
    var rt = GpuRuntime.create(DEFAULT_GPU_BUDGET_BYTES)
    var ok = True
    for batch in [32, 33, 64]:
        var x = make_x(batch, COLS, UInt32(5000 + batch))
        var x_dev = upload_f32(rt, x)
        # Q4_K
        var w4 = make_w(ROWS, COLS, 144, UInt32(42), False)
        var w4_dev = upload_u8(rt, w4)
        var y4_dev = create_zero_f32(rt, batch * ROWS)
        rt.ctx.enqueue_function[q4k_gemm_wmma_wide_kernel](
            w4_dev,
            x_dev,
            y4_dev,
            Int32(COLS),
            Int32(batch),
            Int32(ROWS),
            grid_dim=wmma_wide_grid(ROWS, batch),
            block_dim=WMMA_WIDE_THREADS,
        )
        var got4 = download_f32(rt, y4_dev, batch * ROWS)
        var mir4 = q4k_gemm_wmma_wide_cpu(w4, x, batch, ROWS, COLS)
        var ref4 = q4k_gemm_cpu(w4, x, batch, ROWS, COLS)
        var m4 = rel_and_cos(got4, mir4)
        var f4 = rel_and_cos(got4, ref4)
        print(
            "WMMA_WIDE_PROOF q4k batch",
            batch,
            "mirror rel",
            m4[0],
            "cos",
            m4[1],
            "f32twin rel",
            f4[0],
            "cos",
            f4[1],
        )
        if m4[0] > 1.0e-4 or m4[1] < 0.999999 or f4[0] > 5.0e-3:
            ok = False
        # Q6_K
        var w6 = make_w(ROWS, COLS, 210, UInt32(43), True)
        var w6_dev = upload_u8(rt, w6)
        var y6_dev = create_zero_f32(rt, batch * ROWS)
        rt.ctx.enqueue_function[q6k_gemm_wmma_wide_kernel](
            w6_dev,
            x_dev,
            y6_dev,
            Int32(COLS),
            Int32(batch),
            Int32(ROWS),
            grid_dim=wmma_wide_grid(ROWS, batch),
            block_dim=WMMA_WIDE_THREADS,
        )
        var got6 = download_f32(rt, y6_dev, batch * ROWS)
        var mir6 = q6k_gemm_wmma_wide_cpu(w6, x, batch, ROWS, COLS)
        var ref6 = q6k_gemm_cpu(w6, x, batch, ROWS, COLS)
        var m6 = rel_and_cos(got6, mir6)
        var f6 = rel_and_cos(got6, ref6)
        print(
            "WMMA_WIDE_PROOF q6k batch",
            batch,
            "mirror rel",
            m6[0],
            "cos",
            m6[1],
            "f32twin rel",
            f6[0],
            "cos",
            f6[1],
        )
        if m6[0] > 1.0e-4 or m6[1] < 0.999999 or f6[0] > 5.0e-3:
            ok = False
        # Q5_K
        var w5 = make_w(ROWS, COLS, 176, UInt32(44), False)
        var w5_dev = upload_u8(rt, w5)
        var y5_dev = create_zero_f32(rt, batch * ROWS)
        rt.ctx.enqueue_function[q5k_gemm_wmma_wide_kernel](
            w5_dev,
            x_dev,
            y5_dev,
            Int32(COLS),
            Int32(batch),
            Int32(ROWS),
            grid_dim=wmma_wide_grid(ROWS, batch),
            block_dim=WMMA_WIDE_THREADS,
        )
        var got5 = download_f32(rt, y5_dev, batch * ROWS)
        var mir5 = q5k_gemm_wmma_wide_cpu(w5, x, batch, ROWS, COLS)
        var ref5 = q5k_gemm_cpu(w5, x, batch, ROWS, COLS)
        var m5 = rel_and_cos(got5, mir5)
        var f5 = rel_and_cos(got5, ref5)
        print(
            "WMMA_WIDE_PROOF q5k batch",
            batch,
            "mirror rel",
            m5[0],
            "cos",
            m5[1],
            "f32twin rel",
            f5[0],
            "cos",
            f5[1],
        )
        if m5[0] > 1.0e-4 or m5[1] < 0.999999 or f5[0] > 5.0e-3:
            ok = False
    if ok:
        print("WMMA_WIDE_PROOF PASS")
    else:
        print("WMMA_WIDE_PROOF FAIL")
        exit(1)
