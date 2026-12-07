# server_proof_q6k_price.mojo
#
# Critic cycle-1 lane (group L172): the Q6_K GEMV price
# instrument, in the wave-11 instrument idiom
# (tests/server_proof_head_price11.mojo: a launcher
# struct, GPU fill kernels, one-shot cross-arm output
# comparison, median-of-reps pricing). NOT part of the
# TestSuite registry: an explicit card-side price probe,
# run on the server against the lane tree.
#
# What it prices, at the real down-projection shape of
# the served model (rows 6,656, cols 19,968; 78 Q6_K
# super-blocks per row, 210 B per block, row bytes
# 16,380, total 109,025,280 B):
#
#   stream  a pure vec4 streaming read of the same
#           buffer: the loads-only ceiling for this
#           buffer (what the wire alone allows).
#   vdr     the production route: q6k_gemv_kernel_vdr.
#   base    the tuned per-thread kernel.
#   w32     the wave-32 variant.
#   r2      the lane's variant: q6k_gemv_kernel_vdr_r2
#           (row pairs, shared-memory scale staging).
#
# Correctness gate inside the same file: one-shot
# outputs of base, w32 and r2 are compared against the
# VDR kernel's output element for element (Q6K_CMP
# lines). The r2 kernel must read 0 mismatches: it is
# bit-identical to the VDR kernel by construction.
#
# Fill: the Q6_K block is 210 B, not word-aligned, so
# the fill is byte-wise on device: payload and scale
# bytes from an index hash, and the two super-scale
# bytes at block offsets 208/209 set to the f16
# pattern 0x2C00 (0.0625) so every block carries a
# sane positive scale. Every arm reads the same bytes,
# so cross-arm output comparison is meaningful. The
# activation vector is a fixed sawtooth in [-1, 1).

from std.sys import exit
from std.time import perf_counter_ns
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from kernels.q6k_gemv.q6k_gemv import (
    SB_BYTES as Q6_SB_BYTES,
    SB_ELEMS as Q6_SB_ELEMS,
    THREADS as Q6_THREADS,
    VDR_THREADS as Q6_VDR_THREADS,
    W32_THREADS as Q6_W32_THREADS,
    q6k_gemv_kernel,
    q6k_gemv_kernel_vdr,
    q6k_gemv_kernel_w32,
    vdr_grid,
)
from kernels.q6k_gemv.q6k_gemv_r2 import (
    Q6K_R2_ROWS,
    q6k_gemv_kernel_vdr_r2,
)

comptime ROWS = 6656
comptime COLS = 19968
comptime BLOCKS_PER_ROW = COLS // Q6_SB_ELEMS
comptime ROW_BYTES = BLOCKS_PER_ROW * Q6_SB_BYTES
comptime TOTAL_BYTES = ROWS * ROW_BYTES
comptime THREADS = 256
comptime PER_REP = 200

comptime ARM_STREAM = 0
comptime ARM_VDR = 1
comptime ARM_BASE = 2
comptime ARM_W32 = 3
comptime ARM_R2 = 4


def _lcg(v: UInt32) -> UInt32:
    var r = v * 1664525 + 1013904223
    return r ^ (r >> 16)


def fill_q6k_kernel(
    w: Pointer[UInt8, MutAnyOrigin], n_bytes: Int32, stride: Int32
):
    # Deterministic synthetic Q6_K bytes: the payload
    # and the 16 scale bytes per block are an index
    # hash; the super-scale bytes (block offsets 208
    # and 209) are the f16 pattern 0x2C00 (0.0625).
    var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    while i < Int(n_bytes):
        var pos = i % Q6_SB_BYTES
        if pos == 208:
            w[unsafe_offset=i] = UInt8(0x00)
        elif pos == 209:
            w[unsafe_offset=i] = UInt8(0x2C)
        else:
            w[unsafe_offset=i] = UInt8(
                (_lcg(UInt32(i) * 2654435761) >> 24) & 0xFF
            )
        i += Int(stride)


def stream_kernel(
    w: Pointer[UInt32, MutAnyOrigin],
    y: Pointer[UInt32, MutAnyOrigin],
    total_vec4: Int32,
    stride: Int32,
):
    # A perfectly regular streaming read: thread i reads
    # vec4s i, i + stride, ... covering the buffer once.
    var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    var acc = UInt32(0)
    while i < Int(total_vec4):
        var v = w.unsafe_load[width=4](i * 4)
        acc += v[0] + v[1] + v[2] + v[3]
        i += Int(stride)
    if Int(thread_idx.x) == 0:
        y[unsafe_offset=Int(block_idx.x)] = acc


def _median(mut values: List[Int]) -> Int:
    for i in range(1, len(values)):
        var j = i
        while j > 0 and values[j - 1] > values[j]:
            var t = values[j - 1]
            values[j - 1] = values[j]
            values[j] = t
            j -= 1
    return values[len(values) // 2]


struct Bench:
    var ctx: DeviceContext
    var w_dev: DeviceBuffer[DType.uint8]
    var x_dev: DeviceBuffer[DType.float32]
    var y_dev: DeviceBuffer[DType.float32]
    var y32_dev: DeviceBuffer[DType.uint32]

    def __init__(
        out self,
        var ctx: DeviceContext,
        var w_dev: DeviceBuffer[DType.uint8],
        var x_dev: DeviceBuffer[DType.float32],
        var y_dev: DeviceBuffer[DType.float32],
        var y32_dev: DeviceBuffer[DType.uint32],
    ):
        self.ctx = ctx^
        self.w_dev = w_dev^
        self.x_dev = x_dev^
        self.y_dev = y_dev^
        self.y32_dev = y32_dev^

    def launch(mut self, arm: Int) raises:
        if arm == ARM_STREAM:
            self.ctx.enqueue_function[stream_kernel](
                self.w_dev.unsafe_ptr().unsafe_bitcast[UInt32](),
                self.y32_dev.unsafe_ptr(),
                Int32(TOTAL_BYTES // 16),
                Int32(8192 * THREADS),
                grid_dim=8192,
                block_dim=THREADS,
            )
        elif arm == ARM_VDR:
            self.ctx.enqueue_function[q6k_gemv_kernel_vdr](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 1),
                block_dim=Q6_VDR_THREADS,
            )
        elif arm == ARM_BASE:
            self.ctx.enqueue_function[q6k_gemv_kernel](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                grid_dim=ROWS,
                block_dim=Q6_THREADS,
            )
        elif arm == ARM_W32:
            self.ctx.enqueue_function[q6k_gemv_kernel_w32](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                grid_dim=vdr_grid(ROWS, 1),
                block_dim=Q6_W32_THREADS,
            )
        elif arm == ARM_R2:
            self.ctx.enqueue_function[q6k_gemv_kernel_vdr_r2](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, Q6K_R2_ROWS),
                block_dim=Q6_VDR_THREADS,
            )

    def price(
        mut self, arm: Int, name: String, bytes: Int, per_rep: Int
    ) raises:
        for _ in range(3):
            self.launch(arm)
        self.ctx.synchronize()
        var times = List[Int]()
        for _rep in range(13):
            var t0 = perf_counter_ns()
            for _ in range(per_rep):
                self.launch(arm)
            self.ctx.synchronize()
            times.append(Int(perf_counter_ns() - t0) // 1000)
        var med = _median(times)
        var us_per = Float64(med) / Float64(per_rep)
        var gbs = Float64(bytes) / (us_per * Float64(1000.0))
        print(
            "Q6K_PRICE arm",
            name,
            "us_per_launch",
            us_per,
            "bytes",
            bytes,
            "GB/s",
            gbs,
        )


def main() raises:
    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](TOTAL_BYTES)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](COLS)
    var y_dev = ctx.enqueue_create_buffer[DType.float32](ROWS)
    var y32_dev = ctx.enqueue_create_buffer[DType.uint32](8192)

    var fill_grid = 8192
    ctx.enqueue_function[fill_q6k_kernel](
        w_dev.unsafe_ptr(),
        Int32(TOTAL_BYTES),
        Int32(fill_grid * THREADS),
        grid_dim=fill_grid,
        block_dim=THREADS,
    )
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](COLS)
    for i in range(COLS):
        x_host[i] = Float32((i % 251) - 125) / Float32(125.0)
    ctx.enqueue_copy(src_buf=x_host, dst_buf=x_dev)
    ctx.synchronize()
    print(
        "Q6K_PRICE_SHAPE rows",
        ROWS,
        "cols",
        COLS,
        "blocks_per_row",
        BLOCKS_PER_ROW,
        "row_bytes",
        ROW_BYTES,
        "total_bytes",
        TOTAL_BYTES,
    )

    var bench = Bench(ctx^, w_dev^, x_dev^, y_dev^, y32_dev^)

    # ---- one-shot outputs for cross-arm comparison:
    # the VDR output is the reference; base and w32 are
    # printed for the record, and r2 must match it
    # exactly (mismatch == 0, gated below).
    var refout = List[Float32]()
    refout.resize(ROWS, Float32(0.0))
    var cmp_arms = List[Int]()
    cmp_arms.append(ARM_BASE)
    cmp_arms.append(ARM_W32)
    cmp_arms.append(ARM_R2)
    var cmp_names = List[String]()
    cmp_names.append("base_vs_vdr")
    cmp_names.append("w32_vs_vdr")
    cmp_names.append("r2_vs_vdr")
    bench.launch(ARM_VDR)
    bench.ctx.synchronize()
    var out0 = bench.ctx.enqueue_create_host_buffer[DType.float32](ROWS)
    bench.ctx.enqueue_copy(src_buf=bench.y_dev, dst_buf=out0)
    bench.ctx.synchronize()
    for i in range(ROWS):
        refout[i] = out0[i]
    for ci in range(len(cmp_arms)):
        bench.launch(cmp_arms[ci])
        bench.ctx.synchronize()
        var out = bench.ctx.enqueue_create_host_buffer[DType.float32](ROWS)
        bench.ctx.enqueue_copy(src_buf=bench.y_dev, dst_buf=out)
        bench.ctx.synchronize()
        var mismatches = 0
        var max_diff = Float32(0.0)
        for i in range(ROWS):
            var d = out[i] - refout[i]
            if d < 0:
                d = -d
            if out[i] != refout[i]:
                mismatches += 1
            if d > max_diff:
                max_diff = d
        print(
            "Q6K_CMP",
            cmp_names[ci],
            "mismatches",
            mismatches,
            "max_abs_diff",
            max_diff,
        )
        if cmp_names[ci] == "r2_vs_vdr" and mismatches != 0:
            print(
                "Q6K_CMP FAIL",
                cmp_names[ci],
                "mismatches",
                mismatches,
            )
            exit(1)

    bench.price(ARM_STREAM, "stream", TOTAL_BYTES, PER_REP)
    bench.price(ARM_VDR, "vdr", TOTAL_BYTES, PER_REP)
    bench.price(ARM_BASE, "base", TOTAL_BYTES, PER_REP)
    bench.price(ARM_W32, "w32", TOTAL_BYTES, PER_REP)
    bench.price(ARM_R2, "r2", TOTAL_BYTES, PER_REP)
    print("Q6K_PRICE_DONE")
