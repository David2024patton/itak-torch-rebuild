# server_proof_head_price11.mojo - Beat-It Wave 11 Q5_K
# head GEMV microbench. NOT a TestSuite file: run
# explicitly on a GPU host with
#   mojo run -I src tests/server_proof_head_price11.mojo
#
# The wave-9 decode pricing put the head GEMV (the
# output projection, 202,048 rows x 6,656 cols of Q5_K,
# 924,571,648 weight bytes, once per token) at 673 GB/s
# on its production VDR kernel, against 850-946 GB/s for
# the Q4_K VDR GEMVs on the same card and step. This
# instrument prices the head shape in isolation on
# synthetic Q5_K bytes (deterministic pattern blocks:
# sane f16 scales, hashed payload) and separates the
# candidate causes with stub arms:
#
#   stream       a pure vec4 streaming read of the same
#                buffer, perfectly regular: the wire
#                ceiling for this allocation size.
#   loads        the VDR kernel's exact per-thread load
#                sequence (header vec4 and qh word loaded
#                once per half, as q5k_block_dot loads
#                them) with the dequant math replaced by
#                integer adds: the load pattern's own
#                ceiling.
#   loads_hoist  the same stub with the header and qh
#                loaded once per row-block (the hoisted
#                pattern): the load redundancy's price.
#   vdr          the production kernel (reference).
#   base         the tuned 16-thread-group kernel.
#   w32          the wave32-striped kernel.
#   hoist        q5k_gemv_kernel_vdr_hoist (wave 11).
#   r2           q5k_gemv_kernel_vdr_r2 (wave 11).
#   hoist_r2     the two composed (wave 11).
#   g16          q5k_gemv_kernel_vdr_g16 (wave 11).
#   k1_big       the Q4_K VDR kernel on a same-size
#                buffer (246,912 rows x 3,744 B): the
#                size control. If it also drops, the
#                cause is the 925 MB stream, not Q5_K.
#   vdr_small    the production kernel at 19,968 rows
#                (91.4 MB, the gate slot's row count):
#                the shape control.
#   hoist_small  the hoist kernel at 19,968 rows.
#
# Timing is the wave-9 idiom: back-to-back enqueues
# between two syncs, amortized, median of reps. Every
# full-shape GEMV arm also runs once into the output
# buffer and is compared against the vdr arm's output:
# HEAD_CMP prints the bitwise mismatch count and the
# max abs diff. hoist and r2 are bit-identical to vdr
# by construction; g16 is not (its partial structure
# differs), and its HEAD_CMP line says by how much.
#
# Prints HEAD_PRICE / HEAD_CMP lines; the HEAD_CMP arms
# whose bit-identity this header claims (hoist, r2,
# hoist_r2) are GATED at mismatch == 0 and exit 1 on any
# mismatch. End-to-end correctness of any promoted route
# is gated by the golden gate in the wave's A/B window,
# not here.

from std.sys import exit
from std.time import perf_counter_ns
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from kernels.k1_gemv.k1_gemv import k1_gemv_kernel_vdr, vdr_grid
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_kernel
from kernels.q5k_gemv.q5k_gemv_g16 import q5k_gemv_kernel_vdr_g16
from kernels.q5k_gemv.q5k_gemv_r2 import (
    q5k_gemv_kernel_vdr_hoist_r2,
    q5k_gemv_kernel_vdr_r2,
)
from kernels.q5k_gemv.q5k_gemv_vdr import (
    q5k_gemv_kernel_vdr,
    q5k_gemv_kernel_vdr_hoist,
)
from kernels.q5k_gemv.q5k_gemv_w32 import q5k_gemv_kernel_w32

comptime ROWS = 202048
comptime COLS = 6656
comptime BLOCKS_PER_ROW = COLS // 256
comptime SB_WORDS = 44
comptime ROW_WORDS = BLOCKS_PER_ROW * SB_WORDS
comptime TOTAL_WORDS = ROWS * ROW_WORDS
comptime TOTAL_BYTES = TOTAL_WORDS * 4
comptime SMALL_ROWS = 19968
comptime K1_ROWS = 246912
comptime K1_ROW_BYTES = BLOCKS_PER_ROW * 144
comptime THREADS = 256

comptime ARM_STREAM = 0
comptime ARM_LOADS = 1
comptime ARM_LOADS_HOIST = 2
comptime ARM_VDR = 3
comptime ARM_BASE = 4
comptime ARM_W32 = 5
comptime ARM_HOIST = 6
comptime ARM_R2 = 7
comptime ARM_G16 = 8
comptime ARM_K1_BIG = 9
comptime ARM_VDR_SMALL = 10
comptime ARM_HOIST_SMALL = 11
comptime ARM_HOIST_R2 = 12


def _lcg(v: UInt32) -> UInt32:
    var r = v * 1664525 + 1013904223
    return r ^ (r >> 16)


def fill_q5k_kernel(
    w: Pointer[UInt32, MutAnyOrigin], n_words: Int32, stride: Int32
):
    # Deterministic synthetic Q5_K: word 0 of each
    # 44-word super-block is a fixed sane header
    # (d = 2^-4, dmin = 2^-5 as f16 bit patterns), the
    # scale words are a fixed pattern, and the qh / qs
    # payload words are an index hash. Every arm reads
    # the same bytes, so cross-arm output comparison is
    # meaningful.
    var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    while i < Int(n_words):
        var pos = i % SB_WORDS
        if pos == 0:
            w[unsafe_offset=i] = UInt32(0x28002C00)
        elif pos < 4:
            w[unsafe_offset=i] = _lcg(UInt32(i)) | UInt32(0x3F3F3F3F)
        else:
            w[unsafe_offset=i] = _lcg(UInt32(i) * 2654435761)
        i += Int(stride)


def fill_bytes_kernel(
    w: Pointer[UInt32, MutAnyOrigin], n_words: Int32, stride: Int32
):
    var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    while i < Int(n_words):
        w[unsafe_offset=i] = _lcg(UInt32(i) * 2654435761)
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


def loads_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    rows: Int32,
    hoisted: Int32,
):
    # The VDR kernel's geometry and load sequence with
    # the dequant math replaced by integer accumulation
    # of the loaded words. hoisted=0: header vec4 and qh
    # load once per half (the production pattern, two
    # q5k_block_dot calls per row-block). hoisted=1:
    # once per row-block. Everything else (tile, block
    # loop, butterfly, shared finish) mirrors
    # q5k_gemv_kernel_vdr.
    var row0 = Int(block_idx.x) * 4
    if row0 >= Int(rows):
        return
    var lane = Int(thread_idx.x)
    var group = lane // 8
    var t = lane % 8
    var w0_h0 = 12 + t
    var w0_h1 = 12 + 8 + t
    var qh_off = 4 + t
    var blocks_per_row = Int(cols) // 256
    var w32 = w.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        4 * 8, UInt32, address_space=AddressSpace.SHARED
    ]()
    var acc0 = UInt32(0)
    var acc1 = UInt32(0)
    var acc2 = UInt32(0)
    var acc3 = UInt32(0)
    for blk in range(group, blocks_per_row, 8):
        var xb0 = blk * 256 + t * 4
        var xa = x.unsafe_load[width=4](xb0)
        var xbq = x.unsafe_load[width=4](xb0 + 32)
        var xc = x.unsafe_load[width=4](xb0 + 128)
        var xd = x.unsafe_load[width=4](xb0 + 160)
        var xb1 = blk * 256 + (16 + t) * 4
        var xe = x.unsafe_load[width=4](xb1)
        var xf = x.unsafe_load[width=4](xb1 + 32)
        var xg = x.unsafe_load[width=4](xb1 + 128)
        var xh = x.unsafe_load[width=4](xb1 + 160)
        var xs = (
            UInt32(Int(xa[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xbq[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xc[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xd[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xe[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xf[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xg[0] * 1000.0) & 0xFFFF)
            + UInt32(Int(xh[0] * 1000.0) & 0xFFFF)
        )
        for r in range(4):
            var bw = ((row0 + r) * blocks_per_row + blk) * SB_WORDS
            var s = xs
            if hoisted == 1:
                var hdr = w32.unsafe_load[width=4](bw)
                s += hdr[0] + hdr[1] + hdr[2] + hdr[3]
                s += w32.unsafe_load[width=1](bw + qh_off)
                s += w32.unsafe_load[width=1](bw + w0_h0)
                s += w32.unsafe_load[width=1](bw + w0_h0 + 16)
                s += w32.unsafe_load[width=1](bw + w0_h1)
                s += w32.unsafe_load[width=1](bw + w0_h1 + 16)
            else:
                for _h in range(2):
                    var hdr = w32.unsafe_load[width=4](bw)
                    s += hdr[0] + hdr[1] + hdr[2] + hdr[3]
                    s += w32.unsafe_load[width=1](bw + qh_off)
                    var wo = w0_h0 if _h == 0 else w0_h1
                    s += w32.unsafe_load[width=1](bw + wo)
                    s += w32.unsafe_load[width=1](bw + wo + 16)
            if r == 0:
                acc0 += s
            elif r == 1:
                acc1 += s
            elif r == 2:
                acc2 += s
            else:
                acc3 += s
    acc0 += shuffle_xor(acc0, UInt32(1))
    acc0 += shuffle_xor(acc0, UInt32(2))
    acc0 += shuffle_xor(acc0, UInt32(4))
    acc1 += shuffle_xor(acc1, UInt32(1))
    acc1 += shuffle_xor(acc1, UInt32(2))
    acc1 += shuffle_xor(acc1, UInt32(4))
    acc2 += shuffle_xor(acc2, UInt32(1))
    acc2 += shuffle_xor(acc2, UInt32(2))
    acc2 += shuffle_xor(acc2, UInt32(4))
    acc3 += shuffle_xor(acc3, UInt32(1))
    acc3 += shuffle_xor(acc3, UInt32(2))
    acc3 += shuffle_xor(acc3, UInt32(4))
    if t == 0:
        shared[unsafe_offset=group] = acc0
        shared[unsafe_offset=8 + group] = acc1
        shared[unsafe_offset=16 + group] = acc2
        shared[unsafe_offset=24 + group] = acc3
    barrier()
    if lane == 0:
        var s0 = UInt32(0)
        var s1 = UInt32(0)
        var s2 = UInt32(0)
        var s3 = UInt32(0)
        for g in range(8):
            s0 += shared[unsafe_offset=g]
            s1 += shared[unsafe_offset=8 + g]
            s2 += shared[unsafe_offset=16 + g]
            s3 += shared[unsafe_offset=24 + g]
        y[unsafe_offset=row0] = Float32(s0 % 100000)
        y[unsafe_offset=row0 + 1] = Float32(s1 % 100000)
        y[unsafe_offset=row0 + 2] = Float32(s2 % 100000)
        y[unsafe_offset=row0 + 3] = Float32(s3 % 100000)


def _f32_bits(v: Float32) -> UInt32:
    # The loader's scalar bitcast idiom (gguf/loader.mojo's
    # f32_from_bits, reversed): through a one-element
    # list's pointer, never a value attribute.
    var tmp = List[Float32](capacity=1)
    tmp.append(v)
    return tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _median(mut values: List[Int]) -> Int:
    for i in range(1, len(values)):
        var j = i
        while j > 0 and values[j - 1] > values[j]:
            var tmp = values[j - 1]
            values[j - 1] = values[j]
            values[j] = tmp
            j -= 1
    return values[len(values) // 2]


struct Bench(Movable):
    var ctx: DeviceContext
    var w_dev: DeviceBuffer[DType.uint8]
    var x_dev: DeviceBuffer[DType.float32]
    var y_dev: DeviceBuffer[DType.float32]
    var y32_dev: DeviceBuffer[DType.uint32]
    var k1_dev: DeviceBuffer[DType.uint8]
    var k1y_dev: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        var ctx: DeviceContext,
        var w_dev: DeviceBuffer[DType.uint8],
        var x_dev: DeviceBuffer[DType.float32],
        var y_dev: DeviceBuffer[DType.float32],
        var y32_dev: DeviceBuffer[DType.uint32],
        var k1_dev: DeviceBuffer[DType.uint8],
        var k1y_dev: DeviceBuffer[DType.float32],
    ):
        self.ctx = ctx^
        self.w_dev = w_dev^
        self.x_dev = x_dev^
        self.y_dev = y_dev^
        self.y32_dev = y32_dev^
        self.k1_dev = k1_dev^
        self.k1y_dev = k1y_dev^

    def launch(mut self, arm: Int) raises:
        if arm == ARM_STREAM:
            self.ctx.enqueue_function[stream_kernel](
                self.w_dev.unsafe_ptr().unsafe_bitcast[UInt32](),
                self.y32_dev.unsafe_ptr(),
                Int32(TOTAL_WORDS // 4),
                Int32(1764 * THREADS),
                grid_dim=1764,
                block_dim=THREADS,
            )
        elif arm == ARM_LOADS or arm == ARM_LOADS_HOIST:
            self.ctx.enqueue_function[loads_kernel](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                Int32(1 if arm == ARM_LOADS_HOIST else 0),
                grid_dim=vdr_grid(ROWS, 4),
                block_dim=64,
            )
        elif arm == ARM_VDR:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 4),
                block_dim=64,
            )
        elif arm == ARM_BASE:
            self.ctx.enqueue_function[q5k_gemv_kernel](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                grid_dim=ROWS // 4,
                block_dim=128,
            )
        elif arm == ARM_W32:
            self.ctx.enqueue_function[q5k_gemv_kernel_w32](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                grid_dim=ROWS // 4,
                block_dim=128,
            )
        elif arm == ARM_HOIST:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr_hoist](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 4),
                block_dim=64,
            )
        elif arm == ARM_R2:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr_r2](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 2),
                block_dim=64,
            )
        elif arm == ARM_HOIST_R2:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr_hoist_r2](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 2),
                block_dim=64,
            )
        elif arm == ARM_G16:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr_g16](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(ROWS),
                grid_dim=vdr_grid(ROWS, 4),
                block_dim=128,
            )
        elif arm == ARM_K1_BIG:
            self.ctx.enqueue_function[k1_gemv_kernel_vdr](
                self.k1_dev,
                self.x_dev,
                self.k1y_dev,
                Int32(COLS),
                Int32(K1_ROWS),
                grid_dim=vdr_grid(K1_ROWS, 2),
                block_dim=64,
            )
        elif arm == ARM_VDR_SMALL:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(SMALL_ROWS),
                grid_dim=vdr_grid(SMALL_ROWS, 4),
                block_dim=64,
            )
        elif arm == ARM_HOIST_SMALL:
            self.ctx.enqueue_function[q5k_gemv_kernel_vdr_hoist](
                self.w_dev,
                self.x_dev,
                self.y_dev,
                Int32(COLS),
                Int32(SMALL_ROWS),
                grid_dim=vdr_grid(SMALL_ROWS, 4),
                block_dim=64,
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
            "HEAD_PRICE arm",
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
    var k1_bytes = K1_ROWS * K1_ROW_BYTES
    var k1_dev = ctx.enqueue_create_buffer[DType.uint8](k1_bytes)
    var k1y_dev = ctx.enqueue_create_buffer[DType.float32](K1_ROWS)

    var fill_grid = 8192
    ctx.enqueue_function[fill_q5k_kernel](
        w_dev.unsafe_ptr().unsafe_bitcast[UInt32](),
        Int32(TOTAL_WORDS),
        Int32(fill_grid * THREADS),
        grid_dim=fill_grid,
        block_dim=THREADS,
    )
    ctx.enqueue_function[fill_bytes_kernel](
        k1_dev.unsafe_ptr().unsafe_bitcast[UInt32](),
        Int32(k1_bytes // 4),
        Int32(fill_grid * THREADS),
        grid_dim=fill_grid,
        block_dim=THREADS,
    )
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](COLS)
    for i in range(COLS):
        var h = _lcg(UInt32(i) * 2654435761)
        x_host[i] = Float32(Int(h % 1024)) / Float32(512.0) - Float32(1.0)
    ctx.enqueue_copy(src_buf=x_host, dst_buf=x_dev)
    ctx.synchronize()
    print("HEAD_PRICE setup done bytes", TOTAL_BYTES)

    var bench = Bench(
        ctx^, w_dev^, x_dev^, y_dev^, y32_dev^, k1_dev^, k1y_dev^
    )

    # ---- one-shot outputs for cross-arm comparison
    var refout = List[Float32]()
    refout.resize(ROWS, Float32(0.0))
    var cmp_arms = List[Int]()
    cmp_arms.append(ARM_VDR)
    cmp_arms.append(ARM_BASE)
    cmp_arms.append(ARM_W32)
    cmp_arms.append(ARM_HOIST)
    cmp_arms.append(ARM_R2)
    cmp_arms.append(ARM_HOIST_R2)
    cmp_arms.append(ARM_G16)
    var cmp_names = List[String]()
    cmp_names.append("vdr")
    cmp_names.append("base")
    cmp_names.append("w32")
    cmp_names.append("hoist")
    cmp_names.append("r2")
    cmp_names.append("hoist_r2")
    cmp_names.append("g16")
    var cmp_ok = True
    for ci in range(len(cmp_arms)):
        bench.launch(cmp_arms[ci])
        bench.ctx.synchronize()
        var out = bench.ctx.enqueue_create_host_buffer[DType.float32](ROWS)
        bench.ctx.enqueue_copy(src_buf=bench.y_dev, dst_buf=out)
        bench.ctx.synchronize()
        if cmp_names[ci] == "vdr":
            for i in range(ROWS):
                refout[i] = out[i]
            print("HEAD_CMP arm vdr reference captured")
            continue
        var mism = 0
        var maxd = Float64(0.0)
        for i in range(ROWS):
            var a = out[i]
            var b = refout[i]
            if _f32_bits(a) != _f32_bits(b):
                mism += 1
                var d = Float64(a - b)
                if d < 0:
                    d = -d
                if d > maxd:
                    maxd = d
        print(
            "HEAD_CMP arm",
            cmp_names[ci],
            "mismatch",
            mism,
            "maxdiff",
            maxd,
        )
        # The header claims bit-identity only for the hoist, r2, and
        # hoist_r2 arms (and their composition): gate exactly those at
        # mism == 0. base/w32/g16 stay printed-only, as documented.
        if (
            cmp_names[ci] == "hoist"
            or cmp_names[ci] == "r2"
            or cmp_names[ci] == "hoist_r2"
        ) and mism != 0:
            print(
                "HEAD_CMP FAIL arm",
                cmp_names[ci],
                "claims bit-identity but mismatch is",
                mism,
            )
            cmp_ok = False

    if not cmp_ok:
        exit(1)

    # ---- amortized timing per arm
    bench.price(ARM_STREAM, "stream", TOTAL_BYTES, 10)
    bench.price(ARM_LOADS, "loads", TOTAL_BYTES, 10)
    bench.price(ARM_LOADS_HOIST, "loads_hoist", TOTAL_BYTES, 10)
    bench.price(ARM_VDR, "vdr", TOTAL_BYTES, 10)
    bench.price(ARM_BASE, "base", TOTAL_BYTES, 10)
    bench.price(ARM_W32, "w32", TOTAL_BYTES, 10)
    bench.price(ARM_HOIST, "hoist", TOTAL_BYTES, 10)
    bench.price(ARM_R2, "r2", TOTAL_BYTES, 10)
    bench.price(ARM_HOIST_R2, "hoist_r2", TOTAL_BYTES, 10)
    bench.price(ARM_G16, "g16", TOTAL_BYTES, 10)
    bench.price(ARM_K1_BIG, "k1_big", k1_bytes, 10)
    bench.price(ARM_VDR_SMALL, "vdr_small", SMALL_ROWS * ROW_WORDS * 4, 50)
    bench.price(
        ARM_HOIST_SMALL, "hoist_small", SMALL_ROWS * ROW_WORDS * 4, 50
    )
    print("HEAD_PRICE DONE")
