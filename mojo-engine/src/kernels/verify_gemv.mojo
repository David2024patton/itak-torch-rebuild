# verify_gemv.mojo - the small-T verify GEMV kernel class
# (Wave PL-SPEC) for the Mojo/MAX engine
# (mojo-engine/src/kernels/).
#
# Speculative verification runs T = 2..8 token rows through
# every projection per weight read: a different shape from
# decode GEMV (T = 1, src/kernels/k1_gemv.mojo) and from
# prefill GEMM (large T, src/kernels/gemm.mojo). Harvested
# design note (a) from the Astral study, recorded in the
# F1-B wave note: Astral's verify round went 37 ms -> 11.6 ms
# once it stopped reusing prefill kernels at T = 4. So this
# class is its own module, shaped for the small-T band:
#
#   - ONE workgroup per output row (grid = rows), 128 threads
#     in 8 groups of 16, K1's proven per-thread element
#     assignment (16 elements of one super-block per thread).
#   - Per super-block, the weight header, scales, and qs
#     words load ONCE and serve all T activation rows; the
#     per-T partials accumulate in a fixed 8-slot register
#     file (VERIFY_T_CAP), butterfly-reduce per T inside the
#     aligned 16, and finish through shared memory per T.
#   - T itself is a RUNTIME value inside the configured
#     range [spec_verify_min_t, spec_verify_max_t] (config
#     knobs, defaults 2..8); verify_check_t validates it BY
#     NAME (spec_verify_t_out_of_range) before any launch or
#     twin call. VERIFY_T_CAP is the register-file capacity
#     the kernel is compiled with, not the policy range: a
#     config max past the cap refuses in verify_check_t too,
#     naming both numbers, so widening the band is a deliberate
#     recompile, never a silent overflow.
#
# The per-element math is K1's, unchanged (the block dot
# below is k1_gemv_kernel's per-row expression re-factored
# over T activation sets, built from the same proven helpers
# unpack_q_f32 / k1_w32_scales as the F1-B fusions). The CPU
# twin delegates per row to k1_gemv_cpu, so the twin is
# bit-identical to the decode GEMV per row BY CONSTRUCTION;
# the kernel's accumulation order differs (grouped partials),
# so its bar is the family bar, rel <= 1e-4 against the twin,
# proven on the card in the coordinator's window - on host,
# this module's tests prove the twin, the T validator, and
# the layout helpers, and the kernel standalone-compiles for
# gfx1100.
#
# Standalone usage mirrors k1_gemv:
#   verify_gemv <fixture_dir> [--rows N] [--cols N] [--t N]
#               [--iters N] [--warmup N] [--out PATH]
# Fixture files: weights_q4k.bin, input_f32.bin holding
# T * cols floats (row-major [T][cols]). Output is
# T * rows floats, row-major [T][rows] (verify_output_index).

from std.time import perf_counter_ns
from std.sys import argv, exit
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.memory import stack_allocation

from diag import log_debug
from kernels.k1_gemv import (
    SB_BYTES,
    SB_ELEMS,
    SB_WORDS,
    f16_to_f32_gpu,
    k1_gemv_cpu,
    k1_w32_scales,
    unpack_q_f32,
)

comptime THREADS = 128
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS
# Register-file capacity for the per-T partials. NOT the
# policy range: the configured [min_t, max_t] must fit under
# it (verify_check_t refuses otherwise, by name).
comptime VERIFY_T_CAP = 8


def refuse(what: String, detail: String) -> None:
    print("REFUSAL verify_gemv_mojo: ", what, ": ", detail, sep="")
    exit(2)


def verify_check_t(t: Int, min_t: Int, max_t: Int) raises -> Int:
    """Validate a verify block width against the configured
    range and the compiled register capacity. Returns t.
    Refuses BY NAME (spec_verify_t_out_of_range) - a verify
    forward outside the small-T band is a different kernel
    class's job, never a silent reroute."""
    if t < min_t or t > max_t:
        raise Error(
            "spec_verify_t_out_of_range: verify T "
            + String(t)
            + " is outside the configured range ["
            + String(min_t)
            + ", "
            + String(max_t)
            + "] (MOJO_ENGINE_SPEC_VERIFY_MIN_T /"
            + " MOJO_ENGINE_SPEC_VERIFY_MAX_T)"
        )
    if t > VERIFY_T_CAP:
        raise Error(
            "spec_verify_t_out_of_range: verify T "
            + String(t)
            + " exceeds the verify kernel's compiled capacity "
            + String(VERIFY_T_CAP)
            + "; widening the band past the capacity is a"
            + " recompile, not a config change"
        )
    if min_t <= 0 or max_t < min_t:
        raise Error(
            "spec_verify_t_out_of_range: configured verify range ["
            + String(min_t)
            + ", "
            + String(max_t)
            + "] is not a range"
        )
    return t


def verify_output_index(t: Int, row: Int, rows: Int) -> Int:
    """The [T][rows] row-major output layout: token-major,
    so one token's full projection row is contiguous (the
    verify forward consumes whole rows per position)."""
    return t * rows + row


def verify_block_dot_t(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    half: Int,
    w0_off: Int,
    xs: Pointer[Float32, MutAnyOrigin],
    blk: Int,
    cols: Int,
    t_count: Int,
    acc: Pointer[Float32, MutUntrackedOrigin],
):
    """One super-block's contribution to all T rows of one
    output row, added into acc[0..t_count]. The weight header,
    scales, and qs words load once (this function); only the
    activation quads are per-T. The arithmetic per T is
    k1_gemv_kernel's per-row expression verbatim."""
    # Thread element base within the block: K1's assignment
    # (yv = 16*half + t%8; w0_off = 4 + 8*half + t%8).
    var yv = w0_off - 4 + 8 * half
    var xb = blk * SB_ELEMS + yv * 4
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    # (scale, scale, min, min) per sub-block pair, exactly
    # gate_up_block_dot's extraction: pair_lo serves
    # sub-blocks 2h / 2h+1, pair_hi serves 2h+4 / 2h+5.
    var pair_lo = k1_w32_scales(hdr[1], hdr[2], hdr[3], half)
    var pair_hi = k1_w32_scales(hdr[1], hdr[2], hdr[3], half + 2)
    var q0 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off))
    var q1 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off + 16))
    for t in range(t_count):
        var base = t * cols + xb
        var xa = xs.unsafe_load[width=4](base)
        var xbq = xs.unsafe_load[width=4](base + 32)
        var xc = xs.unsafe_load[width=4](base + 128)
        var xd = xs.unsafe_load[width=4](base + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        var partial = d * (
            pair_lo[0] * (q0[0] * xa).reduce_add()
            + pair_lo[1] * (q0[1] * xbq).reduce_add()
            + pair_hi[0] * (q1[0] * xc).reduce_add()
            + pair_hi[1] * (q1[1] * xd).reduce_add()
        ) - dmin * (
            pair_lo[2] * sa + pair_lo[3] * sb + pair_hi[2] * sc_ + pair_hi[3] * sd
        )
        acc[unsafe_offset=t] = acc[unsafe_offset=t] + partial


def verify_gemv_kernel(
    w: Pointer[UInt8, MutAnyOrigin],
    xs: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    t_count: Int32,
    rows_total: Int32,
):
    # One workgroup per output row; groups stride the row's
    # super-blocks; per-block weight data loads once for all
    # T rows (verify_block_dot_t). Partials butterfly inside
    # each aligned 16 per T, then one shared finish per T.
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var half = t // 8
    var w0_off = 4 + 8 * half + (t % 8)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row = Int(block_idx.x)
    var w32 = w.unsafe_bitcast[UInt32]()
    var acc = stack_allocation[VERIFY_T_CAP, Float32]()
    for i in range(VERIFY_T_CAP):
        acc[unsafe_offset=i] = Float32(0.0)
    for blk in range(group, blocks_per_row, GROUPS):
        var bw = (row * blocks_per_row + blk) * SB_WORDS
        verify_block_dot_t(
            w32, bw, half, w0_off, xs, blk, Int(cols), Int(t_count), acc
        )
    var shared = stack_allocation[
        VERIFY_T_CAP * GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    for tt in range(Int(t_count)):
        var a = acc[unsafe_offset=tt]
        a += shuffle_xor(a, UInt32(1))
        a += shuffle_xor(a, UInt32(2))
        a += shuffle_xor(a, UInt32(4))
        a += shuffle_xor(a, UInt32(8))
        if t == 0:
            shared[unsafe_offset=tt * GROUPS + group] = a
    barrier()
    if lane == 0:
        for tt in range(Int(t_count)):
            var s = Float32(0.0)
            for g in range(GROUPS):
                s += shared[unsafe_offset=tt * GROUPS + g]
            y[
                unsafe_offset=verify_output_index(
                    tt, row, Int(rows_total)
                )
            ] = s


def verify_gemv_cpu(
    w: List[UInt8],
    xs: List[Float32],
    rows: Int,
    cols: Int,
    t_count: Int,
    min_t: Int,
    max_t: Int,
) raises -> List[Float32]:
    """The small-T verify GEMV on the host: T rows through
    one Q4_K tensor, output [T][rows] token-major.

    Delegates per row to k1_gemv_cpu, so the twin is
    bit-identical to the decode GEMV per row by construction;
    the class's own content is the T validation, the layout,
    and the device kernel above."""
    _ = verify_check_t(t_count, min_t, max_t)
    if len(xs) != t_count * cols:
        raise Error(
            "spec_verify_bad_shape: verify inputs have "
            + String(len(xs))
            + " f32, expected T * cols = "
            + String(t_count * cols)
        )
    var out = List[Float32](capacity=t_count * rows)
    out.resize(t_count * rows, Float32(0.0))
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        var y = k1_gemv_cpu(w, x, rows, cols)
        for r in range(rows):
            out[verify_output_index(t, r, rows)] = y[r]
    _ = log_debug(
        "verify_gemv.cpu",
        "ran T="
        + String(t_count)
        + " rows="
        + String(rows)
        + " cols="
        + String(cols),
    )
    return out^


def read_file_exact(path: String, expected: Int) raises -> List[UInt8]:
    with open(path, "r") as f:
        var data = f.read_bytes(expected + 1)
        if len(data) != expected:
            print(
                "REFUSAL verify_gemv_mojo: fixture size mismatch: ",
                path,
                " has ",
                len(data),
                " readable bytes, expected ",
                expected,
                sep="",
            )
            exit(2)
        return data^


def arg_value(args: List[String], flag: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default


def arg_present(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        refuse(
            "usage",
            (
                "verify_gemv <fixture_dir> [--rows N] [--cols N]"
                " [--t N] [--iters N] [--warmup N] [--out PATH]"
            ),
        )
    var fixture_dir = args[1]
    var rows = Int(arg_value(args, "--rows", "6656"))
    var cols = Int(arg_value(args, "--cols", "6656"))
    var t_count = Int(arg_value(args, "--t", "4"))
    var iters = Int(arg_value(args, "--iters", "0"))
    var warmup = Int(arg_value(args, "--warmup", "3"))
    var out_path = arg_value(
        args, "--out", fixture_dir + "/mojo_verify_out_f32.bin"
    )
    try:
        _ = verify_check_t(t_count, 2, VERIFY_T_CAP)
    except e:
        refuse("bad T", String(e))
    if cols % SB_ELEMS != 0:
        refuse(
            "bad shape",
            "cols must be a multiple of 256 (Q4_K super-block), got "
            + String(cols),
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    var weights_bytes = rows * row_bytes
    var w_host = read_file_exact(
        fixture_dir + "/weights_q4k.bin", weights_bytes
    )
    var x_host = read_file_exact(
        fixture_dir + "/input_f32.bin", t_count * cols * 4
    )
    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](weights_bytes)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](t_count * cols)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](t_count * rows)
    var w_src = ctx.enqueue_create_host_buffer[DType.uint8](weights_bytes)
    var x_src = ctx.enqueue_create_host_buffer[DType.float32](t_count * cols)
    for i in range(weights_bytes):
        w_src[i] = w_host[i]
    for i in range(t_count * cols):
        var p = x_host.unsafe_ptr().unsafe_bitcast[Float32]()
        x_src[i] = p[unsafe_offset=i]
    ctx.enqueue_copy(src_buf=w_src, dst_buf=w_dev)
    ctx.enqueue_copy(src_buf=x_src, dst_buf=x_dev)
    ctx.enqueue_function[verify_gemv_kernel](
        w_dev,
        x_dev,
        o_dev,
        Int32(cols),
        Int32(t_count),
        Int32(rows),
        grid_dim=rows,
        block_dim=THREADS,
    )
    ctx.synchronize()
    var o_host = ctx.enqueue_create_host_buffer[DType.float32](t_count * rows)
    ctx.enqueue_copy(src_buf=o_dev, dst_buf=o_host)
    ctx.synchronize()
    var out_bytes = List[UInt8](capacity=t_count * rows * 4)
    out_bytes.resize(t_count * rows * 4, UInt8(0))
    var op = out_bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(t_count * rows):
        op[unsafe_offset=i] = o_host[i]
    with open(out_path, "w") as f:
        f.write_bytes(out_bytes)
    print("MOJO_OUT wrote", out_path, t_count * rows, "f32")
    if iters > 0:
        for _ in range(warmup):
            ctx.enqueue_function[verify_gemv_kernel](
                w_dev,
                x_dev,
                o_dev,
                Int32(cols),
                Int32(t_count),
                Int32(rows),
                grid_dim=rows,
                block_dim=THREADS,
            )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            ctx.enqueue_function[verify_gemv_kernel](
                w_dev,
                x_dev,
                o_dev,
                Int32(cols),
                Int32(t_count),
                Int32(rows),
                grid_dim=rows,
                block_dim=THREADS,
            )
        ctx.synchronize()
        var elapsed = Float64(perf_counter_ns() - t0) / 1.0e9
        var streamed = Float64(weights_bytes) * Float64(iters)
        var gbs = streamed / elapsed / 1.0e9
        print(
            "MOJO_TIMING iters",
            iters,
            "(+" + String(warmup) + " warmup):",
            Int(streamed),
            "bytes in",
            elapsed,
            "s =",
            gbs,
            "GB/s",
        )
