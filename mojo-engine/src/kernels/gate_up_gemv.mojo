# gate_up_gemv.mojo - the fused FFN gate + up GEMV (Wave F1-B)
# for the Mojo/MAX engine (mojo-engine/src/kernels/).
#
# A Glimmer layer's FFN reads the same normed row twice: once
# through ffn_gate.weight and once through ffn_up.weight
# (both Q4_K, both [hidden in, ffn out]), and SwiGLU joins
# the two results elementwise. Launched separately, that is
# two kernel launches and two full reads of the activation
# row per layer. This module computes both projections in
# ONE launch: the workgroup tile is the (gate row, up row)
# pair at one row index, so the activation quads load once
# per super-block and serve both tensors, exactly the
# sharing K1's 2-row tile gets across two rows of one
# tensor. The per-element math is K1's, unchanged: the
# block dot below is k1_gemv_kernel's per-row expression
# factored (the first factored form of that math in the
# tree), built from the same proven helpers (unpack_q_f32
# and k1_w32_scales, whose pair selection the Wave F1-B
# striping item proved against the byte route).
#
# Registered behind MOJO_ENGINE_FUSE_GATE_UP (off by
# default); the separate launches stay the default until
# card proof promotes the fusion. The launch refuses by
# name, through the layer's check helper, when the two
# slots are not a fusable pair (both Q4_K, same shape,
# rows a multiple of the 2-pair tile): no silent fallback,
# per the repo rule.
#
# Standalone usage mirrors k1_gemv:
#   gate_up_gemv <fixture_dir> [--rows N] [--cols N]
#                [--iters N] [--warmup N]
# Fixture files: weights_gate_q4k.bin, weights_up_q4k.bin,
# input_f32.bin. Defaults: rows 19968, cols 6656 (the
# ffn_gate / ffn_up shape). With --iters the timed loop
# counts BOTH tensors' streamed bytes.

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
comptime ROWS_PER_WG = 2
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS


def refuse(what: String, detail: String) -> None:
    _ = log_debug("gate_up_gemv.refusal", what + ": " + detail)
    print("REFUSAL gate_up_gemv_mojo: ", what, ": ", detail, sep="")
    exit(2)


def gate_up_block_dot(
    w32: Pointer[UInt32, MutAnyOrigin],
    bw: Int,
    half: Int,
    w0_off: Int,
    xa: SIMD[DType.float32, 4],
    xbq: SIMD[DType.float32, 4],
    xc: SIMD[DType.float32, 4],
    xd: SIMD[DType.float32, 4],
    sa: Float32,
    sb: Float32,
    sc_: Float32,
    sd: Float32,
) -> Float32:
    # One row's contribution from one super-block, for ONE
    # of the two tensors: k1_gemv_kernel's inline expression
    # factored. The thread serves sub-blocks 2h, 2h+1 (the
    # low pair, chunk h) and 2h+4, 2h+5 (the high pair,
    # chunk h + 2) of the block; k1_w32_scales returns each
    # pair as (scale, scale, min, min).
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var pair_lo = k1_w32_scales(hdr[1], hdr[2], hdr[3], half)
    var pair_hi = k1_w32_scales(hdr[1], hdr[2], hdr[3], half + 2)
    var q0 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off))
    var q1 = unpack_q_f32(w32.unsafe_load[width=1](bw + w0_off + 16))
    return d * (
        pair_lo[0] * (q0[0] * xa).reduce_add()
        + pair_lo[1] * (q0[1] * xbq).reduce_add()
        + pair_hi[0] * (q1[0] * xc).reduce_add()
        + pair_hi[1] * (q1[1] * xd).reduce_add()
    ) - dmin * (
        pair_lo[2] * sa + pair_lo[3] * sb + pair_hi[2] * sc_ + pair_hi[3] * sd
    )


def gate_up_gemv_kernel(
    w_gate: Pointer[UInt8, MutAnyOrigin],
    w_up: Pointer[UInt8, MutAnyOrigin],
    x: Pointer[Float32, MutAnyOrigin],
    y_gate: Pointer[Float32, MutAnyOrigin],
    y_up: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
):
    # One workgroup covers ROWS_PER_WG row indices and
    # computes BOTH tensors' rows at those indices: four
    # accumulators (gate/up x the tile's two indices), the
    # activation quads and their sums loaded once per
    # super-block and shared by all four. Reduction is K1's:
    # segmented butterfly inside each 16-thread group, then
    # the shared finish across groups, per accumulator.
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var half = t // 8
    var w0_off = 4 + 8 * half + (t % 8)
    var yv = 16 * half + (t % 8)
    var blocks_per_row = Int(cols) // SB_ELEMS
    var row0 = Int(block_idx.x) * ROWS_PER_WG
    var wg = w_gate.unsafe_bitcast[UInt32]()
    var wu = w_up.unsafe_bitcast[UInt32]()
    var shared = stack_allocation[
        2 * ROWS_PER_WG * GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    var acc_g0 = Float32(0.0)
    var acc_u0 = Float32(0.0)
    var acc_g1 = Float32(0.0)
    var acc_u1 = Float32(0.0)
    for blk in range(group, blocks_per_row, GROUPS):
        var xb = blk * SB_ELEMS + yv * 4
        var xa = x.unsafe_load[width=4](xb)
        var xbq = x.unsafe_load[width=4](xb + 32)
        var xc = x.unsafe_load[width=4](xb + 128)
        var xd = x.unsafe_load[width=4](xb + 160)
        var sa = xa.reduce_add()
        var sb = xbq.reduce_add()
        var sc_ = xc.reduce_add()
        var sd = xd.reduce_add()
        var bw_g0 = (row0 * blocks_per_row + blk) * SB_WORDS
        var bw_u0 = bw_g0
        var bw_g1 = ((row0 + 1) * blocks_per_row + blk) * SB_WORDS
        var bw_u1 = bw_g1
        acc_g0 += gate_up_block_dot(
            wg, bw_g0, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
        )
        acc_u0 += gate_up_block_dot(
            wu, bw_u0, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
        )
        acc_g1 += gate_up_block_dot(
            wg, bw_g1, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
        )
        acc_u1 += gate_up_block_dot(
            wu, bw_u1, half, w0_off, xa, xbq, xc, xd, sa, sb, sc_, sd
        )
    acc_g0 += shuffle_xor(acc_g0, UInt32(1))
    acc_g0 += shuffle_xor(acc_g0, UInt32(2))
    acc_g0 += shuffle_xor(acc_g0, UInt32(4))
    acc_g0 += shuffle_xor(acc_g0, UInt32(8))
    acc_u0 += shuffle_xor(acc_u0, UInt32(1))
    acc_u0 += shuffle_xor(acc_u0, UInt32(2))
    acc_u0 += shuffle_xor(acc_u0, UInt32(4))
    acc_u0 += shuffle_xor(acc_u0, UInt32(8))
    acc_g1 += shuffle_xor(acc_g1, UInt32(1))
    acc_g1 += shuffle_xor(acc_g1, UInt32(2))
    acc_g1 += shuffle_xor(acc_g1, UInt32(4))
    acc_g1 += shuffle_xor(acc_g1, UInt32(8))
    acc_u1 += shuffle_xor(acc_u1, UInt32(1))
    acc_u1 += shuffle_xor(acc_u1, UInt32(2))
    acc_u1 += shuffle_xor(acc_u1, UInt32(4))
    acc_u1 += shuffle_xor(acc_u1, UInt32(8))
    if t == 0:
        shared[unsafe_offset=group] = acc_g0
        shared[unsafe_offset=GROUPS + group] = acc_u0
        shared[unsafe_offset=2 * GROUPS + group] = acc_g1
        shared[unsafe_offset=3 * GROUPS + group] = acc_u1
    barrier()
    if lane == 0:
        var s_g0 = Float32(0.0)
        var s_u0 = Float32(0.0)
        var s_g1 = Float32(0.0)
        var s_u1 = Float32(0.0)
        for g in range(GROUPS):
            s_g0 += shared[unsafe_offset=g]
            s_u0 += shared[unsafe_offset=GROUPS + g]
            s_g1 += shared[unsafe_offset=2 * GROUPS + g]
            s_u1 += shared[unsafe_offset=3 * GROUPS + g]
        y_gate[unsafe_offset=row0] = s_g0
        y_up[unsafe_offset=row0] = s_u0
        y_gate[unsafe_offset=row0 + 1] = s_g1
        y_up[unsafe_offset=row0 + 1] = s_u1


def gate_up_gemv_cpu(
    w_gate: List[UInt8],
    w_up: List[UInt8],
    x: List[Float32],
    rows: Int,
    cols: Int,
) raises -> Tuple[List[Float32], List[Float32]]:
    """The fused pair on the host: exactly the two K1 CPU
    GEMVs (the fusion changes launch structure, never the
    math), so the twin's outputs are bit-identical to the
    separate projections by construction."""
    var gate = k1_gemv_cpu(w_gate, x, rows, cols)
    var up = k1_gemv_cpu(w_up, x, rows, cols)
    _ = log_debug(
        "gate_up_gemv.cpu", "ran " + String(rows) + " rows x " + String(cols)
    )
    return (gate^, up^)


def read_file_exact(path: String, expected: Int) raises -> List[UInt8]:
    with open(path, "r") as f:
        var data = f.read_bytes(expected + 1)
        if len(data) != expected:
            print(
                "REFUSAL gate_up_gemv_mojo: fixture size mismatch: ",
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

def arg_int(args: List[String], flag: String, default: String) -> Int:
    """arg_value with the numeric validation routed through
    refuse(): a non-integer value is a named refusal with
    exit 2, never an unhandled Int() crash."""
    var raw = arg_value(args, flag, default)
    try:
        return Int(raw)
    except:
        refuse("bad value", flag + " must be an integer, got " + raw)
        return 0



def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        refuse(
            "usage",
            (
                "gate_up_gemv <fixture_dir> [--rows N] [--cols N]"
                " [--iters N] [--warmup N]"
            ),
        )
    var fixture_dir = args[1]
    var rows = arg_int(args, "--rows", "19968")
    var cols = arg_int(args, "--cols", "6656")
    var iters = arg_int(args, "--iters", "0")
    var warmup = arg_int(args, "--warmup", "3")
    if cols % SB_ELEMS != 0:
        refuse(
            "bad shape",
            "cols must be a multiple of 256 (Q4_K super-block), got "
            + String(cols),
        )
    if rows % ROWS_PER_WG != 0:
        refuse(
            "bad shape",
            "rows must be a multiple of the 2-pair workgroup tile, got "
            + String(rows),
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    var weights_bytes = rows * row_bytes
    var gate_host = read_file_exact(
        fixture_dir + "/weights_gate_q4k.bin", weights_bytes
    )
    var up_host = read_file_exact(
        fixture_dir + "/weights_up_q4k.bin", weights_bytes
    )
    var x_host = read_file_exact(fixture_dir + "/input_f32.bin", cols * 4)
    _ = log_debug(
        "gate_up_gemv.load",
        "fixture dir "
        + fixture_dir
        + " weights "
        + String(weights_bytes)
        + " bytes x2",
    )

    var ctx = DeviceContext()
    var wg_dev = ctx.enqueue_create_buffer[DType.uint8](weights_bytes)
    var wu_dev = ctx.enqueue_create_buffer[DType.uint8](weights_bytes)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](cols)
    var og_dev = ctx.enqueue_create_buffer[DType.float32](rows)
    var ou_dev = ctx.enqueue_create_buffer[DType.float32](rows)
    var wg_src = ctx.enqueue_create_host_buffer[DType.uint8](weights_bytes)
    var wu_src = ctx.enqueue_create_host_buffer[DType.uint8](weights_bytes)
    var x_src = ctx.enqueue_create_host_buffer[DType.float32](cols)
    for i in range(weights_bytes):
        wg_src[i] = gate_host[i]
        wu_src[i] = up_host[i]
    for i in range(cols):
        var p = x_host.unsafe_ptr().unsafe_bitcast[Float32]()
        x_src[i] = p[unsafe_offset=i]
    ctx.enqueue_copy(src_buf=wg_src, dst_buf=wg_dev)
    ctx.enqueue_copy(src_buf=wu_src, dst_buf=wu_dev)
    ctx.enqueue_copy(src_buf=x_src, dst_buf=x_dev)

    ctx.enqueue_function[gate_up_gemv_kernel](
        wg_dev,
        wu_dev,
        x_dev,
        og_dev,
        ou_dev,
        Int32(cols),
        grid_dim=rows // ROWS_PER_WG,
        block_dim=THREADS,
    )
    ctx.synchronize()
    _ = log_debug("gate_up_gemv.run", "correctness launch done")

    var og_host = ctx.enqueue_create_host_buffer[DType.float32](rows)
    var ou_host = ctx.enqueue_create_host_buffer[DType.float32](rows)
    ctx.enqueue_copy(src_buf=og_dev, dst_buf=og_host)
    ctx.enqueue_copy(src_buf=ou_dev, dst_buf=ou_host)
    ctx.synchronize()
    var gate_bytes = List[UInt8](capacity=rows * 4)
    gate_bytes.resize(rows * 4, UInt8(0))
    var up_bytes = List[UInt8](capacity=rows * 4)
    up_bytes.resize(rows * 4, UInt8(0))
    var gp = gate_bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    var up = up_bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(rows):
        gp[unsafe_offset=i] = og_host[i]
        up[unsafe_offset=i] = ou_host[i]
    with open(fixture_dir + "/mojo_gate_f32.bin", "w") as f:
        f.write_bytes(gate_bytes)
    with open(fixture_dir + "/mojo_up_f32.bin", "w") as f:
        f.write_bytes(up_bytes)
    print("MOJO_OUT wrote gate+up", rows, "f32 each")

    if iters > 0:
        for _ in range(warmup):
            ctx.enqueue_function[gate_up_gemv_kernel](
                wg_dev,
                wu_dev,
                x_dev,
                og_dev,
                ou_dev,
                Int32(cols),
                grid_dim=rows // ROWS_PER_WG,
                block_dim=THREADS,
            )
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(iters):
            ctx.enqueue_function[gate_up_gemv_kernel](
                wg_dev,
                wu_dev,
                x_dev,
                og_dev,
                ou_dev,
                Int32(cols),
                grid_dim=rows // ROWS_PER_WG,
                block_dim=THREADS,
            )
        ctx.synchronize()
        var elapsed = Float64(perf_counter_ns() - t0) / 1.0e9
        var streamed = Float64(2 * weights_bytes) * Float64(iters)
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
