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
#
# Relative-error definition for every bar stated in this
# module: rel = max_i |got_i - ref_i| / max(1.0, max_i |ref_i|),
# computed in Float64 over the whole output row. A bar
# "rel <= B" means exactly this quantity <= B. Per-element
# relative error is never used (it is undefined at ref_i = 0).
#
# this module's tests prove the twin, the T validator, and
# the layout helpers, and the kernel standalone-compiles for
# gfx1100.
#
# GPU-SPEC EXTENSION (the device verify forward's engine):
# the class now covers every slot dtype the target's
# projections use - Q5_K, Q6_K, F32, F16 beside Q4_K - each
# with the same shape of kernel (one workgroup per output
# row, the block's weight data loaded ONCE and shared by
# all T activation rows, per-T register accumulators, a
# shared-memory finish per T) built from that dtype's own
# proven GEMV helpers (q5k_packed_scales / q5k_qh_bit_quads,
# q6k_stream_quads), and a typed CPU twin
# (verify_gemv_cpu_typed) delegating per row to that
# dtype's CPU GEMV, bit-identical by construction.
# verify_gemv_device_u8 / verify_gemv_device_f32 are the
# launchers the verify forward calls; an unlisted dtype
# refuses spec_verify_dtype_unsupported by name. The new
# kernels' parity against their twins is the same family
# bar (rel <= 1e-4) and the same card-window obligation as
# the Q4_K kernel's; on host they are compile-gated.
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

from max.gpu.host import DeviceBuffer

from diag import log_debug
from kernels.standalone_cli.standalone_cli import (arg_int, arg_value, read_file_exact, refuse_with)
from gpu.context import GpuRuntime
from gpu.weights import DeviceSlotF32, DeviceSlotU8
from kernels.f32_gemv.f32_gemv import f16_gemv_cpu, f32_gemv_cpu
from kernels.k1_gemv.k1_gemv import (
    SB_BYTES,
    SB_ELEMS,
    SB_WORDS,
    f16_to_f32_gpu,
    k1_gemv_cpu,
    k1_w32_scales,
    unpack_q_f32,
)
from kernels.q5k_gemv.q5k_gemv import (
    q5k_gemv_cpu,
    q5k_packed_scales,
    q5k_qh_bit_quads,
    unpack4_f32 as q5k_unpack4_f32,
    SB_BYTES as Q5K_SB_BYTES,
    SB_ELEMS as Q5K_SB_ELEMS,
    SB_WORDS as Q5K_SB_WORDS,
)
from kernels.q6k_gemv.q6k_gemv import (
    load_word as q6k_load_word,
    q6k_gemv_cpu,
    q6k_stream_quads,
    signed_scale as q6k_signed_scale,
    SB_BYTES as Q6K_SB_BYTES,
    SB_ELEMS as Q6K_SB_ELEMS,
)

# ggml type ids: the single source is kernels/dequant
# (cycle-2 critic fix G380, S3-R01-F9).
from kernels.dequant.dequant import DT_F16, DT_F32, DT_Q4_K, DT_Q5_K, DT_Q6_K

# Q6_K verify geometry (q6k_gemv_kernel's assignment).
comptime Q6K_THREADS = 256
comptime Q6K_GROUP_THREADS = 16
comptime Q6K_GROUPS = Q6K_THREADS // Q6K_GROUP_THREADS
# Dense (F32/F16) verify geometry: threads stride the row.
comptime DENSE_THREADS = 256
comptime DENSE_WARPS = DENSE_THREADS // 32

comptime THREADS = 128
comptime GROUP_THREADS = 16
comptime GROUPS = THREADS // GROUP_THREADS
# Register-file capacity for the per-T partials. NOT the
# policy range: the configured [min_t, max_t] must fit under
# it (verify_check_t refuses otherwise, by name).
comptime VERIFY_T_CAP = 8


def verify_check_t(t: Int, min_t: Int, max_t: Int) raises -> Int:
    """Validate a verify block width against the configured
    range and the compiled register capacity. Returns t.
    Refuses BY NAME (spec_verify_t_out_of_range) - a verify
    forward outside the small-T band is a different kernel
    class's job, never a silent reroute. The configured
    range's own sanity is checked first (cycle-3 fix
    G300), so a broken range refuses as not-a-range
    instead of blaming every T against it."""
    if min_t <= 0 or max_t < min_t:
        raise Error(
            "spec_verify_t_out_of_range: configured verify range ["
            + String(min_t)
            + ", "
            + String(max_t)
            + "] is not a range"
        )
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


# ---------------------------------------------------------------------------
# GPU-SPEC extension: the remaining slot dtypes (Q5_K, Q6_K,
# F32, F16), their kernels, the typed twin, and the device
# launchers. See the module header.
# ---------------------------------------------------------------------------


def verify_block_dot_q5k_t(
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
    """One Q5_K super-block's contribution to all T rows of
    one output row: q5k_block_dot's expression with the
    block's header, packed scales, fifth-bit quads, and qs
    words loaded ONCE (this function) and only the
    activation quads per T. yv follows q5k_gemv_kernel's
    assignment (w0_off = 12 + 8*half + v, yv = 16*half + v).
    """
    var yv = w0_off - 12 + 8 * half
    var xb = blk * Q5K_SB_ELEMS + yv * 4
    var hdr = w32.unsafe_load[width=4](bw)
    var d = f16_to_f32_gpu(hdr[0] & 0xFFFF)
    var dmin = f16_to_f32_gpu(hdr[0] >> 16)
    var scales = q5k_packed_scales(hdr[1], hdr[2], hdr[3], half)
    var qh_off = w0_off - 8 - 8 * half
    var bits = q5k_qh_bit_quads(w32.unsafe_load[width=1](bw + qh_off), half)
    var w0 = w32.unsafe_load[width=1](bw + w0_off)
    var w1 = w32.unsafe_load[width=1](bw + w0_off + 16)
    var qa = q5k_unpack4_f32(w0 & 0x0F0F0F0F) + Float32(16.0) * bits[0]
    var qb = q5k_unpack4_f32((w0 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[1]
    var qc = q5k_unpack4_f32(w1 & 0x0F0F0F0F) + Float32(16.0) * bits[2]
    var qd = q5k_unpack4_f32((w1 >> 4) & 0x0F0F0F0F) + Float32(16.0) * bits[3]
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
            scales[0][0] * (qa * xa).reduce_add()
            + scales[0][1] * (qb * xbq).reduce_add()
            + scales[1][0] * (qc * xc).reduce_add()
            + scales[1][1] * (qd * xd).reduce_add()
        ) - dmin * (
            scales[0][2] * sa
            + scales[0][3] * sb
            + scales[1][2] * sc_
            + scales[1][3] * sd
        )
        acc[unsafe_offset=t] = acc[unsafe_offset=t] + partial


def verify_gemv_kernel_q5k(
    w: Pointer[UInt8, MutAnyOrigin],
    xs: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    t_count: Int32,
    rows_total: Int32,
):
    # verify_gemv_kernel's skeleton at q5k_gemv_kernel's
    # thread assignment: one workgroup per output row, groups
    # stride the row's super-blocks, per-T partials butterfly
    # inside each aligned 16 and finish through shared memory
    # per T.
    var lane = Int(thread_idx.x)
    var group = lane // GROUP_THREADS
    var t = lane % GROUP_THREADS
    var half = t // 8
    var w0_off = 12 + 8 * half + (t % 8)
    var blocks_per_row = Int(cols) // Q5K_SB_ELEMS
    var row = Int(block_idx.x)
    var w32 = w.unsafe_bitcast[UInt32]()
    var acc = stack_allocation[VERIFY_T_CAP, Float32]()
    for i in range(VERIFY_T_CAP):
        acc[unsafe_offset=i] = Float32(0.0)
    for blk in range(group, blocks_per_row, GROUPS):
        var bw = (row * blocks_per_row + blk) * Q5K_SB_WORDS
        verify_block_dot_q5k_t(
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


def verify_gemv_kernel_q6k(
    w: Pointer[UInt8, MutAnyOrigin],
    xs: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    t_count: Int32,
    rows_total: Int32,
):
    # q6k_gemv_kernel's assignment and per-block expression,
    # refactored over T: the thread's quant quads, super
    # scale, and sub-block scales load once per super-block;
    # only the activation quads are per T. Reduction mirrors
    # the Q6_K kernel's (segmented butterfly in each 16,
    # shared finish), per T.
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var group = lane // Q6K_GROUP_THREADS
    var t = lane % Q6K_GROUP_THREADS
    var half = t // 8
    var v_in = t % 8
    var ql0_off = 64 * half + 4 * v_in
    var qh_off = 128 + 32 * half + 4 * v_in
    var yv = 32 * half + v_in
    var s_off = 8 * half + v_in // 4
    var blocks_per_row = Int(cols) // Q6K_SB_ELEMS
    var base = row * blocks_per_row * Q6K_SB_BYTES
    var w16 = w.unsafe_bitcast[UInt16]()
    var acc = stack_allocation[VERIFY_T_CAP, Float32]()
    for i in range(VERIFY_T_CAP):
        acc[unsafe_offset=i] = Float32(0.0)
    for blk in range(group, blocks_per_row, Q6K_GROUPS):
        var xb = blk * Q6K_SB_ELEMS + yv * 4
        var sb_off = base + blk * Q6K_SB_BYTES
        var quads = q6k_stream_quads(
            q6k_load_word(w16, sb_off + ql0_off),
            q6k_load_word(w16, sb_off + ql0_off + 32),
            q6k_load_word(w16, sb_off + qh_off),
        )
        var d = f16_to_f32_gpu(
            UInt32(w16.unsafe_load[width=1]((sb_off + 208) // 2))
        )
        var sc_base = sb_off + 192 + s_off
        var s0 = q6k_signed_scale(w, sc_base)
        var s1 = q6k_signed_scale(w, sc_base + 2)
        var s2 = q6k_signed_scale(w, sc_base + 4)
        var s3 = q6k_signed_scale(w, sc_base + 6)
        for tt in range(Int(t_count)):
            var xbase = tt * Int(cols) + xb
            var xa = xs.unsafe_load[width=4](xbase)
            var xbq = xs.unsafe_load[width=4](xbase + 32)
            var xc = xs.unsafe_load[width=4](xbase + 64)
            var xd = xs.unsafe_load[width=4](xbase + 96)
            var partial = d * (
                s0 * (quads[0] * xa).reduce_add()
                + s1 * (quads[1] * xbq).reduce_add()
                + s2 * (quads[2] * xc).reduce_add()
                + s3 * (quads[3] * xd).reduce_add()
            )
            acc[unsafe_offset=tt] = acc[unsafe_offset=tt] + partial
    var shared = stack_allocation[
        VERIFY_T_CAP * Q6K_GROUPS, Float32, address_space=AddressSpace.SHARED
    ]()
    for tt in range(Int(t_count)):
        var a = acc[unsafe_offset=tt]
        a += shuffle_xor(a, UInt32(1))
        a += shuffle_xor(a, UInt32(2))
        a += shuffle_xor(a, UInt32(4))
        a += shuffle_xor(a, UInt32(8))
        if t == 0:
            shared[unsafe_offset=tt * Q6K_GROUPS + group] = a
    barrier()
    if lane == 0:
        for tt in range(Int(t_count)):
            var s = Float32(0.0)
            for g in range(Q6K_GROUPS):
                s += shared[unsafe_offset=tt * Q6K_GROUPS + g]
            y[
                unsafe_offset=verify_output_index(
                    tt, row, Int(rows_total)
                )
            ] = s


def _verify_dense_finish(
    y: Pointer[Float32, MutAnyOrigin],
    acc: Pointer[Float32, MutUntrackedOrigin],
    t_count: Int,
    rows_total: Int,
):
    """The dense kernels' finish, shared by the F32 and F16
    forms: warp butterfly per T, one shared slot per
    (T, warp), lane 0 sums the warps into the token-major
    output. Reads the caller's thread/block indices."""
    var lane = Int(thread_idx.x)
    var warp = lane // 32
    var shared = stack_allocation[
        VERIFY_T_CAP * DENSE_WARPS, Float32, address_space=AddressSpace.SHARED
    ]()
    for tt in range(t_count):
        var a = acc[unsafe_offset=tt]
        a += shuffle_xor(a, UInt32(16))
        a += shuffle_xor(a, UInt32(8))
        a += shuffle_xor(a, UInt32(4))
        a += shuffle_xor(a, UInt32(2))
        a += shuffle_xor(a, UInt32(1))
        if lane % 32 == 0:
            shared[unsafe_offset=tt * DENSE_WARPS + warp] = a
    barrier()
    if lane == 0:
        var row = Int(block_idx.x)
        for tt in range(t_count):
            var s = Float32(0.0)
            for wp in range(DENSE_WARPS):
                s += shared[unsafe_offset=tt * DENSE_WARPS + wp]
            y[
                unsafe_offset=verify_output_index(tt, row, rows_total)
            ] = s


def verify_gemv_kernel_f32(
    w: Pointer[Float32, MutAnyOrigin],
    xs: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    t_count: Int32,
    rows_total: Int32,
):
    # Dense F32: one workgroup per output row, threads
    # stride the row's columns, per-T accumulators, the
    # shared dense finish. The weight row streams once;
    # activations are per T (dense weights have no block
    # structure to share beyond the row itself).
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var acc = stack_allocation[VERIFY_T_CAP, Float32]()
    for i in range(VERIFY_T_CAP):
        acc[unsafe_offset=i] = Float32(0.0)
    var c = lane
    while c < Int(cols):
        var wv = w[unsafe_offset=row * Int(cols) + c]
        for tt in range(Int(t_count)):
            acc[unsafe_offset=tt] = (
                acc[unsafe_offset=tt]
                + wv * xs[unsafe_offset=tt * Int(cols) + c]
            )
        c += DENSE_THREADS
    _verify_dense_finish(y, acc, Int(t_count), Int(rows_total))


def verify_gemv_kernel_f16(
    w: Pointer[UInt8, MutAnyOrigin],
    xs: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
    cols: Int32,
    t_count: Int32,
    rows_total: Int32,
):
    # Dense F16 storage: the F32 kernel's shape with the
    # weight element decoded from its f16 bits per read
    # (f16_gemv_cpu's exact decode).
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var w16 = w.unsafe_bitcast[UInt16]()
    var acc = stack_allocation[VERIFY_T_CAP, Float32]()
    for i in range(VERIFY_T_CAP):
        acc[unsafe_offset=i] = Float32(0.0)
    var c = lane
    while c < Int(cols):
        var wv = f16_to_f32_gpu(
            UInt32(w16.unsafe_load[width=1](row * Int(cols) + c))
        )
        for tt in range(Int(t_count)):
            acc[unsafe_offset=tt] = (
                acc[unsafe_offset=tt]
                + wv * xs[unsafe_offset=tt * Int(cols) + c]
            )
        c += DENSE_THREADS
    _verify_dense_finish(y, acc, Int(t_count), Int(rows_total))


def verify_gemv_cpu_typed(
    type_id: Int,
    w_bytes: List[UInt8],
    w_values: List[Float32],
    xs: List[Float32],
    rows: Int,
    cols: Int,
    t_count: Int,
    min_t: Int,
    max_t: Int,
) raises -> List[Float32]:
    """The typed host twin: T rows through one slot of any
    supported dtype, output [T][rows] token-major.

    Delegates per row to the dtype's own CPU GEMV
    (k1/q5k/q6k/f32/f16), so the twin is bit-identical to
    the decode GEMV per row BY CONSTRUCTION for every dtype,
    exactly the Q4_K twin's argument. Q4_K routes through
    verify_gemv_cpu itself. An unlisted dtype refuses
    spec_verify_dtype_unsupported by name."""
    _ = verify_check_t(t_count, min_t, max_t)
    if len(xs) != t_count * cols:
        raise Error(
            "spec_verify_bad_shape: verify inputs have "
            + String(len(xs))
            + " f32, expected T * cols = "
            + String(t_count * cols)
        )
    if type_id == DT_Q4_K:
        return verify_gemv_cpu(w_bytes, xs, rows, cols, t_count, min_t, max_t)
    if (
        type_id != DT_Q5_K
        and type_id != DT_Q6_K
        and type_id != DT_F32
        and type_id != DT_F16
    ):
        raise Error(
            "spec_verify_dtype_unsupported: ggml type id "
            + String(type_id)
            + " has no verify GEMV; the class covers Q4_K,"
            + " Q5_K, Q6_K, F32, F16"
        )
    var out = List[Float32](capacity=t_count * rows)
    out.resize(t_count * rows, Float32(0.0))
    for t in range(t_count):
        var x = List[Float32](capacity=cols)
        for i in range(cols):
            x.append(xs[t * cols + i])
        var y: List[Float32]
        if type_id == DT_Q5_K:
            y = q5k_gemv_cpu(w_bytes, x, rows, cols)
        elif type_id == DT_Q6_K:
            y = q6k_gemv_cpu(w_bytes, x, rows, cols)
        elif type_id == DT_F32:
            y = f32_gemv_cpu(w_values, x, rows, cols)
        else:
            y = f16_gemv_cpu(w_bytes, x, rows, cols)
        for r in range(rows):
            out[verify_output_index(t, r, rows)] = y[r]
    _ = log_debug(
        "verify_gemv.cpu.typed",
        "ran type="
        + String(type_id)
        + " T="
        + String(t_count)
        + " rows="
        + String(rows)
        + " cols="
        + String(cols),
    )
    return out^


def verify_gemv_device_u8(
    mut rt: GpuRuntime,
    view: DeviceSlotU8,
    xs_buf: DeviceBuffer[DType.float32],
    t_count: Int,
    min_t: Int,
    max_t: Int,
) raises -> DeviceBuffer[DType.float32]:
    """Launch the verify GEMV for one byte-stored slot
    (Q4_K / Q5_K / Q6_K / F16) over a resident [T][cols]
    activation buffer; returns the resident [T][rows]
    output (the caller releases it with rt.release_f32 at
    t_count * rows). T is validated by name before any
    launch; an unlisted dtype refuses
    spec_verify_dtype_unsupported."""
    _ = verify_check_t(t_count, min_t, max_t)
    if (
        view.type_id != DT_Q4_K
        and view.type_id != DT_Q5_K
        and view.type_id != DT_Q6_K
        and view.type_id != DT_F16
    ):
        raise Error(
            "spec_verify_dtype_unsupported: "
            + view.name
            + " has ggml type id "
            + String(view.type_id)
            + "; the byte verify path covers Q4_K, Q5_K,"
            + " Q6_K, F16 (F32 slots take verify_gemv_device_f32)"
        )
    if view.rows <= 0 or view.cols <= 0:
        raise Error(
            "spec_verify_bad_shape: "
            + view.name
            + " has non-positive shape "
            + String(view.rows)
            + "x"
            + String(view.cols)
        )
    if len(xs_buf) != t_count * view.cols:
        raise Error(
            "spec_verify_bad_shape: "
            + view.name
            + " expects an input of "
            + String(t_count * view.cols)
            + " elements (T x cols), got "
            + String(len(xs_buf))
        )
    if view.type_id != DT_F16 and view.cols % SB_ELEMS != 0:
        raise Error(
            "spec_verify_bad_shape: "
            + view.name
            + " has cols "
            + String(view.cols)
            + ", not a multiple of the 256-element super-block"
        )
    var y_dev = rt.acquire_f32(t_count * view.rows)
    if view.type_id == DT_Q4_K:
        rt.ctx.enqueue_function[verify_gemv_kernel](
            view.buffer,
            xs_buf,
            y_dev,
            Int32(view.cols),
            Int32(t_count),
            Int32(view.rows),
            grid_dim=view.rows,
            block_dim=THREADS,
        )
    elif view.type_id == DT_Q5_K:
        rt.ctx.enqueue_function[verify_gemv_kernel_q5k](
            view.buffer,
            xs_buf,
            y_dev,
            Int32(view.cols),
            Int32(t_count),
            Int32(view.rows),
            grid_dim=view.rows,
            block_dim=THREADS,
        )
    elif view.type_id == DT_Q6_K:
        rt.ctx.enqueue_function[verify_gemv_kernel_q6k](
            view.buffer,
            xs_buf,
            y_dev,
            Int32(view.cols),
            Int32(t_count),
            Int32(view.rows),
            grid_dim=view.rows,
            block_dim=Q6K_THREADS,
        )
    else:  # DT_F16, validated above.
        rt.ctx.enqueue_function[verify_gemv_kernel_f16](
            view.buffer,
            xs_buf,
            y_dev,
            Int32(view.cols),
            Int32(t_count),
            Int32(view.rows),
            grid_dim=view.rows,
            block_dim=DENSE_THREADS,
        )
    _ = log_debug(
        "verify_gemv.device",
        "launched "
        + view.name
        + " type="
        + String(view.type_id)
        + " T="
        + String(t_count)
        + " rows="
        + String(view.rows),
    )
    return y_dev^


def verify_gemv_device_f32(
    mut rt: GpuRuntime,
    view: DeviceSlotF32,
    xs_buf: DeviceBuffer[DType.float32],
    t_count: Int,
    min_t: Int,
    max_t: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The F32 slot form of verify_gemv_device_u8."""
    _ = verify_check_t(t_count, min_t, max_t)
    if view.rows <= 0 or view.cols <= 0:
        raise Error(
            "gpu_layer_bad_shape: "
            + view.name
            + " has non-positive shape "
            + String(view.rows)
            + "x"
            + String(view.cols)
        )
    if len(xs_buf) != t_count * view.cols:
        raise Error(
            "gpu_layer_bad_shape: "
            + view.name
            + " expects an input of "
            + String(t_count * view.cols)
            + " elements (T x cols), got "
            + String(len(xs_buf))
        )
    var y_dev = rt.acquire_f32(t_count * view.rows)
    rt.ctx.enqueue_function[verify_gemv_kernel_f32](
        view.buffer,
        xs_buf,
        y_dev,
        Int32(view.cols),
        Int32(t_count),
        Int32(view.rows),
        grid_dim=view.rows,
        block_dim=DENSE_THREADS,
    )
    _ = log_debug(
        "verify_gemv.device",
        "launched "
        + view.name
        + " type=F32 T="
        + String(t_count)
        + " rows="
        + String(view.rows),
    )
    return y_dev^


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        refuse_with("verify_gemv", 
            "usage",
            (
                "verify_gemv <fixture_dir> [--rows N] [--cols N]"
                " [--t N] [--iters N] [--warmup N] [--out PATH]"
            ),
        )
    var fixture_dir = args[1]
    var rows = arg_int("verify_gemv", args, "--rows", "6656")
    var cols = arg_int("verify_gemv", args, "--cols", "6656")
    var t_count = arg_int("verify_gemv", args, "--t", "4")
    var iters = arg_int("verify_gemv", args, "--iters", "0")
    var warmup = arg_int("verify_gemv", args, "--warmup", "3")
    var out_path = arg_value(
        "verify_gemv", args, "--out", fixture_dir + "/mojo_verify_out_f32.bin"
    )
    if rows <= 0 or cols <= 0:
        raise Error(
            "gemv_zero_extent: verify_gemv got rows="
            + String(rows)
            + " cols="
            + String(cols)
        )
    try:
        _ = verify_check_t(t_count, 2, VERIFY_T_CAP)
    except e:
        refuse_with("verify_gemv", "bad T", String(e))
    if cols % SB_ELEMS != 0:
        refuse_with("verify_gemv", 
            "bad shape",
            "cols must be a multiple of 256 (Q4_K super-block), got "
            + String(cols),
        )
    var row_bytes = (cols // SB_ELEMS) * SB_BYTES
    var weights_bytes = rows * row_bytes
    var w_host = read_file_exact("verify_gemv", 
        fixture_dir + "/weights_q4k.bin", weights_bytes
    )
    var x_host = read_file_exact("verify_gemv", 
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
