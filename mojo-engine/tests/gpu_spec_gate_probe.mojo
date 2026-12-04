# gpu_spec_gate_probe.mojo - the GPU-SPEC compile gate's
# launch probe. NOT a TestSuite file and never run on a
# host: tests/gpu_spec_compile_gate.sh COMPILES it for
# gfx1100 with --emit asm and checks that every new device
# kernel of the wave has an .amdgcn sidecar in the
# artifact. Its main() enqueues each new kernel exactly
# once with dummy buffers:
#
#   - the verify GEMV class's new kernels (Q5_K, Q6_K,
#     F32, F16) from kernels/verify_gemv.mojo,
#   - the device KV checkpoint's row-copy kernel from
#     gpu/device_kv.mojo,
#   - the draft exception kernels (NEOX RoPE, block
#     scores, block attend) from spec/gpu_dflash_kernels.
#
# Wave P2 adds the device row argmax kernel from
# spec/gpu_argmax.mojo (the greedy finish's reduction).
#
# On a GPU-less host DeviceContext creation would fail
# loudly; that is fine, the gate never executes this
# binary. The host-side chain (session, speculator,
# runner arm) is compile-checked by the gate's second
# step, a full build of the runner - the step that would
# have caught a bad import hiding behind lazy resolution.

from max.gpu.host import DeviceContext

from gpu.device_kv import kv_row_copy_kernel
from kernels.verify_gemv.verify_gemv import (
    verify_gemv_kernel_f16,
    verify_gemv_kernel_f32,
    verify_gemv_kernel_q5k,
    verify_gemv_kernel_q6k,
)
from spec.gpu_argmax import row_argmax_kernel
from spec.gpu_dflash_kernels import (
    dflash_block_attend_kernel,
    dflash_block_scores_kernel,
    dflash_rope_neox_kernel,
)


def main() raises:
    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](210 * 16 * 2)
    var xs_dev = ctx.enqueue_create_buffer[DType.float32](8 * 512)
    var y_dev = ctx.enqueue_create_buffer[DType.float32](8 * 16)
    var pos_dev = ctx.enqueue_create_buffer[DType.int32](16)
    var layout_dev = ctx.enqueue_create_buffer[DType.int32](6)
    ctx.enqueue_function[verify_gemv_kernel_q5k](
        w_dev, xs_dev, y_dev, Int32(512), Int32(8), Int32(16),
        grid_dim=16, block_dim=128,
    )
    ctx.enqueue_function[verify_gemv_kernel_q6k](
        w_dev, xs_dev, y_dev, Int32(512), Int32(8), Int32(16),
        grid_dim=16, block_dim=256,
    )
    ctx.enqueue_function[verify_gemv_kernel_f32](
        xs_dev, xs_dev, y_dev, Int32(512), Int32(8), Int32(16),
        grid_dim=16, block_dim=256,
    )
    ctx.enqueue_function[verify_gemv_kernel_f16](
        w_dev, xs_dev, y_dev, Int32(512), Int32(8), Int32(16),
        grid_dim=16, block_dim=256,
    )
    ctx.enqueue_function[kv_row_copy_kernel](
        xs_dev, xs_dev, Int32(512), Int32(0), Int32(0),
        grid_dim=1, block_dim=256,
    )
    ctx.enqueue_function[dflash_rope_neox_kernel](
        xs_dev, xs_dev, pos_dev, Int32(8), Int32(128), Float32(500000.0),
        grid_dim=8, block_dim=256,
    )
    ctx.enqueue_function[dflash_block_scores_kernel](
        xs_dev, xs_dev, xs_dev, xs_dev, layout_dev,
        Int32(0), Int32(16), Int32(16), Int32(32), Int32(4), Int32(128),
        Float32(0.08838835), Int32(0), Int32(0), Int32(0),
        grid_dim=16, block_dim=256,
    )
    ctx.enqueue_function[dflash_block_attend_kernel](
        xs_dev, xs_dev, xs_dev, xs_dev, layout_dev,
        Int32(0), Int32(16), Int32(32), Int32(4), Int32(128),
        grid_dim=512, block_dim=128,
    )
    var idx_dev = ctx.enqueue_create_buffer[DType.int32](16)
    ctx.enqueue_function[row_argmax_kernel](
        xs_dev, idx_dev, Int32(512),
        grid_dim=16, block_dim=256,
    )
    ctx.synchronize()
    print("gpu spec gate probe launched")
