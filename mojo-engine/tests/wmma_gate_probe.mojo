# wmma_gate_probe.mojo - the Trap 2 gate's launch probe
# (Wave F2; extended by Wave W1, Beat-It Wave 1,
# Beat-It Wave 2, and Beat-It Wave 4). NOT a TestSuite
# file and never run
# on a host: tests/wmma_disasm_gate.sh COMPILES it for
# gfx1100 with --emit asm and counts v_wmma_* opcodes
# in the per-kernel .amdgcn sidecars. Its main()
# enqueues all nine WMMA prefill kernels (the three
# F2 kernels, the three W1 wide-tile kernels, the
# Beat-It F16 wide kernel over pre-dequantized weights,
# the Beat-It Wave 2 big-tile F16 kernel, and the
# Beat-It Wave 4 double-buffered big-tile F16 kernel)
# exactly
# as the layer dispatch does, so every kernel the
# engine can launch on the WMMA paths is present in
# the compiled artifact the gate inspects. On a
# GPU-less host DeviceContext creation would fail
# loudly; that is fine, the gate never executes this
# binary.

from max.gpu.host import DeviceContext

from kernels.gemm.gemm_wmma import (
    q4k_gemm_wmma_kernel,
    q6k_gemm_wmma_kernel,
    q5k_gemm_wmma_kernel,
    wmma_grid,
    WMMA_THREADS,
)
from kernels.gemm.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_kernel,
    q6k_gemm_wmma_wide_kernel,
    q5k_gemm_wmma_wide_kernel,
    wmma_wide_grid,
    WMMA_WIDE_THREADS,
)
from kernels.gemm.gemm_f16_wmma import (
    f16_gemm_wmma_wide_kernel,
    f16_gemm_wmma_big_kernel,
    f16_gemm_wmma_big_dbuf_kernel,
    wmma_big_grid,
    WMMA_BIG_THREADS,
)


def main() raises:
    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](210 * 32 * 2)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](32 * 512)
    var y_dev = ctx.enqueue_create_buffer[DType.float32](32 * 32)
    ctx.enqueue_function[q4k_gemm_wmma_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(16),
        Int32(16),
        grid_dim=wmma_grid(16, 16),
        block_dim=WMMA_THREADS,
    )
    ctx.enqueue_function[q6k_gemm_wmma_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(16),
        Int32(16),
        grid_dim=wmma_grid(16, 16),
        block_dim=WMMA_THREADS,
    )
    ctx.enqueue_function[q5k_gemm_wmma_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(16),
        Int32(16),
        grid_dim=wmma_grid(16, 16),
        block_dim=WMMA_THREADS,
    )
    ctx.enqueue_function[q4k_gemm_wmma_wide_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(32),
        Int32(32),
        grid_dim=wmma_wide_grid(32, 32),
        block_dim=WMMA_WIDE_THREADS,
    )
    ctx.enqueue_function[q6k_gemm_wmma_wide_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(32),
        Int32(32),
        grid_dim=wmma_wide_grid(32, 32),
        block_dim=WMMA_WIDE_THREADS,
    )
    ctx.enqueue_function[q5k_gemm_wmma_wide_kernel](
        w_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(32),
        Int32(32),
        grid_dim=wmma_wide_grid(32, 32),
        block_dim=WMMA_WIDE_THREADS,
    )
    var w16_dev = ctx.enqueue_create_buffer[DType.float16](32 * 512)
    ctx.enqueue_function[f16_gemm_wmma_wide_kernel](
        w16_dev,
        x_dev,
        y_dev,
        Int32(512),
        Int32(32),
        Int32(32),
        grid_dim=wmma_wide_grid(32, 32),
        block_dim=WMMA_WIDE_THREADS,
    )
    var w16b_dev = ctx.enqueue_create_buffer[DType.float16](64 * 512)
    var xb_dev = ctx.enqueue_create_buffer[DType.float32](128 * 512)
    var yb_dev = ctx.enqueue_create_buffer[DType.float32](128 * 64)
    ctx.enqueue_function[f16_gemm_wmma_big_kernel](
        w16b_dev,
        xb_dev,
        yb_dev,
        Int32(512),
        Int32(128),
        Int32(64),
        grid_dim=wmma_big_grid(64, 128),
        block_dim=WMMA_BIG_THREADS,
    )
    ctx.enqueue_function[f16_gemm_wmma_big_dbuf_kernel](
        w16b_dev,
        xb_dev,
        yb_dev,
        Int32(512),
        Int32(128),
        Int32(64),
        grid_dim=wmma_big_grid(64, 128),
        block_dim=WMMA_BIG_THREADS,
    )
    ctx.synchronize()
    print("wmma gate probe launched")
