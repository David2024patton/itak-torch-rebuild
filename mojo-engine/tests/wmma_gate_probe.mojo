# wmma_gate_probe.mojo - the Trap 2 gate's launch probe
# (Wave F2; extended by Wave W1 and Beat-It Wave 1).
# NOT a TestSuite file and never run on a host: tests/
# wmma_disasm_gate.sh COMPILES it for gfx1100 with
# --emit asm and counts v_wmma_* opcodes in the
# per-kernel .amdgcn sidecars. Its main() enqueues all
# seven WMMA prefill kernels (the three F2 kernels, the
# three W1 wide-tile kernels, and the Beat-It F16 wide
# kernel over pre-dequantized weights) exactly as the
# layer dispatch does, so every kernel the engine can
# launch on the WMMA paths is present in the compiled
# artifact the gate inspects. On a GPU-less host
# DeviceContext creation would fail loudly; that is
# fine, the gate never executes this binary.

from max.gpu.host import DeviceContext

from kernels.gemm_wmma import (
    q4k_gemm_wmma_kernel,
    q6k_gemm_wmma_kernel,
    q5k_gemm_wmma_kernel,
    wmma_grid,
    WMMA_THREADS,
)
from kernels.gemm_wmma_wide import (
    q4k_gemm_wmma_wide_kernel,
    q6k_gemm_wmma_wide_kernel,
    q5k_gemm_wmma_wide_kernel,
    wmma_wide_grid,
    WMMA_WIDE_THREADS,
)
from kernels.gemm_f16_wmma import f16_gemm_wmma_wide_kernel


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
    ctx.synchronize()
    print("wmma gate probe launched")
