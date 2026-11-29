# wmma_gate_probe.mojo - the Trap 2 gate's launch probe
# (Wave F2). NOT a TestSuite file and never run on a host:
# tests/wmma_disasm_gate.sh COMPILES it for gfx1100 with
# --emit asm and counts v_wmma_* opcodes in the per-kernel
# .amdgcn sidecars. Its main() enqueues all three WMMA
# prefill kernels exactly as the layer dispatch does, so
# every kernel the engine can launch on the WMMA path is
# present in the compiled artifact the gate inspects. On a
# GPU-less host DeviceContext creation would fail loudly;
# that is fine, the gate never executes this binary.

from max.gpu.host import DeviceContext

from kernels.gemm_wmma import (
    q4k_gemm_wmma_kernel,
    q6k_gemm_wmma_kernel,
    q5k_gemm_wmma_kernel,
    wmma_grid,
    WMMA_THREADS,
)


def main() raises:
    var ctx = DeviceContext()
    var w_dev = ctx.enqueue_create_buffer[DType.uint8](144 * 16 * 2)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](16 * 512)
    var y_dev = ctx.enqueue_create_buffer[DType.float32](16 * 16)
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
    ctx.synchronize()
    print("wmma gate probe launched")
