# dflash_block_proj.mojo - Wave P2: the DFlash draft's
# BLOCK projection - the route, the shape discipline, and
# the host twin the device path mirrors.
#
# The GPU-SPEC device draft forward projected every block
# row separately through the GEMV family: for one 16-row
# block, each of the 5 layers' 7 projections cost 16 slice
# copies + 16 GEMV launches + 16 place copies, and the fc
# and head projections paid the same per row. The filed
# GPU-SPEC verdict named that launch chain (not the math)
# as the speculative path's round cost. This module is the
# batched form's contract: ONE projection call over the
# whole block, with the kernel family chosen by a pure
# route function of the slot's (type, rows, cols):
#
#   gemm   - Q4_K / Q5_K / Q6_K / F32 with cols a multiple
#            of the 256-element kernel step (and Q4_K
#            output rows a multiple of the K1 workgroup
#            tile): the prefill GEMM family
#            (kernels/gemm.mojo, plain or register-tiled,
#            WMMA under the existing prefill flag). Its CPU
#            twins delegate per row to the GEMV twins.
#   verify - F16 (any cols; the GEMM family has no F16
#            form), F32 with cols off the GEMM step, Q4_K
#            with output rows off the K1 tile: the small-T
#            verify GEMV class (kernels/verify_gemv.mojo)
#            in chunks of at most VERIFY_T_CAP rows. Its
#            typed twin also delegates per row.
#
# Every route's host twin below is therefore BIT-IDENTICAL
# to applying draft_proj (spec/dflash_model.mojo) per row
# BY CONSTRUCTION, and the host tests assert exactly that,
# per dtype and across the chunk boundaries. The device
# launchers live in spec/gpu_dflash_model.mojo and mirror
# this module's route choice launch for launch; their
# parity against these twins is the kernel family bar,
# card-proven in the re-measure window the wave note
# scripts.
#
# Refusals: spec_dflash_block_shape (a K-quant slot whose
# cols are off the 256-element super-block step: no valid
# projection exists on ANY path for such a tensor - the
# GEMV twins read whole super-blocks too - so where the
# per-row path would silently truncate, this module
# refuses by name; also non-positive shapes),
# spec_dflash_bad_shape (block input length mismatch,
# draft_proj's own name for the same check),
# spec_dflash_unsupported_dtype (a type draft_proj itself
# refuses, same name). Diag: spec.dflash_block events.

from diag import log_debug
from telemetry import emit_span_oneshot
from kernels.gemm.gemm import (
    f32_gemm_cpu,
    q4k_gemm_cpu,
    q5k_gemm_cpu,
    q6k_gemm_cpu,
)
from kernels.k1_gemv.k1_gemv import ROWS_PER_WG as K1_ROWS_PER_WG
from kernels.verify_gemv.verify_gemv import VERIFY_T_CAP, verify_gemv_cpu_typed
from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    TensorSlot,
)

comptime DFLASH_BLOCK_ROUTE_GEMM = "gemm"
comptime DFLASH_BLOCK_ROUTE_VERIFY = "verify"

comptime _KERNEL_STEP = 256


def dflash_block_route(
    name: String, type_id: Int, rows: Int, cols: Int
) raises -> String:
    """The kernel family for one draft slot's block
    projection, as a pure function of the slot's shape
    (see the module header for the rules)."""
    if rows <= 0 or cols <= 0:
        raise Error(
            "spec_dflash_block_shape: "
            + name
            + " has non-positive shape "
            + String(rows)
            + "x"
            + String(cols)
        )
    if type_id == DT_F16:
        return String(DFLASH_BLOCK_ROUTE_VERIFY)
    if type_id == DT_F32:
        if cols % _KERNEL_STEP == 0:
            return String(DFLASH_BLOCK_ROUTE_GEMM)
        return String(DFLASH_BLOCK_ROUTE_VERIFY)
    if type_id == DT_Q4_K or type_id == DT_Q5_K or type_id == DT_Q6_K:
        if cols % _KERNEL_STEP != 0:
            raise Error(
                "spec_dflash_block_shape: "
                + name
                + " has cols "
                + String(cols)
                + ", not a multiple of the 256-element"
                + " super-block step; no projection path"
                + " reads a partial super-block"
            )
        if type_id == DT_Q4_K and rows % K1_ROWS_PER_WG != 0:
            return String(DFLASH_BLOCK_ROUTE_VERIFY)
        return String(DFLASH_BLOCK_ROUTE_GEMM)
    raise Error(
        "spec_dflash_unsupported_dtype: "
        + name
        + " has ggml type id "
        + String(type_id)
    )


def dflash_block_chunks(batch: Int) -> List[Int]:
    """Split a block width into verify-class chunks of at
    most VERIFY_T_CAP rows (the class's compiled register
    capacity): the chunk sizes, in order, covering batch
    exactly. An empty block splits to no chunks."""
    var chunks = List[Int]()
    var left = batch
    while left > 0:
        var take = VERIFY_T_CAP
        if take > left:
            take = left
        chunks.append(take)
        left -= take
    return chunks^


def dflash_block_proj_cpu(
    slot: TensorSlot, x: List[Float32], batch: Int
) raises -> List[Float32]:
    """The block projection on the host: [batch][cols] in,
    [batch][rows] out, token-major - the layout every
    route produces and the per-row path produces.

    The twin the device launchers mirror: GEMM route ->
    the GEMM CPU twin for the dtype; verify route -> the
    typed verify twin per chunk over that chunk's rows.
    Both delegate per row to the GEMV twins draft_proj
    calls, so this twin is bit-identical to _proj_rows
    over draft_proj by construction (asserted exactly in
    the host tests)."""
    if batch <= 0 or len(x) != batch * slot.cols:
        raise Error(
            "spec_dflash_bad_shape: block projection input has "
            + String(len(x))
            + " elements, expected batch * cols = "
            + String(batch)
            + " * "
            + String(slot.cols)
            + " for "
            + slot.name
        )
    var route = dflash_block_route(slot.name, slot.type_id, slot.rows, slot.cols)
    var out = List[Float32](capacity=batch * slot.rows)
    out.resize(batch * slot.rows, Float32(0.0))
    if route == DFLASH_BLOCK_ROUTE_GEMM:
        var y: List[Float32]
        if slot.type_id == DT_Q4_K:
            y = q4k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
        elif slot.type_id == DT_Q6_K:
            y = q6k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
        elif slot.type_id == DT_Q5_K:
            y = q5k_gemm_cpu(slot.bytes, x, batch, slot.rows, slot.cols)
        else:
            y = f32_gemm_cpu(slot.values, x, batch, slot.rows, slot.cols)
        if len(y) != batch * slot.rows:
            raise Error(
                "spec_dflash_bad_shape: block projection twin for "
                + slot.name
                + " returned "
                + String(len(y))
                + " elements, expected batch * rows = "
                + String(batch * slot.rows)
            )
        for i in range(len(y)):
            out[i] = y[i]
    else:
        var chunks = dflash_block_chunks(batch)
        var c0 = 0
        for ci in range(len(chunks)):
            var cn = chunks[ci]
            var chunk_x = List[Float32](capacity=cn * slot.cols)
            for i in range(cn * slot.cols):
                chunk_x.append(x[c0 * slot.cols + i])
            var y = verify_gemv_cpu_typed(
                slot.type_id,
                slot.bytes,
                slot.values,
                chunk_x,
                slot.rows,
                slot.cols,
                cn,
                1,
                VERIFY_T_CAP,
            )
            if len(y) != cn * slot.rows:
                raise Error(
                    "spec_dflash_bad_shape: block projection chunk twin for "
                    + slot.name
                    + " returned "
                    + String(len(y))
                    + " elements, expected chunk * rows = "
                    + String(cn * slot.rows)
                )
            for i in range(cn * slot.rows):
                out[c0 * slot.rows + i] = y[i]
            c0 += cn
    _ = emit_span_oneshot("cpu proj")
    _ = log_debug(
        "spec.dflash_block",
        "cpu proj "
        + slot.name
        + " route="
        + route
        + " batch="
        + String(batch),
    )
    return out^
