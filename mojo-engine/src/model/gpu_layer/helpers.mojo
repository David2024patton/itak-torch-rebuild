# gpu_layer/helpers.mojo - the pure shape helpers and launch geometry (no device).
#
# One slice of the split of the single file this
# package replaces (modularity restructure step 4,
# 2026-12-02). Pure code motion: every def below is
# byte-identical to its pre-split body, in the same
# order, with the same names and signatures.
# Imported by every sibling; imports nothing from the package.
#

from diag import log_debug
from kernels.f32_gemv.f32_gemv import (
    ROWS_PER_WG as F_ROWS_PER_WG,
)
from kernels.gate_up_gemv.gate_up_gemv import (
    ROWS_PER_WG as GU_ROWS_PER_WG,
)
from kernels.k1_gemv.k1_gemv import (
    ROWS_PER_WG as K1_ROWS_PER_WG,
)
from kernels.q5k_gemv.q5k_gemv import (
    ROWS_PER_WG as Q5_ROWS_PER_WG,
)
from kernels.qkv_gemv.qkv_gemv import QK_ROWS_PER_WG
from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
)


comptime GATE_THREADS = 256


# ---- pure shape helpers (VM-testable, no device) -------------


def gpu_layer_check_proj(
    name: String, type_id: Int, rows: Int, cols: Int, x_len: Int
) raises:
    """Validate one projection launch against its slot shape
    and the kernel family's launch rules, by name."""
    if rows <= 0 or cols <= 0:
        var _diag_msg_1 = (
"gpu_layer_bad_shape: "
            + name
            + " has non-positive shape "
            + String(rows)
            + "x"
            + String(cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_1)
        raise Error(_diag_msg_1)
    if x_len != cols:
        var _diag_msg_2 = (
"gpu_layer_bad_shape: "
            + name
            + " expects an input of "
            + String(cols)
            + " elements, got "
            + String(x_len)
        )
        _ = log_debug("gpu.layer", _diag_msg_2)
        raise Error(_diag_msg_2)
    if (
        type_id != DT_Q4_K
        and type_id != DT_Q6_K
        and type_id != DT_Q5_K
        and type_id != DT_F32
        and type_id != DT_F16
    ):
        var _diag_msg_3 = (
"gpu_layer_unsupported_dtype: "
            + name
            + " has ggml type id "
            + String(type_id)
        )
        _ = log_debug("gpu.layer", _diag_msg_3)
        raise Error(_diag_msg_3)
    if cols % 256 != 0:
        var _diag_msg_4 = (
"gpu_layer_bad_shape: "
            + name
            + " cols "
            + String(cols)
            + " is not a multiple of the 256-element kernel step"
        )
        _ = log_debug("gpu.layer", _diag_msg_4)
        raise Error(_diag_msg_4)
    if type_id == DT_Q4_K and rows % K1_ROWS_PER_WG != 0:
        var _diag_msg_5 = (
"gpu_layer_bad_shape: "
            + name
            + " rows "
            + String(rows)
            + " is not a multiple of the K1 workgroup tile "
            + String(K1_ROWS_PER_WG)
        )
        _ = log_debug("gpu.layer", _diag_msg_5)
        raise Error(_diag_msg_5)
    if type_id == DT_Q5_K and rows % Q5_ROWS_PER_WG != 0:
        var _diag_msg_6 = (
"gpu_layer_bad_shape: "
            + name
            + " rows "
            + String(rows)
            + " is not a multiple of the Q5_K workgroup tile "
            + String(Q5_ROWS_PER_WG)
        )
        _ = log_debug("gpu.layer", _diag_msg_6)
        raise Error(_diag_msg_6)
    if type_id == DT_F16 and rows % F_ROWS_PER_WG != 0:
        var _diag_msg_7 = (
"gpu_layer_bad_shape: "
            + name
            + " rows "
            + String(rows)
            + " is not a multiple of the plain-float workgroup tile "
            + String(F_ROWS_PER_WG)
        )
        _ = log_debug("gpu.layer", _diag_msg_7)
        raise Error(_diag_msg_7)


def gpu_layer_check_fuse_gate_up(
    gate_name: String,
    gate_type: Int,
    gate_rows: Int,
    gate_cols: Int,
    up_name: String,
    up_type: Int,
    up_rows: Int,
    up_cols: Int,
    x_len: Int,
) raises:
    """Validate the FFN gate/up pair for the fused launch
    (Wave F1-B): both slots Q4_K, identical shapes, the
    input as wide as the pair's cols, rows a multiple of
    the fused kernel's pair tile. Every mismatch refuses by
    name; the fusion never silently degrades to the
    separate launches (the repo's no-silent-fallback rule:
    an operator who asked for the fusion hears why it
    cannot run)."""
    if gate_type != DT_Q4_K or up_type != DT_Q4_K:
        var _diag_msg_8 = (
"gpu_layer_fuse_gate_up_unsupported: "
            + gate_name
            + " (type "
            + String(gate_type)
            + ") and "
            + up_name
            + " (type "
            + String(up_type)
            + ") must both be Q4_K for the fused launch"
        )
        _ = log_debug("gpu.layer", _diag_msg_8)
        raise Error(_diag_msg_8)
    if gate_rows != up_rows or gate_cols != up_cols:
        var _diag_msg_9 = (
"gpu_layer_fuse_gate_up_unsupported: "
            + gate_name
            + " is "
            + String(gate_rows)
            + "x"
            + String(gate_cols)
            + " but "
            + up_name
            + " is "
            + String(up_rows)
            + "x"
            + String(up_cols)
            + "; the fused launch needs identical shapes"
        )
        _ = log_debug("gpu.layer", _diag_msg_9)
        raise Error(_diag_msg_9)
    if x_len != gate_cols:
        var _diag_msg_10 = (
"gpu_layer_fuse_gate_up_unsupported: input has "
            + String(x_len)
            + " elements, the pair expects "
            + String(gate_cols)
        )
        _ = log_debug("gpu.layer", _diag_msg_10)
        raise Error(_diag_msg_10)
    # Cycle-1 fix L77: the unfused validator's
    # 256-element super-block column rule (the fused
    # kernels step whole super-blocks too).
    if gate_cols % 256 != 0:
        var _diag_msg_11 = (
"gpu_layer_fuse_gate_up_unsupported: "
            + gate_name
            + " cols "
            + String(gate_cols)
            + " is not a multiple of the 256-element kernel step"
        )
        _ = log_debug("gpu.layer", _diag_msg_11)
        raise Error(_diag_msg_11)
    if gate_rows % GU_ROWS_PER_WG != 0:
        var _diag_msg_12 = (
"gpu_layer_fuse_gate_up_unsupported: "
            + gate_name
            + " rows "
            + String(gate_rows)
            + " is not a multiple of the fused pair tile "
            + String(GU_ROWS_PER_WG)
        )
        _ = log_debug("gpu.layer", _diag_msg_12)
        raise Error(_diag_msg_12)


def gpu_layer_check_fuse_qkv(
    q_name: String,
    q_type: Int,
    q_rows: Int,
    q_cols: Int,
    k_name: String,
    k_type: Int,
    k_rows: Int,
    k_cols: Int,
    v_name: String,
    v_type: Int,
    v_rows: Int,
    v_cols: Int,
    x_len: Int,
    mixed_v: Bool = False,
) raises:
    """Validate the attention Q/K/V triple for the fused
    launch (Wave F1-B): Q and K Q4_K with rows a multiple
    of the fused kernel's 4-row tile, V Q6_K, all three
    sharing the input width. Every mismatch refuses by
    name; the fusion never silently degrades to the
    separate launches. Tuning wave C1: with mixed_v (the
    MOJO_ENGINE_FUSE_QKV_MIXED_V flag), a Q4_K V is also
    fusable - its rows must be a multiple of the same
    4-row tile - because the mixed-V kernel variant runs
    its segment through the Q4_K block-dot route. Any
    other V type still refuses by name: only types with an
    implemented V path are accepted."""
    if q_type != DT_Q4_K or k_type != DT_Q4_K:
        var _diag_msg_13 = (
"gpu_layer_fuse_qkv_unsupported: "
            + q_name
            + " (type "
            + String(q_type)
            + ") and "
            + k_name
            + " (type "
            + String(k_type)
            + ") must both be Q4_K for the fused launch"
        )
        _ = log_debug("gpu.layer", _diag_msg_13)
        raise Error(_diag_msg_13)
    if v_type != DT_Q6_K and not (mixed_v and v_type == DT_Q4_K):
        var _diag_msg_14 = (
"gpu_layer_fuse_qkv_unsupported: "
            + v_name
            + " (type "
            + String(v_type)
            + ") must be Q6_K for the fused launch"
            + (
                " (Q4_K V needs MOJO_ENGINE_FUSE_QKV_MIXED_V=1)"
                if v_type == DT_Q4_K
                else " (no implemented V path for this type)"
            )
        )
        _ = log_debug("gpu.layer", _diag_msg_14)
        raise Error(_diag_msg_14)
    if v_type == DT_Q4_K and v_rows % QK_ROWS_PER_WG != 0:
        var _diag_msg_15 = (
"gpu_layer_fuse_qkv_unsupported: "
            + v_name
            + " rows "
            + String(v_rows)
            + " are not a multiple of the fused tile "
            + String(QK_ROWS_PER_WG)
            + " the Q4_K V segment needs"
        )
        _ = log_debug("gpu.layer", _diag_msg_15)
        raise Error(_diag_msg_15)
    if q_cols != k_cols or q_cols != v_cols or x_len != q_cols:
        var _diag_msg_16 = (
"gpu_layer_fuse_qkv_unsupported: input widths differ (q "
            + String(q_cols)
            + ", k "
            + String(k_cols)
            + ", v "
            + String(v_cols)
            + ", input "
            + String(x_len)
            + "); the fused launch reads one shared row"
        )
        _ = log_debug("gpu.layer", _diag_msg_16)
        raise Error(_diag_msg_16)
    # Cycle-1 fix L77: the unfused validator's
    # 256-element super-block column rule.
    if q_cols % 256 != 0:
        var _diag_msg_17 = (
"gpu_layer_fuse_qkv_unsupported: "
            + q_name
            + " cols "
            + String(q_cols)
            + " is not a multiple of the 256-element kernel step"
        )
        _ = log_debug("gpu.layer", _diag_msg_17)
        raise Error(_diag_msg_17)
    if q_rows % QK_ROWS_PER_WG != 0 or k_rows % QK_ROWS_PER_WG != 0:
        var _diag_msg_18 = (
"gpu_layer_fuse_qkv_unsupported: q/k rows "
            + String(q_rows)
            + " / "
            + String(k_rows)
            + " are not multiples of the fused tile "
            + String(QK_ROWS_PER_WG)
        )
        _ = log_debug("gpu.layer", _diag_msg_18)
        raise Error(_diag_msg_18)


def gpu_layer_check_norm(x_len: Int, w_len: Int, row_len: Int) raises:
    """Validate one rms_norm launch: whole rows, weight width
    equal to the row length."""
    if row_len <= 0 or x_len <= 0 or x_len % row_len != 0:
        var _diag_msg_19 = (
"gpu_layer_bad_shape: norm over "
            + String(x_len)
            + " elements with row length "
            + String(row_len)
            + " is not a whole number of rows"
        )
        _ = log_debug("gpu.layer", _diag_msg_19)
        raise Error(_diag_msg_19)
    if w_len != row_len:
        var _diag_msg_20 = (
"gpu_layer_bad_shape: norm weight has "
            + String(w_len)
            + " elements, row length is "
            + String(row_len)
        )
        _ = log_debug("gpu.layer", _diag_msg_20)
        raise Error(_diag_msg_20)


def rope_launch_shape(pairs: Int) raises -> Tuple[Int, Int]:
    """(grid, block) for rope_kernel, which has NO bounds
    guard: the launch must cover exactly `pairs` threads."""
    if pairs <= 0:
        var _diag_msg_21 = (
"gpu_layer_bad_shape: rope pair count must be positive, got "
            + String(pairs)
        )
        _ = log_debug("gpu.layer", _diag_msg_21)
        raise Error(_diag_msg_21)
    if pairs <= 1024:
        return (1, pairs)
    if pairs % 256 == 0:
        return (pairs // 256, 256)
    if pairs % 128 == 0:
        return (pairs // 128, 128)
    if pairs % 64 == 0:
        return (pairs // 64, 64)
    var _diag_msg_22 = (
"gpu_layer_bad_shape: rope pair count "
        + String(pairs)
        + " cannot be covered exactly by a guarded-free launch"
    )
    _ = log_debug("gpu.layer", _diag_msg_22)
    raise Error(_diag_msg_22)
