# dflash_model.mojo - the DFlash draft model, CPU path
# (Wave PL-SPEC).
#
# Mirror of crates/dflash/src/model.rs (read it first): the
# draft's two passes follow llama.cpp's reference graph
# (src/models/dflash.cpp) as settled there.
#
#   - inject(): the target's layer-input rows for the layers
#     dflash.target_layers names, concatenated per position,
#     are fused by the fc projection + the enc.output_norm
#     RMSNorm. Per draft layer the fused rows project to K
#     and V; K gets the per-head RMSNorm and NEOX RoPE at the
#     target position, and the pair is stored in the draft's
#     own cache at that position. Q is not computed and the
#     FFN does not run in this pass.
#   - forward_block(): a noise block (anchor token, then
#     mask tokens) is embedded with the TARGET model's
#     embedding table (the real draft file carries none of
#     its own) and run through the draft layers. Attention
#     reads the injected committed K/V plus the block's own
#     K/V, NON-causally unless the file's
#     dflash.attention.causal says otherwise, with the
#     sliding window as a mask on sliding layers. Per layer:
#     pre-norm, Q/K/V, per-head Q/K norms, NEOX RoPE on Q
#     and K, attention, output projection, optional post
#     norm, residual add; then pre-norm, SwiGLU FFN,
#     optional post norm, residual add. The final RMSNorm
#     and the TARGET model's output head produce the block's
#     logits. The draft applies NO logit scale or softcap.
#   - The drafting pass never writes the block's K/V into
#     the cache; committed positions arrive only through
#     inject().
#
# RoPE pairing is NEOX (half-split) here - the target's
# rope_cpu is NORM pairing and is never called by this
# module (see spec/rope_neox.mojo for the recorded trap).
#
# Tensor inventory (crates/dflash weights.rs, measured on
# the real file): 3 globals (fc.weight,
# enc.output_norm.weight, output_norm.weight) + 11 per layer
# = 58 at 5 layers; token_embd.weight / output.weight are
# the draft's own only when present, else borrowed from the
# target; post_attention_norm / post_ffw_norm are optional
# per layer. Variant gates: a file carrying a d2t,
# markov_w1, or selector_hidden tensor is a different draft
# (DSpark / DFlash2 / reduced-vocab) and refuses as
# spec_dflash_unsupported_feature.
#
# This is the CPU correctness oracle, like the Rust E3
# scope: device kernels for the draft are later work behind
# this same interface (card window). All arithmetic runs
# through the engine's proven CPU GEMV twins per row.
#
# Named refusals: spec_dflash_missing_tensor,
# spec_dflash_bad_shape, spec_dflash_unsupported_dtype,
# spec_dflash_unsupported_feature,
# spec_dflash_missing_target_tensors,
# spec_dflash_conditioning_width, spec_dflash_empty_input,
# spec_dflash_block_too_long, spec_dflash_token_out_of_range,
# spec_dflash_sequence_too_long, spec_dflash_position_conflict.

from std.math import exp, isinf, isnan, sqrt

from diag import log_debug
from telemetry import emit_span_oneshot
from gguf.loader import GgufFile, parse_gguf, f32_from_bits, ggml_type_name
from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.f32_gemv.f32_gemv import f32_gemv_cpu, f16_gemv_cpu
from kernels.dequant.dequant import (
    q4k_element_list,
    q6k_element_list,
    q5k_element_list,
    read_f16_list,
)
from ops.rms_norm import rms_norm_cpu
from ops.swiglu import swiglu_cpu
from ops.residual import residual_add_cpu
from model.model import (
    DT_F32,
    DT_F16,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
    TensorSlot,
)
from spec.dflash_config import DflashConfig, load_dflash_config
from spec.dflash_cache import DflashCache
from spec.rope_neox import rope_neox_cpu

comptime DFLASH_SUFFIX_COUNT = 11


def dflash_layer_suffix(i: Int) raises -> String:
    """The 11 per-layer tensor suffixes, weights.rs order."""
    if i == 0:
        return "attn_norm.weight"
    if i == 1:
        return "attn_q.weight"
    if i == 2:
        return "attn_k.weight"
    if i == 3:
        return "attn_v.weight"
    if i == 4:
        return "attn_q_norm.weight"
    if i == 5:
        return "attn_k_norm.weight"
    if i == 6:
        return "attn_output.weight"
    if i == 7:
        return "ffn_norm.weight"
    if i == 8:
        return "ffn_gate.weight"
    if i == 9:
        return "ffn_up.weight"
    if i == 10:
        return "ffn_down.weight"
    raise Error("spec_dflash_bad_shape: layer suffix index " + String(i))


def _bytes_to_f32(w: List[UInt8]) raises -> List[Float32]:
    if len(w) % 4 != 0:
        raise Error(
            "spec_dflash_bad_shape: F32 tensor byte length "
            + String(len(w))
            + " is not a multiple of 4"
        )
    var out = List[Float32](capacity=len(w) // 4)
    out.resize(len(w) // 4, Float32(0.0))
    for i in range(len(out)):
        var bits = (
            UInt32(w[4 * i])
            | (UInt32(w[4 * i + 1]) << 8)
            | (UInt32(w[4 * i + 2]) << 16)
            | (UInt32(w[4 * i + 3]) << 24)
        )
        out[i] = f32_from_bits(bits)
    return out^


def load_draft_slot(gf: GgufFile, name: String) raises -> TensorSlot:
    """One tensor as a TensorSlot, the GlimmerModel loader's
    shape (bytes cached; F32 also decoded to values)."""
    if gf.find_tensor(name) == -1:
        raise Error("spec_dflash_missing_tensor: " + name + " not in file")
    var info = gf.tensor_info(name)
    var bytes = gf.tensor_bytes(name)
    var rows = 1
    var cols = info.elements
    if len(info.dims) == 2:
        cols = info.dims[0]
        rows = info.dims[1]
    elif len(info.dims) != 1:
        raise Error(
            "spec_dflash_bad_shape: tensor "
            + name
            + " has "
            + String(len(info.dims))
            + " dims"
        )
    var values = List[Float32]()
    if info.type_id == DT_F32:
        values = _bytes_to_f32(bytes.copy())
    return TensorSlot(name, info.type_id, rows, cols, bytes^, values^)


def draft_proj(slot: TensorSlot, x: List[Float32]) raises -> List[Float32]:
    """One GEMV by the slot's dtype: y = W x, W is [rows][cols].
    The GlimmerModel.proj dispatch, shared shape."""
    if len(x) != slot.cols:
        raise Error(
            "spec_dflash_bad_shape: projection input has "
            + String(len(x))
            + " elements, "
            + slot.name
            + " expects "
            + String(slot.cols)
        )
    if slot.type_id == DT_Q4_K:
        return k1_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
    if slot.type_id == DT_Q6_K:
        return q6k_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
    if slot.type_id == DT_Q5_K:
        return q5k_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
    if slot.type_id == DT_F32:
        return f32_gemv_cpu(slot.values, x, slot.rows, slot.cols)
    if slot.type_id == DT_F16:
        return f16_gemv_cpu(slot.bytes, x, slot.rows, slot.cols)
    raise Error(
        "spec_dflash_unsupported_dtype: "
        + slot.name
        + " has ggml type id "
        + String(slot.type_id)
    )


def _proj_rows(
    slot: TensorSlot, x: List[Float32], rows: Int, width: Int
) raises -> List[Float32]:
    var out = List[Float32]()
    for r in range(rows):
        var row = List[Float32](capacity=width)
        for i in range(width):
            row.append(x[r * width + i])
        var y = draft_proj(slot, row)
        for i in range(len(y)):
            out.append(y[i])
    return out^


def _rms_rows(
    x: List[Float32],
    rows: Int,
    width: Int,
    weight: List[Float32],
    eps: Float32,
) raises -> List[Float32]:
    var out = List[Float32]()
    for r in range(rows):
        var row = List[Float32](capacity=width)
        for i in range(width):
            row.append(x[r * width + i])
        var y = rms_norm_cpu(row, weight, eps)
        for i in range(len(y)):
            out.append(y[i])
    return out^


def _norm_rows(
    x: List[Float32], weight: List[Float32], row_len: Int, eps: Float32
) raises -> List[Float32]:
    """Per-head norm over flat head-major rows (the target
    model's _norm_rows rule)."""
    if len(x) % row_len != 0 or len(weight) != row_len:
        raise Error(
            "spec_dflash_bad_shape: per-head norm over "
            + String(len(x))
            + " elements with row "
            + String(row_len)
            + " and weight "
            + String(len(weight))
        )
    var out = List[Float32](capacity=len(x))
    out.resize(len(x), Float32(0.0))
    var rows = len(x) // row_len
    for r in range(rows):
        var row = List[Float32](capacity=row_len)
        for j in range(row_len):
            row.append(x[r * row_len + j])
        var normed = rms_norm_cpu(row, weight, eps)
        for j in range(row_len):
            out[r * row_len + j] = normed[j]
    return out^


def _embed_row(slot: TensorSlot, token: Int, hidden: Int) raises -> List[Float32]:
    """One embedding row for token, any storage dtype (the
    GlimmerModel.embed_token routes, as a free function over
    the borrowed slot)."""
    var out = List[Float32](capacity=hidden)
    out.resize(hidden, Float32(0.0))
    if slot.type_id == DT_F32:
        for j in range(hidden):
            out[j] = slot.values[token * hidden + j]
        return out^
    if slot.type_id == DT_F16:
        for j in range(hidden):
            out[j] = read_f16_list(slot.bytes, (token * hidden + j) * 2)
        return out^
    if slot.type_id == DT_Q4_K:
        if hidden % 256 != 0:
            raise Error(
                "spec_dflash_bad_shape: token_embd.weight is quantized"
                + " (ggml type id "
                + String(slot.type_id)
                + ") with hidden "
                + String(hidden)
                + ", not a whole number of 256-element"
                + " super-blocks; refusing a zero-filled embedding tail"
            )
        var row_blocks = hidden // 256
        var base = token * row_blocks * 144
        for b in range(row_blocks):
            var sb_off = base + b * 144
            for w in range(256):
                # Cycle-1 fix L161: the shared decode
                # (this loop was a private copy).
                out[b * 256 + w] = q4k_element_list(slot.bytes, sb_off, w)
        return out^
    if slot.type_id == DT_Q6_K:
        if hidden % 256 != 0:
            raise Error(
                "spec_dflash_bad_shape: token_embd.weight is quantized"
                + " (ggml type id "
                + String(slot.type_id)
                + ") with hidden "
                + String(hidden)
                + ", not a whole number of 256-element"
                + " super-blocks; refusing a zero-filled embedding tail"
            )
        var row_blocks6 = hidden // 256
        var base6 = token * row_blocks6 * 210
        for b in range(row_blocks6):
            var sb6 = base6 + b * 210
            for w in range(256):
                out[b * 256 + w] = q6k_element_list(slot.bytes, sb6, w)
        return out^
    if slot.type_id == DT_Q5_K:
        if hidden % 256 != 0:
            raise Error(
                "spec_dflash_bad_shape: token_embd.weight is quantized"
                + " (ggml type id "
                + String(slot.type_id)
                + ") with hidden "
                + String(hidden)
                + ", not a whole number of 256-element"
                + " super-blocks; refusing a zero-filled embedding tail"
            )
        var row_blocks5 = hidden // 256
        var base5 = token * row_blocks5 * 176
        for b in range(row_blocks5):
            var sb5 = base5 + b * 176
            for w in range(256):
                out[b * 256 + w] = q5k_element_list(slot.bytes, sb5, w)
        return out^
    raise Error(
        "spec_dflash_unsupported_dtype: token_embd.weight has ggml type id "
        + String(slot.type_id)
    )


def _dot(a: List[Float32], a_off: Int, b: List[Float32], b_off: Int, n: Int) -> Float32:
    var acc = Float32(0.0)
    for i in range(n):
        acc += a[a_off + i] * b[b_off + i]
    return acc


struct DflashModel(Movable):
    var cfg: DflashConfig
    var fc: TensorSlot
    var enc_output_norm: List[Float32]
    var output_norm: List[Float32]
    var embd: TensorSlot
    var output: TensorSlot
    var has_own_embd: Bool
    var has_own_output: Bool
    var layer_weights: List[TensorSlot]
    var post_attn_norms: List[List[Float32]]
    var post_ffw_norms: List[List[Float32]]
    var has_post_attn: List[Bool]
    var has_post_ffw: List[Bool]
    var target_hidden: Int
    var conditioning_width: Int

    def __init__(
        out self,
        var cfg: DflashConfig,
        var gf: GgufFile,
        var borrowed_embd: TensorSlot,
        var borrowed_output: TensorSlot,
    ) raises:
        self.cfg = cfg.copy()
        # Cycle-2 fix G145 park CLOSED by cycle-3 fix
        # G045: the re-prescription the park named (scope
        # the refusal to the super-block decode path) is
        # landed in _embed_row: each quantized arm refuses
        # spec_dflash_bad_shape when hidden % 256 != 0,
        # so a quantized embedding row is never silently
        # zero-tailed. The F32 / F16 arms decode
        # element-by-element over the full width and are
        # untouched, so the hidden-32 parity fixtures
        # (non-quantized borrowed embeddings) still build.
        # Variant gates first: a different draft refuses
        # before any weight is trusted.
        for gate in [
            String("d2t"),
            String("markov_w1.weight"),
            String("selector_hidden.weight"),
        ]:
            if gf.find_tensor(gate) != -1:
                raise Error(
                    "spec_dflash_unsupported_feature: tensor "
                    + gate
                    + " marks a draft variant this module does"
                    + " not implement (plain DFlash only)"
                )
        self.fc = load_draft_slot(gf, "fc.weight")
        if self.fc.rows != self.cfg.hidden:
            raise Error(
                "spec_dflash_bad_shape: fc.weight has "
                + String(self.fc.rows)
                + " rows, draft hidden is "
                + String(self.cfg.hidden)
            )
        var n_target = len(self.cfg.target_layers)
        if self.fc.cols == 0 or self.fc.cols % n_target != 0:
            raise Error(
                "spec_dflash_bad_metadata: fc.weight input width "
                + String(self.fc.cols)
                + " is not a whole multiple of the "
                + String(n_target)
                + " target layers, so the concatenated"
                + " conditioning rows cannot be its input"
            )
        self.conditioning_width = self.fc.cols
        self.target_hidden = self.fc.cols // n_target
        var enc_slot = load_draft_slot(gf, "enc.output_norm.weight")
        self.enc_output_norm = enc_slot.values.copy()
        var out_slot = load_draft_slot(gf, "output_norm.weight")
        self.output_norm = out_slot.values.copy()
        if len(self.enc_output_norm) != self.cfg.hidden:
            raise Error(
                "spec_dflash_bad_shape: enc.output_norm.weight has "
                + String(len(self.enc_output_norm))
                + " elements, hidden is "
                + String(self.cfg.hidden)
            )
        if len(self.output_norm) != self.cfg.hidden:
            raise Error(
                "spec_dflash_bad_shape: output_norm.weight has "
                + String(len(self.output_norm))
                + " elements, hidden is "
                + String(self.cfg.hidden)
            )
        # Borrowed target tensors: the draft's own win when
        # the file carries them.
        self.has_own_embd = gf.find_tensor("token_embd.weight") != -1
        self.has_own_output = gf.find_tensor("output.weight") != -1
        if self.has_own_embd:
            self.embd = load_draft_slot(gf, "token_embd.weight")
        else:
            self.embd = borrowed_embd.copy()
        if self.has_own_output:
            self.output = load_draft_slot(gf, "output.weight")
        else:
            self.output = borrowed_output.copy()
        self.layer_weights = List[TensorSlot]()
        self.post_attn_norms = List[List[Float32]]()
        self.post_ffw_norms = List[List[Float32]]()
        self.has_post_attn = List[Bool]()
        self.has_post_ffw = List[Bool]()
        for layer in range(self.cfg.block_count):
            for s in range(DFLASH_SUFFIX_COUNT):
                var name = (
                    "blk." + String(layer) + "." + dflash_layer_suffix(s)
                )
                self.layer_weights.append(load_draft_slot(gf, name))
            var pa_name = (
                "blk." + String(layer) + ".post_attention_norm.weight"
            )
            if gf.find_tensor(pa_name) != -1:
                # Cycle-1 fix L25: the post norms validate
                # shape and dtype in the load pass, like
                # the enc/output norms above - a non-F32
                # norm decoded to empty values and a
                # wrong-length norm silently produced
                # wrong norms at run time.
                var pa_slot = load_draft_slot(gf, pa_name)
                if pa_slot.type_id != DT_F32 or len(pa_slot.values) != (
                    self.cfg.hidden
                ):
                    raise Error(
                        "spec_dflash_bad_shape: "
                        + pa_name
                        + " has "
                        + String(len(pa_slot.values))
                        + " decoded elements (type "
                        + ggml_type_name(pa_slot.type_id)
                        + "), hidden is "
                        + String(self.cfg.hidden)
                    )
                self.has_post_attn.append(True)
                self.post_attn_norms.append(pa_slot.values.copy())
            else:
                self.has_post_attn.append(False)
                self.post_attn_norms.append(List[Float32]())
            var pf_name = "blk." + String(layer) + ".post_ffw_norm.weight"
            if gf.find_tensor(pf_name) != -1:
                # Cycle-1 fix L25: same validation.
                var pf_slot = load_draft_slot(gf, pf_name)
                if pf_slot.type_id != DT_F32 or len(pf_slot.values) != (
                    self.cfg.hidden
                ):
                    raise Error(
                        "spec_dflash_bad_shape: "
                        + pf_name
                        + " has "
                        + String(len(pf_slot.values))
                        + " decoded elements (type "
                        + ggml_type_name(pf_slot.type_id)
                        + "), hidden is "
                        + String(self.cfg.hidden)
                    )
                self.has_post_ffw.append(True)
                self.post_ffw_norms.append(pf_slot.values.copy())
            else:
                self.has_post_ffw.append(False)
                self.post_ffw_norms.append(List[Float32]())
        _ = log_debug(
            "spec.dflash.model",
            "loaded layers="
            + String(self.cfg.block_count)
            + " hidden="
            + String(self.cfg.hidden)
            + " conditioning_width="
            + String(self.conditioning_width)
            + " target_hidden="
            + String(self.target_hidden)
            + " own_embd="
            + String(self.has_own_embd)
            + " own_output="
            + String(self.has_own_output),
        )

    @staticmethod
    def open(
        path: String,
        var borrowed_embd: TensorSlot,
        var borrowed_output: TensorSlot,
    ) raises -> DflashModel:
        var gf = parse_gguf(path)
        var cfg = load_dflash_config(gf)
        return DflashModel(cfg^, gf^, borrowed_embd^, borrowed_output^)

    def slot(self, layer: Int, suffix_index: Int) -> TensorSlot:
        return self.layer_weights[
            layer * DFLASH_SUFFIX_COUNT + suffix_index
        ].copy()

    def noise_block(self, anchor: Int) -> List[Int]:
        """The block the driver drafts from: the anchor at
        position 0, then the file's mask token."""
        var block = List[Int](capacity=self.cfg.block_size)
        for _ in range(self.cfg.block_size):
            block.append(self.cfg.mask_token_id)
        block[0] = anchor
        return block^

    def fuse(
        self, features: List[Float32], rows: Int
    ) raises -> List[Float32]:
        """The conditioning fusion on its own: fc projection
        followed by the encoder output RMSNorm."""
        if len(features) != rows * self.conditioning_width:
            raise Error(
                "spec_dflash_conditioning_width: fuse got "
                + String(len(features))
                + " floats for "
                + String(rows)
                + " rows, width is "
                + String(self.conditioning_width)
            )
        var projected = _proj_rows(
            self.fc.copy(), features, rows, self.conditioning_width
        )
        return _rms_rows(
            projected,
            rows,
            self.cfg.hidden,
            self.enc_output_norm,
            self.cfg.rms_eps,
        )

    def inject(
        mut self,
        mut cache: DflashCache,
        features: List[Float32],
        positions: List[Int],
    ) raises:
        """Fuse conditioning features and write the resulting
        K/V into the draft cache at `positions` (strictly
        increasing). See the module header."""
        if len(positions) == 0:
            raise Error("spec_dflash_empty_input: inject with no positions")
        for i in range(1, len(positions)):
            if positions[i] <= positions[i - 1]:
                raise Error(
                    "spec_dflash_position_conflict: injection"
                    " positions must be strictly increasing within"
                    " one call"
                )
        var total = positions[len(positions) - 1] + 1
        if total > self.cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: injection reaches "
                + String(total)
                + ", context_length is "
                + String(self.cfg.context_length)
            )
        if len(features) != len(positions) * self.conditioning_width:
            raise Error(
                "spec_dflash_conditioning_width: inject got "
                + String(len(features))
                + " floats for "
                + String(len(positions))
                + " positions, width is "
                + String(self.conditioning_width)
            )
        var fused = self.fuse(features, len(positions))
        var rows = len(positions)
        var hidden = self.cfg.hidden
        # Project every layer first, then insert per position
        # (the cache stores position blocks).
        var all_k = List[List[Float32]]()
        var all_v = List[List[Float32]]()
        for layer in range(self.cfg.block_count):
            var k_all = _proj_rows(
                self.slot(layer, 2), fused, rows, hidden
            )
            var v_all = _proj_rows(
                self.slot(layer, 3), fused, rows, hidden
            )
            all_k.append(k_all^)
            all_v.append(v_all^)
        var k_w = self.cfg.k_width()
        var v_w = self.cfg.v_width()
        # Cycle-2 fix G165 (site 2): build every row's block
        # first, validate every row against the cache's
        # rules (widths and the gap rule, simulated over
        # the run), and only then insert - the standing
        # loop inserted row by row, so a later row's
        # insert refusal left the earlier rows committed.
        var all_k_blocks = List[List[Float32]]()
        var all_v_blocks = List[List[Float32]]()
        for r in range(rows):
            var k_block = List[Float32]()
            var v_block = List[Float32]()
            for layer in range(self.cfg.block_count):
                var k_row = List[Float32](capacity=k_w)
                for i in range(k_w):
                    k_row.append(all_k[layer][r * k_w + i])
                k_row = _norm_rows(
                    k_row,
                    self.slot(layer, 5).values,
                    self.cfg.key_length,
                    self.cfg.rms_eps,
                )
                var pos_list = List[Int]()
                for _ in range(self.cfg.kv_heads):
                    pos_list.append(positions[r])
                k_row = rope_neox_cpu(
                    k_row,
                    pos_list,
                    self.cfg.key_length,
                    self.cfg.rope_freq_base,
                )
                for i in range(len(k_row)):
                    k_block.append(k_row[i])
                for i in range(v_w):
                    v_block.append(all_v[layer][r * v_w + i])
            all_k_blocks.append(k_block^)
            all_v_blocks.append(v_block^)
        # Validation pass (inserts nothing): insert_block's
        # own checks under its own names - the block widths
        # against the cache's geometry, and each position
        # against the gap rule simulated over the run, so
        # a refusing round leaves the cache byte-identical.
        var sim_len = cache.len()
        for r in range(rows):
            if len(all_k_blocks[r]) != cache.layers * cache.k_width:
                var _diag_msg_k = (
                    "spec_dflash_cache_shape: insert k rows have "
                    + String(len(all_k_blocks[r]))
                    + " floats, expected layers * k_width = "
                    + String(cache.layers * cache.k_width)
                )
                _ = emit_span_oneshot("inject")
                _ = log_debug("spec.dflash.cache", _diag_msg_k)
                raise Error(_diag_msg_k)
            if len(all_v_blocks[r]) != cache.layers * cache.v_width:
                var _diag_msg_v = (
                    "spec_dflash_cache_shape: insert v rows have "
                    + String(len(all_v_blocks[r]))
                    + " floats, expected layers * v_width = "
                    + String(cache.layers * cache.v_width)
                )
                _ = log_debug("spec.dflash.cache", _diag_msg_v)
                raise Error(_diag_msg_v)
            var position = positions[r]
            if position == sim_len:
                sim_len += 1
            elif position < 0 or position >= sim_len:
                var _diag_msg_gap = (
                    "spec_dflash_cache_gap: insert at position "
                    + String(position)
                    + " with cache length "
                    + String(sim_len)
                    + "; positions arrive contiguously or overwrite"
                    + " a held position"
                )
                _ = log_debug("spec.dflash.cache", _diag_msg_gap)
                raise Error(_diag_msg_gap)
        # Insert pass: every check above passed, so no
        # insert here can refuse.
        for r in range(rows):
            cache.insert_block(
                positions[r], all_k_blocks[r], all_v_blocks[r]
            )
        _ = log_debug(
            "spec.dflash.inject",
            "rows="
            + String(rows)
            + " positions="
            + String(positions[0])
            + ".."
            + String(positions[len(positions) - 1])
            + " cached="
            + String(cache.len()),
        )

    def forward_block(
        self, cache: DflashCache, tokens: List[Int], start_position: Int
    ) raises -> List[Float32]:
        """Run one noise block through the draft and return
        per-position logits, flat [tokens][vocab]. Row i is
        the draft's distribution for the token following
        block position start_position + i. The cache is read,
        never written."""
        if len(tokens) == 0:
            raise Error("spec_dflash_empty_input: forward_block with no tokens")
        if len(tokens) > self.cfg.block_size:
            raise Error(
                "spec_dflash_block_too_long: block has "
                + String(len(tokens))
                + " tokens, block_size is "
                + String(self.cfg.block_size)
            )
        for i in range(len(tokens)):
            if tokens[i] < 0 or tokens[i] >= self.cfg.vocab_size:
                raise Error(
                    "spec_dflash_token_out_of_range: token "
                    + String(tokens[i])
                    + " outside vocab "
                    + String(self.cfg.vocab_size)
                )
        if start_position + len(tokens) > self.cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: block reaches "
                + String(start_position + len(tokens))
                + ", context_length is "
                + String(self.cfg.context_length)
            )
        if self.embd.rows != self.cfg.vocab_size or self.embd.cols != self.cfg.hidden:
            raise Error(
                "spec_dflash_missing_target_tensors: embedding"
                " table shape ["
                + String(self.embd.cols)
                + ", "
                + String(self.embd.rows)
                + "] cannot serve draft hidden "
                + String(self.cfg.hidden)
                + " / vocab "
                + String(self.cfg.vocab_size)
                + " (borrowed target tensors missing or mismatched)"
            )
        if self.output.rows != self.cfg.vocab_size or self.output.cols != self.cfg.hidden:
            raise Error(
                "spec_dflash_missing_target_tensors: output head"
                " shape cannot serve the draft (see embedding check)"
            )
        var rows = len(tokens)
        var hidden = self.cfg.hidden
        var x = List[Float32]()
        for i in range(rows):
            var row = _embed_row(self.embd.copy(), tokens[i], hidden)
            for j in range(len(row)):
                x.append(row[j])
        for layer in range(self.cfg.block_count):
            x = self._layer_attention(cache, layer, x, start_position)
            x = self._layer_ffn(layer, x)
        var normed = _rms_rows(
            x, rows, hidden, self.output_norm, self.cfg.rms_eps
        )
        var logits = _proj_rows(self.output.copy(), normed, rows, hidden)
        _ = emit_span_oneshot("forward_block")
        _ = log_debug(
            "spec.dflash.forward",
            "tokens="
            + String(rows)
            + " start="
            + String(start_position)
            + " cached="
            + String(cache.len()),
        )
        return logits^

    def _layer_attention(
        self,
        cache: DflashCache,
        layer: Int,
        x: List[Float32],
        start_position: Int,
    ) raises -> List[Float32]:
        var rows = len(x) // self.cfg.hidden
        var hidden = self.cfg.hidden
        var h = _rms_rows(
            x, rows, hidden, self.slot(layer, 0).values, self.cfg.rms_eps
        )
        var q = _proj_rows(self.slot(layer, 1), h, rows, hidden)
        var k = _proj_rows(self.slot(layer, 2), h, rows, hidden)
        var v = _proj_rows(self.slot(layer, 3), h, rows, hidden)
        var q_w = self.cfg.q_width()
        var k_w = self.cfg.k_width()
        var v_w = self.cfg.v_width()
        # Per-row per-head norms + NEOX RoPE on Q and K.
        var q_rows = List[List[Float32]]()
        var k_rows = List[List[Float32]]()
        var v_rows = List[List[Float32]]()
        for r in range(rows):
            var pos_list_q = List[Int]()
            for _ in range(self.cfg.q_heads):
                pos_list_q.append(start_position + r)
            var q_row = List[Float32](capacity=q_w)
            for i in range(q_w):
                q_row.append(q[r * q_w + i])
            q_row = _norm_rows(
                q_row,
                self.slot(layer, 4).values,
                self.cfg.key_length,
                self.cfg.rms_eps,
            )
            q_rows.append(
                rope_neox_cpu(
                    q_row,
                    pos_list_q,
                    self.cfg.key_length,
                    self.cfg.rope_freq_base,
                )
            )
            var pos_list_k = List[Int]()
            for _ in range(self.cfg.kv_heads):
                pos_list_k.append(start_position + r)
            var k_row = List[Float32](capacity=k_w)
            for i in range(k_w):
                k_row.append(k[r * k_w + i])
            k_row = _norm_rows(
                k_row,
                self.slot(layer, 5).values,
                self.cfg.key_length,
                self.cfg.rms_eps,
            )
            k_rows.append(
                rope_neox_cpu(
                    k_row,
                    pos_list_k,
                    self.cfg.key_length,
                    self.cfg.rope_freq_base,
                )
            )
            var v_row = List[Float32](capacity=v_w)
            for i in range(v_w):
                v_row.append(v[r * v_w + i])
            v_rows.append(v_row^)
        var sliding = self.cfg.is_sliding(layer)
        var window = self.cfg.sliding_window
        var group = self.cfg.gqa_group()
        var key_len = self.cfg.key_length
        var value_len = self.cfg.value_length
        var scale = Float32(1.0) / sqrt(Float32(key_len))
        var attn = List[Float32](capacity=rows * self.cfg.attn_out_width())
        attn.resize(rows * self.cfg.attn_out_width(), Float32(0.0))
        for r in range(rows):
            var p = start_position + r
            # Visible keys: cached committed rows first, then
            # the block's own rows, filtered by the causal
            # flag and the sliding window over absolute
            # positions, exactly the reference mask.
            var vis_k = List[List[Float32]]()
            var vis_v = List[List[Float32]]()
            for cp in range(cache.len()):
                if self.cfg.causal_attention and cp > p:
                    continue
                if sliding and cp <= p - window:
                    continue
                vis_k.append(cache.key_row(layer, cp))
                vis_v.append(cache.value_row(layer, cp))
            for m in range(rows):
                var mp = start_position + m
                if self.cfg.causal_attention and mp > p:
                    continue
                if sliding and mp <= p - window:
                    continue
                vis_k.append(k_rows[m].copy())
                vis_v.append(v_rows[m].copy())
            for head in range(self.cfg.q_heads):
                var kv_head = head // group
                var scores = List[Float32](capacity=len(vis_k))
                var maxv = Float32(-1.0e30)
                for vi in range(len(vis_k)):
                    var s = (
                        _dot(
                            q_rows[r],
                            head * key_len,
                            vis_k[vi],
                            kv_head * key_len,
                            key_len,
                        )
                        * scale
                    )
                    scores.append(s)
                    # Cycle-2 fix G054: one non-finite score
                    # would poison the whole head output
                    # through the softmax below; refuse by
                    # name at the score.
                    if isnan(s) or isinf(s):
                        raise Error(
                            "spec_dflash_nonfinite_score:"
                            " attention score at visible index "
                            + String(vi)
                            + " is not finite ("
                            + String(s)
                            + "); refusing a non-finite draft"
                            " forward"
                        )
                    if s > maxv:
                        maxv = s
                var sum = Float32(0.0)
                for vi in range(len(scores)):
                    scores[vi] = exp(scores[vi] - maxv)
                    sum += scores[vi]
                var out_base = (
                    r * self.cfg.attn_out_width() + head * value_len
                )
                for vi in range(len(vis_k)):
                    var wgt = scores[vi] / sum
                    for d in range(value_len):
                        attn[out_base + d] += (
                            wgt * vis_v[vi][kv_head * value_len + d]
                        )
        var out = _proj_rows(
            self.slot(layer, 6), attn, rows, self.cfg.attn_out_width()
        )
        if self.has_post_attn[layer]:
            out = _rms_rows(
                out,
                rows,
                hidden,
                self.post_attn_norms[layer],
                self.cfg.rms_eps,
            )
        return residual_add_cpu(x, out)

    def _layer_ffn(
        self, layer: Int, x: List[Float32]
    ) raises -> List[Float32]:
        var rows = len(x) // self.cfg.hidden
        var hidden = self.cfg.hidden
        var h = _rms_rows(
            x, rows, hidden, self.slot(layer, 7).values, self.cfg.rms_eps
        )
        var gate = _proj_rows(self.slot(layer, 8), h, rows, hidden)
        var up = _proj_rows(self.slot(layer, 9), h, rows, hidden)
        var act = swiglu_cpu(gate, up)
        var ffn = _proj_rows(
            self.slot(layer, 10), act, rows, self.cfg.ffn_hidden
        )
        if self.has_post_ffw[layer]:
            ffn = _rms_rows(
                ffn,
                rows,
                hidden,
                self.post_ffw_norms[layer],
                self.cfg.rms_eps,
            )
        return residual_add_cpu(x, ffn)
