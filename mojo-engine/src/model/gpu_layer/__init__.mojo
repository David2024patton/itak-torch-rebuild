# gpu_layer.mojo - the GPU layer assembly, Lane C2 (Wave C),
# activation residency added by Lane D4 (Wave D).
#
# Host-side launch wrappers and the device layer step, per
# WAVE_C_INTERFACES.md. Public surface:
#   gpu_logits(rt, weights, cpu_model, hidden) -> List[Float32]
#   gpu_layer_step(rt, weights, kv, cpu_model, x, layer,
#                  position) -> List[Float32]
#   gpu_layer_step_cfg(same args, attn_tile, attn_max_splits,
#     attn_span) - the device-resident chain with explicit
#     Wave D attention knobs; gpu_layer_step delegates to it
#     with the config defaults, and
#   gpu_layer_step_resident(...) - same signature minus the
#     knobs, the config-default resident form (the D4 proof's
#     entry point, delegating to gpu_layer_step_cfg).
#   gpu_layer_step_hostchain(...) - the original Wave C
#     per-op host-chained step, kept as the A/B baseline the
#     residency proof measures against (and the only path
#     that still refuses past the KV window, because it
#     launches attention on the raw KV buffers).
#   attention_device_resident(rt, kv, q_buf, layer, q_heads,
#     kv_heads, head_dim) -> DeviceBuffer - the resident
#     attention launch over the visible-order KV gather, with
#     the config-default attention knobs;
#   attention_device_resident_cfg(same args, tile, max_splits,
#     span) - the same launch with explicit knobs: the D2
#     tiled split-KV pair (attention_tiled_kernel +
#     attention_merge_kernel) over the gathered buffers.
# (The contract's gpu_logits shorthand omits cpu_model; the
# CPU model is a parameter here because the task fixes the
# final-logit scale/softcap as "from the CPU model's config
# values, not literals", and the CPU model is the holder of
# those values and the cross-check for every slot's shape.
# Lane C3 holds the CPU model for config/fallback anyway.)
#
# Port shape (Wave C contract): weights and KV are resident
# on device; activations are host List[Float32] rows at the
# layer boundary. Wave C's step then crossed per op: each op
# uploaded its input row(s), launched, and downloaded its
# output row, and the residual adds were HOST adds on the
# downloaded rows.
#
# RESIDENCY (Wave D, Lane D4): gpu_layer_step now keeps the
# layer's activations ON DEVICE across the whole layer - the
# residual stream, norm outputs, projection outputs, the
# attention output, and the MLP intermediates are device
# buffers passed op to op, the KV append is device-to-device
# (DeviceKvCache.append_device), and the residual adds are
# device adds (residual_add_kernel). The host sees exactly
# two crossings per layer: the input row upload and the
# output row download. gpu_logits chains the same way
# (upload the hidden row once, download the logits once).
# Remaining host crossings in the resident path, stated
# plainly: (1) the layer boundary itself, one upload + one
# download of the hidden row per layer - the contract's
# boundary shape, and the seam the model-level chain crosses
# 52 times per step; (2) inside attention past a KV wrap,
# the visible-order gather is a device-to-device copy, not a
# host crossing. No other activation leaves the card inside
# RECONCILIATION (Wave D, D2+D4): the resident chain's
# attention launch is D2's TILED SPLIT-KV pair, not the
# Wave B attention_kernel: attention_device_resident_cfg
# gathers the layer's visible rows (DeviceKvCache.
# gather_visible: [stored][kv_heads][head_dim] flat, rows in
# absolute-position order, PRE-ROTATED K - exactly the
# layout D2's kernels consume, the same layout the Wave B
# kernel and D2's standalone proof consume), then launches
# attention_tiled_kernel + attention_merge_kernel over the
# gathered buffers. Tile / max splits / split span are
# parameters threaded from EngineConfig (the src/config/
# package);
# the split chooser keeps splits at 1 at or below one span.
# The hostchain A/B baseline below is NOT retargeted: it
# still launches the Wave B attention_kernel exactly as in
# Wave C. Statement for statement the CPU
# GlimmerModel.layer_step / .logits (model.mojo), with every
# projection and op launched on device:
#   rms_norm_kernel (grid = row count, width = row length;
#     per-head Q/K norms launch grid = head count,
#     width = head_dim, exactly as gpu_proof_ops proved the
#     launcher), GEMV dispatch by slot dtype (k1 grid
#     rows//ROWS_PER_WG block THREADS from k1_gemv.mojo;
#     q6k/q5k/f32/f16 grid rows block 256), rope_kernel,
#     attention_kernel on the DeviceKv buffers, swiglu_kernel,
#     final_logit_kernel, and one small new elementwise
#     kernel in this file for the sigmoid gate assembly
#     (attn[i] * sigmoid(gate[i])).
#
# RoPE law (Wave B, kept): sliding layers rotate the K row
# BEFORE the DeviceKv append (write-time rotation; the cache
# holds rotated K) and rotate the Q row before the attention
# launch, because attention_kernel's contract is PRE-ROTATED
# Q and K. Global layers never rotate. The rotation base is
# the CPU model's rope_base_swa config value (500,000 on
# Glimmer, where the file carries no separate SWA key).
#
# Residual adds: Wave C did them as HOST adds
# (residual_add_cpu) on the downloaded rows. Wave D's
# resident step does them ON DEVICE with
# residual_add_kernel - the same plain f32 per-element add,
# so the arithmetic is identical; the hostchain baseline
# below keeps the host adds, which is exactly the A/B the
# residency proof measures. Stated per the contract's
# "say which, and why".
#
# Norm weights are RESIDENT: C1's DeviceWeights serves them
# as float32 buffers (slot_f32 for the per-layer norms,
# output_norm() for the final norm), so no norm is uploaded
# per call. Every device slot's (type_id, rows, cols) is
# cross-checked against the CPU model's slot before launch;
# a disagreement refuses gpu_layer_shape_mismatch.
#
# Captures: the CPU model's captures (embed, named-layer
# in/out) are the isolation tool for divergence work, per
# the contract; this GPU step adds no capture hooks of its
# own.
#
# C1 surface used (gpu package, Lane C1 as built):
#   gpu.context: GpuRuntime (its .ctx DeviceContext is the
#     launch surface), upload_f32 / download_f32 /
#     create_zero_f32.
#   gpu.weights: DeviceWeights.slot_u8 / slot_f32 /
#     output_u8 / output_f32 (views carrying buffer, name,
#     type_id, rows, cols) and .output_norm().
#   gpu.device_kv: DeviceKvCache.append(rt, layer, k, v,
#     position), .key_buffer(layer), .value_buffer(layer),
#     .stored_len(layer), .first_visible_position(layer).
#
# PROFILE timing (Wave E, Lane E2): with MOJO_ENGINE_DEBUG
# on, gpu_layer_step_cfg prints one PROFILE_LAYER line per
# layer call and gpu_logits one PROFILE_LOGITS line, each
# carrying the call's wall time in microseconds (the closing
# download synchronizes the queue, so the interval covers
# every launch of the call). Off by default; when off there
# is no behavior change beyond the seam's own env check.
#
# Named refusals: gpu_layer_bad_shape,
# gpu_layer_unsupported_dtype, gpu_layer_shape_mismatch,
# gpu_kv_window_wrapped (windowed append beyond the window,
# and any attention launch whose first visible position is
# not 0 - the Wave C direct-buffer limit).

#
# SPLIT (modularity restructure step 4, 2026-12-02):
# this file was src/model/gpu_layer.mojo; it is now the
# model/gpu_layer/ package. The header above is the
# original module doc, kept verbatim. Each submodule
# owns one slice; this __init__ re-exports every name
# the single file exposed, so every standing import
# path (from model.gpu_layer import ...) is unchanged.

from model.gpu_layer.fusions import (
    _GateUpPair,
    _QkvTriple,
    _proj_gate_up_buf,
    _proj_qkv_buf,
)
from model.gpu_layer.gate import (
    _sigmoid,
    attn_gate_cpu,
    attn_gate_kernel,
)
from model.gpu_layer.helpers import (
    GATE_THREADS,
    gpu_layer_check_fuse_gate_up,
    gpu_layer_check_fuse_qkv,
    gpu_layer_check_norm,
    gpu_layer_check_proj,
    rope_launch_shape,
)
from model.gpu_layer.hostchain import (
    _attention_device,
    _attn_gate_device,
    _check_view,
    _gemv_f32_device,
    _gemv_u8_device,
    _norm_buffer,
    _proj_layer,
    _proj_output,
    _rms_norm_device,
    _rope_device,
    _swiglu_device,
)
from model.gpu_layer.resident import (
    _alloc_f32,
    _attn_gate_buf,
    _gemv_f32_buf,
    _gemv_u8_buf,
    _launch_tiled,
    _launch_tiled_direct,
    _proj_layer_buf,
    _proj_output_buf,
    _residual_add_buf,
    _rms_norm_buf,
    _rope_buf,
    _swiglu_buf,
    attention_device_resident,
    attention_device_resident_cfg,
)
from model.gpu_layer.step import (
    _ffn_width,
    gpu_layer_step,
    gpu_layer_step_buf,
    gpu_layer_step_cfg,
    gpu_layer_step_hostchain,
    gpu_layer_step_resident,
    gpu_logits,
    gpu_logits_buf,
)
from model.model import (
    DT_F16,
    DT_F32,
    DT_Q4_K,
    DT_Q5_K,
    DT_Q6_K,
)
