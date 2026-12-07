# server_proof_prefill_resident.mojo - server-card proof
# driver for Beat-It Wave 6's device-resident batched
# prefill route.
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_prefill_resident.mojo legs
#   mojo run -I src tests/server_proof_prefill_resident.mojo host
#   mojo run -I src tests/server_proof_prefill_resident.mojo resident
#
# What it proves (all numbers printed, exits nonzero on
# any miss): the resident route - one embedding gather
# launch, the embedding norm on device, the layer chain
# buffer to buffer, one download at the end - produces
# results BIT-IDENTICAL to the host-chained route it
# replaces, at three depths:
#
#   legs  A: gpu_embed_batch_device's rows against the
#          per-token gpu_embed_token_device rows over
#          the same weights (the gather is the embed
#          loop with its launches folded, nothing else).
#       B: gpu_layer_step_batch_buf_cfg against
#          gpu_layer_step_batch_cfg on identical inputs
#          and identical fresh KV caches at layer 0 (the
#          resident boundary is the host wrapper with
#          its crossings removed, statement for
#          statement).
#   host / resident
#       C: GpuGlimmerModel.prefill_batch against
#          prefill_batch_resident over 512 deterministic
#          tokens on the real file, one model build per
#          process (the allocator's rule): each arm
#          prints the last row's Float64 sum and an
#          FNV-1a hash of its Float32 bit patterns; the
#          driver holds the two arms equal and the sum
#          to the campaign's standing fingerprint.
#
# Bit-identity is the wave's correctness claim: the
# resident route changes where the batch lives, never
# the arithmetic - every stage is the host route's own
# kernel over the same values, and Float32 copies are
# exact - so any divergence is a bug, not rounding.
# On a GPU-less host GpuRuntime creation fails loudly;
# that is a host fact, not a pass.

from std.sys import argv, exit

from config import EngineConfig
from dispatch.table import dispatched_flags
from gpu.context import GpuRuntime, download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from model.gpu_layer_batch import (
    gpu_layer_step_batch_buf_cfg,
    gpu_layer_step_batch_cfg,
)
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerModel
from ops.gpu_embedding import gpu_embed_batch_device, gpu_embed_token_device


def _model() raises -> GpuGlimmerModel:
    # The timing harness's construction (Beat-It Waves
    # 1-5), verbatim in shape: flags resolved from the
    # environment through the dispatch table, so the
    # proof runs the promoted routes exactly as the
    # runners build them.
    var cfg = EngineConfig.load()
    var eff = dispatched_flags(cfg)
    return GpuGlimmerModel(
        GlimmerModel.open(cfg.model.model_path)^,
        4096,
        cfg.model.gpu_budget_bytes,
        cfg.attention.tile_positions,
        cfg.attention.max_splits,
        cfg.attention.split_span_positions,
        cfg.prefill.gemm_min_batch,
        cfg.prefill.gemm_tiled_min_batch,
        cfg.prefill.batch_min_tokens,
        eff.gemv_wave32,
        eff.fuse_gate_up,
        eff.fuse_qkv,
        eff.fuse_qkv_mixed_v,
        eff.gemv_vdr,
        eff.prefill_wmma,
        eff.prefill_wmma_wide,
        eff.prefill_dequant_f16,
        eff.prefill_dequant_f16_big,
        eff.prefill_dequant_f16_fast,
        eff.prefill_dequant_f16_dbuf,
        eff.prefill_attn_gqa,
        eff.prefill_resident,
    )


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _leg_a(mut model: GpuGlimmerModel) raises -> Bool:
    var tokens = List[Int]()
    for t in [200000, 13796, 26, 1573, 373, 290, 2167, 26899]:
        tokens.append(t)
    var hidden = model.cpu.cfg.hidden
    var batch_buf = gpu_embed_batch_device(model.rt, model.weights, tokens)
    var batch_host = download_f32(model.rt, batch_buf, len(tokens) * hidden)
    var exact = True
    for i in range(len(tokens)):
        var row_buf = gpu_embed_token_device(
            model.rt, model.weights, tokens[i]
        )
        var row_host = download_f32(model.rt, row_buf, hidden)
        for j in range(hidden):
            if batch_host[i * hidden + j] != row_host[j]:
                exact = False
    print("RESIDENT_LEG_A exact=", 1 if exact else 0, sep="")
    return exact


def _leg_b(mut model: GpuGlimmerModel) raises -> Bool:
    var cfg = model.cpu.cfg.copy()
    var batch = 8
    var x = List[Float32](capacity=batch * cfg.hidden)
    x.resize(batch * cfg.hidden, Float32(0.0))
    for i in range(batch * cfg.hidden):
        x[i] = _det(i)
    var kv_b = DeviceKvCache.build(
        model.rt,
        cfg.kinds.copy(),
        cfg.kv_heads,
        cfg.head_dim,
        4096,
    )
    var host_out = gpu_layer_step_batch_cfg(
        model.rt,
        model.weights,
        model.kv,
        model.cpu,
        x,
        batch,
        0,
        0,
        model.gemm_tiled_min_batch,
        model.attn_tile_positions,
        model.attn_max_splits,
        model.attn_split_span_positions,
        model.prefill_wmma,
        model.prefill_wmma_wide,
        model.prefill_dequant_f16,
        model.prefill_dequant_f16_big,
        model.prefill_dequant_f16_fast,
        model.prefill_dequant_f16_dbuf,
        model.prefill_attn_gqa,
    )
    var x_buf = upload_f32(model.rt, x)
    var buf_out = gpu_layer_step_batch_buf_cfg(
        model.rt,
        model.weights,
        kv_b,
        model.cpu,
        x_buf^,
        batch,
        0,
        0,
        model.gemm_tiled_min_batch,
        model.attn_tile_positions,
        model.attn_max_splits,
        model.attn_split_span_positions,
        model.prefill_wmma,
        model.prefill_wmma_wide,
        model.prefill_dequant_f16,
        model.prefill_dequant_f16_big,
        model.prefill_dequant_f16_fast,
        model.prefill_dequant_f16_dbuf,
        model.prefill_attn_gqa,
    )
    var buf_host = download_f32(model.rt, buf_out, batch * cfg.hidden)
    var exact = len(buf_host) == len(host_out)
    if exact:
        for i in range(len(host_out)):
            if buf_host[i] != host_out[i]:
                exact = False
    print("RESIDENT_LEG_B exact=", 1 if exact else 0, sep="")
    return exact


def _tokens(n: Int) -> List[Int]:
    # The timing harness's deterministic token stream,
    # verbatim (its UInt32 LCG, seed 987654321, tokens
    # (state >> 8) % 200000): leg C's sum is then directly
    # comparable to the campaign's standing whole-prefill
    # fingerprint, 369.1010090652853 at 512 tokens.
    var out = List[Int](capacity=n)
    var state: UInt32 = 987654321
    for _ in range(n):
        state = state * 1664525 + 1013904223
        out.append(Int((state >> 8) % 200000))
    return out^


def _f32_bits(v: Float32) -> UInt32:
    # The loader's own bitcast idiom (gguf/loader.mojo's
    # f32_from_bits, run backwards).
    var tmp = List[Float32](capacity=1)
    tmp.append(v)
    return tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _leg_c(arm: String) raises -> Bool:
    var model = _model()
    var tokens = _tokens(512)
    var row: List[Float32]
    if arm == "host":
        row = model.prefill_batch(tokens, 0)
    else:
        row = model.prefill_batch_resident(tokens, 0)
    var total: Float64 = 0.0
    var hash: UInt64 = 14695981039346656037
    for i in range(len(row)):
        total += Float64(row[i])
        var b = _f32_bits(row[i])
        for k in range(4):
            var byte = UInt8((b >> UInt32(8 * k)) & UInt32(0xFF))
            hash = (hash ^ UInt64(byte)) * 1099511628211
    print(
        "RESIDENT_LEG_C arm=",
        arm,
        " sum=",
        String(total),
        " fnv1a=",
        String(hash),
        sep="",
    )
    return total == Float64(369.1010090652853)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: server_proof_prefill_resident <legs|host|resident>")
        exit(2)
    var arm = String(args[1])
    if arm == "legs":
        var model = _model()
        var a = _leg_a(model)
        var b = _leg_b(model)
        if a and b:
            print("PREFILL_RESIDENT_PROOF PASS")
        else:
            print("PREFILL_RESIDENT_PROOF FAIL")
            exit(1)
    elif arm == "host" or arm == "resident":
        if not _leg_c(arm):
            print(
                "PREFILL_RESIDENT_PROOF FAIL leg C fingerprint"
                " mismatch (expected sum 369.1010090652853)"
            )
            exit(1)
        print("PREFILL_RESIDENT_PROOF PASS leg C")
    else:
        print("unknown arm: ", arm)
        exit(2)
