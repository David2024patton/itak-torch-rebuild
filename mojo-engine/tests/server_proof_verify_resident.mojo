# server_proof_verify_resident.mojo - Beat-It Wave 10
# resident verify forward proof. NOT a TestSuite file:
# run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_verify_resident.mojo
#
# Three legs, all exact-equality (the resident route is
# a residency change, not a numerics change; anything
# less than bit equality is a numerics change and this
# proof says so):
#
#   Leg A: the buffer-to-buffer verify step against the
#     host step on identical inputs and identically
#     warmed scratch caches, at a sliding layer (0) and
#     a global layer (3), twice in a row per layer: the
#     second step consumes the first step's output and
#     reads the rows the first step appended, so cache
#     state equivalence is proven, not just output
#     equivalence. The batched append route is engaged
#     (append_batched=True), as in production.
#   Leg B: the whole forward in both modes, sequentially
#     in this process: forward_block_capturing_device
#     with captures at layers 0 and 51 after an identical
#     1,024-token prefill; the logits rows and the
#     capture rows must hash identically (FNV-1a over
#     the float bit patterns), and the argmax rows from
#     forward_block_capturing_argmax_device must match.
#   Leg C: the speculative session end to end in both
#     modes plus a plain reference, on the lookup
#     proof's shapes: leg A a 20-token history, leg B a
#     2,100-token history (past the 2,048 sliding
#     window: the wrap leg), leg C a 4,300-token history
#     (two wraps, context 8192). Streams must be
#     identical across all three runs and the
#     proposed/accepted counts identical across the two
#     spec modes. The plain reference steps its prompt
#     per row (see _leg_c): the batched prefill route
#     refuses prompts past the window by design.
#
# Prints VERIFY_RESIDENT lines and a final PASS only
# when every leg is exact. Exits nonzero otherwise. On
# a GPU-less host the GPU model construction refuses by
# name (gpu_no_device) and this proof exits nonzero
# with that REFUSAL line: a host fact, not a pass.

from std.sys import exit

from max.gpu.host import DeviceBuffer

from config import DEFAULT_GEMM_TILED_MIN_BATCH, EngineConfig
from dispatch.table import EffectiveFlags, dispatched_flags
from generate.generate import generate_device
from gpu.context import download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerModel
from spec.gpu_session import GpuSpecSession
from spec.gpu_verify import (
    gpu_layer_step_verify,
    gpu_layer_step_verify_buf,
)
from spec.lookup_source import LookupConfig, LookupDraftSource

comptime PROOF_CONTEXT_LEN = 4096
comptime PROOF_CONTEXT_LEN_LONG = 8192
comptime MAX_TOKENS = 16
comptime EOS_ID = 200001
comptime PROOF_T = 5
comptime PROOF_BASE = 1024


def _build(
    config: EngineConfig,
    eff: EffectiveFlags,
    path: String,
    context_len: Int,
) raises -> GpuGlimmerModel:
    """The runner's construction with the resolved
    EffectiveFlags (the price harness's _build shape)."""
    return GpuGlimmerModel(
        GlimmerModel.open(path)^,
        context_len,
        config.model.gpu_budget_bytes,
        config.attention.tile_positions,
        config.attention.max_splits,
        config.attention.split_span_positions,
        config.prefill.gemm_min_batch,
        config.prefill.gemm_tiled_min_batch,
        config.prefill.batch_min_tokens,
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
        eff.prefill_kv_append_batch,
        eff.prefill_dequant_f16_arena,
        eff.verify_resident,
    )


def _pattern(n: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    out.resize(n, Float32(0.0))
    for i in range(n):
        out[i] = Float32(((i * 7 + seed * 13) % 13) - 6) * Float32(0.01)
    return out^


def _f32_bits(v: Float32) -> UInt32:
    # The loader's own bitcast idiom (gguf/loader.mojo's
    # f32_from_bits, run backwards; the same helper
    # server_proof_prefill_resident.mojo carries).
    var tmp = List[Float32](capacity=1)
    tmp.append(v)
    return tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _fnv(xs: List[Float32]) -> UInt64:
    var h: UInt64 = 1469598103934665603
    for i in range(len(xs)):
        var u = _f32_bits(xs[i])
        for b in range(4):
            var byte = UInt64((u >> UInt32(8 * b)) & UInt32(0xFF))
            h = (h ^ byte) * UInt64(1099511628211)
    return h


def _exact(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _scratch_cache(
    mut model: GpuGlimmerModel, warm_to: Int
) raises -> DeviceKvCache:
    """A small scratch cache (context 512: leg A never
    passes position 310, and two scratch caches plus the
    model must fit the card at once)."""
    var cfg = model.cpu.cfg.copy()
    var kv = DeviceKvCache.build(
        model.rt,
        cfg.kinds.copy(),
        cfg.kv_heads,
        cfg.head_dim,
        512,
    )
    var row = cfg.kv_heads * cfg.head_dim
    var zeros = List[Float32](capacity=row)
    zeros.resize(row, Float32(0.0))
    var zbuf = upload_f32(model.rt, zeros)
    for p in range(warm_to):
        kv.append_device(model.rt, 0, zbuf, zbuf, p)
        kv.append_device(model.rt, 3, zbuf, zbuf, p)
    model.rt.ctx.synchronize()
    model.rt.release_f32(zbuf^, row)
    return kv^


def _leg_a(config: EngineConfig, path: String) raises -> Bool:
    """Leg A owns its model: device memory is shared
    across sequential builds, so no model may outlive
    its leg."""
    var eff = dispatched_flags(config)
    var model = _build(config, eff, path, PROOF_CONTEXT_LEN)
    var cfg = model.cpu.cfg.copy()
    var hidden = cfg.hidden
    var vmin = config.spec.verify_min_t
    var vmax = config.spec.verify_max_t
    var kv_host = _scratch_cache(model, 300)
    var kv_buf = _scratch_cache(model, 300)
    var x = _pattern(PROOF_T * hidden, 51)
    var x_buf = upload_f32(model.rt, x)
    var ok = True
    for layer in [0, 3]:
        var out_host = gpu_layer_step_verify(
            model.rt,
            model.weights,
            kv_host,
            model.cpu,
            x,
            PROOF_T,
            layer,
            300,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            vmin,
            vmax,
        )
        var out_buf = gpu_layer_step_verify_buf(
            model.rt,
            model.weights,
            kv_buf,
            model.cpu,
            x_buf.copy(),
            PROOF_T,
            layer,
            300,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            vmin,
            vmax,
            True,
        )
        var out_buf_host = download_f32(
            model.rt, out_buf, PROOF_T * hidden
        )
        var step1 = _exact(out_host, out_buf_host)
        print(
            "VERIFY_RESIDENT legA_L"
            + String(layer)
            + "_step1_exact="
            + String(1 if step1 else 0)
        )
        ok = ok and step1
        var out2_host = gpu_layer_step_verify(
            model.rt,
            model.weights,
            kv_host,
            model.cpu,
            out_host,
            PROOF_T,
            layer,
            300 + PROOF_T,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            vmin,
            vmax,
        )
        var out2_buf = gpu_layer_step_verify_buf(
            model.rt,
            model.weights,
            kv_buf,
            model.cpu,
            out_buf,
            PROOF_T,
            layer,
            300 + PROOF_T,
            model.attn_tile_positions,
            model.attn_max_splits,
            model.attn_split_span_positions,
            vmin,
            vmax,
            True,
        )
        var out2_buf_host = download_f32(
            model.rt, out2_buf, PROOF_T * hidden
        )
        var step2 = _exact(out2_host, out2_buf_host)
        print(
            "VERIFY_RESIDENT legA_L"
            + String(layer)
            + "_step2_exact="
            + String(1 if step2 else 0)
        )
        ok = ok and step2
    model.rt.release_f32(x_buf^, PROOF_T * hidden)
    return ok


def _leg_b_mode(
    config: EngineConfig, path: String, resident: Bool
) raises -> Tuple[UInt64, UInt64, List[Int]]:
    var eff = dispatched_flags(config)
    eff.verify_resident = resident
    var model = _build(config, eff, path, PROOF_CONTEXT_LEN)
    var prompt = List[Int](capacity=PROOF_BASE)
    for i in range(PROOF_BASE):
        prompt.append(1000 + (i % 500))
    _ = model.prefill_batch(prompt, 0)
    var block = List[Int]()
    for t in [13796, 26, 1573, 373, 290]:
        block.append(t)
    var captures = List[Int]()
    captures.append(0)
    captures.append(51)
    var out = model.forward_block_capturing_device(
        block,
        captures,
        config.spec.verify_min_t,
        config.spec.verify_max_t,
    )
    var logits_hash = _fnv(out[0])
    var captures_hash = _fnv(out[1])
    var argmax = model.forward_block_capturing_argmax_device(
        block,
        List[Int](),
        config.spec.verify_min_t,
        config.spec.verify_max_t,
    )
    var argmax_rows = argmax[0].copy()
    return (logits_hash, captures_hash, argmax_rows^)


def _cycle_prompt(total: Int) -> List[Int]:
    """The lookup proof's prompt, verbatim in shape:
    BOS, one lead token, then the 7-token cycle repeated
    to exactly `total` tokens."""
    var cycle = List[Int]()
    for t in [7963, 323, 11698, 373, 13796, 26, 589]:
        cycle.append(t)
    var prompt = List[Int]()
    prompt.append(200000)
    prompt.append(954)
    var i = 0
    while len(prompt) < total:
        prompt.append(cycle[i % len(cycle)])
        i += 1
    return prompt^


def _run_spec_leg(
    prompt: List[Int],
    config: EngineConfig,
    path: String,
    context_len: Int,
    resident: Bool,
) raises -> Tuple[List[Int], Int, Int]:
    var eff = dispatched_flags(config)
    eff.verify_resident = resident
    var model = _build(config, eff, path, context_len)
    var source = LookupDraftSource.open(
        model.cpu, LookupConfig.from_engine_config(config)
    )
    var layers = List[Int]()
    var session = GpuSpecSession[LookupDraftSource].from_engine_config(
        model^, source^, layers, config
    )
    session.begin(prompt)
    var out = session.generate(MAX_TOKENS, [EOS_ID])
    return (out^, session.stats.proposed, session.stats.accepted)


def _leg_c(
    name: String,
    prompt: List[Int],
    config: EngineConfig,
    path: String,
    context_len: Int,
) raises -> Bool:
    var host = _run_spec_leg(prompt, config, path, context_len, False)
    var res = _run_spec_leg(prompt, config, path, context_len, True)
    # The plain reference runs the per-row step loop
    # (both batch minimums set unreachable): the
    # batched prefill route refuses any prompt past
    # the sliding window by design (gpu_layer_step_
    # batch_cfg's gpu_kv_window_wrapped), on both
    # trees, so generate_device's default prefill
    # cannot produce a reference stream for legs B
    # and C at all. The step loop is plain serving's
    # own route and steps past the window through
    # the resident step; the batch-vs-step regression
    # leg in the standing proof set covers the two
    # routes' agreement inside the window.
    var plain_model = GpuGlimmerModel.open(
        path,
        context_len,
        config.model.gpu_budget_bytes,
        1_000_000,
        DEFAULT_GEMM_TILED_MIN_BATCH,
        1_000_000,
    )
    var plain = generate_device(
        plain_model, prompt.copy(), MAX_TOKENS, EOS_ID
    )
    var identical = len(host[0]) == len(plain) and len(res[0]) == len(plain)
    if identical:
        for i in range(len(plain)):
            if host[0][i] != plain[i] or res[0][i] != plain[i]:
                identical = False
                break
    var counts_match = host[1] == res[1] and host[2] == res[2]
    print(
        "VERIFY_RESIDENT legC_"
        + name
        + " identical="
        + String(1 if identical else 0)
        + " counts_match="
        + String(1 if counts_match else 0)
        + " proposed="
        + String(host[1])
        + " accepted="
        + String(host[2])
    )
    return identical and counts_match


def run() raises:
    var config = EngineConfig.load()
    var path = config.model.model_path
    var eff = dispatched_flags(config)
    print("VERIFY_RESIDENT model_path", path)
    print(
        "VERIFY_RESIDENT table_verify_resident="
        + String(1 if eff.verify_resident else 0)
    )
    var ok = True

    ok = _leg_a(config, path) and ok

    var host_b = _leg_b_mode(config, path, False)
    var res_b = _leg_b_mode(config, path, True)
    var b_match = host_b[0] == res_b[0] and host_b[1] == res_b[1]
    if b_match:
        if len(host_b[2]) != len(res_b[2]):
            b_match = False
        else:
            for i in range(len(host_b[2])):
                if host_b[2][i] != res_b[2][i]:
                    b_match = False
                    break
    print(
        "VERIFY_RESIDENT legB identical="
        + String(1 if b_match else 0)
        + " logits_fnv="
        + String(res_b[0])
        + " captures_fnv="
        + String(res_b[1])
    )
    ok = ok and b_match

    ok = _leg_c("A", _cycle_prompt(20), config, path, PROOF_CONTEXT_LEN) and ok
    ok = (
        _leg_c("B", _cycle_prompt(2100), config, path, PROOF_CONTEXT_LEN)
        and ok
    )
    ok = (
        _leg_c(
            "C", _cycle_prompt(4300), config, path, PROOF_CONTEXT_LEN_LONG
        )
        and ok
    )

    if ok:
        print("VERIFY_RESIDENT PASS")
    else:
        print("VERIFY_RESIDENT FAIL")
        exit(1)


def main():
    try:
        run()
    except e:
        print("VERIFY_RESIDENT FAILED:", e)
        exit(1)
