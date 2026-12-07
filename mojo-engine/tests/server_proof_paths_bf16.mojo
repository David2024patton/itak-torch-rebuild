# server_proof_paths_bf16.mojo - Pathways Stage 1 card
# stage proof (2026-12-02): the BF16 cache storage route
# (cache_bf16) exercised end to end on the card, against
# the f32 reference combination in the same window.
# NOT a TestSuite file: run explicitly on a GPU host,
# one leg per process:
#
#   mojo run -I src tests/server_proof_paths_bf16.mojo <leg> [arg]
#
# Legs (the filed owed list, bench/mojo-engine-paths-
# bf16a-2026-12-02.md):
#   construct          item 7: the plan KV lines for
#                      both routes (pure host math, no
#                      device allocation).
#   construct_one <dt> items 7 + 11: one full-context
#                      construction on one route, the
#                      priced reservation read back from
#                      the built model. One build per
#                      process (the RUNBOOK rule): the
#                      first window's combined leg OOM'd
#                      on the second in-process build
#                      (the allocator's cached chunk
#                      fragments), which is why the build
#                      legs are split.
#   construct_refusal  item 11: an over-budget bf16
#                      build refuses at construction's
#                      own reservation, by name.
#   golden <dtype>     item 1: the teacher-forced golden
#                      gate (first-8 [13796, 26, 1573,
#                      373, 290, 2167, 26899, 1212]).
#   fingerprint <dtype> item 2: the whole-prefill
#                      fingerprint pair at 512 / 1,022
#                      (the timing harness's LCG stream
#                      and last-row Float64 sum).
#   drift              item 3: worst logit diff, bf16
#                      vs f32, same 512 prefill.
#   decode <dtype> <n> item 4: decode tok/s at one
#                      stored depth (18 / 512 / 2,048),
#                      one model build per process (the
#                      first window's all-depths leg OOM'd
#                      its third in-process build on the
#                      allocator's fragmented chunk
#                      cache, the construct disease).
#   prefill <dtype>    item 5: prefill tok/s at 512 /
#                      1,022 (prefill_batch, 3 reps).
#   wrap               item 8: resident-verify wrap
#                      legs at histories 2,100 / 4,300
#                      under bf16 (resident vs host-
#                      chained must be identical), with
#                      the f32 resident stream recorded.
#   codec              item 10: host round-to-nearest-
#                      even codec vs the device scatter
#                      kernels' hardware cast, row for
#                      row (append_device and
#                      append_batch_device).
#   needle <depth>     item 6: needle recall at the
#                      claimed depth (56,000 / 123,000)
#                      under bf16, per-row step route
#                      (the standing past-window route).
#
# Every leg prints PATHS_BF16 lines and exits nonzero
# on a failed hard check. On a GPU-less host the model
# construction refuses by name (gpu_no_device): a host
# fact, not a pass.

from std.sys import argv, exit
from std.time import perf_counter_ns

from config import EngineConfig
from dispatch.table import dispatched_flags
from generate.sampler import greedy_argmax
from gpu.context import GpuRuntime, upload_f32
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from gpu.load_plan import plan_for_gpu_model
from kv.cache import LayerKind
from kv.cache_bf16 import bf16_bits_to_f32, f32_to_bf16_bits
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerModel
from spec.gpu_session import GpuSpecSession
from spec.lookup_source import LookupConfig, LookupDraftSource
from tokenizer.gguf_vocab import load_tokenizer_data
from tokenizer.tokenizer import Tokenizer

comptime FULL_CONTEXT = 131072
comptime PROOF_CONTEXT = 4096
comptime PROOF_CONTEXT_LONG = 8192
comptime EOS_ID = 200001


def _build(
    config: EngineConfig,
    path: String,
    context_len: Int,
    dtype: String,
    resident: Bool,
) raises -> GpuGlimmerModel:
    """The runner's construction with the resolved
    flags, the verify residency overridden per leg, and
    the constructor's tail in its true positional order:
    split-dot flag (wave 12), then the cache route, then
    the upstream-attention flag (Half B) after it (the
    model's positional law)."""
    var eff = dispatched_flags(config)
    eff.verify_resident = resident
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
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
        dtype,
        eff.prefill_attn_upstream_bf16,
    )


def _tokens(n: Int) -> List[Int]:
    # The timing harness's deterministic token stream,
    # verbatim (UInt32 LCG, seed 987654321, tokens
    # (state >> 8) % 200000): fingerprint sums are then
    # directly comparable to the standing pair.
    var out = List[Int](capacity=n)
    var state: UInt32 = 987654321
    for _ in range(n):
        state = state * 1664525 + 1013904223
        out.append(Int((state >> 8) % 200000))
    return out^


def _f32_bits(v: Float32) -> UInt32:
    var tmp = List[Float32](capacity=1)
    tmp.append(v)
    return tmp.unsafe_ptr().unsafe_bitcast[UInt32]()[unsafe_offset=0]


def _median(mut values: List[Int]) -> Int:
    for i in range(1, len(values)):
        var j = i
        while j > 0 and values[j - 1] > values[j]:
            var tmp = values[j - 1]
            values[j - 1] = values[j]
            values[j] = tmp
            j -= 1
    return values[len(values) // 2]


# ----------------------------------------------------------------
# construct


def _leg_construct(config: EngineConfig, path: String) raises:
    # The verdict is computed, not printed by rote: the load
    # plan's KV price per route must equal the figures the
    # Stage 1 filing recorded at full context (f32
    # 3,653,238,784 B; bf16 exactly half, 1,826,619,392 B).
    var cpu = GlimmerModel.open(path)
    for dtype in ["f32", "bf16"]:
        var plan = plan_for_gpu_model(
            cpu,
            FULL_CONTEXT,
            FULL_CONTEXT,
            0,
            0,
            0,
            0,
            0,
            Int(1) << 62,
            dtype,
        )
        print(
            "PATHS_BF16 plan dtype="
            + dtype
            + " kv_bytes="
            + String(plan.kv_bytes)
            + " weights_bytes="
            + String(plan.weights_bytes)
            + " total_bytes="
            + String(plan.total_bytes)
        )
        var expected_kv = 3653238784 if dtype == "f32" else 1826619392
        if plan.kv_bytes != expected_kv:
            print(
                "PATHS_BF16 construct FAIL dtype="
                + dtype
                + " kv_bytes="
                + String(plan.kv_bytes)
                + " expected="
                + String(expected_kv)
            )
            exit(1)
    print("PATHS_BF16 construct PASS")


def _leg_construct_one(
    config: EngineConfig, path: String, dtype: String
) raises:
    # Full-context construction on ONE route in its own
    # process: the priced reservation read back from the
    # built model itself (the built store's layer count
    # on its own slot, the other route's slot empty).
    var model = _build(config, path, FULL_CONTEXT, dtype, False)
    print(
        "PATHS_BF16 construct dtype="
        + dtype
        + " cache_dtype="
        + model.cache_dtype
        + " kv_total_bytes="
        + String(model.kv_total_bytes())
        + " kv_layers="
        + String(model.kv.layer_count())
        + " kv_bf16_layers="
        + String(model.kv_bf16.layer_count())
    )
    # Computed verdict (Stage 1 filing, item 11): the built
    # store prices at the filed figure for the route, all 52
    # layers sit on the route's own slot, and the other
    # route's slot is empty.
    var expected_kv = 3653238784 if dtype == "f32" else 1826619392
    var own_layers = (
        model.kv.layer_count() if dtype == "f32" else model.kv_bf16.layer_count()
    )
    var other_layers = (
        model.kv_bf16.layer_count() if dtype == "f32" else model.kv.layer_count()
    )
    if (
        model.cache_dtype != dtype
        or model.kv_total_bytes() != expected_kv
        or own_layers != 52
        or other_layers != 0
    ):
        print("PATHS_BF16 construct_one FAIL dtype=" + dtype)
        model.release_reservations()
        exit(1)
    model.release_reservations()
    print("PATHS_BF16 construct_one PASS")


def _leg_construct_refusal(config: EngineConfig, path: String) raises:
    # An over-budget bf16 build refuses at construction's
    # own reservation: budget one byte under the bf16
    # plan's total.
    var cpu2 = GlimmerModel.open(path)
    var bf16_plan = plan_for_gpu_model(
        cpu2, FULL_CONTEXT, FULL_CONTEXT, 0, 0, 0, 0, 0, Int(1) << 62, "bf16"
    )
    var refused = String("")
    try:
        var eff = dispatched_flags(config)
        _ = GpuGlimmerModel(
            GlimmerModel.open(path)^,
            FULL_CONTEXT,
            bf16_plan.total_bytes - 1,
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
            eff.gemv_q5k_hoist,
            eff.prefill_attn_gqa_splitdot,
            "bf16",
            eff.prefill_attn_upstream_bf16,
        )
        refused = "none"
    except e:
        refused = String(e)
    print("PATHS_BF16 construct over_budget_refusal=" + refused)
    if refused.find("gpu_budget_exceeded") < 0:
        print("PATHS_BF16 construct_refusal FAIL")
        exit(1)
    print("PATHS_BF16 construct_refusal PASS")


# ----------------------------------------------------------------
# golden


def _leg_golden(
    config: EngineConfig, path: String, dtype: String
) raises:
    var model = _build(config, path, PROOF_CONTEXT, dtype, False)
    var prompt = List[Int]()
    for t in [200000, 954, 7963, 323, 11698, 373]:
        prompt.append(t)
    var expected = List[Int]()
    for t in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        expected.append(t)
    var hidden = model.forward_rows(prompt.copy())
    var passed = 0
    for gi in range(len(expected)):
        var logits = model.logits(hidden)
        var pred = greedy_argmax(logits)
        var ok = 1 if pred == expected[gi] else 0
        passed += ok
        print(
            "PATHS_BF16 golden dtype="
            + dtype
            + " idx="
            + String(gi)
            + " pred="
            + String(pred)
            + " expected="
            + String(expected[gi])
            + " ok="
            + String(ok)
            + " win_logit="
            + String(logits[pred])
        )
        if gi < len(expected) - 1:
            hidden = model.step(expected[gi], len(prompt) + gi)
    print(
        "PATHS_BF16 golden dtype="
        + dtype
        + " "
        + String(passed)
        + "/8"
    )
    if passed != len(expected):
        exit(1)


# ----------------------------------------------------------------
# fingerprint + drift


def _prefill_logits(
    config: EngineConfig, path: String, dtype: String, n: Int
) raises -> Tuple[List[Float32], List[Float32]]:
    """(last hidden row, logits row) of the LCG prefill
    at n tokens on a fresh model of the given route."""
    var model = _build(config, path, PROOF_CONTEXT, dtype, False)
    var hidden = model.prefill_batch(_tokens(n), 0)
    var logits = model.logits(hidden.copy())
    return (hidden^, logits^)


def _leg_fingerprint(
    config: EngineConfig, path: String, dtype: String
) raises:
    # Expected hidden sums from the Stage 1 filing
    # (bench/mojo-engine-paths-bf16a-2026-12-02.md, item 2),
    # keyed by (dtype, tokens). The hash is byte-wise
    # FNV-1a 64 over each element's four little-endian
    # bytes, identical to probe_fp8_golden.mojo _hash_rows;
    # it is printed as fnv1a= for the record (no filing
    # records fnv constants beside these sums, so the sum
    # is the gated value; cycle-3 fix G024, fixed half).
    for n in [512, 1022]:
        var got = _prefill_logits(config, path, dtype, n)
        var row = got[0].copy()
        var total: Float64 = 0.0
        var hash: UInt64 = 14695981039346656037
        for i in range(len(row)):
            total += Float64(row[i])
            var b = _f32_bits(row[i])
            for k in range(4):
                var byte = UInt8((b >> UInt32(8 * k)) & UInt32(0xFF))
                hash = (hash ^ UInt64(byte)) * 1099511628211
        print(
            "PATHS_BF16 fingerprint dtype="
            + dtype
            + " tokens="
            + String(n)
            + " hidden_sum="
            + String(total)
            + " fnv1a="
            + String(hash)
        )
        var expected = Float64(0.0)
        if dtype == "f32" and n == 512:
            expected = Float64(369.1010090652853)
        elif dtype == "f32" and n == 1022:
            expected = Float64(99.85849310085177)
        elif dtype == "bf16" and n == 512:
            expected = Float64(370.1548028867692)
        elif dtype == "bf16" and n == 1022:
            expected = Float64(100.05427617952228)
        if total != expected:
            print(
                "PATHS_BF16 fingerprint FAIL dtype="
                + dtype
                + " tokens="
                + String(n)
                + " hidden_sum="
                + String(total)
                + " expected="
                + String(expected)
            )
            exit(1)


def _leg_drift(config: EngineConfig, path: String) raises:
    var refp = _prefill_logits(config, path, "f32", 512)
    var got = _prefill_logits(config, path, "bf16", 512)
    var ref_logits = refp[1].copy()
    var got_logits = got[1].copy()
    var worst: Float32 = 0.0
    var worst_at = -1
    for i in range(len(ref_logits)):
        var d = got_logits[i] - ref_logits[i]
        if d < 0:
            d = -d
        if d > worst:
            worst = d
            worst_at = i
    var ref_hidden = refp[0].copy()
    var got_hidden = got[0].copy()
    var worst_h: Float32 = 0.0
    for i in range(len(ref_hidden)):
        var d = got_hidden[i] - ref_hidden[i]
        if d < 0:
            d = -d
        if d > worst_h:
            worst_h = d
    print(
        "PATHS_BF16 drift worst_logit_diff="
        + String(worst)
        + " at="
        + String(worst_at)
        + " worst_hidden_diff="
        + String(worst_h)
        + " argmax_f32="
        + String(greedy_argmax(ref_logits))
        + " argmax_bf16="
        + String(greedy_argmax(got_logits))
    )
    # The frozen drift bound from the Stage 1 filing: worst
    # logit diff <= 0.02 at this shape, and the argmax must
    # agree across the two routes. Anything past either bar
    # fails the leg instead of filing as a pass.
    if worst > Float32(0.02) or greedy_argmax(ref_logits) != greedy_argmax(
        got_logits
    ):
        print("PATHS_BF16 drift FAIL")
        exit(1)
    print("PATHS_BF16 drift PASS")


# ----------------------------------------------------------------
# decode + prefill timing


def _leg_decode(
    config: EngineConfig, path: String, dtype: String, depth: Int
) raises:
    # One depth per process: one model build (the
    # RUNBOOK rule the first window's combined leg
    # violated at its third build).
    var model = _build(config, path, PROOF_CONTEXT, dtype, False)
    var hidden: List[Float32]
    if depth <= 24:
        hidden = model.prefill(_tokens(depth))
    else:
        hidden = model.prefill_batch(_tokens(depth), 0)
    var hidden_dev = model.hidden_device(hidden)
    var pos = depth
    # 3 warmup steps, then 12 timed (logits + step =
    # one production decode step).
    for _ in range(3):
        var row = model.logits_device(hidden_dev^)
        var nid = greedy_argmax(row)
        hidden_dev = model.step_device(nid, pos)
        pos += 1
    var times = List[Int]()
    for _ in range(12):
        var t0 = perf_counter_ns()
        var row = model.logits_device(hidden_dev^)
        var nid = greedy_argmax(row)
        hidden_dev = model.step_device(nid, pos)
        pos += 1
        times.append(Int(perf_counter_ns() - t0))
    var med_ns = _median(times)
    print(
        "PATHS_BF16 decode dtype="
        + dtype
        + " stored="
        + String(depth)
        + " median_us="
        + String(med_ns // 1000)
        + " tok_s="
        + String(Float64(1_000_000_000) / Float64(med_ns))
    )


def _leg_prefill(
    config: EngineConfig, path: String, dtype: String
) raises:
    for n in [512, 1022]:
        for rep in range(3):
            var model = _build(config, path, PROOF_CONTEXT, dtype, False)
            var toks = _tokens(n)
            var t0 = perf_counter_ns()
            _ = model.prefill_batch(toks, 0)
            var dt = Int(perf_counter_ns() - t0)
            print(
                "PATHS_BF16 prefill dtype="
                + dtype
                + " tokens="
                + String(n)
                + " rep="
                + String(rep)
                + " us="
                + String(dt // 1000)
                + " tok_s="
                + String(Float64(n) * Float64(1_000_000_000) / Float64(dt))
            )


# ----------------------------------------------------------------
# wrap


def _cycle_prompt(total: Int) -> List[Int]:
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


def _spec_run(
    config: EngineConfig,
    path: String,
    context_len: Int,
    dtype: String,
    resident: Bool,
    prompt: List[Int],
) raises -> Tuple[List[Int], Int, Int]:
    var model = _build(config, path, context_len, dtype, resident)
    var source = LookupDraftSource.open(
        model.cpu, LookupConfig.from_engine_config(config)
    )
    var layers = List[Int]()
    var session = GpuSpecSession[LookupDraftSource].from_engine_config(
        model^, source^, layers, config
    )
    session.begin(prompt)
    var out = session.generate(16, [EOS_ID])
    return (out^, session.stats.proposed, session.stats.accepted)


def _streams_equal(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _leg_wrap(config: EngineConfig, path: String) raises:
    var ok = True
    var cases = List[Tuple[Int, Int]]()
    cases.append((2100, PROOF_CONTEXT))
    cases.append((4300, PROOF_CONTEXT_LONG))
    for wc in cases:
        var history = wc[0]
        var ctx = wc[1]
        var prompt = _cycle_prompt(history)
        var bf_res = _spec_run(config, path, ctx, "bf16", True, prompt)
        var bf_host = _spec_run(config, path, ctx, "bf16", False, prompt)
        var f32_res = _spec_run(config, path, ctx, "f32", True, prompt)
        var bf_identical = _streams_equal(bf_res[0], bf_host[0]) and (
            bf_res[1] == bf_host[1] and bf_res[2] == bf_host[2]
        )
        var cross = _streams_equal(bf_res[0], f32_res[0])
        print(
            "PATHS_BF16 wrap history="
            + String(history)
            + " bf16_resident_eq_hostchained="
            + String(1 if bf_identical else 0)
            + " bf16_eq_f32_stream="
            + String(1 if cross else 0)
            + " proposed="
            + String(bf_res[1])
            + " accepted="
            + String(bf_res[2])
            + " f32_proposed="
            + String(f32_res[1])
            + " f32_accepted="
            + String(f32_res[2])
        )
        ok = ok and bf_identical
    if not ok:
        print("PATHS_BF16 wrap FAIL")
        exit(1)
    print("PATHS_BF16 wrap PASS")


# ----------------------------------------------------------------
# codec


def _codec_row(seed: Int) -> List[Float32]:
    """One adversarial 256-wide row: ordinary decimals,
    exact BF16 halfway ties (odd multiples of half the
    BF16 ulp at several scales), subnormal-scale tinies,
    large magnitudes, and both infinities."""
    var row = List[Float32](capacity=256)
    row.resize(256, Float32(0.0))
    for i in range(256):
        var k = i + seed * 256
        var mode = k % 6
        if mode == 0:
            row[i] = Float32(k) * Float32(0.1)
        elif mode == 1:
            # Tie at scale 1: (2k+1)/256 around 1.
            row[i] = Float32(1.0) + Float32(2 * (k % 64) + 1) / Float32(256.0)
        elif mode == 2:
            # Tie at scale 128: ulp 1, half-step 0.5.
            row[i] = Float32(128.0) + Float32(k % 32) + Float32(0.5)
        elif mode == 3:
            row[i] = Float32(-1) * Float32(k) * Float32(0.333333)
        elif mode == 4:
            row[i] = Float32(1e-30) * Float32(k + 1)
        else:
            row[i] = Float32(1e30) / Float32(k + 1)
    row[0] = Float32(3.4e38) * Float32(2.0)
    row[1] = Float32(-3.4e38) * Float32(2.0)
    return row^


def _codec_check(
    label: String,
    expected_rows: List[List[Float32]],
    got_rows: List[List[Float32]],
) -> Bool:
    var mismatches = 0
    var first = String("")
    for r in range(len(expected_rows)):
        for i in range(len(expected_rows[r])):
            var expect = bf16_bits_to_f32(
                f32_to_bf16_bits(expected_rows[r][i])
            )
            if _f32_bits(got_rows[r][i]) != _f32_bits(expect):
                mismatches += 1
                if first == "":
                    first = (
                        " row="
                        + String(r)
                        + " elem="
                        + String(i)
                        + " in="
                        + String(expected_rows[r][i])
                        + " expect="
                        + String(expect)
                        + " got="
                        + String(got_rows[r][i])
                    )
    print(
        "PATHS_BF16 codec "
        + label
        + " mismatches="
        + String(mismatches)
        + first
    )
    return mismatches == 0


def _leg_codec() raises:
    var rt = GpuRuntime.create(1 << 30)
    var kinds = List[LayerKind]()
    kinds.append(LayerKind.make_global())
    kinds.append(LayerKind.make_windowed(8))
    var cache = DeviceKvCacheBf16.build(rt, kinds, 2, 128, 64)
    var ok = True
    # Per-row appends on the global layer (positions
    # 0..3), K and V: the host append (one-row f32
    # staging + the narrowing device scatter) and one
    # resident append_device at position 4.
    var expect_k = List[List[Float32]]()
    var expect_v = List[List[Float32]]()
    var got_k = List[List[Float32]]()
    var got_v = List[List[Float32]]()
    for p in range(4):
        var k = _codec_row(p)
        var v = _codec_row(100 + p)
        cache.append(rt, 0, k, v, p)
        expect_k.append(k^)
        expect_v.append(v^)
    var dk = _codec_row(400)
    var dv = _codec_row(500)
    var dk_buf = upload_f32(rt, dk)
    var dv_buf = upload_f32(rt, dv)
    cache.append_device(rt, 0, dk_buf, dv_buf, 4)
    rt.ctx.synchronize()
    expect_k.append(dk^)
    expect_v.append(dv^)
    for p in range(5):
        got_k.append(cache.read_key_row(rt, 0, p))
        got_v.append(cache.read_value_row(rt, 0, p))
    ok = _codec_check("append+append_device K", expect_k, got_k) and ok
    ok = _codec_check("append+append_device V", expect_v, got_v) and ok
    # Batched appends on the windowed layer (3 rows at
    # positions 0..2) from resident batch buffers, read
    # back through the widening row surface.
    var bk = List[Float32]()
    var bv = List[Float32]()
    var bexpect_k = List[List[Float32]]()
    var bexpect_v = List[List[Float32]]()
    for p in range(3):
        var k = _codec_row(200 + p)
        var v = _codec_row(300 + p)
        for j in range(len(k)):
            bk.append(k[j])
            bv.append(v[j])
        bexpect_k.append(k^)
        bexpect_v.append(v^)
    var bk_buf = upload_f32(rt, bk)
    var bv_buf = upload_f32(rt, bv)
    cache.append_batch_device(rt, 1, bk_buf, bv_buf, 3, 0)
    rt.ctx.synchronize()
    var bgot_k = List[List[Float32]]()
    var bgot_v = List[List[Float32]]()
    for p in range(3):
        bgot_k.append(cache.read_key_row(rt, 1, p))
        bgot_v.append(cache.read_value_row(rt, 1, p))
    ok = _codec_check("append_batch_device K", bexpect_k, bgot_k) and ok
    ok = _codec_check("append_batch_device V", bexpect_v, bgot_v) and ok
    if not ok:
        print("PATHS_BF16 codec FAIL")
        exit(1)
    print("PATHS_BF16 codec PASS")


# ----------------------------------------------------------------
# needle


def _leg_needle(
    config: EngineConfig, path: String, depth: Int
) raises:
    var data = load_tokenizer_data(path)
    var tok = Tokenizer.build(data^)
    var filler = tok.encode(
        "The quick brown fox jumps over the lazy dog near"
        " the river bank while the sun climbs over the"
        " hills. "
    )
    var needle = tok.encode("The secret vault code is 73914.")
    var query = tok.encode("The secret vault code is")
    if len(query) >= len(needle):
        print("PATHS_BF16 needle FAIL tokenizer prefix shape")
        exit(1)
    for i in range(len(query)):
        if needle[i] != query[i]:
            print("PATHS_BF16 needle FAIL query not a needle prefix")
            exit(1)
    var expected = List[Int]()
    for i in range(len(query), len(needle)):
        expected.append(needle[i])
    var prompt = List[Int]()
    prompt.append(tok.bos_id())
    var half = depth // 2
    while len(prompt) < half:
        for i in range(len(filler)):
            prompt.append(filler[i])
    for i in range(len(needle)):
        prompt.append(needle[i])
    while len(prompt) < depth - len(query):
        for i in range(len(filler)):
            prompt.append(filler[i])
    for i in range(len(query)):
        prompt.append(query[i])
    print(
        "PATHS_BF16 needle depth_claimed="
        + String(depth)
        + " prompt_tokens="
        + String(len(prompt))
        + " expected_ids="
        + String(len(expected))
    )
    # Per-row step route (batch minimums unreachable):
    # the standing route for past-window prompts.
    var eff = dispatched_flags(config)
    var model = GpuGlimmerModel(
        GlimmerModel.open(path)^,
        FULL_CONTEXT,
        config.model.gpu_budget_bytes,
        config.attention.tile_positions,
        config.attention.max_splits,
        config.attention.split_span_positions,
        1_000_000,
        config.prefill.gemm_tiled_min_batch,
        1_000_000,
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
        eff.gemv_q5k_hoist,
        eff.prefill_attn_gqa_splitdot,
        "bf16",
        eff.prefill_attn_upstream_bf16,
    )
    var t0 = perf_counter_ns()
    var hidden = model.step(prompt[0], 0)
    for i in range(1, len(prompt)):
        hidden = model.step(prompt[i], i)
        if i % 8192 == 8191:
            print(
                "PATHS_BF16 needle progress pos="
                + String(i + 1)
                + " elapsed_s="
                + String(
                    Int(perf_counter_ns() - t0) // 1_000_000_000
                )
            )
    var got = List[Int]()
    var next_hidden = hidden^
    for g in range(len(expected) + 2):
        var logits = model.logits(next_hidden)
        var nid = greedy_argmax(logits)
        got.append(nid)
        if g < len(expected) + 1:
            next_hidden = model.step(nid, len(prompt) + g)
    var matched = len(got) >= len(expected)
    if matched:
        for i in range(len(expected)):
            if got[i] != expected[i]:
                matched = False
    var got_text = tok.decode_lossy(got)
    print(
        "PATHS_BF16 needle depth="
        + String(depth)
        + " pass="
        + String(1 if matched else 0)
        + " generated_text=["
        + got_text
        + "] prefill_s="
        + String(Int(perf_counter_ns() - t0) // 1_000_000_000)
    )
    if not matched:
        exit(1)


# ----------------------------------------------------------------


def run() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: server_proof_paths_bf16 <leg> [arg]")
        exit(2)
    var leg = String(args[1])
    var config = EngineConfig.load()
    var path = config.model.model_path
    print("PATHS_BF16 leg=" + leg + " model_path=" + path)
    if leg == "construct":
        _leg_construct(config, path)
    elif leg == "construct_one":
        _leg_construct_one(config, path, String(args[2]))
    elif leg == "construct_refusal":
        _leg_construct_refusal(config, path)
    elif leg == "golden":
        _leg_golden(config, path, String(args[2]))
    elif leg == "fingerprint":
        _leg_fingerprint(config, path, String(args[2]))
    elif leg == "drift":
        _leg_drift(config, path)
    elif leg == "decode":
        _leg_decode(config, path, String(args[2]), Int(String(args[3])))
    elif leg == "prefill":
        _leg_prefill(config, path, String(args[2]))
    elif leg == "wrap":
        _leg_wrap(config, path)
    elif leg == "codec":
        _leg_codec()
    elif leg == "needle":
        _leg_needle(config, path, Int(String(args[2])))
    else:
        print("unknown leg: " + leg)
        exit(2)


def main():
    try:
        run()
    except e:
        print("PATHS_BF16 FAILED:", e)
        exit(1)
