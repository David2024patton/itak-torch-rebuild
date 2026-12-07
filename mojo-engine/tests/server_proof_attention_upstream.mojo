# server_proof_attention_upstream.mojo - server-card
# proof driver for Pathways Stage 1 Half B's upstream
# RDNA attention route (attn_upstream_bf16).
#
# NOT a TestSuite file: run explicitly on a GPU host with
#   mojo run -I src tests/server_proof_attention_upstream.mojo
#
# What it proves, in one run (all numbers printed, exits
# nonzero on a hard miss): the route, called through the
# batch attention contract (_attention_batch_tiled_buf
# with attn_upstream standing) over a real BF16 store at
# Glimmer's geometry (32 Q heads, 2 KV heads, head_dim
# 128), computes the math class its CPU twin models
# (attention_upstream_bf16_cpu: BF16 operands, f32
# scores and accumulation, BF16 probabilities, BF16
# output):
#
#   leg A (global layer, batch 8 at start 10, span 18)
#   leg B (global layer, batch 16 at start 496, span 512)
#   leg C (window layer 2048, batch 8 at start 292,
#          span 300, pre-wrap: the sliding mask's span)
#   leg D (global layer, batch 16 at start 496, span 512,
#          the leg B shape at scale 32; cycle-3 fix G079)
#
# Each leg's device output is compared against the twin
# (the class agreement: worst abs and rel diff printed;
# a leg misses hard past abs 0.05 - per-element rel is
# printed for the record only, since attention outputs
# cross zero and a near-zero element's rel says nothing
# - which would mean the route is not computing the
# modeled class at all) and
# against the f32 reference twin
# (attention_batch_causal_cpu), whose distance is the
# combination's drift reading - printed, and the card
# filing freezes the bound from it. A fourth comparison
# runs the standing grouped route (attn_gqa over an f32
# store holding the same rows) and prints the
# route-to-route drift at leg A's shape.
#
# Negative leg: the same call over the f32 store must
# refuse with the combination's name
# (path_combo_upstream_attn_needs_bf16_or_fp8_cache) -
# the route over the wrong store is the illegal
# combination arriving at the seam.
#
# The buffers carry PRE-ROTATED Q/K (the attention
# contract), here the deterministic fixture values; the
# store's append narrows them to BF16 with the hardware
# cast, and the twin rounds the same fixture values
# with the host codec - the card stage's codec
# agreement (Half A item 10) is what makes those two
# roundings one rounding. On a GPU-less host GpuRuntime
# creation fails loudly; that is a host fact, not a
# pass. This harness is the route's device-correctness
# leg only; the combination's full owed card list
# (golden gate, fingerprint pair, decode and prefill
# figures, needles, load-plan line, wrap legs) is in
# the stage filing, bench/mojo-engine-paths-halfb-
# 2026-12-02.md.

from std.sys import exit

from attention.attention import attn_split_count
from attention.upstream_bf16 import attention_upstream_bf16_cpu
from gpu.context import GpuRuntime, download_f32, upload_f32
from gpu.device_kv import DeviceKvCache
from gpu.device_kv_bf16 import DeviceKvCacheBf16
from kv.cache import LayerKind
from model.gpu_layer_batch import attention_batch_causal_cpu
from model.gpu_layer_batch.resident import _attention_batch_tiled_buf

comptime Q_HEADS = 32
comptime KV_HEADS = 2
comptime HEAD_DIM = 128
comptime TILE = 32
comptime MAX_SPLITS = 8
comptime SPLIT_SPAN = 128


def _det(i: Int) -> Float32:
    return Float32(((i * 37 + 13) % 31) - 15) / Float32(8.0)


def _make(n: Int, seed: Int, scale: Float32 = 1.0) -> List[Float32]:
    var x = List[Float32](capacity=n)
    x.resize(n, Float32(0.0))
    for i in range(n):
        x[i] = _det(i + seed * 101) * scale
    return x^


def _worst(got: List[Float32], want: List[Float32]) -> Tuple[Float32, Float32]:
    """(worst abs diff, worst rel diff) over two
    same-length rows; rel is against the larger
    magnitude of the pair, floored at 1e-6."""
    var wa = Float32(0.0)
    var wr = Float32(0.0)
    for i in range(len(got)):
        var d = got[i] - want[i]
        if d < 0:
            d = -d
        var m = got[i] if got[i] >= 0 else -got[i]
        var w = want[i] if want[i] >= 0 else -want[i]
        if w > m:
            m = w
        if m < Float32(1e-6):
            m = Float32(1e-6)
        var r = d / m
        if d > wa:
            wa = d
        if r > wr:
            wr = r
    return (wa, wr)


def _leg(
    mut rt: GpuRuntime,
    mut store: DeviceKvCacheBf16,
    name: String,
    layer: Int,
    batch: Int,
    start: Int,
    keys: List[Float32],
    values: List[Float32],
    scale: Float32 = 1.0,
) raises -> Bool:
    var span = start + batch
    var q_rows = _make(batch * Q_HEADS * HEAD_DIM, 11 + layer, scale)
    var q_dev = upload_f32(rt, q_rows)
    var out_dev = _attention_batch_tiled_buf(
        rt,
        store,
        layer,
        q_dev,
        batch,
        start,
        Q_HEADS,
        KV_HEADS,
        HEAD_DIM,
        TILE,
        MAX_SPLITS,
        SPLIT_SPAN,
        attn_upstream=True,
    )
    var got = download_f32(rt, out_dev, batch * Q_HEADS * HEAD_DIM)
    var twin = attention_upstream_bf16_cpu(
        q_rows, keys, values, start + 1, Q_HEADS, KV_HEADS, HEAD_DIM
    )
    var ref_out = attention_batch_causal_cpu(
        q_rows,
        keys,
        values,
        start + 1,
        Q_HEADS,
        KV_HEADS,
        HEAD_DIM,
        attn_split_count(span, SPLIT_SPAN, MAX_SPLITS),
        TILE,
    )
    var t = _worst(got, twin)
    var r = _worst(got, ref_out)
    print(
        "ATTN_UPSTREAM_PROOF leg",
        name,
        "span",
        String(span),
        "twin_abs",
        String(t[0]),
        "twin_rel",
        String(t[1]),
        "ref_abs",
        String(r[0]),
        "ref_rel",
        String(r[1]),
    )
    if t[0] > Float32(0.05):
        print("ATTN_UPSTREAM_PROOF FAIL leg", name, "past the class bar")
        return False
    return True


def main():
    try:
        var rt = GpuRuntime.create(1 << 30)
        var pattern = List[LayerKind]()
        pattern.append(LayerKind.make_global())
        pattern.append(LayerKind.make_windowed(2048))
        var kv_width = KV_HEADS * HEAD_DIM

        # The BF16 store: 512 rows on the global layer,
        # 300 on the window layer.
        var store = DeviceKvCacheBf16.build(rt, pattern, KV_HEADS, HEAD_DIM, 1024)
        var keys_g = _make(512 * kv_width, 13)
        var values_g = _make(512 * kv_width, 17)
        store.append_batch_device(
            rt, 0, upload_f32(rt, keys_g), upload_f32(rt, values_g), 512, 0
        )
        var keys_w = _make(300 * kv_width, 23)
        var values_w = _make(300 * kv_width, 29)
        store.append_batch_device(
            rt, 1, upload_f32(rt, keys_w), upload_f32(rt, values_w), 300, 0
        )

        var ok = True
        ok = _leg(rt, store, "A_global_span18", 0, 8, 10, keys_g, values_g) and ok
        ok = _leg(rt, store, "B_global_span512", 0, 16, 496, keys_g, values_g) and ok
        ok = _leg(rt, store, "C_window_span300", 1, 8, 292, keys_w, values_w) and ok

        # Leg D (cycle-3 fix G079): leg B's shape over a
        # second store holding the same fixture family at
        # scale 32 (elements in [-60, 60]), so the upstream
        # route is also exercised in the saturated-softmax
        # regime, against its CPU twin under the same 0.05
        # class gate.
        var store_d = DeviceKvCacheBf16.build(rt, pattern, KV_HEADS, HEAD_DIM, 1024)
        var keys_d = _make(512 * kv_width, 13, Float32(32.0))
        var values_d = _make(512 * kv_width, 17, Float32(32.0))
        store_d.append_batch_device(
            rt, 0, upload_f32(rt, keys_d), upload_f32(rt, values_d), 512, 0
        )
        ok = _leg(
            rt,
            store_d,
            "D_global_span512_hot",
            0,
            16,
            496,
            keys_d,
            values_d,
            Float32(32.0),
        ) and ok

        # Route-to-route at leg A's shape: the standing
        # grouped route over an f32 store holding the
        # same rows.
        var f32store = DeviceKvCache.build(rt, pattern, KV_HEADS, HEAD_DIM, 1024)
        for j in range(512):
            var k_row = List[Float32](capacity=kv_width)
            var v_row = List[Float32](capacity=kv_width)
            k_row.resize(kv_width, Float32(0.0))
            v_row.resize(kv_width, Float32(0.0))
            for d in range(kv_width):
                k_row[d] = keys_g[j * kv_width + d]
                v_row[d] = values_g[j * kv_width + d]
            f32store.append(rt, 0, k_row, v_row, j)
        var q_rows = _make(8 * Q_HEADS * HEAD_DIM, 11)
        var q_dev = upload_f32(rt, q_rows)
        var grouped = download_f32(
            rt,
            _attention_batch_tiled_buf(
                rt,
                f32store,
                0,
                q_dev,
                8,
                10,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                TILE,
                MAX_SPLITS,
                SPLIT_SPAN,
                attn_gqa=True,
            ),
            8 * Q_HEADS * HEAD_DIM,
        )
        var upstream = download_f32(
            rt,
            _attention_batch_tiled_buf(
                rt,
                store,
                0,
                upload_f32(rt, q_rows),
                8,
                10,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                TILE,
                MAX_SPLITS,
                SPLIT_SPAN,
                attn_upstream=True,
            ),
            8 * Q_HEADS * HEAD_DIM,
        )
        var rr = _worst(upstream, grouped)
        print(
            "ATTN_UPSTREAM_PROOF route_to_route span 18 abs",
            String(rr[0]),
            "rel",
            String(rr[1]),
        )

        # Negative leg: the route over the f32 store
        # refuses by the combination's name.
        var refused = False
        try:
            _ = _attention_batch_tiled_buf(
                rt,
                f32store,
                0,
                upload_f32(rt, q_rows),
                8,
                10,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                TILE,
                MAX_SPLITS,
                SPLIT_SPAN,
                attn_upstream=True,
            )
        except e:
            refused = (
                "path_combo_upstream_attn_needs_bf16_or_fp8_cache" in String(e)
            )
            print("ATTN_UPSTREAM_PROOF refusal:", String(e))
        print("ATTN_UPSTREAM_PROOF negative_leg refused", String(refused))
        if not refused:
            ok = False

        print("ATTN_UPSTREAM_PROOF", "PASS" if ok else "FAIL")
        if not ok:
            exit(1)
    except e:
        print("ATTN_UPSTREAM_PROOF ERROR", String(e))
        exit(1)
