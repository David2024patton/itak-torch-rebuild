# test_verify_wrap.mojo - Wave VERIFY-WRAP: THE HOST
# PROOF that the device verify forward can cross a
# sliding layer's window wrap.
#
# The boundary (L1-GPU Window A leg 3B): a verify block
# at positions 2048..2055 on a 2048 window refused
# gpu_kv_window_wrapped, because the batch attention
# appends the whole block before its single launch and
# past the wrap every element but the last would attend
# to rows the block's own appends evicted. The fix
# (spec/gpu_verify.mojo) routes a wrapping block through
# the step loop's append/attend interleave. Three proof
# layers here, all host-side:
#
# 1. THE ROUTE TABLE: verify_block_wraps' boundary is
#    exact - start + batch == window stays on the batch
#    route (nothing is evicted), == window + 1 is the
#    first wrapping block, leg 3B's own shape included.
# 2. THE DIAGNOSIS, PINNED NUMERICALLY: with uniform
#    attention (zero K rows, position-valued V rows) the
#    batch attention twin equals the per-row step twin
#    element for element BEFORE the wrap; past the wrap
#    its last element still equals the step row while
#    its first element diverges by exactly the evicted
#    row's contribution. That is the invariant the
#    refusal protected, and the reason the fix had to
#    change the interleave, not the counts.
# 3. THE SESSION MACHINERY ACROSS WRAPS: the CPU
#    SpecSession - whose forward_block_capturing IS the
#    append/attend interleave the device rows route
#    mirrors, sharing the session's checkpoint / rewind /
#    walk code with the device session - runs the tiny
#    fixture (sliding window 8) with prompts that cross
#    the window inside begin() and 32 generated tokens
#    sweeping five wraps, at depths 1..4, greedy streams
#    token-identical to the plain step-loop reference,
#    rewind accounting exact after every run, sampled
#    runs seed-deterministic. The DFlash-shaped session
#    (the fixture draft) is the session under test
#    throughout: the boundary was shared, so is the
#    crossing.
#
# What this file does NOT prove: device execution of
# the rows route. That is the card leg scripted in
# bench/mojo-engine-wave-verify-wrap-2026-11-30.md
# (Window A leg 3B at 2,100 tokens plus a 4,300-token
# two-wrap leg), owed under David's CPU-then-GPU rule.
# The fixture builders below are the spec wave's tiny
# target/draft pair, copied per this repo's per-file
# fixture convention (test_spec_session.mojo), with
# this file's own /tmp paths.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import parse_gguf
from model.model import GlimmerModel
from spec.dflash_config import load_dflash_config
from spec.dflash_model import DflashModel, load_draft_slot
from spec.dflash_speculator import DflashSpeculator
from spec.sampler_walk import spec_argmax_row
from spec.session import SpecSession, burst_next

comptime H = 32
comptime FF = 64
comptime QH = 4
comptime KVH = 2
comptime HD = 8
comptime VOCAB = 16
comptime EPS = Float32(1.0e-5)

comptime TARGET_PATH = "/tmp/tiny_verify_wrap_target.gguf"
comptime DRAFT_PATH = "/tmp/tiny_verify_wrap_draft.gguf"


def _w(seed: Int, i: Int) -> Float32:
    var v = (seed * 7919 + i * 104729 + 13) % 997
    return Float32(v) / Float32(997.0) * Float32(0.7) - Float32(0.35)


def _norm_w(i: Int) -> Float32:
    return Float32(0.9) + Float32(i % 7) * Float32(0.03)


def _fill(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):
        out.append(_w(seed, i))
    return out^


def _norm_fill(n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(_norm_w(i))
    return out^


def _put_u32(mut b: List[UInt8], v: Int):
    for s in range(4):
        b.append(UInt8((v >> (8 * s)) & 0xFF))


def _put_u64(mut b: List[UInt8], v: Int):
    for s in range(8):
        b.append(UInt8((v >> (8 * s)) & 0xFF))


def _put_f32(mut b: List[UInt8], v: Float32):
    var bits = v.to_bits()
    for s in range(4):
        b.append(UInt8((Int(bits) >> (8 * s)) & 0xFF))


def _put_str(mut b: List[UInt8], s: String):
    _put_u64(b, s.byte_length())
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        b.append(bytes[i])


def _meta_u32(mut b: List[UInt8], key: String, v: Int):
    _put_str(b, key)
    _put_u32(b, 4)
    _put_u32(b, v)


def _meta_f32(mut b: List[UInt8], key: String, v: Float32):
    _put_str(b, key)
    _put_u32(b, 6)
    _put_f32(b, v)


def _meta_str(mut b: List[UInt8], key: String, v: String):
    _put_str(b, key)
    _put_u32(b, 8)
    _put_str(b, v)


def _meta_bool_array(mut b: List[UInt8], key: String, vals: List[Bool]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 7)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        b.append(UInt8(1) if vals[i] else UInt8(0))


def _meta_u32_array(mut b: List[UInt8], key: String, vals: List[Int]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 4)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        _put_u32(b, vals[i])


def _meta_str_array(mut b: List[UInt8], key: String, vals: List[String]):
    _put_str(b, key)
    _put_u32(b, 9)
    _put_u32(b, 8)
    _put_u64(b, len(vals))
    for i in range(len(vals)):
        _put_str(b, vals[i])


struct _TSpec(Copyable, Movable):
    var name: String
    var dims: List[Int]
    var values: List[Float32]

    def __init__(
        out self, name: String, var dims: List[Int], var values: List[Float32]
    ):
        self.name = name
        self.dims = dims^
        self.values = values^


def _spec2(name: String, rows: Int, cols: Int, seed: Int) -> _TSpec:
    var dims = List[Int]()
    dims.append(cols)
    if rows != 1:
        dims.append(rows)
    return _TSpec(name, dims^, _fill(rows, cols, seed))


def _spec_norm(name: String, n: Int) -> _TSpec:
    var dims = List[Int]()
    dims.append(n)
    return _TSpec(name, dims^, _norm_fill(n))


def _write_gguf(
    path: String, specs: List[_TSpec], meta: List[UInt8], count: Int
) raises:
    var offsets = List[Int]()
    var cur = 0
    for i in range(len(specs)):
        offsets.append(cur)
        cur += len(specs[i].values) * 4
        while cur % 32 != 0:
            cur += 1
    var hdr = List[UInt8]()
    _put_u32(hdr, 0x46554747)
    _put_u32(hdr, 3)
    _put_u64(hdr, len(specs))
    _put_u64(hdr, count)
    for i in range(len(meta)):
        hdr.append(meta[i])
    for i in range(len(specs)):
        _put_str(hdr, specs[i].name)
        _put_u32(hdr, len(specs[i].dims))
        for d in range(len(specs[i].dims)):
            _put_u64(hdr, specs[i].dims[d])
        _put_u32(hdr, 0)
        _put_u64(hdr, offsets[i])
    while len(hdr) % 32 != 0:
        hdr.append(UInt8(0))
    var data_start = len(hdr)
    var out = List[UInt8]()
    for i in range(len(hdr)):
        out.append(hdr[i])
    for i in range(len(specs)):
        while len(out) - data_start < offsets[i]:
            out.append(UInt8(0))
        for j in range(len(specs[i].values)):
            _put_f32(out, specs[i].values[j])
    var f = open(path, "w")
    f.write_bytes(out)
    f.close()


def build_target(path: String) raises:
    var specs = List[_TSpec]()
    specs.append(_spec2("token_embd.weight", VOCAB, H, 5))
    specs.append(_spec_norm("output_norm.weight", H))
    specs.append(_spec2("output.weight", VOCAB, H, 9))
    var suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "attn_gate.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "post_ffw_norm.weight",
    ]
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((H, 1))
    shapes.append((QH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((HD, 1))
    shapes.append((HD, 1))
    shapes.append((H, QH * HD))
    shapes.append((QH * HD, H))
    shapes.append((H, 1))
    shapes.append((H, 1))
    shapes.append((FF, H))
    shapes.append((FF, H))
    shapes.append((H, FF))
    shapes.append((H, 1))
    var norm_idx = [0, 4, 5, 8, 9, 13]
    for layer in range(4):
        for i in range(len(suffixes)):
            var name = "blk." + String(layer) + "." + suffixes[i]
            var is_norm = False
            for j in range(len(norm_idx)):
                if norm_idx[j] == i:
                    is_norm = True
            if is_norm:
                specs.append(
                    _spec_norm(name, shapes[i][0] * shapes[i][1])
                )
            else:
                specs.append(
                    _spec2(
                        name,
                        shapes[i][0],
                        shapes[i][1],
                        300 + layer * 61 + i * 31,
                    )
                )
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "muse-glimmer")
    count += 1
    _meta_str(meta, "general.name", "tiny-spec-target")
    count += 1
    _meta_u32(meta, "muse-glimmer.block_count", 4)
    count += 1
    _meta_u32(meta, "muse-glimmer.context_length", 64)
    count += 1
    _meta_u32(meta, "muse-glimmer.embedding_length", H)
    count += 1
    _meta_u32(meta, "muse-glimmer.feed_forward_length", FF)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.head_count", QH)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.head_count_kv", KVH)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.key_length", HD)
    count += 1
    _meta_u32(meta, "muse-glimmer.attention.value_length", HD)
    count += 1
    # Window 8: the depth-4 verify span (5 positions) must
    # fit the smallest windowed layer's ring - the KV
    # checkpoint refuses a wider span by name
    # (kv_checkpoint_bound_exceeds_window), and the
    # engine-default depth is part of the proof.
    _meta_u32(meta, "muse-glimmer.attention.sliding_window", 8)
    count += 1
    _meta_f32(meta, "muse-glimmer.attention.layer_norm_rms_epsilon", EPS)
    count += 1
    _meta_f32(meta, "muse-glimmer.rope.freq_base", Float32(500000.0))
    count += 1
    _meta_f32(meta, "muse-glimmer.final_logit_softcapping", Float32(20.0))
    count += 1
    _meta_f32(meta, "muse-glimmer.logit_scale", Float32(0.1961161345243454))
    count += 1
    var pat = List[Bool]()
    pat.append(True)
    pat.append(False)
    pat.append(True)
    pat.append(False)
    _meta_bool_array(meta, "muse-glimmer.attention.sliding_window_pattern", pat)
    count += 1
    var toks = List[String]()
    for i in range(VOCAB):
        toks.append("t" + String(i))
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.eos_token_id", 15)
    count += 1
    _write_gguf(path, specs, meta, count)


def build_draft(path: String) raises:
    # No token_embd / output tensors: the draft borrows the
    # target's, the real file's shape.
    var specs = List[_TSpec]()
    specs.append(_spec2("fc.weight", H, 2 * H, 41))
    specs.append(_spec_norm("enc.output_norm.weight", H))
    specs.append(_spec_norm("output_norm.weight", H))
    var suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_output.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ]
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((H, 1))
    shapes.append((QH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((KVH * HD, H))
    shapes.append((HD, 1))
    shapes.append((HD, 1))
    shapes.append((H, QH * HD))
    shapes.append((H, 1))
    shapes.append((FF, H))
    shapes.append((FF, H))
    shapes.append((H, FF))
    var norm_idx = [0, 4, 5, 7]
    for layer in range(2):
        for i in range(len(suffixes)):
            var name = "blk." + String(layer) + "." + suffixes[i]
            var is_norm = False
            for j in range(len(norm_idx)):
                if norm_idx[j] == i:
                    is_norm = True
            if is_norm:
                specs.append(_spec_norm(name, shapes[i][0] * shapes[i][1]))
            else:
                specs.append(
                    _spec2(
                        name,
                        shapes[i][0],
                        shapes[i][1],
                        100 + layer * 61 + i * 31,
                    )
                )
    var meta = List[UInt8]()
    var count = 0
    _meta_str(meta, "general.architecture", "dflash")
    count += 1
    _meta_str(meta, "general.name", "tiny-spec-draft")
    count += 1
    _meta_u32(meta, "dflash.block_count", 2)
    count += 1
    _meta_u32(meta, "dflash.context_length", 64)
    count += 1
    _meta_u32(meta, "dflash.embedding_length", H)
    count += 1
    _meta_u32(meta, "dflash.feed_forward_length", FF)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count", QH)
    count += 1
    _meta_u32(meta, "dflash.attention.head_count_kv", KVH)
    count += 1
    _meta_u32(meta, "dflash.attention.key_length", HD)
    count += 1
    _meta_u32(meta, "dflash.attention.value_length", HD)
    count += 1
    _meta_u32(meta, "dflash.attention.sliding_window", 4)
    count += 1
    _meta_f32(meta, "dflash.attention.layer_norm_rms_epsilon", EPS)
    count += 1
    _meta_f32(meta, "dflash.rope.freq_base", Float32(10000.0))
    count += 1
    _meta_u32(meta, "dflash.block_size", 8)
    count += 1
    var tl = List[Int]()
    tl.append(1)
    tl.append(3)
    _meta_u32_array(meta, "dflash.target_layers", tl)
    count += 1
    var pat = List[Bool]()
    pat.append(True)
    pat.append(False)
    _meta_bool_array(meta, "dflash.attention.sliding_window_pattern", pat)
    count += 1
    var toks = List[String]()
    for i in range(VOCAB):
        toks.append("t" + String(i))
    _meta_str_array(meta, "tokenizer.ggml.tokens", toks)
    count += 1
    _meta_u32(meta, "tokenizer.ggml.mask_token_id", 15)
    count += 1
    _write_gguf(path, specs, meta, count)


def plain_greedy(prompt: List[Int], count: Int) raises -> List[Int]:
    """The plain reference: prefill argmax, then step +
    logits + argmax, from model primitives only."""
    var model = GlimmerModel.open(TARGET_PATH)
    var empty_layers = List[Int]()
    var got = model.forward_block_capturing(prompt, empty_layers)
    var logits = got[0].copy()
    var stream = List[Int]()
    var pos = len(prompt)
    var next = spec_argmax_row(logits, (len(prompt) - 1) * VOCAB, VOCAB)
    stream.append(next)
    while len(stream) < count:
        var hidden = model.step(stream[len(stream) - 1], pos)
        pos += 1
        var row = model.logits(hidden)
        stream.append(spec_argmax_row(row, 0, VOCAB))
    return stream^


def spec_session(
    depth: Int,
    burst_min: Int,
    burst_max: Int,
    temperature: Float32 = 0.0,
    seed: UInt64 = 0,
) raises -> SpecSession[DflashSpeculator]:
    var target = GlimmerModel.open(TARGET_PATH)
    var speculator = DflashSpeculator.open(DRAFT_PATH, target)
    var layers = speculator.model.cfg.target_layers.copy()
    return SpecSession[DflashSpeculator](
        target^,
        speculator^,
        layers,
        depth,
        burst_min,
        burst_max,
        2,
        8,
        temperature,
        Float32(1.0),
        seed,
    )


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True



from attention.attention import attention_split_cpu
from model.gpu_layer_batch import attention_batch_causal_cpu
from spec.gpu_verify import verify_block_wraps


def test_route_table() raises:
    # Global layers never wrap, whatever the window slot
    # carries.
    assert_true(not verify_block_wraps(False, 0, 8, 0))
    assert_true(not verify_block_wraps(False, 5000, 8, 2048))
    # Pre-wrap and the exact edge stay on the batch route:
    # start + batch == window evicts nothing.
    assert_true(not verify_block_wraps(True, 0, 8, 8))
    assert_true(not verify_block_wraps(True, 5, 3, 8))
    assert_true(not verify_block_wraps(True, 7, 1, 8))
    assert_true(not verify_block_wraps(True, 2040, 8, 2048))
    # The first wrapping block, and everything past it,
    # takes the rows route.
    assert_true(verify_block_wraps(True, 0, 9, 8))
    assert_true(verify_block_wraps(True, 5, 4, 8))
    assert_true(verify_block_wraps(True, 8, 1, 8))
    assert_true(verify_block_wraps(True, 2041, 8, 2048))
    # Window A leg 3B's own shape: positions 2048..2055
    # on a 2048 window.
    assert_true(verify_block_wraps(True, 2048, 8, 2048))
    # Two wraps in: the owed 4,300-token leg's territory.
    assert_true(verify_block_wraps(True, 4296, 8, 2048))


def _uni_kv(
    positions: List[Int],
) -> Tuple[List[Float32], List[Float32]]:
    """K/V stores for the diagnosis pin: K rows all zero
    (uniform attention), V row for position p carries
    p + 1 in element 0, so a row's output element 0 is
    the plain average of (position + 1) over its
    attended set. KV width 4 (1 head x 4)."""
    var keys = List[Float32]()
    var values = List[Float32]()
    for idx in range(len(positions)):
        for j in range(4):
            keys.append(Float32(0.0))
            if j == 0:
                values.append(Float32(positions[idx] + 1))
            else:
                values.append(Float32(0.0))
    return (keys^, values^)


def _ones_q(rows: Int) -> List[Float32]:
    var q = List[Float32]()
    for _ in range(rows * 8):
        q.append(Float32(1.0))
    return q^


def _step_row(position: Int, window: Int) raises -> List[Float32]:
    """The step loop's attention row for one position:
    the split twin over exactly [max(0, p + 1 - W), p]."""
    var lo = position + 1 - window
    if lo < 0:
        lo = 0
    var positions = List[Int]()
    for x in range(lo, position + 1):
        positions.append(x)
    var kv = _uni_kv(positions)
    return attention_split_cpu(
        _ones_q(1), kv[0], kv[1], len(positions), 2, 1, 4, 2, 8
    )


def _batch_rows(
    store_positions: List[Int], first_stored: Int, batch: Int
) raises -> List[Float32]:
    """The batch attention twin over a given store with
    the given first element's count."""
    var kv = _uni_kv(store_positions)
    return attention_batch_causal_cpu(
        _ones_q(batch), kv[0], kv[1], first_stored, 2, 1, 4, 2, 8
    )


def _row_max_diff(
    buf: List[Float32], row: Int, want: List[Float32]
) -> Float32:
    var worst = Float32(0.0)
    for j in range(8):
        var d = buf[row * 8 + j] - want[j]
        if d < 0:
            d = -d
        if d > worst:
            worst = d
    return worst


def test_batch_attention_wrap_signature() raises:
    var window = 8
    # Pre-wrap block (positions 6, 7) over the full store
    # 0..7: the batch shape IS the step loop, element for
    # element.
    var store_pre = List[Int]()
    for x in range(8):
        store_pre.append(x)
    var pre = _batch_rows(store_pre, 7, 2)
    assert_true(
        _row_max_diff(pre, 0, _step_row(6, window)) < Float32(1.0e-6),
        "pre-wrap element 0 equals the step row",
    )
    assert_true(
        _row_max_diff(pre, 1, _step_row(7, window)) < Float32(1.0e-6),
        "pre-wrap element 1 equals the step row",
    )
    # Wrapped block (positions 8, 9): the post-append
    # gather holds positions 2..9 (0 and 1 evicted). The
    # batch shape's last element still equals the step
    # row; its first element loses position 1, which the
    # block's own second append overwrote. Under uniform
    # attention: step(8) averages positions 1..8 = 5.5,
    # the batch element averages positions 2..8 = 6.0.
    var gather = List[Int]()
    for x in range(2, 10):
        gather.append(x)
    var post = _batch_rows(gather, 7, 2)
    assert_true(
        _row_max_diff(post, 1, _step_row(9, window)) < Float32(1.0e-6),
        "last element stays exact past the wrap",
    )
    assert_true(
        _row_max_diff(post, 0, _step_row(8, window)) > Float32(0.1),
        "first element diverges past the wrap: the evicted"
        " row is missing from its set",
    )


def _crossing_prompts() -> List[List[Int]]:
    var prompts = List[List[Int]]()
    var p6 = List[Int]()
    for v in [3, 1, 4, 1, 5, 9]:
        p6.append(v)
    prompts.append(p6^)
    var p9 = List[Int]()
    for v in [2, 7, 1, 8, 2, 8, 1, 4, 6]:
        p9.append(v)
    prompts.append(p9^)
    var p13 = List[Int]()
    for v in [5, 3, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2]:
        p13.append(v)
    prompts.append(p13^)
    return prompts^


def test_session_crossings_greedy() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var prompts = _crossing_prompts()
    var depths = [1, 2, 3]
    for pi in range(len(prompts)):
        # 32 generated tokens from a 13-token prompt reach
        # position 44: wraps at 8, 16, 24, 32, 40 on both
        # sliding layers, crossed by begin() chunks, by
        # verify blocks straddling each boundary, and by
        # hundreds of checkpoint / rewind cycles.
        var want = plain_greedy(prompts[pi], 32)
        for di in range(len(depths)):
            var session = spec_session(depths[di], 1, 3)
            session.begin(prompts[pi])
            var stops = List[Int]()
            var got_stream = session.generate(32, stops)
            assert_true(
                _same(got_stream, want),
                "crossing stream != plain stream at depth "
                + String(depths[di])
                + " prompt "
                + String(pi),
            )
            assert_true(
                session.stats.proposed > 0, "the draft really proposed"
            )
            assert_equal(
                session.target.cache_position(),
                len(prompts[pi]) + 32 - 1,
            )
            assert_equal(
                session.source.committed_len(),
                len(prompts[pi]) + 32 - 1,
            )
        var session4 = spec_session(4, 2, 6)
        session4.begin(prompts[pi])
        var stops4 = List[Int]()
        var got4 = session4.generate(32, stops4)
        assert_true(
            _same(got4, want),
            "crossing stream != plain stream at depth 4 prompt "
            + String(pi),
        )
        assert_equal(
            session4.target.cache_position(), len(prompts[pi]) + 32 - 1
        )
        assert_equal(
            session4.source.committed_len(), len(prompts[pi]) + 32 - 1
        )


def test_session_crossings_sampled() raises:
    build_target(TARGET_PATH)
    build_draft(DRAFT_PATH)
    var prompts = _crossing_prompts()
    var prompt = prompts[1].copy()
    var stops = List[Int]()
    var a = spec_session(2, 1, 3, Float32(0.7), UInt64(42))
    a.begin(prompt)
    var sa = a.generate(32, stops)
    var b = spec_session(2, 1, 3, Float32(0.7), UInt64(42))
    b.begin(prompt)
    var sb = b.generate(32, stops)
    assert_true(_same(sa, sb), "same seed, same sampled crossing stream")
    assert_equal(len(sa), 32)
    assert_equal(a.target.cache_position(), len(prompt) + 32 - 1)
    assert_equal(a.source.committed_len(), len(prompt) + 32 - 1)
    var c = spec_session(4, 2, 6, Float32(0.7), UInt64(7))
    c.begin(prompt)
    var sc = c.generate(32, stops)
    var d = spec_session(4, 2, 6, Float32(0.7), UInt64(7))
    d.begin(prompt)
    var sd = d.generate(32, stops)
    assert_true(_same(sc, sd), "depth 4 sampled crossing is deterministic")
    assert_equal(c.target.cache_position(), len(prompt) + 32 - 1)
    assert_equal(c.source.committed_len(), len(prompt) + 32 - 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
