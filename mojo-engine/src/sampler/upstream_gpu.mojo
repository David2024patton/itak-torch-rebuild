# upstream_gpu.mojo - the adoption lane's delegation to
# the upstream MAX sampler (Apache 2.0 with LLVM
# exceptions, imported as the compiled nn package from
# the pinned MAX 26.7 install; no upstream source text
# lives in this repo, only this calling-convention glue).
#
# Upstream entry points used (nn.sampling, dispatching
# to nn.sampling.topk_fi):
#   - topk_topp_masked_probs: one logits row in, the
#     masked renormalized distribution out (temperature,
#     top-k, top-p fused on device). This entry has no
#     min-p parameter upstream; min-p rows refuse here by
#     name rather than silently dropping the filter.
#   - topk_topp_sampling_from_prob[from_logits=True]:
#     one logits row in, one sampled token out, with
#     per-row temperature and min-p tensors fused.
#
# Both are GPU host launchers: they take a DeviceContext
# and device buffers. The engine's host sampler
# (sampler.mojo) stays the CPU path and the interface
# every existing caller uses; this module is the device
# delegation beside it, one row at a time (the engine's
# decode shape). The two standing entries allocate their
# buffers per call (the per-request proof surface). The
# pooled route (cycle-2 fix G321, behind
# MOJO_ENGINE_SAMPLE_UPSTREAM_POOL) runs the same
# upstream calls over an UpstreamSamplerContext the
# caller builds once at the run's logits width; the
# per-call entries' behavior is unchanged, and the
# pooled entries confine their synchronize to the
# single readback, exactly as the per-call ones do.
#
# Greedy: a greedy config delegates as top_k 1, which
# upstream defines as the row's first argmax whatever
# the temperature, so the delegated greedy pick is the
# golden rule's pick (proven on the card against
# greedy_argmax in tests/server_proof_sampler_upstream.mojo,
# Leg 2: UPSTREAM_GREEDY_IDENTICAL, fixed rows, tied rows,
# and the vocab-width row).
#
# Named refusals: sampler_empty_logits (shared with the
# host sampler), sampler_upstream_minp_unsupported (the
# masked-probs entry has no min-p parameter),
# sampler_upstream_greedy_distribution (a greedy config
# has no upstream masked distribution),
# sampler_upstream_token_out_of_range (the returned id
# outside the logits width),
# sampler_upstream_pool_width (a pooled entry handed a
# row whose width is not the context's built width).
# rng_offset is UInt64 and
# is passed to upstream unchecked; there is no
# bad-offset refusal.

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from layout import TileTensor, row_major

from nn.sampling import (
    topk_topp_masked_probs,
    topk_topp_sampling_from_prob,
)

from diag import log_debug
from sampler.sampler import SamplerConfig


def upstream_masked_probs(
    ctx: DeviceContext, logits: List[Float32], cfg: SamplerConfig
) raises -> List[Float32]:
    """The upstream masked distribution for one logits
    row: temperature, top-k, and top-p applied on device
    by nn.sampling.topk_fi.topk_topp_masked_probs.

    This entry requires a positive temperature (upstream
    clamps 0); a greedy config refuses by name so no
    silent clamp stands in for the golden rule. Greedy
    delegation lives in upstream_sample_token (top_k 1)."""
    if len(logits) == 0:
        raise Error(
            "sampler_empty_logits: a distribution needs at least one logit"
        )
    if cfg.min_p > Float32(0.0):
        raise Error(
            "sampler_upstream_minp_unsupported: the upstream"
            " masked-probs entry has no min-p parameter; use"
            " upstream_sample_token (which takes min-p) or the"
            " host distribution for min-p rows"
        )
    if cfg.is_greedy():
        raise Error(
            "sampler_upstream_greedy_distribution: greedy configs"
            " have no upstream masked distribution (temperature"
            " 0 is clamped upstream); use upstream_sample_token"
            " or the host distribution"
        )
    var d = len(logits)
    var logits_host = ctx.enqueue_create_host_buffer[DType.float32](d)
    for i in range(d):
        logits_host[i] = logits[i]
    var logits_dev = ctx.enqueue_create_buffer[DType.float32](d)
    ctx.enqueue_copy(logits_dev, logits_host)
    var probs_dev = ctx.enqueue_create_buffer[DType.float32](d)
    var temp_host = ctx.enqueue_create_host_buffer[DType.float32](1)
    temp_host[0] = cfg.temperature
    var temp_dev = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(temp_dev, temp_host)
    var k_val = cfg.top_k if cfg.top_k > 0 else d
    topk_topp_masked_probs(
        ctx,
        TileTensor(logits_dev, row_major(1, d)),
        TileTensor(probs_dev, row_major(1, d)).as_unsafe_any_origin(),
        k_val,
        cfg.top_p,
        temperature=TileTensor(temp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
    )
    var probs_host = ctx.enqueue_create_host_buffer[DType.float32](d)
    ctx.enqueue_copy(probs_host, probs_dev)
    ctx.synchronize()
    var out = List[Float32](capacity=d)
    for i in range(d):
        out.append(probs_host[i])
    _ = log_debug(
        "sampler.upstream",
        "masked_probs delegated to nn.sampling width "
        + String(d)
        + " temperature "
        + String(cfg.temperature)
        + " top_k "
        + String(k_val)
        + " top_p "
        + String(cfg.top_p),
    )
    _ = logits_dev^
    _ = probs_dev^
    _ = temp_dev^
    return out^


def upstream_sample_token(
    ctx: DeviceContext,
    logits: List[Float32],
    cfg: SamplerConfig,
    rng_offset: UInt64,
) raises -> Int:
    """One token from one logits row, sampled on device
    by nn.sampling.topk_fi.topk_topp_sampling_from_prob
    in its from-logits mode: temperature, top-k, top-p,
    and min-p all fused upstream. The draw stream is
    upstream's own seeded RNG (seed tensor = cfg.seed,
    offset = rng_offset, advanced by the caller per
    pick); it is NOT the host SpecRng stream, and this
    module never claims the two agree. A greedy config
    delegates as top_k 1 (upstream: the first argmax,
    whatever the temperature)."""
    if len(logits) == 0:
        raise Error("sampler_empty_logits: a pick needs at least one logit")
    var d = len(logits)
    var logits_host = ctx.enqueue_create_host_buffer[DType.float32](d)
    for i in range(d):
        logits_host[i] = logits[i]
    var logits_dev = ctx.enqueue_create_buffer[DType.float32](d)
    ctx.enqueue_copy(logits_dev, logits_host)
    var tokens_dev = ctx.enqueue_create_buffer[DType.int64](1)
    var temp_host = ctx.enqueue_create_host_buffer[DType.float32](1)
    temp_host[0] = cfg.temperature if not cfg.is_greedy() else Float32(1.0)
    var temp_dev = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(temp_dev, temp_host)
    var minp_host = ctx.enqueue_create_host_buffer[DType.float32](1)
    minp_host[0] = cfg.min_p
    var minp_dev = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(minp_dev, minp_host)
    var seed_host = ctx.enqueue_create_host_buffer[DType.uint64](1)
    seed_host[0] = cfg.seed
    var seed_dev = ctx.enqueue_create_buffer[DType.uint64](1)
    ctx.enqueue_copy(seed_dev, seed_host)
    var k_val: Int
    if cfg.is_greedy():
        k_val = 1
    elif cfg.top_k > 0:
        k_val = cfg.top_k
    else:
        k_val = d
    topk_topp_sampling_from_prob[from_logits=True](
        ctx,
        TileTensor(logits_dev, row_major(1, d)),
        TileTensor(tokens_dev, row_major(1)),
        k_val,
        cfg.top_p,
        False,
        TileTensor(seed_dev, row_major(1)).as_unsafe_any_origin().as_imm(),
        rng_offset,
        temperature=TileTensor(temp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
        min_p=TileTensor(minp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
    )
    var tokens_host = ctx.enqueue_create_host_buffer[DType.int64](1)
    ctx.enqueue_copy(tokens_host, tokens_dev)
    ctx.synchronize()
    var token = Int(tokens_host[0])
    # Cycle-2 fix G322: the returned id is checked against
    # the logits width before it leaves the module; an
    # out-of-range id would mint a fake token downstream.
    if token < 0 or token >= d:
        raise Error(
            "sampler_upstream_token_out_of_range: upstream returned"
            " token "
            + String(token)
            + " outside the logits width "
            + String(d)
        )
    _ = log_debug(
        "sampler.upstream",
        "sample delegated to nn.sampling token "
        + String(token)
        + " width "
        + String(d)
        + " temperature "
        + String(cfg.temperature)
        + " top_k "
        + String(k_val)
        + " top_p "
        + String(cfg.top_p)
        + " min_p "
        + String(cfg.min_p)
        + " offset "
        + String(rng_offset),
    )
    _ = logits_dev^
    _ = tokens_dev^
    _ = temp_dev^
    _ = minp_dev^
    _ = seed_dev^
    return token


struct UpstreamSamplerContext(Movable):
    """The pooled route's caller-owned buffers (cycle-2
    fix G321): every device/host buffer the two upstream
    entries allocate per call, allocated once at a fixed
    logits width and reused per pick. The caller owns
    the context for the run's life; the pooled entries
    below run the standing entries' exact upstream calls
    over these buffers, so a pooled pick and a per-call
    pick over the same row and config draw the same
    token (the upstream stream depends on the row, the
    config, and the offset, not on buffer identity)."""

    var width: Int
    var logits_host: HostBuffer[DType.float32]
    var logits_dev: DeviceBuffer[DType.float32]
    var probs_dev: DeviceBuffer[DType.float32]
    var probs_host: HostBuffer[DType.float32]
    var tokens_dev: DeviceBuffer[DType.int64]
    var tokens_host: HostBuffer[DType.int64]
    var temp_host: HostBuffer[DType.float32]
    var temp_dev: DeviceBuffer[DType.float32]
    var minp_host: HostBuffer[DType.float32]
    var minp_dev: DeviceBuffer[DType.float32]
    var seed_host: HostBuffer[DType.uint64]
    var seed_dev: DeviceBuffer[DType.uint64]

    @staticmethod
    def build(
        ctx: DeviceContext, width: Int
    ) raises -> UpstreamSamplerContext:
        """Allocate the full buffer set once at `width`
        (the run's logits width). A non-positive width
        refuses sampler_empty_logits, the family's name
        for a row with nothing in it."""
        if width <= 0:
            raise Error(
                "sampler_empty_logits: a pooled sampler context needs"
                " a positive logits width, got "
                + String(width)
            )
        var out = UpstreamSamplerContext(
            width,
            ctx.enqueue_create_host_buffer[DType.float32](width),
            ctx.enqueue_create_buffer[DType.float32](width),
            ctx.enqueue_create_buffer[DType.float32](width),
            ctx.enqueue_create_host_buffer[DType.float32](width),
            ctx.enqueue_create_buffer[DType.int64](1),
            ctx.enqueue_create_host_buffer[DType.int64](1),
            ctx.enqueue_create_host_buffer[DType.float32](1),
            ctx.enqueue_create_buffer[DType.float32](1),
            ctx.enqueue_create_host_buffer[DType.float32](1),
            ctx.enqueue_create_buffer[DType.float32](1),
            ctx.enqueue_create_host_buffer[DType.uint64](1),
            ctx.enqueue_create_buffer[DType.uint64](1),
        )
        _ = log_debug(
            "sampler.upstream",
            "pooled context built width " + String(width),
        )
        return out^

    def __init__(
        out self,
        width: Int,
        var logits_host: HostBuffer[DType.float32],
        var logits_dev: DeviceBuffer[DType.float32],
        var probs_dev: DeviceBuffer[DType.float32],
        var probs_host: HostBuffer[DType.float32],
        var tokens_dev: DeviceBuffer[DType.int64],
        var tokens_host: HostBuffer[DType.int64],
        var temp_host: HostBuffer[DType.float32],
        var temp_dev: DeviceBuffer[DType.float32],
        var minp_host: HostBuffer[DType.float32],
        var minp_dev: DeviceBuffer[DType.float32],
        var seed_host: HostBuffer[DType.uint64],
        var seed_dev: DeviceBuffer[DType.uint64],
    ):
        self.width = width
        self.logits_host = logits_host^
        self.logits_dev = logits_dev^
        self.probs_dev = probs_dev^
        self.probs_host = probs_host^
        self.tokens_dev = tokens_dev^
        self.tokens_host = tokens_host^
        self.temp_host = temp_host^
        self.temp_dev = temp_dev^
        self.minp_host = minp_host^
        self.minp_dev = minp_dev^
        self.seed_host = seed_host^
        self.seed_dev = seed_dev^


def _pool_check_width(cx: UpstreamSamplerContext, d: Int) raises:
    if d != cx.width:
        raise Error(
            "sampler_upstream_pool_width: pooled entry handed a row"
            " of width "
            + String(d)
            + " against a context built at width "
            + String(cx.width)
        )


def upstream_masked_probs_pooled(
    mut cx: UpstreamSamplerContext,
    ctx: DeviceContext,
    logits: List[Float32],
    cfg: SamplerConfig,
) raises -> List[Float32]:
    """upstream_masked_probs over the pooled context:
    same refusals, same upstream call, same readback;
    only the buffer ownership differs."""
    if len(logits) == 0:
        raise Error(
            "sampler_empty_logits: a distribution needs at least one logit"
        )
    if cfg.min_p > Float32(0.0):
        raise Error(
            "sampler_upstream_minp_unsupported: the upstream"
            " masked-probs entry has no min-p parameter; use"
            " upstream_sample_token (which takes min-p) or the"
            " host distribution for min-p rows"
        )
    if cfg.is_greedy():
        raise Error(
            "sampler_upstream_greedy_distribution: greedy configs"
            " have no upstream masked distribution (temperature"
            " 0 is clamped upstream); use upstream_sample_token"
            " or the host distribution"
        )
    var d = len(logits)
    _pool_check_width(cx, d)
    for i in range(d):
        cx.logits_host[i] = logits[i]
    ctx.enqueue_copy(cx.logits_dev, cx.logits_host)
    cx.temp_host[0] = cfg.temperature
    ctx.enqueue_copy(cx.temp_dev, cx.temp_host)
    var k_val = cfg.top_k if cfg.top_k > 0 else d
    topk_topp_masked_probs(
        ctx,
        TileTensor(cx.logits_dev, row_major(1, d)),
        TileTensor(cx.probs_dev, row_major(1, d)).as_unsafe_any_origin(),
        k_val,
        cfg.top_p,
        temperature=TileTensor(cx.temp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
    )
    ctx.enqueue_copy(cx.probs_host, cx.probs_dev)
    ctx.synchronize()
    var out = List[Float32](capacity=d)
    for i in range(d):
        out.append(cx.probs_host[i])
    _ = log_debug(
        "sampler.upstream",
        "masked_probs pooled delegated to nn.sampling width "
        + String(d)
        + " temperature "
        + String(cfg.temperature)
        + " top_k "
        + String(k_val)
        + " top_p "
        + String(cfg.top_p),
    )
    return out^


def upstream_sample_token_pooled(
    mut cx: UpstreamSamplerContext,
    ctx: DeviceContext,
    logits: List[Float32],
    cfg: SamplerConfig,
    rng_offset: UInt64,
) raises -> Int:
    """upstream_sample_token over the pooled context:
    same upstream call and draw stream, same G322 range
    check on the returned id, with the synchronize
    confined to the single token readback."""
    if len(logits) == 0:
        raise Error("sampler_empty_logits: a pick needs at least one logit")
    var d = len(logits)
    _pool_check_width(cx, d)
    for i in range(d):
        cx.logits_host[i] = logits[i]
    ctx.enqueue_copy(cx.logits_dev, cx.logits_host)
    cx.temp_host[0] = cfg.temperature if not cfg.is_greedy() else Float32(1.0)
    ctx.enqueue_copy(cx.temp_dev, cx.temp_host)
    cx.minp_host[0] = cfg.min_p
    ctx.enqueue_copy(cx.minp_dev, cx.minp_host)
    cx.seed_host[0] = cfg.seed
    ctx.enqueue_copy(cx.seed_dev, cx.seed_host)
    var k_val: Int
    if cfg.is_greedy():
        k_val = 1
    elif cfg.top_k > 0:
        k_val = cfg.top_k
    else:
        k_val = d
    topk_topp_sampling_from_prob[from_logits=True](
        ctx,
        TileTensor(cx.logits_dev, row_major(1, d)),
        TileTensor(cx.tokens_dev, row_major(1)),
        k_val,
        cfg.top_p,
        False,
        TileTensor(cx.seed_dev, row_major(1)).as_unsafe_any_origin().as_imm(),
        rng_offset,
        temperature=TileTensor(cx.temp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
        min_p=TileTensor(cx.minp_dev, row_major(1))
        .as_unsafe_any_origin()
        .as_imm(),
    )
    ctx.enqueue_copy(cx.tokens_host, cx.tokens_dev)
    ctx.synchronize()
    var token = Int(cx.tokens_host[0])
    if token < 0 or token >= d:
        raise Error(
            "sampler_upstream_token_out_of_range: upstream returned"
            " token "
            + String(token)
            + " outside the logits width "
            + String(d)
        )
    _ = log_debug(
        "sampler.upstream",
        "sample pooled delegated to nn.sampling token "
        + String(token)
        + " width "
        + String(d)
        + " temperature "
        + String(cfg.temperature)
        + " top_k "
        + String(k_val)
        + " top_p "
        + String(cfg.top_p)
        + " min_p "
        + String(cfg.min_p)
        + " offset "
        + String(rng_offset),
    )
    return token
