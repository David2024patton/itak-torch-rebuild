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
# decode shape), allocating its buffers per call (a
# per-request proof surface, not the token loop's inner
# allocation-free path; pooling is future work and is
# named as such in the bench note).
#
# Greedy: a greedy config delegates as top_k 1, which
# upstream defines as the row's first argmax whatever
# the temperature, so the delegated greedy pick is the
# golden rule's pick (proven on the card against
# greedy_argmax in tests/test_sampler_upstream_gpu.mojo).
#
# Named refusals: sampler_empty_logits (shared with the
# host sampler), sampler_upstream_minp_unsupported (the
# masked-probs entry has no min-p parameter),
# sampler_upstream_greedy_distribution (a greedy config
# has no upstream masked distribution),
# sampler_upstream_token_out_of_range (the returned id
# outside the logits width). rng_offset is UInt64 and
# is passed to upstream unchecked; there is no
# bad-offset refusal.

from max.gpu.host import DeviceContext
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
