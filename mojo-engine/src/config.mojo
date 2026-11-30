# config.mojo - engine configuration.
#
# David's law: operational limits are config with defaults, never
# compiled-in constants scattered through the code. Every setting
# below lives in exactly one place (the DEFAULT_* block), each one
# overridable by an env var at launch, and a bad value is refused
# BY NAME at load time instead of being silently clamped or
# ignored. Nothing else in the engine reads env vars directly.

from std.math import isnan, isinf
from std.os import getenv

# The new engine line starts at 1.1 under the repo's versioning
# scheme (1.<release number>, counting up, never resets).
# 1.2: Wave A landed (GGUF loader, tuned K1, the GEMV shape
# family, the elementwise ops, the tokenizer).
comptime ENGINE_NAME = "mojo-engine"
comptime ENGINE_VERSION = "1.07"

# Defaults. These are configuration defaults, stated once here;
# env vars of the same name override them per launch.
comptime DEFAULT_MODEL_PATH = (
    "/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
)
comptime DEFAULT_CONTEXT_LEN = 131072

# GPU memory budget (Wave C): the RX 7900 XTX carries
# 25,769,803,776 B total; the engine keeps a 1 GiB reserve for
# the rest of the system, so the default budget cap is the
# card total minus the reserve = 24,696,061,952 B. Device
# construction refuses by name (gpu_budget_exceeded, in
# src/gpu/context.mojo) when the computed resident total
# (weights + KV + scratch envelope) exceeds this cap.
comptime GPU_CARD_TOTAL_BYTES = 25769803776
comptime GPU_RESERVE_BYTES = 1073741824
comptime DEFAULT_GPU_BUDGET_BYTES = GPU_CARD_TOTAL_BYTES - GPU_RESERVE_BYTES

# Attention occupancy knobs (Wave D, Lane D2): the GPU
# attention path stages K/V in shared-memory tiles of
# DEFAULT_ATTN_TILE_POSITIONS positions and, once the stored
# sequence grows past one split span, splits the KV sequence
# across workgroups (split-KV) up to DEFAULT_ATTN_MAX_SPLITS
# partials merged by exact logsumexp rescaling. These are the
# operator-tunable defaults; the attention module validates
# the tile against its compiled instantiations by name
# (attention_tiled_bad_tile) and the split chooser's inputs
# by name (attention_split_bad_config). Trial record:
# bench/mojo-engine-wave-d-2026-11-07.md.
comptime DEFAULT_ATTN_TILE_POSITIONS = 32
comptime DEFAULT_ATTN_MAX_SPLITS = 8
# Span 512 (not the 1024 first cut): the recorded card
# trials (bench/mojo-engine-wave-d-2026-11-07.md) show the
# split path still gaining at 8 splits on the 4,096-position
# fixture (tile 32: 512 us at 8 splits vs 896 us at 4), so
# the chooser reaches 8 splits at 4,096 stored; at or below
# 512 stored the launch stays single-split.
comptime DEFAULT_ATTN_SPLIT_SPAN_POSITIONS = 512

# Prefill GEMM knobs (Wave D, Lane D1): a prompt batch at or
# above PREFILL_GEMM_MIN_BATCH rows takes the batched GEMM
# projection path on device (below it the per-row GEMV path is
# kept - at one or two rows the GEMV launches are already the
# cheap shape, and decode always uses GEMV); at or above
# GEMM_TILED_MIN_BATCH rows the register-tiled GEMM structure
# is used instead of the straightforward batched one. Setting
# PREFILL_GEMM_MIN_BATCH above any real prompt length disables
# the GEMM path entirely (the A/B control the Wave D timing
# harness uses). Both are positive whole numbers, refused by
# name like every other value here.
comptime DEFAULT_PREFILL_GEMM_MIN_BATCH = 2
comptime DEFAULT_GEMM_TILED_MIN_BATCH = 8

# =====================================================================
# BEGIN Wave E Lane E3 block: Glimmer op defaults, folded in
# from src/ops/ (Wave A open item). Keep this block together:
# lane E1 also edits this file and the merge is meant to stay
# mechanical.
#
# Before this fold, the ops modules each carried their own
# recorded-Glimmer defaults as GLIMMER_* comptime constants
# (rms_norm.mojo GLIMMER_RMS_EPS, rope.mojo GLIMMER_ROPE_BASE /
# GLIMMER_HEAD_DIM, final_logit.mojo GLIMMER_LOGIT_SCALE /
# GLIMMER_LOGIT_SOFTCAP, embedding.mojo GLIMMER_HIDDEN /
# GLIMMER_VOCAB). The defaults now live ONLY here, as
# EngineConfig fields with MOJO_ENGINE_* env overrides, and
# the ops take these values as parameters as they always did -
# callers that name the recorded model pass the config values.
#
# Precedence, stated plainly so nobody misreads this fold as
# a behavior change: for a LOADED model, the values in effect
# are the ones GlimmerModel reads from the GGUF file itself
# (ModelConfig in src/model/model.mojo: rms_eps, rope_base,
# logit_scale, logit_softcap, hidden, head_dim, vocab), and
# those are unchanged by this fold and do NOT read these
# fields. These EngineConfig fields are the recorded defaults
# for callers/tests that name the Glimmer model without a
# file in hand - exactly what the GLIMMER_* constants served.
# The numeric values are byte-for-byte the old constants.
# =====================================================================
comptime DEFAULT_RMS_EPS = Float32(1.0e-5)
comptime DEFAULT_ROPE_BASE = Float32(500000.0)
comptime DEFAULT_LOGIT_SCALE = Float32(0.1961161345243454)
comptime DEFAULT_LOGIT_SOFTCAP = Float32(20.0)
comptime DEFAULT_HEAD_DIM = 128
comptime DEFAULT_HIDDEN = 6656
comptime DEFAULT_VOCAB = 202048
# ===== END Wave E Lane E3 block (defaults) =====

# Wave F1-B experiment flags (2026-11-29): the wave32-striped
# GEMV variants and the QKV / Gate-Up fused projection
# launches. Experiments behind flags, off by default (the
# repo rule): each earns a default only with card proof filed
# in this repo. The env spellings are exactly "0" and "1";
# anything else is refused by name (see parse_flag below).
comptime DEFAULT_GEMV_WAVE32 = False
comptime DEFAULT_FUSE_QKV = False
comptime DEFAULT_FUSE_GATE_UP = False

# Tuning wave flag (2026-11-29, C1), appended after the
# F1-B flags under the same law (own env var, shared
# strict parser, off by default, earns a default only
# with card proof): FUSE_QKV_MIXED_V lets the fused QKV
# launch serve a checkpoint whose V tensors are not
# uniformly Q6_K, by dispatching the V segment per tensor
# type (Q6_K via the tuned pattern, Q4_K via the Q4_K
# block-dot route the Q/K segments already use).
comptime DEFAULT_FUSE_QKV_MIXED_V = False

# Tuning wave flag (2026-11-29, C2), appended after the
# C1 flag under the same law: GEMV_VDR routes the decode
# GEMVs (Q4_K, Q5_K, Q6_K) through the wider-load VDR
# kernel variants (block 0007's recipe: more elements per
# thread plus the grid-stall pad).
comptime DEFAULT_GEMV_VDR = False
# Wave F2 experiment flag (2026-11-29): the WMMA prefill
# GEMM path (src/kernels/gemm_wmma.mojo). Appended AFTER
# the F1-B flags, same law: off by default, the strict
# "0"/"1" spellings only, and a default is earned only
# with card proof filed in this repo. With the flag off,
# prefill is launch-for-launch the pre-F2 tree.
comptime DEFAULT_PREFILL_WMMA = False
# Wave PL-SPEC knobs (2026-11-29): speculative decoding,
# DFlash first. Everything off / inert by default: the flag
# earns a default only with card proof filed in this repo
# (the F1-B rule). The burst rule for adaptive draft length
# (harvested design note (b) in the F1-B wave note, from the
# Astral study): +1 draft token after a fully accepted round,
# -1 after an early reject, clamped to
# [DEFAULT_SPEC_BURST_MIN, DEFAULT_SPEC_BURST_MAX] = [2, 6];
# DEFAULT_SPEC_DEPTH is where the length starts. The verify
# block runs T tokens per weight read through the dedicated
# small-T verify GEMV class (harvested note (a)); its legal
# T range is [DEFAULT_SPEC_VERIFY_MIN_T,
# DEFAULT_SPEC_VERIFY_MAX_T] = [2, 8], a config range, not a
# compiled-in constant. spec_draft_path names the draft GGUF;
# empty means no draft file configured, and requesting the
# flag with no path refuses BY NAME at session build
# (spec_draft_not_loaded), never a silent plain fallback.
comptime DEFAULT_SPEC_DFLASH = False
comptime DEFAULT_SPEC_DRAFT_PATH = ""
comptime DEFAULT_SPEC_DEPTH = 4
comptime DEFAULT_SPEC_BURST_MIN = 2
comptime DEFAULT_SPEC_BURST_MAX = 6
comptime DEFAULT_SPEC_VERIFY_MIN_T = 2
comptime DEFAULT_SPEC_VERIFY_MAX_T = 8
# Wave L1 knobs (2026-11-29): the history lookup draft
# source, the second DraftSource behind the PL-SPEC seam.
# MOJO_ENGINE_SPEC_LOOKUP selects it (mutually exclusive
# with SPEC_DFLASH: load() refuses both by name). The five
# numeric knobs are the proven Rust NgramConfig defaults
# (crates/itak-spec): the longest suffix tried first, the
# shortest suffix allowed to propose, the most tokens one
# proposal can carry, how far back an occurrence's start
# may sit (65536; 0 = the whole history), and how much
# committed history is retained (1048576; 0 = everything).
# All inert by default under the same earning-a-default
# rule as every experiment flag above.
comptime DEFAULT_SPEC_LOOKUP = False
comptime DEFAULT_SPEC_LOOKUP_MAX_MATCH = 8
comptime DEFAULT_SPEC_LOOKUP_MIN_MATCH = 2
comptime DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS = 16
comptime DEFAULT_SPEC_LOOKUP_WINDOW = 65536
comptime DEFAULT_SPEC_LOOKUP_HISTORY = 1048576

# Wave H2 knobs (2026-11-29): the priced load plan
# (src/gpu/load_plan.mojo). LOAD_PLAN is the experiment
# flag, off by default under the repo rule: with it off,
# loads are exactly what they were before the plan existed;
# with it on, every GPU load is priced before allocation
# and a load that only fits by yielding builds at the
# yielded figures. PREFIX_POOL_BYTES is the reservation
# charged for the prefix cache pool (lane H5's pool; 0 =
# no reservation, the honest figure until that cache
# exists). The two MIN_ knobs are the yield floors: the
# context yield never shrinks below
# LOAD_PLAN_MIN_CONTEXT_LEN and the draft cache yield
# never below LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS; both
# are config because how small a serving is still useful
# is an operator fact, not a compiled constant.
comptime DEFAULT_LOAD_PLAN = False
comptime DEFAULT_PREFIX_POOL_BYTES = 0
comptime DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN = 4096
comptime DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS = 1024
# Wave H5 knobs (2026-11-29): prefix caching with per-request
# isolation (src/kv/prefix.mojo). Everything off / inert by
# default under the same earning-a-default rule as the F1-B
# and PL-SPEC flags: MOJO_ENGINE_PREFIX_CACHE enables the
# prefix pool; with it off, no pool is built and generation
# is byte-identical to the pre-H5 tree. PREFIX_BLOCK_TOKENS
# is the pool's block size in tokens (the block is the unit
# of content hashing, sharing, and eviction; 16 matches the
# block size the field converged on, vLLM and RAD alike).
# PREFIX_MAX_BLOCKS caps the pool in blocks; past the cap
# the pool evicts least-recently-used unpinned blocks, and a
# store that finds nothing evictable refuses BY NAME
# (prefix_pool_full) instead of growing without bound.
# PREFIX_TOOL_CACHE_MAX caps the verbatim tool_call_id cache
# (src/kv/tool_calls.mojo) in entries; past the cap the
# oldest entry is evicted FIFO (RAD's 512-entry shape).
comptime DEFAULT_PREFIX_CACHE = False
comptime DEFAULT_PREFIX_BLOCK_TOKENS = 16
comptime DEFAULT_PREFIX_MAX_BLOCKS = 4096
comptime DEFAULT_PREFIX_TOOL_CACHE_MAX = 512

# Wave W1 experiment flag (2026-11-29): the wide-tile
# variant of the Wave F2 WMMA prefill path
# (src/kernels/gemm_wmma_wide.mojo: one workgroup of four
# wavefronts owns a 32x32 output tile over one staged
# activation block, instead of F2's one wavefront per
# 16x16 tile). Appended after the PL-SPEC knobs, same law
# as every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is earned
# only with card proof filed in this repo. The flag is a
# VARIANT selector, not a path of its own: it requires
# MOJO_ENGINE_PREFILL_WMMA, and load() refuses the
# combination without it by name. With either flag off,
# prefill is launch-for-launch the pre-W1 tree.
comptime DEFAULT_PREFILL_WMMA_WIDE = False

# Wave S1 sampler knobs (2026-11-29): the full sampler
# family (src/sampler/, node PL-SAMPLER). The defaults are
# the greedy point (temperature 0, top_k 0 = filter off,
# top_p 1.0 = no truncation, seed 0), so a launch that sets
# none of these generates exactly the pre-S1 greedy stream.
# Temperature is a plain float knob, not a flag: 0 is
# greedy, any positive value samples. Bad values refuse by
# name at load (the parse_sample_* parsers below), and the
# sampler module refuses the same values again at
# construction (sampler_bad_*), so no path clamps silently.
comptime DEFAULT_SAMPLE_TEMPERATURE = Float32(0.0)
comptime DEFAULT_SAMPLE_TOP_K = 0
comptime DEFAULT_SAMPLE_TOP_P = Float32(1.0)
comptime DEFAULT_SAMPLE_SEED = UInt64(0)
# Wave H3 knobs (2026-11-29): tuned dispatch.
# dispatch_table_spec is the operator table as text
# (src/dispatch/table.mojo format); empty means the
# seeded table built from filed measurements.
# dispatch_arch is an operator fact like
# serve_backend_target: the arch string dispatch keys are
# resolved against, recorded, never probed.
#
# PROMOTED to default ON by the dispatch-default wave
# (2026-11-30), on David's approval ("Turn on the proven
# speed set through the dispatch table", 2026-11-30).
# The promotion evidence is filed: every seeded row is
# card-proven on the RX 7900 XTX (the H3 wave note), and
# card window 5(e) (bench/mojo-engine-card-windows-
# 2026-11-30.md) measured dispatch resolution equal to
# the manual flags within 0.24 percent noise with zero
# misses and zero losers on the exercised keys. This is
# the one deliberate exception to the off-by-default law
# in this file, and it covers exactly this enabling
# default and the seeded proven rows, nothing else.
# Reversal is one setting: MOJO_ENGINE_TUNED_DISPATCH=0
# restores the pre-promotion behavior exactly (the off
# path returns the config flags untouched and runs zero
# resolutions; proven by test).
comptime DEFAULT_TUNED_DISPATCH = True
comptime DEFAULT_DISPATCH_TABLE = ""
comptime DEFAULT_DISPATCH_ARCH = "gfx1100"

# Prefill routing knob (Wave E, Lane E1): a prompt at or
# above PREFILL_BATCH_MIN_TOKENS tokens takes the batched
# prefill route (GEMM projections + resident batch layer
# step + batched tiled attention); below it, prefill runs
# the per-row resident step loop. The route is taken only
# when BOTH this knob and PREFILL_GEMM_MIN_BATCH admit the
# prompt, so the Wave D A/B control (raising the GEMM
# minimum above any prompt length) still forces the
# per-row arm on its own. The default is the measured
# batch-vs-per-row crossover on the real model
# (2026-11-08, RX 7900 XTX, interleaved fresh-model
# arms): at 6 tokens the batch arm loses (286 ms vs the
# per-row arm's 218 ms); at 16 tokens it wins (364 ms vs
# 557 ms) and it stays ahead at every larger measured
# length (32/64/128/256/512/1022). So prompts below 16
# tokens prefill per-row and prompts at or above 16 take
# the batch route. The trial record is
# bench/mojo-engine-wave-e1-batch-2026-11-08.md.
comptime DEFAULT_PREFILL_BATCH_MIN_TOKENS = 16

# Serving seam knobs (DESIGN.md step 7, decided 2026-11-08:
# the endpoint is Mojo-only, an HTTP server inside the engine
# process; see src/serve/). The default port is deliberately
# NOT 8080: production Glimmer stays down and port 8080 stays
# clear. The host default is loopback only; serving beyond the
# host is an operator's explicit env choice. Body and token
# limits are config for the same reason every other limit is:
# a request past them refuses BY NAME (serve_body_too_large /
# serve_max_tokens_exceeded), never silently truncates.
comptime DEFAULT_SERVE_HOST = "127.0.0.1"
comptime DEFAULT_SERVE_PORT = 18767
comptime DEFAULT_SERVE_MAX_BODY_BYTES = 65536
comptime DEFAULT_SERVE_DEFAULT_MAX_TOKENS = 64
comptime DEFAULT_SERVE_MAX_TOKENS = 512
comptime DEFAULT_SERVE_DEBUG_RING_LINES = 200
comptime DEFAULT_SERVE_MAX_CONTEXT_BYTES = 32768
# History / fact-sheet / fingerprint knobs (amendments,
# David 2026-11-08): history persists as JSON lines under
# serve_history_dir (relative paths are under the process
# working directory, which is mojo-engine/ in the bench
# harness); the fact sheet registry dir is scanned for
# *.gguf files whose fact sheets /models serves (the served
# model is always listed first, read from its own file).
# backend_target is a config STRING on purpose: the chip +
# runtime the measurements were taken on is an operator fact
# (gfx1100 / MAX 26.7 on David's card, an sm_XX / MAX string
# on Chris's), recorded onto every run record, never guessed
# or probed. attach_warn_tokens is the dashboard's client-side
# archive budget pre-check threshold (Piece 3 guardrail): the
# page enforces it, the value is published so the page and the
# operator agree on one number.
comptime DEFAULT_SERVE_HISTORY_DIR = "serve_history"
comptime DEFAULT_SERVE_MODELS_DIR = "/mnt/models"
comptime DEFAULT_SERVE_BACKEND_TARGET = "gfx1100 / MAX 26.7"
comptime DEFAULT_SERVE_ATTACH_WARN_TOKENS = 4096
# Card peak memory bandwidth (GB/s) for the run record's
# bandwidth_pct_of_peak. An operator fact about the card
# (RX 7900 XTX: 960 GB/s), from config, never hardcoded in
# the record math (deep-telemetry addendum, 2026-11-08).
comptime DEFAULT_GPU_PEAK_BANDWIDTH_GBPS = 960.0


def parse_context_len(raw: String) raises -> Int:
    """Parse and validate a context length value.

    Split out of load() so the refusal names are directly
    testable. Raises mojo_engine_config on anything that is not
    a positive whole number.
    """
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_CONTEXT_LEN is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_CONTEXT_LEN must be positive, got "
            + String(parsed)
        )
    return parsed


def parse_gpu_budget_bytes(raw: String) raises -> Int:
    """Parse and validate a GPU budget byte count.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_BUDGET_BYTES is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_BUDGET_BYTES must be"
            " positive, got "
            + String(parsed)
        )
    return parsed


def _parse_positive(raw: String, env_name: String) raises -> Int:
    """Shared positive-whole-number parse for the attention
    and prefill GEMM knobs; refuses by name like the other
    config values."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed <= 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be positive, got "
            + String(parsed)
        )
    return parsed


def _parse_nonnegative(raw: String, env_name: String) raises -> Int:
    """Shared non-negative-whole-number parse for the knobs
    where 0 is a meaningful value rather than an error (the
    Wave L1 lookup window and history bounds: 0 = unbounded);
    refuses by name like the other config values."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be at least 0, got "
            + String(parsed)
        )
    return parsed


def parse_attn_tile_positions(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_TILE_POSITIONS: positions per shared-
    memory K/V tile in the GPU attention kernels."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_TILE_POSITIONS")


def parse_attn_max_splits(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_MAX_SPLITS: the split-KV cap."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_MAX_SPLITS")


def parse_attn_split_span(raw: String) raises -> Int:
    """MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS: stored positions
    per split-KV partial (splits engage past one span)."""
    return _parse_positive(raw, "MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS")


def parse_prefill_gemm_min_batch(raw: String) raises -> Int:
    """Parse and validate a prefill GEMM minimum batch value.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    return _parse_positive(raw, "MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH")


def parse_prefill_batch_min_tokens(raw: String) raises -> Int:
    """Parse and validate a prefill batch-route minimum
    token count (Wave E): prompts at or above it take the
    batched prefill route."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS")


def prefill_uses_batch(
    prompt_len: Int, gemm_min_batch: Int, batch_min_tokens: Int
) -> Bool:
    """The prefill routing rule (pure, VM-testable): the
    batched route serves a prompt only when its length
    reaches BOTH the GEMM minimum batch (the Wave D A/B
    control) and the batch-route minimum token count (the
    Wave E crossover knob)."""
    return prompt_len >= gemm_min_batch and prompt_len >= batch_min_tokens


def parse_gemm_tiled_min_batch(raw: String) raises -> Int:
    """Parse and validate a tiled-GEMM minimum batch value.

    Split out of load() so the refusal names are directly
    testable, exactly like parse_context_len. Raises
    mojo_engine_config on anything that is not a positive
    whole number.
    """
    return _parse_positive(raw, "MOJO_ENGINE_GEMM_TILED_MIN_BATCH")


def parse_serve_port(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_PORT: TCP port, 1..65535."""
    var v = _parse_positive(raw, "MOJO_ENGINE_SERVE_PORT")
    if v > 65535:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SERVE_PORT must be <= 65535, got "
            + String(v)
        )
    return v


def parse_serve_max_body_bytes(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_MAX_BODY_BYTES: request body cap."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_MAX_BODY_BYTES")


def parse_serve_default_max_tokens(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS: chat completions
    without an explicit max_tokens generate this many."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS")


def parse_serve_max_tokens(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_MAX_TOKENS: hard cap on a chat
    request's max_tokens; past it the request refuses."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_MAX_TOKENS")


def parse_ipv4(host: String) raises -> List[Int]:
    """Parse a dotted-quad IPv4 host into its 4 octets.

    The serve socket binds an IPv4 address; hostnames are
    refused BY NAME as mojo_engine_config instead of being
    resolved by a hidden DNS call. Pure and testable: digits
    accumulate numerically, so no substring surgery is needed.
    """
    var bytes = host.as_bytes()
    var parts = List[Int]()
    var value = 0
    var digits = 0
    for i in range(len(bytes) + 1):
        if i == len(bytes) or bytes[i] == 46:  # '.'
            if digits == 0 or digits > 3 or value > 255:
                raise Error(
                    "mojo_engine_config: MOJO_ENGINE_SERVE_HOST is not"
                    " a dotted-quad IPv4 address: '"
                    + host
                    + "'"
                )
            parts.append(value)
            value = 0
            digits = 0
        else:
            var b = Int(bytes[i])
            if b < 48 or b > 57:
                raise Error(
                    "mojo_engine_config: MOJO_ENGINE_SERVE_HOST is not"
                    " a dotted-quad IPv4 address: '"
                    + host
                    + "'"
                )
            value = value * 10 + (b - 48)
            digits += 1
    if len(parts) != 4:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SERVE_HOST is not"
            " a dotted-quad IPv4 address: '"
            + host
            + "'"
        )
    return parts^


def parse_serve_debug_ring_lines(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_DEBUG_RING_LINES: /debug/log ring size."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_DEBUG_RING_LINES")


def parse_serve_max_context_bytes(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES: cap on attachment
    context text accepted with a chat request."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES")


def parse_serve_attach_warn_tokens(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS: the dashboard's
    client-side token-budget pre-check threshold for archive /
    document context (Piece 3 guardrail, amendments)."""
    return _parse_positive(raw, "MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS")


def parse_gpu_peak_bandwidth_gbps(raw: String) raises -> Float64:
    """MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS: the card's peak
    memory bandwidth in GB/s, the denominator of the run
    record's bandwidth_pct_of_peak (deep-telemetry addendum).
    Digits with at most one dot, strictly positive; anything
    else refuses as mojo_engine_config."""
    var digits = 0
    var dots = 0
    for b in raw.as_bytes():
        if b >= 48 and b <= 57:
            digits += 1
        elif b == 46:
            dots += 1
        else:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS '"
                + raw
                + "' is not a plain positive number"
            )
    if digits == 0 or dots > 1:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS '"
            + raw
            + "' is not a plain positive number"
        )
    var value = Float64(raw)
    if value <= 0.0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS"
            " must be positive"
        )
    return value


def parse_serve_dir(raw: String, env_name: String) raises -> String:
    """A directory path knob (history dir, models dir): any
    non-empty path is accepted as text; existence is checked
    by the consumer at use time with its own named refusal."""
    if raw == "":
        raise Error("mojo_engine_config: " + env_name + " must not be empty")
    return raw


def parse_serve_backend_target(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_BACKEND_TARGET: the chip + runtime
    string stamped onto every run record (an operator fact,
    never probed)."""
    if raw == "":
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SERVE_BACKEND_TARGET"
            " must not be empty"
        )
    return raw


def parse_serve_host(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_HOST: dotted-quad IPv4 only (v1)."""
    _ = parse_ipv4(raw)
    return raw


# =====================================================================
# BEGIN Wave E Lane E3 block: parsers for the Glimmer op
# defaults above. Same discipline as the other values here:
# split out of load() so the refusal names are directly
# testable, every bad value refused as mojo_engine_config
# naming its env var.
# =====================================================================


def _parse_float(raw: String, env_name: String) raises -> Float32:
    """Shared finite-float parse for the op-default knobs.

    Float64(raw) refuses non-numeric text itself; NaN and the
    infinities PARSE in Mojo, so they are refused here by
    name, matching the ops' own bad-value rules (their CPU
    twins refuse non-finite eps/base/scale/cap by name too).
    """
    var parsed: Float64
    try:
        parsed = Float64(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a number: '"
            + raw
            + "'"
        )
    if isnan(parsed) or isinf(parsed):
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be finite, got '"
            + raw
            + "'"
        )
    return Float32(parsed)


def parse_rms_eps(raw: String) raises -> Float32:
    """MOJO_ENGINE_RMS_EPS: RMSNorm epsilon; the op refuses
    eps <= 0 by name, so config does too."""
    var v = _parse_float(raw, "MOJO_ENGINE_RMS_EPS")
    if v <= Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_RMS_EPS must be positive, got "
            + String(v)
        )
    return v


def parse_rope_base(raw: String) raises -> Float32:
    """MOJO_ENGINE_ROPE_BASE: RoPE frequency base; the op
    refuses base <= 1 by name, so config does too."""
    var v = _parse_float(raw, "MOJO_ENGINE_ROPE_BASE")
    if v <= Float32(1.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_ROPE_BASE must be > 1, got "
            + String(v)
        )
    return v


def parse_logit_scale(raw: String) raises -> Float32:
    """MOJO_ENGINE_LOGIT_SCALE: final-logit scale; any finite
    value is legal (the op refuses only non-finite)."""
    return _parse_float(raw, "MOJO_ENGINE_LOGIT_SCALE")


def parse_logit_softcap(raw: String) raises -> Float32:
    """MOJO_ENGINE_LOGIT_SOFTCAP: final-logit softcap; the op
    refuses cap < 0 by name (0 = no cap), so config does too.
    """
    var v = _parse_float(raw, "MOJO_ENGINE_LOGIT_SOFTCAP")
    if v < Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_LOGIT_SOFTCAP must be"
            " >= 0 (0 = no cap), got "
            + String(v)
        )
    return v


def parse_head_dim(raw: String) raises -> Int:
    """MOJO_ENGINE_HEAD_DIM: attention head dimension."""
    return _parse_positive(raw, "MOJO_ENGINE_HEAD_DIM")


def parse_hidden(raw: String) raises -> Int:
    """MOJO_ENGINE_HIDDEN: model hidden width."""
    return _parse_positive(raw, "MOJO_ENGINE_HIDDEN")


def parse_vocab(raw: String) raises -> Int:
    """MOJO_ENGINE_VOCAB: tokenizer vocabulary size."""
    return _parse_positive(raw, "MOJO_ENGINE_VOCAB")


# ===== END Wave E Lane E3 block (parsers) =====


# =====================================================================
# BEGIN Wave F1-B block: parsers for the experiment flags above.
# One shared strict parser: the only legal spellings are "0"
# and "1", so a typo can never silently read as a flag state.
# =====================================================================


def parse_flag(raw: String, env_name: String) raises -> Bool:
    """Shared 0/1 parse for the Wave F1-B experiment flags."""
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise Error(
        "mojo_engine_config: " + env_name + " must be 0 or 1, got '" + raw + "'"
    )


def parse_gemv_wave32(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_WAVE32: run the decode GEMVs through
    the wave32-striped kernel variants (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_WAVE32")


def parse_fuse_qkv(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV: one fused launch for the Q, K, V
    projections of a decode layer (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV")


def parse_fuse_gate_up(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_GATE_UP: one fused launch for the FFN
    gate and up projections of a decode layer (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_GATE_UP")


# ===== END Wave F1-B block (parsers) =====


def parse_fuse_qkv_mixed_v(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV_MIXED_V: the fused QKV launch
    dispatches its V segment per tensor type, so Q4_K V
    tensors are fusable too (Tuning wave C1)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV_MIXED_V")


def parse_gemv_vdr(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_VDR: run the decode GEMVs through
    the wider-load VDR kernel variants (Tuning wave C2)."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_VDR")
# =====================================================================
# BEGIN Wave F2 block: parser for the WMMA prefill flag above.
# Same shared strict parser as the F1-B flags.
# =====================================================================


def parse_prefill_wmma(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_WMMA: run the batched prefill
    projections through the WMMA GEMM kernels (Wave F2)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_WMMA")


# ===== END Wave F2 block (parsers) =====
# =====================================================================
# BEGIN Wave PL-SPEC block: parsers for the speculative knobs
# above. The flag shares the F1-B strict parser (only "0"/"1"
# legal); the numeric knobs share _parse_positive; the path
# shares the serve-dir rule (non-empty when set). Cross-knob
# validation (burst range, depth inside it, verify range)
# lives in load(), where all values are in hand.
# =====================================================================


def parse_spec_dflash(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_DFLASH: run generation through the
    speculative draft/verify loop (DFlash draft)."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_DFLASH")


def parse_spec_draft_path(raw: String) raises -> String:
    """MOJO_ENGINE_SPEC_DRAFT_PATH: the draft GGUF path."""
    return parse_serve_dir(raw, "MOJO_ENGINE_SPEC_DRAFT_PATH")


def parse_spec_depth(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_DEPTH: the starting draft length."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_DEPTH")


def parse_spec_burst_min(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MIN: adaptive draft length floor."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MIN")


def parse_spec_burst_max(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MAX: adaptive draft length cap."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MAX")


def parse_spec_verify_min_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MIN_T: smallest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MIN_T")


def parse_spec_verify_max_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MAX_T: largest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MAX_T")


# ===== END Wave PL-SPEC block (parsers) =====
# =====================================================================
# BEGIN Wave H2 block: parsers for the load-plan knobs above.
# The flag shares the F1-B strict parser; the byte count
# accepts 0 (no reservation is a real value) and refuses
# negatives by name; the floors share _parse_positive.
# =====================================================================


def parse_load_plan(raw: String) raises -> Bool:
    """MOJO_ENGINE_LOAD_PLAN: price every GPU load before
    allocation (Wave H2)."""
    return parse_flag(raw, "MOJO_ENGINE_LOAD_PLAN")


def parse_prefix_pool_bytes(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_POOL_BYTES: the prefix pool
    reservation charged in the load plan."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_PREFIX_POOL_BYTES is not a"
            " whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_PREFIX_POOL_BYTES must not"
            " be negative, got "
            + String(parsed)
        )
    return parsed


def parse_load_plan_min_context_len(raw: String) raises -> Int:
    """MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN: the context
    yield's floor."""
    return _parse_positive(raw, "MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN")


def parse_load_plan_min_draft_cache_positions(raw: String) raises -> Int:
    """MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS: the
    draft cache yield's floor."""
    return _parse_positive(
        raw, "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS"
    )


# ===== END Wave H2 block (parsers) =====
# BEGIN Wave H5 block: parsers for the prefix-cache knobs
# above. The flag shares the F1-B strict parser (only "0"/"1"
# legal); the numeric knobs share _parse_positive.
# =====================================================================


def parse_prefix_cache(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFIX_CACHE: enable the content-hashed
    prefix pool with per-request salt isolation (Wave H5)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFIX_CACHE")


def parse_prefix_block_tokens(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_BLOCK_TOKENS: tokens per prefix
    block (the hashing / sharing / eviction unit)."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_BLOCK_TOKENS")


def parse_prefix_max_blocks(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_MAX_BLOCKS: pool capacity in
    blocks; past it, LRU eviction of unpinned blocks."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_MAX_BLOCKS")


def parse_prefix_tool_cache_max(raw: String) raises -> Int:
    """MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX: verbatim
    tool_call_id cache capacity in entries (FIFO eviction)."""
    return _parse_positive(raw, "MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")


# ===== END Wave H5 block (parsers) =====
# BEGIN Wave L1 block: parsers for the lookup knobs above.
# The flag shares the strict parser; the match and proposal
# knobs share _parse_positive; the window and history
# bounds share _parse_nonnegative (0 = unbounded there).
# Cross-knob validation (min match inside max match, one
# source at a time) lives in load().
# =====================================================================


def parse_spec_lookup(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_LOOKUP: run generation through the
    speculative draft/verify loop with the history lookup
    draft source."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_LOOKUP")


def parse_spec_lookup_max_match(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH: the longest
    suffix the lookup tries first."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")


def parse_spec_lookup_min_match(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH: the shortest
    suffix allowed to propose."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")


def parse_spec_lookup_max_proposals(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS: the most
    tokens one lookup proposal can carry."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS")


def parse_spec_lookup_window(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_WINDOW: how far back an
    occurrence's start may sit, in tokens; 0 searches the
    whole history."""
    return _parse_nonnegative(raw, "MOJO_ENGINE_SPEC_LOOKUP_WINDOW")


def parse_spec_lookup_history(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_LOOKUP_HISTORY: committed history
    retained, in tokens; 0 retains everything."""
    return _parse_nonnegative(raw, "MOJO_ENGINE_SPEC_LOOKUP_HISTORY")


# ===== END Wave L1 block (parsers) =====
# BEGIN Wave W1 block: parser for the wide-tile WMMA flag
# above. Same shared strict parser as the F1-B / F2 flags.
# =====================================================================


def parse_prefill_wmma_wide(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFILL_WMMA_WIDE: run the batched
    prefill projections through the wide-tile WMMA GEMM
    kernels (Wave W1; requires MOJO_ENGINE_PREFILL_WMMA)."""
    return parse_flag(raw, "MOJO_ENGINE_PREFILL_WMMA_WIDE")


# ===== END Wave W1 block (parsers) =====


def _parse_nonnegative_sampler(raw: String, env_name: String) raises -> Int:
    """Shared nonnegative-whole-number parse for the sampler
    knobs (zero is legal there: top_k 0 disables the filter,
    seed 0 is the default the spec RNG remaps)."""
    var parsed: Int
    try:
        parsed = Int(raw)
    except:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " is not a whole number: '"
            + raw
            + "'"
        )
    if parsed < 0:
        raise Error(
            "mojo_engine_config: "
            + env_name
            + " must be >= 0, got "
            + String(parsed)
        )
    return parsed


def parse_sample_temperature(raw: String) raises -> Float32:
    """MOJO_ENGINE_SAMPLE_TEMPERATURE: 0 is greedy, any
    positive value samples; negative refuses (the sampler
    module's sampler_bad_temperature is the same rule one
    layer down)."""
    var v = _parse_float(raw, "MOJO_ENGINE_SAMPLE_TEMPERATURE")
    if v < Float32(0.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SAMPLE_TEMPERATURE must"
            " be >= 0 (0 is greedy), got "
            + String(v)
        )
    return v


def parse_sample_top_k(raw: String) raises -> Int:
    """MOJO_ENGINE_SAMPLE_TOP_K: 0 disables the top-k filter."""
    return _parse_nonnegative_sampler(raw, "MOJO_ENGINE_SAMPLE_TOP_K")


def parse_sample_top_p(raw: String) raises -> Float32:
    """MOJO_ENGINE_SAMPLE_TOP_P: the nucleus mass in (0, 1];
    1.0 disables truncation."""
    var v = _parse_float(raw, "MOJO_ENGINE_SAMPLE_TOP_P")
    if v <= Float32(0.0) or v > Float32(1.0):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SAMPLE_TOP_P must be"
            " in (0, 1], got "
            + String(v)
        )
    return v


def parse_sample_seed(raw: String) raises -> UInt64:
    """MOJO_ENGINE_SAMPLE_SEED: the sampler RNG seed (the
    spec xorshift64* seed; 0 remaps to the golden-ratio
    constant inside SpecRng, as in the spec session)."""
    return UInt64(_parse_nonnegative_sampler(raw, "MOJO_ENGINE_SAMPLE_SEED"))
# BEGIN Wave H3 block: parsers for the tuned-dispatch knobs
# above. The flag shares the strict 0/1 parser; the table
# spec and arch share the non-empty-text rule (their content
# is validated by the dispatch module's own parser at use).
# =====================================================================


def parse_tuned_dispatch(raw: String) raises -> Bool:
    """MOJO_ENGINE_TUNED_DISPATCH: resolve the kernel-variant
    flags through the dispatch table at model construction."""
    return parse_flag(raw, "MOJO_ENGINE_TUNED_DISPATCH")


def parse_dispatch_table(raw: String) raises -> String:
    """MOJO_ENGINE_DISPATCH_TABLE: the operator dispatch
    table as text; empty selects the seeded table, so this
    parser only runs on a set (non-empty) value and passes
    it through for parse_dispatch_table to validate."""
    return parse_serve_dir(raw, "MOJO_ENGINE_DISPATCH_TABLE")


def parse_dispatch_arch(raw: String) raises -> String:
    """MOJO_ENGINE_DISPATCH_ARCH: the arch string dispatch
    keys resolve against (an operator fact, never probed)."""
    return parse_serve_dir(raw, "MOJO_ENGINE_DISPATCH_ARCH")


# ===== END Wave H3 block (parsers) =====


struct EngineConfig(Copyable, Movable):
    """One loaded configuration; build via EngineConfig.load()."""

    var model_path: String
    var context_len: Int
    var gpu_budget_bytes: Int
    var attn_tile_positions: Int
    var attn_max_splits: Int
    var attn_split_span_positions: Int
    var prefill_gemm_min_batch: Int
    var gemm_tiled_min_batch: Int
    # -- BEGIN Wave E Lane E3 fields: Glimmer op defaults --
    var rms_eps: Float32
    var rope_base: Float32
    var logit_scale: Float32
    var logit_softcap: Float32
    var head_dim: Int
    var hidden: Int
    var vocab: Int
    # -- END Wave E Lane E3 fields --
    var prefill_batch_min_tokens: Int
    # -- Serving seam fields (step 7) --
    var serve_host: String
    var serve_port: Int
    var serve_max_body_bytes: Int
    var serve_default_max_tokens: Int
    var serve_max_tokens: Int
    var serve_debug_ring_lines: Int
    var serve_max_context_bytes: Int
    var serve_history_dir: String
    var serve_models_dir: String
    var serve_backend_target: String
    var serve_attach_warn_tokens: Int
    # -- Deep-telemetry addendum field (2026-11-08) --
    var gpu_peak_bandwidth_gbps: Float64
    # -- Hash-chain field (zero-trust gate 3, 2026-11-08):
    # the git head sha of the tree this binary was built
    # from, supplied through config at launch
    # (MOJO_ENGINE_BUILD_SHA) and stamped into every run
    # record's hash chain. Empty when the operator does not
    # supply it; the chain still computes, over the empty
    # provenance, and the record shows it empty.
    var build_sha: String
    # -- Wave F1-B experiment flags (2026-11-29): appended
    # LAST, deliberately, the same positional-safety rule the
    # prefill_batch_min_tokens field records: existing
    # positional constructions keep landing in the same
    # parameters. All three default off; see the defaults
    # block by parse_flag for the earning-a-default rule.
    var gemv_wave32: Bool
    var fuse_qkv: Bool
    var fuse_gate_up: Bool
    # -- Tuning wave C1 flag (2026-11-29): appended after
    # the F1-B flags, same positional-safety rule.
    var fuse_qkv_mixed_v: Bool
    # -- Tuning wave C2 flag (2026-11-29): appended after
    # the C1 flag, same positional-safety rule.
    var gemv_vdr: Bool
    # -- Wave F2 experiment flag (2026-11-29): appended
    # after the F1-B flags, same positional-safety rule.
    var prefill_wmma: Bool
    # -- Wave PL-SPEC knobs (2026-11-29): appended AFTER the
    # F1-B flags, deliberately, the same positional-safety
    # rule. All inert by default; see the defaults block by
    # parse_spec_dflash for the earning-a-default rule.
    var spec_dflash: Bool
    var spec_draft_path: String
    var spec_depth: Int
    var spec_burst_min: Int
    var spec_burst_max: Int
    var spec_verify_min_t: Int
    var spec_verify_max_t: Int
    # -- Wave H2 knobs (2026-11-29): appended LAST, the
    # same positional-safety rule. All inert by default:
    # the plan flag off, no prefix reservation, the yield
    # floors at their recorded defaults.
    var load_plan: Bool
    var prefix_pool_bytes: Int
    var load_plan_min_context_len: Int
    var load_plan_min_draft_cache_positions: Int
    # -- Wave H5 knobs (2026-11-29): appended AFTER the
    # PL-SPEC knobs, deliberately, the same positional-safety
    # rule. All inert by default; see the defaults block by
    # parse_prefix_cache for the earning-a-default rule.
    var prefix_cache: Bool
    var prefix_block_tokens: Int
    var prefix_max_blocks: Int
    var prefix_tool_cache_max: Int
    # -- Wave L1 knobs (2026-11-29): appended AFTER the
    # PL-SPEC knobs, the same positional-safety rule. All
    # inert by default; see the defaults block by
    # parse_spec_lookup for the recorded values.
    var spec_lookup: Bool
    var spec_lookup_max_match: Int
    var spec_lookup_min_match: Int
    var spec_lookup_max_proposals: Int
    var spec_lookup_window: Int
    var spec_lookup_history: Int
    # -- Wave W1 experiment flag (2026-11-29): appended
    # after the PL-SPEC knobs, same positional-safety rule.
    var prefill_wmma_wide: Bool
    # -- Wave S1 sampler knobs (2026-11-29): appended LAST,
    # the same positional-safety rule. Defaults are the
    # greedy point; see the defaults block by
    # DEFAULT_SAMPLE_TEMPERATURE.
    var sample_temperature: Float32
    var sample_top_k: Int
    var sample_top_p: Float32
    var sample_seed: UInt64
    # -- Wave H3 knobs (2026-11-29): appended LAST, the same
    # positional-safety rule. The enabling flag defaults ON
    # since the 2026-11-30 promotion (see the defaults
    # block at DEFAULT_TUNED_DISPATCH); empty table spec =
    # the seeded table.
    var tuned_dispatch: Bool
    var dispatch_table_spec: String
    var dispatch_arch: String
    # -- Dispatch-default wave (2026-11-30): whether the
    # operator set MOJO_ENGINE_PREFILL_WMMA_WIDE at all.
    # The flag's value alone cannot tell an explicit 0
    # from the unset default, and the dispatch precedence
    # rule needs the difference: an explicit 0 is an
    # opt-out of the table's wide rows. Appended LAST,
    # the same positional-safety rule.
    var prefill_wmma_wide_set: Bool

    def __init__(
        out self,
        model_path: String,
        context_len: Int,
        gpu_budget_bytes: Int,
        attn_tile_positions: Int = DEFAULT_ATTN_TILE_POSITIONS,
        attn_max_splits: Int = DEFAULT_ATTN_MAX_SPLITS,
        attn_split_span_positions: Int = DEFAULT_ATTN_SPLIT_SPAN_POSITIONS,
        prefill_gemm_min_batch: Int = DEFAULT_PREFILL_GEMM_MIN_BATCH,
        gemm_tiled_min_batch: Int = DEFAULT_GEMM_TILED_MIN_BATCH,
        # -- BEGIN Wave E Lane E3 init params --
        rms_eps: Float32 = DEFAULT_RMS_EPS,
        rope_base: Float32 = DEFAULT_ROPE_BASE,
        logit_scale: Float32 = DEFAULT_LOGIT_SCALE,
        logit_softcap: Float32 = DEFAULT_LOGIT_SOFTCAP,
        head_dim: Int = DEFAULT_HEAD_DIM,
        hidden: Int = DEFAULT_HIDDEN,
        vocab: Int = DEFAULT_VOCAB,
        # -- END Wave E Lane E3 init params --
        prefill_batch_min_tokens: Int = DEFAULT_PREFILL_BATCH_MIN_TOKENS,
        serve_host: String = DEFAULT_SERVE_HOST,
        serve_port: Int = DEFAULT_SERVE_PORT,
        serve_max_body_bytes: Int = DEFAULT_SERVE_MAX_BODY_BYTES,
        serve_default_max_tokens: Int = DEFAULT_SERVE_DEFAULT_MAX_TOKENS,
        serve_max_tokens: Int = DEFAULT_SERVE_MAX_TOKENS,
        serve_debug_ring_lines: Int = DEFAULT_SERVE_DEBUG_RING_LINES,
        serve_max_context_bytes: Int = DEFAULT_SERVE_MAX_CONTEXT_BYTES,
        serve_history_dir: String = DEFAULT_SERVE_HISTORY_DIR,
        serve_models_dir: String = DEFAULT_SERVE_MODELS_DIR,
        serve_backend_target: String = DEFAULT_SERVE_BACKEND_TARGET,
        serve_attach_warn_tokens: Int = DEFAULT_SERVE_ATTACH_WARN_TOKENS,
        gpu_peak_bandwidth_gbps: Float64 = DEFAULT_GPU_PEAK_BANDWIDTH_GBPS,
        build_sha: String = "",
        gemv_wave32: Bool = DEFAULT_GEMV_WAVE32,
        fuse_qkv: Bool = DEFAULT_FUSE_QKV,
        fuse_gate_up: Bool = DEFAULT_FUSE_GATE_UP,
        fuse_qkv_mixed_v: Bool = DEFAULT_FUSE_QKV_MIXED_V,
        gemv_vdr: Bool = DEFAULT_GEMV_VDR,
        prefill_wmma: Bool = DEFAULT_PREFILL_WMMA,
        spec_dflash: Bool = DEFAULT_SPEC_DFLASH,
        spec_draft_path: String = DEFAULT_SPEC_DRAFT_PATH,
        spec_depth: Int = DEFAULT_SPEC_DEPTH,
        spec_burst_min: Int = DEFAULT_SPEC_BURST_MIN,
        spec_burst_max: Int = DEFAULT_SPEC_BURST_MAX,
        spec_verify_min_t: Int = DEFAULT_SPEC_VERIFY_MIN_T,
        spec_verify_max_t: Int = DEFAULT_SPEC_VERIFY_MAX_T,
        load_plan: Bool = DEFAULT_LOAD_PLAN,
        prefix_pool_bytes: Int = DEFAULT_PREFIX_POOL_BYTES,
        load_plan_min_context_len: Int = DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN,
        load_plan_min_draft_cache_positions: Int = DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS,
        prefix_cache: Bool = DEFAULT_PREFIX_CACHE,
        prefix_block_tokens: Int = DEFAULT_PREFIX_BLOCK_TOKENS,
        prefix_max_blocks: Int = DEFAULT_PREFIX_MAX_BLOCKS,
        prefix_tool_cache_max: Int = DEFAULT_PREFIX_TOOL_CACHE_MAX,
        spec_lookup: Bool = DEFAULT_SPEC_LOOKUP,
        spec_lookup_max_match: Int = DEFAULT_SPEC_LOOKUP_MAX_MATCH,
        spec_lookup_min_match: Int = DEFAULT_SPEC_LOOKUP_MIN_MATCH,
        spec_lookup_max_proposals: Int = DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS,
        spec_lookup_window: Int = DEFAULT_SPEC_LOOKUP_WINDOW,
        spec_lookup_history: Int = DEFAULT_SPEC_LOOKUP_HISTORY,
        prefill_wmma_wide: Bool = DEFAULT_PREFILL_WMMA_WIDE,
        sample_temperature: Float32 = DEFAULT_SAMPLE_TEMPERATURE,
        sample_top_k: Int = DEFAULT_SAMPLE_TOP_K,
        sample_top_p: Float32 = DEFAULT_SAMPLE_TOP_P,
        sample_seed: UInt64 = DEFAULT_SAMPLE_SEED,
        tuned_dispatch: Bool = DEFAULT_TUNED_DISPATCH,
        dispatch_table_spec: String = DEFAULT_DISPATCH_TABLE,
        dispatch_arch: String = DEFAULT_DISPATCH_ARCH,
        prefill_wmma_wide_set: Bool = False,
    ):
        self.model_path = model_path
        self.context_len = context_len
        self.gpu_budget_bytes = gpu_budget_bytes
        self.attn_tile_positions = attn_tile_positions
        self.attn_max_splits = attn_max_splits
        self.attn_split_span_positions = attn_split_span_positions
        self.prefill_gemm_min_batch = prefill_gemm_min_batch
        self.gemm_tiled_min_batch = gemm_tiled_min_batch
        # -- BEGIN Wave E Lane E3 init assignments --
        self.rms_eps = rms_eps
        self.rope_base = rope_base
        self.logit_scale = logit_scale
        self.logit_softcap = logit_softcap
        self.head_dim = head_dim
        self.hidden = hidden
        self.vocab = vocab
        # -- END Wave E Lane E3 init assignments --
        self.prefill_batch_min_tokens = prefill_batch_min_tokens
        self.serve_host = serve_host
        self.serve_port = serve_port
        self.serve_max_body_bytes = serve_max_body_bytes
        self.serve_default_max_tokens = serve_default_max_tokens
        self.serve_max_tokens = serve_max_tokens
        self.serve_debug_ring_lines = serve_debug_ring_lines
        self.serve_max_context_bytes = serve_max_context_bytes
        self.serve_history_dir = serve_history_dir
        self.serve_models_dir = serve_models_dir
        self.serve_backend_target = serve_backend_target
        self.serve_attach_warn_tokens = serve_attach_warn_tokens
        self.gpu_peak_bandwidth_gbps = gpu_peak_bandwidth_gbps
        self.build_sha = build_sha
        self.gemv_wave32 = gemv_wave32
        self.fuse_qkv = fuse_qkv
        self.fuse_gate_up = fuse_gate_up
        self.fuse_qkv_mixed_v = fuse_qkv_mixed_v
        self.gemv_vdr = gemv_vdr
        self.prefill_wmma = prefill_wmma
        self.spec_dflash = spec_dflash
        self.spec_draft_path = spec_draft_path
        self.spec_depth = spec_depth
        self.spec_burst_min = spec_burst_min
        self.spec_burst_max = spec_burst_max
        self.spec_verify_min_t = spec_verify_min_t
        self.spec_verify_max_t = spec_verify_max_t
        self.load_plan = load_plan
        self.prefix_pool_bytes = prefix_pool_bytes
        self.load_plan_min_context_len = load_plan_min_context_len
        self.load_plan_min_draft_cache_positions = (
            load_plan_min_draft_cache_positions
        )
        self.prefix_cache = prefix_cache
        self.prefix_block_tokens = prefix_block_tokens
        self.prefix_max_blocks = prefix_max_blocks
        self.prefix_tool_cache_max = prefix_tool_cache_max
        self.spec_lookup = spec_lookup
        self.spec_lookup_max_match = spec_lookup_max_match
        self.spec_lookup_min_match = spec_lookup_min_match
        self.spec_lookup_max_proposals = spec_lookup_max_proposals
        self.spec_lookup_window = spec_lookup_window
        self.spec_lookup_history = spec_lookup_history
        self.prefill_wmma_wide = prefill_wmma_wide
        self.sample_temperature = sample_temperature
        self.sample_top_k = sample_top_k
        self.sample_top_p = sample_top_p
        self.sample_seed = sample_seed
        self.tuned_dispatch = tuned_dispatch
        self.dispatch_table_spec = dispatch_table_spec
        self.dispatch_arch = dispatch_arch
        self.prefill_wmma_wide_set = prefill_wmma_wide_set

    @staticmethod
    def load() raises -> EngineConfig:
        """Load from the environment over the defaults.

        Raises a named error (mojo_engine_config: ...) on any bad
        value; the caller decides how to present the refusal.
        """
        var model_path = getenv("MOJO_ENGINE_MODEL_PATH")
        if model_path == "":
            model_path = DEFAULT_MODEL_PATH

        var context_len = DEFAULT_CONTEXT_LEN
        var raw_ctx = getenv("MOJO_ENGINE_CONTEXT_LEN")
        if raw_ctx != "":
            context_len = parse_context_len(raw_ctx)

        var gpu_budget_bytes = DEFAULT_GPU_BUDGET_BYTES
        var raw_budget = getenv("MOJO_ENGINE_GPU_BUDGET_BYTES")
        if raw_budget != "":
            gpu_budget_bytes = parse_gpu_budget_bytes(raw_budget)

        var attn_tile = DEFAULT_ATTN_TILE_POSITIONS
        var raw_tile = getenv("MOJO_ENGINE_ATTN_TILE_POSITIONS")
        if raw_tile != "":
            attn_tile = parse_attn_tile_positions(raw_tile)

        var attn_splits = DEFAULT_ATTN_MAX_SPLITS
        var raw_splits = getenv("MOJO_ENGINE_ATTN_MAX_SPLITS")
        if raw_splits != "":
            attn_splits = parse_attn_max_splits(raw_splits)

        var attn_span = DEFAULT_ATTN_SPLIT_SPAN_POSITIONS
        var raw_span = getenv("MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS")
        if raw_span != "":
            attn_span = parse_attn_split_span(raw_span)

        var prefill_gemm_min_batch = DEFAULT_PREFILL_GEMM_MIN_BATCH
        var raw_min = getenv("MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH")
        if raw_min != "":
            prefill_gemm_min_batch = parse_prefill_gemm_min_batch(raw_min)

        var gemm_tiled_min_batch = DEFAULT_GEMM_TILED_MIN_BATCH
        var raw_tiled = getenv("MOJO_ENGINE_GEMM_TILED_MIN_BATCH")
        if raw_tiled != "":
            gemm_tiled_min_batch = parse_gemm_tiled_min_batch(raw_tiled)

        # -- BEGIN Wave E Lane E3 load: Glimmer op defaults --
        var rms_eps = DEFAULT_RMS_EPS
        var raw_eps = getenv("MOJO_ENGINE_RMS_EPS")
        if raw_eps != "":
            rms_eps = parse_rms_eps(raw_eps)

        var rope_base = DEFAULT_ROPE_BASE
        var raw_base = getenv("MOJO_ENGINE_ROPE_BASE")
        if raw_base != "":
            rope_base = parse_rope_base(raw_base)

        var logit_scale = DEFAULT_LOGIT_SCALE
        var raw_scale = getenv("MOJO_ENGINE_LOGIT_SCALE")
        if raw_scale != "":
            logit_scale = parse_logit_scale(raw_scale)

        var logit_softcap = DEFAULT_LOGIT_SOFTCAP
        var raw_cap = getenv("MOJO_ENGINE_LOGIT_SOFTCAP")
        if raw_cap != "":
            logit_softcap = parse_logit_softcap(raw_cap)

        var head_dim = DEFAULT_HEAD_DIM
        var raw_hd = getenv("MOJO_ENGINE_HEAD_DIM")
        if raw_hd != "":
            head_dim = parse_head_dim(raw_hd)

        var hidden = DEFAULT_HIDDEN
        var raw_hidden = getenv("MOJO_ENGINE_HIDDEN")
        if raw_hidden != "":
            hidden = parse_hidden(raw_hidden)

        var vocab = DEFAULT_VOCAB
        var raw_vocab = getenv("MOJO_ENGINE_VOCAB")
        if raw_vocab != "":
            vocab = parse_vocab(raw_vocab)
        # -- END Wave E Lane E3 load --

        var prefill_batch_min_tokens = DEFAULT_PREFILL_BATCH_MIN_TOKENS
        var raw_route = getenv("MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS")
        if raw_route != "":
            prefill_batch_min_tokens = parse_prefill_batch_min_tokens(raw_route)

        var serve_host = DEFAULT_SERVE_HOST
        var raw_host = getenv("MOJO_ENGINE_SERVE_HOST")
        if raw_host != "":
            serve_host = parse_serve_host(raw_host)

        var serve_port = DEFAULT_SERVE_PORT
        var raw_port = getenv("MOJO_ENGINE_SERVE_PORT")
        if raw_port != "":
            serve_port = parse_serve_port(raw_port)

        var serve_max_body = DEFAULT_SERVE_MAX_BODY_BYTES
        var raw_body = getenv("MOJO_ENGINE_SERVE_MAX_BODY_BYTES")
        if raw_body != "":
            serve_max_body = parse_serve_max_body_bytes(raw_body)

        var serve_default_max_tokens = DEFAULT_SERVE_DEFAULT_MAX_TOKENS
        var raw_dmt = getenv("MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS")
        if raw_dmt != "":
            serve_default_max_tokens = parse_serve_default_max_tokens(raw_dmt)

        var serve_max_tokens = DEFAULT_SERVE_MAX_TOKENS
        var raw_mt = getenv("MOJO_ENGINE_SERVE_MAX_TOKENS")
        if raw_mt != "":
            serve_max_tokens = parse_serve_max_tokens(raw_mt)
        var serve_debug_ring_lines = DEFAULT_SERVE_DEBUG_RING_LINES
        var raw_ring = getenv("MOJO_ENGINE_SERVE_DEBUG_RING_LINES")
        if raw_ring != "":
            serve_debug_ring_lines = parse_serve_debug_ring_lines(raw_ring)

        var serve_max_context_bytes = DEFAULT_SERVE_MAX_CONTEXT_BYTES
        var raw_ctx_bytes = getenv("MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES")
        if raw_ctx_bytes != "":
            serve_max_context_bytes = parse_serve_max_context_bytes(
                raw_ctx_bytes
            )

        var serve_history_dir = DEFAULT_SERVE_HISTORY_DIR
        var raw_hist = getenv("MOJO_ENGINE_SERVE_HISTORY_DIR")
        if raw_hist != "":
            serve_history_dir = parse_serve_dir(
                raw_hist, "MOJO_ENGINE_SERVE_HISTORY_DIR"
            )

        var serve_models_dir = DEFAULT_SERVE_MODELS_DIR
        var raw_models = getenv("MOJO_ENGINE_SERVE_MODELS_DIR")
        if raw_models != "":
            serve_models_dir = parse_serve_dir(
                raw_models, "MOJO_ENGINE_SERVE_MODELS_DIR"
            )

        var serve_backend_target = DEFAULT_SERVE_BACKEND_TARGET
        var raw_backend = getenv("MOJO_ENGINE_SERVE_BACKEND_TARGET")
        if raw_backend != "":
            serve_backend_target = parse_serve_backend_target(raw_backend)

        var serve_attach_warn_tokens = DEFAULT_SERVE_ATTACH_WARN_TOKENS
        var raw_warn = getenv("MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS")
        if raw_warn != "":
            serve_attach_warn_tokens = parse_serve_attach_warn_tokens(raw_warn)

        var gpu_peak_bandwidth_gbps = DEFAULT_GPU_PEAK_BANDWIDTH_GBPS
        var raw_peak = getenv("MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS")
        if raw_peak != "":
            gpu_peak_bandwidth_gbps = parse_gpu_peak_bandwidth_gbps(raw_peak)

        # Build provenance for the run-record hash chain: a
        # plain stamp, taken as given ("" when unset).
        var build_sha = getenv("MOJO_ENGINE_BUILD_SHA")

        var gemv_wave32 = DEFAULT_GEMV_WAVE32
        var raw_wave32 = getenv("MOJO_ENGINE_GEMV_WAVE32")
        if raw_wave32 != "":
            gemv_wave32 = parse_gemv_wave32(raw_wave32)

        var fuse_qkv = DEFAULT_FUSE_QKV
        var raw_fuse_qkv = getenv("MOJO_ENGINE_FUSE_QKV")
        if raw_fuse_qkv != "":
            fuse_qkv = parse_fuse_qkv(raw_fuse_qkv)

        var fuse_gate_up = DEFAULT_FUSE_GATE_UP
        var raw_fuse_gate_up = getenv("MOJO_ENGINE_FUSE_GATE_UP")
        if raw_fuse_gate_up != "":
            fuse_gate_up = parse_fuse_gate_up(raw_fuse_gate_up)

        var fuse_qkv_mixed_v = DEFAULT_FUSE_QKV_MIXED_V
        var raw_mixed_v = getenv("MOJO_ENGINE_FUSE_QKV_MIXED_V")
        if raw_mixed_v != "":
            fuse_qkv_mixed_v = parse_fuse_qkv_mixed_v(raw_mixed_v)

        var gemv_vdr = DEFAULT_GEMV_VDR
        var raw_vdr = getenv("MOJO_ENGINE_GEMV_VDR")
        if raw_vdr != "":
            gemv_vdr = parse_gemv_vdr(raw_vdr)
        var prefill_wmma = DEFAULT_PREFILL_WMMA
        var raw_prefill_wmma = getenv("MOJO_ENGINE_PREFILL_WMMA")
        if raw_prefill_wmma != "":
            prefill_wmma = parse_prefill_wmma(raw_prefill_wmma)
        var spec_dflash = DEFAULT_SPEC_DFLASH
        var raw_spec = getenv("MOJO_ENGINE_SPEC_DFLASH")
        if raw_spec != "":
            spec_dflash = parse_spec_dflash(raw_spec)

        var spec_draft_path = DEFAULT_SPEC_DRAFT_PATH
        var raw_draft_path = getenv("MOJO_ENGINE_SPEC_DRAFT_PATH")
        if raw_draft_path != "":
            spec_draft_path = parse_spec_draft_path(raw_draft_path)

        var spec_depth = DEFAULT_SPEC_DEPTH
        var raw_depth = getenv("MOJO_ENGINE_SPEC_DEPTH")
        if raw_depth != "":
            spec_depth = parse_spec_depth(raw_depth)

        var spec_burst_min = DEFAULT_SPEC_BURST_MIN
        var raw_burst_min = getenv("MOJO_ENGINE_SPEC_BURST_MIN")
        if raw_burst_min != "":
            spec_burst_min = parse_spec_burst_min(raw_burst_min)

        var spec_burst_max = DEFAULT_SPEC_BURST_MAX
        var raw_burst_max = getenv("MOJO_ENGINE_SPEC_BURST_MAX")
        if raw_burst_max != "":
            spec_burst_max = parse_spec_burst_max(raw_burst_max)

        var spec_verify_min_t = DEFAULT_SPEC_VERIFY_MIN_T
        var raw_vmin = getenv("MOJO_ENGINE_SPEC_VERIFY_MIN_T")
        if raw_vmin != "":
            spec_verify_min_t = parse_spec_verify_min_t(raw_vmin)

        var spec_verify_max_t = DEFAULT_SPEC_VERIFY_MAX_T
        var raw_vmax = getenv("MOJO_ENGINE_SPEC_VERIFY_MAX_T")
        if raw_vmax != "":
            spec_verify_max_t = parse_spec_verify_max_t(raw_vmax)

        var load_plan_flag = DEFAULT_LOAD_PLAN
        var raw_load_plan = getenv("MOJO_ENGINE_LOAD_PLAN")
        if raw_load_plan != "":
            load_plan_flag = parse_load_plan(raw_load_plan)

        var prefix_pool = DEFAULT_PREFIX_POOL_BYTES
        var raw_prefix = getenv("MOJO_ENGINE_PREFIX_POOL_BYTES")
        if raw_prefix != "":
            prefix_pool = parse_prefix_pool_bytes(raw_prefix)

        var min_ctx_floor = DEFAULT_LOAD_PLAN_MIN_CONTEXT_LEN
        var raw_min_ctx = getenv("MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN")
        if raw_min_ctx != "":
            min_ctx_floor = parse_load_plan_min_context_len(raw_min_ctx)

        var min_draft_floor = DEFAULT_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS
        var raw_min_draft = getenv(
            "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS"
        )
        if raw_min_draft != "":
            min_draft_floor = parse_load_plan_min_draft_cache_positions(
                raw_min_draft
            )

        if min_ctx_floor > context_len:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN"
                " ("
                + String(min_ctx_floor)
                + ") exceeds MOJO_ENGINE_CONTEXT_LEN ("
                + String(context_len)
                + ")"
            )
        var prefix_cache = DEFAULT_PREFIX_CACHE
        var raw_prefix_cache = getenv("MOJO_ENGINE_PREFIX_CACHE")
        if raw_prefix_cache != "":
            prefix_cache = parse_prefix_cache(raw_prefix_cache)

        var prefix_block_tokens = DEFAULT_PREFIX_BLOCK_TOKENS
        var raw_block_tokens = getenv("MOJO_ENGINE_PREFIX_BLOCK_TOKENS")
        if raw_block_tokens != "":
            prefix_block_tokens = parse_prefix_block_tokens(raw_block_tokens)

        var prefix_max_blocks = DEFAULT_PREFIX_MAX_BLOCKS
        var raw_max_blocks = getenv("MOJO_ENGINE_PREFIX_MAX_BLOCKS")
        if raw_max_blocks != "":
            prefix_max_blocks = parse_prefix_max_blocks(raw_max_blocks)

        var prefix_tool_cache_max = DEFAULT_PREFIX_TOOL_CACHE_MAX
        var raw_tool_max = getenv("MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX")
        if raw_tool_max != "":
            prefix_tool_cache_max = parse_prefix_tool_cache_max(raw_tool_max)
        var spec_lookup = DEFAULT_SPEC_LOOKUP
        var raw_lookup = getenv("MOJO_ENGINE_SPEC_LOOKUP")
        if raw_lookup != "":
            spec_lookup = parse_spec_lookup(raw_lookup)

        var spec_lookup_max_match = DEFAULT_SPEC_LOOKUP_MAX_MATCH
        var raw_lk_max = getenv("MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH")
        if raw_lk_max != "":
            spec_lookup_max_match = parse_spec_lookup_max_match(raw_lk_max)

        var spec_lookup_min_match = DEFAULT_SPEC_LOOKUP_MIN_MATCH
        var raw_lk_min = getenv("MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH")
        if raw_lk_min != "":
            spec_lookup_min_match = parse_spec_lookup_min_match(raw_lk_min)

        var spec_lookup_max_proposals = DEFAULT_SPEC_LOOKUP_MAX_PROPOSALS
        var raw_lk_prop = getenv("MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS")
        if raw_lk_prop != "":
            spec_lookup_max_proposals = parse_spec_lookup_max_proposals(
                raw_lk_prop
            )

        var spec_lookup_window = DEFAULT_SPEC_LOOKUP_WINDOW
        var raw_lk_win = getenv("MOJO_ENGINE_SPEC_LOOKUP_WINDOW")
        if raw_lk_win != "":
            spec_lookup_window = parse_spec_lookup_window(raw_lk_win)

        var spec_lookup_history = DEFAULT_SPEC_LOOKUP_HISTORY
        var raw_lk_hist = getenv("MOJO_ENGINE_SPEC_LOOKUP_HISTORY")
        if raw_lk_hist != "":
            spec_lookup_history = parse_spec_lookup_history(raw_lk_hist)
        var prefill_wmma_wide = DEFAULT_PREFILL_WMMA_WIDE
        var prefill_wmma_wide_set = False
        var raw_prefill_wmma_wide = getenv("MOJO_ENGINE_PREFILL_WMMA_WIDE")
        if raw_prefill_wmma_wide != "":
            prefill_wmma_wide_set = True
            prefill_wmma_wide = parse_prefill_wmma_wide(raw_prefill_wmma_wide)
        var sample_temperature = DEFAULT_SAMPLE_TEMPERATURE
        var raw_sample_t = getenv("MOJO_ENGINE_SAMPLE_TEMPERATURE")
        if raw_sample_t != "":
            sample_temperature = parse_sample_temperature(raw_sample_t)

        var sample_top_k = DEFAULT_SAMPLE_TOP_K
        var raw_sample_k = getenv("MOJO_ENGINE_SAMPLE_TOP_K")
        if raw_sample_k != "":
            sample_top_k = parse_sample_top_k(raw_sample_k)

        var sample_top_p = DEFAULT_SAMPLE_TOP_P
        var raw_sample_p = getenv("MOJO_ENGINE_SAMPLE_TOP_P")
        if raw_sample_p != "":
            sample_top_p = parse_sample_top_p(raw_sample_p)

        var sample_seed = DEFAULT_SAMPLE_SEED
        var raw_sample_seed = getenv("MOJO_ENGINE_SAMPLE_SEED")
        if raw_sample_seed != "":
            sample_seed = parse_sample_seed(raw_sample_seed)

        # Cross-knob validation for the speculative knobs:
        # the burst range must be a range, the starting depth
        # must sit inside it, and the verify T range must be
        # a range. Each refusal names the knobs involved.
        if spec_burst_min > spec_burst_max:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_BURST_MIN ("
                + String(spec_burst_min)
                + ") exceeds MOJO_ENGINE_SPEC_BURST_MAX ("
                + String(spec_burst_max)
                + ")"
            )
        if spec_depth < spec_burst_min or spec_depth > spec_burst_max:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_DEPTH ("
                + String(spec_depth)
                + ") is outside the burst range ["
                + String(spec_burst_min)
                + ", "
                + String(spec_burst_max)
                + "]"
            )
        if spec_verify_min_t > spec_verify_max_t:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_VERIFY_MIN_T ("
                + String(spec_verify_min_t)
                + ") exceeds MOJO_ENGINE_SPEC_VERIFY_MAX_T ("
                + String(spec_verify_max_t)
                + ")"
            )
        # Wave L1 cross-knob validation: the lookup's match
        # range must be a range, and the two draft sources
        # are mutually exclusive (the Rust SpecMode is one
        # enum for exactly this reason); both set refuses by
        # name rather than silently picking one.
        if spec_lookup_min_match > spec_lookup_max_match:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH ("
                + String(spec_lookup_min_match)
                + ") exceeds MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH ("
                + String(spec_lookup_max_match)
                + ")"
            )
        if spec_lookup and spec_dflash:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SPEC_LOOKUP and"
                " MOJO_ENGINE_SPEC_DFLASH each select a draft"
                " source; set only one"
            )
        # Wave W1 cross-knob validation: the wide tiles are
        # a variant of the WMMA path, not a path of their
        # own; wide without WMMA refuses by name rather
        # than silently doing nothing.
        if prefill_wmma_wide and not prefill_wmma:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_PREFILL_WMMA_WIDE"
                " requires MOJO_ENGINE_PREFILL_WMMA (the wide tiles"
                " are a variant of the WMMA prefill path)"
            )

        var tuned_dispatch = DEFAULT_TUNED_DISPATCH
        var raw_td = getenv("MOJO_ENGINE_TUNED_DISPATCH")
        if raw_td != "":
            tuned_dispatch = parse_tuned_dispatch(raw_td)

        var dispatch_table_spec = DEFAULT_DISPATCH_TABLE
        var raw_dt = getenv("MOJO_ENGINE_DISPATCH_TABLE")
        if raw_dt != "":
            dispatch_table_spec = parse_dispatch_table(raw_dt)

        var dispatch_arch = DEFAULT_DISPATCH_ARCH
        var raw_da = getenv("MOJO_ENGINE_DISPATCH_ARCH")
        if raw_da != "":
            dispatch_arch = parse_dispatch_arch(raw_da)

        if serve_default_max_tokens > serve_max_tokens:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS"
                " exceeds MOJO_ENGINE_SERVE_MAX_TOKENS"
            )

        return EngineConfig(
            model_path,
            context_len,
            gpu_budget_bytes,
            attn_tile,
            attn_splits,
            attn_span,
            prefill_gemm_min_batch,
            gemm_tiled_min_batch,
            # -- BEGIN Wave E Lane E3 load return values --
            rms_eps,
            rope_base,
            logit_scale,
            logit_softcap,
            head_dim,
            hidden,
            vocab,
            # -- END Wave E Lane E3 load return values --
            prefill_batch_min_tokens,
            serve_host,
            serve_port,
            serve_max_body,
            serve_default_max_tokens,
            serve_max_tokens,
            serve_debug_ring_lines,
            serve_max_context_bytes,
            serve_history_dir,
            serve_models_dir,
            serve_backend_target,
            serve_attach_warn_tokens,
            gpu_peak_bandwidth_gbps,
            build_sha,
            gemv_wave32,
            fuse_qkv,
            fuse_gate_up,
            fuse_qkv_mixed_v,
            gemv_vdr,
            prefill_wmma,
            spec_dflash,
            spec_draft_path,
            spec_depth,
            spec_burst_min,
            spec_burst_max,
            spec_verify_min_t,
            spec_verify_max_t,
            load_plan_flag,
            prefix_pool,
            min_ctx_floor,
            min_draft_floor,
            prefix_cache,
            prefix_block_tokens,
            prefix_max_blocks,
            prefix_tool_cache_max,
            spec_lookup,
            spec_lookup_max_match,
            spec_lookup_min_match,
            spec_lookup_max_proposals,
            spec_lookup_window,
            spec_lookup_history,
            prefill_wmma_wide,
            sample_temperature,
            sample_top_k,
            sample_top_p,
            sample_seed,
            tuned_dispatch,
            dispatch_table_spec,
            dispatch_arch,
            prefill_wmma_wide_set,
        )
