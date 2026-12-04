# config/serve.mojo - the serve module's knobs: the
# serving seam (DESIGN.md step 7: the endpoint is
# Mojo-only, an HTTP server inside the engine process;
# see src/serve/).
#
# Owns: ServeKnobs, its defaults, its parse_* defs
# (parse_ipv4 included), load_serve, and validate_serve
# (the default-vs-max tokens rule). The card peak
# bandwidth knob rides here: it is an operator fact the
# serve layer stamps onto every run record.

from std.math import isnan, isinf

from config.core import (
    EnvView,
    _parse_nonnegative,
    _parse_positive,
    parse_nonempty_text,
)

# The default port is deliberately NOT 8080: production
# Glimmer stays down and port 8080 stays clear. The host
# default is loopback only; serving beyond the host is an
# operator's explicit env choice. Body and token limits
# are config for the same reason every other limit is:
# a request past them refuses BY NAME
# (serve_body_too_large / serve_max_tokens_exceeded),
# never silently truncates.
comptime DEFAULT_SERVE_HOST = "127.0.0.1"
comptime DEFAULT_SERVE_PORT = 18767
comptime DEFAULT_SERVE_MAX_BODY_BYTES = 65536
# Cycle-1 fix L29: the per-connection request read
# deadline. A client that connects and never finishes
# its request used to hold its connection forever; the
# accept loop is serial, so one stalled client starved
# every later one. 0 disables the deadline (the named
# opt-out, reading back the pre-fix behavior).
comptime DEFAULT_SERVE_REQUEST_TIMEOUT_MS = 30000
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
# Cycle-2 fix G251: the request-read mode. reconvert is
# the standing behavior (the accumulated buffer is
# re-converted to a String after every 8 KB chunk - the
# opt-out, kept for A/B timing purity); incremental scans
# for the header end on the raw byte list and converts to
# String exactly once when the request is complete. The
# landed default is reconvert until the timing pair
# (1 MB body, both variants) promotes incremental.
comptime DEFAULT_SERVE_READ_MODE = "reconvert"
# Cycle-2 fix G058: the history cache mode. reread is the
# standing behavior (every history-shaped request re-reads,
# re-parses, and re-hashes the whole runs file - the
# opt-out); resident keeps the parsed records in ServeState
# (seeded by the startup load that already seeds
# last_record_sha), extends the cache on appends, and
# detects an on-disk change by size/mtime at request time,
# falling back to a full reread for that request with a
# diag line naming it. The landed default is reread until
# the timing pair on a 1,000-record history promotes
# resident.
comptime DEFAULT_SERVE_HISTORY_CACHE = "reread"
# Cycle-2 fix G199: the model-registry cache mode. rescan
# is the standing behavior (every /v1/models request
# re-scans the models directory and re-parses every GGUF
# header - the opt-out); cached computes the fact sheets
# once and recomputes only when the models directory's
# size/mtime stamp changes, detected at request
# boundaries. The landed default is rescan until the
# timing pair with the staged models directory promotes
# cached.
comptime DEFAULT_SERVE_REGISTRY_CACHE = "rescan"
# Cycle-2 fix G006: the served model's lifetime.
# fresh_per_request is the standing behavior (every chat
# request builds the model fresh and lets it die with the
# call - the opt-out); resident builds the model ONCE at
# serve startup, beside the one-time Telemetry
# construction, stores it in ServeState, and every request
# borrows it (per-request state stays in the KV/session
# objects the generation itself drives). A second build
# while resident refuses serve_model_already_resident.
# The landed default is fresh_per_request until the card
# serve bench (resident vs fresh, token-identical greedy
# outputs) promotes resident.
comptime DEFAULT_SERVE_MODEL_LIFETIME = "fresh_per_request"
comptime DEFAULT_SERVE_HISTORY_DIR = "serve_history"
comptime DEFAULT_SERVE_MODELS_DIR = "/mnt/models"
comptime DEFAULT_SERVE_BACKEND_TARGET = "gfx1100 / MAX 26.7"
comptime DEFAULT_SERVE_ATTACH_WARN_TOKENS = 4096
# Card peak memory bandwidth (GB/s) for the run record's
# bandwidth_pct_of_peak. An operator fact about the card
# (RX 7900 XTX: 960 GB/s), from config, never hardcoded in
# the record math (deep-telemetry addendum, 2026-11-08).
comptime DEFAULT_GPU_PEAK_BANDWIDTH_GBPS = 960.0


struct ServeKnobs(Copyable, Movable):
    """The serve module's values."""

    var host: String
    var port: Int
    var max_body_bytes: Int
    var request_timeout_ms: Int
    var default_max_tokens: Int
    var max_tokens: Int
    var debug_ring_lines: Int
    var max_context_bytes: Int
    var history_dir: String
    var models_dir: String
    var backend_target: String
    var attach_warn_tokens: Int
    var gpu_peak_bandwidth_gbps: Float64
    var read_mode: String
    var history_cache: String
    var registry_cache: String
    var model_lifetime: String

    def __init__(
        out self,
        host: String = DEFAULT_SERVE_HOST,
        port: Int = DEFAULT_SERVE_PORT,
        max_body_bytes: Int = DEFAULT_SERVE_MAX_BODY_BYTES,
        request_timeout_ms: Int = DEFAULT_SERVE_REQUEST_TIMEOUT_MS,
        default_max_tokens: Int = DEFAULT_SERVE_DEFAULT_MAX_TOKENS,
        max_tokens: Int = DEFAULT_SERVE_MAX_TOKENS,
        debug_ring_lines: Int = DEFAULT_SERVE_DEBUG_RING_LINES,
        max_context_bytes: Int = DEFAULT_SERVE_MAX_CONTEXT_BYTES,
        history_dir: String = DEFAULT_SERVE_HISTORY_DIR,
        models_dir: String = DEFAULT_SERVE_MODELS_DIR,
        backend_target: String = DEFAULT_SERVE_BACKEND_TARGET,
        attach_warn_tokens: Int = DEFAULT_SERVE_ATTACH_WARN_TOKENS,
        gpu_peak_bandwidth_gbps: Float64 = DEFAULT_GPU_PEAK_BANDWIDTH_GBPS,
        read_mode: String = DEFAULT_SERVE_READ_MODE,
        history_cache: String = DEFAULT_SERVE_HISTORY_CACHE,
        registry_cache: String = DEFAULT_SERVE_REGISTRY_CACHE,
        model_lifetime: String = DEFAULT_SERVE_MODEL_LIFETIME,
    ):
        self.host = host
        self.port = port
        self.max_body_bytes = max_body_bytes
        self.request_timeout_ms = request_timeout_ms
        self.default_max_tokens = default_max_tokens
        self.max_tokens = max_tokens
        self.debug_ring_lines = debug_ring_lines
        self.max_context_bytes = max_context_bytes
        self.history_dir = history_dir
        self.models_dir = models_dir
        self.backend_target = backend_target
        self.attach_warn_tokens = attach_warn_tokens
        self.gpu_peak_bandwidth_gbps = gpu_peak_bandwidth_gbps
        self.read_mode = read_mode
        self.history_cache = history_cache
        self.registry_cache = registry_cache
        self.model_lifetime = model_lifetime


def parse_serve_read_mode(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_READ_MODE: reconvert | incremental
    (cycle-2 fix G251)."""
    if raw == "reconvert" or raw == "incremental":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_SERVE_READ_MODE value '"
        + raw
        + "' is not a read mode (legal: reconvert, incremental)"
    )


def parse_serve_history_cache(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_HISTORY_CACHE: reread | resident
    (cycle-2 fix G058)."""
    if raw == "reread" or raw == "resident":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_SERVE_HISTORY_CACHE value '"
        + raw
        + "' is not a history cache mode (legal: reread, resident)"
    )


def parse_serve_registry_cache(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_REGISTRY_CACHE: rescan | cached
    (cycle-2 fix G199)."""
    if raw == "rescan" or raw == "cached":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_SERVE_REGISTRY_CACHE value '"
        + raw
        + "' is not a registry cache mode (legal: rescan, cached)"
    )


def parse_serve_model_lifetime(raw: String) raises -> String:
    """MOJO_ENGINE_SERVE_MODEL_LIFETIME: fresh_per_request |
    resident (cycle-2 fix G006)."""
    if raw == "fresh_per_request" or raw == "resident":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_SERVE_MODEL_LIFETIME value '"
        + raw
        + "' is not a model lifetime (legal: fresh_per_request,"
        + " resident)"
    )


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


def parse_serve_request_timeout_ms(raw: String) raises -> Int:
    """MOJO_ENGINE_SERVE_REQUEST_TIMEOUT_MS: per-connection
    request read deadline in milliseconds; 0 disables the
    deadline (the pre-fix behavior, by name)."""
    return _parse_nonnegative(raw, "MOJO_ENGINE_SERVE_REQUEST_TIMEOUT_MS")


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
    if isnan(value) or isinf(value):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS"
            " must be finite"
        )
    return value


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


def load_serve(view: EnvView) raises -> ServeKnobs:
    """The serve module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = ServeKnobs()
    var raw_host = view.get("MOJO_ENGINE_SERVE_HOST")
    if raw_host:
        knobs.host = parse_serve_host(raw_host.value())
    var raw_port = view.get("MOJO_ENGINE_SERVE_PORT")
    if raw_port:
        knobs.port = parse_serve_port(raw_port.value())
    var raw_body = view.get("MOJO_ENGINE_SERVE_MAX_BODY_BYTES")
    if raw_body:
        knobs.max_body_bytes = parse_serve_max_body_bytes(raw_body.value())
    var raw_timeout = view.get("MOJO_ENGINE_SERVE_REQUEST_TIMEOUT_MS")
    if raw_timeout:
        knobs.request_timeout_ms = parse_serve_request_timeout_ms(
            raw_timeout.value()
        )
    var raw_dmt = view.get("MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS")
    if raw_dmt:
        knobs.default_max_tokens = parse_serve_default_max_tokens(
            raw_dmt.value()
        )
    var raw_mt = view.get("MOJO_ENGINE_SERVE_MAX_TOKENS")
    if raw_mt:
        knobs.max_tokens = parse_serve_max_tokens(raw_mt.value())
    var raw_ring = view.get("MOJO_ENGINE_SERVE_DEBUG_RING_LINES")
    if raw_ring:
        knobs.debug_ring_lines = parse_serve_debug_ring_lines(
            raw_ring.value()
        )
    var raw_ctx_bytes = view.get("MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES")
    if raw_ctx_bytes:
        knobs.max_context_bytes = parse_serve_max_context_bytes(
            raw_ctx_bytes.value()
        )
    var raw_hist = view.get("MOJO_ENGINE_SERVE_HISTORY_DIR")
    if raw_hist:
        knobs.history_dir = parse_nonempty_text(
            raw_hist.value(), "MOJO_ENGINE_SERVE_HISTORY_DIR"
        )
    var raw_models = view.get("MOJO_ENGINE_SERVE_MODELS_DIR")
    if raw_models:
        knobs.models_dir = parse_nonempty_text(
            raw_models.value(), "MOJO_ENGINE_SERVE_MODELS_DIR"
        )
    var raw_backend = view.get("MOJO_ENGINE_SERVE_BACKEND_TARGET")
    if raw_backend:
        knobs.backend_target = parse_serve_backend_target(
            raw_backend.value()
        )
    var raw_warn = view.get("MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS")
    if raw_warn:
        knobs.attach_warn_tokens = parse_serve_attach_warn_tokens(
            raw_warn.value()
        )
    var raw_peak = view.get("MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS")
    if raw_peak:
        knobs.gpu_peak_bandwidth_gbps = parse_gpu_peak_bandwidth_gbps(
            raw_peak.value()
        )
    var raw_read_mode = view.get("MOJO_ENGINE_SERVE_READ_MODE")
    if raw_read_mode:
        knobs.read_mode = parse_serve_read_mode(raw_read_mode.value())
    var raw_hist_cache = view.get("MOJO_ENGINE_SERVE_HISTORY_CACHE")
    if raw_hist_cache:
        knobs.history_cache = parse_serve_history_cache(
            raw_hist_cache.value()
        )
    var raw_reg_cache = view.get("MOJO_ENGINE_SERVE_REGISTRY_CACHE")
    if raw_reg_cache:
        knobs.registry_cache = parse_serve_registry_cache(
            raw_reg_cache.value()
        )
    var raw_lifetime = view.get("MOJO_ENGINE_SERVE_MODEL_LIFETIME")
    if raw_lifetime:
        knobs.model_lifetime = parse_serve_model_lifetime(
            raw_lifetime.value()
        )
    return knobs^


def validate_serve(knobs: ServeKnobs) raises:
    """The serve module's cross-knob rule: the per-request
    default must not exceed the hard cap."""
    if knobs.default_max_tokens > knobs.max_tokens:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS"
            " exceeds MOJO_ENGINE_SERVE_MAX_TOKENS"
        )
