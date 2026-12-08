# config/telemetry.mojo - the telemetry module's knobs:
# the OpenTelemetry exporter (src/telemetry/).
#
# Owns: TelemetryKnobs, its default, its parse_* def, and
# load_telemetry. Five knobs: the collector endpoint,
# the telemetry mode, the OTEL flush mode, the batch cap,
# and the POST timeout. The
# endpoint is config, never a compiled constant, and the
# empty value is the disabled state, exactly the seam's
# ""-is-unset rule: a launch that sets nothing exports
# nothing and pays nothing.
#
# CLASS (settings registry): restart-only (memory). The
# exporter sink is constructed once at process start from
# this value and holds its connection state for the
# process's life; there is no live rebind, so a live
# change cannot take effect and the settings law refuses
# it by name instead (settings_reload_restart_required),
# the same class as SERVE_HOST / SERVE_PORT, whose
# consumers also bind once at startup.

from config.core import EnvView, _parse_positive

# The disabled point: no endpoint, no exporter. Any
# non-empty value must be an http(s) base URL. David's
# telemetry rule (2026-12-01) is that operators point
# this at our own collector on our own servers, never a
# vendor cloud; that ownership rule is an operator duty,
# not a check this parse performs;
# the value is the operator's to point, the parse only
# refuses shapes that cannot be a base URL at all.
comptime DEFAULT_OTEL_ENDPOINT = ""

# Cycle-2 fix G238(ii): the telemetry MODE knob. Variants:
# off (no diag seam lines from the hot paths, no export),
# diag (the standing log_debug behavior only), otel (diag
# plus OTEL export to the configured collector endpoint).
# The landed default is diag - today's behavior - until
# the card proof (metrics arriving at the collector, tok/s
# within noise) promotes otel; MOJO_ENGINE_TELEMETRY=diag
# is the named opt-out that reads back today's behavior.
comptime DEFAULT_TELEMETRY_MODE = "diag"

# Cycle-2 fix G289: the flush mode. sync is the standing
# behavior (flush() POSTs on the caller's thread - the
# opt-out); deferred makes flush() only enqueue the
# serialized payload, and a drain at request boundaries
# (serve) / process exit and batch-cap (runners) performs
# the POST, so a dead collector can no longer stall the
# serial serve loop inside a request. The landed default
# is sync until the blackhole-endpoint proof promotes
# deferred.
comptime DEFAULT_OTEL_FLUSH_MODE = "sync"

# Cycle-4 fix C4-03: the exporter's batch cap and POST
# timeout were comptime constants in telemetry/
# exporter.mojo, against the limits-as-config law
# (operational limits are config with sane defaults,
# never constants compiled into logic). They are knobs
# here now, with the same values as defaults, threaded
# into the sink at construction the way the endpoint
# already is; an operator can now size the batch and
# the POST deadline for the collector's real latency
# without recompiling.
comptime DEFAULT_TELEMETRY_BATCH_MAX_SPANS = 32
comptime DEFAULT_TELEMETRY_POST_TIMEOUT_MS = 2000


struct TelemetryKnobs(Copyable, Movable):
    """The telemetry module's values."""

    var endpoint: String
    var mode: String
    var flush_mode: String
    var batch_max_spans: Int
    var post_timeout_ms: Int

    def __init__(
        out self,
        endpoint: String = DEFAULT_OTEL_ENDPOINT,
        mode: String = DEFAULT_TELEMETRY_MODE,
        flush_mode: String = DEFAULT_OTEL_FLUSH_MODE,
        batch_max_spans: Int = DEFAULT_TELEMETRY_BATCH_MAX_SPANS,
        post_timeout_ms: Int = DEFAULT_TELEMETRY_POST_TIMEOUT_MS,
    ):
        self.endpoint = endpoint
        self.mode = mode
        self.flush_mode = flush_mode
        self.batch_max_spans = batch_max_spans
        self.post_timeout_ms = post_timeout_ms


def parse_telemetry_batch_max_spans(raw: String) raises -> Int:
    """MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS: the
    exporter's batch cap, in spans; a flush fires when
    the batch reaches it (and the deferred queue is
    capped at the same count of payloads)."""
    return _parse_positive(
        raw, "MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS"
    )


def parse_telemetry_post_timeout_ms(raw: String) raises -> Int:
    """MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS: the
    deadline on the exporter's one POST, in
    milliseconds; a slow collector drops the batch by
    name instead of stalling the caller past it."""
    return _parse_positive(
        raw, "MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS"
    )


def parse_otel_flush_mode(raw: String) raises -> String:
    """MOJO_ENGINE_OTEL_FLUSH_MODE: sync | deferred."""
    if raw == "sync" or raw == "deferred":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_OTEL_FLUSH_MODE value '"
        + raw
        + "' is not a flush mode (legal: sync, deferred)"
    )


def parse_telemetry_mode(raw: String) raises -> String:
    """MOJO_ENGINE_TELEMETRY: off | diag | otel."""
    if raw == "off" or raw == "diag" or raw == "otel":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_TELEMETRY value '"
        + raw
        + "' is not a telemetry mode (legal: off, diag, otel)"
    )


def parse_otel_endpoint(raw: String) raises -> String:
    """MOJO_ENGINE_OTEL_ENDPOINT: the OTLP/HTTP base URL
    spans are posted to (the exporter appends /v1/traces).
    Must be an http:// URL with a non-empty
    host part and no whitespace; anything else refuses by
    name at load rather than failing obscurely at the
    first flush. The empty string never reaches here (the
    seam reads it as unset, which is the disabled state).
    """
    var rest: String
    if raw.startswith("http://"):
        rest = String(raw[byte=7 : raw.byte_length()])
    elif raw.startswith("https://"):
        # Cycle-3 fix G177 (S2E-F5): https refuses at load
        # by name; the telemetry HTTP client cannot speak
        # TLS, so an https endpoint could never deliver a
        # span and would only be learned from drop spam.
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_OTEL_ENDPOINT '"
            + raw
            + "' uses https, which the telemetry HTTP client"
            + " cannot speak (no TLS in the exporter); use the"
            + " collector's http:// OTLP endpoint"
        )
    else:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_OTEL_ENDPOINT must"
            " start with http://, got '"
            + raw
            + "'"
        )
    if rest == "" or rest.startswith("/"):
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_OTEL_ENDPOINT has"
            " no host part: '"
            + raw
            + "'"
        )
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        var b = Int(bytes[i])
        if b <= 32 or b == 127:
            raise Error(
                "mojo_engine_config: MOJO_ENGINE_OTEL_ENDPOINT"
                " contains whitespace or control characters: '"
                + raw
                + "'"
            )
    return raw


def telemetry_export_endpoint(knobs: TelemetryKnobs) -> String:
    """The endpoint a Telemetry sink may be constructed
    with (cycle-3 critic fix G016, S1-15 / S2E-F1): the
    configured endpoint only when the mode is otel;
    off and diag construct the sink disabled (empty
    endpoint), so MOJO_ENGINE_TELEMETRY=off or =diag
    with an endpoint set exports nothing. The default
    mode is diag, so an unset knob keeps today's
    no-export-unless-otel behavior at every construction
    site."""
    if knobs.mode == "otel":
        return knobs.endpoint
    return String("")


def load_telemetry(view: EnvView) raises -> TelemetryKnobs:
    """The telemetry module's values: the recorded
    default (disabled), overridden by the endpoint value
    when the view has one."""
    var knobs = TelemetryKnobs()
    var raw_endpoint = view.get("MOJO_ENGINE_OTEL_ENDPOINT")
    if raw_endpoint and raw_endpoint.value() != "":
        # A set-but-empty value is the disabled state
        # spelled out (an env file with the var present
        # and blank), not a malformed URL.
        knobs.endpoint = parse_otel_endpoint(raw_endpoint.value())
    var raw_mode = view.get("MOJO_ENGINE_TELEMETRY")
    if raw_mode:
        knobs.mode = parse_telemetry_mode(raw_mode.value())
    var raw_flush = view.get("MOJO_ENGINE_OTEL_FLUSH_MODE")
    if raw_flush:
        knobs.flush_mode = parse_otel_flush_mode(raw_flush.value())
    var raw_batch = view.get("MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS")
    if raw_batch:
        knobs.batch_max_spans = parse_telemetry_batch_max_spans(
            raw_batch.value()
        )
    var raw_timeout = view.get("MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS")
    if raw_timeout:
        knobs.post_timeout_ms = parse_telemetry_post_timeout_ms(
            raw_timeout.value()
        )
    return knobs^
