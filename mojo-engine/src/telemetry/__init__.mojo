# telemetry package - the engine's OpenTelemetry
# exporter: spans for the engine's own named events,
# posted as OTLP/HTTP JSON to the operator-configured collector endpoint (MOJO_ENGINE_OTEL_ENDPOINT); the code does not verify that the endpoint is the project's own collector.
#
# span.mojo owns what a span is (types, ids, the OTLP
# JSON shape from the public specification); http.mojo
# owns the one POST the exporter ever makes, under a
# never-raises failure discipline; exporter.mojo owns
# the Telemetry sink the runners thread to the event
# choke points. This __init__ is the thin public seam.

from telemetry.exporter import (
    TELEMETRY_BATCH_MAX_SPANS,
    TELEMETRY_POST_TIMEOUT_MS,
    Telemetry,
    emit_span_oneshot,
    report_refusal_oneshot,
)
from telemetry.http import Endpoint, PostResult, parse_endpoint, post_json
from telemetry.span import (
    Attr,
    IdGen,
    Span,
    SpanEvent,
    attr_bool,
    attr_float,
    attr_int,
    attr_string,
    fnv1a64_hex,
    hex_u64,
    json_escape,
    now_unix_ns,
    payload_json,
)
