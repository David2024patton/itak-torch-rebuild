# telemetry/span.mojo - the span types and their OTLP
# JSON shape, plus the small pure helpers they need
# (ids, wall-clock nanos, the model-path hash).
#
# The JSON shape is the OpenTelemetry Protocol's
# HTTP/JSON mapping (opentelemetry.io, OTLP spec,
# ExportTraceServiceRequest): resourceSpans ->
# scopeSpans -> spans, attribute values typed
# (stringValue / intValue as a JSON string / doubleValue
# / boolValue), timestamps as strings of unix nanos.
# Written from the specification's field list; no
# upstream code is reproduced.
#
# Everything here is pure: no IO, no env, no diag. The
# exporter (telemetry/exporter.mojo) owns the state and
# the wire; this file owns what a span IS.

from std.ffi import external_call
from std.math import isinf, isnan
from std.memory import alloc
from std.time import perf_counter_ns


def now_unix_ns() -> Int64:
    """Wall-clock unix nanoseconds via clock_gettime
    (CLOCK_REALTIME) through the same FFI idiom the
    settings module uses for stat: a 16-byte timespec,
    two i64 lanes on x86_64 glibc. Falls back to the
    monotonic perf counter if the call fails, so a
    timestamp is always available and never raises."""
    var buf = alloc[Int64](2)
    buf[0] = Int64(0)
    buf[1] = Int64(0)
    var rc = external_call["clock_gettime", Int32](Int32(0), buf)
    var sec = buf[0]
    var nsec = buf[1]
    buf.free()
    if rc != 0:
        return Int64(perf_counter_ns())
    return sec * Int64(1_000_000_000) + nsec


def _process_seed() -> UInt64:
    """The id generator's seed: wall nanos mixed with
    the pid and the monotonic counter, so two processes
    started in the same nanosecond still diverge."""
    var pid = Int64(external_call["getpid", Int32]())
    var mixed = UInt64(now_unix_ns()) ^ (UInt64(pid) << 32)
    return mixed ^ UInt64(perf_counter_ns()) * UInt64(0x9E3779B97F4A7C15)


struct IdGen(Copyable, Movable):
    """Splitmix64 id source. Ids are correlation handles,
    not secrets: uniqueness across a run is the whole
    requirement, so a fast counter hash is the right
    tool and no RNG state leaves this struct."""

    var state: UInt64

    def __init__(out self):
        self.state = _process_seed()

    def next_u64(mut self) -> UInt64:
        self.state += UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    def trace_id(mut self) -> String:
        """32 lowercase hex chars, never all zero (the
        OTLP spec treats an all-zero trace id as invalid)."""
        var hi = self.next_u64()
        var lo = self.next_u64()
        if hi == 0 and lo == 0:
            lo = 1
        return hex_u64(hi) + hex_u64(lo)

    def span_id(mut self) -> String:
        """16 lowercase hex chars, never all zero."""
        var v = self.next_u64()
        if v == 0:
            v = 1
        return hex_u64(v)


def hex_u64(v: UInt64) -> String:
    """One u64 as 16 lowercase hex chars, big-endian
    nibble order (the OTLP hex encoding of the raw id
    bytes)."""
    comptime DIGITS = "0123456789abcdef"
    var out = String("")
    for shift in range(15, -1, -1):
        var nib = Int((v >> UInt64(shift * 4)) & UInt64(0xF))
        out += DIGITS[byte=nib : nib + 1]
    return out


def fnv1a64_hex(text: String) -> String:
    """FNV-1a 64 over the text's bytes, as hex. The
    model-path hash: spans carry this, never the raw
    filesystem path, so telemetry stored on the platform
    names WHICH model ran without publishing where it
    lives. (The prefix cache's chained FNV-1a is the
    in-tree precedent for the algorithm choice.)"""
    var h = UInt64(0xCBF29CE484222325)
    var bytes = text.as_bytes()
    for i in range(len(bytes)):
        h ^= UInt64(bytes[i])
        h *= UInt64(0x100000001B3)
    return hex_u64(h)


def json_escape(text: String) -> String:
    """Escape a string for a JSON string literal: the
    quote, the backslash, and control characters below
    0x20 (with the short forms for newline, return, and
    tab). Bytes >= 0x80 pass through untouched (the
    payload is UTF-8, as the engine's text is)."""
    var out = String("")
    var bytes = text.as_bytes()
    comptime HEX = "0123456789abcdef"
    for i in range(len(bytes)):
        var b = Int(bytes[i])
        if b == 34:
            out += "\\\""
        elif b == 92:
            out += "\\\\"
        elif b == 10:
            out += "\\n"
        elif b == 13:
            out += "\\r"
        elif b == 9:
            out += "\\t"
        elif b < 32:
            out += "\\u00"
            out += HEX[byte=(b >> 4) : (b >> 4) + 1]
            out += HEX[byte=(b & 15) : (b & 15) + 1]
        else:
            out += text[byte=i : i + 1]
    return out


struct Attr(Copyable, Movable):
    """One span/resource attribute: a key and one typed
    value. kind: 0 string, 1 int, 2 double, 3 bool; the
    unused lanes hold zero values."""

    var key: String
    var kind: Int
    var s: String
    var i: Int64
    var d: Float64
    var b: Bool

    def __init__(
        out self,
        key: String,
        kind: Int,
        s: String,
        i: Int64,
        d: Float64,
        b: Bool,
    ):
        self.key = key
        self.kind = kind
        self.s = s
        self.i = i
        self.d = d
        self.b = b

    def to_json(self) -> String:
        var out = String("{\"key\":\"") + json_escape(self.key) + "\",\"value\":"
        if self.kind == 1:
            # OTLP JSON encodes intValue as a string.
            out += "{\"intValue\":\"" + String(self.i) + "\"}"
        elif self.kind == 2:
            # Cycle-1 fix L44: a non-finite double has no
            # JSON number form; the OTLP JSON convention
            # serializes it as a quoted string. String(d)
            # used to emit bare inf/nan, invalid JSON that
            # broke the whole payload's parse.
            if isnan(self.d):
                out += "{\"doubleValue\":\"NaN\"}"
            elif isinf(self.d):
                out += (
                    "{\"doubleValue\":\"+Inf\"}"
                    if self.d > 0
                    else "{\"doubleValue\":\"-Inf\"}"
                )
            else:
                out += "{\"doubleValue\":" + String(self.d) + "}"
        elif self.kind == 3:
            out += "{\"boolValue\":" + ("true" if self.b else "false") + "}"
        else:
            out += "{\"stringValue\":\"" + json_escape(self.s) + "\"}"
        out += "}"
        return out


def attr_string(key: String, value: String) -> Attr:
    return Attr(key, 0, value, Int64(0), Float64(0), False)


def attr_int(key: String, value: Int) -> Attr:
    return Attr(key, 1, String(""), Int64(value), Float64(0), False)


def attr_float(key: String, value: Float64) -> Attr:
    return Attr(key, 2, String(""), Int64(0), value, False)


def attr_bool(key: String, value: Bool) -> Attr:
    return Attr(key, 3, String(""), Int64(0), Float64(0), value)


def attrs_json(attrs: List[Attr]) -> String:
    var out = String("[")
    for i in range(len(attrs)):
        if i > 0:
            out += ","
        out += attrs[i].to_json()
    out += "]"
    return out


struct SpanEvent(Copyable, Movable):
    """One named event on a span (the dispatch decisions
    ride the dispatch span this way: one event per
    decision, named by its variant)."""

    var name: String
    var time_ns: Int64
    var attrs: List[Attr]

    def __init__(out self, name: String, var attrs: List[Attr]):
        self.name = name
        self.time_ns = now_unix_ns()
        self.attrs = attrs^

    def to_json(self) -> String:
        var out = String("{\"name\":\"") + json_escape(self.name) + "\""
        out += ",\"timeUnixNano\":\"" + String(self.time_ns) + "\""
        out += ",\"attributes\":" + attrs_json(self.attrs)
        out += "}"
        return out


struct Span(Copyable, Movable):
    """One span. Events are instantaneous in this engine
    (the durations that matter ride as attributes, e.g.
    generate.ms), so start and end stamp the same
    instant unless the caller sets both."""

    var name: String
    var trace_id: String
    var span_id: String
    var start_ns: Int64
    var end_ns: Int64
    var error: Bool
    var status_message: String
    var attrs: List[Attr]
    var events: List[SpanEvent]

    def __init__(out self, name: String, trace_id: String, span_id: String):
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id
        var now = now_unix_ns()
        self.start_ns = now
        self.end_ns = now
        self.error = False
        self.status_message = String("")
        self.attrs = List[Attr]()
        self.events = List[SpanEvent]()

    def add_attr(mut self, attr: Attr):
        self.attrs.append(attr.copy())

    def add_event(mut self, name: String, var attrs: List[Attr]):
        self.events.append(SpanEvent(name, attrs^))

    def set_error(mut self, message: String):
        self.error = True
        self.status_message = message

    def to_json(self) -> String:
        var out = String("{\"traceId\":\"") + self.trace_id + "\""
        out += ",\"spanId\":\"" + self.span_id + "\""
        out += ",\"name\":\"" + json_escape(self.name) + "\""
        out += ",\"kind\":1"
        out += ",\"startTimeUnixNano\":\"" + String(self.start_ns) + "\""
        out += ",\"endTimeUnixNano\":\"" + String(self.end_ns) + "\""
        out += ",\"attributes\":" + attrs_json(self.attrs)
        if len(self.events) > 0:
            out += ",\"events\":["
            for i in range(len(self.events)):
                if i > 0:
                    out += ","
                out += self.events[i].to_json()
            out += "]"
        if self.error:
            out += ",\"status\":{\"code\":2,\"message\":\""
            out += json_escape(self.status_message) + "\"}"
        else:
            out += ",\"status\":{\"code\":1}"
        out += "}"
        return out


def payload_json(
    spans: List[Span], resource_attrs: List[Attr], scope_version: String
) -> String:
    """The full ExportTraceServiceRequest body for one
    batch: one resource (this engine process), one scope
    (mojo-engine.telemetry), the batch's spans."""
    var out = String("{\"resourceSpans\":[{\"resource\":{\"attributes\":")
    out += attrs_json(resource_attrs)
    out += "},\"scopeSpans\":[{\"scope\":{\"name\":\"mojo-engine.telemetry\""
    out += ",\"version\":\"" + json_escape(scope_version) + "\"},\"spans\":["
    for i in range(len(spans)):
        if i > 0:
            out += ","
        out += spans[i].to_json()
    out += "]}]}]}"
    return out
