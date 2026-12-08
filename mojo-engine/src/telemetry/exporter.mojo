# telemetry/exporter.mojo - the Telemetry sink: the
# engine's one door to our OpenTelemetry collector.
#
# WHAT IT IS. The diag seam (src/diag.mojo) stays the
# engine's single throat for named events; this sink is
# threaded from the runners to the same choke points
# those events originate at (engine start, model load,
# dispatch resolution, generate completion, spec
# verdicts, refusals) and turns them into OTLP spans,
# batched and posted to the configured endpoint. (A registry-style
# tap inside diag itself is not possible: Mojo 1.2 has
# no mutable module globals, compiler-verified in this
# lane, so the sink travels explicitly, the same way
# the engine threads its runtime and serve state.)
# Every span the sink records is also written to the
# diag seam as a telemetry line, so nothing exists only
# in telemetry: with the endpoint unset the sink emits
# exactly one diag line at construction (exporter_disabled
# reason=no_endpoint) and nothing thereafter: record
# calls return at once, no batch is kept, no socket is
# opened, and generated outputs are bit-identical to a
# build without it.
#
# FAILURE DISCIPLINE. Telemetry never breaks inference:
# the sink's methods do not raise, a failed POST drops
# the batch with a diag line naming the reason, and
# when the endpoint is empty (the default) the sink is
# disabled: record calls return at once, no batch is
# kept, no socket is opened, and engine behavior and
# outputs are bit-identical to a build without it.
#
# STATE. One sink per process, constructed by the
# runner from the loaded config (MOJO_ENGINE_OTEL_ENDPOINT,
# config/telemetry.mojo; restart-only because this
# construction is the bind). All spans of a process
# share one trace id, so the platform shows a run as
# one trace. Flush points are explicit (the runners
# flush after start, after load, at completion, and on
# refusal), plus an automatic flush when the batch
# reaches the configured batch cap
# (MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS).

from std.os import getenv

from diag import log_debug
from dispatch.table import EffectiveFlags
from telemetry.http import post_json
from telemetry.span import (
    Attr,
    Span,
    IdGen,
    attr_bool,
    attr_float,
    attr_int,
    attr_string,
    payload_json,
)

struct Telemetry(Copyable, Movable):
    """The sink. Construct from the configured endpoint
    ("" disables), the service name, the engine version,
    and the build sha stamp; all four are plain values
    so this module imports nothing from config. The
    batch cap and the POST timeout are plain values
    too, threaded in from config/telemetry.mojo by the
    runners (cycle-4 fix C4-03: they were comptime
    constants here until this fix, against the
    limits-as-config law); the constructor defaults
    repeat the config defaults so the config-free
    one-shot paths below keep the standing behavior."""

    var enabled: Bool
    var endpoint: String
    var service: String
    var version: String
    var build_sha: String
    var batch_max_spans: Int
    var post_timeout_ms: Int
    var trace_id: String
    var ids: IdGen
    var batch: List[Span]
    var flushed_spans: Int
    var dropped_spans: Int
    # Cycle-2 fix G289: deferred flush state. In deferred
    # mode flush() only enqueues the serialized payload in
    # `pending`; drain() performs the POSTs at the caller's
    # boundary (request boundary in serve, process exit in
    # the runners). The queue is capped; overflow drops the
    # OLDEST payload with a named diag line, the same
    # drop discipline as a failed POST.
    var deferred: Bool
    var pending: List[String]
    var pending_spans: List[Int]

    def __init__(
        out self,
        endpoint: String,
        service: String,
        version: String,
        build_sha: String,
        deferred: Bool = False,
        batch_max_spans: Int = 32,
        post_timeout_ms: Int = 2000,
    ):
        self.endpoint = endpoint
        self.service = service
        self.version = version
        self.build_sha = build_sha
        self.batch_max_spans = batch_max_spans
        self.post_timeout_ms = post_timeout_ms
        self.enabled = endpoint != ""
        self.ids = IdGen()
        self.trace_id = String("")
        self.batch = List[Span]()
        self.flushed_spans = 0
        self.dropped_spans = 0
        self.deferred = deferred
        self.pending = List[String]()
        self.pending_spans = List[Int]()
        if self.enabled:
            self.trace_id = self.ids.trace_id()
            _ = log_debug(
                "telemetry",
                "exporter_started endpoint="
                + endpoint
                + " service="
                + service
                + " version="
                + version,
            )
        else:
            _ = log_debug(
                "telemetry", "exporter_disabled reason=no_endpoint"
            )

    def _resource_attrs(self) -> List[Attr]:
        var attrs = List[Attr]()
        attrs.append(attr_string("service.name", self.service))
        attrs.append(attr_string("service.version", self.version))
        attrs.append(
            attr_string("telemetry.sdk.name", "mojo-engine-telemetry")
        )
        attrs.append(attr_string("telemetry.sdk.language", "mojo"))
        if self.build_sha != "":
            attrs.append(attr_string("engine.build_sha", self.build_sha))
        return attrs^

    def new_span(mut self, name: String) -> Span:
        return Span(name, self.trace_id, self.ids.span_id())

    def record(mut self, var span: Span):
        """Append one span to the batch; flush when the
        batch reaches the cap. A disabled sink returns
        at once and keeps nothing."""
        if not self.enabled:
            return
        # Cycle-1 fix L86: the header's claim - every
        # recorded span is mirrored to the diag seam as
        # a telemetry line - is now kept by the code:
        # one line per span, before the append.
        _ = log_debug(
            "telemetry",
            "span name="
            + span.name
            + " trace_id="
            + span.trace_id
            + " span_id="
            + span.span_id
            + " error="
            + ("true" if span.error else "false"),
        )
        self.batch.append(span^)
        if len(self.batch) >= self.batch_max_spans:
            self.flush()

    def emit(
        mut self,
        name: String,
        var attrs: List[Attr],
        error: Bool = False,
        error_message: String = "",
    ):
        """One instantaneous span from an attribute list:
        the primitive the typed builders and the runners'
        own spans are made of."""
        if not self.enabled:
            return
        var span = self.new_span(name)
        span.attrs = attrs^
        if error:
            span.set_error(error_message)
        self.record(span^)

    def flush(mut self):
        """POST the batch to the collector's traces
        endpoint. Success clears the batch; any failure
        drops it with a named diag line and the run
        continues. Never raises.

        Cycle-2 fix G289: in deferred mode this only
        enqueues the serialized payload; drain() performs
        the POST at the caller's boundary, so the network
        cost never lands on a request's thread."""
        if not self.enabled or len(self.batch) == 0:
            return
        var count = len(self.batch)
        var body = payload_json(
            self.batch, self._resource_attrs(), self.version
        )
        if self.deferred:
            if len(self.pending) >= self.batch_max_spans:
                var dropped = self.pending_spans[0]
                _ = self.pending.pop(0)
                _ = self.pending_spans.pop(0)
                self.dropped_spans += dropped
                _ = log_debug(
                    "telemetry",
                    "batch_dropped spans="
                    + String(dropped)
                    + " reason=telemetry_deferred_queue_full"
                    + " dropped_total="
                    + String(self.dropped_spans),
                )
            self.pending.append(body)
            self.pending_spans.append(count)
            self.batch = List[Span]()
            return
        var res = post_json(
            self.endpoint, body, self.post_timeout_ms
        )
        if res.ok:
            self.flushed_spans += count
            _ = log_debug(
                "telemetry",
                "batch_flushed spans="
                + String(count)
                + " status="
                + String(res.status),
            )
        else:
            self.dropped_spans += count
            _ = log_debug(
                "telemetry",
                "batch_dropped spans="
                + String(count)
                + " reason="
                + res.reason
                + " status="
                + String(res.status)
                + " dropped_total="
                + String(self.dropped_spans),
            )
        self.batch = List[Span]()

    def drain(mut self):
        """POST every queued deferred payload (cycle-2 fix
        G289), with the same success/drop accounting as a
        synchronous flush. Called at request boundaries by
        the serve loop and at process exit by the runners;
        a no-op in sync mode or when the queue is empty.
        Never raises."""
        if not self.enabled:
            return
        while len(self.pending) > 0:
            var body = self.pending.pop(0)
            var count = self.pending_spans.pop(0)
            var res = post_json(
                self.endpoint, body, self.post_timeout_ms
            )
            if res.ok:
                self.flushed_spans += count
                _ = log_debug(
                    "telemetry",
                    "batch_flushed spans="
                    + String(count)
                    + " status="
                    + String(res.status),
                )
            else:
                self.dropped_spans += count
                _ = log_debug(
                    "telemetry",
                    "batch_dropped spans="
                    + String(count)
                    + " reason="
                    + res.reason
                    + " status="
                    + String(res.status)
                    + " dropped_total="
                    + String(self.dropped_spans),
                )

    # -- Typed builders, one per event family. Each is
    # also mirrored to the diag seam by the callers'
    # existing lines; the builders' own diag line is the
    # flush record above.

    def engine_start(
        mut self,
        model_path_hash: String,
        context_len: Int,
        knobs_total: Int,
        from_default: Int,
        from_file: Int,
        from_env: Int,
        endpoint_source: String,
        settings_file: String,
    ):
        """The engine.start span: the effective-config
        summary (the same figures the config.effective
        diag record prints), the model named by hash,
        and where the endpoint itself came from."""
        var attrs = List[Attr]()
        attrs.append(attr_string("model.path_hash", model_path_hash))
        attrs.append(attr_int("model.context_len", context_len))
        attrs.append(attr_int("config.knobs_total", knobs_total))
        attrs.append(attr_int("config.from_default", from_default))
        attrs.append(attr_int("config.from_file", from_file))
        attrs.append(attr_int("config.from_env", from_env))
        attrs.append(
            attr_string("config.otel_endpoint_source", endpoint_source)
        )
        attrs.append(attr_string("config.settings_file", settings_file))
        self.emit("engine.start", attrs^)

    def model_load(
        mut self,
        route: String,
        load_ms: Int,
        layers: Int,
        hidden: Int,
        vocab: Int,
        var extra: List[Attr],
    ):
        """The model.load span: which route loaded, how
        long it took, the model's shape, and (via extra)
        the load plan's priced figures where the caller
        has a plan in scope."""
        var attrs = List[Attr]()
        attrs.append(attr_string("load.route", route))
        attrs.append(attr_int("load.ms", load_ms))
        if layers >= 0:
            attrs.append(attr_int("model.layers", layers))
            attrs.append(attr_int("model.hidden", hidden))
            attrs.append(attr_int("model.vocab", vocab))
        for i in range(len(extra)):
            attrs.append(extra[i].copy())
        self.emit("model.load", attrs^)

    def dispatch_resolution(mut self, eff: EffectiveFlags):
        """The dispatch.resolve span: the resolution
        summary as attributes and one span event per
        decision (the same decisions resolve_and_log
        puts on the diag seam), named by variant.
        Pathways Stage 1 adds the path.combination
        event (design Part 5.2): the resolved route per
        path slot, so every combination the engine runs
        is named in the trace record beside the variant
        decisions."""
        var hits = 0
        var misses = 0
        var losers = 0
        for i in range(len(eff.decisions)):
            if eff.decisions[i].hit:
                hits += 1
            else:
                misses += 1
            if eff.decisions[i].loser:
                losers += 1
        var attrs = List[Attr]()
        attrs.append(attr_int("dispatch.decisions", len(eff.decisions)))
        attrs.append(attr_int("dispatch.hits", hits))
        attrs.append(attr_int("dispatch.misses", misses))
        attrs.append(attr_int("dispatch.losers", losers))
        attrs.append(attr_bool("dispatch.tuned", hits + misses > 0))
        if not self.enabled:
            return
        var span = self.new_span("dispatch.resolve")
        span.attrs = attrs^
        var path_attrs = List[Attr]()
        path_attrs.append(attr_string("path.preset", eff.preset))
        path_attrs.append(attr_string("path.cache_dtype", eff.cache_dtype))
        path_attrs.append(
            attr_string("path.cache_layout", eff.cache_layout)
        )
        path_attrs.append(
            attr_string("path.matmul_operand", eff.matmul_operand)
        )
        path_attrs.append(
            attr_string("path.activation_dtype", eff.activation_dtype)
        )
        path_attrs.append(attr_string("path.rope_recipe", eff.rope_recipe))
        path_attrs.append(
            attr_string("path.weight_format", eff.weight_format)
        )
        path_attrs.append(attr_string("path.device", eff.device_path))
        path_attrs.append(attr_string("path.sampler_route", eff.sample_path))
        path_attrs.append(attr_string("path.attn_route", eff.attn_route))
        span.add_event("path.combination", path_attrs^)
        for i in range(len(eff.decisions)):
            var d = eff.decisions[i].copy()
            var ev_attrs = List[Attr]()
            ev_attrs.append(attr_bool("hit", d.hit))
            ev_attrs.append(attr_bool("loser", d.loser))
            ev_attrs.append(attr_string("citation", d.citation))
            if d.alarm != "":
                ev_attrs.append(attr_string("alarm", d.alarm))
            var ev_name = d.variant
            if ev_name == "":
                ev_name = String("dispatch.fallback")
            span.add_event(ev_name, ev_attrs^)
        self.record(span^)

    def refusal(mut self, error_text: String, origin: String):
        """The engine.refusal span: a named refusal with
        its full reason text. These are the breaks the
        platform exists to surface, so the span is an
        error span and callers flush immediately."""
        var attrs = List[Attr]()
        attrs.append(attr_string("error.text", error_text))
        attrs.append(attr_string("refusal.origin", origin))
        self.emit("engine.refusal", attrs^, True, error_text)

    def generate_complete(
        mut self,
        route: String,
        prompt_tokens: Int,
        tokens_out: Int,
        generate_ms: Int,
        golden_match: Int,
        sampler_mode: String,
    ):
        """The generate.complete span: one finished
        generation with its counts and rate. golden_match
        is 1/0 on the golden prompt, -1 where the caller
        has no golden verdict."""
        var tps = Float64(0)
        if generate_ms > 0:
            tps = Float64(tokens_out) * Float64(1000) / Float64(generate_ms)
        var attrs = List[Attr]()
        attrs.append(attr_string("gen.route", route))
        attrs.append(attr_int("gen.prompt_tokens", prompt_tokens))
        attrs.append(attr_int("gen.tokens", tokens_out))
        attrs.append(attr_int("gen.ms", generate_ms))
        attrs.append(attr_float("gen.tok_per_s", tps))
        attrs.append(attr_int("gen.golden_first8_match", golden_match))
        attrs.append(attr_string("sampler.mode", sampler_mode))
        self.emit("generate.complete", attrs^)

    def spec_verdict(
        mut self,
        route: String,
        rounds: Int,
        proposed: Int,
        accepted: Int,
        acceptance_rate: Float64,
    ):
        """The spec.verdict span: a speculative session's
        outcome (the same counters the runners print as
        SPEC_ROUNDS / SPEC_PROPOSED / SPEC_ACCEPTED)."""
        var attrs = List[Attr]()
        attrs.append(attr_string("spec.route", route))
        attrs.append(attr_int("spec.rounds", rounds))
        attrs.append(attr_int("spec.proposed", proposed))
        attrs.append(attr_int("spec.accepted", accepted))
        attrs.append(attr_float("spec.acceptance_rate", acceptance_rate))
        self.emit("spec.verdict", attrs^)

    def serve_request(
        mut self, method: String, path: String, response_bytes: Int
    ):
        """The serve.request span: one served connection.
        Token counts are not visible at the serve loop's
        layer; the span carries what the layer knows."""
        var attrs = List[Attr]()
        attrs.append(attr_string("http.method", method))
        attrs.append(attr_string("http.route", path))
        attrs.append(attr_int("http.response_bytes", response_bytes))
        self.emit("serve.request", attrs^)


def emit_span_oneshot(name: String) -> String:
    """One span from a module that holds no sink
    (cycle-2 fix G078): the diag seam's shape for
    telemetry. The endpoint is read from
    MOJO_ENGINE_OTEL_ENDPOINT on every call, exactly
    as diag reads MOJO_ENGINE_DEBUG on every call;
    unset or empty returns "" at once (one getenv,
    nothing else). Set, a throwaway sink emits the
    one span and flushes under the sink's never-raises
    discipline, and the span name is returned - the
    return value is what a test asserts on, the same
    capture contract log_debug carries. Modules on
    hot paths keep the runners' threaded sink as the
    production road; this seam exists so the spec/
    and gpu/ modules are on the telemetry channel at
    all, one span per public entry point, named with
    the event name the module already uses for
    log_debug."""
    var endpoint = getenv("MOJO_ENGINE_OTEL_ENDPOINT")
    if endpoint == "":
        return ""
    var tel = Telemetry(endpoint, "mojo-engine", "", "")
    if not tel.enabled:
        return ""
    tel.emit(name, List[Attr]())
    tel.flush()
    return name


def report_refusal_oneshot(
    endpoint: String, service: String, version: String, error_text: String, origin: String
):
    """Report one refusal through a throwaway sink, for
    the runner main() catches: a refusal that fires
    before the process sink exists (a config load
    refusal is the common case) still reaches the
    platform when the endpoint is set in the
    environment. The endpoint here is the raw env value,
    unvalidated: a malformed one simply fails the POST
    by name inside the sink's discipline and nothing
    raises. Endpoint from the settings file cannot be
    honored on this path (the file layer is part of
    what may have refused); that gap is named in the
    lane's filing. Cycle-3 critic fix G016: the mode
    gates this path too - export requires
    MOJO_ENGINE_TELEMETRY=otel in the environment (the
    only layer this path can read); off, diag, and the
    unset default (diag) return early and post nothing,
    per the knob's filed contract."""
    if getenv("MOJO_ENGINE_TELEMETRY") != "otel":
        return
    var tel = Telemetry(endpoint, service, version, "")
    if not tel.enabled:
        return
    tel.refusal(error_text, origin)
    tel.flush()
