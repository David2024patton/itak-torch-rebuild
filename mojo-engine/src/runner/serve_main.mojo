# serve_main.mojo - the Mojo-only API endpoint's accept loop
# (DESIGN.md step 7, decided 2026-11-08: the HTTP server
# lives inside the engine process, written in Mojo; no MAX
# Serve, no Go socket parity).
#
# Shape: load config, load the tokenizer, parse the served
# model's GGUF for its fact sheet + sha256 fingerprint,
# then accept one request per connection and dispatch. The
# model's lifetime is the MOJO_ENGINE_SERVE_MODEL_LIFETIME
# knob (cycle-2 fix G006): fresh_per_request (the standing
# default) builds the model fresh for every chat request
# (GPU when MOJO_ENGINE_GPU selects it, CPU otherwise - the
# same switch as generate_main); resident builds it ONCE
# here, beside the one-time Telemetry construction, and
# every request borrows the stored model:
#
#   GET  /health              engine/model/backend status
#   GET  /v1/models           registry: fact sheets for the
#                             served model + every .gguf in
#                             the models directory
#   GET  /v1/models/<id>      one fact sheet by id
#   POST /v1/chat/completions greedy completion through a
#                             manual generate() twin that
#                             splits prefill from decode for
#                             the telemetry (same picks, same
#                             seam), then records the run
#   POST /v1/attachments/text attachment text gate (stores
#                             nothing)
#   GET  /stats               serve counters
#   GET  /debug/log           the serve diag ring
#   GET  /openapi.json        the static contract
#   GET  /                    the testing chat dashboard
#   GET  /history             run history (disk, JSON lines;
#                             ?source= / ?model= filters)
#   GET  /history/export      run bundle (format_version 1,
#                             UNSIGNED in v1 - known limit)
#   GET  /leaderboard         measured rows per model +
#                             hardware + reference rows
#   POST /v1/runs/ingest      import a run bundle (every
#                             record validated by name)
#   GET  /mcp/tools           MCP-style bridge tool list
#   POST /mcp/call            invoke one bridge tool
#   POST /mcp                 JSON-RPC subset: initialize,
#                             tools/list, tools/call
#
# STATE BETWEEN REQUESTS: the model is stateful (its KV
# cache holds the conversation), and there is no reset verb
# on the ForwardModel seam. Under fresh_per_request every
# chat request rebuilds the model fresh (the Wave C runner's
# construction, about 32 s on the card for the GPU path):
# runs are independent and comparable, at the price of the
# rebuild. Under resident (G006) the startup-built model is
# borrowed per request and per-request state stays in the
# KV/session objects the generation drives; whether greedy
# outputs stay token-identical across requests on the
# resident model is the card serve bench's call, which is
# why fresh_per_request stays the default until that proof
# lands. The costs are stated here and in the bench note,
# not hidden.
#
# Every completed chat run that hits the endpoint is recorded
# when the history append succeeds (amendments); refused runs
# are not recorded:
# dashboard, CLI and MCP sources alike, tag carried in the
# request body ("source", default cli; the dashboard sends
# dashboard; the MCP bridge forces mcp). A failed history
# append never fails the request; it is logged to the ring.
#
# Diag seam: the serve layer emits its own seam lines
# (listen, request, refusal, generated) through log_debug
# AND into the /debug/log ring; engine-internal seam lines
# still go to stdout only (stated limit).
#
# Usage (from the mojo-engine/ directory):
#   mojo run -I src src/runner/serve_main.mojo
# Exit 0 on a clean shutdown (no shutdown verb in v1: the
# loop runs until killed), exit 2 with a REFUSAL line when
# startup refuses (bad config, bad model file, bind failure).
#
# SPLIT (modularity program, 2026-12-02): this file is
# now the thin entry facade. The feature sections live
# in the runner.serve package (helpers, state,
# generate_timed, chat, registry, mcp, dispatch),
# moved byte-for-byte; run() and main() stay here
# because `mojo run` addresses this file and main()
# must live in it. Every printed line, refusal, and
# span is unchanged.

from std.os import getenv
from std.sys import exit
from config import (
    ENGINE_VERSION,
    EngineConfig,
    SettingsWatch,
    emit_effective,
    knob_specs,
    load_env_view,
    parse_ipv4,
    plan_reload,
    telemetry_export_endpoint,
)
from telemetry import Telemetry, fnv1a64_hex, report_refusal_oneshot
from reasons import ledger_from_knobs, report_reason_oneshot
from diag import debug_value_enabled, log_debug
from serve.history import (
    file_sha256_hex,
)
from serve.http import (
    build_http_response,
)
from serve.server import (
    error_code_of,
    error_json,
    status_for_error_code,
)
from serve.socket import TcpListener, close_conn, read_request, send_all
from tokenizer.gguf_vocab import load_tokenizer_data
from tokenizer.tokenizer import Tokenizer
from runner.serve.helpers import _mkdirs
from runner.serve.generate_timed import ensure_resident_model
from runner.serve.state import ServeState
from runner.serve.dispatch import _dispatch

def run() raises:
    # The load steps run separately (the same three steps
    # EngineConfig.load() performs, in the same order) so
    # the runner holds the env view: the telemetry start
    # span reports every knob's source from it.
    var boot_view = load_env_view()
    var config = EngineConfig.load_from(boot_view)
    _ = emit_effective(config, boot_view)
    if config.spec.dflash or config.lookup.enabled:
        # Wave PL-SPEC, extended by Wave L1 to the lookup
        # flag: the serve path does not run the speculative
        # loop in this wave, for either draft source. Refuse
        # by name at startup rather than silently ignoring
        # the flag.
        raise Error(
            "spec_serve_unsupported: a speculative flag"
            " (MOJO_ENGINE_SPEC_DFLASH or"
            " MOJO_ENGINE_SPEC_LOOKUP) is set but the serve"
            " path has no speculative session in this wave;"
            " unset it to serve plainly"
        )
    _mkdirs(config.serve.history_dir)
    _ = log_debug(
        "serve",
        "loading tokenizer + fact sheet for " + config.model.model_path,
    )
    var data = load_tokenizer_data(config.model.model_path)
    _ = log_debug("serve", "tokenizer data loaded; building tokenizer")
    var tok = Tokenizer.build(data^)
    tok.merge_mode = config.tokenizer.merge
    _ = log_debug("serve", "tokenizer built")
    # Fingerprint the served model file (sha256 over its
    # bytes) so its run records are attributable.
    var fingerprint = String("")
    var fingerprint_note = String("")
    try:
        fingerprint = file_sha256_hex(config.model.model_path)
        _ = log_debug("serve", "model fingerprint sha256=" + fingerprint)
    except e:
        fingerprint_note = "sha256 failed at serve start: " + String(e)
        _ = log_debug("serve", "fingerprint failed: " + String(e))
    var st = ServeState(config^, tok^, fingerprint, fingerprint_note)
    var octets = parse_ipv4(st.config.serve.host)
    var listener = TcpListener.bind_listen(octets, st.config.serve.port)
    st.note(
        "serve.listen",
        "mojo-engine "
        + ENGINE_VERSION
        + " serving "
        + st.model_name
        + " on "
        + st.config.serve.host
        + ":"
        + String(st.config.serve.port)
        + " backend="
        + ("gpu" if st.gpu else "cpu")
        + " history_dir="
        + st.config.serve.history_dir,
    )
    print(
        "SERVING",
        st.model_name,
        "on",
        st.config.serve.host + ":" + String(st.config.serve.port),
        "backend=" + ("gpu" if st.gpu else "cpu"),
    )
    # The OTEL lane: the telemetry sink is built once, at
    # process start, from the loaded config (which now
    # lives inside the serve state). Disabled (the
    # default) it holds nothing and every call in the
    # accept loop below is a no-op.
    var tel = Telemetry(
        telemetry_export_endpoint(st.config.telemetry),
        "mojo-engine",
        ENGINE_VERSION,
        st.config.build_sha,
        st.config.telemetry.flush_mode == "deferred",
        batch_max_spans=st.config.telemetry.batch_max_spans,
        post_timeout_ms=st.config.telemetry.post_timeout_ms,
    )
    # Cycle-2 fix G006: under the resident lifetime the model
    # is built ONCE here, beside the telemetry construction,
    # and stored in ServeState for every request to borrow.
    if st.config.serve.model_lifetime == "resident":
        ensure_resident_model(st)
    # The reason ledger, built beside the sink from the
    # same boot config (MOJO_ENGINE_REASON_LEDGER, off
    # by default): the accept loop's refusal sites record
    # beside their tel.refusal calls, and every entry
    # mirrors to the diag seam as it lands, which is the
    # serve readback (the loop never ends, so there is
    # no end-of-run dump here).
    var ledger = ledger_from_knobs(st.config.reasons)
    if tel.enabled:
        var from_default = 0
        var from_file = 0
        var from_env = 0
        var specs = knob_specs()
        for i in range(len(specs)):
            var src = boot_view.source(specs[i].env_name)
            if src == "env":
                from_env += 1
            elif src == "file":
                from_file += 1
            else:
                from_default += 1
        tel.engine_start(
            fnv1a64_hex(st.config.model.model_path),
            st.config.model.context_len,
            len(specs),
            from_default,
            from_file,
            from_env,
            boot_view.source("MOJO_ENGINE_OTEL_ENDPOINT"),
            st.config.settings_file,
        )
        tel.flush()
    # Settings live reload (settings lane, 2026-11-30):
    # the watch polls the settings file the startup load
    # consulted; at each request boundary a moved stamp
    # loads a fully validated candidate and plans it
    # against the running config (behavior knobs apply,
    # memory knobs refuse by name with the running value
    # kept, an invalid candidate refuses whole). See
    # config/settings.mojo plan_reload.
    var settings_watch = SettingsWatch(st.config.settings_file)
    while True:
        var cfd = listener.accept_conn()
        # Cycle-2 fix G289: deferred telemetry POSTs happen
        # here, at a request boundary, never inside a
        # request's own handling.
        if tel.enabled:
            tel.drain()
        if settings_watch.changed():
            try:
                var view = load_env_view()
                var candidate = EngineConfig.load_from(view)
                var plan = plan_reload(st.config, candidate)
                for i in range(len(plan.lines)):
                    st.note("settings.reload", plan.lines[i])
                if plan.applied + plan.refused > 0:
                    st.note(
                        "settings.reload",
                        "settings_reload_summary applied="
                        + String(plan.applied)
                        + " refused="
                        + String(plan.refused),
                    )
                st.config = plan.config.copy()
                # Cycle-3 fix G161 (S1-47): the tokenizer's
                # merge_mode is a field on the already-built
                # Tokenizer, assigned once at boot; a reload
                # that reports TOKENIZER_MERGE applied must
                # re-assign it or the running tokenizer
                # keeps the old loop.
                st.tok.merge_mode = st.config.tokenizer.merge
            except e:
                st.note(
                    "settings.reload",
                    "settings_reload_refused error=" + String(e),
                )
                tel.refusal(String(e), "serve.settings_reload")
                tel.flush()
                ledger.record_refusal("serve.settings_reload", String(e))
        try:
            var raw = read_request(
                cfd,
                st.config.serve.max_body_bytes,
                st.config.serve.request_timeout_ms,
                st.config.serve.read_mode,
            )
            var response = _dispatch(st, raw)
            send_all(cfd, response)
            if tel.enabled:
                var method = String("")
                var req_path = String("")
                var sp1 = raw.find(" ")
                if sp1 > 0:
                    method = String(raw[byte=0:sp1])
                    var rest = String(raw[byte=sp1 + 1 : raw.byte_length()])
                    var sp2 = rest.find(" ")
                    if sp2 > 0:
                        req_path = String(rest[byte=0:sp2])
                    else:
                        req_path = rest
                tel.serve_request(method, req_path, response.byte_length())
                # Cycle-2 fix G099: flush on the success path
                # too - a killed server (the documented way
                # it ends) must not lose every serve.request
                # span since the last batch of 32.
                tel.flush()
        except e:
            st.note("serve.refusal", "connection: " + String(e))
            tel.refusal(String(e), "serve.connection")
            tel.flush()
            ledger.record_refusal("serve.connection", String(e))
            try:
                # Cycle-3 fix G163 (S1-49): the shared
                # mapping, so an oversized body raised by
                # read_request answers 413 here too, not a
                # flattened 400.
                send_all(
                    cfd,
                    build_http_response(
                        status_for_error_code(error_code_of(String(e)), 400),
                        "application/json",
                        error_json(error_code_of(String(e)), String(e)),
                    ),
                )
            except:
                pass
        close_conn(cfd)


def main():
    try:
        run()
    except e:
        # A startup refusal (config load, the spec-flag
        # refusal, a bind failure) still reaches the
        # collector through the one-shot path, which reads
        # the endpoint from the raw environment.
        report_refusal_oneshot(
            getenv("MOJO_ENGINE_OTEL_ENDPOINT"),
            "mojo-engine",
            ENGINE_VERSION,
            String(e),
            "serve_main",
        )
        report_reason_oneshot(String(e), "serve_main")
        print("REFUSAL", e)
        exit(2)
