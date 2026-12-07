# runner/serve/dispatch.mojo - the HTTP dispatch:
# one raw request routed to its full response, the
# health body's serve-field splice, and run-bundle
# ingest.

from serve.dashboard import dashboard_html
from serve.history import (
    ZERO_RECORD_HASH,
    append_record,
    bundle_json,
    history_json,
    leaderboard_json,
    parse_bundle,
    parse_run_record,
    record_chain_valid,
)
from serve.http import (
    ROUTE_ATTACHMENT,
    ROUTE_CHAT,
    ROUTE_DASHBOARD,
    ROUTE_DEBUG_LOG,
    ROUTE_HEALTH,
    ROUTE_HISTORY,
    ROUTE_HISTORY_EXPORT,
    ROUTE_LEADERBOARD,
    ROUTE_MCP,
    ROUTE_MCP_CALL,
    ROUTE_MCP_TOOLS,
    ROUTE_METHOD_NOT_ALLOWED,
    ROUTE_MODEL_DETAIL,
    ROUTE_MODELS,
    ROUTE_OPENAPI,
    ROUTE_RUNS_INGEST,
    ROUTE_STATS,
    build_http_response,
    parse_http_request,
    query_param,
    route_request,
)
from serve.json import (
    json_escape,
)
from serve.openapi import openapi_json
from serve.server import (
    attachment_result_json,
    error_code_of,
    error_json,
    health_json,
    ingest_result_json,
    mcp_tools_json,
    parse_attachment_request,
)
from runner.serve.chat import _do_chat
from runner.serve.mcp import _jsonrpc, _mcp_call
from runner.serve.registry import _model_detail_json, _registry_json
from runner.serve.history_cache import history_records, history_refresh
from runner.serve.state import ServeState

def _dispatch(mut st: ServeState, raw: String) -> String:
    """Route one raw request to its full HTTP response."""
    var status = 200
    var ctype = String("application/json")
    var body = String("")
    try:
        var req = parse_http_request(raw)
        st.stats.note_request()
        var route = route_request(req.method, req.path)
        if route == ROUTE_HEALTH:
            body = health_json(st.config.model.model_path, True, st.gpu, st.config.serve.attach_warn_tokens)
            body = _with_serve_fields(body, st)
        elif route == ROUTE_MODELS:
            body = _registry_json(st)
        elif route == ROUTE_MODEL_DETAIL:
            var want = String(req.path[byte = 11 : req.path.byte_length()])
            body = _model_detail_json(st, want)
        elif route == ROUTE_STATS:
            body = st.stats.to_json()
        elif route == ROUTE_OPENAPI:
            body = openapi_json(st.model_name)
        elif route == ROUTE_DASHBOARD:
            ctype = "text/html; charset=utf-8"
            body = dashboard_html(
                st.model_name,
                st.config.serve.attach_warn_tokens,
                st.config.serve.max_context_bytes,
                st.config.serve.default_max_tokens,
                st.config.serve.max_tokens,
            )
        elif route == ROUTE_DEBUG_LOG:
            body = st.ring.to_json()
        elif route == ROUTE_HISTORY:
            var records = history_records(st)
            body = history_json(
                records,
                query_param(req.query, "source"),
                query_param(req.query, "model"),
            )
        elif route == ROUTE_HISTORY_EXPORT:
            var records2 = history_records(st)
            body = bundle_json(records2, st.config.serve.backend_target)
        elif route == ROUTE_LEADERBOARD:
            var records3 = history_records(st)
            body = leaderboard_json(records3)
        elif route == ROUTE_RUNS_INGEST:
            body = _do_ingest(st, req.body)
        elif route == ROUTE_ATTACHMENT:
            var parsed = parse_attachment_request(
                req.body, st.config.serve.max_context_bytes
            )
            body = attachment_result_json(parsed[0], parsed[1])
            st.note("serve.attachment", "validated " + parsed[0])
        elif route == ROUTE_CHAT:
            body = _do_chat(st, req.body, String(""))
        elif route == ROUTE_MCP_TOOLS:
            body = mcp_tools_json()
        elif route == ROUTE_MCP_CALL:
            body = _mcp_call(st, req.body)
        elif route == ROUTE_MCP:
            body = _jsonrpc(st, req.body)
        elif route == ROUTE_METHOD_NOT_ALLOWED:
            status = 405
            body = error_json(
                "serve_method_not_allowed",
                req.method + " is not allowed on " + req.path,
            )
        else:
            status = 404
            body = error_json(
                "serve_route_not_found", "no route for " + req.path
            )
        if status != 200:
            st.stats.note_error()
            st.note(
                "serve.refusal",
                req.method + " " + req.path + " -> " + String(status),
            )
        else:
            st.note(
                "serve.request",
                req.method + " " + req.path + " -> 200",
            )
    except e:
        var msg = String(e)
        var code = error_code_of(msg)
        status = 422
        if code == "serve_body_too_large":
            status = 413
        elif code == "serve_http_bad_request":
            status = 400
        elif code == "serve_model_not_found":
            status = 404
        elif code == "serve_ingest_bad_bundle":
            status = 400
        st.stats.note_error()
        st.note("serve.refusal", code + ": " + msg)
        body = error_json(code, msg)
    return build_http_response(status, ctype, body)


def _with_serve_fields(body: String, st: ServeState) -> String:
    """Health carries the bench's published knobs the
    dashboard needs (context cap, backend target, sampler
    object form; the attach warn threshold is health_json's
    own field, not spliced here)."""
    var extra = String("")
    extra += (
        ',"backend_target":"'
        + json_escape(st.config.serve.backend_target)
        + '"'
    )
    # Cycle-3 fix G156 (S1-42): attach_warn_tokens is NOT
    # spliced here; health_json is its single emitter, and
    # the splice used to append a second copy, putting a
    # duplicate key in the /health body.
    extra += ',"max_context_bytes":' + String(st.config.serve.max_context_bytes)
    extra += ',"history_dir":"' + json_escape(st.config.serve.history_dir) + '"'
    # Splice before the closing brace of the health body.
    var trimmed = String(body[byte = 0 : body.byte_length() - 1])
    return trimmed + extra + "}"


def _check_ids_csv(csv: String, vocab: Int, idx: Int, field: String) raises:
    """Cycle-1 fix L30: every ingested token id must
    name a row of the loaded vocabulary; an out-of-range
    id refuses the record by name instead of being
    stored and interpolated raw into later JSON."""
    if csv == "":
        return
    var bytes = csv.as_bytes()
    var n = len(bytes)
    var i = 0
    while i < n:
        var neg = False
        if bytes[i] == UInt8(45):
            neg = True
            i += 1
        var value = 0
        var digits = 0
        while i < n and bytes[i] != UInt8(44):
            var c = bytes[i]
            if c < UInt8(48) or c > UInt8(57):
                raise Error(
                    "serve_ingest_bad_record: record "
                    + String(idx)
                    + " has a non-numeric token id in "
                    + field
                )
            value = value * 10 + Int(c) - 48
            digits += 1
            # Cycle-2 fix G211: a digit run longer than 10
            # characters can overflow the Int accumulation
            # before the vocab range check ever sees it;
            # refuse it with the existing bad-token error.
            if digits > 10:
                raise Error(
                    "serve_token_out_of_range: record "
                    + String(idx)
                    + " "
                    + field
                    + " carries a token id longer than 10 digits"
                )
            i += 1
        if neg:
            value = -value
        if digits == 0 or value < 0 or value >= vocab:
            raise Error(
                "serve_token_out_of_range: record "
                + String(idx)
                + " "
                + field
                + " carries token id "
                + String(value)
                + " outside the loaded vocabulary 0.."
                + String(vocab)
            )
        i += 1


def _do_ingest(mut st: ServeState, body: String) raises -> String:
    var records_raw = parse_bundle(body)
    var accepted = 0
    var rejected = 0
    var names = List[String]()
    for i in range(len(records_raw)):
        try:
            var rec = parse_run_record(records_raw[i], i)
            _check_ids_csv(
                rec.prompt_ids_csv, st.tok.vocab_size(), i, "prompt_token_ids"
            )
            _check_ids_csv(
                rec.generated_ids_csv,
                st.tok.vocab_size(),
                i,
                "generated_token_ids",
            )
            # Chain verification before acceptance (gate 3):
            # a record carrying a hash whose inputs do not
            # recompute is refused BY NAME and never stored.
            # Pre-chain records (no hash) land as before and
            # read back as unverifiable_pre_chain.
            if rec.record_sha256 != "" and not record_chain_valid(rec):
                raise Error(
                    "serve_ingest_tampered_record: record "
                    + String(i)
                    + " carries a record_sha256 that does not"
                    + " recompute from its chain inputs"
                )
            # Cycle-3 fix G157 (S1-43): the record's prev
            # link must continue THIS server's chain: the
            # current head, or the genesis hash when the
            # bundle starts a chain. Anything else would
            # fork the chain and make the server's own
            # verifier call the result tampered.
            if (
                rec.record_sha256 != ""
                and rec.prev_record_sha256 != st.last_record_sha
                and rec.prev_record_sha256 != String(ZERO_RECORD_HASH)
            ):
                raise Error(
                    "serve_ingest_chain_break: record "
                    + String(i)
                    + " prev_record_sha256 does not continue"
                    + " the server's record chain head"
                )
            var landed_sha = rec.record_sha256.copy()
            append_record(st.config.serve.history_dir, rec^)
            if landed_sha != "":
                # Advance the chain head per chained
                # record, in bundle order; pre-chain
                # records (empty sha) never move it.
                st.last_record_sha = landed_sha
            accepted += 1
        except e:
            rejected += 1
            names.append(String(e))
    if accepted > 0:
        history_refresh(st)
    st.note(
        "serve.ingest",
        "accepted=" + String(accepted) + " rejected=" + String(rejected),
    )
    return ingest_result_json(accepted, rejected, names)
