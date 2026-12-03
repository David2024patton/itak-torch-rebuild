# runner/serve/mcp.mojo - the MCP bridge: result
# wrapping, tool dispatch, the /mcp/call shape, and the
# /mcp JSON-RPC subset.

from config import (
    ENGINE_VERSION,
    EngineConfig,
    SettingsWatch,
    emit_effective,
    knob_specs,
    load_env_view,
    parse_ipv4,
    plan_reload,
)
from serve.history import (
    DEBUG_LEVEL_TRACE,
    MIB_BYTES,
    ZERO_RECORD_HASH,
    RunRecord,
    append_record,
    bundle_json,
    compute_record_sha256,
    effective_bandwidth_gbps,
    file_sha256_hex,
    history_json,
    ids_csv,
    leaderboard_json,
    load_records,
    parse_bundle,
    parse_run_record,
    record_chain_valid,
    utc_now_seconds,
)
from serve.json import (
    has_json_key,
    json_escape,
    json_int_field,
    json_raw_field,
    json_string_field,
)
from serve.server import (
    attachment_result_json,
    chat_response_json,
    effective_prompt,
    error_code_of,
    error_json,
    health_json,
    ingest_result_json,
    mcp_tools_json,
    model_display_name,
    parse_attachment_request,
    parse_chat_request,
)
from runner.serve.chat import _do_chat
from runner.serve.state import ServeState

def _mcp_result_json(tool: String, result_body: String) -> String:
    var out = String("{")
    out += '"tool":"' + json_escape(tool) + '"'
    out += ',"result":' + result_body
    out += "}"
    return out


def _mcp_dispatch(
    mut st: ServeState, tool: String, body: String
) raises -> String:
    """The bridge's tool dispatch: same handlers as the HTTP
    endpoints; chat runs carry source mcp into history."""
    if tool == "health":
        return _mcp_result_json(
            tool, health_json(st.config.model.model_path, True, st.gpu)
        )
    if tool == "stats":
        return _mcp_result_json(tool, st.stats.to_json())
    if tool == "debug_log":
        return _mcp_result_json(tool, st.ring.to_json())
    if tool == "history":
        var records = load_records(st.config.serve.history_dir)
        return _mcp_result_json(
            tool, history_json(records, String(""), String(""))
        )
    if tool == "leaderboard":
        var records2 = load_records(st.config.serve.history_dir)
        return _mcp_result_json(tool, leaderboard_json(records2))
    if tool == "chat":
        return _mcp_result_json(tool, _do_chat(st, body, String("mcp")))
    raise Error(
        "serve_mcp_unknown_tool: no tool named '"
        + tool
        + "' (chat, health, stats, debug_log, history, leaderboard)"
    )


def _mcp_call(mut st: ServeState, body: String) raises -> String:
    """POST /mcp/call body: {"tool": name, "arguments": {...}}
    or {"tool": name, "input": {...}}; the chat tool takes
    the chat body itself as its arguments."""
    var tool = json_string_field(body, "tool")
    var args = json_raw_field(body, "arguments")
    if args == "":
        args = json_raw_field(body, "input")
    if args == "":
        args = String("{}")
    return _mcp_dispatch(st, tool, args)


def _jsonrpc(mut st: ServeState, body: String) raises -> String:
    """The /mcp JSON-RPC subset: initialize, tools/list,
    tools/call. Notifications (no id) answer 200 with an
    empty object. Anything else refuses serve_mcp_method by
    name - the subset is stated, not implied."""
    var method = json_string_field(body, "method")
    var id_raw = json_raw_field(body, "id")
    if method == "initialize":
        var out = String("{")
        out += '"jsonrpc":"2.0","id":' + (id_raw if id_raw != "" else "null")
        out += ',"result":{"protocolVersion":"2024-11-05"'
        out += ',"capabilities":{"tools":{}}'
        out += ',"serverInfo":{"name":"mojo-engine","version":"'
        out += ENGINE_VERSION + '"}}}'
        return out
    if method == "tools/list":
        var tools = mcp_tools_json()
        var out2 = String("{")
        out2 += '"jsonrpc":"2.0","id":' + (id_raw if id_raw != "" else "null")
        out2 += ',"result":' + tools + "}"
        return out2
    if method == "tools/call":
        var params = json_raw_field(body, "params")
        var name = json_string_field(params, "name")
        var args = json_raw_field(params, "arguments")
        if args == "":
            args = String("{}")
        var result = _mcp_dispatch(st, name, args)
        var out3 = String("{")
        out3 += '"jsonrpc":"2.0","id":' + (id_raw if id_raw != "" else "null")
        out3 += ',"result":{"content":[{"type":"text","text":'
        out3 += '"' + json_escape(result) + '"}]'
        out3 += ',"isError":false}}'
        return out3
    if id_raw == "":
        return String("{}")
    raise Error(
        "serve_mcp_method: JSON-RPC method '"
        + method
        + "' is not in the v1 subset (initialize, tools/list, tools/call)"
    )
