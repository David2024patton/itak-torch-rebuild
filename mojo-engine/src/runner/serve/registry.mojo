# runner/serve/registry.mojo - the model registry
# reads: the /v1/models list body and the one-model
# detail body.

from serve.factsheet import fact_sheet, fact_sheet_json, scan_model_files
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
from runner.serve.state import ServeState

def _registry_json(st: ServeState) -> String:
    """GET /v1/models body: OpenAI-shaped data list PLUS the
    fact-sheet registry (the dashboard reads `models`)."""
    var out = String('{"object":"list","data":[{')
    out += '"id":"' + json_escape(st.model_name) + '"'
    out += ',"object":"model","created":0,"owned_by":"mojo-engine"}]'
    out += ',"models":['
    var first = True
    # The served model first, from its own file.
    try:
        var sheet = fact_sheet(st.config.model.model_path)
        out += fact_sheet_json(sheet, True)
        first = False
    except e:
        out += (
            '{"path":"'
            + json_escape(st.config.model.model_path)
            + '","error":"'
            + json_escape(String(e))
            + '"}'
        )
        first = False
    # Every other .gguf one level under the models directory.
    try:
        var files = scan_model_files(st.config.serve.models_dir)
        for i in range(len(files)):
            if files[i] == st.config.model.model_path:
                continue
            if not first:
                out += ","
            first = False
            try:
                var sheet2 = fact_sheet(files[i])
                out += fact_sheet_json(sheet2, False)
            except e:
                out += (
                    '{"path":"'
                    + json_escape(files[i])
                    + '","error":"'
                    + json_escape(String(e))
                    + '"}'
                )
    except e:
        out += (
            ',{"path":"'
            + json_escape(st.config.serve.models_dir)
            + '","error":"'
            + json_escape(String(e))
            + '"}'
        )
    out += "]}"
    return out


def _model_detail_json(st: ServeState, want_id: String) raises -> String:
    var candidates = List[String]()
    candidates.append(st.config.model.model_path)
    try:
        var files = scan_model_files(st.config.serve.models_dir)
        for i in range(len(files)):
            candidates.append(files[i])
    except e:
        # Cycle-2 fix G147: a scan failure is not "model not
        # found"; name it so the operator hunts a directory
        # problem, not a registration problem.
        raise Error(
            "serve_registry_scan_failed: cannot scan models dir '"
            + st.config.serve.models_dir
            + "': "
            + String(e)
        )
    for i in range(len(candidates)):
        if model_display_name(candidates[i]) == want_id:
            var sheet = fact_sheet(candidates[i])
            return fact_sheet_json(sheet, candidates[i] == st.config.model.model_path)
    raise Error(
        "serve_model_not_found: no model with id '"
        + want_id
        + "' in the registry"
    )
