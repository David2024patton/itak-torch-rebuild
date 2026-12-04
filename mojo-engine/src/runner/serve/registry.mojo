# runner/serve/registry.mojo - the model registry
# reads: the /v1/models list body and the one-model
# detail body.

from serve.factsheet import fact_sheet, fact_sheet_json, scan_model_files
from serve.json import (
    json_escape,
)
from serve.server import (
    model_display_name,
)
from config import settings_stat
from runner.serve.state import ServeState


def _reg_stamp_fresh(st: ServeState) -> Bool:
    """True when the models directory's stat stamp still
    matches the stamp the registry cache was computed
    under (cycle-2 fix G199)."""
    var stamp = settings_stat(st.config.serve.models_dir)
    return (
        stamp[0] == st.reg_stamp_exists
        and stamp[1] == st.reg_stamp_mtime_sec
        and stamp[2] == st.reg_stamp_mtime_nsec
    )


def _reg_store_stamp(mut st: ServeState):
    var stamp = settings_stat(st.config.serve.models_dir)
    st.reg_stamp_exists = stamp[0]
    st.reg_stamp_mtime_sec = stamp[1]
    st.reg_stamp_mtime_nsec = stamp[2]
    st.reg_detail_ids = List[String]()
    st.reg_detail_bodies = List[String]()


def _registry_json(mut st: ServeState) -> String:
    # Cycle-2 fix G199: in cached mode the computed body is
    # served until the models directory's stamp moves; a
    # file added between requests changes the stamp and
    # appears without a restart.
    if st.config.serve.registry_cache == "cached" and st.reg_cache_valid:
        if _reg_stamp_fresh(st):
            return st.reg_cache_body
    var body = _registry_json_uncached(st)
    if st.config.serve.registry_cache == "cached":
        st.reg_cache_body = body
        st.reg_cache_valid = True
        _reg_store_stamp(st)
    return body


def _registry_json_uncached(st: ServeState) -> String:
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


def _model_detail_json(
    mut st: ServeState, want_id: String
) raises -> String:
    # Cycle-2 fix G199: in cached mode a computed detail
    # body is served while the models directory's stamp
    # holds (the per-file error object shape is computed by
    # the uncached path and cached as-is).
    if st.config.serve.registry_cache == "cached" and st.reg_cache_valid:
        if _reg_stamp_fresh(st):
            for i in range(len(st.reg_detail_ids)):
                if st.reg_detail_ids[i] == want_id:
                    return st.reg_detail_bodies[i]
        else:
            _ = _registry_json(st)
            for i in range(len(st.reg_detail_ids)):
                if st.reg_detail_ids[i] == want_id:
                    return st.reg_detail_bodies[i]
    var body = _model_detail_json_uncached(st, want_id)
    if st.config.serve.registry_cache == "cached" and st.reg_cache_valid:
        st.reg_detail_ids.append(want_id)
        st.reg_detail_bodies.append(body)
    return body


def _model_detail_json_uncached(
    st: ServeState, want_id: String
) raises -> String:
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
