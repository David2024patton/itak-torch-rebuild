# test_serve.mojo - the serve layer's suite (step 7 +
# amendments 2026-11-08): JSON reader/writer, HTTP parse +
# routing, chat parse with the greedy lock, stats + ring,
# the OpenAPI/route-table step check, the run-record schema
# (bucket rule, round trip, ingest validation by name), the
# bundle envelope, history filtering, the leaderboard shape
# (measured rows per model + hardware, reference rows marked
# and separate), and the fact sheet over the tiny fixture.
# All pure: no sockets, no model; the only files are the tiny
# fixture GGUF under tests/fixtures/ and two throwaway hash
# inputs the SHA file test writes under /tmp.

from std.testing import TestSuite, assert_true, assert_false, assert_equal

from gguf.loader import parse_gguf
from config import (
    DEFAULT_GPU_PEAK_BANDWIDTH_GBPS,
    parse_gpu_peak_bandwidth_gbps,
)
from serve.dashboard import dashboard_html
from serve.factsheet import (
    compute_split,
    fact_sheet,
    fact_sheet_json,
    model_id_of,
)
from serve.history import (
    ZERO_RECORD_HASH,
    RunRecord,
    bundle_json,
    chain_statuses,
    compute_record_sha256,
    effective_bandwidth_gbps,
    file_sha256_hex,
    history_json,
    ids_csv,
    leaderboard_json,
    load_records,
    parse_bundle,
    parse_run_record,
    prompt_bucket_of,
    record_chain_valid,
    reference_rows,
    sha256_hex_of_bytes,
    valid_debug_level,
)
from serve.http import (
    ROUTE_CHAT,
    ROUTE_HISTORY,
    ROUTE_LEADERBOARD,
    ROUTE_METHOD_NOT_ALLOWED,
    ROUTE_MODEL_DETAIL,
    ROUTE_NOT_FOUND,
    ROUTE_RUNS_INGEST,
    build_http_response,
    parse_http_request,
    query_param,
    route_request,
)
from serve.json import (
    has_json_key,
    json_bool_field,
    json_escape,
    json_float_field,
    json_int_field,
    json_raw_field,
    json_string_array_field,
    json_string_field,
    parse_json_string_at,
    split_json_array,
)
from serve.openapi import openapi_json
from serve.server import (
    chat_response_json,
    error_code_of,
    health_json,
    mcp_tools_json,
    model_display_name,
    parse_attachment_request,
    parse_chat_request,
)
from serve.stats import DebugRing, ServeStats

comptime TINY_FIXTURE = "tests/fixtures/tiny.gguf"


def _refusal_name(body: String) -> String:
    """Run parse_chat_request expecting a refusal; return its
    name (the token before the first ':')."""
    try:
        _ = parse_chat_request(body, 64, 512, 32768)
    except e:
        return error_code_of(String(e))
    return String("NO_REFUSAL")


# -- json.mojo ---------------------------------------------------------------


def test_json_escape_and_parse() raises:
    assert_equal(json_escape('a"b\\c\nd'), 'a\\"b\\\\c\\nd')
    var parsed = parse_json_string_at('"hi \\u0041\\uD83D\\uDE00"', 0)
    assert_equal(parsed[0], "hi A\U0001F600")
    var fields = '{"prompt": "x", "max_tokens": 7, "t": 0.5}'
    assert_equal(json_string_field(fields, "prompt"), "x")
    assert_true(abs(json_float_field(fields, "t", 0.0) - 0.5) < 1e-9)
    var arr = json_string_array_field('{"a":["x","y"]}', "a")
    assert_equal(len(arr), 2)
    assert_equal(arr[1], "y")


def _string_parse_refusal(text: String) -> String:
    try:
        _ = parse_json_string_at(text, 0)
    except e:
        return error_code_of(String(e))
    return String("NO_REFUSAL")


def test_json_unpaired_surrogate() raises:
    # G467: unpaired surrogates refuse serve_bad_json; the
    # valid pair still decodes to the single astral codepoint.
    assert_equal(_string_parse_refusal('"\\ud800x"'), "serve_bad_json")
    assert_equal(_string_parse_refusal('"\\udc00"'), "serve_bad_json")
    var ok = parse_json_string_at('"\\ud83d\\ude00"', 0)
    assert_equal(ok[0], "\U0001F600")


def _bool_parse_refusal(body: String) -> String:
    try:
        _ = json_bool_field(body, "a", False)
    except e:
        return error_code_of(String(e))
    return String("NO_REFUSAL")


def test_json_bool_terminator() raises:
    # G332: "truex" / "falsey" refuse; legal terminators parse.
    assert_equal(_bool_parse_refusal('{"a":truex}'), "serve_bad_json")
    assert_equal(_bool_parse_refusal('{"a":falsey}'), "serve_bad_json")
    assert_true(json_bool_field('{"a":true}', "a", False))
    assert_true(json_bool_field('{"a":true }', "a", False))
    assert_false(json_bool_field('{"a":false,', "a", True))
    assert_false(json_bool_field('{"a":false]', "a", True))
    assert_true(json_bool_field('{"a":true', "a", False))


def test_json_top_level_depth() raises:
    # G031: a nested field must not shadow or impersonate a
    # top-level field of the same name.
    assert_false(has_json_key('{"a":{"temperature":0.7}}', "temperature"))
    assert_equal(
        json_int_field('{"metadata":{"max_tokens":5},"max_tokens":4096}', "max_tokens", 0),
        4096,
    )
    assert_equal(
        json_int_field('{"a":{"max_tokens":1},"max_tokens":64}', "max_tokens", 0),
        64,
    )
    # A sub-object extracted whole keeps its own root at depth 1.
    var samp = json_raw_field('{"sampler":{"name":"greedy"}}', "sampler")
    assert_equal(json_string_field(samp, "name"), "greedy")


def _split_refusal(raw: String) -> String:
    try:
        _ = split_json_array(raw)
    except e:
        return error_code_of(String(e))
    return String("NO_REFUSAL")


def test_split_json_array() raises:
    var parts = split_json_array('[{"a":1},{"b":[2,3]}, 7, "x]y"]')
    assert_equal(len(parts), 4)
    assert_equal(parts[3], '"x]y"')
    var empty = split_json_array(" [ ] ")
    assert_equal(len(empty), 0)
    # G266: a trailing comma refuses instead of inventing an
    # empty element; a comma inside a string element is fine.
    assert_equal(_split_refusal("[1,]"), "serve_bad_json")
    assert_equal(_split_refusal('["a", ]'), "serve_bad_json")
    var comma_str = split_json_array('["a,"]')
    assert_equal(len(comma_str), 1)


# -- http.mojo ---------------------------------------------------------------


def test_http_parse_and_query() raises:
    var raw = (
        "GET /history?source=mcp&model=foo HTTP/1.1\r\nHost: x\r\n\r\n"
    )
    var req = parse_http_request(raw)
    assert_equal(req.method, "GET")
    assert_equal(req.path, "/history")
    assert_equal(query_param(req.query, "source"), "mcp")
    assert_equal(query_param(req.query, "model"), "foo")
    assert_equal(query_param(req.query, "absent"), "")
    var resp = build_http_response(200, "application/json", "{}")
    assert_true(resp.startswith("HTTP/1.1 200 OK"))


def test_http_body_bounded_to_content_length() raises:
    # G242: bytes past Content-Length are not part of the
    # body and cannot supply or trip request fields.
    var body_text = '{"prompt":"hi"}'
    var raw = (
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "
        + String(body_text.byte_length())
        + "\r\n\r\n"
        + body_text
        + '{"temperature":2}'
    )
    var req = parse_http_request(raw)
    assert_equal(req.body, body_text)
    var chat = parse_chat_request(req.body, 64, 512, 32768)
    assert_equal(chat.prompt_text, "hi")


def test_routing() raises:
    assert_equal(route_request("POST", "/v1/chat/completions"), ROUTE_CHAT)
    assert_equal(route_request("GET", "/history"), ROUTE_HISTORY)
    assert_equal(route_request("GET", "/leaderboard"), ROUTE_LEADERBOARD)
    assert_equal(route_request("POST", "/v1/runs/ingest"), ROUTE_RUNS_INGEST)
    assert_equal(route_request("GET", "/v1/models/abc"), ROUTE_MODEL_DETAIL)
    assert_equal(
        route_request("DELETE", "/health"), ROUTE_METHOD_NOT_ALLOWED
    )
    assert_equal(route_request("GET", "/nope"), ROUTE_NOT_FOUND)


def test_openapi_covers_routes() raises:
    var spec = openapi_json("SomeModel")
    for path in [
        "/health",
        "/v1/models",
        "/v1/models/{id}",
        "/v1/chat/completions",
        "/v1/attachments/text",
        "/stats",
        "/debug/log",
        "/openapi.json",
        "/",
        "/mcp/tools",
        "/mcp/call",
        "/mcp",
        "/history",
        "/history/export",
        "/v1/runs/ingest",
        "/leaderboard",
    ]:
        assert_true(spec.find(path) != -1)
    # G240: each listed path must also actually route with
    # its documented method (the reverse direction the old
    # substring-only check never made).
    var documented = List[Tuple[String, String]]()
    documented.append(("GET", "/health"))
    documented.append(("GET", "/v1/models"))
    documented.append(("POST", "/v1/chat/completions"))
    documented.append(("POST", "/v1/attachments/text"))
    documented.append(("GET", "/stats"))
    documented.append(("GET", "/debug/log"))
    documented.append(("GET", "/openapi.json"))
    documented.append(("GET", "/"))
    documented.append(("GET", "/mcp/tools"))
    documented.append(("POST", "/mcp/call"))
    documented.append(("POST", "/mcp"))
    documented.append(("GET", "/history"))
    documented.append(("GET", "/history/export"))
    documented.append(("POST", "/v1/runs/ingest"))
    documented.append(("GET", "/leaderboard"))
    for i in range(len(documented)):
        assert_true(
            route_request(documented[i][0], documented[i][1]) != ROUTE_NOT_FOUND
        )
    assert_equal(route_request("GET", "/v1/models/x"), ROUTE_MODEL_DETAIL)


# -- server.mojo: chat parse + greedy lock -----------------------------------


def test_chat_content_scoped_to_messages() raises:
    # G218: a "content" key outside the messages array must
    # not leak into the prompt.
    var req = parse_chat_request(
        '{"messages":[{"role":"user","content":"hello"}],'
        '"context_text":"x","extra":{"content":"INJECTED"}}',
        64,
        512,
        32768,
    )
    assert_equal(req.prompt_text, "hello")


def test_chat_image_content_part_refused() raises:
    # G066: an image carried as a typed content part refuses
    # vision_not_ready, like the top-level shapes.
    assert_equal(
        _refusal_name(
            '{"messages":[{"role":"user","content":['
            '{"type":"text","text":"hi"},'
            '{"type":"image_url","image_url":{"url":"data:.."}}]}]}'
        ),
        "vision_not_ready",
    )
    assert_equal(
        _refusal_name(
            '{"messages":[{"role":"user","content":['
            '{"type":"image","source":{}}]}]}'
        ),
        "vision_not_ready",
    )
    # Text-only content parts still parse.
    var req = parse_chat_request(
        '{"messages":[{"role":"user","content":"hello"}]}', 64, 512, 32768
    )
    assert_equal(req.prompt_text, "hello")


def test_chat_parse_shapes() raises:
    var a = parse_chat_request('{"prompt":"hello"}', 64, 512, 32768)
    assert_equal(a.prompt_text, "hello")
    assert_equal(a.max_tokens, 64)
    assert_equal(a.source, "cli")
    var b = parse_chat_request(
        '{"messages":[{"role":"user","content":"one"},'
        '{"role":"user","content":"two"}],"max_tokens":9,'
        '"source":"dashboard","attachments":["a.txt"],'
        '"quality_verdict":"golden PASS"}',
        64,
        512,
        32768,
    )
    assert_equal(b.prompt_text, "one\ntwo")
    assert_equal(b.max_tokens, 9)
    assert_equal(b.source, "dashboard")
    assert_equal(len(b.attachments), 1)
    assert_equal(b.quality_verdict, "golden PASS")


def test_greedy_lock() raises:
    # temperature 0.0 is the lock's own value: accepted.
    var ok = parse_chat_request(
        '{"prompt":"x","temperature":0.0}', 64, 512, 32768
    )
    assert_equal(ok.prompt_text, "x")
    # The integer form 0 is the same zero (David's
    # clarification, 2026-11-08): standard OpenAI clients and
    # the MCP bridge may send either JSON form; both accepted.
    var ok_int = parse_chat_request(
        '{"prompt":"x","temperature":0}', 64, 512, 32768
    )
    assert_equal(ok_int.prompt_text, "x")
    assert_equal(
        _refusal_name('{"prompt":"x","temperature":0.7}'),
        "serve_sampler_not_available",
    )
    assert_equal(
        _refusal_name('{"prompt":"x","top_k":40}'),
        "serve_sampler_not_available",
    )
    assert_equal(
        _refusal_name('{"prompt":"x","top_p":0.9}'),
        "serve_sampler_not_available",
    )
    assert_equal(
        _refusal_name('{"prompt":"x","seed":42}'),
        "serve_sampler_not_available",
    )


def test_debug_level_parse() raises:
    # Absent means benchmark, the default.
    var a = parse_chat_request('{"prompt":"x"}', 64, 512, 32768)
    assert_equal(a.debug_level, "benchmark")
    var b = parse_chat_request(
        '{"prompt":"x","debug_level":"profile"}', 64, 512, 32768
    )
    assert_equal(b.debug_level, "profile")
    var c = parse_chat_request(
        '{"prompt":"x","debug_level":"trace"}', 64, 512, 32768
    )
    assert_equal(c.debug_level, "trace")
    # Unknown values refuse BY NAME, never coerced.
    assert_equal(
        _refusal_name('{"prompt":"x","debug_level":"verbose"}'),
        "serve_bad_debug_level",
    )
    assert_true(valid_debug_level("benchmark"))
    assert_true(valid_debug_level("profile"))
    assert_true(valid_debug_level("trace"))
    assert_false(valid_debug_level(""))


def test_chat_refusals_by_name() raises:
    assert_equal(
        _refusal_name('{"prompt":"x","image":"data:..."}'),
        "vision_not_ready",
    )
    assert_equal(_refusal_name('{"max_tokens":3}'), "serve_missing_field")
    assert_equal(_refusal_name('{"prompt":""}'), "serve_empty_prompt")
    assert_equal(
        _refusal_name('{"prompt":"x","max_tokens":9999}'),
        "serve_max_tokens_exceeded",
    )
    assert_equal(
        _refusal_name('{"prompt":"x","source":"smoke-signal"}'),
        "serve_bad_json",
    )
    assert_equal(
        _refusal_name(
            '{"prompt":"x","context_text":"' + "a" * 40000 + '"}'
        ),
        "serve_context_too_large",
    )


def test_response_and_health_shapes() raises:
    var h = health_json("/tmp/Some-Model.gguf", True, True, 4096)
    # G175: /health publishes the configured attach warn
    # threshold the dashboard refresh reads.
    assert_true(h.find('"attach_warn_tokens":4096') != -1)
    assert_true(h.find('"sampler":{"name":"greedy","temperature":0.0') != -1)
    assert_true(h.find('"backend":"gpu"') != -1)
    var r = chat_response_json(
        "chatcmpl-mojo-1", 1700000000, "M", " Paris.", "stop", 6, 4, 2000, 900,
        900_000_000, 3.5,
    )
    # G295: with prefill_ms truncated to 0 the ns figure
    # still yields the true rate (6 tokens / 0.4 ms).
    var fast = chat_response_json(
        "chatcmpl-mojo-2", 1700000000, "M", " x", "stop", 6, 1, 1, 0, 400_000,
        3.5,
    )
    assert_true(fast.find('"prefill_tok_s":15000.0') != -1)
    assert_true(r.find('"prefill_ms":900') != -1)
    assert_true(r.find('"ttft_ms":null') != -1)
    assert_true(r.find('"temperature":0.0') != -1)
    assert_true(r.find('"debug_level":"benchmark"') != -1)
    assert_equal(model_display_name("/a/b/Qwen3.5-9B.gguf"), "Qwen3.5-9B")


def test_attachment_gate() raises:
    var ok = parse_attachment_request(
        '{"filename":"notes.txt","text":"hi"}', 32768
    )
    assert_equal(ok[0], "notes.txt")
    assert_equal(ok[1], "hi")
    try:
        _ = parse_attachment_request(
            '{"filename":"evil.exe","text":"hi"}', 32768
        )
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "serve_attachment_type")


# -- stats.mojo ---------------------------------------------------------------


def test_stats_and_ring() raises:
    var st = ServeStats()
    st.note_request()
    st.note_chat(6, 4, 900)
    var j = st.to_json()
    assert_true(j.find('"chat_requests":1') != -1)
    assert_true(j.find('"tokens_generated":4') != -1)
    var ring = DebugRing(3)
    for i in range(5):
        ring.push("serve", "line " + String(i))
    assert_equal(len(ring.lines), 3)
    assert_true(ring.to_json().find("line 4") != -1)
    assert_false(ring.to_json().find("line 0") != -1)


# -- history.mojo: schema, buckets, ingest, leaderboard -----------------------


def _sample_record() -> RunRecord:
    var atts = List[String]()
    atts.append("notes.txt")
    return RunRecord(
        1700000000,
        "dashboard",
        "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M",
        "ab12",
        "",
        "gfx1100 / MAX 26.7",
        1022,
        34852,
        20.35,
        16,
        19968,
        3484,
        "golden PASS",
        atts^,
        False,
        "",
    )


def test_bucket_rule() raises:
    assert_equal(prompt_bucket_of(6), 128)
    assert_equal(prompt_bucket_of(576), 128)
    assert_equal(prompt_bucket_of(577), 1024)
    assert_equal(prompt_bucket_of(1022), 1024)
    assert_equal(prompt_bucket_of(2560), 1024)
    assert_equal(prompt_bucket_of(2561), 4096)
    assert_equal(prompt_bucket_of(131072), 4096)


def test_record_round_trip() raises:
    var rec = _sample_record()
    var j = rec.to_json()
    assert_true(j.find('"prompt_bucket":1024') != -1)
    assert_true(j.find('"ttft_ms":null') != -1)
    assert_true(j.find('"peak_vram_mib":null') != -1)
    assert_true(j.find('"sampler":{"name":"greedy","temperature":0.0') != -1)
    assert_true(abs(rec.prefill_tok_s - 29.32) < 0.05)
    var back = parse_run_record(j, 0)
    assert_equal(back.model, rec.model)
    assert_equal(back.prompt_tokens, 1022)
    assert_true(back.imported)
    assert_equal(back.origin_backend, "gfx1100 / MAX 26.7")
    assert_equal(len(back.attachments), 1)


def test_bandwidth_math() raises:
    # 1 GB streamed per step, 10 steps, 100 ms: 100 GB/s.
    assert_true(
        abs(effective_bandwidth_gbps(1_000_000_000, 10, 100) - 100.0) < 0.01
    )
    # Nothing measured means no number, never a guess.
    assert_equal(effective_bandwidth_gbps(0, 10, 100), 0.0)
    assert_equal(effective_bandwidth_gbps(1_000_000_000, 0, 100), 0.0)
    assert_equal(effective_bandwidth_gbps(1_000_000_000, 10, 0), 0.0)


def test_telemetry_slots_round_trip() raises:
    # A record with measured bandwidth and a trace level
    # keeps both through JSON and back through ingest.
    var atts = List[String]()
    var rec = RunRecord(
        1700000000,
        "dashboard",
        "M",
        "ab12",
        "",
        "gfx1100 / MAX 26.7",
        128,
        200,
        32.65,
        16,
        16739,
        260,
        "",
        atts^,
        False,
        "",
        debug_level="trace",
        eff_bandwidth_gbps=512.5,
        has_eff_bandwidth=True,
        bandwidth_pct_of_peak=53.4,
        has_bandwidth_pct=True,
    )
    var j = rec.to_json()
    assert_true(j.find('"debug_level":"trace"') != -1)
    assert_true(j.find('"effective_bandwidth_gbps":512.5') != -1)
    assert_true(j.find('"bandwidth_pct_of_peak":53.4') != -1)
    # GPU clock/temp/power are null with the named reason,
    # and the per-op buckets are null with theirs.
    assert_true(j.find('"gpu_clock_mhz_start":null') != -1)
    assert_true(j.find('"gpu_power_w_end":null') != -1)
    assert_true(j.find("not exposed by MAX 26.7") != -1)
    assert_true(j.find('"op_timings_ms":{"embedding":null') != -1)
    assert_true(j.find("kernel wave (goal Piece 4B)") != -1)
    var back = parse_run_record(j, 0)
    assert_equal(back.debug_level, "trace")
    assert_true(back.has_eff_bandwidth)
    assert_true(abs(back.eff_bandwidth_gbps - 512.5) < 0.01)
    assert_true(back.has_bandwidth_pct)
    assert_true(abs(back.bandwidth_pct_of_peak - 53.4) < 0.01)
    assert_false(back.has_gpu_telemetry)
    assert_false(back.has_op_timings)
    # An OLD record (no addendum keys) still ingests, with
    # the default level and null slots.
    var old = parse_run_record(_sample_record().to_json(), 0)
    assert_equal(old.debug_level, "benchmark")
    assert_false(old.has_eff_bandwidth)
    assert_false(old.has_bandwidth_pct)


def _chained_record(
    prev: String, prompt_csv: String, gen_csv: String, dec_ns: Int
) -> RunRecord:
    """A record the way serve_main writes one: hash
    computed at write time over its chain inputs."""
    var sha = compute_record_sha256(
        "testbuild", "ab12", prompt_csv, gen_csv, 1000, dec_ns, prev
    )
    var atts = List[String]()
    return RunRecord(
        1700000000,
        "dashboard",
        "M",
        "ab12",
        "",
        "gfx1100 / MAX 26.7",
        6,
        200,
        32.65,
        4,
        16739,
        260,
        "",
        atts^,
        False,
        "",
        build_sha="testbuild",
        prompt_ids_csv=prompt_csv,
        generated_ids_csv=gen_csv,
        prefill_ns=1000,
        decode_ns=dec_ns,
        prev_record_sha256=prev,
        record_sha256=sha,
    )


def test_record_hash_chain() raises:
    assert_equal(ids_csv(List[Int]()), "")
    var two = List[Int]()
    two.append(13796)
    two.append(26)
    assert_equal(ids_csv(two), "13796,26")
    # Genesis record: previous is the zero hash; verifies.
    var r1 = _chained_record(
        String(ZERO_RECORD_HASH), "1,2,3", "13796,26", 5000
    )
    assert_true(record_chain_valid(r1))
    var j = r1.to_json()
    assert_true(j.find('"prompt_token_ids":[1,2,3]') != -1)
    assert_true(j.find('"record_sha256":"') != -1)
    var back = parse_run_record(j, 0)
    assert_equal(back.record_sha256, r1.record_sha256)
    assert_equal(back.prev_record_sha256, String(ZERO_RECORD_HASH))
    assert_true(record_chain_valid(back))
    # Second record links to the first; the sequence and
    # the served history both verify.
    var r2 = _chained_record(r1.record_sha256, "1,2,3", "1573", 4000)
    var records = List[RunRecord]()
    records.append(r1.copy())
    records.append(r2.copy())
    var statuses = chain_statuses(records)
    assert_equal(statuses[0], "verified")
    assert_equal(statuses[1], "verified")
    var hj = history_json(records, "", "")
    assert_true(hj.find('"chain_status":"verified"') != -1)
    # The stamped history must keep each record's own JSON
    # intact: the literal quoted hash fields survive (a
    # byte-list rendering of the tail fails this; window 5b
    # caught exactly that on the wire).
    assert_true(
        hj.find('"record_sha256":"' + r2.record_sha256 + '"') != -1
    )
    assert_true(hj.find('"prev_record_sha256":"') != -1)
    var lj = leaderboard_json(records)
    assert_true(lj.find('"verified":2') != -1)
    assert_true(lj.find('"tampered":0') != -1)


def test_record_hash_chain_tamper() raises:
    # A record whose stored hash was computed over OTHER
    # inputs (decode_ns 5001 vs the stored 5000) does not
    # recompute: TAMPERED_RECORD.
    var bad_sha = compute_record_sha256(
        "testbuild",
        "ab12",
        "1,2,3",
        "13796,26",
        1000,
        5001,
        String(ZERO_RECORD_HASH),
    )
    var atts = List[String]()
    var bad = RunRecord(
        1700000000,
        "dashboard",
        "M",
        "ab12",
        "",
        "gfx1100 / MAX 26.7",
        6,
        200,
        32.65,
        4,
        16739,
        260,
        "",
        atts^,
        False,
        "",
        build_sha="testbuild",
        prompt_ids_csv="1,2,3",
        generated_ids_csv="13796,26",
        prefill_ns=1000,
        decode_ns=5000,
        prev_record_sha256=String(ZERO_RECORD_HASH),
        record_sha256=bad_sha,
    )
    assert_false(record_chain_valid(bad))
    var one = List[RunRecord]()
    one.append(bad.copy())
    assert_equal(chain_statuses(one)[0], "TAMPERED_RECORD")
    # A self-consistent record pointing at the wrong
    # previous hash breaks the LINK: also tampered.
    var r1 = _chained_record(
        String(ZERO_RECORD_HASH), "1,2,3", "13796,26", 5000
    )
    var orphan = _chained_record(
        String(ZERO_RECORD_HASH), "1,2,3", "1573", 4000
    )
    var pair = List[RunRecord]()
    pair.append(r1.copy())
    pair.append(orphan.copy())
    var st = chain_statuses(pair)
    assert_equal(st[0], "verified")
    assert_equal(st[1], "TAMPERED_RECORD")
    # A pre-chain record is labelled, never silently
    # verified and never called tampered.
    var pre = List[RunRecord]()
    pre.append(_sample_record())
    assert_equal(chain_statuses(pre)[0], "unverifiable_pre_chain")
    assert_true(
        leaderboard_json(pre).find('"unverifiable_pre_chain":1') != -1
    )


def test_peak_bandwidth_config() raises:
    assert_equal(DEFAULT_GPU_PEAK_BANDWIDTH_GBPS, 960.0)
    assert_true(abs(parse_gpu_peak_bandwidth_gbps("960") - 960.0) < 0.01)
    assert_true(abs(parse_gpu_peak_bandwidth_gbps("1048.6") - 1048.6) < 0.01)
    try:
        _ = parse_gpu_peak_bandwidth_gbps("fast")
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "mojo_engine_config")
    try:
        _ = parse_gpu_peak_bandwidth_gbps("0")
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "mojo_engine_config")


def test_ingest_validation_by_name() raises:
    try:
        _ = parse_run_record('{"timestamp":1,"source":"dashboard"}', 3)
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "serve_ingest_bad_record")
    try:
        _ = parse_run_record(
            '{"timestamp":1,"source":"smoke","model":"m",'
            '"backend_target":"b","prompt_tokens":1,"prefill_ms":1,'
            '"decode_tok_s":1.0,"tokens_generated":1}',
            0,
        )
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "serve_ingest_bad_record")
    # bundle envelope
    try:
        _ = parse_bundle('{"format":"other","format_version":1,"runs":[]}')
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "serve_ingest_bad_bundle")
    var good = parse_bundle(
        '{"format":"mojo-engine-run-bundle","format_version":1,"runs":[]}'
    )
    assert_equal(len(good), 0)


def _record_refusal(obj: String) -> String:
    try:
        _ = parse_run_record(obj, 7)
    except e:
        return String(e)
    return String("NO_REFUSAL")


comptime _GOOD_RECORD = (
    '{"timestamp":1,"source":"dashboard","model":"m",'
    '"backend_target":"b","prompt_tokens":1,"prefill_ms":1,'
    '"decode_tok_s":1.0,"tokens_generated":1'
)


def test_ingest_malformed_optional_fields() raises:
    # G134: a present but non-numeric optional field refuses
    # naming the field; a non-string fingerprint refuses;
    # absent and explicit-null still land.
    var bad_bw = _record_refusal(
        _GOOD_RECORD + ',"effective_bandwidth_gbps":"fast"}'
    )
    assert_true(bad_bw.startswith("serve_ingest_bad_record"))
    assert_true(bad_bw.find("effective_bandwidth_gbps") != -1)
    var bad_fp = _record_refusal(_GOOD_RECORD + ',"model_fingerprint":123}')
    assert_true(bad_fp.startswith("serve_ingest_bad_record"))
    var ok_null = parse_run_record(
        _GOOD_RECORD + ',"effective_bandwidth_gbps":null,'
        '"model_fingerprint":null}',
        0,
    )
    assert_equal(ok_null.model_fingerprint, "")
    var ok_absent = parse_run_record(_GOOD_RECORD + "}", 0)
    assert_equal(ok_absent.model, "m")


def test_ingest_decode_tok_s_range() raises:
    # G210: negative / non-finite decode_tok_s refuses; 0.0 lands.
    var neg = _record_refusal(
        '{"timestamp":1,"source":"dashboard","model":"m",'
        '"backend_target":"b","prompt_tokens":1,"prefill_ms":1,'
        '"decode_tok_s":-1,"tokens_generated":1}'
    )
    assert_true(neg.startswith("serve_ingest_bad_record"))
    var inf = _record_refusal(
        '{"timestamp":1,"source":"dashboard","model":"m",'
        '"backend_target":"b","prompt_tokens":1,"prefill_ms":1,'
        '"decode_tok_s":1e999,"tokens_generated":1}'
    )
    assert_true(inf.startswith("serve_ingest_bad_record"))
    var zero = parse_run_record(
        '{"timestamp":1,"source":"dashboard","model":"m",'
        '"backend_target":"b","prompt_tokens":1,"prefill_ms":1,'
        '"decode_tok_s":0.0,"tokens_generated":1}',
        0,
    )
    assert_equal(zero.decode_tok_s, 0.0)


def test_ingest_measured_figures_range() raises:
    # Cycle-3 fix G178 (S2E-F6): the G210 sign/finiteness
    # rule covers the sibling measured figures: a
    # negative bandwidth_pct_of_peak, a non-finite
    # effective_bandwidth_gbps, and a negative op timing
    # each refuse serve_ingest_bad_record; an honest
    # record (including a negative GPU temperature, which
    # is exempt from the sign rule) still lands.
    var neg_pct = _record_refusal(
        _GOOD_RECORD + ',"bandwidth_pct_of_peak":-1}'
    )
    assert_true(neg_pct.startswith("serve_ingest_bad_record"))
    var inf_bw = _record_refusal(
        _GOOD_RECORD + ',"effective_bandwidth_gbps":1e999}'
    )
    assert_true(inf_bw.startswith("serve_ingest_bad_record"))
    var neg_op = _record_refusal(
        _GOOD_RECORD + ',"op_timings_ms":{"ffn":-0.5}}'
    )
    assert_true(neg_op.startswith("serve_ingest_bad_record"))
    var ok = parse_run_record(
        _GOOD_RECORD + ',"gpu_temp_c_start":-4.5,'
        '"effective_bandwidth_gbps":812.5}', 0
    )
    assert_equal(ok.gpu_temp_c_start, -4.5)


def test_ingest_token_id_arrays_validated() raises:
    # G172: malformed id arrays refuse; well-formed ones
    # round-trip canonically; [] lands as "".
    var base = _GOOD_RECORD + ',"prompt_token_ids":'
    assert_true(
        _record_refusal(base + "[1 2]}").startswith("serve_ingest_bad_record")
    )
    assert_true(
        _record_refusal(base + "[1,,2]}").startswith("serve_ingest_bad_record")
    )
    assert_true(
        _record_refusal(base + '[1,"x"]}').startswith(
            "serve_ingest_bad_record"
        )
    )
    var ok = parse_run_record(base + "[13796, 26, 1573]}", 0)
    assert_equal(ok.prompt_ids_csv, "13796,26,1573")
    var empty = parse_run_record(base + "[]}", 0)
    assert_equal(empty.prompt_ids_csv, "")


def test_ingest_negative_counts() raises:
    # G388: each of reserved / kv / prefill_ns / decode_ns
    # negative refuses; zero for each still lands.
    for field in ["reserved_vram_mib", "kv_cache_mib", "prefill_ns", "decode_ns"]:
        var bad = _record_refusal(_GOOD_RECORD + ',"' + field + '":-1}')
        assert_true(bad.startswith("serve_ingest_bad_record"))
        var ok = parse_run_record(_GOOD_RECORD + ',"' + field + '":0}', 0)
        assert_equal(ok.model, "m")


def test_load_records_skips_malformed_line() raises:
    # G230: one valid + one malformed line loads as exactly
    # one record (the skip is emitted on the diag seam; the
    # seam-off suite asserts the surviving record count).
    from std.ffi import external_call
    from std.memory import alloc

    var dir = "/tmp/mo-serve-history-g230"
    var buf = alloc[UInt8](dir.byte_length() + 1)
    for i in range(dir.byte_length()):
        buf[i] = dir.as_bytes()[i]
    buf[dir.byte_length()] = UInt8(0)
    _ = external_call["mkdir", Int32](buf, Int(0o755))
    buf.free()
    with open(dir + "/runs.jsonl", "w") as f:
        f.write(_GOOD_RECORD + "}\n")
        f.write('{"timestamp":"oops"}\n')
    var records = load_records(dir)
    assert_equal(len(records), 1)
    assert_equal(records[0].model, "m")


def test_load_records_unreadable_file_refuses() raises:
    # G265: a runs.jsonl that exists but cannot be read (here
    # it is a directory) refuses serve_history_io by name
    # instead of silently posing as an empty history; a
    # missing file still reads as empty (covered in
    # test_history_filter_and_bundle).
    from std.ffi import external_call
    from std.memory import alloc

    var dir = "/tmp/mo-serve-history-g265"
    var buf = alloc[UInt8](dir.byte_length() + 1)
    for i in range(dir.byte_length()):
        buf[i] = dir.as_bytes()[i]
    buf[dir.byte_length()] = UInt8(0)
    _ = external_call["mkdir", Int32](buf, Int(0o755))
    buf.free()
    var sub = dir + "/runs.jsonl"
    var sbuf = alloc[UInt8](sub.byte_length() + 1)
    for i in range(sub.byte_length()):
        sbuf[i] = sub.as_bytes()[i]
    sbuf[sub.byte_length()] = UInt8(0)
    _ = external_call["mkdir", Int32](sbuf, Int(0o755))
    sbuf.free()
    try:
        _ = load_records(dir)
        assert_true(False)
    except e:
        assert_equal(error_code_of(String(e)), "serve_history_io")


def test_history_filter_and_bundle() raises:
    var records = List[RunRecord]()
    records.append(_sample_record())
    var other = _sample_record()
    other.source = "mcp"
    other.model = "OtherModel"
    records.append(other^)
    var all = history_json(records, "", "")
    assert_true(all.find('"count":2') != -1)
    var only_mcp = history_json(records, "mcp", "")
    assert_true(only_mcp.find('"count":1') != -1)
    var bundle = bundle_json(records, "gfx1100 / MAX 26.7")
    assert_true(bundle.find('"format_version":1') != -1)
    assert_true(bundle.find('"signed":false') != -1)
    var round = parse_bundle(bundle)
    assert_equal(len(round), 2)


def test_leaderboard_shape() raises:
    var records = List[RunRecord]()
    records.append(_sample_record())
    var foreign = _sample_record()
    foreign.backend_target = "sm_89 / MAX 26.7"
    foreign.decode_tok_s = 55.0
    foreign.imported = True
    records.append(foreign^)
    var board = leaderboard_json(records)
    # per model + hardware: never merged across cards
    assert_true(board.find("sm_89 / MAX 26.7") != -1)
    assert_true(board.find('"kind":"reference"') != -1)
    assert_true(board.find("44.59") != -1)
    assert_equal(len(reference_rows()), 2)
    var empty_dir = load_records("/tmp/nonexistent-mojo-serve-history-dir")
    assert_equal(len(empty_dir), 0)


# -- factsheet.mojo ------------------------------------------------------------


def test_fact_sheet_tiny_fixture() raises:
    var gf = parse_gguf(TINY_FIXTURE)
    assert_equal(gf.architecture(), "llama")
    assert_equal(model_id_of("/x/y/tiny.gguf"), "tiny")
    var sheet = fact_sheet(TINY_FIXTURE)
    assert_equal(sheet.architecture, "llama")
    assert_equal(sheet.block_count, 1)
    assert_false(sheet.vision_present)
    var j = fact_sheet_json(sheet, False)
    assert_true(j.find('"architecture":"llama"') != -1)
    assert_true(j.find('"vision":{') != -1)
    var split = compute_split(gf, "llama", 1)
    assert_equal(split.other_layers, 1)


def test_fact_sheet_mistyped_metadata_refuses() raises:
    # G265: a present metadata key with the wrong stored type
    # refuses by name (the loader's mismatch), never a silent
    # zero; absent keys still default (notoken.gguf carries
    # only the architecture and sheets fine with zeros).
    try:
        _ = fact_sheet("tests/fixtures/mistyped.gguf")
        assert_true(False)
    except e:
        assert_equal(
            error_code_of(String(e)), "gguf_metadata_type_mismatch"
        )
    var bare = fact_sheet("tests/fixtures/notoken.gguf")
    assert_equal(bare.architecture, "llama")
    assert_equal(bare.block_count, 0)


# -- dashboard ------------------------------------------------------------------


def test_dashboard_wiring() raises:
    var page = dashboard_html("SomeModel", 4096, 32768, 64, 2048)
    # G444: the maxtok input carries the configured caps.
    assert_true(page.find('id="maxtok" value="64" min="1" max="2048"') != -1)
    for marker in [
        "/v1/chat/completions",
        "/debug/log",
        "/v1/models",
        "/leaderboard",
        "/history",
        "--- FILE: ",
        "estimateTokens",
        "vision",
        "data-dl",
        "temperature:0.0",
        # Deep-telemetry addendum: the debug-level toggle
        # exists and rides the chat payload.
        'id="debugLevel"',
        "debug_level:",
        # readZip must close its function body; window 4
        # caught a one-brace-short ending via node --check.
        "return files;}}",
    ]:
        assert_true(page.find(marker) != -1)
    # Delimiter balance over the whole page: style and
    # script braces must net to zero or the browser drops
    # the script block silently.
    var opens = 0
    var closes = 0
    for b in page.as_bytes():
        if b == UInt8(123):
            opens += 1
        elif b == UInt8(125):
            closes += 1
    assert_equal(opens, closes)


def test_mcp_tools_list() raises:
    var tools = mcp_tools_json()
    for name in ["chat", "health", "stats", "debug_log", "history", "leaderboard"]:
        assert_true(tools.find('"name":"' + name + '"') != -1)


def test_sha256_fips_vector() raises:
    # FIPS 180-4 worked example: SHA-256("abc").
    var abc = List[UInt8]()
    for c in "abc".as_bytes():
        abc.append(c)
    assert_equal(
        sha256_hex_of_bytes(abc),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    var empty = List[UInt8]()
    assert_equal(
        sha256_hex_of_bytes(empty),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )
    # 56-byte FIPS example (exercises the two-block padding edge).
    var msg = String(
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    )
    var bytes = List[UInt8]()
    for c in msg.as_bytes():
        bytes.append(c)
    assert_equal(
        sha256_hex_of_bytes(bytes),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    )


def test_file_sha256_matches_bytes() raises:
    # The file path is what serve_main fingerprints the model
    # with; it must agree with the in-memory path exactly,
    # including across the 4 MiB read-chunk boundary with a
    # non-block-aligned remainder (the streaming carry path).
    var small = "/tmp/test_serve_sha_abc.bin"
    with open(small, "w") as f:
        f.write("abc")
    assert_equal(
        file_sha256_hex(small),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    var block = String("")
    for i in range(90):
        block += String(chr(33 + i))
    var reps = 46604  # 46604 * 90 = 4,194,360 bytes
    var bytes = List[UInt8]()
    for _ in range(reps):
        for c in block.as_bytes():
            bytes.append(c)
    for i in range(9):
        bytes.append(UInt8(33 + i))
    var big = "/tmp/test_serve_sha_big.bin"
    with open(big, "w") as f:
        for _ in range(reps):
            f.write(block)
        var tail = String("")
        for i in range(9):
            tail += String(chr(33 + i))
        f.write(tail)
    assert_equal(len(bytes), 4194369)
    assert_equal(file_sha256_hex(big), sha256_hex_of_bytes(bytes))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
