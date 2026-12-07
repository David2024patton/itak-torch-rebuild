# runner/serve/chat.mojo - one chat completion end to
# end: parse, tokenize, generate, answer, record.

from std.time import perf_counter_ns
from serve.history import (
    DEBUG_LEVEL_TRACE,
    RunRecord,
    append_record,
    compute_record_sha256,
    effective_bandwidth_gbps,
    ids_csv,
    utc_now_seconds,
)
from serve.server import (
    chat_response_json,
    effective_prompt,
    parse_chat_request,
)
from runner.serve.generate_timed import _run_generation
from runner.serve.history_cache import history_note_append
from runner.serve.state import ServeState

def _do_chat(
    mut st: ServeState, body: String, source_override: String
) raises -> String:
    """One chat completion end to end: parse, tokenize,
    generate, answer, record. Raises named refusals; the
    caller renders them."""
    var req = parse_chat_request(
        body,
        st.config.serve.default_max_tokens,
        st.config.serve.max_tokens,
        st.config.serve.max_context_bytes,
    )
    var source = req.source
    if source_override != "":
        source = source_override
    var text = effective_prompt(req)
    var prompt_ids = List[Int]()
    # Cycle-1 fix L36: prepend the BOS only when the
    # GGUF carries one (bos_id() >= 0); a missing BOS is
    # logged through the diag seam, never fed as -1.
    if st.tok.bos_id() >= 0:
        prompt_ids.append(st.tok.bos_id())
    else:
        st.note(
            "serve.chat",
            "no bos_token_id in the GGUF; prompt runs without a BOS",
        )
    var body_ids = st.tok.encode(text)
    for i in range(len(body_ids)):
        prompt_ids.append(body_ids[i])
    # Cycle-3 fix G158 (S1-44): a request that cannot fit
    # the configured context refuses by name here, at the
    # serve layer that owns the name, before any generation
    # or record. (The load plan's yielded context is not
    # threaded to this path yet; the configured context is
    # the bound this check can honestly claim.)
    if (
        len(prompt_ids) >= st.config.model.context_len
        or len(prompt_ids) + req.max_tokens > st.config.model.context_len
    ):
        raise Error(
            "serve_context_too_large: prompt is "
            + String(len(prompt_ids))
            + " tokens and max_tokens "
            + String(req.max_tokens)
            + " exceeds the configured context "
            + String(st.config.model.context_len)
        )
    # Trace mode, the cheap part only (addendum): the debug
    # stream gets the tokenized prompt ids before generation,
    # and one plain line about what trace does NOT emit in
    # this build. Top-5 logits and per-layer checksums need
    # device-side work and land with the kernel wave.
    if req.debug_level == DEBUG_LEVEL_TRACE:
        var ids_text = String("prompt_token_ids=[")
        for i in range(len(prompt_ids)):
            if i > 0:
                ids_text += ", "
            ids_text += String(prompt_ids[i])
        ids_text += "]"
        st.note("serve.trace", ids_text)
        st.note(
            "serve.trace",
            (
                "trace limits: top-5 logits and per-layer checksums"
                " are not emitted by this build; they land with the"
                " kernel wave (goal Piece 4B)"
            ),
        )
    var t_start = perf_counter_ns()
    var outcome = _run_generation(st, prompt_ids, req.max_tokens)
    var total_ms = Int((perf_counter_ns() - t_start) // 1_000_000)
    var content = st.tok.decode_lossy(outcome.ids.copy())
    var decode_tok_s = Float64(0.0)
    if outcome.decode_ms > 0 and len(outcome.ids) > 0:
        decode_tok_s = (
            Float64(len(outcome.ids)) * 1000.0 / Float64(outcome.decode_ms)
        )
    st.seq += 1
    st.stats.note_chat(
        len(prompt_ids),
        len(outcome.ids),
        outcome.prefill_ms + outcome.decode_ms,
    )
    st.stats.last_total_ms = total_ms
    var finish = "stop" if len(outcome.ids) < req.max_tokens else "length"
    var resp = chat_response_json(
        "chatcmpl-mojo-" + String(st.seq),
        utc_now_seconds(),
        st.model_name,
        content,
        finish,
        len(prompt_ids),
        len(outcome.ids),
        total_ms,
        outcome.prefill_ms,
        outcome.prefill_ns,
        decode_tok_s,
        req.debug_level,
    )
    # Effective decode bandwidth (addendum): measured from
    # the model file size, the decode steps actually run,
    # and the decode wall time. The percentage is against
    # the CONFIG peak and only on GPU runs; on the CPU path
    # the percentage would compare against the wrong card,
    # so it stays null with the reason recorded.
    var bw = effective_bandwidth_gbps(
        st.model_file_bytes, outcome.decode_steps, outcome.decode_ms
    )
    var has_bw = bw > 0.0
    var bw_pct = Float64(0.0)
    var has_pct = False
    var bw_note = String("")
    if not has_bw:
        bw_note = String("no decode steps measured; nothing to stream against")
    elif st.gpu:
        bw_pct = bw / st.config.serve.gpu_peak_bandwidth_gbps * 100.0
        has_pct = True
    else:
        bw_note = String(
            "bandwidth_pct_of_peak is measured against the"
            " configured GPU peak; this run used the CPU path"
        )
    # Hash chain (zero-trust gate 3): compute this record's
    # link at write time, inside the binary, over the build
    # sha from config, the model fingerprint, the exact
    # token ids, the nanosecond timings, and the previous
    # record's hash.
    var prompt_csv = ids_csv(prompt_ids)
    var gen_csv = ids_csv(outcome.ids)
    var rec_sha = compute_record_sha256(
        st.config.build_sha,
        st.fingerprint,
        prompt_csv,
        gen_csv,
        outcome.prefill_ns,
        outcome.decode_ns,
        st.last_record_sha,
    )
    # Record the run (amendments: every endpoint run, tagged).
    var rec = RunRecord(
        utc_now_seconds(),
        source,
        st.model_id,
        st.fingerprint,
        st.fingerprint_note,
        st.config.serve.backend_target,
        len(prompt_ids),
        outcome.prefill_ms,
        decode_tok_s,
        len(outcome.ids),
        outcome.reserved_mib,
        outcome.kv_mib,
        req.quality_verdict,
        req.attachments.copy(),
        False,
        String(""),
        debug_level=req.debug_level,
        eff_bandwidth_gbps=bw,
        has_eff_bandwidth=has_bw,
        bandwidth_pct_of_peak=bw_pct,
        has_bandwidth_pct=has_pct,
        bandwidth_note=bw_note,
        build_sha=st.config.build_sha,
        prompt_ids_csv=prompt_csv,
        generated_ids_csv=gen_csv,
        prefill_ns=outcome.prefill_ns,
        decode_ns=outcome.decode_ns,
        prev_record_sha256=st.last_record_sha,
        record_sha256=rec_sha,
    )
    try:
        append_record(st.config.serve.history_dir, rec)
        st.last_record_sha = rec_sha
        history_note_append(st, rec)
    except e:
        st.note("serve.history", "run record append failed: " + String(e))
    st.note(
        "serve.chat",
        "source="
        + source
        + " prompt_tokens="
        + String(len(prompt_ids))
        + " completion_tokens="
        + String(len(outcome.ids))
        + " prefill_ms="
        + String(outcome.prefill_ms)
        + " total_ms="
        + String(total_ms),
    )
    return resp
