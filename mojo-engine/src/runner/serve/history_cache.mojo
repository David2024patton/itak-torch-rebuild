# runner/serve/history_cache.mojo - the serve history
# read path (cycle-2 fix G058, knob
# MOJO_ENGINE_SERVE_HISTORY_CACHE).
#
# reread (the opt-out, and the landed default until the
# timing proof promotes resident): every history-shaped
# request re-reads, re-parses, and re-hashes the whole
# runs file, exactly the standing behavior.
#
# resident: ServeState keeps the parsed records in memory
# (seeded by the startup load that already seeds
# last_record_sha). Appends through this process extend
# the cache (history_note_append, called by the chat and
# ingest paths after a successful append). At each read
# the runs file's stat stamp is compared with the stamp
# the cache was read under; a change made by another
# process falls back to a full reread for that request,
# with a diag line naming it, and re-seeds the cache.

from config import settings_stat
from serve.history import RUNS_FILE_NAME, RunRecord, load_records
from runner.serve.state import ServeState


def _runs_path(st: ServeState) -> String:
    return st.config.serve.history_dir + "/" + RUNS_FILE_NAME


def _stamp_now(st: ServeState) -> Tuple[Bool, Int64, Int64]:
    return settings_stat(_runs_path(st))


def _stamp_matches(st: ServeState) -> Bool:
    var stamp = _stamp_now(st)
    return (
        stamp[0] == st.hist_stamp_exists
        and stamp[1] == st.hist_stamp_mtime_sec
        and stamp[2] == st.hist_stamp_mtime_nsec
    )


def _store_stamp(mut st: ServeState):
    var stamp = _stamp_now(st)
    st.hist_stamp_exists = stamp[0]
    st.hist_stamp_mtime_sec = stamp[1]
    st.hist_stamp_mtime_nsec = stamp[2]


def history_records(mut st: ServeState) raises -> List[RunRecord]:
    """The records a history-shaped request answers from,
    under the configured cache mode. Raises: an unreadable
    runs file propagates serve_history_io (cycle-2 fix
    G265) to the dispatch layer's error response instead of
    answering with a silently empty history."""
    if st.config.serve.history_cache != "resident":
        return load_records(st.config.serve.history_dir)
    if st.hist_cache_valid:
        if _stamp_matches(st):
            return st.hist_cache.copy()
        # Changed on disk by another process: full reread
        # for this request, named on the diag seam, and the
        # cache re-seeds from it.
        st.note(
            "serve.history",
            "history_cache_reread reason=runs_file_changed_on_disk",
        )
    var fresh = load_records(st.config.serve.history_dir)
    st.hist_cache = fresh.copy()
    st.hist_cache_valid = True
    _store_stamp(st)
    return fresh^


def history_note_append(mut st: ServeState, rec: RunRecord):
    """Extend the resident cache after this process appended
    one record (the chat path). No-op in reread mode."""
    if st.config.serve.history_cache != "resident":
        return
    if st.hist_cache_valid:
        st.hist_cache.append(rec.copy())
        _store_stamp(st)


def history_refresh(mut st: ServeState) raises:
    """Re-seed the resident cache after this process changed
    the file in bulk (the ingest path). No-op in reread
    mode or when the cache was never seeded."""
    if st.config.serve.history_cache != "resident":
        return
    if not st.hist_cache_valid:
        return
    st.hist_cache = load_records(st.config.serve.history_dir)
    _store_stamp(st)
