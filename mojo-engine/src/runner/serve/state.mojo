# runner/serve/state.mojo - the serve state structs:
# ServeState (config, tokenizer, model identity, stats,
# diag ring, hash-chain head) and GenOutcome (one timed
# generation's figures).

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
from diag import debug_value_enabled, log_debug
from serve.factsheet import fact_sheet, fact_sheet_json, scan_model_files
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
from serve.stats import DebugRing, ServeStats
from tokenizer.tokenizer import Tokenizer
from runner.serve.helpers import _use_gpu

struct ServeState(Movable):
    var config: EngineConfig
    var tok: Tokenizer
    var model_name: String
    var model_id: String
    var gpu: Bool
    var fingerprint: String
    var fingerprint_note: String
    var model_file_bytes: Int
    var last_record_sha: String
    var stats: ServeStats
    var ring: DebugRing
    var seq: Int

    def __init__(
        out self,
        var config: EngineConfig,
        var tok: Tokenizer,
        fingerprint: String,
        fingerprint_note: String,
    ):
        self.model_name = model_display_name(config.model.model_path)
        self.model_id = self.model_name
        self.gpu = _use_gpu()
        self.fingerprint = fingerprint
        self.fingerprint_note = fingerprint_note
        # Model file size for the record's effective
        # bandwidth (bytes-per-step convention); 0 when the
        # header read fails, and the slot stays null then.
        self.model_file_bytes = 0
        try:
            self.model_file_bytes = fact_sheet(config.model.model_path).file_bytes
        except:
            self.model_file_bytes = 0
        # Hash chain head (zero-trust gate 3): the last
        # chained record already on disk, so a restart
        # continues the chain instead of forking it. The
        # zero hash when history is empty or pre-chain.
        self.last_record_sha = String(ZERO_RECORD_HASH)
        var existing = load_records(config.serve.history_dir)
        for i in range(len(existing)):
            if existing[i].record_sha256 != "":
                self.last_record_sha = existing[i].record_sha256
        self.stats = ServeStats()
        self.ring = DebugRing(config.serve.debug_ring_lines)
        self.seq = 0
        self.config = config^
        self.tok = tok^

    def note(mut self, phase: String, msg: String):
        """One serve seam line: through the diag seam (stdout
        when enabled) AND into the /debug/log ring."""
        _ = log_debug(phase, msg)
        self.ring.push(phase, msg)


struct GenOutcome(Copyable, Movable):
    var ids: List[Int]
    var prefill_ms: Int
    var decode_ms: Int
    var prefill_ns: Int
    var decode_ns: Int
    var decode_steps: Int
    var reserved_mib: Int
    var kv_mib: Int

    def __init__(
        out self,
        var ids: List[Int],
        prefill_ms: Int,
        decode_ms: Int,
        prefill_ns: Int,
        decode_ns: Int,
        decode_steps: Int,
        reserved_mib: Int,
        kv_mib: Int,
    ):
        self.ids = ids^
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.prefill_ns = prefill_ns
        self.decode_ns = decode_ns
        self.decode_steps = decode_steps
        self.reserved_mib = reserved_mib
        self.kv_mib = kv_mib
