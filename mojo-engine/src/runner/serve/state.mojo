# runner/serve/state.mojo - the serve state structs:
# ServeState (config, tokenizer, model identity, stats,
# diag ring, hash-chain head) and GenOutcome (one timed
# generation's figures).

from config import (
    EngineConfig,
    settings_stat,
)
from diag import log_debug
from serve.factsheet import fact_sheet
from serve.history import (
    RUNS_FILE_NAME,
    ZERO_RECORD_HASH,
    RunRecord,
    load_records,
)
from model.gpu_model import GpuGlimmerModel
from model.model import GlimmerForwardAdapter
from serve.server import (
    model_display_name,
)
from serve.stats import DebugRing, ServeStats
from tokenizer.tokenizer import Tokenizer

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
    # Cycle-2 fix G058: the resident history cache (knob
    # MOJO_ENGINE_SERVE_HISTORY_CACHE=resident): the parsed
    # records and the runs file's stat stamp they were read
    # under. Invalid in reread mode (never consulted there).
    var hist_cache: List[RunRecord]
    var hist_cache_valid: Bool
    var hist_stamp_exists: Bool
    var hist_stamp_mtime_sec: Int64
    var hist_stamp_mtime_nsec: Int64
    # Cycle-2 fix G199: the registry cache (knob
    # MOJO_ENGINE_SERVE_REGISTRY_CACHE=cached): the computed
    # /v1/models body, per-id detail bodies, and the models
    # directory's stat stamp they were computed under.
    var reg_cache_body: String
    var reg_cache_valid: Bool
    var reg_detail_ids: List[String]
    var reg_detail_bodies: List[String]
    var reg_stamp_exists: Bool
    var reg_stamp_mtime_sec: Int64
    var reg_stamp_mtime_nsec: Int64
    # Cycle-2 fix G006: the resident model slots (knob
    # MOJO_ENGINE_SERVE_MODEL_LIFETIME=resident): the model
    # built once at serve startup and borrowed by every
    # request. res_built enforces build-once: a second
    # build refuses serve_model_already_resident. Both
    # model types are Movable, so the slots are plain
    # Optionals (ServeState stays Movable-only).
    var res_gpu: Optional[GpuGlimmerModel]
    var res_cpu: Optional[GlimmerForwardAdapter]
    var res_built: Bool

    def __init__(
        out self,
        var config: EngineConfig,
        var tok: Tokenizer,
        fingerprint: String,
        fingerprint_note: String,
    ):
        self.model_name = model_display_name(config.model.model_path)
        self.model_id = self.model_name
        self.gpu = config.model.use_gpu
        self.fingerprint = fingerprint
        self.fingerprint_note = fingerprint_note
        # Model file size for the record's effective
        # bandwidth (bytes-per-step convention); 0 when the
        # header read fails, and the slot stays null then.
        self.model_file_bytes = 0
        try:
            self.model_file_bytes = fact_sheet(config.model.model_path).file_bytes
        except e:
            # Cycle-2 fix G432: the zeroing stays, but it is
            # no longer silent - the diag seam names why
            # every record from this process will carry a
            # null effective bandwidth.
            self.model_file_bytes = 0
            _ = log_debug(
                "serve.state",
                "model_file_bytes unavailable reason=" + String(e)
                + "; effective bandwidth will be null for this process",
            )
        # Hash chain head (zero-trust gate 3): the last
        # chained record already on disk, so a restart
        # continues the chain instead of forking it. The
        # zero hash when history is empty or pre-chain.
        self.last_record_sha = String(ZERO_RECORD_HASH)
        # Cycle-2 fix G265: load_records now propagates a
        # present-but-unreadable runs file as serve_history_io
        # instead of silently reading it as empty. Startup
        # still seeds from what it can: the failure is named
        # on the diag seam and the in-memory history starts
        # empty, exactly like the model_file_bytes pattern
        # above.
        var existing = List[RunRecord]()
        try:
            existing = load_records(config.serve.history_dir)
        except e:
            _ = log_debug(
                "serve.state",
                "history load failed reason=" + String(e)
                + "; starting with an empty in-memory history",
            )
        for i in range(len(existing)):
            if existing[i].record_sha256 != "":
                self.last_record_sha = existing[i].record_sha256
        # G058: in resident mode the startup load above IS
        # the cache seed (it already ran to seed
        # last_record_sha); the stamp is taken by the cache
        # module on first use.
        self.hist_cache = List[RunRecord]()
        self.hist_cache_valid = False
        self.hist_stamp_exists = False
        self.hist_stamp_mtime_sec = Int64(0)
        self.hist_stamp_mtime_nsec = Int64(0)
        if config.serve.history_cache == "resident":
            for i in range(len(existing)):
                self.hist_cache.append(existing[i].copy())
            self.hist_cache_valid = True
            var stamp = settings_stat(
                config.serve.history_dir + "/" + RUNS_FILE_NAME
            )
            self.hist_stamp_exists = stamp[0]
            self.hist_stamp_mtime_sec = stamp[1]
            self.hist_stamp_mtime_nsec = stamp[2]
        self.reg_cache_body = String("")
        self.reg_cache_valid = False
        self.reg_detail_ids = List[String]()
        self.reg_detail_bodies = List[String]()
        self.reg_stamp_exists = False
        self.reg_stamp_mtime_sec = Int64(0)
        self.reg_stamp_mtime_nsec = Int64(0)
        self.res_gpu = Optional[GpuGlimmerModel]()
        self.res_cpu = Optional[GlimmerForwardAdapter]()
        self.res_built = False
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
