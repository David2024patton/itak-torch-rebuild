# config/settings.mojo - the settings module: the editable
# settings file behind the config lookup seam
# (modularity restructure step 3, 2026-11-30).
#
# Owns: the settings file's format and bounded parser, the
# knob registry (every editable knob's name, owning
# section, and live-reload class), the effective-settings
# record, the file's mtime watch, and the serve live-reload
# plan. The design is the modularity audit's
# (bench/mojo-engine-modularity-audit-2026-11-30.md); the
# config split's EnvView seam is what it plugs into, so no
# parser anywhere is touched twice.
#
# THE FORMAT. A plain text file of sections and
# key = value lines, with # comments (full-line only):
#
#   [sampler]
#   SAMPLE_TEMPERATURE = 0.7
#
# Sections are the config module names (core, model,
# attention, kernels, prefill, spec, lookup, load_plan,
# prefix, kv, sampler, dispatch, serve, telemetry,
# speedmon, paths, tokenizer, reasons). Keys are the env
# names with the MOJO_ENGINE_ prefix dropped. A file value
# is parsed by the exact parse_* def that parses the env
# value, so every named refusal (mojo_engine_config: ...)
# fires identically from either source. This parser is a
# splitter, not a new value language: no TOML, no JSON.
#
# LOCATION. engine-settings.txt in the process working
# directory by default; the one new knob
# MOJO_ENGINE_SETTINGS_FILE names a different path (env
# only: the file cannot name itself). An absent file is
# not an error: the engine runs on defaults plus env,
# exactly as before this lane.
#
# PRECEDENCE. Compiled default < settings file <
# environment. Every RUNBOOK launch drives the engine
# through env, so env keeps winning for automation and
# quick overrides; the file beating the compiled default
# makes editing the file the normal way to change the
# engine.
#
# REFUSALS, all by name, nothing silently ignored:
# - settings_unknown_key: an unknown section, or a key
#   that is not a knob of the section it sits in.
# - settings_bad_line: a malformed line (no '=', a key
#   before any section, an empty value, a duplicate set),
#   naming the line number.
# - settings_unreadable: the file exists but cannot be
#   read.
# - settings_reload_restart_required: the live-reload
#   refusal for memory knobs (see plan_reload below).
# MOJO_ENGINE_BUILD_SHA stays a stamp, never a knob: it
# has no registry entry, and writing it in the file
# refuses as settings_unknown_key like any non-knob.
# MOJO_ENGINE_SETTINGS_FILE likewise has no entry.

from std.ffi import external_call
from std.memory import alloc
from std.os import getenv

from config.core import EngineConfig, EnvView
from config.paths import (
    attn_route_name,
    check_upstream_attn_combination,
    resolve_paths,
)
from diag import log_debug

comptime SETTINGS_FILE_DEFAULT_PATH = "engine-settings.txt"
comptime SETTINGS_FILE_ENV_NAME = "MOJO_ENGINE_SETTINGS_FILE"
comptime _ENV_PREFIX = "MOJO_ENGINE_"
comptime _STAT_MTIME_SEC_OFFSET = 88
comptime _STAT_MTIME_NSEC_OFFSET = 96


struct KnobSpec(Copyable, Movable):
    """One editable knob's registry entry: its env name,
    the key as spelled in the file (the env name minus the
    MOJO_ENGINE_ prefix), the owning section, and its
    live-reload class (memory = restart-only)."""

    var env_name: String
    var key: String
    var section: String
    var memory: Bool

    def __init__(out self, env_name: String, section: String, memory: Bool):
        self.env_name = env_name
        self.key = String(
            env_name[byte=_ENV_PREFIX.byte_length() : env_name.byte_length()]
        )
        self.section = section
        self.memory = memory


def knob_specs() -> List[KnobSpec]:
    """The registry: all 125 editable knobs, in module
    load order (the order the effective record prints).
    The classification is the audit's table, knob by knob:
    behavior knobs steer future work and size nothing;
    memory knobs size or interpret what is already loaded
    and refuse a live change by name."""
    var specs = List[KnobSpec]()
    # model: load identity and the loaded model's own
    # constants; all restart-only.
    specs.append(KnobSpec("MOJO_ENGINE_MODEL_PATH", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_CONTEXT_LEN", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_GPU_BUDGET_BYTES", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_GPU", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_RMS_EPS", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_ROPE_BASE", "model", True))
    # RoPE angle source (cycle-2 fix G359): a behavior
    # choice between two bit-identical angle evaluations;
    # sizes nothing in the config itself (the table is
    # caller-owned model state).
    specs.append(KnobSpec("MOJO_ENGINE_ROPE_ANGLE_SOURCE", "model", False))
    specs.append(KnobSpec("MOJO_ENGINE_LOGIT_SCALE", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_LOGIT_SOFTCAP", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_HEAD_DIM", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_HIDDEN", "model", True))
    specs.append(KnobSpec("MOJO_ENGINE_VOCAB", "model", True))
    # GGUF read route (cycle-2 fix G200): a behavior
    # choice among read strategies, sizes nothing.
    specs.append(KnobSpec("MOJO_ENGINE_GGUF_READ", "model", False))
    # attention geometry: per-call launch parameters,
    # bounded by the fixed scratch envelope.
    specs.append(
        KnobSpec("MOJO_ENGINE_ATTN_TILE_POSITIONS", "attention", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_ATTN_MAX_SPLITS", "attention", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS", "attention", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_UPSTREAM_SCRATCH", "attention", False)
    )
    # The tiled kernels' per-tile reduction shape
    # (cycle-2 fix G309): a behavior choice between the
    # serial thread-0 walk and the shared-memory tree.
    specs.append(KnobSpec("MOJO_ENGINE_ATTN_REDUCE", "attention", False))
    specs.append(KnobSpec("MOJO_ENGINE_ATTN_RING_DIRECT", "attention", False))
    specs.append(KnobSpec("MOJO_ENGINE_ATTN_WIDEN", "attention", False))
    # kernel selection: a choice among compiled kernels;
    # the scratch envelope is fixed at its max.
    specs.append(KnobSpec("MOJO_ENGINE_GEMV_WAVE32", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_FUSE_QKV", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_DECODE_FUSE_ADDNORM", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_FUSE_QKV_VDR", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_FUSE_GATE_UP", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_FUSE_QKV_MIXED_V", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_GEMV_VDR", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_GEMV_Q5K_HOIST", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_GEMV_Q6K_R2", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_DEQUANT_IQ_GRID", "kernels", False))
    specs.append(KnobSpec("MOJO_ENGINE_IQ_TABLES_DIR", "kernels", True))
    # prefill: routing thresholds plus the WMMA selection.
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_GEMM_TILED_MIN_BATCH", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_GEMM_BLOCKDECODE", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS", "prefill", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_PREFILL_WMMA", "prefill", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_WMMA_HDRCACHE", "prefill", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_PREFILL_WMMA_WIDE", "prefill", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_ATTN_GQA", "prefill", False)
    )
    specs.append(
        KnobSpec(
            "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT", "prefill", False
        )
    )
    specs.append(
        KnobSpec(
            "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16", "prefill", False
        )
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_RESIDENT", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_KV_APPEND_BATCH", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA", "prefill", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE", "prefill", False)
    )
    # spec: the draft's loading is restart-only; the
    # session knobs steer future rounds.
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_DFLASH", "spec", True))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_DRAFT_PATH", "spec", True))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_DEPTH", "spec", False))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_BURST_MIN", "spec", False))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_BURST_MAX", "spec", False))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_VERIFY_MIN_T", "spec", False))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_VERIFY_MAX_T", "spec", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEC_VERIFY_RESIDENT", "spec", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS", "spec", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_DFLASH_SCRATCH_POOL", "spec", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_DFLASH_INJECT_BATCHED", "spec", False)
    )
    # lookup: the source owns no device bytes; all live.
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_LOOKUP", "lookup", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH", "lookup", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH", "lookup", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS", "lookup", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_LOOKUP_WINDOW", "lookup", False))
    specs.append(KnobSpec("MOJO_ENGINE_SPEC_LOOKUP_HISTORY", "lookup", False))
    # load plan: it governs the load itself; all
    # restart-only, the pool bytes included (priced bytes).
    specs.append(KnobSpec("MOJO_ENGINE_LOAD_PLAN", "load_plan", True))
    specs.append(KnobSpec("MOJO_ENGINE_PREFIX_POOL_BYTES", "load_plan", True))
    specs.append(
        KnobSpec("MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN", "load_plan", True)
    )
    specs.append(
        KnobSpec(
            "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS",
            "load_plan",
            True,
        )
    )
    # prefix: policy is live (enforced at store time);
    # block geometry defines block identity, restart-only;
    # max_blocks is the pool capacity stored on the pool
    # at construction, memory class with the geometry
    # (cycle-3 fix G198).
    specs.append(KnobSpec("MOJO_ENGINE_PREFIX_CACHE", "prefix", False))
    specs.append(KnobSpec("MOJO_ENGINE_PREFIX_BLOCK_TOKENS", "prefix", True))
    specs.append(KnobSpec("MOJO_ENGINE_PREFIX_MAX_BLOCKS", "prefix", True))
    specs.append(
        KnobSpec("MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX", "prefix", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_PREFIX_ROW_MOVE", "prefix", False))
    # kv: the host and device KV caches' own toggles,
    # parsed into KvKnobs by config/kv.mojo and resolved
    # by the kv modules at cache construction through
    # config.kv.env_or_file_value (cycle-3 critic fix
    # G011) and stored on the constructed cache; memory
    # class (cycle-3 fix G198): a live change cannot
    # reach the already-constructed caches, so it
    # refuses by name and takes effect at restart.
    specs.append(KnobSpec("MOJO_ENGINE_KV_APPEND_DIAG", "kv", True))
    specs.append(KnobSpec("MOJO_ENGINE_KV_APPEND_DIAG_EVERY", "kv", True))
    specs.append(KnobSpec("MOJO_ENGINE_KV_GATHER_SYNC", "kv", True))
    # Global-layer growth and the row read seam
    # (cycle-2 fix G204): resolved by the kv modules at
    # construction like the three above, through the
    # G011 env_or_file_value routing, and stored on the
    # constructed cache; memory class (cycle-3 fix
    # G198): global growth preallocates the whole
    # context at construction, sizing resident memory,
    # and the read seam is bound to the constructed
    # reader, so both are restart-only in effect.
    specs.append(KnobSpec("MOJO_ENGINE_KV_GLOBAL_GROWTH", "kv", True))
    specs.append(KnobSpec("MOJO_ENGINE_KV_READ_SEAM", "kv", True))
    # The GPU runtime's RoPE span buffer pool
    # (cycle-2 fix G156): resolved once by gpu/context
    # in GpuRuntime.create() through the G011 routing,
    # selecting how many private span buffer pairs the
    # runtime owns; memory class (cycle-3 fix G198):
    # construction-time, restart-only in effect.
    specs.append(KnobSpec("MOJO_ENGINE_ROPE_SPAN_POOL", "kv", True))
    # sampler: the whole family steers future sampling.
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_TEMPERATURE", "sampler", False))
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_TOP_K", "sampler", False))
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_TOP_P", "sampler", False))
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_SEED", "sampler", False))
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_MIN_P", "sampler", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SAMPLE_DISTRIBUTION", "sampler", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SAMPLE_UPSTREAM_POOL", "sampler", False)
    )
    # dispatch: the rows are data, consulted at
    # construction; the arch keys the table to the card.
    specs.append(KnobSpec("MOJO_ENGINE_TUNED_DISPATCH", "dispatch", False))
    specs.append(KnobSpec("MOJO_ENGINE_DISPATCH_TABLE", "dispatch", False))
    specs.append(KnobSpec("MOJO_ENGINE_DISPATCH_ARCH", "dispatch", True))
    # serve: per-request caps and the bandwidth constant
    # are live; binding and startup state are restart-only
    # (the socket is bound, the ring is sized, the dirs
    # and the stamped target are read at serve start).
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_HOST", "serve", True))
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_PORT", "serve", True))
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_MAX_BODY_BYTES", "serve", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_REQUEST_TIMEOUT_MS", "serve", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS", "serve", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_MAX_TOKENS", "serve", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_DEBUG_RING_LINES", "serve", True)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES", "serve", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_HISTORY_DIR", "serve", True))
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_MODELS_DIR", "serve", True))
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_BACKEND_TARGET", "serve", True))
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS", "serve", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS", "serve", False)
    )
    specs.append(KnobSpec("MOJO_ENGINE_SERVE_READ_MODE", "serve", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_HISTORY_CACHE", "serve", True)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_REGISTRY_CACHE", "serve", True)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SERVE_MODEL_LIFETIME", "serve", True)
    )
    # telemetry: the exporter sink is constructed once at
    # process start from the endpoint and holds its state
    # for the process's life; no live rebind exists, so
    # the knob is restart-only like SERVE_HOST / PORT.
    specs.append(KnobSpec("MOJO_ENGINE_OTEL_ENDPOINT", "telemetry", True))
    specs.append(KnobSpec("MOJO_ENGINE_TELEMETRY", "telemetry", True))
    specs.append(KnobSpec("MOJO_ENGINE_OTEL_FLUSH_MODE", "telemetry", True))
    # Cycle-4 fix C4-03: the exporter's batch cap and
    # POST timeout, formerly comptime constants in the
    # exporter; restart-only like their siblings because
    # the sink reads them at construction.
    specs.append(
        KnobSpec("MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS", "telemetry", True)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS", "telemetry", True)
    )
    # speedmon: the effective speed monitor's switch and
    # sampling limits. The monitor is constructed fresh
    # per generation run from the loaded config and holds
    # no state across runs, so nothing live is sized by
    # these values: all three are behavior knobs, a live
    # change taking effect at the next run's construction.
    specs.append(KnobSpec("MOJO_ENGINE_SPEED_MONITOR", "speedmon", False))
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEEDMON_SLICE_MS", "speedmon", False)
    )
    specs.append(
        KnobSpec("MOJO_ENGINE_SPEEDMON_RING_SLICES", "speedmon", False)
    )
    # reasons: the ledger is constructed once at process
    # start from the switch and the bound, beside the
    # telemetry sink, and holds both for the process's
    # life; no live rebind exists, so both knobs are
    # restart-only like MOJO_ENGINE_OTEL_ENDPOINT.
    specs.append(KnobSpec("MOJO_ENGINE_REASON_LEDGER", "reasons", True))
    specs.append(
        KnobSpec("MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES", "reasons", True)
    )
    # paths: the precision path selectors (Pathways
    # Stage 1). The preset, cache dtype, cache layout,
    # and activation dtype size or shape allocations, so
    # they are restart-only; the matmul operand is an
    # operator constraint consulted at construction, a
    # behavior knob like the kernel selections.
    specs.append(KnobSpec("MOJO_ENGINE_PATH_PRESET", "paths", True))
    specs.append(KnobSpec("MOJO_ENGINE_CACHE_DTYPE", "paths", True))
    specs.append(KnobSpec("MOJO_ENGINE_CACHE_LAYOUT", "paths", True))
    specs.append(KnobSpec("MOJO_ENGINE_MATMUL_OPERAND", "paths", False))
    specs.append(KnobSpec("MOJO_ENGINE_ACTIVATION_DTYPE", "paths", True))
    # sample path (cycle-2 fix G116): the selector picks
    # where the decode pick runs; the device route owns
    # device pick buffers, so it is restart-only like the
    # other paths slots that size or shape allocations.
    specs.append(KnobSpec("MOJO_ENGINE_SAMPLE_PATH", "paths", True))
    # tokenizer: the merge strategy is read when the
    # tokenizer is built at process start; no live
    # rebind exists, but the value itself is a behavior
    # choice, so memory=False (live-appliable class).
    specs.append(KnobSpec("MOJO_ENGINE_TOKENIZER_MERGE", "tokenizer", False))
    return specs^


def settings_sections() -> List[String]:
    """The legal section names: the config module names,
    one to one. [core] is legal and empty by design: the
    core owns no editable knob (BUILD_SHA is a stamp and
    SETTINGS_FILE is env-only), so any key under it
    refuses as settings_unknown_key. [kv] is the KV
    caches' section: its knobs are resolved by the kv
    modules themselves at cache construction."""
    var sections = List[String]()
    sections.append("core")
    sections.append("model")
    sections.append("attention")
    sections.append("kernels")
    sections.append("prefill")
    sections.append("spec")
    sections.append("lookup")
    sections.append("load_plan")
    sections.append("prefix")
    sections.append("kv")
    sections.append("sampler")
    sections.append("dispatch")
    sections.append("serve")
    sections.append("telemetry")
    sections.append("speedmon")
    sections.append("paths")
    sections.append("tokenizer")
    sections.append("reasons")
    return sections^


def _section_known(name: String) -> Bool:
    var sections = settings_sections()
    for i in range(len(sections)):
        if sections[i] == name:
            return True
    return False


def _spec_for(section: String, key: String) -> Optional[KnobSpec]:
    var specs = knob_specs()
    for i in range(len(specs)):
        if specs[i].section == section and specs[i].key == key:
            return Optional[KnobSpec](specs[i].copy())
    return Optional[KnobSpec](None)


def _valid_key_shape(key: String) -> Bool:
    """A key token is non-empty [A-Za-z0-9_]+; anything
    else on the left of '=' is a malformed line, not an
    unknown key."""
    if key == "":
        return False
    var bytes = key.as_bytes()
    for i in range(len(bytes)):
        var b = Int(bytes[i])
        var ok = (
            (b >= 65 and b <= 90)
            or (b >= 97 and b <= 122)
            or (b >= 48 and b <= 57)
            or b == 95
        )
        if not ok:
            return False
    return True


struct SettingsFile(Copyable, Movable):
    """A loaded settings file: where it was looked for,
    whether it was there, its values keyed by full env
    name (non-empty values only), and the mtime the watch
    compares against."""

    var path: String
    var present: Bool
    var values: Dict[String, String]
    var mtime_sec: Int64
    var mtime_nsec: Int64

    def __init__(
        out self,
        path: String,
        present: Bool,
        var values: Dict[String, String],
        mtime_sec: Int64,
        mtime_nsec: Int64,
    ):
        self.path = path
        self.present = present
        self.values = values^
        self.mtime_sec = mtime_sec
        self.mtime_nsec = mtime_nsec


def settings_stat(path: String) -> Tuple[Bool, Int64, Int64]:
    """(exists, mtime_sec, mtime_nsec) for path, via the
    stat(2) FFI the serve layer already uses for its
    filesystem work (glibc struct stat on x86_64: st_mtim
    at byte 88). A path that cannot be stat'ed reads as
    absent; the loader separately refuses a file that
    stats present but cannot be read."""
    var buf = alloc[UInt8](256)
    for i in range(256):
        buf[i] = UInt8(0)
    var pbuf = alloc[UInt8](path.byte_length() + 1)
    var pb = path.as_bytes()
    for i in range(len(pb)):
        pbuf[i] = pb[i]
    pbuf[len(pb)] = UInt8(0)
    var rc = external_call["stat", Int32](pbuf, buf)
    pbuf.free()
    if rc != 0:
        buf.free()
        return (False, Int64(0), Int64(0))
    var sec: Int64 = 0
    var nsec: Int64 = 0
    for k in range(8):
        sec |= Int64(buf[_STAT_MTIME_SEC_OFFSET + k]) << Int64(8 * k)
        nsec |= Int64(buf[_STAT_MTIME_NSEC_OFFSET + k]) << Int64(8 * k)
    buf.free()
    return (True, sec, nsec)


def parse_settings_text(text: String, path: String) raises -> Dict[String, String]:
    """Parse settings file text into env-name -> raw
    value. The bounded parser for a file a human edits:
    it splits lines and hands each value to the owning
    module's parse_* def untouched. Refuses by name
    (settings_unknown_key / settings_bad_line) on
    anything it does not recognize; never guesses."""
    var values = Dict[String, String]()
    var first_line = Dict[String, Int]()
    var section = String("")
    var lines = text.split("\n")
    for idx in range(len(lines)):
        var lineno = idx + 1
        var line = String(lines[idx].strip())
        if line == "" or line.startswith("#"):
            continue
        if line.startswith("["):
            if not line.endswith("]") or line.byte_length() < 3:
                raise Error(
                    "settings_bad_line: line "
                    + String(lineno)
                    + " of "
                    + path
                    + " has a malformed section header: '"
                    + line
                    + "'"
                )
            var name = String(
                String(line[byte=1 : line.byte_length() - 1]).strip()
            )
            if not _section_known(name):
                raise Error(
                    "settings_unknown_key: section ["
                    + name
                    + "] at line "
                    + String(lineno)
                    + " of "
                    + path
                    + " is not a settings section"
                )
            section = name
            continue
        var eq = line.find("=")
        if eq < 0:
            raise Error(
                "settings_bad_line: line "
                + String(lineno)
                + " of "
                + path
                + " is not a key = value line: '"
                + line
                + "'"
            )
        var key = String(String(line[byte=0:eq]).strip())
        var value = String(
            String(line[byte=eq + 1 : line.byte_length()]).strip()
        )
        if section == "":
            raise Error(
                "settings_bad_line: line "
                + String(lineno)
                + " of "
                + path
                + " sets "
                + key
                + " before any [section] header"
            )
        if not _valid_key_shape(key):
            raise Error(
                "settings_bad_line: line "
                + String(lineno)
                + " of "
                + path
                + " has a malformed key: '"
                + key
                + "'"
            )
        var spec = _spec_for(section, key)
        if not spec:
            raise Error(
                "settings_unknown_key: key "
                + key
                + " in section ["
                + section
                + "] at line "
                + String(lineno)
                + " of "
                + path
                + " is not a knob of that module"
            )
        if value == "":
            raise Error(
                "settings_bad_line: line "
                + String(lineno)
                + " of "
                + path
                + " sets "
                + key
                + " with no value (remove the line to leave the"
                + " knob unset)"
            )
        var env_name = spec.value().env_name
        if env_name in values:
            raise Error(
                "settings_bad_line: line "
                + String(lineno)
                + " of "
                + path
                + " sets "
                + key
                + " again (first set at line "
                + String(first_line[env_name])
                + "); a knob is set once per file"
            )
        values[env_name] = value
        first_line[env_name] = lineno
    return values^


def load_settings_file(path: String) raises -> SettingsFile:
    """Load and parse the settings file at path. Absent
    is a result, not an error; present-but-unreadable
    refuses as settings_unreadable; a malformed file
    refuses from the parser by name."""
    var stat = settings_stat(path)
    if not stat[0]:
        return SettingsFile(path, False, Dict[String, String](), 0, 0)
    var text: String
    try:
        with open(path, "r") as f:
            text = f.read()
    except e:
        raise Error(
            "settings_unreadable: cannot read settings file "
            + path
            + ": "
            + String(e)
        )
    var values = parse_settings_text(text, path)
    return SettingsFile(path, True, values^, stat[1], stat[2])


def settings_file_path() -> String:
    """The resolved settings path: MOJO_ENGINE_SETTINGS_FILE
    when set (non-empty), else engine-settings.txt in the
    process working directory. This is the one name read
    before the seam exists; it is read from the
    environment directly because the file cannot name
    itself."""
    var raw = getenv(SETTINGS_FILE_ENV_NAME)
    if raw == "":
        return SETTINGS_FILE_DEFAULT_PATH
    return raw


def load_env_view() raises -> EnvView:
    """The production lookup view: the settings file as
    the layer under the environment. Raises the parser's
    named refusals on a malformed file, so a bad file
    refuses the whole load even where the env would have
    overridden every value in it: a typo must never read
    as a setting that took effect."""
    var path = settings_file_path()
    var sf = load_settings_file(path)
    return EnvView.with_file_layer(sf.values.copy(), sf.path, sf.present)

def knob_value(cfg: EngineConfig, env_name: String) -> String:
    """A knob's value in a loaded config, spelled exactly
    as the config probe prints it (the same String()
    conversion of the same typed field). This is the one
    spelling the effective record and the reload lines
    share, so what the operator reads is what was
    compared. An unregistered name returns "" (the
    registry test proves every knob name is registered).
    """
    # model
    if env_name == "MOJO_ENGINE_MODEL_PATH":
        return cfg.model.model_path
    if env_name == "MOJO_ENGINE_CONTEXT_LEN":
        return String(cfg.model.context_len)
    if env_name == "MOJO_ENGINE_GPU_BUDGET_BYTES":
        return String(cfg.model.gpu_budget_bytes)
    if env_name == "MOJO_ENGINE_GPU":
        return String(cfg.model.use_gpu)
    if env_name == "MOJO_ENGINE_RMS_EPS":
        return String(cfg.model.rms_eps)
    if env_name == "MOJO_ENGINE_ROPE_BASE":
        return String(cfg.model.rope_base)
    if env_name == "MOJO_ENGINE_ROPE_ANGLE_SOURCE":
        return cfg.model.rope_angle_source
    if env_name == "MOJO_ENGINE_LOGIT_SCALE":
        return String(cfg.model.logit_scale)
    if env_name == "MOJO_ENGINE_LOGIT_SOFTCAP":
        return String(cfg.model.logit_softcap)
    if env_name == "MOJO_ENGINE_HEAD_DIM":
        return String(cfg.model.head_dim)
    if env_name == "MOJO_ENGINE_HIDDEN":
        return String(cfg.model.hidden)
    if env_name == "MOJO_ENGINE_VOCAB":
        return String(cfg.model.vocab)
    # kv: the eight knobs cycle-3 critic fix G011 routed
    # through config/kv.mojo (they had no branch here, so
    # the effective record printed an empty value and
    # plan_reload compared "" == "" for each).
    if env_name == "MOJO_ENGINE_KV_APPEND_DIAG":
        return cfg.kv.append_diag
    if env_name == "MOJO_ENGINE_KV_APPEND_DIAG_EVERY":
        return String(cfg.kv.append_diag_every)
    if env_name == "MOJO_ENGINE_KV_GATHER_SYNC":
        return String(cfg.kv.gather_sync)
    if env_name == "MOJO_ENGINE_KV_GLOBAL_GROWTH":
        return cfg.kv.global_growth
    if env_name == "MOJO_ENGINE_KV_READ_SEAM":
        return cfg.kv.read_seam
    if env_name == "MOJO_ENGINE_ROPE_SPAN_POOL":
        return cfg.kv.rope_span_pool
    if env_name == "MOJO_ENGINE_PREFIX_ROW_MOVE":
        return String(cfg.kv.prefix_row_move)
    if env_name == "MOJO_ENGINE_GGUF_READ":
        return String(cfg.kv.gguf_read_bulk)
    # attention
    if env_name == "MOJO_ENGINE_ATTN_TILE_POSITIONS":
        return String(cfg.attention.tile_positions)
    if env_name == "MOJO_ENGINE_ATTN_MAX_SPLITS":
        return String(cfg.attention.max_splits)
    if env_name == "MOJO_ENGINE_ATTN_SPLIT_SPAN_POSITIONS":
        return String(cfg.attention.split_span_positions)
    if env_name == "MOJO_ENGINE_UPSTREAM_SCRATCH":
        return cfg.attention.upstream_scratch
    if env_name == "MOJO_ENGINE_ATTN_REDUCE":
        return cfg.attention.attn_reduce
    if env_name == "MOJO_ENGINE_ATTN_RING_DIRECT":
        return String(cfg.attention.attn_ring_direct)
    if env_name == "MOJO_ENGINE_ATTN_WIDEN":
        return cfg.attention.attn_widen
    # kernels
    if env_name == "MOJO_ENGINE_GEMV_WAVE32":
        return String(cfg.kernels.gemv_wave32)
    if env_name == "MOJO_ENGINE_FUSE_QKV":
        return String(cfg.kernels.fuse_qkv)
    if env_name == "MOJO_ENGINE_FUSE_QKV_VDR":
        return String(cfg.kernels.fuse_qkv_vdr)
    if env_name == "MOJO_ENGINE_DECODE_FUSE_ADDNORM":
        return String(cfg.kernels.decode_fuse_addnorm)
    if env_name == "MOJO_ENGINE_FUSE_GATE_UP":
        return String(cfg.kernels.fuse_gate_up)
    if env_name == "MOJO_ENGINE_FUSE_QKV_MIXED_V":
        return String(cfg.kernels.fuse_qkv_mixed_v)
    if env_name == "MOJO_ENGINE_GEMV_VDR":
        return String(cfg.kernels.gemv_vdr)
    if env_name == "MOJO_ENGINE_GEMV_Q5K_HOIST":
        return String(cfg.kernels.gemv_q5k_hoist)
    if env_name == "MOJO_ENGINE_GEMV_Q6K_R2":
        return String(cfg.kernels.gemv_q6k_r2)
    if env_name == "MOJO_ENGINE_DEQUANT_IQ_GRID":
        return String(cfg.kernels.dequant_iq_grid)
    if env_name == "MOJO_ENGINE_IQ_TABLES_DIR":
        return cfg.kernels.iq_tables_dir
    # prefill
    if env_name == "MOJO_ENGINE_PREFILL_GEMM_MIN_BATCH":
        return String(cfg.prefill.gemm_min_batch)
    if env_name == "MOJO_ENGINE_GEMM_BLOCKDECODE":
        return String(cfg.prefill.gemm_blockdecode)
    if env_name == "MOJO_ENGINE_GEMM_TILED_MIN_BATCH":
        return String(cfg.prefill.gemm_tiled_min_batch)
    if env_name == "MOJO_ENGINE_PREFILL_BATCH_MIN_TOKENS":
        return String(cfg.prefill.batch_min_tokens)
    if env_name == "MOJO_ENGINE_PREFILL_WMMA":
        return String(cfg.prefill.wmma)
    if env_name == "MOJO_ENGINE_PREFILL_WMMA_HDRCACHE":
        return String(cfg.prefill.wmma_hdrcache)
    if env_name == "MOJO_ENGINE_PREFILL_WMMA_WIDE":
        return String(cfg.prefill.wmma_wide)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16":
        return String(cfg.prefill.dequant_f16)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG":
        return String(cfg.prefill.dequant_f16_big)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST":
        return String(cfg.prefill.dequant_f16_fast)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF":
        return String(cfg.prefill.dequant_f16_dbuf)
    if env_name == "MOJO_ENGINE_PREFILL_ATTN_GQA":
        return String(cfg.prefill.attn_gqa)
    if env_name == "MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT":
        return String(cfg.prefill.attn_gqa_splitdot)
    if env_name == "MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16":
        return String(cfg.prefill.attn_upstream_bf16)
    if env_name == "MOJO_ENGINE_PREFILL_RESIDENT":
        return String(cfg.prefill.resident)
    if env_name == "MOJO_ENGINE_PREFILL_KV_APPEND_BATCH":
        return String(cfg.prefill.kv_append_batch)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA":
        return String(cfg.prefill.dequant_f16_arena)
    if env_name == "MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE":
        return String(cfg.prefill.dequant_f16_cache)
    # spec
    if env_name == "MOJO_ENGINE_SPEC_DFLASH":
        return String(cfg.spec.dflash)
    if env_name == "MOJO_ENGINE_SPEC_DRAFT_PATH":
        return cfg.spec.draft_path
    if env_name == "MOJO_ENGINE_SPEC_DEPTH":
        return String(cfg.spec.depth)
    if env_name == "MOJO_ENGINE_SPEC_BURST_MIN":
        return String(cfg.spec.burst_min)
    if env_name == "MOJO_ENGINE_SPEC_BURST_MAX":
        return String(cfg.spec.burst_max)
    if env_name == "MOJO_ENGINE_SPEC_VERIFY_MIN_T":
        return String(cfg.spec.verify_min_t)
    if env_name == "MOJO_ENGINE_SPEC_VERIFY_MAX_T":
        return String(cfg.spec.verify_max_t)
    if env_name == "MOJO_ENGINE_SPEC_VERIFY_RESIDENT":
        return String(cfg.spec.verify_resident)
    if env_name == "MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS":
        return String(cfg.spec.verify_rope_scalar_pos)
    if env_name == "MOJO_ENGINE_DFLASH_SCRATCH_POOL":
        return String(cfg.spec.dflash_scratch_pool)
    if env_name == "MOJO_ENGINE_DFLASH_INJECT_BATCHED":
        return String(cfg.spec.dflash_inject_batched)
    # lookup
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP":
        return String(cfg.lookup.enabled)
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP_MAX_MATCH":
        return String(cfg.lookup.max_match)
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP_MIN_MATCH":
        return String(cfg.lookup.min_match)
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP_MAX_PROPOSALS":
        return String(cfg.lookup.max_proposals)
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP_WINDOW":
        return String(cfg.lookup.window)
    if env_name == "MOJO_ENGINE_SPEC_LOOKUP_HISTORY":
        return String(cfg.lookup.history)
    # load_plan
    if env_name == "MOJO_ENGINE_LOAD_PLAN":
        return String(cfg.load_plan.enabled)
    if env_name == "MOJO_ENGINE_PREFIX_POOL_BYTES":
        return String(cfg.load_plan.prefix_pool_bytes)
    if env_name == "MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN":
        return String(cfg.load_plan.min_context_len)
    if env_name == "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS":
        return String(cfg.load_plan.min_draft_cache_positions)
    # prefix
    if env_name == "MOJO_ENGINE_PREFIX_CACHE":
        return String(cfg.prefix.enabled)
    if env_name == "MOJO_ENGINE_PREFIX_BLOCK_TOKENS":
        return String(cfg.prefix.block_tokens)
    if env_name == "MOJO_ENGINE_PREFIX_MAX_BLOCKS":
        return String(cfg.prefix.max_blocks)
    if env_name == "MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX":
        return String(cfg.prefix.tool_cache_max)
    # sampler
    if env_name == "MOJO_ENGINE_SAMPLE_TEMPERATURE":
        return String(cfg.sampler.temperature)
    if env_name == "MOJO_ENGINE_SAMPLE_TOP_K":
        return String(cfg.sampler.top_k)
    if env_name == "MOJO_ENGINE_SAMPLE_TOP_P":
        return String(cfg.sampler.top_p)
    if env_name == "MOJO_ENGINE_SAMPLE_SEED":
        return String(cfg.sampler.seed)
    if env_name == "MOJO_ENGINE_SAMPLE_MIN_P":
        return String(cfg.sampler.min_p)
    if env_name == "MOJO_ENGINE_SAMPLE_DISTRIBUTION":
        return cfg.sampler.distribution
    if env_name == "MOJO_ENGINE_SAMPLE_UPSTREAM_POOL":
        return String(cfg.sampler.upstream_pool)
    # dispatch
    if env_name == "MOJO_ENGINE_TUNED_DISPATCH":
        return String(cfg.dispatch.tuned_dispatch)
    if env_name == "MOJO_ENGINE_DISPATCH_TABLE":
        return cfg.dispatch.table_spec
    if env_name == "MOJO_ENGINE_DISPATCH_ARCH":
        return cfg.dispatch.arch
    # serve
    if env_name == "MOJO_ENGINE_SERVE_HOST":
        return cfg.serve.host
    if env_name == "MOJO_ENGINE_SERVE_PORT":
        return String(cfg.serve.port)
    if env_name == "MOJO_ENGINE_SERVE_MAX_BODY_BYTES":
        return String(cfg.serve.max_body_bytes)
    if env_name == "MOJO_ENGINE_SERVE_REQUEST_TIMEOUT_MS":
        return String(cfg.serve.request_timeout_ms)
    if env_name == "MOJO_ENGINE_SERVE_DEFAULT_MAX_TOKENS":
        return String(cfg.serve.default_max_tokens)
    if env_name == "MOJO_ENGINE_SERVE_MAX_TOKENS":
        return String(cfg.serve.max_tokens)
    if env_name == "MOJO_ENGINE_SERVE_DEBUG_RING_LINES":
        return String(cfg.serve.debug_ring_lines)
    if env_name == "MOJO_ENGINE_SERVE_MAX_CONTEXT_BYTES":
        return String(cfg.serve.max_context_bytes)
    if env_name == "MOJO_ENGINE_SERVE_HISTORY_DIR":
        return cfg.serve.history_dir
    if env_name == "MOJO_ENGINE_SERVE_MODELS_DIR":
        return cfg.serve.models_dir
    if env_name == "MOJO_ENGINE_SERVE_BACKEND_TARGET":
        return cfg.serve.backend_target
    if env_name == "MOJO_ENGINE_SERVE_ATTACH_WARN_TOKENS":
        return String(cfg.serve.attach_warn_tokens)
    if env_name == "MOJO_ENGINE_GPU_PEAK_BANDWIDTH_GBPS":
        return String(cfg.serve.gpu_peak_bandwidth_gbps)
    if env_name == "MOJO_ENGINE_SERVE_READ_MODE":
        return cfg.serve.read_mode
    if env_name == "MOJO_ENGINE_SERVE_HISTORY_CACHE":
        return cfg.serve.history_cache
    if env_name == "MOJO_ENGINE_SERVE_REGISTRY_CACHE":
        return cfg.serve.registry_cache
    if env_name == "MOJO_ENGINE_SERVE_MODEL_LIFETIME":
        return cfg.serve.model_lifetime
    # telemetry
    if env_name == "MOJO_ENGINE_OTEL_ENDPOINT":
        return cfg.telemetry.endpoint
    if env_name == "MOJO_ENGINE_TELEMETRY":
        return cfg.telemetry.mode
    if env_name == "MOJO_ENGINE_OTEL_FLUSH_MODE":
        return cfg.telemetry.flush_mode
    if env_name == "MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS":
        return String(cfg.telemetry.batch_max_spans)
    if env_name == "MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS":
        return String(cfg.telemetry.post_timeout_ms)
    # speedmon
    if env_name == "MOJO_ENGINE_SPEED_MONITOR":
        return String(cfg.speedmon.enabled)
    if env_name == "MOJO_ENGINE_SPEEDMON_SLICE_MS":
        return String(cfg.speedmon.slice_ms)
    if env_name == "MOJO_ENGINE_SPEEDMON_RING_SLICES":
        return String(cfg.speedmon.ring_slices)
    # reasons
    if env_name == "MOJO_ENGINE_REASON_LEDGER":
        return String(cfg.reasons.enabled)
    if env_name == "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES":
        return String(cfg.reasons.max_entries)
    # paths
    if env_name == "MOJO_ENGINE_PATH_PRESET":
        return cfg.paths.preset
    if env_name == "MOJO_ENGINE_CACHE_DTYPE":
        return cfg.paths.cache_dtype
    if env_name == "MOJO_ENGINE_CACHE_LAYOUT":
        return cfg.paths.cache_layout
    if env_name == "MOJO_ENGINE_MATMUL_OPERAND":
        return cfg.paths.matmul_operand
    if env_name == "MOJO_ENGINE_ACTIVATION_DTYPE":
        return cfg.paths.activation_dtype
    if env_name == "MOJO_ENGINE_SAMPLE_PATH":
        return cfg.paths.sample_path
    if env_name == "MOJO_ENGINE_TOKENIZER_MERGE":
        return cfg.tokenizer.merge
    return String("")


def effective_lines(cfg: EngineConfig, view: EnvView) -> List[String]:
    """The effective-settings record: one line per knob
    with its value and the source that supplied it
    (default / file / env), in registry order, plus the
    summary line. Pure formatting: emit_effective puts
    the same lines on the diag seam, and the tests assert
    on the same strings the operator sees."""
    var lines = List[String]()
    var specs = knob_specs()
    var from_default = 0
    var from_file = 0
    var from_env = 0
    for i in range(len(specs)):
        var source = view.source(specs[i].env_name)
        if source == "file":
            from_file += 1
        elif source == "env":
            from_env += 1
        else:
            from_default += 1
        lines.append(
            "config.effective knob="
            + specs[i].key
            + " value="
            + knob_value(cfg, specs[i].env_name)
            + " source="
            + source
        )
    var file_part = String("none")
    if view.settings_present:
        file_part = view.settings_path
    lines.append(
        "config.effective summary file="
        + file_part
        + " knobs="
        + String(len(specs))
        + " from_default="
        + String(from_default)
        + " from_file="
        + String(from_file)
        + " from_env="
        + String(from_env)
    )
    return lines^


def emit_effective(cfg: EngineConfig, view: EnvView) -> List[String]:
    """Emit the effective record through the diag seam
    (phase `config`), emit_plan's shape: returns the
    lines whether or not the seam is on, so tests assert
    on the same value the operator sees."""
    var lines = effective_lines(cfg, view)
    for i in range(len(lines)):
        _ = log_debug("config", lines[i])
    return lines^



struct SettingsWatch(Copyable, Movable):
    """The serve loop's change detector for the settings
    file: the (present, mtime) stamp from the last check.
    changed() re-stats and reports whether the stamp
    moved, adopting the new stamp either way, so a change
    is reported exactly once (a refused reload does not
    re-refuse on every request; the next edit is the next
    report)."""

    var path: String
    var present: Bool
    var mtime_sec: Int64
    var mtime_nsec: Int64

    def __init__(out self, path: String):
        self.path = path
        var stat = settings_stat(path)
        self.present = stat[0]
        self.mtime_sec = stat[1]
        self.mtime_nsec = stat[2]

    def changed(mut self) -> Bool:
        var stat = settings_stat(self.path)
        var moved = (
            stat[0] != self.present
            or stat[1] != self.mtime_sec
            or stat[2] != self.mtime_nsec
        )
        self.present = stat[0]
        self.mtime_sec = stat[1]
        self.mtime_nsec = stat[2]
        return moved


struct ReloadPlan(Copyable, Movable):
    """A planned live reload: the merged config the serve
    state adopts (candidate values for behavior knobs,
    running values kept for memory knobs), one diag line
    per changed knob, and the two counts."""

    var config: EngineConfig
    var lines: List[String]
    var applied: Int
    var refused: Int

    def __init__(
        out self,
        var config: EngineConfig,
        var lines: List[String],
        applied: Int,
        refused: Int,
    ):
        self.config = config^
        self.lines = lines^
        self.applied = applied
        self.refused = refused


def _copy_memory_knob(
    mut dst: EngineConfig, src: EngineConfig, env_name: String
):
    """Copy one memory knob's running value into the
    merged config. Only the registry's memory knobs are
    ever passed; an unlisted name copies nothing (the
    classification test proves the list against the
    registry)."""
    if env_name == "MOJO_ENGINE_MODEL_PATH":
        dst.model.model_path = src.model.model_path
    elif env_name == "MOJO_ENGINE_CONTEXT_LEN":
        dst.model.context_len = src.model.context_len
    elif env_name == "MOJO_ENGINE_GPU_BUDGET_BYTES":
        dst.model.gpu_budget_bytes = src.model.gpu_budget_bytes
    elif env_name == "MOJO_ENGINE_GPU":
        dst.model.use_gpu = src.model.use_gpu
    elif env_name == "MOJO_ENGINE_RMS_EPS":
        dst.model.rms_eps = src.model.rms_eps
    elif env_name == "MOJO_ENGINE_ROPE_BASE":
        dst.model.rope_base = src.model.rope_base
    elif env_name == "MOJO_ENGINE_LOGIT_SCALE":
        dst.model.logit_scale = src.model.logit_scale
    elif env_name == "MOJO_ENGINE_LOGIT_SOFTCAP":
        dst.model.logit_softcap = src.model.logit_softcap
    elif env_name == "MOJO_ENGINE_HEAD_DIM":
        dst.model.head_dim = src.model.head_dim
    elif env_name == "MOJO_ENGINE_HIDDEN":
        dst.model.hidden = src.model.hidden
    elif env_name == "MOJO_ENGINE_VOCAB":
        dst.model.vocab = src.model.vocab
    elif env_name == "MOJO_ENGINE_IQ_TABLES_DIR":
        dst.kernels.iq_tables_dir = src.kernels.iq_tables_dir
    elif env_name == "MOJO_ENGINE_SPEC_DFLASH":
        dst.spec.dflash = src.spec.dflash
    elif env_name == "MOJO_ENGINE_SPEC_DRAFT_PATH":
        dst.spec.draft_path = src.spec.draft_path
    elif env_name == "MOJO_ENGINE_LOAD_PLAN":
        dst.load_plan.enabled = src.load_plan.enabled
    elif env_name == "MOJO_ENGINE_PREFIX_POOL_BYTES":
        dst.load_plan.prefix_pool_bytes = src.load_plan.prefix_pool_bytes
    elif env_name == "MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN":
        dst.load_plan.min_context_len = src.load_plan.min_context_len
    elif env_name == "MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS":
        dst.load_plan.min_draft_cache_positions = (
            src.load_plan.min_draft_cache_positions
        )
    elif env_name == "MOJO_ENGINE_PREFIX_BLOCK_TOKENS":
        dst.prefix.block_tokens = src.prefix.block_tokens
    elif env_name == "MOJO_ENGINE_PREFIX_MAX_BLOCKS":
        dst.prefix.max_blocks = src.prefix.max_blocks
    elif env_name == "MOJO_ENGINE_KV_APPEND_DIAG":
        # The field lives on KvKnobs (cycle-3 fix G011);
        # the memory classification is what plan_reload
        # keys on, and the merged config holds the
        # running value like every other memory knob.
        dst.kv.append_diag = src.kv.append_diag
    elif env_name == "MOJO_ENGINE_KV_APPEND_DIAG_EVERY":
        dst.kv.append_diag_every = src.kv.append_diag_every
    elif env_name == "MOJO_ENGINE_KV_GATHER_SYNC":
        dst.kv.gather_sync = src.kv.gather_sync
    elif env_name == "MOJO_ENGINE_KV_GLOBAL_GROWTH":
        dst.kv.global_growth = src.kv.global_growth
    elif env_name == "MOJO_ENGINE_KV_READ_SEAM":
        dst.kv.read_seam = src.kv.read_seam
    elif env_name == "MOJO_ENGINE_ROPE_SPAN_POOL":
        dst.kv.rope_span_pool = src.kv.rope_span_pool
    elif env_name == "MOJO_ENGINE_DISPATCH_ARCH":
        dst.dispatch.arch = src.dispatch.arch
    elif env_name == "MOJO_ENGINE_SERVE_HOST":
        dst.serve.host = src.serve.host
    elif env_name == "MOJO_ENGINE_SERVE_PORT":
        dst.serve.port = src.serve.port
    elif env_name == "MOJO_ENGINE_SERVE_DEBUG_RING_LINES":
        dst.serve.debug_ring_lines = src.serve.debug_ring_lines
    elif env_name == "MOJO_ENGINE_SERVE_HISTORY_DIR":
        dst.serve.history_dir = src.serve.history_dir
    elif env_name == "MOJO_ENGINE_SERVE_MODELS_DIR":
        dst.serve.models_dir = src.serve.models_dir
    elif env_name == "MOJO_ENGINE_SERVE_BACKEND_TARGET":
        dst.serve.backend_target = src.serve.backend_target
    elif env_name == "MOJO_ENGINE_OTEL_ENDPOINT":
        dst.telemetry.endpoint = src.telemetry.endpoint
    elif env_name == "MOJO_ENGINE_TELEMETRY":
        dst.telemetry.mode = src.telemetry.mode
    elif env_name == "MOJO_ENGINE_OTEL_FLUSH_MODE":
        dst.telemetry.flush_mode = src.telemetry.flush_mode
    elif env_name == "MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS":
        dst.telemetry.batch_max_spans = src.telemetry.batch_max_spans
    elif env_name == "MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS":
        dst.telemetry.post_timeout_ms = src.telemetry.post_timeout_ms
    elif env_name == "MOJO_ENGINE_REASON_LEDGER":
        dst.reasons.enabled = src.reasons.enabled
    elif env_name == "MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES":
        dst.reasons.max_entries = src.reasons.max_entries
    elif env_name == "MOJO_ENGINE_SERVE_HISTORY_CACHE":
        dst.serve.history_cache = src.serve.history_cache
    elif env_name == "MOJO_ENGINE_SERVE_REGISTRY_CACHE":
        dst.serve.registry_cache = src.serve.registry_cache
    elif env_name == "MOJO_ENGINE_SERVE_MODEL_LIFETIME":
        dst.serve.model_lifetime = src.serve.model_lifetime
    elif env_name == "MOJO_ENGINE_PATH_PRESET":
        dst.paths.preset = src.paths.preset
    elif env_name == "MOJO_ENGINE_CACHE_DTYPE":
        dst.paths.cache_dtype = src.paths.cache_dtype
    elif env_name == "MOJO_ENGINE_CACHE_LAYOUT":
        dst.paths.cache_layout = src.paths.cache_layout
    elif env_name == "MOJO_ENGINE_ACTIVATION_DTYPE":
        dst.paths.activation_dtype = src.paths.activation_dtype
    elif env_name == "MOJO_ENGINE_SAMPLE_PATH":
        dst.paths.sample_path = src.paths.sample_path


def plan_reload(
    running: EngineConfig, candidate: EngineConfig
) raises -> ReloadPlan:
    """Plan a live reload of candidate over running. Both
    configs are already fully validated (each came from
    the load orchestrator). The merged config takes the
    candidate's behavior values and keeps the running
    memory values; every changed knob gets exactly one
    line, applied or refused by name
    (settings_reload_restart_required), so no knob is
    ever silently held and none is half-applied.

    The cross-class rules are re-checked on the merged
    config: the merged paths combination is re-resolved
    as a whole (resolve_paths plus the upstream-attention
    combination law, cycle-2 critic fix G083: a behavior
    knob, prefill attn_upstream_bf16, against a memory
    knob, the paths cache dtype), and the draft-source
    exclusivity (a behavior knob, lookup, against a
    memory knob, dflash) is re-checked beside it: a merge
    that would violate either refuses the whole reload
    with the orchestrator's own error, rather than
    adopting a config load() would refuse.
    """
    var merged = candidate.copy()
    var specs = knob_specs()
    for i in range(len(specs)):
        if specs[i].memory:
            _copy_memory_knob(merged, running, specs[i].env_name)
    var resolved = resolve_paths(merged.paths)
    check_upstream_attn_combination(
        attn_route_name(merged.prefill.attn_upstream_bf16),
        resolved.cache_dtype,
    )
    if merged.lookup.enabled and merged.spec.dflash:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_LOOKUP and"
            " MOJO_ENGINE_SPEC_DFLASH each select a draft"
            " source; set only one"
        )
    var lines = List[String]()
    var applied = 0
    var refused = 0
    for i in range(len(specs)):
        var old_value = knob_value(running, specs[i].env_name)
        var new_value = knob_value(candidate, specs[i].env_name)
        if old_value == new_value:
            continue
        if specs[i].memory:
            refused += 1
            lines.append(
                "settings_reload_restart_required knob="
                + specs[i].key
                + " running="
                + old_value
                + " requested="
                + new_value
            )
        else:
            applied += 1
            lines.append(
                "settings_reload_applied knob="
                + specs[i].key
                + " old="
                + old_value
                + " new="
                + new_value
            )
    return ReloadPlan(merged^, lines^, applied, refused)
