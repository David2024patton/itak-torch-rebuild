# config/kv.mojo - the kv module's knobs: the host and
# device KV caches' own toggles, the prefix row-move
# route, the GPU runtime's RoPE span pool, and the GGUF
# read route (cycle-3 critic fix G011, S3-F1 / S1-41 /
# S2E-F4).
#
# Owns: KvKnobs, its defaults, its parse_* defs, and
# load_kv. Before this module existed, all eight knobs
# were registered in knob_specs() but had no
# EngineConfig field and no knob_value() branch, and
# their consumers read the process environment directly
# in their owning modules, so settings-file values were
# silently ignored and the effective record printed an
# empty value for each. Now the eight load through the
# config seam like every other knob, and the owning
# modules' resolvers read through env_or_file_value
# below, which layers the settings file under the
# environment with the seam's precedence, so a file
# value reaches the consumer and the environment still
# overrides it.
#
# CLASS (settings registry): all eight are behavior
# class in the registry as filed: they steer future
# work at construction and size nothing in the config
# itself, so plan_reload takes them from the candidate
# copy and no _copy_memory_knob branch is owed.

from std.os import getenv

from config.core import EnvView, _parse_positive
from config.settings import load_settings_file, settings_file_path

comptime DEFAULT_KV_APPEND_DIAG = "off"
comptime DEFAULT_KV_APPEND_DIAG_EVERY = 0
comptime DEFAULT_KV_GATHER_SYNC = False
comptime DEFAULT_KV_GLOBAL_GROWTH = "append"
comptime DEFAULT_KV_READ_SEAM = "copy"
comptime DEFAULT_ROPE_SPAN_POOL = "per_call"
comptime DEFAULT_PREFIX_ROW_MOVE = True
comptime DEFAULT_GGUF_READ = False


struct KvKnobs(Copyable, Movable):
    """The kv module's values: the eight knobs that
    bypassed the settings seam before G011."""

    var append_diag: String
    var append_diag_every: Int
    var gather_sync: Bool
    var global_growth: String
    var read_seam: String
    var rope_span_pool: String
    var prefix_row_move: Bool
    var gguf_read_bulk: Bool

    def __init__(
        out self,
        append_diag: String = DEFAULT_KV_APPEND_DIAG,
        append_diag_every: Int = DEFAULT_KV_APPEND_DIAG_EVERY,
        gather_sync: Bool = DEFAULT_KV_GATHER_SYNC,
        global_growth: String = DEFAULT_KV_GLOBAL_GROWTH,
        read_seam: String = DEFAULT_KV_READ_SEAM,
        rope_span_pool: String = DEFAULT_ROPE_SPAN_POOL,
        prefix_row_move: Bool = DEFAULT_PREFIX_ROW_MOVE,
        gguf_read_bulk: Bool = DEFAULT_GGUF_READ,
    ):
        self.append_diag = append_diag
        self.append_diag_every = append_diag_every
        self.gather_sync = gather_sync
        self.global_growth = global_growth
        self.read_seam = read_seam
        self.rope_span_pool = rope_span_pool
        self.prefix_row_move = prefix_row_move
        self.gguf_read_bulk = gguf_read_bulk


def env_or_file_value(name: String) raises -> String:
    """One knob's raw value for the owning modules'
    resolvers: the environment when it supplies a
    non-empty value, else the settings file's value,
    else "" (unset). This is the EnvView precedence
    (compiled default < settings file < environment)
    stated for consumers that resolve at construction
    and hold no EngineConfig: a settings-file value now
    reaches them, and the environment still wins. The
    file is consulted per call, exactly as the
    resolvers consulted the environment per call
    before; an absent file is a result, not an error,
    and a malformed one refuses by name from the
    settings parser, as a load would."""
    var raw = getenv(name)
    if raw != "":
        return raw
    var sf = load_settings_file(settings_file_path())
    var from_file = sf.values.get(name)
    if from_file:
        return from_file.value()
    return String("")


def parse_kv_append_diag(raw: String) raises -> String:
    """MOJO_ENGINE_KV_APPEND_DIAG: off | sampled |
    every (kv/cache.mojo's resolver refusal text)."""
    if raw == "off" or raw == "sampled" or raw == "every":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_APPEND_DIAG must"
        " be off, sampled, or every, got '"
        + raw
        + "'"
    )


def parse_kv_append_diag_every(raw: String) raises -> Int:
    """MOJO_ENGINE_KV_APPEND_DIAG_EVERY: the sampled
    mode's stride, a positive integer."""
    return _parse_positive(raw, "MOJO_ENGINE_KV_APPEND_DIAG_EVERY")


def parse_kv_gather_sync(raw: String) raises -> Bool:
    """MOJO_ENGINE_KV_GATHER_SYNC: standing | queued
    (gpu/device_kv.mojo's resolver refusal text)."""
    if raw == "standing":
        return False
    if raw == "queued":
        return True
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_GATHER_SYNC must"
        " be standing or queued, got '"
        + raw
        + "'"
    )


def parse_kv_global_growth(raw: String) raises -> String:
    """MOJO_ENGINE_KV_GLOBAL_GROWTH: append |
    prealloc_context (kv/cache.mojo's refusal text)."""
    if raw == "append" or raw == "prealloc_context":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_GLOBAL_GROWTH must"
        " be append or prealloc_context, got '"
        + raw
        + "'"
    )


def parse_kv_read_seam(raw: String) raises -> String:
    """MOJO_ENGINE_KV_READ_SEAM: copy | borrow
    (kv/cache.mojo's resolver refusal text)."""
    if raw == "copy" or raw == "borrow":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_KV_READ_SEAM must"
        " be copy or borrow, got '"
        + raw
        + "'"
    )


def parse_rope_span_pool(raw: String) raises -> String:
    """MOJO_ENGINE_ROPE_SPAN_POOL: per_call | ring4
    (gpu/context.mojo's resolver refusal text)."""
    if raw == "per_call" or raw == "ring4":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_ROPE_SPAN_POOL must"
        " be per_call or ring4, got '"
        + raw
        + "'"
    )


def parse_prefix_row_move(raw: String) raises -> Bool:
    """MOJO_ENGINE_PREFIX_ROW_MOVE: bulk | seam; the
    unset default is bulk (kv/prefix.mojo's resolver
    refusal text)."""
    if raw == "bulk":
        return True
    if raw == "seam":
        return False
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_PREFIX_ROW_MOVE must"
        " be seam or bulk, got '"
        + raw
        + "'"
    )


def parse_gguf_read(raw: String) raises -> Bool:
    """MOJO_ENGINE_GGUF_READ: staged | bulk; the unset
    default is staged (gguf/loader.mojo's resolver
    refusal text)."""
    if raw == "staged":
        return False
    if raw == "bulk":
        return True
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_GGUF_READ must be"
        " staged or bulk, got '"
        + raw
        + "'"
    )


def load_kv(view: EnvView) raises -> KvKnobs:
    """The kv module's values: the recorded defaults,
    each overridden by its env-or-file value when the
    view has one."""
    var knobs = KvKnobs()
    var raw_diag = view.get("MOJO_ENGINE_KV_APPEND_DIAG")
    if raw_diag:
        knobs.append_diag = parse_kv_append_diag(raw_diag.value())
    var raw_every = view.get("MOJO_ENGINE_KV_APPEND_DIAG_EVERY")
    if raw_every:
        knobs.append_diag_every = parse_kv_append_diag_every(
            raw_every.value()
        )
    var raw_gather = view.get("MOJO_ENGINE_KV_GATHER_SYNC")
    if raw_gather:
        knobs.gather_sync = parse_kv_gather_sync(raw_gather.value())
    var raw_growth = view.get("MOJO_ENGINE_KV_GLOBAL_GROWTH")
    if raw_growth:
        knobs.global_growth = parse_kv_global_growth(raw_growth.value())
    var raw_seam = view.get("MOJO_ENGINE_KV_READ_SEAM")
    if raw_seam:
        knobs.read_seam = parse_kv_read_seam(raw_seam.value())
    var raw_pool = view.get("MOJO_ENGINE_ROPE_SPAN_POOL")
    if raw_pool:
        knobs.rope_span_pool = parse_rope_span_pool(raw_pool.value())
    var raw_move = view.get("MOJO_ENGINE_PREFIX_ROW_MOVE")
    if raw_move:
        knobs.prefix_row_move = parse_prefix_row_move(raw_move.value())
    var raw_read = view.get("MOJO_ENGINE_GGUF_READ")
    if raw_read:
        knobs.gguf_read_bulk = parse_gguf_read(raw_read.value())
    return knobs^
