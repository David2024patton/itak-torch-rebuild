# config/spec.mojo - the spec module's knobs: speculative
# decoding, DFlash first (Wave PL-SPEC).
#
# Owns: SpecKnobs, its defaults, its parse_* defs,
# load_spec, and validate_spec (the burst range, the
# depth inside it, the verify T range). The draft-source
# exclusivity rule (this module's dflash flag vs the
# lookup module's flag) is cross-module and lives in the
# core orchestrator.

from config.core import EnvView, _parse_positive, parse_flag, parse_nonempty_text

# Wave PL-SPEC knobs (2026-11-29): speculative decoding,
# DFlash first. Everything off / inert by default: the flag
# earns a default only with card proof filed in this repo
# (the F1-B rule). The burst rule for adaptive draft length
# (harvested design note (b) in the F1-B wave note, from the
# Astral study): +1 draft token after a fully accepted round,
# -1 after an early reject, clamped to
# [DEFAULT_SPEC_BURST_MIN, DEFAULT_SPEC_BURST_MAX] = [2, 6];
# DEFAULT_SPEC_DEPTH is where the length starts. The verify
# block runs T tokens per weight read through the dedicated
# small-T verify GEMV class (harvested note (a)); its legal
# T range is [DEFAULT_SPEC_VERIFY_MIN_T,
# DEFAULT_SPEC_VERIFY_MAX_T] = [2, 8], a config range, not a
# compiled-in constant. spec_draft_path names the draft GGUF;
# empty means no draft file configured, and requesting the
# flag with no path refuses BY NAME at session build
# (spec_draft_not_loaded), never a silent plain fallback.
comptime DEFAULT_SPEC_DFLASH = False
comptime DEFAULT_SPEC_DRAFT_PATH = ""
comptime DEFAULT_SPEC_DEPTH = 4
comptime DEFAULT_SPEC_BURST_MIN = 2
comptime DEFAULT_SPEC_BURST_MAX = 6
comptime DEFAULT_SPEC_VERIFY_MIN_T = 2
comptime DEFAULT_SPEC_VERIFY_MAX_T = 8

# MOJO_ENGINE_SPEC_VERIFY_RESIDENT (Beat-It Wave 10):
# run the speculative verify forward device-resident -
# the block's embeddings gathered in one launch, the
# embedding norm on device, the verify layer chain
# buffer to buffer (spec/gpu_verify.mojo's
# gpu_layer_step_verify_buf, with the batched KV append
# on its no-wrap route), the captures staged on device
# and downloaded once, and only the finish (the full
# logits block or the per-row argmax) leaving the
# device at the end, where the host-chained route loops
# the embedding per token on the host, round-trips the
# norm, and uploads plus synchronizing-downloads at
# every one of the 52 layers. The flag is a ROUTE of
# its own at the verify seam: it changes where the
# block lives, never the arithmetic (every stage is
# the host route's own kernel over the same values;
# Float32 copies are exact), so its outputs are
# bit-identical to the host-chained route's. The
# host-chained route is the named fallback
# (MOJO_ENGINE_SPEC_VERIFY_RESIDENT=0). Same law as
# every experiment flag here: off by default, the
# strict "0"/"1" spellings only, and a default is
# earned only with card proof filed in this repo.
comptime DEFAULT_SPEC_VERIFY_RESIDENT = False

# MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS (cycle-2 fix
# G324): the verify RoPE computes positions in-kernel
# from scalars (ops.rope.rope_kernel_scalar_pos)
# instead of building and uploading a private positions
# buffer per call. Off by default; the standing
# private-buffer route is the named opt-out.
comptime DEFAULT_SPEC_VERIFY_ROPE_SCALAR_POS = False

# MOJO_ENGINE_DFLASH_SCRATCH_POOL (cycle-2 fix G178):
# the DFlash device forward's scratch buffers come from
# the runtime scratch pool (acquire_f32 / release_f32)
# instead of a fresh zero-filled allocation per buffer
# per call. Every routed buffer is a full-write
# consumer (the pool's contract), so the undefined
# contents are never read. Off by default; off is the
# standing create_zero route, launch-for-launch.
comptime DEFAULT_SPEC_DFLASH_SCRATCH_POOL = False

# MOJO_ENGINE_DFLASH_INJECT_BATCHED (cycle-2 fix
# G180): inject_device scatters each layer's K/V rows
# straight from the stacked per-layer buffers into the
# device cache with one scatter kernel launch per layer,
# instead of the per-(row, layer) slice/place assembly
# plus per-row inserts. Off by default; off is the
# standing assembly loop, launch-for-launch.
comptime DEFAULT_SPEC_DFLASH_INJECT_BATCHED = False


struct SpecKnobs(Copyable, Movable):
    """The spec module's values.

    verify_resident_set records whether the operator
    set MOJO_ENGINE_SPEC_VERIFY_RESIDENT at all
    (Beat-It Wave 10): the flag's value alone cannot
    tell an explicit 0 from the unset default, and the
    dispatch precedence rule needs the difference: an
    explicit 0 is an opt-out of the table's resident
    verify rows. The prefill module's _set record
    pattern (PrefillKnobs), carried to this module.
    """

    var dflash: Bool
    var draft_path: String
    var depth: Int
    var burst_min: Int
    var burst_max: Int
    var verify_min_t: Int
    var verify_max_t: Int
    var verify_resident: Bool
    var verify_resident_set: Bool
    var verify_rope_scalar_pos: Bool
    var dflash_scratch_pool: Bool
    var dflash_inject_batched: Bool

    def __init__(
        out self,
        dflash: Bool = DEFAULT_SPEC_DFLASH,
        draft_path: String = DEFAULT_SPEC_DRAFT_PATH,
        depth: Int = DEFAULT_SPEC_DEPTH,
        burst_min: Int = DEFAULT_SPEC_BURST_MIN,
        burst_max: Int = DEFAULT_SPEC_BURST_MAX,
        verify_min_t: Int = DEFAULT_SPEC_VERIFY_MIN_T,
        verify_max_t: Int = DEFAULT_SPEC_VERIFY_MAX_T,
        verify_resident: Bool = DEFAULT_SPEC_VERIFY_RESIDENT,
        verify_resident_set: Bool = False,
        verify_rope_scalar_pos: Bool = DEFAULT_SPEC_VERIFY_ROPE_SCALAR_POS,
        dflash_scratch_pool: Bool = DEFAULT_SPEC_DFLASH_SCRATCH_POOL,
        dflash_inject_batched: Bool = DEFAULT_SPEC_DFLASH_INJECT_BATCHED,
    ):
        self.dflash = dflash
        self.draft_path = draft_path
        self.depth = depth
        self.burst_min = burst_min
        self.burst_max = burst_max
        self.verify_min_t = verify_min_t
        self.verify_max_t = verify_max_t
        self.verify_resident = verify_resident
        self.verify_resident_set = verify_resident_set
        self.verify_rope_scalar_pos = verify_rope_scalar_pos
        self.dflash_scratch_pool = dflash_scratch_pool
        self.dflash_inject_batched = dflash_inject_batched


def parse_spec_dflash(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_DFLASH: run generation through the
    speculative draft/verify loop (DFlash draft)."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_DFLASH")


def parse_spec_draft_path(raw: String) raises -> String:
    """MOJO_ENGINE_SPEC_DRAFT_PATH: the draft GGUF path."""
    return parse_nonempty_text(raw, "MOJO_ENGINE_SPEC_DRAFT_PATH")


def parse_spec_depth(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_DEPTH: the starting draft length."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_DEPTH")


def parse_spec_burst_min(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MIN: adaptive draft length floor."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MIN")


def parse_spec_burst_max(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_BURST_MAX: adaptive draft length cap."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_BURST_MAX")


def parse_spec_verify_min_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MIN_T: smallest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MIN_T")


def parse_spec_verify_max_t(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEC_VERIFY_MAX_T: largest legal verify
    block width for the small-T verify GEMV class."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEC_VERIFY_MAX_T")


def parse_spec_verify_resident(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEC_VERIFY_RESIDENT: run the verify
    forward device-resident (Beat-It Wave 10)."""
    return parse_flag(raw, "MOJO_ENGINE_SPEC_VERIFY_RESIDENT")


def parse_spec_dflash_scratch_pool(raw: String) raises -> Bool:
    """MOJO_ENGINE_DFLASH_SCRATCH_POOL: route the DFlash
    device forward's scratch through the runtime pool
    (cycle-2 fix G178)."""
    return parse_flag(raw, "MOJO_ENGINE_DFLASH_SCRATCH_POOL")


def parse_spec_dflash_inject_batched(raw: String) raises -> Bool:
    """MOJO_ENGINE_DFLASH_INJECT_BATCHED: scatter inject
    rows into the device cache without per-row assembly
    (cycle-2 fix G180)."""
    return parse_flag(raw, "MOJO_ENGINE_DFLASH_INJECT_BATCHED")


def parse_verify_rope_scalar_pos(raw: String) raises -> Bool:
    """MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS: compute the
    verify RoPE positions in-kernel from scalars
    (cycle-2 fix G324)."""
    return parse_flag(raw, "MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS")


def load_spec(view: EnvView) raises -> SpecKnobs:
    """The spec module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = SpecKnobs()
    var raw_spec = view.get("MOJO_ENGINE_SPEC_DFLASH")
    if raw_spec:
        knobs.dflash = parse_spec_dflash(raw_spec.value())
    var raw_draft_path = view.get("MOJO_ENGINE_SPEC_DRAFT_PATH")
    if raw_draft_path:
        knobs.draft_path = parse_spec_draft_path(raw_draft_path.value())
    var raw_depth = view.get("MOJO_ENGINE_SPEC_DEPTH")
    if raw_depth:
        knobs.depth = parse_spec_depth(raw_depth.value())
    var raw_burst_min = view.get("MOJO_ENGINE_SPEC_BURST_MIN")
    if raw_burst_min:
        knobs.burst_min = parse_spec_burst_min(raw_burst_min.value())
    var raw_burst_max = view.get("MOJO_ENGINE_SPEC_BURST_MAX")
    if raw_burst_max:
        knobs.burst_max = parse_spec_burst_max(raw_burst_max.value())
    var raw_vmin = view.get("MOJO_ENGINE_SPEC_VERIFY_MIN_T")
    if raw_vmin:
        knobs.verify_min_t = parse_spec_verify_min_t(raw_vmin.value())
    var raw_vmax = view.get("MOJO_ENGINE_SPEC_VERIFY_MAX_T")
    if raw_vmax:
        knobs.verify_max_t = parse_spec_verify_max_t(raw_vmax.value())
    var raw_vres = view.get("MOJO_ENGINE_SPEC_VERIFY_RESIDENT")
    if raw_vres:
        knobs.verify_resident = parse_spec_verify_resident(
            raw_vres.value()
        )
        knobs.verify_resident_set = True
    var raw_vrope = view.get("MOJO_ENGINE_VERIFY_ROPE_SCALAR_POS")
    if raw_vrope:
        knobs.verify_rope_scalar_pos = parse_verify_rope_scalar_pos(
            raw_vrope.value()
        )
    var raw_dpool = view.get("MOJO_ENGINE_DFLASH_SCRATCH_POOL")
    if raw_dpool:
        knobs.dflash_scratch_pool = parse_spec_dflash_scratch_pool(
            raw_dpool.value()
        )
    var raw_dinj = view.get("MOJO_ENGINE_DFLASH_INJECT_BATCHED")
    if raw_dinj:
        knobs.dflash_inject_batched = parse_spec_dflash_inject_batched(
            raw_dinj.value()
        )
    return knobs^


def validate_spec(knobs: SpecKnobs) raises:
    """The spec module's cross-knob rules: the burst range
    must be a range, the starting depth must sit inside
    it, and the verify T range must be a range. Each
    refusal names the knobs involved."""
    if knobs.burst_min > knobs.burst_max:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_BURST_MIN ("
            + String(knobs.burst_min)
            + ") exceeds MOJO_ENGINE_SPEC_BURST_MAX ("
            + String(knobs.burst_max)
            + ")"
        )
    if knobs.depth < knobs.burst_min or knobs.depth > knobs.burst_max:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_DEPTH ("
            + String(knobs.depth)
            + ") is outside the burst range ["
            + String(knobs.burst_min)
            + ", "
            + String(knobs.burst_max)
            + "]"
        )
    if knobs.verify_min_t > knobs.verify_max_t:
        raise Error(
            "mojo_engine_config: MOJO_ENGINE_SPEC_VERIFY_MIN_T ("
            + String(knobs.verify_min_t)
            + ") exceeds MOJO_ENGINE_SPEC_VERIFY_MAX_T ("
            + String(knobs.verify_max_t)
            + ")"
        )
