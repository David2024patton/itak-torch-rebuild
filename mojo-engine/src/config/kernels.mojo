# config/kernels.mojo - the kernels module's knobs: the
# kernel-variant experiment flags (Wave F1-B and the
# tuning wave). The dispatch table (config/dispatch.mojo)
# resolves these flags at model construction when tuned
# dispatch is on; this file owns their defaults and
# parsers only.
#
# Owns: KernelsKnobs, its defaults, its parse_* defs, and
# load_kernels. No cross-knob validation.

from config.core import EnvView, parse_flag

# Wave F1-B experiment flags (2026-11-29): the wave32-striped
# GEMV variants and the QKV / Gate-Up fused projection
# launches. Experiments behind flags, off by default (the
# repo rule): each earns a default only with card proof filed
# in this repo. The env spellings are exactly "0" and "1";
# anything else is refused by name (see parse_flag in
# config/core.mojo).
comptime DEFAULT_GEMV_WAVE32 = False
comptime DEFAULT_FUSE_QKV = False
comptime DEFAULT_FUSE_GATE_UP = False

# Tuning wave flag (2026-11-29, C1), under the same law
# (own env var, shared strict parser, off by default, earns
# a default only with card proof): FUSE_QKV_MIXED_V lets the
# fused QKV launch serve a checkpoint whose V tensors are not
# uniformly Q6_K, by dispatching the V segment per tensor
# type (Q6_K via the tuned pattern, Q4_K via the Q4_K
# block-dot route the Q/K segments already use).
comptime DEFAULT_FUSE_QKV_MIXED_V = False

# Tuning wave flag (2026-11-29, C2), under the same law:
# GEMV_VDR routes the decode GEMVs (Q4_K, Q5_K, Q6_K)
# through the wider-load VDR kernel variants (block 0007's
# recipe: more elements per thread plus the grid-stall pad).
comptime DEFAULT_GEMV_VDR = False

# Beat-It Wave 11 flag (2026-12-01), under the same law:
# GEMV_Q5K_HOIST routes the Q5_K head GEMV (the output
# projection) through the hoisted-header VDR kernel
# (q5k_gemv_kernel_vdr_hoist: each super-block's header
# and qh word loaded once per row instead of once per
# half; bit-identical to the VDR kernel by construction).
# A variant of the VDR route for Q5_K: it engages only
# when the Q5_K decode GEMV resolves to VDR. The _set
# record rides along (the wave-9 pattern) so dispatch
# can tell an operator's explicit 0 (the named opt-out
# that vetoes the table's promotion) from the default.
comptime DEFAULT_GEMV_Q5K_HOIST = False


struct KernelsKnobs(Copyable, Movable):
    """The kernels module's values: the variant flags.

    fuse_gate_up_set records whether the operator set
    MOJO_ENGINE_FUSE_GATE_UP in either layer (env or
    settings file). Beat-It Wave 9 (2026-12-01): the
    dispatch table's gate/up resolution asks for the
    separate-VDR-pair variant by name, and an explicit
    operator setting of the fused launch is the named
    opt-out that vetoes it, so dispatch must be able to
    tell "the operator chose this" from "the default
    happens to hold it" (the prefill module's _set
    pattern, carried to this one flag)."""

    var gemv_wave32: Bool
    var fuse_qkv: Bool
    var fuse_gate_up: Bool
    var fuse_gate_up_set: Bool
    var fuse_qkv_mixed_v: Bool
    var gemv_vdr: Bool
    var gemv_q5k_hoist: Bool
    var gemv_q5k_hoist_set: Bool

    def __init__(
        out self,
        gemv_wave32: Bool = DEFAULT_GEMV_WAVE32,
        fuse_qkv: Bool = DEFAULT_FUSE_QKV,
        fuse_gate_up: Bool = DEFAULT_FUSE_GATE_UP,
        fuse_gate_up_set: Bool = False,
        fuse_qkv_mixed_v: Bool = DEFAULT_FUSE_QKV_MIXED_V,
        gemv_vdr: Bool = DEFAULT_GEMV_VDR,
        gemv_q5k_hoist: Bool = DEFAULT_GEMV_Q5K_HOIST,
        gemv_q5k_hoist_set: Bool = False,
    ):
        self.gemv_wave32 = gemv_wave32
        self.fuse_qkv = fuse_qkv
        self.fuse_gate_up = fuse_gate_up
        self.fuse_gate_up_set = fuse_gate_up_set
        self.fuse_qkv_mixed_v = fuse_qkv_mixed_v
        self.gemv_vdr = gemv_vdr
        self.gemv_q5k_hoist = gemv_q5k_hoist
        self.gemv_q5k_hoist_set = gemv_q5k_hoist_set


def parse_gemv_wave32(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_WAVE32: run the decode GEMVs through
    the wave32-striped kernel variants (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_WAVE32")


def parse_fuse_qkv(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV: one fused launch for the Q, K, V
    projections of a decode layer (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV")


def parse_fuse_gate_up(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_GATE_UP: one fused launch for the FFN
    gate and up projections of a decode layer (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_GATE_UP")


def parse_fuse_qkv_mixed_v(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV_MIXED_V: the fused QKV launch
    dispatches its V segment per tensor type, so Q4_K V
    tensors are fusable too (Tuning wave C1)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV_MIXED_V")


def parse_gemv_vdr(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_VDR: run the decode GEMVs through
    the wider-load VDR kernel variants (Tuning wave C2)."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_VDR")


def parse_gemv_q5k_hoist(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_Q5K_HOIST: run the Q5_K head GEMV
    through the hoisted-header VDR kernel (Beat-It
    Wave 11). An explicit 0 is the named opt-out that
    vetoes the dispatch table's promotion."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_Q5K_HOIST")


def load_kernels(view: EnvView) raises -> KernelsKnobs:
    """The kernels module's values: the recorded defaults,
    each overridden by its env value when the view has one.
    """
    var knobs = KernelsKnobs()
    var raw_wave32 = view.get("MOJO_ENGINE_GEMV_WAVE32")
    if raw_wave32:
        knobs.gemv_wave32 = parse_gemv_wave32(raw_wave32.value())
    var raw_fuse_qkv = view.get("MOJO_ENGINE_FUSE_QKV")
    if raw_fuse_qkv:
        knobs.fuse_qkv = parse_fuse_qkv(raw_fuse_qkv.value())
    var raw_fuse_gate_up = view.get("MOJO_ENGINE_FUSE_GATE_UP")
    if raw_fuse_gate_up:
        knobs.fuse_gate_up = parse_fuse_gate_up(raw_fuse_gate_up.value())
        knobs.fuse_gate_up_set = True
    var raw_mixed_v = view.get("MOJO_ENGINE_FUSE_QKV_MIXED_V")
    if raw_mixed_v:
        knobs.fuse_qkv_mixed_v = parse_fuse_qkv_mixed_v(raw_mixed_v.value())
    var raw_vdr = view.get("MOJO_ENGINE_GEMV_VDR")
    if raw_vdr:
        knobs.gemv_vdr = parse_gemv_vdr(raw_vdr.value())
    var raw_q5k_hoist = view.get("MOJO_ENGINE_GEMV_Q5K_HOIST")
    if raw_q5k_hoist:
        knobs.gemv_q5k_hoist = parse_gemv_q5k_hoist(raw_q5k_hoist.value())
        knobs.gemv_q5k_hoist_set = True
    return knobs^
