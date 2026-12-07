# config/kernels.mojo - the kernels module's knobs: the
# kernel-variant experiment flags (Wave F1-B and the
# tuning wave). The dispatch table (config/dispatch.mojo)
# resolves these flags at model construction when tuned
# dispatch is on; this file owns their defaults and
# parsers only.
#
# Owns: KernelsKnobs, its defaults, its parse_* defs, and
# load_kernels, and validate_kernels (the
# FUSE_QKV_VDR-requires-FUSE_QKV rule).

from config.core import EnvView, parse_flag, parse_nonempty_text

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
# MOJO_ENGINE_DECODE_FUSE_ADDNORM (cycle-2 fix G052):
# the decode layer step's two norm+residual-add pairs
# and the Q/K norm+RoPE chain run as fused kernels
# (one launch per pair, one for the whole Q/K chain)
# instead of the standing separate launches. Off is
# the standing route, launch for launch.
comptime DEFAULT_DECODE_FUSE_ADDNORM = False

# Cycle-2 critic fix G196 flag (S5 S01-F3), under the
# same law: FUSE_QKV_VDR routes the fused QKV kernel's
# Q6_K V segment through the staged VDR kernel
# (qkv_gemv_kernel_vdr in kernels/qkv_gemv.mojo: the
# block's 16 scales staged once per group instead of
# re-fetched per thread; V rows bit-identical to the
# standing Q6_K VDR GEMV). A variant of the fused route:
# validate_kernels refuses it by name without
# MOJO_ENGINE_FUSE_QKV. Off by default; 0 reads back
# qkv_gemv_kernel exactly.
comptime DEFAULT_FUSE_QKV_VDR = False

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

# Critic panel cycle 1, group L172 flag (2026-12-03),
# under the same law: GEMV_Q6K_R2 routes the Q6_K decode
# GEMVs (the down projection and the V projection)
# through the 2-row shared-scale-staging VDR variant
# (q6k_gemv_kernel_vdr_r2 in kernels/q6k_gemv_r2.mojo:
# one workgroup serves a row pair, each super-block's
# scales staged in shared memory once instead of
# re-fetched per thread; bit-identical to the VDR
# kernel by construction). A variant of the VDR route
# for Q6_K: it engages only when the Q6_K decode GEMV
# resolves to VDR, and only when the operator turns
# this knob on - the dispatch table carries the
# q6k_vdr_r2 row as data but never asks for it on its
# own (default unchanged). The _set record rides along
# (the wave-9 pattern) so dispatch can tell an
# operator's explicit 0 (the named opt-out) from the
# default.
comptime DEFAULT_GEMV_Q6K_R2 = False

# IQ decode switch (2026-12-02), under David's switches
# rule: the tabled IQ decoders (kernels/iq) land behind
# this switch, ON by default because the decode is
# proven against the reference formula on host; an
# explicit 0 is the named opt-out and reads back the
# pre-decoder behavior exactly (tabled IQ slots load as
# bytes only and refuse at compute as
# model_unsupported_dtype, and the tabled dispatcher
# refuses as dequant_unsupported_dtype). The switch is
# named for the grid family it landed with; its coverage
# is every type decoded through the kernels/iq tables,
# which since the IQ4_XS follow-on (2026-12-02) includes
# IQ4_XS, the family's scalar-codebook member. The _set
# record rides along so callers can tell an operator's
# explicit setting from the default.
comptime DEFAULT_DEQUANT_IQ_GRID = True

# Where the grid IQ codebook tables live (data files owned
# by kernels/iq/tables/). A path, taken as-is like
# MODEL_PATH; relative paths resolve against the process
# working directory, and the engine's runners run from the
# engine root, where this default points at the committed
# tables.
comptime DEFAULT_IQ_TABLES_DIR = "src/kernels/iq/tables"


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
    var fuse_qkv_vdr: Bool
    var fuse_gate_up: Bool
    var fuse_gate_up_set: Bool
    var fuse_qkv_mixed_v: Bool
    var gemv_vdr: Bool
    var gemv_q5k_hoist: Bool
    var gemv_q5k_hoist_set: Bool
    var gemv_q6k_r2: Bool
    var gemv_q6k_r2_set: Bool
    var decode_fuse_addnorm: Bool
    var dequant_iq_grid: Bool
    var dequant_iq_grid_set: Bool
    var iq_tables_dir: String

    def __init__(
        out self,
        gemv_wave32: Bool = DEFAULT_GEMV_WAVE32,
        fuse_qkv: Bool = DEFAULT_FUSE_QKV,
        fuse_qkv_vdr: Bool = DEFAULT_FUSE_QKV_VDR,
        fuse_gate_up: Bool = DEFAULT_FUSE_GATE_UP,
        fuse_gate_up_set: Bool = False,
        fuse_qkv_mixed_v: Bool = DEFAULT_FUSE_QKV_MIXED_V,
        gemv_vdr: Bool = DEFAULT_GEMV_VDR,
        gemv_q5k_hoist: Bool = DEFAULT_GEMV_Q5K_HOIST,
        gemv_q5k_hoist_set: Bool = False,
        gemv_q6k_r2: Bool = DEFAULT_GEMV_Q6K_R2,
        gemv_q6k_r2_set: Bool = False,
        decode_fuse_addnorm: Bool = DEFAULT_DECODE_FUSE_ADDNORM,
        dequant_iq_grid: Bool = DEFAULT_DEQUANT_IQ_GRID,
        dequant_iq_grid_set: Bool = False,
        iq_tables_dir: String = DEFAULT_IQ_TABLES_DIR,
    ):
        self.gemv_wave32 = gemv_wave32
        self.fuse_qkv = fuse_qkv
        self.fuse_qkv_vdr = fuse_qkv_vdr
        self.fuse_gate_up = fuse_gate_up
        self.fuse_gate_up_set = fuse_gate_up_set
        self.fuse_qkv_mixed_v = fuse_qkv_mixed_v
        self.gemv_vdr = gemv_vdr
        self.gemv_q5k_hoist = gemv_q5k_hoist
        self.gemv_q5k_hoist_set = gemv_q5k_hoist_set
        self.gemv_q6k_r2 = gemv_q6k_r2
        self.gemv_q6k_r2_set = gemv_q6k_r2_set
        self.decode_fuse_addnorm = decode_fuse_addnorm
        self.dequant_iq_grid = dequant_iq_grid
        self.dequant_iq_grid_set = dequant_iq_grid_set
        self.iq_tables_dir = iq_tables_dir


def parse_decode_fuse_addnorm(raw: String) raises -> Bool:
    """MOJO_ENGINE_DECODE_FUSE_ADDNORM: the decode
    layer step's fused norm+add and Q/K norm+RoPE
    kernels (cycle-2 fix G052)."""
    return parse_flag(raw, "MOJO_ENGINE_DECODE_FUSE_ADDNORM")


def parse_gemv_wave32(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_WAVE32: run the decode GEMVs through
    the wave32-striped kernel variants (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_WAVE32")


def parse_fuse_qkv(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV: one fused launch for the Q, K, V
    projections of a decode layer (Wave F1-B)."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV")


def parse_fuse_qkv_vdr(raw: String) raises -> Bool:
    """MOJO_ENGINE_FUSE_QKV_VDR: run the fused QKV
    kernel's Q6_K V segment on the staged VDR route
    (cycle-2 critic fix G196). An explicit 0 is the
    named opt-out that reads qkv_gemv_kernel back
    exactly."""
    return parse_flag(raw, "MOJO_ENGINE_FUSE_QKV_VDR")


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


def parse_gemv_q6k_r2(raw: String) raises -> Bool:
    """MOJO_ENGINE_GEMV_Q6K_R2: run the Q6_K decode GEMVs
    through the 2-row shared-scale-staging VDR variant
    (critic panel cycle 1, group L172). An explicit 0 is
    the named opt-out that reads the standing VDR kernel
    back exactly."""
    return parse_flag(raw, "MOJO_ENGINE_GEMV_Q6K_R2")


def parse_dequant_iq_grid(raw: String) raises -> Bool:
    """MOJO_ENGINE_DEQUANT_IQ_GRID: decode the tabled IQ
    types (the grid types IQ2_XXS, IQ2_XS, IQ2_S,
    IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, plus IQ4_XS) to F32 at
    load through the kernels/iq codebook tables. An
    explicit 0 is the named opt-out: tabled IQ slots keep
    the pre-decoder behavior exactly."""
    return parse_flag(raw, "MOJO_ENGINE_DEQUANT_IQ_GRID")


def parse_iq_tables_dir(raw: String) raises -> String:
    """MOJO_ENGINE_IQ_TABLES_DIR: the IQ tables directory,
    parsed by the same named parser as every other text
    knob (cycle-2 critic fix G270: this knob and
    MODEL_PATH used to bypass the parse_* layer
    entirely)."""
    return parse_nonempty_text(raw, "MOJO_ENGINE_IQ_TABLES_DIR")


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
    var raw_fuse_qkv_vdr = view.get("MOJO_ENGINE_FUSE_QKV_VDR")
    if raw_fuse_qkv_vdr:
        knobs.fuse_qkv_vdr = parse_fuse_qkv_vdr(raw_fuse_qkv_vdr.value())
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
    var raw_q6k_r2 = view.get("MOJO_ENGINE_GEMV_Q6K_R2")
    if raw_q6k_r2:
        knobs.gemv_q6k_r2 = parse_gemv_q6k_r2(raw_q6k_r2.value())
        knobs.gemv_q6k_r2_set = True
    var raw_iq_grid = view.get("MOJO_ENGINE_DEQUANT_IQ_GRID")
    if raw_iq_grid:
        knobs.dequant_iq_grid = parse_dequant_iq_grid(raw_iq_grid.value())
        knobs.dequant_iq_grid_set = True
    var raw_fuse_addnorm = view.get("MOJO_ENGINE_DECODE_FUSE_ADDNORM")
    if raw_fuse_addnorm:
        knobs.decode_fuse_addnorm = parse_decode_fuse_addnorm(
            raw_fuse_addnorm.value()
        )
    var raw_iq_dir = view.get("MOJO_ENGINE_IQ_TABLES_DIR")
    if raw_iq_dir:
        knobs.iq_tables_dir = parse_iq_tables_dir(raw_iq_dir.value())
    return knobs^


def validate_kernels(knobs: KernelsKnobs) raises:
    """Cross-knob law for the kernels module, run from
    config.load right after the module loads: the VDR V
    segment is a variant of the fused QKV route, so
    FUSE_QKV_VDR without FUSE_QKV is refused by name
    (cycle-2 critic fix G196)."""
    if knobs.fuse_qkv_vdr and not knobs.fuse_qkv:
        raise Error(
            "mojo_engine_config: fuse_qkv_vdr_without_fuse_qkv:"
            " MOJO_ENGINE_FUSE_QKV_VDR=1 requires"
            " MOJO_ENGINE_FUSE_QKV=1 (the VDR V segment is a"
            " variant of the fused QKV kernel)"
        )
