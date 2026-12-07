# dispatch/keys.mojo - the dispatch table's vocabulary:
# the variant / site / shape / arch names, the batch and
# type classifiers, and the key, entry, and decision
# types. Split from dispatch/table.mojo (cycle-1 fix
# L166); table.mojo re-exports the whole dispatch
# surface, so `from dispatch.table import ...` is
# unchanged for every caller.

# Variant names (the strings the seeded table and operator
# tables use; the flag-application seam below maps them
# onto the engine's existing kernel-variant knobs).

from diag import log_debug

comptime VARIANT_REFERENCE = "reference"
comptime VARIANT_VDR = "vdr"
comptime VARIANT_WAVE32 = "wave32"
comptime VARIANT_FUSE_GATE_UP = "fuse_gate_up"
# Beat-It Wave 9 (2026-12-01): the gate/up pair as two
# separate VDR GEMV launches. Not a kernel: the route the
# layer already takes when fuse_gate_up is off, named as
# a variant so the table can select it from evidence (the
# F1-B fused launch predates the VDR kernels and the
# wave-9 pricing measured it behind them).
comptime VARIANT_GATE_UP_SEPARATE_VDR = "gate_up_separate_vdr"
comptime VARIANT_Q5K_VDR_HOIST = "q5k_vdr_hoist"
# Critic panel cycle 1, group L172 (2026-12-03): the
# Q6_K GEMV's 2-row shared-scale-staging VDR variant.
# The row is seeded as data, but unlike the wave-11 row
# it is NOT promoted: apply_dispatch asks for it only
# when the operator's MOJO_ENGINE_GEMV_Q6K_R2 knob is
# on, so the default resolution is launch-for-launch
# the standing route until a promotion decision (the
# earn-a-default law) says otherwise.
comptime VARIANT_Q6K_VDR_R2 = "q6k_vdr_r2"
comptime VARIANT_FUSE_QKV = "fuse_qkv"
comptime VARIANT_FUSE_QKV_MIXED_V = "fuse_qkv_mixed_v"
comptime VARIANT_WMMA = "wmma"
comptime VARIANT_WMMA_WIDE = "wmma_wide"
comptime VARIANT_DEQUANT_F16 = "dequant_f16"
comptime VARIANT_DEQUANT_F16_BIG = "dequant_f16_big"
comptime VARIANT_DEQUANT_F16_FAST = "dequant_f16_fast"
comptime VARIANT_DEQUANT_F16_DBUF = "dequant_f16_dbuf"
comptime VARIANT_DEQUANT_F16_ARENA = "dequant_f16_arena"
comptime VARIANT_ATTN_GQA = "attn_gqa"
comptime VARIANT_ATTN_GQA_SPLITDOT = "attn_gqa_splitdot"
# Pathways Stage 1 Half B (2026-12-02): the standing
# attention route family (this engine's own tiled
# kernels, the reference for the attention slot) and
# the upstream RDNA flash attention route over the
# BF16 cache's rows. The upstream variant is NOT
# seeded in the table (the seeding law: its rows wait
# for the Half B card filing that measures it); the
# operator knob MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_
# BF16 is its only selector until then.
comptime VARIANT_ATTN_F32 = "attn_f32"
comptime VARIANT_ATTN_UPSTREAM_BF16 = "attn_upstream_bf16"
comptime VARIANT_PREFILL_RESIDENT = "prefill_resident"
comptime VARIANT_PREFILL_KV_APPEND_BATCH = "prefill_kv_append_batch"
comptime VARIANT_VERIFY_GEMV = "verify_gemv"
comptime VARIANT_VERIFY_RESIDENT = "verify_resident"

# Call sites (the layer-kind dimension of the key).
comptime SITE_DECODE_GEMV = "decode.gemv"
comptime SITE_DECODE_FFN_PAIR = "decode.ffn_pair"
comptime SITE_DECODE_QKV = "decode.qkv"
comptime SITE_PREFILL_GEMM = "prefill.gemm"
comptime SITE_PREFILL_ATTENTION = "prefill.attention"
# Pathways Stage 1 Half B: the decode attention site
# exists as a name from this stage (design Part 6).
# Nothing is seeded at it and no flag resolves there
# yet: the upstream route landed at prefill.attention
# only, because upstream attention was spiked and
# compile-proven at prefill shapes while its batch-1
# decode service is unmeasured (the design's open
# question upstream_attn_decode_shape); decode keeps
# resolving to the standing route until the Half B
# card stage prices the decode shape.
comptime SITE_DECODE_ATTENTION = "decode.attention"
comptime SITE_PREFILL_RESIDENCY = "prefill.residency"
comptime SITE_PREFILL_KV_APPEND = "prefill.kv_append"
comptime SITE_SPEC_VERIFY = "spec.verify"
comptime SITE_SPEC_VERIFY_RESIDENCY = "spec.verify_residency"

# Shape classes.
comptime SHAPE_ROW = "row"
comptime SHAPE_ANY = "any"
comptime SHAPE_PREFILL_512 = "tokens_512"
comptime SHAPE_PREFILL_1022 = "tokens_1022plus"

# The one arch the seeded measurements exist for. Other
# archs miss loudly by design: no measurement, no entry.
comptime ARCH_GFX1100 = "gfx1100"

# Fallback variant on any miss or loser: the plain
# reference path, which is always correct.
comptime DISPATCH_FALLBACK = VARIANT_REFERENCE


def batch_class_of(batch: Int) raises -> String:
    """The batch-width class of a launch width.

    Boundaries from evidence, not taste: 1 is decode; 2..11
    holds the speculative verify band (2..8 by config) and
    stays under the batch-12 kernel-family switch the RAD
    study documented; 12 and up is the batched class this
    engine's prefill route lives in (16 and up by the
    Wave E crossover knob). A non-positive width is a
    caller bug and refuses by name.
    """
    if batch <= 0:
        var _refusal_msg_1 = (
            "dispatch_bad_batch: batch width must be positive, got "
            + String(batch)
        )
        _ = log_debug("dispatch", "refusing: " + _refusal_msg_1)
        raise Error(_refusal_msg_1)
    if batch == 1:
        return "b1"
    if batch < 12:
        return "b2_11"
    return "b12p"


def type_name_of(type_id: Int) -> String:
    """The GGUF tensor type name for a type id, matching
    the names the loader and the census use. Unknown ids
    name themselves numerically so a dispatch key built
    from one still reads plainly in an alarm line."""
    if type_id == 0:
        return "F32"
    if type_id == 1:
        return "F16"
    if type_id == 12:
        return "Q4_K"
    if type_id == 13:
        return "Q5_K"
    if type_id == 14:
        return "Q6_K"
    return "type_" + String(type_id)


def is_dispatch_type_name(name: String) -> Bool:
    """Whether name is a tensor type a dispatch key can
    carry: the type_name_of vocabulary (F32, F16, Q4_K,
    Q5_K, Q6_K) plus "any", the wildcard the seeded
    table's type-agnostic rows carry. Any other name can
    never match a resolution key, so the operator-table
    parser refuses it by name (cycle-3 fix G226)."""
    return (
        name == "any"
        or name == "F32"
        or name == "F16"
        or name == "Q4_K"
        or name == "Q5_K"
        or name == "Q6_K"
    )


struct DispatchKey(Copyable, Movable):
    """One dispatch key: (site, tensor type, shape class,
    arch, batch class). All fields are text on purpose: the
    table is data, an operator table is text, and an alarm
    line must read exactly like the key that missed."""

    var site: String
    var tensor_type: String
    var shape_class: String
    var arch: String
    var batch_class: String

    def __init__(
        out self,
        site: String,
        tensor_type: String,
        shape_class: String,
        arch: String,
        batch_class: String,
    ):
        self.site = site
        self.tensor_type = tensor_type
        self.shape_class = shape_class
        self.arch = arch
        self.batch_class = batch_class

    def describe(self) -> String:
        """The key as one line, the form alarm lines use."""
        return (
            "site="
            + self.site
            + " type="
            + self.tensor_type
            + " shape="
            + self.shape_class
            + " arch="
            + self.arch
            + " batch="
            + self.batch_class
        )

    def matches(self, other: DispatchKey) -> Bool:
        return (
            self.site == other.site
            and self.tensor_type == other.tensor_type
            and self.shape_class == other.shape_class
            and self.arch == other.arch
            and self.batch_class == other.batch_class
        )


struct DispatchEntry(Copyable, Movable):
    """One table row: a key, the variant it selects, and
    the evidence for the row.

    selectable=False marks a measured loser: the row is in
    the table so the knowledge is data, and resolution
    treats it as a named loser alarm, never a selection.
    identity states the correctness claim the pairing test
    mode checks: True = byte-identical to the reference
    path; False = the wave's declared tolerance class,
    named in tolerance.
    """

    var key: DispatchKey
    var variant: String
    var selectable: Bool
    var identity: Bool
    var tolerance: String
    var citation: String
    var measured: String

    def __init__(
        out self,
        key: DispatchKey,
        variant: String,
        selectable: Bool,
        identity: Bool,
        tolerance: String,
        citation: String,
        measured: String,
    ):
        self.key = key.copy()
        self.variant = variant
        self.selectable = selectable
        self.identity = identity
        self.tolerance = tolerance
        self.citation = citation
        self.measured = measured


struct DispatchDecision(Copyable, Movable):
    """The outcome of one resolution.

    hit=True: variant names the selected kernel variant.
    hit=False: variant is the fallback actually taken and
    alarm carries the loud line (also emitted through the
    diag seam by resolve_and_log). loser=True distinguishes
    a measured-loser key from an unknown key; both fall
    back, but they are different operational facts and the
    alarm says which.
    """

    var hit: Bool
    var loser: Bool
    var variant: String
    var alarm: String
    var citation: String

    def __init__(
        out self,
        hit: Bool,
        loser: Bool,
        variant: String,
        alarm: String,
        citation: String,
    ):
        self.hit = hit
        self.loser = loser
        self.variant = variant
        self.alarm = alarm
        self.citation = citation

