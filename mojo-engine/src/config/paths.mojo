# config/paths.mojo - the paths module: the precision
# path switchboard (Pathways Stage 1, 2026-12-02).
#
# Owns: PathsKnobs (the preset selector, the cache dtype
# selector, the cache layout selector, the matmul operand
# selector, the activation dtype selector), their parse_*
# defs, the preset table as data, the ONE definition of
# bytes per element per cache route, and the combination
# resolution (preset as base layer, explicit slot knobs
# overriding, legality refused by name) that
# dispatched_flags consumes.
#
# The design is bench/mojo-engine-precision-paths-design-
# 2026-12-01.md (Parts 2, 3, and 6). The law it implements:
# precision is a set of switches, never a one-way
# re-platform. The standing route in every slot is the
# route the engine runs today, so the default combination
# is the reference combination, and it does not move.
# Flipping any default is David's call, recorded in
# DECISIONS.md; this module only makes routes selectable.
#
# CLASS (settings registry): the preset, cache dtype,
# cache layout, and activation dtype knobs are memory
# class (they size or shape allocations, so a live change
# refuses by name as settings_reload_restart_required).
# The matmul operand knob is behavior class: it is an
# operator constraint on the prefill.gemm selection,
# consulted at construction like every kernel knob.
#
# REFUSALS, all named (design Part 2.4):
# - paths_bad_preset / paths_bad_cache_dtype /
#   paths_bad_cache_layout / paths_bad_matmul_operand /
#   paths_bad_activation_dtype: an unknown value at parse.
# - path_route_unbuilt: a legal value whose route has no
#   built module yet, naming the slot, the route, and the
#   stage that builds it (cache_i8 stage 4, cache_fp4
#   parked, act_bf16 / act_f16 parked, matmul bf16: the
#   dequant_bf16 kernel pair, the owed follow-on priced
#   in the stage 2 filing). cache_fp8 left this set in
#   stage 3 (2026-12-02): its route is built
#   (kv/cache_fp8.mojo, gpu/device_kv_fp8.mojo).
# - path_combo_upstream_attn_needs_bf16_or_fp8_cache:
#   the upstream-attention combination law (design Part
#   3.2): the attn_upstream_bf16 route selected while
#   the cache route is not cache_bf16 or cache_fp8 -
#   in particular cache_f16 can never pair with it
#   (the upstream gate takes BF16 or FP8, not FP16).
#   The one law is check_upstream_attn_combination,
#   called by resolve_attn_route below from
#   dispatched_flags once the cache slot has resolved;
#   its refusal text is upstream_attn_combo_error, the
#   same text the route's construction and pre-append
#   gates raise.
# - path_combo_fp8_needs_read_route: cache_fp8 selected
#   with an attention route that has no FP8 read path
#   (design Part 3.2). After stage 3 the combination
#   was recorded as legal through two routes; the
#   cycle-3 correction (G048, 2026-12-06) narrows it to
#   exactly one: his F32 kernels (attn_f32,
#   dequantize-on-read at the KV store seam, built by
#   stage 3). Upstream attention (attn_upstream_bf16)
#   is NOT an FP8 read route as built: the route takes
#   its operands from the cache_bf16 store only, its
#   FP8 operand feed is unbuilt, and the FP8 store's
#   gather refuses the pairing by name; the
#   upstream-attention law above governs the route's
#   cache-dtype gate, not an FP8 read. The capability
#   table and the check live below
#   (attention_route_fp8_read, check_fp8_read_route);
#   resolution runs the check against the attention
#   route supplied to resolve_paths.
# - path_combo_paged_needs_trigger: layout_paged before
#   one of the KV study's four named triggers is on
#   record (design Parts 3.2 and 7.3; Part 2.4 groups the
#   paged route with the unbuilt set, and the dedicated
#   combination name is the one resolution raises).
# Every resolution refusal emits its paths.combo line
# through the diag seam (phase "paths") before the raise,
# the dispatch alarm pattern.

from config.core import EnvView
from diag import log_debug

comptime DEFAULT_PATH_PRESET = "reference"
# MOJO_ENGINE_SAMPLE_PATH (cycle-2 fix G116): where the
# resident decode loop's per-token pick happens. host is
# the standing route (the full logits row crosses to the
# host and Sampler.pick / greedy_argmax consume it);
# device keeps the pick on the model adapter through
# ResidentForwardModel.pick_device. The knob is a real
# PathsKnobs slot but NOT a preset axis: presets stay the
# five precision slots, and this selector resolves
# directly (dispatched_flags stamps it on
# EffectiveFlags.sample_path, cycle-2 fix G187).
comptime DEFAULT_SAMPLE_PATH = "host"
comptime DEFAULT_CACHE_DTYPE = "f32"
comptime DEFAULT_CACHE_LAYOUT = "contiguous"
comptime DEFAULT_MATMUL_OPERAND = "f32"
comptime DEFAULT_ACTIVATION_DTYPE = "f32"


struct PathsKnobs(Copyable, Movable):
    """The paths module's values, as loaded: the raw knob
    values plus, per slot, whether the operator set the
    slot knob at all (the *_set record, the prefill
    modules' pattern). Resolution needs the difference:
    a set slot knob overrides the preset's value for that
    slot; an unset one takes the preset's. preset_source
    is the layer that supplied the preset knob (default /
    file / env), for the paths.select diag line."""

    var preset: String
    var cache_dtype: String
    var cache_layout: String
    var matmul_operand: String
    var activation_dtype: String
    var cache_dtype_set: Bool
    var cache_layout_set: Bool
    var matmul_operand_set: Bool
    var activation_dtype_set: Bool
    var preset_source: String
    var sample_path: String
    var sample_path_set: Bool

    def __init__(
        out self,
        preset: String = DEFAULT_PATH_PRESET,
        cache_dtype: String = DEFAULT_CACHE_DTYPE,
        cache_layout: String = DEFAULT_CACHE_LAYOUT,
        matmul_operand: String = DEFAULT_MATMUL_OPERAND,
        activation_dtype: String = DEFAULT_ACTIVATION_DTYPE,
        cache_dtype_set: Bool = False,
        cache_layout_set: Bool = False,
        matmul_operand_set: Bool = False,
        activation_dtype_set: Bool = False,
        preset_source: String = "default",
        sample_path: String = DEFAULT_SAMPLE_PATH,
        sample_path_set: Bool = False,
    ):
        self.preset = preset
        self.cache_dtype = cache_dtype
        self.cache_layout = cache_layout
        self.matmul_operand = matmul_operand
        self.activation_dtype = activation_dtype
        self.cache_dtype_set = cache_dtype_set
        self.cache_layout_set = cache_layout_set
        self.matmul_operand_set = matmul_operand_set
        self.activation_dtype_set = activation_dtype_set
        self.preset_source = preset_source
        self.sample_path = sample_path
        self.sample_path_set = sample_path_set


# ---------------------------------------------------------------------------
# Parsers (unknown values refuse by name, design Part 2.4)
# ---------------------------------------------------------------------------


def parse_path_preset(raw: String) raises -> String:
    """MOJO_ENGINE_PATH_PRESET: a name in the preset
    table. Unknown names refuse as paths_bad_preset; a
    name earns its row in the table only by being tested
    as a combination (design Part 3.3)."""
    if preset_by_name(raw):
        return raw
    raise Error(
        "paths_bad_preset: MOJO_ENGINE_PATH_PRESET value '"
        + raw
        + "' is not a preset in the table (earned presets:"
        + " reference, bf16_cache)"
    )


def parse_sample_path(raw: String) raises -> String:
    """MOJO_ENGINE_SAMPLE_PATH: where the resident decode
    pick happens (cycle-2 fix G116). host is the standing
    host pick over the crossed logits row; device keeps
    the pick on the adapter's device surface."""
    if raw == "host" or raw == "device":
        return raw
    raise Error(
        "paths_bad_sample_path: MOJO_ENGINE_SAMPLE_PATH value '"
        + raw
        + "' is not a sample path (legal: host, device)"
    )


def parse_cache_dtype(raw: String) raises -> String:
    """MOJO_ENGINE_CACHE_DTYPE: the cache storage format.
    Legal values name routes; the unbuilt ones refuse at
    resolution as path_route_unbuilt, never at parse."""
    if (
        raw == "f32"
        or raw == "bf16"
        or raw == "f16"
        or raw == "fp8"
        or raw == "i8"
        or raw == "fp4"
    ):
        return raw
    raise Error(
        "paths_bad_cache_dtype: MOJO_ENGINE_CACHE_DTYPE value '"
        + raw
        + "' is not a cache dtype (legal: f32, bf16, f16,"
        + " fp8, i8, fp4)"
    )


def parse_cache_layout(raw: String) raises -> String:
    """MOJO_ENGINE_CACHE_LAYOUT: the cache layout route."""
    if raw == "contiguous" or raw == "paged":
        return raw
    raise Error(
        "paths_bad_cache_layout: MOJO_ENGINE_CACHE_LAYOUT value '"
        + raw
        + "' is not a cache layout (legal: contiguous, paged)"
    )


def parse_matmul_operand(raw: String) raises -> String:
    """MOJO_ENGINE_MATMUL_OPERAND: the operator constraint
    on the prefill.gemm operand selection."""
    if raw == "f32" or raw == "f16" or raw == "bf16":
        return raw
    raise Error(
        "paths_bad_matmul_operand: MOJO_ENGINE_MATMUL_OPERAND"
        + " value '"
        + raw
        + "' is not a matmul operand (legal: f32, f16, bf16)"
    )


def parse_activation_dtype(raw: String) raises -> String:
    """MOJO_ENGINE_ACTIVATION_DTYPE: the layer-to-layer
    activation format. bf16 and f16 are legal values whose
    routes are parked (design stage 5); they refuse at
    resolution as path_route_unbuilt."""
    if raw == "f32" or raw == "bf16" or raw == "f16":
        return raw
    raise Error(
        "paths_bad_activation_dtype:"
        + " MOJO_ENGINE_ACTIVATION_DTYPE value '"
        + raw
        + "' is not an activation dtype (legal: f32, bf16, f16)"
    )


# ---------------------------------------------------------------------------
# The preset table (data; design Part 3.3)
# ---------------------------------------------------------------------------


struct PathPreset(Copyable, Movable):
    """One earned combination, as data: a name and the
    slot values it stands for. A preset is added here
    only after its combination has been tested as a
    combination and a DECISIONS.md entry records it; it
    is never the default by being added (promotion is a
    separate decision)."""

    var name: String
    var cache_dtype: String
    var cache_layout: String
    var matmul_operand: String
    var activation_dtype: String

    def __init__(
        out self,
        name: String,
        cache_dtype: String,
        cache_layout: String,
        matmul_operand: String,
        activation_dtype: String,
    ):
        self.name = name
        self.cache_dtype = cache_dtype
        self.cache_layout = cache_layout
        self.matmul_operand = matmul_operand
        self.activation_dtype = activation_dtype


def path_presets() -> List[PathPreset]:
    """The preset table. It holds the standing
    combination (reference: every slot on its standing
    route) and the combinations Stage windows have
    earned as data (design Part 3.3): bf16_cache, earned
    by the Stage 1 card windows of 2026-12-02 (golden
    8/8 token-identical, wrap streams identical to the
    reference, drift bound frozen in the filing
    bench/mojo-engine-paths-bf16a-2026-12-02.md) and
    recorded in DECISIONS.md. Earning a row never makes
    it the default; promotion is a separate decision.
    The same door serves bf16_upstream, f16_cache,
    fp8_economy, i8_economy, hybrid_state."""
    var presets = List[PathPreset]()
    presets.append(
        PathPreset(
            "reference",
            DEFAULT_CACHE_DTYPE,
            DEFAULT_CACHE_LAYOUT,
            DEFAULT_MATMUL_OPERAND,
            DEFAULT_ACTIVATION_DTYPE,
        )
    )
    presets.append(
        PathPreset(
            "bf16_cache",
            "bf16",
            DEFAULT_CACHE_LAYOUT,
            DEFAULT_MATMUL_OPERAND,
            DEFAULT_ACTIVATION_DTYPE,
        )
    )
    return presets^


def preset_by_name(name: String) -> Optional[PathPreset]:
    var presets = path_presets()
    for i in range(len(presets)):
        if presets[i].name == name:
            return Optional[PathPreset](presets[i].copy())
    return Optional[PathPreset](None)


# ---------------------------------------------------------------------------
# Route names and the one bytes-per-element definition
# ---------------------------------------------------------------------------


def cache_route_name(cache_dtype: String) -> String:
    """The dispatch route name for a cache dtype value:
    cache_f32 (standing), cache_bf16, cache_f16,
    cache_fp8, cache_i8, cache_fp4. One name per route,
    used in the table, the settings values, the diag
    lines, and the filings (design, route naming)."""
    return "cache_" + cache_dtype


def cache_layout_route_name(cache_layout: String) -> String:
    """The dispatch route name for a cache layout value:
    layout_contiguous (standing), layout_paged."""
    return "layout_" + cache_layout


def activation_route_name(activation_dtype: String) -> String:
    """The dispatch route name for an activation dtype
    value: act_f32 (standing), act_bf16, act_f16."""
    return "act_" + activation_dtype


def cache_bytes_per_element(cache_dtype: String) raises -> Int:
    """THE bytes-per-element definition for a cache
    route: the one place the fact lives (design Part
    1.7). The four byte-math sites (kv_size_accounting
    and KvCheckpoint.snapshot_bytes in kv/cache.mojo,
    kv_buffer_bytes and DeviceKvCheckpoint.snapshot_bytes
    in gpu/device_kv.mojo) consume this definition; the
    load plan reprices through it end to end.

    fp8 and i8 price their element byte only; their
    scale side data is priced by their own stages
    (design Part 6, stages 3 and 4): fp8's by
    kv_fp8_scale_bytes in kv/cache_fp8.mojo (stage 3,
    per-head F32 scales in side buffers), i8's by its
    stage when it lands. fp4 is a half-byte
    format whose route is parked: it refuses as
    path_route_unbuilt rather than rounding a price.
    An unknown dtype refuses as paths_bad_cache_dtype."""
    if cache_dtype == "f32":
        return 4
    if cache_dtype == "bf16" or cache_dtype == "f16":
        return 2
    if cache_dtype == "fp8" or cache_dtype == "i8":
        return 1
    if cache_dtype == "fp4":
        raise Error(
            "path_route_unbuilt: slot=cache_dtype"
            " route=cache_fp4 has no built module (parked:"
            " no FP4 hardware on this card, design stage 5)"
        )
    raise Error(
        "paths_bad_cache_dtype: '"
        + cache_dtype
        + "' is not a cache dtype (legal: f32, bf16, f16,"
        + " fp8, i8, fp4)"
    )


# ---------------------------------------------------------------------------
# Resolution (design Part 2.3): preset as base layer,
# explicit slot knobs overriding, legality by name.
# ---------------------------------------------------------------------------


struct ResolvedPaths(Copyable, Movable):
    """One resolved combination: the preset that based
    it, the final route value per slot owned by this
    module, and the selection lines (paths.select plus
    one paths.slot per slot) exactly as emitted through
    the diag seam, returned so tests assert on the same
    strings the operator sees."""

    var preset: String
    var cache_dtype: String
    var cache_layout: String
    var matmul_operand: String
    var activation_dtype: String
    var lines: List[String]

    def __init__(
        out self,
        preset: String,
        cache_dtype: String,
        cache_layout: String,
        matmul_operand: String,
        activation_dtype: String,
        var lines: List[String],
    ):
        self.preset = preset
        self.cache_dtype = cache_dtype
        self.cache_layout = cache_layout
        self.matmul_operand = matmul_operand
        self.activation_dtype = activation_dtype
        self.lines = lines^


def _combo_refuse(name: String, slot: String, route: String) -> String:
    """Emit the paths.combo line for a refusal (through
    the diag seam, before the raise) and return the
    line. The dispatch alarm pattern: a refusal is
    never silent."""
    var line = (
        "paths.combo refusal="
        + name
        + " slot="
        + slot
        + " route="
        + route
    )
    _ = log_debug("paths", line)
    return line


def _unbuilt_stage(cache_dtype: String) -> String:
    """The stage that builds an unbuilt cache route,
    for the path_route_unbuilt refusal text."""
    if cache_dtype == "i8":
        return "stage 4"
    return "parked (design stage 5)"


def check_upstream_attn_combination(
    attn_route: String, cache_dtype: String
) raises:
    """The upstream-attention combination law (design
    Part 3.2), the ONE law for this combination:
    attn_upstream_bf16 reads the cache in the format
    it is stored in, and the upstream kernel's dtype
    gate accepts BF16 or FP8 only, so the route is
    legal exactly over cache_bf16 and cache_fp8. Over
    cache_f32, cache_f16, or cache_i8 the combination
    refuses as
    path_combo_upstream_attn_needs_bf16_or_fp8_cache
    (the paths.combo diag line first, the resolution
    pattern), raising upstream_attn_combo_error - the
    one refusal text every door uses: this check at
    resolution (called by resolve_attn_route, from
    dispatched_flags on both branches), and the route
    module's own gates at model construction and at
    the batch step's pre-append gate. In particular
    an FP16 cache can never serve upstream attention:
    FP16's finer mantissa does not change the gate.

    History: this check landed with Stage 2 (before
    the selector existed, because cache_f16 is the
    route that makes the refusal reachable in the
    table of combinations worth testing), with its
    own inline refusal text; the Half B landing
    merged the two wordings into the one definition
    above and wired the call. Any other attention
    route (the engine's own F32 family) combines with
    every cache dtype through the cast-on-read
    boundary and passes here."""
    if attn_route != "attn_upstream_bf16":
        return
    if cache_dtype == "bf16" or cache_dtype == "fp8":
        return
    _ = _combo_refuse(
        "path_combo_upstream_attn_needs_bf16_or_fp8_cache",
        "cache_dtype",
        cache_route_name(cache_dtype),
    )
    raise Error(upstream_attn_combo_error(cache_dtype))


# ---------------------------------------------------------------------------
# The FP8 read-route rule (design Part 3.2, stage 3)
# ---------------------------------------------------------------------------

comptime STANDING_ATTENTION_ROUTE = "attn_f32"


def attention_route_fp8_read(route: String) -> Bool:
    """Whether a named attention route carries an FP8
    read path. The table is CLOSED (design Part 3.2:
    after stage 3 the cache_fp8 combination is legal
    through exactly one route):

    - attn_f32: his F32 attention kernels, through the
      dequantize-on-read boundary stage 3 builds at the
      KV store seam (the stores widen FP8 to F32; the
      kernels never see a code byte). Built.
    - attn_upstream_bf16: NOT an FP8 read route as
      built. The upstream route takes its operands from
      the cache_bf16 store only; its FP8 operand feed
      is unbuilt, and the FP8 store's
      gather_visible_bf16 refuses by name
      (gpu_kv_store_no_stored_bf16). This route joins
      the table only when that feed lands and is
      card-proven. (Cycle-3 correction, G048: stage 3
      recorded this route as a native FP8 reader; no
      such read path was ever built.)

    Every other named route answers False: the state
    route (attn_state) reads no stored rows at all, and
    any future route joins this table only by gaining a
    reader, never by default."""
    return route == "attn_f32"


def check_fp8_read_route(
    cache_dtype: String, attention_route: String
) raises:
    """The combination rule of design Part 3.2, enforced:
    cache_fp8 with an attention route that has no FP8
    read path refuses path_combo_fp8_needs_read_route,
    naming both routes, with the paths.combo diag line
    emitted first. Any other cache dtype passes
    untouched (the rule binds the fp8 combination only).
    """
    if cache_dtype != "fp8":
        return
    if attention_route_fp8_read(attention_route):
        return
    _ = _combo_refuse(
        "path_combo_fp8_needs_read_route",
        "attention",
        attention_route,
    )
    raise Error(
        "path_combo_fp8_needs_read_route: cache route"
        " cache_fp8 selected with attention route "
        + attention_route
        + ", which has no FP8 read path; cache_fp8 is"
        " legal only through attn_f32 (dequantize on"
        " read, stage 3)"
    )


def resolve_paths(
    knobs: PathsKnobs,
    attention_route: String = STANDING_ATTENTION_ROUTE,
) raises -> ResolvedPaths:
    """Resolve a loaded PathsKnobs into a combination:
    the preset's slot values as the base layer, each
    explicitly set slot knob overriding its slot, then
    the legality checks for the slots this module owns,
    refused by name (with the paths.combo diag line
    emitted first). Emits the selection lines through
    the diag seam (phase "paths") and returns them in
    the result.

    Legality scope (design Part 3.2, the refusals this
    resolution raises): the unbuilt cache routes
    (i8, fp4; bf16 built by stage 1, f16 by stage 2,
    and fp8 by stage 3 resolve), the unbuilt activation
    routes, the bf16 matmul operand, the paged layout's
    trigger gate, and - since stage 3 - the FP8
    read-route rule, checked against `attention_route`,
    which defaults to the standing attn_f32 route;
    dispatched_flags may pass the resolved route so the
    rule binds it. The upstream-attention combination
    refusal is check_upstream_attn_combination above,
    the one law for that combination: its selector is
    the prefill module's knob, not a slot this module
    owns, so it is enforced by the separate
    resolve_attn_route below, which dispatched_flags
    calls with this resolution's cache route. The
    state combination refusals belong to the
    attention axis for the same reason."""
    var found = preset_by_name(knobs.preset)
    if not found:
        raise Error(
            "paths_bad_preset: MOJO_ENGINE_PATH_PRESET value '"
            + knobs.preset
            + "' is not a preset in the table (earned"
            + " presets: reference, bf16_cache)"
        )
    var preset = found.value().copy()
    var cache_dtype = preset.cache_dtype
    var cache_layout = preset.cache_layout
    var matmul_operand = preset.matmul_operand
    var activation_dtype = preset.activation_dtype
    if knobs.cache_dtype_set:
        cache_dtype = knobs.cache_dtype
    if knobs.cache_layout_set:
        cache_layout = knobs.cache_layout
    if knobs.matmul_operand_set:
        matmul_operand = knobs.matmul_operand
    if knobs.activation_dtype_set:
        activation_dtype = knobs.activation_dtype

    # Legality, refused by name before anything is built.
    if (
        cache_dtype == "i8"
        or cache_dtype == "fp4"
    ):
        _ = _combo_refuse(
            "path_route_unbuilt",
            "cache_dtype",
            cache_route_name(cache_dtype),
        )
        raise Error(
            "path_route_unbuilt: slot=cache_dtype route="
            + cache_route_name(cache_dtype)
            + " has no built module yet (built by "
            + _unbuilt_stage(cache_dtype)
            + " of the pathways program)"
        )
    if cache_layout == "paged":
        _ = _combo_refuse(
            "path_combo_paged_needs_trigger",
            "cache_layout",
            cache_layout_route_name(cache_layout),
        )
        raise Error(
            "path_combo_paged_needs_trigger: slot=cache_layout"
            " route=layout_paged is trigger-gated: none of"
            " the KV study's four named triggers is on"
            " record in a filing (design Part 7.3)"
        )
    if activation_dtype == "bf16" or activation_dtype == "f16":
        _ = _combo_refuse(
            "path_route_unbuilt",
            "activation_dtype",
            activation_route_name(activation_dtype),
        )
        raise Error(
            "path_route_unbuilt: slot=activation_dtype route="
            + activation_route_name(activation_dtype)
            + " has no built module yet (parked: design"
            + " stage 5)"
        )
    if matmul_operand == "bf16":
        _ = _combo_refuse(
            "path_route_unbuilt", "matmul_operand", "dequant_bf16"
        )
        raise Error(
            "path_route_unbuilt: slot=matmul_operand"
            " route=dequant_bf16 has no built module yet"
            " (the dequant_bf16 kernel pair - the BF16"
            " dequant pass plus its BF16-operand WMMA"
            " GEMM - is the owed follow-on, priced in"
            " bench/mojo-engine-paths-f16-2026-12-02.md;"
            " the slot itself is formalized there: an"
            " explicit f32 or f16 setting binds the"
            " prefill.gemm selection today)"
        )
    # The FP8 read-route rule (stage 3): cache_fp8 is
    # built, and its combination is legal only through
    # an attention route with an FP8 read path.
    check_fp8_read_route(cache_dtype, attention_route)

    # The selection record: one paths.select line, then
    # one paths.slot line per slot this module owns.
    var from_preset = knobs.preset != DEFAULT_PATH_PRESET
    var lines = List[String]()
    lines.append(
        "paths.select preset="
        + knobs.preset
        + " source="
        + knobs.preset_source
    )
    lines.append(
        "paths.slot slot=cache_dtype route="
        + cache_route_name(cache_dtype)
        + " source="
        + (
            "knob" if knobs.cache_dtype_set else (
                "preset" if from_preset else "default"
            )
        )
    )
    lines.append(
        "paths.slot slot=cache_layout route="
        + cache_layout_route_name(cache_layout)
        + " source="
        + (
            "knob" if knobs.cache_layout_set else (
                "preset" if from_preset else "default"
            )
        )
    )
    lines.append(
        "paths.slot slot=matmul_operand route="
        + matmul_operand
        + " source="
        + (
            "knob" if knobs.matmul_operand_set else (
                "preset" if from_preset else "default"
            )
        )
    )
    lines.append(
        "paths.slot slot=activation_dtype route="
        + activation_route_name(activation_dtype)
        + " source="
        + (
            "knob" if knobs.activation_dtype_set else (
                "preset" if from_preset else "default"
            )
        )
    )
    for i in range(len(lines)):
        _ = log_debug("paths", lines[i])
    return ResolvedPaths(
        knobs.preset,
        cache_dtype,
        cache_layout,
        matmul_operand,
        activation_dtype,
        lines^,
    )


def attn_route_name(upstream_selected: Bool) -> String:
    """The dispatch route name for the attention slot:
    attn_f32 (the standing route family: this engine's
    own tiled kernels over f32 rows, the grouped and
    split-dot variants included) or attn_upstream_bf16
    (Half B: Modular's compiled RDNA flash attention
    over the BF16 cache's rows). One name per route,
    used in the table's vocabulary, the diag lines, the
    telemetry combination record, and the filings."""
    if upstream_selected:
        return "attn_upstream_bf16"
    return "attn_f32"


def upstream_attn_combo_error(cache_dtype: String) -> String:
    """The full refusal text for the upstream-attention
    combination on an illegal cache route (design Part
    3.2), one definition: resolution raises it (via
    resolve_attn_route), model construction raises it,
    and the layer step's pre-append gate raises it, so
    every door names the same facts."""
    return (
        "path_combo_upstream_attn_needs_bf16_or_fp8_cache:"
        " route=attn_upstream_bf16 needs the cache route"
        " cache_bf16 or cache_fp8 (the upstream RDNA"
        " kernel's dtype gate accepts BF16 or FP8"
        " operands only); the resolved cache route is "
        + cache_route_name(cache_dtype)
        + " (set MOJO_ENGINE_CACHE_DTYPE=bf16, or the"
        " bf16_cache preset, or drop"
        " MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16)"
    )


def attn_slot_line(upstream_selected: Bool, source: String) -> String:
    """The paths.slot line for the attention slot (design
    Part 2.5): one line per construction, so a run's
    full combination is readable from its log head. The
    attention slot's selector lives in the prefill
    module (its knob), so this line is built here, with
    the other slots' lines, by the resolution that owns
    the combination record."""
    return (
        "paths.slot slot=attention route="
        + attn_route_name(upstream_selected)
        + " source="
        + source
    )


def sample_path_slot_line(value: String, source: String) -> String:
    """The paths.slot line for the sample-path slot
    (cycle-2 fixes G116/G187): the selector is a direct
    knob, not a preset axis, so the line is built here
    and emitted by dispatched_flags where the value is
    stamped on EffectiveFlags."""
    return (
        "paths.slot slot=sample_path route="
        + value
        + " source="
        + source
    )


def resolve_attn_route(
    upstream_selected: Bool, cache_dtype: String, source: String
) raises -> String:
    """Resolve the attention slot (Half B, design Parts
    2.3 and 3.2): emit the slot's paths.slot line
    through the diag seam and refuse the illegal
    combination by name. The upstream route is legal
    only over a BF16 or FP8 cache route (the upstream
    kernel's dtype gate); since stage 3 built the FP8
    cache route, the legal partners are cache_bf16 and
    cache_fp8 exactly. Called from dispatched_flags
    after resolve_paths, on both dispatch branches, so
    the combination refuses by name even with tuned
    dispatch off. The refusal itself is the one law,
    check_upstream_attn_combination above (this
    function delegates to it, so the name, the diag
    line, and the refusal text exist exactly once).
    Returns the resolved route name for the flags'
    record (and the telemetry combination event built
    from it)."""
    var line = attn_slot_line(upstream_selected, source)
    _ = log_debug("paths", line)
    check_upstream_attn_combination(
        attn_route_name(upstream_selected), cache_dtype
    )
    return attn_route_name(upstream_selected)


def load_paths(view: EnvView) raises -> PathsKnobs:
    """The paths module's values: the recorded defaults,
    overridden knob by knob through the seam. Parse
    refusals are the paths_bad_* family. Legality is
    NOT checked here: it is resolution's job
    (resolve_paths, called from dispatched_flags before
    model construction), so a config can be loaded and
    inspected with an unbuilt route selected, and the
    refusal lands exactly where construction would
    start."""
    var knobs = PathsKnobs()
    knobs.preset_source = view.source("MOJO_ENGINE_PATH_PRESET")
    var raw_preset = view.get("MOJO_ENGINE_PATH_PRESET")
    if raw_preset:
        knobs.preset = parse_path_preset(raw_preset.value())
    var raw_dtype = view.get("MOJO_ENGINE_CACHE_DTYPE")
    if raw_dtype:
        knobs.cache_dtype_set = True
        knobs.cache_dtype = parse_cache_dtype(raw_dtype.value())
    var raw_layout = view.get("MOJO_ENGINE_CACHE_LAYOUT")
    if raw_layout:
        knobs.cache_layout_set = True
        knobs.cache_layout = parse_cache_layout(raw_layout.value())
    var raw_operand = view.get("MOJO_ENGINE_MATMUL_OPERAND")
    if raw_operand:
        knobs.matmul_operand_set = True
        knobs.matmul_operand = parse_matmul_operand(raw_operand.value())
    var raw_activation = view.get("MOJO_ENGINE_ACTIVATION_DTYPE")
    if raw_activation:
        knobs.activation_dtype_set = True
        knobs.activation_dtype = parse_activation_dtype(
            raw_activation.value()
        )
    var raw_sample_path = view.get("MOJO_ENGINE_SAMPLE_PATH")
    if raw_sample_path:
        knobs.sample_path_set = True
        knobs.sample_path = parse_sample_path(raw_sample_path.value())
    return knobs^
