# tuner/combine.mojo - combinations and their
# enumeration.
#
# A combination is one operator switch assignment: a
# set of knob values, and optionally one dispatch site
# forced to one variant through an operator dispatch
# table (the engine's own mechanism: an operator table
# is data, parsed by dispatch.table.parse_dispatch_table
# and applied instead of the seeded table).
#
# The enumeration is derived from the inventory, never
# from a list written here:
#   tier 0: the standing default (no overrides).
#   tier 1: singles. For every boolean knob, the two
#     explicit sets (on, off) - the unset state is the
#     default combination itself, and explicitness is
#     itself an operator state in this engine (the
#     *_set records steer dispatch by name). For every
#     legal value of every paths switchboard slot, one
#     paths single setting that slot's knob to the
#     value, and one combination per earned preset
#     (landing note, 2026-12-02: the switchboard landed
#     with Pathways Stage 1, so its routes are this
#     tree's own combinations now; the built ones
#     resolve, the named-but-unbuilt ones refuse at
#     resolution by name, and the sweep records exactly
#     that). For every (site, variant) rowed in the
#     seeded table, one site force, losers included: a
#     loser force is a combination the resolution
#     refuses by name, and the sweep records exactly
#     that.
#   tier 2: pairs. For every unordered pair of distinct
#     boolean knobs, the four explicit state pairs.
#     Pairs are enumerated, counted and resolvable on
#     host; the first card sweep runs tiers 0-1 (see
#     the design filing for the cost reasoning).
#
# Combinations that resolve to the same route signature
# are not dropped here: the referee names the duplicate
# and the ledger records it, so the enumerated space
# and the distinct space are both on record.

from dispatch.table import DispatchTable, seeded_table

from tuner.registry import Inventory
from tuner.textutil import join_strings, lower_ascii


struct Combination(Copyable, Movable):
    """One switch assignment."""

    var id: String
    var tier: Int
    var kind: String  # default | knob | path | preset | site | pair
    var description: String
    var knob_env: List[String]
    var knob_values: List[String]
    var table_spec: String
    var forced_site: String
    var forced_variant: String

    def __init__(
        out self,
        id: String,
        tier: Int,
        kind: String,
        description: String,
    ):
        self.id = id
        self.tier = tier
        self.kind = kind
        self.description = description
        self.knob_env = List[String]()
        self.knob_values = List[String]()
        self.table_spec = String("")
        self.forced_site = String("")
        self.forced_variant = String("")

    def set_knob(mut self, env_name: String, value: String):
        self.knob_env.append(env_name)
        self.knob_values.append(value)

    def settings_text(self, inv: Inventory) raises -> String:
        """This combination's knob sets as settings-file
        text (the format config.settings.parse_settings_text
        reads), grouped by the registry's sections. The
        dispatch table spec is NOT rendered here: a table
        is multi-line data and the settings format is one
        value per line, so the referee injects the spec
        as data on the loaded config, exactly where an
        env-supplied value would land after parsing."""
        var out = String("")
        var sections_done = List[String]()
        for i in range(len(self.knob_env)):
            var info_opt = inv.knob_named(self.knob_env[i])
            if not info_opt:
                raise Error(
                    "tuner_registry_malformed: combination "
                    + self.id
                    + " sets knob "
                    + self.knob_env[i]
                    + " which the registry does not carry"
                )
            var info = info_opt.value().copy()
            var seen = False
            for s in range(len(sections_done)):
                if sections_done[s] == info.section:
                    seen = True
                    break
            if not seen:
                sections_done.append(info.section)
                out += "[" + info.section + "]\n"
            out += info.key + " = " + self.knob_values[i] + "\n"
        return out


def short_name(env_name: String) -> String:
    """A knob's id fragment: the env name minus the
    MOJO_ENGINE_ prefix, lowercased."""
    var prefix = "MOJO_ENGINE_"
    var rest = env_name
    if env_name.startswith(prefix):
        rest = String(
            env_name[byte=prefix.byte_length() : env_name.byte_length()]
        )
    return lower_ascii(rest)


def serialize_table(table: DispatchTable) -> String:
    """The seeded table back into operator spec text
    (the parse_dispatch_table format:
    site|type|shape|arch|batch|variant|selectable|
    identity, one row per line). Resolution reads only
    key, variant and selectable, so the round trip is
    resolution-exact; citation and measured text are
    evidence, not resolution, and parsed rows carry the
    "operator table" citation by the parser's own rule.
    """
    var lines = List[String]()
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        var fields = List[String]()
        fields.append(e.key.site)
        fields.append(e.key.tensor_type)
        fields.append(e.key.shape_class)
        fields.append(e.key.arch)
        fields.append(e.key.batch_class)
        fields.append(e.variant)
        fields.append("1" if e.selectable else "0")
        fields.append("1" if e.identity else "0")
        lines.append(join_strings(fields, "|"))
    return join_strings(lines, "\n") + "\n"


def serialize_table_forcing(
    table: DispatchTable, site: String, variant: String
) -> String:
    """The seeded table as an operator spec with every
    row at one site rewritten to one variant. The
    rewritten rows carry the variant's own seeded
    selectable and identity facts at that site (any-row
    wins), so forcing a measured loser produces rows
    the resolution refuses by name, and forcing a
    selectable variant produces rows it selects."""
    var sel = False
    var ident = False
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        if e.key.site == site and e.variant == variant:
            sel = sel or e.selectable
            ident = ident or e.identity
    var lines = List[String]()
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        var v = e.variant
        var s = e.selectable
        var d = e.identity
        if e.key.site == site:
            v = variant
            s = sel
            d = ident
        var fields = List[String]()
        fields.append(e.key.site)
        fields.append(e.key.tensor_type)
        fields.append(e.key.shape_class)
        fields.append(e.key.arch)
        fields.append(e.key.batch_class)
        fields.append(v)
        fields.append("1" if s else "0")
        fields.append("1" if d else "0")
        var line = join_strings(fields, "|")
        # Cycle-1 fix L33 surface update: the parser
        # refuses duplicate key+variant rows, and the
        # rewrite above collapses the site's per-variant
        # rows onto one variant, producing byte-identical
        # lines. Identical rows are inert under any
        # resolution order (the first copy decides
        # everything a copy could), so each distinct
        # line is emitted once and the forced spec stays
        # a legal operator table.
        var seen = False
        for j in range(len(lines)):
            if lines[j] == line:
                seen = True
                break
        if not seen:
            lines.append(line)
    return join_strings(lines, "\n") + "\n"


def enumerate_combinations(
    inv: Inventory, max_tier: Int
) -> List[Combination]:
    """The combination space of this tree's inventory,
    tiers 0..max_tier. Order is the sweep order:
    default first, then knob singles in registry order,
    then paths singles and presets in switchboard
    order, then site forces in table order, then
    pairs."""
    var combos = List[Combination]()
    combos.append(
        Combination(
            "default",
            0,
            "default",
            "the standing configuration: no overrides, tuned"
            " dispatch at its promoted default",
        )
    )
    if max_tier < 1:
        return combos^
    var bools = inv.boolean_knobs()
    for i in range(len(bools)):
        var knob = bools[i].copy()
        for value in ["1", "0"]:
            var state = "on" if value == "1" else "off"
            var c = Combination(
                "knob-" + short_name(knob.env_name) + "-" + state,
                1,
                "knob",
                "explicit " + knob.env_name + "=" + value,
            )
            c.set_knob(knob.env_name, value)
            combos.append(c^)
    if inv.paths_in_tree:
        for i in range(len(inv.paths_slots)):
            var slot = inv.paths_slots[i].copy()
            for v in range(len(slot.values)):
                var is_preset = slot.overlay_kind == "preset"
                var c = Combination(
                    "preset-" + slot.values[v] if is_preset else "path-"
                    + lower_ascii(slot.key)
                    + "-"
                    + slot.values[v],
                    1,
                    "preset" if is_preset else "path",
                    "explicit "
                    + slot.env_name
                    + "="
                    + slot.values[v]
                    + " (paths route "
                    + slot.routes[v]
                    + ")",
                )
                c.set_knob(slot.env_name, slot.values[v])
                combos.append(c^)
    var table = seeded_table()
    for s in range(len(inv.sites)):
        var site = inv.sites[s].copy()
        for v in range(len(site.variants)):
            var variant = site.variants[v]
            var c = Combination(
                "site-" + site.site + "-" + variant,
                1,
                "site",
                "operator table forcing site "
                + site.site
                + " to variant "
                + variant
                + " at every key of the site",
            )
            c.set_knob("MOJO_ENGINE_TUNED_DISPATCH", "1")
            c.table_spec = serialize_table_forcing(table, site.site, variant)
            c.forced_site = site.site
            c.forced_variant = variant
            combos.append(c^)
    if max_tier < 2:
        return combos^
    for i in range(len(bools)):
        for j in range(i + 1, len(bools)):
            var a = bools[i].copy()
            var b = bools[j].copy()
            for va in ["1", "0"]:
                for vb in ["1", "0"]:
                    var c = Combination(
                        "pair-"
                        + short_name(a.env_name)
                        + "-"
                        + va
                        + "-"
                        + short_name(b.env_name)
                        + "-"
                        + vb,
                        2,
                        "pair",
                        "explicit "
                        + a.env_name
                        + "="
                        + va
                        + " and "
                        + b.env_name
                        + "="
                        + vb,
                    )
                    c.set_knob(a.env_name, va)
                    c.set_knob(b.env_name, vb)
                    combos.append(c^)
    return combos^


def combinations_markdown(combos: List[Combination]) -> String:
    """The enumerated space as a readable record."""
    var out = String("# Tuner combination space\n\n")
    out += "| Combination | Tier | Kind | Assignment |\n"
    out += "| :--- | :--- | :--- | :--- |\n"
    for i in range(len(combos)):
        var c = combos[i].copy()
        var assignment = c.description
        out += (
            "| "
            + c.id
            + " | "
            + String(c.tier)
            + " | "
            + c.kind
            + " | "
            + assignment
            + " |\n"
        )
    out += "\nTotal: " + String(len(combos)) + " combinations.\n"
    return out
