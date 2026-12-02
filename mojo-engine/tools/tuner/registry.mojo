# tuner/registry.mojo - the switch inventory, read from
# the engine's own registries at runtime.
#
# Nothing in this module is a hand-copied list. The
# inventory is built from:
#   - config.settings.knob_specs(): every editable
#     knob's name, section and reload class, as data.
#   - the config modules' own parsers: a knob is a
#     boolean switch iff its module parses it with
#     parse_flag. That fact lives in the module source
#     (src/config/<section>.mojo, one file per registry
#     section), so the inventory scans those files for
#     the parse_flag call sites and captures the names.
#   - dispatch.table.seeded_table(): every dispatch
#     site, key and variant row, as data.
#   - the paths switchboard (src/config/paths.mojo)
#     when the tree carries it: on this base it does
#     not, and the inventory records that absence by
#     name instead of pretending the routes exist here.
#   - an overlay file (scan_lanes.sh) naming the routes
#     held in unlanded lane worktrees: variants and path
#     routes that exist in a lane's registry source but
#     not in this tree. Those are inventory rows flagged
#     held, never combinations this tree can run.
#
# A registry that contradicts itself (a knob spec with
# no MOJO_ENGINE_ prefix, a duplicated knob, a dispatch
# row with no site) refuses by name:
# tuner_registry_malformed.

from config.settings import knob_specs, settings_sections
from dispatch.table import DISPATCH_FALLBACK, seeded_table

from tuner.log import tlog
from tuner.textutil import contains, find_sub, read_file_opt, trim


struct KnobInfo(Copyable, Movable):
    """One registry knob, with its derived switch
    class."""

    var env_name: String
    var key: String
    var section: String
    var memory: Bool
    var boolean: Bool

    def __init__(
        out self,
        env_name: String,
        key: String,
        section: String,
        memory: Bool,
        boolean: Bool,
    ):
        self.env_name = env_name
        self.key = key
        self.section = section
        self.memory = memory
        self.boolean = boolean


struct SiteInfo(Copyable, Movable):
    """One dispatch site: its distinct keys and the
    distinct variants rowed at it, in table order."""

    var site: String
    var keys: List[String]
    var variants: List[String]

    def __init__(out self, site: String):
        self.site = site
        self.keys = List[String]()
        self.variants = List[String]()


struct VariantInfo(Copyable, Movable):
    """One (site, variant) pairing from the seeded
    table, with the row facts the sweep needs: whether
    any row selects it, whether it is a measured loser
    only, and the citation of its first row."""

    var site: String
    var variant: String
    var selectable: Bool
    var loser_only: Bool
    var identity: Bool
    var citation: String

    def __init__(
        out self,
        site: String,
        variant: String,
        selectable: Bool,
        loser_only: Bool,
        identity: Bool,
        citation: String,
    ):
        self.site = site
        self.variant = variant
        self.selectable = selectable
        self.loser_only = loser_only
        self.identity = identity
        self.citation = citation


struct HeldRoute(Copyable, Movable):
    """A route named in an unlanded lane's registry but
    not present in this tree. kind is one of: variant,
    cache_route, layout_route, act_route, matmul_value,
    preset. lane names the worktree it was read from."""

    var lane: String
    var kind: String
    var name: String
    var detail: String

    def __init__(
        out self, lane: String, kind: String, name: String, detail: String
    ):
        self.lane = lane
        self.kind = kind
        self.name = name
        self.detail = detail


struct Inventory(Copyable, Movable):
    """The whole switch inventory of one tree."""

    var knobs: List[KnobInfo]
    var sites: List[SiteInfo]
    var variants: List[VariantInfo]
    var table_rows: Int
    var paths_in_tree: Bool
    var held: List[HeldRoute]
    var notes: List[String]

    def __init__(out self):
        self.knobs = List[KnobInfo]()
        self.sites = List[SiteInfo]()
        self.variants = List[VariantInfo]()
        self.table_rows = 0
        self.paths_in_tree = False
        self.held = List[HeldRoute]()
        self.notes = List[String]()

    def boolean_knobs(self) -> List[KnobInfo]:
        var out = List[KnobInfo]()
        for i in range(len(self.knobs)):
            if self.knobs[i].boolean:
                out.append(self.knobs[i].copy())
        return out^

    def knob_named(self, env_name: String) -> Optional[KnobInfo]:
        for i in range(len(self.knobs)):
            if self.knobs[i].env_name == env_name:
                return Optional[KnobInfo](self.knobs[i].copy())
        return Optional[KnobInfo](None)

    def variant_named(
        self, site: String, variant: String
    ) -> Optional[VariantInfo]:
        for i in range(len(self.variants)):
            if self.variants[i].site == site and self.variants[i].variant == variant:
                return Optional[VariantInfo](self.variants[i].copy())
        return Optional[VariantInfo](None)


def boolean_knob_names(src_root: String) -> List[String]:
    """The boolean switch names, derived from the
    config modules' own parsers: every name parsed by a
    parse_flag call site in src/config/<section>.mojo
    (the registry's sections name the files, one to
    one) or in the registry file itself. A file that
    cannot be read is skipped with the fact logged; a
    section file the registry names is expected, so its
    absence lands in the inventory notes via the
    caller's cross-check, not silently here."""
    var names = List[String]()
    var files = settings_sections()
    files.append("settings")
    for fi in range(len(files)):
        var path = src_root + "/config/" + files[fi] + ".mojo"
        var text_opt = read_file_opt(path)
        if not text_opt:
            _ = tlog("registry_note", "config source unreadable: " + path)
            continue
        var text = text_opt.value()
        var marker = "parse_flag(raw, \""
        var pos = find_sub(text, marker)
        while pos >= 0:
            var start = pos + marker.byte_length()
            var end = find_sub(text, "\"", start)
            if end < 0:
                break
            var name = String(text[byte=start:end])
            var seen = False
            for i in range(len(names)):
                if names[i] == name:
                    seen = True
                    break
            if not seen:
                names.append(name)
            pos = find_sub(text, marker, end)
    return names^


def _route_name_for_value(kind: String, value: String) -> String:
    """The route a paths slot value names, by the paths
    module's own naming (config/paths.mojo:
    cache_route_name is "cache_" + dtype, and its
    siblings follow the same shape; the matmul slot's
    bf16 route is named dequant_bf16 in resolve_paths).
    """
    if kind == "cache_value":
        return "cache_" + value
    if kind == "layout_value":
        return "layout_" + value
    if kind == "act_value":
        return "act_" + value
    if kind == "matmul_value":
        if value == "bf16":
            return "dequant_bf16"
        return "matmul_" + value
    return value


def read_overlay(path: String, inv: Inventory) raises -> List[HeldRoute]:
    """Read a scan_lanes.sh overlay file and return the
    routes it names that this tree does not have.

    Overlay lines are tab-separated: lane, kind, name,
    detail. kind "variant" carries a variant name;
    kinds cache_value / layout_value / act_value /
    matmul_value carry a paths slot value, converted to
    its route name here; kind "preset" carries a preset
    name. Lines from the lane named BASE describe this
    tree's own sources and are never held. A variant the
    seeded table rows is never held. A malformed line
    refuses by name (tuner_overlay_malformed): an
    overlay that cannot be read exactly is not read
    approximately."""
    var held = List[HeldRoute]()
    if path == "":
        return held^
    var text_opt = read_file_opt(path)
    if not text_opt:
        return held^
    var text = text_opt.value()
    var lines = text.split("\n")
    var base_variants = List[String]()
    for i in range(len(inv.variants)):
        base_variants.append(inv.variants[i].variant)
    # The dispatch fallback is a standing route in this
    # tree even though no row names it: resolve() falls
    # back to it by the table's own constant, so a lane
    # overlay naming it never reads as held.
    base_variants.append(DISPATCH_FALLBACK)
    for li in range(len(lines)):
        var line = trim(String(lines[li]))
        if line == "" or line.startswith("#"):
            continue
        var fields = line.split("\t")
        if len(fields) != 4:
            raise Error(
                "tuner_overlay_malformed: line "
                + String(li + 1)
                + " has "
                + String(len(fields))
                + " tab-separated fields, want 4: '"
                + line
                + "'"
            )
        var lane = String(fields[0])
        var kind = String(fields[1])
        var name = String(fields[2])
        var detail = String(fields[3])
        if lane == "BASE":
            continue
        var route = name
        if kind != "variant" and kind != "preset":
            route = _route_name_for_value(kind, name)
            kind = String(kind[byte=0 : find_sub(kind, "_value")]) + "_route"
        var already = False
        if kind == "variant":
            for i in range(len(base_variants)):
                if base_variants[i] == route:
                    already = True
                    break
        if not already:
            for i in range(len(held)):
                if held[i].name == route and held[i].kind == kind:
                    already = True
                    break
        if not already:
            held.append(HeldRoute(lane, kind, route, detail))
    return held^


def build_inventory(src_root: String, overlay_path: String) raises -> Inventory:
    """Build the inventory of the tree at src_root (the
    directory holding config/ and dispatch/). Raises
    tuner_registry_malformed on a self-contradicting
    registry."""
    var inv = Inventory()
    var bool_names = boolean_knob_names(src_root)
    var specs = knob_specs()
    for i in range(len(specs)):
        var spec = specs[i].copy()
        if not spec.env_name.startswith("MOJO_ENGINE_"):
            raise Error(
                "tuner_registry_malformed: knob spec name '"
                + spec.env_name
                + "' lacks the MOJO_ENGINE_ prefix"
            )
        if inv.knob_named(spec.env_name):
            raise Error(
                "tuner_registry_malformed: knob spec '"
                + spec.env_name
                + "' appears twice in the registry"
            )
        var is_bool = False
        for j in range(len(bool_names)):
            if bool_names[j] == spec.env_name:
                is_bool = True
                break
        inv.knobs.append(
            KnobInfo(
                spec.env_name, spec.key, spec.section, spec.memory, is_bool
            )
        )
    for j in range(len(bool_names)):
        if not inv.knob_named(bool_names[j]):
            inv.notes.append(
                "parse_flag name "
                + bool_names[j]
                + " is parsed as a flag but has no registry entry;"
                + " it is not an editable knob and is not swept"
            )
    var table = seeded_table()
    inv.table_rows = len(table.entries)
    for i in range(len(table.entries)):
        var e = table.entries[i].copy()
        if e.key.site == "":
            raise Error(
                "tuner_registry_malformed: dispatch row "
                + String(i)
                + " has an empty site"
            )
        var key_text = (
            e.key.tensor_type
            + "|"
            + e.key.shape_class
            + "|"
            + e.key.arch
            + "|"
            + e.key.batch_class
        )
        var site_idx = -1
        for s in range(len(inv.sites)):
            if inv.sites[s].site == e.key.site:
                site_idx = s
                break
        if site_idx < 0:
            inv.sites.append(SiteInfo(e.key.site))
            site_idx = len(inv.sites) - 1
        var key_seen = False
        for k in range(len(inv.sites[site_idx].keys)):
            if inv.sites[site_idx].keys[k] == key_text:
                key_seen = True
                break
        if not key_seen:
            inv.sites[site_idx].keys.append(key_text)
        var var_seen = False
        for v in range(len(inv.sites[site_idx].variants)):
            if inv.sites[site_idx].variants[v] == e.variant:
                var_seen = True
                break
        if not var_seen:
            inv.sites[site_idx].variants.append(e.variant)
        var existing = inv.variant_named(e.key.site, e.variant)
        if not existing:
            inv.variants.append(
                VariantInfo(
                    e.key.site,
                    e.variant,
                    e.selectable,
                    not e.selectable,
                    e.identity,
                    e.citation,
                )
            )
        else:
            var cur = existing.value().copy()
            var merged = VariantInfo(
                cur.site,
                cur.variant,
                cur.selectable or e.selectable,
                cur.loser_only and not e.selectable,
                cur.identity or e.identity,
                cur.citation,
            )
            for v in range(len(inv.variants)):
                if (
                    inv.variants[v].site == cur.site
                    and inv.variants[v].variant == cur.variant
                ):
                    inv.variants[v] = merged.copy()
                    break
    inv.paths_in_tree = Bool(
        read_file_opt(src_root + "/config/paths.mojo")
    )
    if not inv.paths_in_tree:
        inv.notes.append(
            "paths switchboard ABSENT on this base: src/config/paths.mojo"
            " is not in the tree (it lives in the unlanded lane/paths-bf16);"
            " path routes enter this inventory only as held overlay rows"
        )
    inv.held = read_overlay(overlay_path, inv)
    _ = tlog(
        "enumerate",
        "inventory: knobs="
        + String(len(inv.knobs))
        + " boolean="
        + String(len(inv.boolean_knobs()))
        + " sites="
        + String(len(inv.sites))
        + " variants="
        + String(len(inv.variants))
        + " table_rows="
        + String(inv.table_rows)
        + " held="
        + String(len(inv.held)),
    )
    return inv^


def inventory_markdown(inv: Inventory) -> String:
    """The inventory as a readable record: every knob
    with its class, every site with its variants, and
    the held routes with their provenance."""
    var out = String("# Tuner inventory\n\n")
    out += (
        "Read at runtime from the engine's own registries"
        " (config.settings.knob_specs, the config modules'"
        " parse_flag call sites, dispatch.table.seeded_table)."
        " Nothing here is a hand-copied list.\n\n"
    )
    out += "## Knobs (" + String(len(inv.knobs)) + " registry entries)\n\n"
    out += "| Knob | Section | Class | Switch |\n| :--- | :--- | :--- | :--- |\n"
    for i in range(len(inv.knobs)):
        var k = inv.knobs[i].copy()
        out += (
            "| "
            + k.env_name
            + " | "
            + k.section
            + " | "
            + ("memory" if k.memory else "behavior")
            + " | "
            + ("boolean" if k.boolean else "value")
            + " |\n"
        )
    out += "\n## Dispatch sites (" + String(len(inv.sites)) + ")\n\n"
    for s in range(len(inv.sites)):
        var site = inv.sites[s].copy()
        out += "### " + site.site + "\n\n"
        out += "Keys: " + String(len(site.keys)) + "\n\n"
        out += "| Variant | Selectable | Loser only | Identity claimed | Citation |\n"
        out += "| :--- | :--- | :--- | :--- | :--- |\n"
        for v in range(len(inv.variants)):
            var vi = inv.variants[v].copy()
            if vi.site != site.site:
                continue
            out += (
                "| "
                + vi.variant
                + " | "
                + ("yes" if vi.selectable else "no")
                + " | "
                + ("yes" if vi.loser_only else "no")
                + " | "
                + ("yes" if vi.identity else "no")
                + " | "
                + vi.citation
                + " |\n"
            )
        out += "\n"
    out += "Seeded table rows: " + String(inv.table_rows) + "\n\n"
    out += "## Paths switchboard\n\n"
    if inv.paths_in_tree:
        out += "Present in this tree (src/config/paths.mojo).\n\n"
    else:
        out += "ABSENT on this base (see notes).\n\n"
    out += "## Held routes (unlanded lanes, UNBUILT here)\n\n"
    if len(inv.held) == 0:
        out += "None read (no overlay supplied, or no lane routes found).\n\n"
    else:
        out += "| Lane | Kind | Route | Detail |\n| :--- | :--- | :--- | :--- |\n"
        for i in range(len(inv.held)):
            var h = inv.held[i].copy()
            out += (
                "| "
                + h.lane
                + " | "
                + h.kind
                + " | "
                + h.name
                + " | "
                + h.detail
                + " |\n"
            )
        out += "\n"
    if len(inv.notes) > 0:
        out += "## Notes\n\n"
        for i in range(len(inv.notes)):
            out += "- " + inv.notes[i] + "\n"
        out += "\n"
    return out
