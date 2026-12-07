# microkernels/compare.mojo - the baseline file and
# the regression comparison.
#
# A baseline is a filed set of host rates, one line
# per kernel: name, module, shape set, rate, unit,
# under a comment header that says where the numbers
# were measured. Rates are only ever compared against
# a baseline from the same class of machine; the
# header carries the label so a cross-machine compare
# is visible in the file itself. The comparison flags
# any kernel whose current rate falls below its
# baseline by more than the tolerance, and the flag
# NAMES THE MODULE: that is the harness's whole point,
# a slowdown proven to one module instead of guessed
# at the whole engine.

from microkernels.textutil import (
    fmt_rate,
    parse_number_opt,
    split_fields,
    split_lines,
    trim,
)


struct KernelResult(Copyable, Movable):
    """One kernel's measured line."""

    var name: String
    var module: String
    var shape: String
    var unit: String
    var rate: Float64
    var checksum: Float64

    def __init__(
        out self,
        name: String,
        module: String,
        shape: String,
        unit: String,
        rate: Float64,
        checksum: Float64,
    ):
        self.name = name
        self.module = module
        self.shape = shape
        self.unit = unit
        self.rate = rate
        self.checksum = checksum


struct BaselineRow(Copyable, Movable):
    """One filed baseline line."""

    var name: String
    var module: String
    var shape: String
    var unit: String
    var rate: Float64

    def __init__(
        out self, name: String, module: String, shape: String, unit: String, rate: Float64
    ):
        self.name = name
        self.module = module
        self.shape = shape
        self.unit = unit
        self.rate = rate


def format_result_line(r: KernelResult) -> String:
    """The one filed line per measured kernel."""
    return (
        "MICROKERNEL name="
        + r.name
        + " module="
        + r.module
        + " shape="
        + r.shape
        + " rate="
        + fmt_rate(r.rate)
        + " unit="
        + r.unit
        + " checksum="
        + fmt_rate(r.checksum)
    )


def format_baseline(results: List[KernelResult], label: String) -> String:
    """The baseline file text: a comment header naming
    the measurement label, then one line per kernel."""
    var out = "# microkernels baseline\n"
    out += "# measured: " + label + "\n"
    out += "# fields: name module shape rate unit\n"
    for i in range(len(results)):
        var r = results[i].copy()
        out += (
            r.name
            + " "
            + r.module
            + " "
            + r.shape
            + " "
            + fmt_rate(r.rate)
            + " "
            + r.unit
            + "\n"
        )
    return out


def parse_baseline(text: String) raises -> List[BaselineRow]:
    """Parse a baseline file. Blank lines and comment
    lines (starting with #) are skipped; any other
    malformed line refuses by name with its line
    number, so a corrupt baseline never silently
    compares against nothing."""
    var rows = List[BaselineRow]()
    var lines = split_lines(text)
    for ln in range(len(lines)):
        var line = trim(lines[ln])
        if line == "" or line.startswith("#"):
            continue
        var fields = split_fields(line)
        if len(fields) != 5:
            raise Error(
                "microkernels_baseline_malformed: line "
                + String(ln + 1)
                + " has "
                + String(len(fields))
                + " fields, expected 5"
            )
        var rate = parse_number_opt(fields[3])
        if not rate:
            raise Error(
                "microkernels_baseline_malformed: line "
                + String(ln + 1)
                + " rate '"
                + fields[3]
                + "' is not a number"
            )
        rows.append(
            BaselineRow(fields[0], fields[1], fields[2], fields[4], rate.value())
        )
    if len(rows) == 0:
        raise Error(
            "microkernels_baseline_malformed: no kernel rows in the baseline"
        )
    return rows^


def compare_results(
    current: List[KernelResult], baseline: List[BaselineRow], tolerance_pct: Float64
) -> Tuple[List[String], Int]:
    """Compare current rates against the baseline.
    Rows match on name AND module (cycle-3 fix G225:
    the same kernel name in two modules is two rows).
    Returns the verdict lines and the regression
    count. A regression, a missing kernel, a changed
    shape, or a changed unit counts; a new kernel is
    reported but does not count."""
    var lines = List[String]()
    var regressions = 0
    for b in range(len(baseline)):
        var brow = baseline[b].copy()
        var found: Optional[KernelResult] = None
        for c in range(len(current)):
            if current[c].name == brow.name and current[c].module == brow.module:
                found = Optional[KernelResult](current[c].copy())
                break
        if not found:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + brow.name
                + " module="
                + brow.module
                + " status=MISSING"
            )
            regressions += 1
            continue
        var cur = found.value().copy()
        if cur.shape != brow.shape:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + brow.name
                + " module="
                + brow.module
                + " status=SHAPE-CHANGED baseline_shape="
                + brow.shape
                + " current_shape="
                + cur.shape
            )
            regressions += 1
            continue
        if cur.unit != brow.unit:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + brow.name
                + " module="
                + brow.module
                + " status=UNIT-CHANGED baseline_unit="
                + brow.unit
                + " current_unit="
                + cur.unit
            )
            regressions += 1
            continue
        var floor = brow.rate * (1.0 - tolerance_pct / 100.0)
        if cur.rate < floor:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + brow.name
                + " module="
                + brow.module
                + " status=REGRESSION baseline="
                + fmt_rate(brow.rate)
                + " current="
                + fmt_rate(cur.rate)
                + " unit="
                + brow.unit
            )
            regressions += 1
        else:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + brow.name
                + " module="
                + brow.module
                + " status=OK baseline="
                + fmt_rate(brow.rate)
                + " current="
                + fmt_rate(cur.rate)
                + " unit="
                + brow.unit
            )
    for c in range(len(current)):
        var known = False
        for b in range(len(baseline)):
            if baseline[b].name == current[c].name and baseline[b].module == current[c].module:
                known = True
                break
        if not known:
            lines.append(
                "MICROKERNEL-COMPARE name="
                + current[c].name
                + " module="
                + current[c].module
                + " status=NEW"
            )
    return (lines^, regressions)
