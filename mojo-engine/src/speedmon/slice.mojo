# speedmon/slice.mojo - one sampling slice and the
# summary math over a run's slices.
#
# A slice is one closed time window: how many tokens
# completed inside it, how wide it actually was, and the
# device readings (GPU clock, power, busy) sampled at
# its close. A reading the source could not supply is
# ABSENT (an empty Optional), never a zero: a zero would
# read as a measured 0 MHz / 0 mW and poison every range
# and mean the summary computes. The summary functions
# here are pure over planted slices, so the tests prove
# the math without a device or a clock.

from std.math import ceil


struct SpeedSlice(Copyable, Movable):
    """One closed sampling window.

    start_ns / width_ns are perf_counter_ns figures.
    clock_mhz is the GPU shader clock in MHz, power_mw
    the board power in milliwatts, busy_pct the GPU busy
    percent; each is absent when the source had no such
    reading at the slice's close.
    """

    var start_ns: Int64
    var width_ns: Int64
    var tokens: Int
    var clock_mhz: Optional[Int]
    var power_mw: Optional[Int]
    var busy_pct: Optional[Int]

    def __init__(
        out self,
        start_ns: Int64 = 0,
        width_ns: Int64 = 0,
        tokens: Int = 0,
        clock_mhz: Optional[Int] = Optional[Int](None),
        power_mw: Optional[Int] = Optional[Int](None),
        busy_pct: Optional[Int] = Optional[Int](None),
    ):
        self.start_ns = start_ns
        self.width_ns = width_ns
        self.tokens = tokens
        self.clock_mhz = clock_mhz
        self.power_mw = power_mw
        self.busy_pct = busy_pct

    def rate_tok_s(self) -> Float64:
        """Achieved tokens per second over this slice's
        own width. A non-positive width cannot carry a
        rate and reads 0 rather than dividing by it."""
        if self.width_ns <= 0:
            return Float64(0)
        return (
            Float64(self.tokens)
            * Float64(1_000_000_000)
            / Float64(self.width_ns)
        )


def percentile_nearest_rank(sorted_values: List[Float64], pct: Int) -> Float64:
    """The nearest-rank percentile of an ascending list:
    the value at rank ceil(pct/100 * n), 1-based, clamped
    into the list. An empty list reads 0 (the summary
    only calls this with at least one slice)."""
    var n = len(sorted_values)
    if n == 0:
        return Float64(0)
    var rank = Int(ceil(Float64(pct) * Float64(n) / Float64(100)))
    if rank < 1:
        rank = 1
    if rank > n:
        rank = n
    return sorted_values[rank - 1]


def _sorted_rates(slices: List[SpeedSlice]) -> List[Float64]:
    """The slices' rates, ascending (insertion sort: the
    ring is config-bounded and this runs once per run,
    at summary time, never per token)."""
    var rates = List[Float64]()
    for i in range(len(slices)):
        rates.append(slices[i].rate_tok_s())
    for i in range(1, len(rates)):
        var v = rates[i]
        var j = i - 1
        while j >= 0 and rates[j] > v:
            rates[j + 1] = rates[j]
            j -= 1
        rates[j + 1] = v
    return rates^


struct SpeedSummary(Copyable, Movable):
    """The readout over one run.

    mean_tok_s rides on the run totals (every closed
    window, including ones the ring has overwritten), so
    it stays exact over the whole run. min / p50 / p95
    and the device ranges ride on the RETAINED slices
    only: once the ring wraps, the overwritten windows
    are gone and the summary says so through
    slices_retained vs windows_total rather than
    pretending otherwise. Device figures carry a present
    count each; a count of 0 means the source never had
    the reading and the figure fields are 0 as inert
    placeholders, not measurements.
    """

    var windows_total: Int
    var slices_retained: Int
    var tokens_total: Int
    var mean_tok_s: Float64
    var min_tok_s: Float64
    var p50_tok_s: Float64
    var p95_tok_s: Float64
    var clock_present: Int
    var clock_mhz_min: Int
    var clock_mhz_max: Int
    var power_present: Int
    var power_mw_min: Int
    var power_mw_max: Int
    var busy_present: Int
    var busy_pct_mean: Float64

    def __init__(
        out self,
        windows_total: Int = 0,
        slices_retained: Int = 0,
        tokens_total: Int = 0,
        mean_tok_s: Float64 = 0,
        min_tok_s: Float64 = 0,
        p50_tok_s: Float64 = 0,
        p95_tok_s: Float64 = 0,
        clock_present: Int = 0,
        clock_mhz_min: Int = 0,
        clock_mhz_max: Int = 0,
        power_present: Int = 0,
        power_mw_min: Int = 0,
        power_mw_max: Int = 0,
        busy_present: Int = 0,
        busy_pct_mean: Float64 = 0,
    ):
        self.windows_total = windows_total
        self.slices_retained = slices_retained
        self.tokens_total = tokens_total
        self.mean_tok_s = mean_tok_s
        self.min_tok_s = min_tok_s
        self.p50_tok_s = p50_tok_s
        self.p95_tok_s = p95_tok_s
        self.clock_present = clock_present
        self.clock_mhz_min = clock_mhz_min
        self.clock_mhz_max = clock_mhz_max
        self.power_present = power_present
        self.power_mw_min = power_mw_min
        self.power_mw_max = power_mw_max
        self.busy_present = busy_present
        self.busy_pct_mean = busy_pct_mean


def summarize(
    slices: List[SpeedSlice],
    windows_total: Int,
    tokens_total: Int,
    elapsed_total_ns: Int64,
) -> SpeedSummary:
    """Build the summary from the retained slices and
    the run totals the monitor kept beside the ring."""
    var summary = SpeedSummary()
    summary.windows_total = windows_total
    summary.slices_retained = len(slices)
    summary.tokens_total = tokens_total
    if elapsed_total_ns > 0:
        summary.mean_tok_s = (
            Float64(tokens_total)
            * Float64(1_000_000_000)
            / Float64(elapsed_total_ns)
        )
    if len(slices) > 0:
        var rates = _sorted_rates(slices)
        summary.min_tok_s = rates[0]
        summary.p50_tok_s = percentile_nearest_rank(rates, 50)
        summary.p95_tok_s = percentile_nearest_rank(rates, 95)
    var busy_sum = Float64(0)
    for i in range(len(slices)):
        var s = slices[i].copy()
        if s.clock_mhz:
            var v = s.clock_mhz.value()
            if summary.clock_present == 0 or v < summary.clock_mhz_min:
                summary.clock_mhz_min = v
            if summary.clock_present == 0 or v > summary.clock_mhz_max:
                summary.clock_mhz_max = v
            summary.clock_present += 1
        if s.power_mw:
            var v = s.power_mw.value()
            if summary.power_present == 0 or v < summary.power_mw_min:
                summary.power_mw_min = v
            if summary.power_present == 0 or v > summary.power_mw_max:
                summary.power_mw_max = v
            summary.power_present += 1
        if s.busy_pct:
            busy_sum += Float64(s.busy_pct.value())
            summary.busy_present += 1
    if summary.busy_present > 0:
        summary.busy_pct_mean = busy_sum / Float64(summary.busy_present)
    return summary^


def _range_text(present: Int, lo: Int, hi: Int, unit: String) -> String:
    """One device range as the summary line spells it:
    "lo..hi<unit>" over the slices that carried the
    reading, or "absent" when none did."""
    if present == 0:
        return String("absent")
    return String(lo) + ".." + String(hi) + unit


def summary_line(summary: SpeedSummary) -> String:
    """The summary as one diag line: the same figures
    emit_summary puts on the telemetry span, spelled for
    the operator's log. Absent device readings print as
    the word absent, never as a number."""
    var line = String("speedmon.summary")
    line += " windows=" + String(summary.windows_total)
    line += " slices=" + String(summary.slices_retained)
    line += " tokens=" + String(summary.tokens_total)
    line += " mean_tok_s=" + String(summary.mean_tok_s)
    line += " min_tok_s=" + String(summary.min_tok_s)
    line += " p50_tok_s=" + String(summary.p50_tok_s)
    line += " p95_tok_s=" + String(summary.p95_tok_s)
    line += " clock_mhz=" + _range_text(
        summary.clock_present,
        summary.clock_mhz_min,
        summary.clock_mhz_max,
        "",
    )
    line += " power_mw=" + _range_text(
        summary.power_present,
        summary.power_mw_min,
        summary.power_mw_max,
        "",
    )
    if summary.busy_present == 0:
        line += " busy_pct=absent"
    else:
        line += " busy_pct=" + String(summary.busy_pct_mean)
    return line^
