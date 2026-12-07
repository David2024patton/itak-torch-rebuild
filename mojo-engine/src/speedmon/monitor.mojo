# speedmon/monitor.mojo - the effective speed monitor:
# achieved performance sampled in fine time slices
# while a generation run runs, so the settings a run
# reports can be checked against the behavior the
# hardware actually showed.
#
# HOW IT IS FED. A generation loop reports each
# completed token with the perf_counter_ns reading at
# its completion (record_step; record_tokens for a
# caller that completes several at once, e.g. a verify
# round). Reports accumulate into the open slice; when
# a report's timestamp crosses the slice boundary, the
# elapsed slices close in order, each sampling the
# metrics source once at its close. A token is credited
# to the slice its completion is reported in: with the
# default 100 ms slices and per-token reporting, a token
# can land at most one slice late, and the slice it
# lands in is the one it finished in all but that
# boundary case.
#
# WHAT IT KEEPS. Closed slices go into a ring bounded
# by config (SPEEDMON_RING_SLICES); once the ring wraps,
# the oldest slices are overwritten. The run totals
# (windows, tokens, elapsed) are kept beside the ring
# and never overwritten, so the summary's mean is exact
# over the whole run while its percentiles and device
# ranges cover the retained slices, and the summary
# states both counts so the difference is never hidden.
#
# COST, STATED PLAINLY. While disabled the monitor is
# never constructed on a wired path and record calls
# are not made at all (the runners choose the plain
# loops; see wiring.mojo). record_* on a constructed
# but disabled monitor returns at the first check. While
# enabled, a report is a timestamp comparison and an
# increment per token, plus one source sample (three
# small file reads on the device source) per closed
# slice: at the default 100 ms slice width that averages
# ten samples per elapsed second, but the samples are not
# spread in time: slices close lazily on the next token
# report, so a gap of N slice widths is sampled as one
# burst of N source samples (three small file reads each)
# inside that single record call, against decode steps
# that cost tens of milliseconds each. The sampling cost is
# part of what the slices measure; it is not hidden,
# and the slice widths in the summary are wall widths,
# sampling included.

from diag import log_debug
from telemetry import Attr, Telemetry, attr_float, attr_int
from speedmon.slice import SpeedSlice, SpeedSummary, summarize, summary_line
from speedmon.source import MetricsSource


struct SpeedMonitor[S: MetricsSource](Movable):
    """One run's monitor. Construct from the loaded
    config's values and a source; begin() opens the
    first slice, record_*() feeds it, finish() closes
    the tail slice, summary() reads the run out.
    """

    var enabled: Bool
    var slice_ns: Int64
    var ring_capacity: Int
    var source: Self.S
    var ring: List[SpeedSlice]
    var write_idx: Int
    var windows_total: Int
    var tokens_total: Int
    var elapsed_total_ns: Int64
    var open: Bool
    var cur_start_ns: Int64
    var cur_tokens: Int

    @staticmethod
    def new(
        enabled: Bool,
        slice_ms: Int,
        ring_slices: Int,
        var source: Self.S,
    ) raises -> SpeedMonitor[Self.S]:
        """The validating constructor (cycle-3 critic fix
        G066): slice_ms <= 0 refuses speedmon_bad_slice
        and ring_slices <= 0 refuses speedmon_bad_ring,
        both by name through the diag seam, before any
        state exists. The raw __init__ stays for the
        config-guarded construction paths, whose parser
        already refuses non-positive values; a direct
        caller who skips that parser comes through here,
        because with slice_ns == 0 record_tokens would
        spin forever closing zero-width slices and with
        ring_capacity == 0 _close_slice would trap on
        the modulo."""
        if slice_ms <= 0:
            var _msg = (
                "speedmon_bad_slice: slice_ms must be positive, got "
                + String(slice_ms)
            )
            _ = log_debug("speedmon", "refusing: " + _msg)
            raise Error(_msg)
        if ring_slices <= 0:
            var _msg2 = (
                "speedmon_bad_ring: ring_slices must be positive, got "
                + String(ring_slices)
            )
            _ = log_debug("speedmon", "refusing: " + _msg2)
            raise Error(_msg2)
        return SpeedMonitor[Self.S](enabled, slice_ms, ring_slices, source^)

    def __init__(
        out self,
        enabled: Bool,
        slice_ms: Int,
        ring_slices: Int,
        var source: Self.S,
    ):
        self.enabled = enabled
        self.slice_ns = Int64(slice_ms) * Int64(1_000_000)
        self.ring_capacity = ring_slices
        self.source = source^
        self.ring = List[SpeedSlice]()
        for _ in range(ring_slices):
            self.ring.append(SpeedSlice())
        self.write_idx = 0
        self.windows_total = 0
        self.tokens_total = 0
        self.elapsed_total_ns = Int64(0)
        self.open = False
        self.cur_start_ns = Int64(0)
        self.cur_tokens = 0

    def begin(mut self, now_ns: Int64):
        """Open the first slice at now_ns. A second
        begin while a slice is open is ignored: the run
        has one start, and a stray call must not reset
        the accounting."""
        if not self.enabled or self.open:
            return
        self.open = True
        self.cur_start_ns = now_ns
        self.cur_tokens = 0
        _ = log_debug(
            "speedmon",
            "monitor begin slice_ms="
            + String(self.slice_ns // Int64(1_000_000))
            + " ring_slices="
            + String(self.ring_capacity),
        )

    def _close_slice(mut self, width_ns: Int64):
        """Close the open slice at the given width:
        sample the source once, store the slice in the
        ring, and fold it into the run totals."""
        var slice = SpeedSlice(
            start_ns=self.cur_start_ns,
            width_ns=width_ns,
            tokens=self.cur_tokens,
            clock_mhz=self.source.read_clock_mhz(),
            power_mw=self.source.read_power_mw(),
            busy_pct=self.source.read_busy_pct(),
        )
        self.ring[self.write_idx] = slice^
        self.write_idx = (self.write_idx + 1) % self.ring_capacity
        self.windows_total += 1
        self.tokens_total += self.cur_tokens
        self.elapsed_total_ns += width_ns
        self.cur_tokens = 0

    def record_tokens(mut self, count: Int, now_ns: Int64):
        """Credit count completed tokens, reported at
        now_ns. Every slice boundary the timestamp has
        crossed closes in order first (an idle gap closes
        as zero-token slices: the gap is real behavior
        and the mean must see it). A timestamp behind the
        open slice's start (a clock step backwards) is
        clamped into the open slice rather than rewinding
        it. No-ops while disabled or before begin()."""
        if not self.enabled or not self.open or count <= 0:
            return
        var at = now_ns
        if at < self.cur_start_ns:
            at = self.cur_start_ns
        while at >= self.cur_start_ns + self.slice_ns:
            self._close_slice(self.slice_ns)
            self.cur_start_ns += self.slice_ns
        self.cur_tokens += count

    def record_step(mut self, now_ns: Int64):
        """Credit one completed token at now_ns: the
        generation loops' per-token report."""
        self.record_tokens(1, now_ns)

    def finish(mut self, now_ns: Int64):
        """Close the tail slice at now_ns and end the
        run. The tail keeps its true partial width, so
        its rate is honest; a finish at or before the
        slice start with tokens still open folds those
        tokens into the run totals instead of minting a
        zero-width slice whose rate would read as a
        measured 0 tok/s, and with no tokens it closes
        nothing (there is no window to report)."""
        if not self.enabled or not self.open:
            return
        var width = now_ns - self.cur_start_ns
        if width > 0:
            self._close_slice(width)
        elif self.cur_tokens > 0:
            # No measurable window: credit the tokens to the run
            # totals without minting a zero-width slice whose
            # rate would read as a measured 0 tok/s.
            self.tokens_total += self.cur_tokens
            self.cur_tokens = 0
            _ = log_debug(
                "speedmon",
                "finish_clamped: tail tokens folded into run totals"
                " (no measurable window)",
            )
        self.open = False

    def retained_slices(self) -> List[SpeedSlice]:
        """The ring's slices, oldest first."""
        var out = List[SpeedSlice]()
        var retained = self.windows_total
        if retained > self.ring_capacity:
            retained = self.ring_capacity
        var start = (self.write_idx - retained) % self.ring_capacity
        if start < 0:
            start += self.ring_capacity
        for i in range(retained):
            out.append(self.ring[(start + i) % self.ring_capacity].copy())
        return out^

    def summary(self) -> SpeedSummary:
        """The run's readout (speedmon.slice.summarize):
        the query entry point a runner calls after the
        run to get the figures in struct form."""
        return summarize(
            self.retained_slices(),
            self.windows_total,
            self.tokens_total,
            self.elapsed_total_ns,
        )

    def summary_text(self) -> String:
        """The summary as the one diag line (the same
        figures emit_summary puts on the span)."""
        return summary_line(self.summary())

    def log_summary(self) -> String:
        """Emit the summary through the diag seam and
        return the line, so a caller (or a test) holds
        the same text the operator's log shows."""
        var line = self.summary_text()
        _ = log_debug("speedmon", line)
        return line

    def emit_summary(mut self, mut tel: Telemetry):
        """Emit the summary as the speedmon.summary span
        through the telemetry sink (emit_summary_span,
        which see)."""
        emit_summary_span(self.summary(), tel)


def emit_summary_span(summary: SpeedSummary, mut tel: Telemetry):
    """The speedmon.summary span for one summary: the
    same figures as the diag line, as attributes.
    Device attributes ride only when the source
    supplied the reading (a present count above zero),
    so an absent clock or power never reaches the
    collector as a number. A disabled sink makes this
    a no-op, exactly the sink's standing discipline.
    A free function beside the monitor's method so a
    caller that holds only the summary (the phased GPU
    runner, whose monitor dies with the phase) emits
    the identical span."""
    var attrs = List[Attr]()
    attrs.append(attr_int("speedmon.windows", summary.windows_total))
    attrs.append(attr_int("speedmon.slices", summary.slices_retained))
    attrs.append(attr_int("speedmon.tokens", summary.tokens_total))
    attrs.append(attr_float("speedmon.mean_tok_per_s", summary.mean_tok_s))
    attrs.append(attr_float("speedmon.min_tok_per_s", summary.min_tok_s))
    attrs.append(attr_float("speedmon.p50_tok_per_s", summary.p50_tok_s))
    attrs.append(attr_float("speedmon.p95_tok_per_s", summary.p95_tok_s))
    if summary.clock_present > 0:
        attrs.append(attr_int("speedmon.clock_mhz_min", summary.clock_mhz_min))
        attrs.append(attr_int("speedmon.clock_mhz_max", summary.clock_mhz_max))
    if summary.power_present > 0:
        attrs.append(attr_int("speedmon.power_mw_min", summary.power_mw_min))
        attrs.append(attr_int("speedmon.power_mw_max", summary.power_mw_max))
    if summary.busy_present > 0:
        attrs.append(
            attr_float("speedmon.busy_pct_mean", summary.busy_pct_mean)
        )
    tel.emit("speedmon.summary", attrs^)
