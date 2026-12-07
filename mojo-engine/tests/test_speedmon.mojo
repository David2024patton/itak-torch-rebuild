# test_speedmon.mojo - the effective speed monitor's
# proofs, over the synthetic source and planted
# timestamps: every figure the summary states is
# computed here by hand from the planted reports before
# it is asserted.
#
# Time is planted in nanoseconds (t values below are
# milliseconds scaled by MS). The default test monitor
# slices at 100 ms: a report at exactly a boundary
# closes the elapsed slice BEFORE the report's tokens
# are credited (the monitor's stated crediting rule),
# so a token reported at t=100 ms lands in the second
# slice, not the first.

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from generate.generate import ForwardModel, generate
from speedmon import (
    DeviceSource,
    SpeedMonitor,
    SpeedSlice,
    SyntheticSource,
    generate_monitored,
    percentile_nearest_rank,
    summarize,
    summary_line,
)
from speedmon.sysfs import (
    parse_busy_percent,
    parse_freq_mhz,
    parse_power_mw,
    parse_sclk_mhz,
)
from telemetry import Attr, Telemetry, attr_string, payload_json

comptime MS = Int64(1_000_000)


def _abs(x: Float64) -> Float64:
    return x if x >= 0 else -x


def _close(actual: Float64, expected: Float64) -> Bool:
    return _abs(actual - expected) < 0.01


def test_slice_math_from_planted_reports() raises:
    # Slice 1 [0,100): 50 tokens. Slice 2 [100,200): 50.
    # Slice 3 [200,300): 25, closed by finish at 300.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(50, 50 * MS)
    mon.record_tokens(50, 150 * MS)
    mon.record_tokens(25, 260 * MS)
    mon.finish(300 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 3)
    assert_equal(s.slices_retained, 3)
    assert_equal(s.tokens_total, 125)
    # Mean over the run totals: 125 tokens / 300 ms.
    assert_true(_close(s.mean_tok_s, 125.0 / 0.3))
    # Rates are 500, 500, 250: min 250, p50 rank
    # ceil(0.5*3)=2 -> 500, p95 rank ceil(0.95*3)=3 -> 500.
    assert_true(_close(s.min_tok_s, 250.0))
    assert_true(_close(s.p50_tok_s, 500.0))
    assert_true(_close(s.p95_tok_s, 500.0))
    var slices = mon.retained_slices()
    assert_equal(slices[0].tokens, 50)
    assert_equal(slices[1].tokens, 50)
    assert_equal(slices[2].tokens, 25)
    assert_equal(slices[2].width_ns, 100 * MS)


def test_tail_slice_keeps_its_partial_width() raises:
    # finish at 250 ms closes slice 3 at width 50 ms:
    # its 25 tokens rate at 500, not at the 250 a full
    # width would state.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(50, 50 * MS)
    mon.record_tokens(50, 150 * MS)
    mon.record_tokens(25, 220 * MS)
    mon.finish(250 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 3)
    assert_true(_close(s.min_tok_s, 500.0))
    assert_true(_close(s.mean_tok_s, 125.0 / 0.25))


def test_idle_gap_closes_zero_token_slices() raises:
    # A 340 ms gap between reports: the elapsed empty
    # slices close as zero-token slices so the mean sees
    # the idle time instead of averaging it away.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(10, 10 * MS)
    mon.record_tokens(5, 350 * MS)
    mon.finish(400 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 4)
    assert_equal(s.tokens_total, 15)
    assert_true(_close(s.min_tok_s, 0.0))
    assert_true(_close(s.mean_tok_s, 15.0 / 0.4))
    var slices = mon.retained_slices()
    assert_equal(slices[1].tokens, 0)
    assert_equal(slices[2].tokens, 0)
    assert_equal(slices[3].tokens, 5)


def test_ring_bound_overwrites_oldest_totals_stay_exact() raises:
    # Ring of 3, five windows of 10/20/30/40/50 tokens:
    # the ring retains the last three, the totals keep
    # all five.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 3, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(10, 10 * MS)
    mon.record_tokens(20, 110 * MS)
    mon.record_tokens(30, 210 * MS)
    mon.record_tokens(40, 310 * MS)
    mon.record_tokens(50, 410 * MS)
    mon.finish(500 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 5)
    assert_equal(s.slices_retained, 3)
    assert_equal(s.tokens_total, 150)
    assert_true(_close(s.mean_tok_s, 150.0 / 0.5))
    var slices = mon.retained_slices()
    assert_equal(slices[0].tokens, 30)
    assert_equal(slices[1].tokens, 40)
    assert_equal(slices[2].tokens, 50)
    # Percentiles ride on the retained rates 300/400/500.
    assert_true(_close(s.min_tok_s, 300.0))
    assert_true(_close(s.p95_tok_s, 500.0))


def test_percentile_math_on_planted_slices() raises:
    # Ten 1-second slices at rates 10..100 tok/s.
    var slices = List[SpeedSlice]()
    var tokens = 0
    for i in range(10):
        var rate = (i + 1) * 10
        slices.append(
            SpeedSlice(
                start_ns=Int64(i) * Int64(1_000_000_000),
                width_ns=Int64(1_000_000_000),
                tokens=rate,
            )
        )
        tokens += rate
    var s = summarize(slices, 10, tokens, Int64(10_000_000_000))
    assert_true(_close(s.min_tok_s, 10.0))
    # p50: rank ceil(0.5*10)=5 -> 50. p95: rank
    # ceil(0.95*10)=10 -> 100. Mean: 550 / 10 s = 55.
    assert_true(_close(s.p50_tok_s, 50.0))
    assert_true(_close(s.p95_tok_s, 100.0))
    assert_true(_close(s.mean_tok_s, 55.0))
    var sorted = List[Float64]()
    for i in range(10):
        sorted.append(Float64((i + 1) * 10))
    assert_true(_close(percentile_nearest_rank(sorted, 50), 50.0))
    assert_true(_close(percentile_nearest_rank(sorted, 95), 100.0))
    assert_true(_close(percentile_nearest_rank(sorted, 1), 10.0))


def test_absent_readings_never_become_numbers() raises:
    # A source with no readings at all: two windows
    # close, every device figure stays absent in the
    # struct, in the line, and on the span.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(10, 10 * MS)
    mon.record_tokens(10, 150 * MS)
    mon.finish(200 * MS)
    var s = mon.summary()
    assert_equal(s.clock_present, 0)
    assert_equal(s.power_present, 0)
    assert_equal(s.busy_present, 0)
    var line = summary_line(s)
    assert_true(line.find("clock_mhz=absent") != -1)
    assert_true(line.find("power_mw=absent") != -1)
    assert_true(line.find("busy_pct=absent") != -1)
    var tel = Telemetry("http://127.0.0.1:1", "mojo-engine", "1.7.0", "")
    mon.emit_summary(tel)
    assert_equal(len(tel.batch), 1)
    var resource = List[Attr]()
    resource.append(attr_string("service.name", "mojo-engine"))
    var text = payload_json(tel.batch, resource, "1.7.0")
    assert_true(text.find("speedmon.summary") != -1)
    assert_true(text.find("speedmon.tokens") != -1)
    assert_true(text.find("speedmon.clock_mhz_min") == -1)
    assert_true(text.find("speedmon.power_mw_min") == -1)
    assert_true(text.find("speedmon.busy_pct_mean") == -1)


def test_present_readings_ranges_and_span() raises:
    var src = SyntheticSource(
        clock_mhz=Optional[Int](2500),
        power_mw=Optional[Int](180_000),
        busy_pct=Optional[Int](97),
    )
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, src^)
    mon.begin(Int64(0))
    mon.record_tokens(10, 10 * MS)
    mon.record_tokens(10, 150 * MS)
    mon.finish(200 * MS)
    var s = mon.summary()
    assert_equal(s.clock_present, 2)
    assert_equal(s.clock_mhz_min, 2500)
    assert_equal(s.clock_mhz_max, 2500)
    assert_equal(s.power_present, 2)
    assert_equal(s.power_mw_min, 180_000)
    assert_equal(s.power_mw_max, 180_000)
    assert_equal(s.busy_present, 2)
    assert_true(_close(s.busy_pct_mean, 97.0))
    var line = summary_line(s)
    assert_true(line.find("clock_mhz=2500..2500") != -1)
    assert_true(line.find("power_mw=180000..180000") != -1)
    var tel = Telemetry("http://127.0.0.1:1", "mojo-engine", "1.7.0", "")
    mon.emit_summary(tel)
    var resource = List[Attr]()
    resource.append(attr_string("service.name", "mojo-engine"))
    var text = payload_json(tel.batch, resource, "1.7.0")
    assert_true(text.find("speedmon.clock_mhz_min") != -1)
    assert_true(text.find("speedmon.power_mw_max") != -1)
    assert_true(text.find("speedmon.busy_pct_mean") != -1)


def test_source_sampled_once_per_closed_slice() raises:
    # Three readings per close (clock, power, busy) and
    # no sampling while idle or after finish.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    assert_equal(mon.source.reads, 0)
    mon.record_tokens(10, 10 * MS)
    assert_equal(mon.source.reads, 0)
    mon.record_tokens(10, 150 * MS)
    assert_equal(mon.source.reads, 3)
    mon.finish(200 * MS)
    assert_equal(mon.source.reads, 6)


def test_disabled_monitor_records_nothing() raises:
    # The switch-off path at the monitor's own seam: a
    # constructed-but-disabled monitor takes the calls
    # and keeps nothing, and never samples the source.
    # (On the wired paths the runners do not construct
    # it at all; this proves the second line of defense.)
    var mon = SpeedMonitor[SyntheticSource](False, 100, 8, SyntheticSource())
    mon.begin(Int64(0))
    mon.record_tokens(10, 10 * MS)
    mon.record_tokens(10, 150 * MS)
    mon.finish(200 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 0)
    assert_equal(s.tokens_total, 0)
    assert_equal(mon.source.reads, 0)


def test_record_before_begin_is_a_no_op() raises:
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.record_tokens(10, 10 * MS)
    mon.finish(200 * MS)
    var s = mon.summary()
    assert_equal(s.windows_total, 0)
    assert_equal(s.tokens_total, 0)


def test_sysfs_parsers_on_planted_text() raises:
    var busy = parse_busy_percent("42\n")
    assert_true(busy and busy.value() == 42)
    assert_true(not parse_busy_percent("n/a\n"))
    assert_true(not parse_busy_percent(""))
    # power1_average is microwatts: 180 W reads 180,000,000.
    var power = parse_power_mw("180000000\n")
    assert_true(power and power.value() == 180_000)
    # freq1_input is Hz: 2,520 MHz reads 2,520,000,000.
    var freq = parse_freq_mhz("2520000000\n")
    assert_true(freq and freq.value() == 2520)
    # pp_dpm_sclk: the starred line is the active level.
    var table = String("0: 500Mhz \n1: 1200Mhz \n2: 2520Mhz *\n")
    var sclk = parse_sclk_mhz(table)
    assert_true(sclk and sclk.value() == 2520)
    assert_true(not parse_sclk_mhz("0: 500Mhz \n1: 1200Mhz \n"))
    assert_true(not parse_sclk_mhz("garbage"))


def test_device_source_reads_are_optional_on_this_host() raises:
    # Construction and reads must never raise, on a host
    # with the card or (this VM) without one. A present
    # reading must be in its physical range; an absent
    # one is a legal result, asserted as such nowhere
    # because which host runs the suite is not fixed.
    var src = DeviceSource()
    var clock = src.read_clock_mhz()
    if clock:
        assert_true(clock.value() > 0)
    var power = src.read_power_mw()
    if power:
        assert_true(power.value() >= 0)
    var busy = src.read_busy_pct()
    if busy:
        assert_true(busy.value() >= 0 and busy.value() <= 100)


struct MockModel(Copyable, ForwardModel, Movable):
    """The wiring test's model: hidden row [token,
    position] of width 2; logits width 4 with the winner
    (token + 1) % 4. From prompt [0] the plain loop
    generates [1, 2] and then picks EOS (3)."""

    def __init__(out self):
        pass

    def step(mut self, token_id: Int, position: Int) raises -> List[Float32]:
        var hidden = List[Float32]()
        hidden.append(Float32(token_id))
        hidden.append(Float32(position))
        return hidden^

    def logits(mut self, hidden: List[Float32]) raises -> List[Float32]:
        var winner = (Int(hidden[0]) + 1) % 4
        var row = List[Float32]()
        for v in range(4):
            row.append(Float32(10.0) if v == winner else Float32(-10.0))
        return row^


def test_monitored_twin_matches_plain_loop() raises:
    # The monitored twin must produce the standing
    # loop's exact stream, and the monitor must hold
    # every committed token.
    var plain_model = MockModel()
    var plain = generate(plain_model, [0], 16, 3)
    assert_equal(len(plain), 2)
    assert_equal(plain[0], 1)
    assert_equal(plain[1], 2)
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    var wired_model = MockModel()
    var wired = generate_monitored(wired_model, [0], 16, 3, mon)
    assert_equal(len(wired), len(plain))
    for i in range(len(plain)):
        assert_equal(wired[i], plain[i])
    var s = mon.summary()
    assert_equal(s.tokens_total, 2)
    assert_true(s.windows_total >= 1)


def test_new_refuses_bad_slice_and_ring() raises:
    # Cycle-3 critic fix G066 (S1-37): the validating
    # factory refuses non-positive slice / ring values
    # by name, before any monitor state exists.
    var refused = 0
    try:
        _ = SpeedMonitor[SyntheticSource].new(
            True, 0, 8, SyntheticSource()
        )
    except e:
        if String(e).find("speedmon_bad_slice") != -1:
            refused += 1
    try:
        _ = SpeedMonitor[SyntheticSource].new(
            True, -1, 8, SyntheticSource()
        )
    except e:
        if String(e).find("speedmon_bad_slice") != -1:
            refused += 1
    try:
        _ = SpeedMonitor[SyntheticSource].new(
            True, 100, 0, SyntheticSource()
        )
    except e:
        if String(e).find("speedmon_bad_ring") != -1:
            refused += 1
    try:
        _ = SpeedMonitor[SyntheticSource].new(
            True, 100, -1, SyntheticSource()
        )
    except e:
        if String(e).find("speedmon_bad_ring") != -1:
            refused += 1
    assert_equal(refused, 4)


def test_new_builds_minimal_monitor() raises:
    # The smallest legal values build, record, and
    # finish correctly (S1-37's proof).
    var mon = SpeedMonitor[SyntheticSource].new(
        True, 1, 1, SyntheticSource()
    )
    mon.begin(Int64(0))
    mon.record_step(MS // 2)
    mon.finish(MS)
    var s = mon.summary()
    assert_equal(s.tokens_total, 1)
    assert_equal(s.windows_total, 1)
    assert_false(mon.open)


def test_finish_same_tick_folds_tail_tokens() raises:
    # Cycle-3 critic fix G066 (S2E-F9): begin, record,
    # and finish all in the same tick: the tail token
    # folds into the run totals, windows_total is
    # unchanged by the tail, and no retained slice is
    # a zero-width slice carrying tokens.
    var mon = SpeedMonitor[SyntheticSource](True, 100, 8, SyntheticSource())
    mon.begin(Int64(500))
    mon.record_step(Int64(500))
    mon.finish(Int64(500))
    var s = mon.summary()
    assert_equal(s.windows_total, 0)
    assert_equal(s.tokens_total, 1)
    for sl in mon.retained_slices():
        assert_false(sl.width_ns == 0 and sl.tokens > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
