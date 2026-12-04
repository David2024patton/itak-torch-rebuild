# speedmon/source.mojo - the metrics source seam: where
# a slice's device readings come from.
#
# The monitor asks the source three questions at each
# slice close (clock, power, busy) and records what it
# gets; an empty Optional is an honest absent, and the
# summary never turns an absent into a number. Two
# implementations: SyntheticSource (planted values, the
# host tests' device) and DeviceSource (sysfs.mojo, the
# server's amdgpu counters). The trait is the seam a
# future source (a vendor library, a different card
# family) plugs into without touching the monitor.


trait MetricsSource(Deinitable, Movable):
    """The three readings a slice close samples. Each
    returns an empty Optional when the reading does not
    exist on this host or at this moment."""

    def read_clock_mhz(mut self) -> Optional[Int]:
        """GPU shader clock, MHz."""
        ...

    def read_power_mw(mut self) -> Optional[Int]:
        """Board power draw, milliwatts."""
        ...

    def read_busy_pct(mut self) -> Optional[Int]:
        """GPU busy percent, 0..100."""
        ...


struct SyntheticSource(Copyable, MetricsSource, Movable):
    """A source with planted values: the host tests set
    exactly what each reading returns, including absent,
    and reads counts how many times the monitor sampled,
    so a test can prove the sampling happens once per
    closed slice and never while the monitor is off or
    idle. The values are fixed at construction; a test
    that needs a changing device builds one source per
    phase or mutates the fields between closes.
    """

    var clock_mhz: Optional[Int]
    var power_mw: Optional[Int]
    var busy_pct: Optional[Int]
    var reads: Int

    def __init__(
        out self,
        clock_mhz: Optional[Int] = Optional[Int](None),
        power_mw: Optional[Int] = Optional[Int](None),
        busy_pct: Optional[Int] = Optional[Int](None),
    ):
        self.clock_mhz = clock_mhz
        self.power_mw = power_mw
        self.busy_pct = busy_pct
        self.reads = 0

    def read_clock_mhz(mut self) -> Optional[Int]:
        self.reads += 1
        return self.clock_mhz

    def read_power_mw(mut self) -> Optional[Int]:
        self.reads += 1
        return self.power_mw

    def read_busy_pct(mut self) -> Optional[Int]:
        self.reads += 1
        return self.busy_pct
