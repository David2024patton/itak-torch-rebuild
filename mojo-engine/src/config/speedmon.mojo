# config/speedmon.mojo - the speedmon module's knobs:
# the effective speed monitor (src/speedmon/).
#
# Owns: SpeedmonKnobs, its defaults, its parse_* defs,
# and load_speedmon. Three knobs: the switch itself and
# the two sampling limits (slice width, ring bound).
# Every limit is config with a default here, never a
# constant compiled into the monitor's logic.
#
# CLASS (settings registry): behavior, all three. The
# monitor is constructed fresh per generation run from
# the loaded config and holds no state across runs, so
# no live state is sized by these values: a live change
# takes effect at the next run's construction, the same
# reasoning as the attention geometry knobs. The switch
# earns a default only with card proof filed in this
# repo (the F1-B rule); today it is off.

from config.core import EnvView, _parse_positive, parse_flag

comptime DEFAULT_SPEED_MONITOR = False
comptime DEFAULT_SPEEDMON_SLICE_MS = 100
comptime DEFAULT_SPEEDMON_RING_SLICES = 1024


struct SpeedmonKnobs(Copyable, Movable):
    """The speedmon module's values."""

    var enabled: Bool
    var slice_ms: Int
    var ring_slices: Int

    def __init__(
        out self,
        enabled: Bool = DEFAULT_SPEED_MONITOR,
        slice_ms: Int = DEFAULT_SPEEDMON_SLICE_MS,
        ring_slices: Int = DEFAULT_SPEEDMON_RING_SLICES,
    ):
        self.enabled = enabled
        self.slice_ms = slice_ms
        self.ring_slices = ring_slices


def parse_speed_monitor(raw: String) raises -> Bool:
    """MOJO_ENGINE_SPEED_MONITOR: sample achieved
    performance in fine time slices during generation
    runs (src/speedmon/). Off by default; the strict
    "0"/"1" spellings only, like every experiment flag.
    """
    return parse_flag(raw, "MOJO_ENGINE_SPEED_MONITOR")


def parse_speedmon_slice_ms(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEEDMON_SLICE_MS: the width of one
    sampling slice in milliseconds. A slice is the unit
    the monitor's rates are computed over: narrower
    slices see finer behavior at more sampling cost."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEEDMON_SLICE_MS")


def parse_speedmon_ring_slices(raw: String) raises -> Int:
    """MOJO_ENGINE_SPEEDMON_RING_SLICES: how many closed
    slices the monitor's ring retains. Older slices are
    overwritten once the ring wraps; the run totals the
    summary's mean rides on are kept separately and stay
    exact over the whole run."""
    return _parse_positive(raw, "MOJO_ENGINE_SPEEDMON_RING_SLICES")


def load_speedmon(view: EnvView) raises -> SpeedmonKnobs:
    """The speedmon module's values: the recorded
    defaults, each overridden by its env value when the
    view has one."""
    var knobs = SpeedmonKnobs()
    var raw_enabled = view.get("MOJO_ENGINE_SPEED_MONITOR")
    if raw_enabled:
        knobs.enabled = parse_speed_monitor(raw_enabled.value())
    var raw_slice_ms = view.get("MOJO_ENGINE_SPEEDMON_SLICE_MS")
    if raw_slice_ms:
        knobs.slice_ms = parse_speedmon_slice_ms(raw_slice_ms.value())
    var raw_ring = view.get("MOJO_ENGINE_SPEEDMON_RING_SLICES")
    if raw_ring:
        knobs.ring_slices = parse_speedmon_ring_slices(raw_ring.value())
    return knobs^
