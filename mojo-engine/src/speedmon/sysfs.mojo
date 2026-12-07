# speedmon/sysfs.mojo - the device source: the server's
# amdgpu sysfs counters, read the way the repo's bench
# runners already read them (bench/gpu-trace.sh,
# bench/prefill-profile-run.sh, bench/paths-bf16's
# window driver):
#
# - the card is the amdgpu device under
#   /sys/class/drm/card<N>/device whose mem_info_vram_total
#   exceeds 20 GB (the big-card rule every bench runner
#   uses, so the monitor prices the same card the bench
#   record prices);
# - busy percent is that device's gpu_busy_percent;
# - power is power1_average (microwatts) in the hwmon
#   directory under that same device whose name reads
#   "amdgpu" (cycle-3 fix G155: never another device's
#   hwmon, however the global hwmon order falls);
# - clock is that hwmon's freq1_input (Hz) where the
#   kernel offers it, else the active level of the
#   device's pp_dpm_sclk table (the line marked *).
#
# DISCOVERY. Mojo 1.2 has no directory listing, so
# discovery probes a bounded index range (card0..15,
# hwmon0..15) at construction. A card or hwmon beyond
# the range reads as absent, and the monitor's diag
# line at construction names what was found, so the
# bound is visible rather than silent.
#
# Every read is failure-soft: a missing file, a short
# read, or unparsable text yields an absent reading,
# never an error and never a fabricated number. The
# parsers are pure over the file text, so the tests
# prove them on planted strings; only the thin
# read_sysfs_text touches the filesystem.

from diag import log_debug
from speedmon.source import MetricsSource

comptime _SYSFS_PROBE_MAX = 16
comptime _BIG_CARD_VRAM_BYTES = 20_000_000_000


def read_sysfs_text(path: String) -> Optional[String]:
    """The whole text of a sysfs file, or absent when it
    cannot be read. sysfs attribute files are one short
    line; read() takes what the kernel offers."""
    try:
        with open(path, "r") as f:
            return Optional[String](f.read())
    except:
        return Optional[String](None)


def _parse_int_text(text: String) -> Optional[Int]:
    """A whole file that is one integer (the sysfs
    counter shape), or absent when it is not."""
    var trimmed = String(text.strip())
    if trimmed == "":
        return Optional[Int](None)
    try:
        return Optional[Int](Int(trimmed))
    except:
        return Optional[Int](None)


def parse_busy_percent(text: String) -> Optional[Int]:
    """gpu_busy_percent: one integer percent."""
    return _parse_int_text(text)


def parse_vram_total_bytes(text: String) -> Optional[Int]:
    """mem_info_vram_total: one integer byte count."""
    return _parse_int_text(text)


def parse_power_mw(text: String) -> Optional[Int]:
    """power1_average: microwatts in, milliwatts out.
    The conversion truncates toward zero, the honest
    direction for a reading that cannot be more precise
    than the counter it came from."""
    var uw = _parse_int_text(text)
    if not uw:
        return Optional[Int](None)
    return Optional[Int](uw.value() // 1000)


def parse_freq_mhz(text: String) -> Optional[Int]:
    """freq1_input: Hz in, MHz out (truncated, as with
    power)."""
    var hz = _parse_int_text(text)
    if not hz:
        return Optional[Int](None)
    return Optional[Int](hz.value() // 1_000_000)


def parse_sclk_mhz(text: String) -> Optional[Int]:
    """pp_dpm_sclk: the table of levels, one per line in
    the shape "0: 500Mhz", with the ACTIVE level marked
    by a trailing "*". Returns the active level's MHz,
    or absent when no line is marked (a table with no
    active level is not a reading)."""
    var lines = text.split("\n")
    for i in range(len(lines)):
        var line = String(lines[i].strip())
        if not line.endswith("*"):
            continue
        var mhz_at = line.find("Mhz")
        if mhz_at < 0:
            continue
        var head = String(line[byte=0:mhz_at])
        var colon = head.find(":")
        var digits: String
        if colon >= 0:
            digits = String(head[byte = colon + 1 : head.byte_length()])
        else:
            digits = head.copy()
        return _parse_int_text(digits)
    return Optional[Int](None)


struct DeviceSource(Copyable, MetricsSource, Movable):
    """The sysfs metrics source. Construction discovers
    the big card's device directory and the amdgpu
    hwmon directory once and keeps the resolved paths;
    each read re-reads its file, so a slice close sees
    the counters as they stand at that moment. Any path
    discovery did not resolve stays empty and its
    readings are absent.
    """

    var busy_path: String
    var power_path: String
    var freq_path: String
    var sclk_path: String

    def __init__(out self):
        self.busy_path = String("")
        self.power_path = String("")
        self.freq_path = String("")
        self.sclk_path = String("")
        var dev = String("")
        for card in range(_SYSFS_PROBE_MAX):
            var cand = "/sys/class/drm/card" + String(card) + "/device"
            var total_text = read_sysfs_text(cand + "/mem_info_vram_total")
            if not total_text:
                continue
            var total = parse_vram_total_bytes(total_text.value())
            if not total or total.value() <= _BIG_CARD_VRAM_BYTES:
                continue
            dev = cand
            self.busy_path = dev + "/gpu_busy_percent"
            self.sclk_path = dev + "/pp_dpm_sclk"
            break
        # Cycle-3 fix G155 (S1-40): the hwmon is resolved
        # under the CHOSEN device only. The first amdgpu
        # hwmon in the global /sys/class/hwmon order can
        # belong to a different card (or an APU), and
        # pairing its power/clock with this card's busy
        # percent manufactures plausible wrong numbers.
        if dev != "":
            for hw in range(_SYSFS_PROBE_MAX):
                var dir = dev + "/hwmon/hwmon" + String(hw)
                var name_text = read_sysfs_text(dir + "/name")
                if not name_text:
                    continue
                if String(name_text.value().strip()) != "amdgpu":
                    continue
                self.power_path = dir + "/power1_average"
                self.freq_path = dir + "/freq1_input"
                break
        _ = log_debug(
            "speedmon",
            "device source busy="
            + (self.busy_path if self.busy_path != "" else "absent")
            + " power="
            + (self.power_path if self.power_path != "" else "absent")
            + (
                " (no hwmon under the chosen device; power/clock absent)"
                if dev != "" and self.power_path == ""
                else ""
            )
            + " sclk="
            + (self.sclk_path if self.sclk_path != "" else "absent"),
        )

    def read_clock_mhz(mut self) -> Optional[Int]:
        """freq1_input where the kernel offers it, else
        the pp_dpm_sclk active level, else absent."""
        if self.freq_path != "":
            var text = read_sysfs_text(self.freq_path)
            if text:
                var mhz = parse_freq_mhz(text.value())
                if mhz:
                    return mhz
        if self.sclk_path != "":
            var text = read_sysfs_text(self.sclk_path)
            if text:
                return parse_sclk_mhz(text.value())
        return Optional[Int](None)

    def read_power_mw(mut self) -> Optional[Int]:
        if self.power_path == "":
            return Optional[Int](None)
        var text = read_sysfs_text(self.power_path)
        if not text:
            return Optional[Int](None)
        return parse_power_mw(text.value())

    def read_busy_pct(mut self) -> Optional[Int]:
        if self.busy_path == "":
            return Optional[Int](None)
        var text = read_sysfs_text(self.busy_path)
        if not text:
            return Optional[Int](None)
        return parse_busy_percent(text.value())
