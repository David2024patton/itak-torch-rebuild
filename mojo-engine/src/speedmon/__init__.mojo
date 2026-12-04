# speedmon package - the effective speed monitor:
# achieved performance (tokens per second, GPU clock,
# power, busy) sampled in fine time slices during
# generation runs, so reported settings can be checked
# against real behavior.
#
# slice.mojo owns the slice type and the summary math;
# source.mojo the metrics-source seam and the synthetic
# source; sysfs.mojo the device source over the server's
# amdgpu sysfs counters; monitor.mojo the monitor
# itself (ring, totals, diag and telemetry emission);
# wiring.mojo / wiring_device.mojo the monitored
# generation loops the runners choose when the switch
# (MOJO_ENGINE_SPEED_MONITOR, config/speedmon.mojo) is
# on. This __init__ is the thin public seam.

from speedmon.monitor import SpeedMonitor, emit_summary_span
from speedmon.slice import (
    SpeedSlice,
    SpeedSummary,
    percentile_nearest_rank,
    summarize,
    summary_line,
)
from speedmon.source import MetricsSource, SyntheticSource
from speedmon.sysfs import DeviceSource
from speedmon.wiring import generate_monitored, generate_sampled_monitored
from speedmon.wiring_device import (
    generate_device_monitored,
    generate_device_sampled_monitored,
)
