# gpu_dflash_cache.mojo - Wave GPU-SPEC: the DFlash
# draft's KV cache ON DEVICE.
#
# The device twin of DflashCache (spec/dflash_model.mojo):
# conditioning K/V rows stored position-major - one
# position's block is [block_count][k_width] keys and
# [block_count][v_width] values, the CPU cache's own block
# layout - in two device buffers sized by a capacity the
# SESSION chose against the runtime's memory budget (the
# CPU cache always spans the full context; on device the
# capacity is a budget decision, so it is a build
# parameter here, and dflash_device_cache_bytes is the
# pure byte accounting the session gates on BEFORE
# anything is allocated).
#
# Positions are dense and append-only in session use
# (inject writes strictly increasing positions; the count
# of stored positions is the cache length, the CPU cache's
# len()). insert_block scatters one position's blocks with
# the batch path's kv_batch_scatter_kernel; reads happen
# only inside the block attention kernels, which take the
# raw buffers plus the layout strides from
# dflash_cache_layout().
#
# Refusals: spec_dflash_bad_shape (non-positive capacity),
# spec_dflash_sequence_too_long (capacity past the file's
# context, or an insert past capacity), raised by name.
# Diag: spec.gpu_dflash.cache events.

from max.gpu.host import DeviceBuffer

from diag import log_debug
from gpu.context import GpuRuntime, create_zero_f32
from model.gpu_layer_batch import kv_batch_scatter_kernel
from spec.dflash_config import DflashConfig
from spec.gpu_dflash_kernels import (
    DFLASH_LAYOUT_K_A_OFF,
    DFLASH_LAYOUT_K_A_STRIDE,
    DFLASH_LAYOUT_K_B_STRIDE,
    DFLASH_LAYOUT_LEN,
    DFLASH_LAYOUT_V_A_OFF,
    DFLASH_LAYOUT_V_A_STRIDE,
    DFLASH_LAYOUT_V_B_STRIDE,
)

comptime _SCATTER_THREADS = 256


def dflash_device_cache_bytes(cfg: DflashConfig, capacity_positions: Int) -> Int:
    """The device's byte cost of the draft cache at a
    capacity: layers * capacity * (k_width + v_width)
    floats. Pure; the session refuses by name when this
    total (plus the target's own reservation) exceeds the
    runtime budget, before any allocation happens."""
    if capacity_positions <= 0:
        return 0
    return (
        cfg.block_count
        * capacity_positions
        * (cfg.k_width() + cfg.v_width())
        * 4
    )


def dflash_cache_layout(cfg: DflashConfig, layer: Int) -> List[Int]:
    """The 6-int attention layout for one layer (see
    gpu_dflash_kernels): source A is this cache (position
    stride = one position's whole block, this layer at its
    offset inside the block); source B is a forward
    block's own K/V buffers (row stride = the row width,
    offset 0)."""
    var layout = List[Int](capacity=DFLASH_LAYOUT_LEN)
    layout.resize(DFLASH_LAYOUT_LEN, 0)
    layout[DFLASH_LAYOUT_K_A_STRIDE] = cfg.block_count * cfg.k_width()
    layout[DFLASH_LAYOUT_K_A_OFF] = layer * cfg.k_width()
    layout[DFLASH_LAYOUT_K_B_STRIDE] = cfg.k_width()
    layout[DFLASH_LAYOUT_V_A_STRIDE] = cfg.block_count * cfg.v_width()
    layout[DFLASH_LAYOUT_V_A_OFF] = layer * cfg.v_width()
    layout[DFLASH_LAYOUT_V_B_STRIDE] = cfg.v_width()
    return layout^


struct DeviceDflashCache(Movable):
    var cfg: DflashConfig
    var capacity: Int
    var keys: DeviceBuffer[DType.float32]
    var values: DeviceBuffer[DType.float32]
    var appended: Int

    def __init__(
        out self,
        var cfg: DflashConfig,
        var keys: DeviceBuffer[DType.float32],
        var values: DeviceBuffer[DType.float32],
        capacity: Int,
    ):
        self.cfg = cfg^
        self.keys = keys^
        self.values = values^
        self.capacity = capacity
        self.appended = 0

    @staticmethod
    def build(
        mut rt: GpuRuntime, cfg: DflashConfig, capacity_positions: Int
    ) raises -> DeviceDflashCache:
        """Allocate the two position-major buffers at the
        session-chosen capacity. Capacity must be positive
        and within the draft file's context length (the
        CPU cache's own bound)."""
        if capacity_positions <= 0:
            raise Error(
                "spec_dflash_bad_shape: device draft cache capacity"
                " must be positive, got "
                + String(capacity_positions)
            )
        if capacity_positions > cfg.context_length:
            raise Error(
                "spec_dflash_sequence_too_long: device draft cache"
                " capacity "
                + String(capacity_positions)
                + " exceeds the draft context_length "
                + String(cfg.context_length)
            )
        var k_floats = cfg.block_count * capacity_positions * cfg.k_width()
        var v_floats = cfg.block_count * capacity_positions * cfg.v_width()
        var keys = create_zero_f32(rt, k_floats)
        var values = create_zero_f32(rt, v_floats)
        _ = log_debug(
            "spec.gpu_dflash.cache",
            "built capacity="
            + String(capacity_positions)
            + " bytes="
            + String(dflash_device_cache_bytes(cfg, capacity_positions)),
        )
        return DeviceDflashCache(cfg.copy(), keys^, values^, capacity_positions)

    def len(self) -> Int:
        """Stored positions (the CPU cache's len())."""
        return self.appended

    def reset(mut self):
        """Drop every stored position (contents are dead;
        the next insert overwrites from position 0)."""
        self.appended = 0

    def insert_block_device(
        mut self,
        mut rt: GpuRuntime,
        position: Int,
        k_block: DeviceBuffer[DType.float32],
        v_block: DeviceBuffer[DType.float32],
    ) raises:
        """Scatter one position's K/V blocks (the CPU
        insert_block's payload: [block_count][k_width] and
        [block_count][v_width]) into the position's slot.
        Positions arrive dense and increasing in session
        use; the stored count advances to position + 1.
        A position past the stored count refuses
        spec_dflash_cache_gap (cycle-1 fix T23, the CPU
        cache's rule): the scatter would otherwise land
        in a slot no insert ever claimed and the count
        would advance over a zero-filled gap."""
        if position < 0 or position >= self.capacity:
            raise Error(
                "spec_dflash_sequence_too_long: insert at position "
                + String(position)
                + " with device cache capacity "
                + String(self.capacity)
            )
        if position > self.appended:
            raise Error(
                "spec_dflash_cache_gap: insert at position "
                + String(position)
                + " with device cache length "
                + String(self.appended)
                + "; positions arrive contiguously or overwrite"
                + " a held position"
            )
        var k_row = self.cfg.block_count * self.cfg.k_width()
        var v_row = self.cfg.block_count * self.cfg.v_width()
        rt.ctx.enqueue_function[kv_batch_scatter_kernel](
            self.keys,
            k_block,
            Int32(k_row),
            Int32(position * k_row),
            Int32(0),
            grid_dim=1,
            block_dim=_SCATTER_THREADS,
        )
        rt.ctx.enqueue_function[kv_batch_scatter_kernel](
            self.values,
            v_block,
            Int32(v_row),
            Int32(position * v_row),
            Int32(0),
            grid_dim=1,
            block_dim=_SCATTER_THREADS,
        )
        if position + 1 > self.appended:
            self.appended = position + 1
        _ = log_debug(
            "spec.gpu_dflash.cache",
            "insert pos=" + String(position) + " len=" + String(self.appended),
        )
