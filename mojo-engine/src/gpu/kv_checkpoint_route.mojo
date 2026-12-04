# kv_checkpoint_route.mojo - Pathways Stage 1, card
# telemetry is emitted by implementations (the stores
# and sessions that route through here), not by this
# declaration module (cycle-2 fix G078).
# stage (item 11): the speculative session's checkpoint
# handle across cache routes. Extended by Stage 2
# (2026-12-02) with the FP16 route's slot, and by
# Stage 3 (2026-12-02) with the FP8 route's slot.
#
# The route stores snapshot into DIFFERENT checkpoint
# types (DeviceKvCheckpoint holds f32 rows,
# DeviceKvCheckpointBf16 holds BF16 rows,
# DeviceKvCheckpointF16 holds FP16 rows,
# DeviceKvCheckpointFp8 holds E4M3 codes plus their
# per-head scales), and the speculative session
# (spec/gpu_session.mojo) holds one checkpoint across a
# verify round without caring which route produced it.
# This struct is that route-blind handle: exactly one
# slot is filled, the is_* flags say which, and the
# model's session wrappers (the model.gpu_model
# package, cycle-2 fix G063) are the only producers
# and consumers.
#
# The checkpoint types themselves stay in their store
# modules: their plans are the shared
# device_kv_checkpoint_plan, their refusal family is the
# shared gpu_kv_checkpoint_* set, and their snapshot
# bytes price through the paths definition at their own
# dtype (the fp8 price adds its scales at F32).

from gpu.device_kv import DeviceKvCheckpoint
from gpu.device_kv_bf16 import DeviceKvCheckpointBf16
from gpu.device_kv_f16 import DeviceKvCheckpointF16
from gpu.device_kv_fp8 import DeviceKvCheckpointFp8


struct DeviceKvCheckpointRoute(Movable):
    """One live session checkpoint on any cache route:
    exactly one of f32_cp / bf16_cp / f16_cp / fp8_cp is
    set, matching the is_* flags (all False is the f32
    route)."""

    var is_bf16: Bool
    var is_f16: Bool
    var is_fp8: Bool
    var f32_cp: Optional[DeviceKvCheckpoint]
    var bf16_cp: Optional[DeviceKvCheckpointBf16]
    var f16_cp: Optional[DeviceKvCheckpointF16]
    var fp8_cp: Optional[DeviceKvCheckpointFp8]

    def __init__(
        out self,
        var f32_cp: Optional[DeviceKvCheckpoint],
        var bf16_cp: Optional[DeviceKvCheckpointBf16],
        var f16_cp: Optional[DeviceKvCheckpointF16],
        var fp8_cp: Optional[DeviceKvCheckpointFp8],
        is_bf16: Bool,
        is_f16: Bool,
        is_fp8: Bool,
    ) raises:
        # Cycle-2 fix G053: validate BEFORE assignment. The
        # invariant the header states (exactly one slot is
        # filled, the is_* flags say which) is enforced here:
        # either no flag is True and only the f32 slot is set
        # (the f32 route), or exactly one flag is True and
        # exactly its matching slot is set with the other
        # three empty. Anything else refuses by name instead
        # of dispatching a restore down the wrong route.
        var flags_true = 0
        if is_bf16:
            flags_true += 1
        if is_f16:
            flags_true += 1
        if is_fp8:
            flags_true += 1
        var ok = False
        if flags_true == 0:
            ok = (
                f32_cp.__bool__()
                and not bf16_cp.__bool__()
                and not f16_cp.__bool__()
                and not fp8_cp.__bool__()
            )
        elif flags_true == 1:
            if is_bf16:
                ok = (
                    bf16_cp.__bool__()
                    and not f32_cp.__bool__()
                    and not f16_cp.__bool__()
                    and not fp8_cp.__bool__()
                )
            elif is_f16:
                ok = (
                    f16_cp.__bool__()
                    and not f32_cp.__bool__()
                    and not bf16_cp.__bool__()
                    and not fp8_cp.__bool__()
                )
            else:
                ok = (
                    fp8_cp.__bool__()
                    and not f32_cp.__bool__()
                    and not bf16_cp.__bool__()
                    and not f16_cp.__bool__()
                )
        if not ok:
            raise Error(
                "gpu_kv_checkpoint_route_mismatch: flags bf16="
                + String(is_bf16)
                + " f16="
                + String(is_f16)
                + " fp8="
                + String(is_fp8)
                + " do not match the filled checkpoint slot"
            )
        self.is_bf16 = is_bf16
        self.is_f16 = is_f16
        self.is_fp8 = is_fp8
        self.f32_cp = f32_cp^
        self.bf16_cp = bf16_cp^
        self.f16_cp = f16_cp^
        self.fp8_cp = fp8_cp^

    @staticmethod
    def from_f32(
        var cp: DeviceKvCheckpoint,
    ) raises -> DeviceKvCheckpointRoute:
        """Wrap an f32-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](cp^),
            Optional[DeviceKvCheckpointBf16](None),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](None),
            False,
            False,
            False,
        )

    @staticmethod
    def from_bf16(
        var cp: DeviceKvCheckpointBf16,
    ) raises -> DeviceKvCheckpointRoute:
        """Wrap a BF16-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](cp^),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](None),
            True,
            False,
            False,
        )

    @staticmethod
    def from_f16(
        var cp: DeviceKvCheckpointF16,
    ) raises -> DeviceKvCheckpointRoute:
        """Wrap an FP16-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](None),
            Optional[DeviceKvCheckpointF16](cp^),
            Optional[DeviceKvCheckpointFp8](None),
            False,
            True,
            False,
        )

    @staticmethod
    def from_fp8(
        var cp: DeviceKvCheckpointFp8,
    ) raises -> DeviceKvCheckpointRoute:
        """Wrap an FP8-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](None),
            Optional[DeviceKvCheckpointF16](None),
            Optional[DeviceKvCheckpointFp8](cp^),
            False,
            False,
            True,
        )
