# kv_checkpoint_route.mojo - Pathways Stage 1, card
# stage (item 11): the speculative session's checkpoint
# handle across cache routes.
#
# The two route stores snapshot into DIFFERENT checkpoint
# types (DeviceKvCheckpoint holds f32 rows,
# DeviceKvCheckpointBf16 holds BF16 rows), and the
# speculative session (spec/gpu_session.mojo) holds one
# checkpoint across a verify round without caring which
# route produced it. This struct is that route-blind
# handle: exactly one slot is filled, is_bf16 says which,
# and the model's session wrappers (model/gpu_model.mojo)
# are the only producers and consumers.
#
# The checkpoint types themselves stay in their store
# modules: their plans are the shared
# device_kv_checkpoint_plan, their refusal family is the
# shared gpu_kv_checkpoint_* set, and their snapshot bytes
# price through the paths definition at their own dtype.

from gpu.device_kv import DeviceKvCheckpoint
from gpu.device_kv_bf16 import DeviceKvCheckpointBf16


struct DeviceKvCheckpointRoute(Movable):
    """One live session checkpoint on either cache route:
    exactly one of f32_cp / bf16_cp is set, matching
    is_bf16."""

    var is_bf16: Bool
    var f32_cp: Optional[DeviceKvCheckpoint]
    var bf16_cp: Optional[DeviceKvCheckpointBf16]

    def __init__(
        out self,
        var f32_cp: Optional[DeviceKvCheckpoint],
        var bf16_cp: Optional[DeviceKvCheckpointBf16],
        is_bf16: Bool,
    ):
        self.is_bf16 = is_bf16
        self.f32_cp = f32_cp^
        self.bf16_cp = bf16_cp^

    @staticmethod
    def from_f32(var cp: DeviceKvCheckpoint) -> DeviceKvCheckpointRoute:
        """Wrap an f32-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](cp^),
            Optional[DeviceKvCheckpointBf16](None),
            False,
        )

    @staticmethod
    def from_bf16(
        var cp: DeviceKvCheckpointBf16,
    ) -> DeviceKvCheckpointRoute:
        """Wrap a BF16-route checkpoint."""
        return DeviceKvCheckpointRoute(
            Optional[DeviceKvCheckpoint](None),
            Optional[DeviceKvCheckpointBf16](cp^),
            True,
        )
