# context.mojo - GpuRuntime: MAX DeviceContext ownership,
# budget accounting, and the copy helpers every GPU lane uses
# (Wave C lane C1; the seam contract is WAVE_C_INTERFACES.md).
#
# Budget law: the resident total is weights bytes + KV bytes +
# the scratch envelope, checked against the cap
# (MOJO_ENGINE_GPU_BUDGET_BYTES in src/config/model.mojo, default
# 24,696,061,952 B = the RX 7900 XTX's 25,769,803,776 B total
# minus a 1 GiB reserve) BEFORE the allocation it guards:
# reserve_*() refuses by name first, and only then does the
# caller create buffers. The scratch envelope is accounted
# from birth as a plan figure (512 MiB, charged once in the
# ledger, never allocated as one buffer); it is not an
# allocation bound: the scratch pool caps only parked bytes
# at that figure, and the dequant and upstream arenas are
# sized separately.
#
# Release law (Wave E, Lane E3; owed since Wave C): a
# reservation is returned with unreserve_*() when the
# structure it guarded is torn down - DeviceWeights and
# DeviceKvCache expose release_reservation() for exactly
# that, and GpuGlimmerModel.release_reservations() releases
# both. Before this API existed the ledger only ever grew in
# a long-lived runtime, so a second build in the same process
# double-counted and refused gpu_budget_exceeded on a card
# that had the room (the Wave C layer proof reset the ledger
# field directly to work around it; that hack is gone).
#
# Named refusals: gpu_no_device (DeviceContext creation finds
# no usable device), gpu_budget_exceeded (a reservation would
# push the resident total over the cap, or a size overflows),
# gpu_copy_shape (empty / negative / length-mismatched copies).
#
# Wave F (Lane F1-A, item 4): the runtime also owns the
# SHARED RoPE position buffer the decode step used to rebuild
# per call - rope_positions (one absolute position repeated,
# the decode step's shape). One host buffer, one device
# buffer, and one copy per POSITION CHANGE now serve every
# rope launch in a step; see the method.
#
# Wave P1: the second Wave F buffer, the shared span
# (rope_positions_span, a run of consecutive positions for
# the prefill batch), is REMOVED. Its in-place refill raced:
# the batch step's K and Q ropes carry different span keys,
# so the buffer refilled on every call, and the GPU-SPEC
# card windows proved a rope kernel could read the previous
# fill when its refill copy had not landed (defect 3a in
# bench/mojo-engine-wave-gpu-spec-2026-11-29.md). The batch
# path now builds a PRIVATE span per call
# (rope_positions_span_private) with identical contents
# (rope_span_position). The decode step's rope_positions
# keeps the shared shape: its key is the step's one
# position, constant across all 52 layers of a step, and
# the step boundary crosses a host download, so no refill
# can be in flight against a queued rope launch. That
# reasoning is host-side; the batch fix's card proof is
# the window named in the Wave P1 bench note.
#
# Wave F (Lane F1-A, item 3): the runtime also owns the
# step's SCRATCH POOL (gpu/scratch.mojo): acquire_f32 /
# release_f32 hand out and park the resident chain's
# intermediate buffers, so a decode step creates its working
# set once and reuses it across all 52 layers and every
# later token instead of allocating per op.
#
# Diag seam: phase `gpu`, through src/diag.mojo as everywhere.

from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer

from config.kv import env_or_file_value
from diag import log_debug, log_debug_enabled
from telemetry import emit_span_oneshot
from gguf.loader import resolve_gguf_read
from gpu.scratch import ScratchPool

comptime GPU_SCRATCH_ENVELOPE_BYTES = 536870912
comptime _ZERO_BLOCK = 256


# ---------------------------------------------------------------------------
# Pure budget arithmetic (VM-testable, no device needed)
# ---------------------------------------------------------------------------


def gpu_budget_total(weights: Int, kv: Int, scratch: Int) raises -> Int:
    """weights + kv + scratch with overflow refused by name."""
    if weights < 0 or kv < 0 or scratch < 0:
        var _diag_msg_1 = (
"gpu_budget_exceeded: budget components must not be negative,"
            " got weights="
            + String(weights)
            + " kv="
            + String(kv)
            + " scratch="
            + String(scratch)
        )
        _ = emit_span_oneshot("gpu_budget_total")
        _ = log_debug("gpu", _diag_msg_1)
        raise Error(_diag_msg_1)
    var total = weights + kv
    if total < weights or total + scratch < total:
        var _diag_msg_2 = "gpu_budget_exceeded: resident total overflows"
        _ = log_debug("gpu", _diag_msg_2)
        raise Error(_diag_msg_2)
    return total + scratch


def check_gpu_budget(weights: Int, kv: Int, scratch: Int, cap: Int) raises:
    """Refuse by name when the resident total exceeds the cap."""
    if cap <= 0:
        var _diag_msg_3 = (
"gpu_budget_exceeded: budget cap must be positive, got "
            + String(cap)
        )
        _ = emit_span_oneshot("check_gpu_budget")
        _ = log_debug("gpu", _diag_msg_3)
        raise Error(_diag_msg_3)
    var total = gpu_budget_total(weights, kv, scratch)
    if total > cap:
        var _diag_msg_4 = (
"gpu_budget_exceeded: resident total "
            + String(total)
            + " B (weights "
            + String(weights)
            + " + kv "
            + String(kv)
            + " + scratch "
            + String(scratch)
            + ") exceeds the cap "
            + String(cap)
            + " B"
        )
        _ = log_debug("gpu", _diag_msg_4)
        raise Error(_diag_msg_4)


def budget_release(current: Int, amount: Int, what: String) raises -> Int:
    """current - amount for one ledger bucket, refused by name.

    Pure, so the release arithmetic is VM-testable without a
    device; GpuRuntime.unreserve_* delegates here. A negative
    amount, or releasing more than the bucket currently holds
    (a double release, or releasing a reservation that was
    never made), refuses gpu_budget_exceeded instead of
    silently driving the ledger negative - a negative bucket
    would let a later reserve pass against room that does not
    exist.
    """
    if amount < 0:
        var _diag_msg_5 = (
"gpu_budget_exceeded: unreserve amount for "
            + what
            + " must not be negative, got "
            + String(amount)
        )
        _ = emit_span_oneshot("budget_release")
        _ = log_debug("gpu", _diag_msg_5)
        raise Error(_diag_msg_5)
    if amount > current:
        var _diag_msg_6 = (
"gpu_budget_exceeded: unreserve of "
            + String(amount)
            + " B for "
            + what
            + " exceeds its reserved "
            + String(current)
            + " B"
        )
        _ = log_debug("gpu", _diag_msg_6)
        raise Error(_diag_msg_6)
    return current - amount


# ---------------------------------------------------------------------------
# RoPE position buffers: pure policy (VM-testable, no
# device). The runtime methods below delegate every decision
# to these functions; the scenario the policy encodes is
# in test_gpu_plumbing.mojo.
# ---------------------------------------------------------------------------


def rope_pos_needs_grow(cached_capacity: Int, vectors: Int) -> Bool:
    """True when a cached position buffer of cached_capacity
    entries cannot serve a launch of `vectors` positions."""
    return vectors > cached_capacity


def rope_pos_grown_capacity(cached_capacity: Int, vectors: Int) -> Int:
    """Capacity after a grow: at least `vectors`, at least
    double the old capacity. Capacities here are head counts
    (tens of entries), so doubling stays trivially small and
    amortizes regrowth to a handful of events per process."""
    var doubled = cached_capacity * 2
    return vectors if vectors > doubled else doubled


def rope_pos_needs_fill(
    cached_position: Int, position: Int, grew: Bool
) -> Bool:
    """True when the single-position buffer must be (re)filled:
    after any grow (fresh buffers hold no values) or when the
    cached position differs from the requested one.
    cached_position is -1 before the first fill."""
    return grew or cached_position != position


def resolve_rope_span_pool() raises -> String:
    """MOJO_ENGINE_ROPE_SPAN_POOL (cycle-2 fix G156):
    per_call is the standing Wave P1 route (a private
    span buffer pair created fresh for every rope
    call); ring4 serves spans from the runtime's ring
    of four private pairs. Unset reads as per_call; any
    other spelling refuses by name at runtime creation.
    Resolved here at construction like the KV family's
    resolvers (the registry carries the knob in [kv])."""
    var raw = env_or_file_value("MOJO_ENGINE_ROPE_SPAN_POOL")
    if raw == "" or raw == "per_call":
        return String("per_call")
    if raw == "ring4":
        return raw
    raise Error(
        "mojo_engine_config: MOJO_ENGINE_ROPE_SPAN_POOL must"
        " be per_call or ring4, got '"
        + raw
        + "'"
    )


def rope_span_position(start: Int, v: Int, per: Int) -> Int:
    """The value of span entry v: the absolute position of
    the row v belongs to, start + v // per. This is the ONE
    definition of a span's contents: the private per-call
    fill (rope_positions_span_private) writes exactly this
    sequence, and the shared span cache removed in Wave P1
    delegated to it before its removal, so the batch path's
    positions are entry-for-entry what they were under the
    shared buffer."""
    return start + v // per


# ---------------------------------------------------------------------------
# Zero-fill kernels (one exact grid, one element per thread)
# ---------------------------------------------------------------------------


def zero_f32_kernel(buf: Pointer[Float32, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = Float32(0.0)


def zero_u8_kernel(buf: Pointer[UInt8, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = UInt8(0)


def zero_i32_kernel(buf: Pointer[Int32, MutAnyOrigin], n: Int32):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx < Int(n):
        buf[unsafe_offset=idx] = Int32(0)


# ---------------------------------------------------------------------------
# The runtime
# ---------------------------------------------------------------------------


struct GpuRuntime(Movable):
    """Owns the MAX DeviceContext and the budget ledger.

    weights_bytes / kv_bytes are RESERVED figures accumulated
    through reserve_weights / reserve_kv (each checks the new
    total against the cap before applying it) and returned
    through unreserve_weights / unreserve_kv on teardown;
    scratch_bytes starts at the full envelope. Callers reserve
    the exact computed size of a structure BEFORE allocating
    any of its buffers, so an over-cap build fails before the
    card fills.
    """

    var ctx: DeviceContext
    var budget_cap_bytes: Int
    var weights_bytes: Int
    var kv_bytes: Int
    var scratch_bytes: Int
    # Shared RoPE position buffer (Wave F, item 4): the host
    # and device buffers sit in one-element lists (empty = not
    # built yet) because the struct is constructed before any
    # rope launch sizes are known; capacities grow-only.
    # rope_pos_* caches one repeated absolute position (the
    # decode step); rope_pos_position is -1 before the first
    # fill. The span cache that sat beside it is gone (Wave
    # P1, see the header): batch spans are private per call
    # and need no runtime state.
    var rope_pos_host: List[HostBuffer[DType.int32]]
    var rope_pos_dev: List[DeviceBuffer[DType.int32]]
    var rope_pos_capacity: Int
    var rope_pos_position: Int
    # The decode step's scratch pool (Wave F, item 3).
    var scratch: ScratchPool
    # The prefill dequant route's F16 scratch arena
    # (Beat-It Wave 8): one grow-only cached buffer in a
    # one-element list (empty = not built yet), the
    # rope_pos_dev pattern beside it. The batched GEMM's
    # dequant scratch is dead the moment its GEMM launch
    # is enqueued, and the context's queue is in-order,
    # so one buffer serves every GEMM call in sequence;
    # the arena replaces the per-call driver allocation
    # (416 per prefill at the bench shapes).
    # dequant_scratch_capacity is its element count, 0
    # before the first acquire. LAST fields and LAST
    # __init__ parameters, the positional law.
    var dequant_scratch: List[DeviceBuffer[DType.float16]]
    var dequant_scratch_capacity: Int
    # The upstream BF16 attention route's Q and O
    # scratch arenas (cycle-2 fix G121): the same
    # one-element-list grow-only pattern, two buffers
    # because Q is still being read when O is written.
    # Each is dead once its consumer's launch is
    # enqueued (narrow -> flash reads Q; flash -> widen
    # reads O), and the context's queue is in-order, so
    # one buffer per role serves every call in sequence.
    # Capacities are element counts, 0 before the first
    # acquire. LAST fields and LAST __init__ parameters.
    var upstream_q_scratch: List[DeviceBuffer[DType.bfloat16]]
    var upstream_q_scratch_capacity: Int
    var upstream_o_scratch: List[DeviceBuffer[DType.bfloat16]]
    var upstream_o_scratch_capacity: Int
    # The RoPE span ring (cycle-2 fix G156,
    # MOJO_ENGINE_ROPE_SPAN_POOL=ring4): four private
    # span buffer pairs held by the runtime, one per
    # ring slot, grown to the max span seen per slot.
    # Call i takes slot i mod 4, so a slot's contents are
    # rewritten only after four later span calls have
    # been enqueued - the batch step's pattern has at
    # most 3 intervening rope launches per layer
    # transition, so the Wave P1 no-refill-while-queued
    # property holds by construction (the refill copy is
    # queue-ordered behind the slot's previous kernel).
    # rope_span_ring_calls counts span calls served
    # (the allocation evidence: ring slots allocate at
    # most 4 pairs plus growth, per_call allocates 2
    # buffers per call). LAST fields and LAST __init__
    # parameters, the positional law.
    var rope_span_pool_ring4: Bool
    var rope_span_ring_dev: List[DeviceBuffer[DType.int32]]
    var rope_span_ring_host: List[HostBuffer[DType.int32]]
    var rope_span_ring_caps: List[Int]
    var rope_span_ring_next: Int
    var rope_span_ring_calls: Int
    # The dequant F16 per-slot cache (cycle-2 fix G084,
    # MOJO_ENGINE_PREFILL_DEQUANT_F16_CACHE): one
    # persistent F16 buffer per weight slot identity,
    # filled by the dequant launch on the slot's first
    # prefill and reused by every later one. Keys are
    # the slot identities (name+rows+cols+type) the
    # caller composes; buffers are parallel to keys.
    # dequant_f16_cache_bytes is the running total,
    # charged against the scratch envelope
    # (GPU_SCRATCH_ENVELOPE_BYTES): a slot that would
    # push the total over the envelope refuses
    # prefill_dequant_f16_cache_over_budget. LAST
    # fields and LAST __init__ parameters.
    var dequant_f16_cache_keys: List[String]
    var dequant_f16_cache_bufs: List[DeviceBuffer[DType.float16]]
    var dequant_f16_cache_bytes: Int
    # The GGUF read mode (cycle-3 fix G208, S5-F4):
    # MOJO_ENGINE_GGUF_READ resolved ONCE here at
    # runtime creation and cached, so the upload
    # closers read this field instead of re-resolving
    # the environment per tensor slot. True = the bulk
    # route was requested. LAST field and LAST __init__
    # parameter.
    var gguf_read_bulk: Bool

    def __init__(
        out self,
        var ctx: DeviceContext,
        budget_cap_bytes: Int,
        weights_bytes: Int,
        kv_bytes: Int,
        scratch_bytes: Int,
        var rope_pos_host: List[HostBuffer[DType.int32]],
        var rope_pos_dev: List[DeviceBuffer[DType.int32]],
        rope_pos_capacity: Int,
        rope_pos_position: Int,
        var scratch: ScratchPool,
        var dequant_scratch: List[DeviceBuffer[DType.float16]],
        dequant_scratch_capacity: Int,
        var upstream_q_scratch: List[DeviceBuffer[DType.bfloat16]],
        upstream_q_scratch_capacity: Int,
        var upstream_o_scratch: List[DeviceBuffer[DType.bfloat16]],
        upstream_o_scratch_capacity: Int,
        rope_span_pool_ring4: Bool,
        var rope_span_ring_dev: List[DeviceBuffer[DType.int32]],
        var rope_span_ring_host: List[HostBuffer[DType.int32]],
        var rope_span_ring_caps: List[Int],
        rope_span_ring_next: Int,
        rope_span_ring_calls: Int,
        var dequant_f16_cache_keys: List[String],
        var dequant_f16_cache_bufs: List[DeviceBuffer[DType.float16]],
        dequant_f16_cache_bytes: Int,
        gguf_read_bulk: Bool,
    ):
        self.ctx = ctx^
        self.budget_cap_bytes = budget_cap_bytes
        self.weights_bytes = weights_bytes
        self.kv_bytes = kv_bytes
        self.scratch_bytes = scratch_bytes
        self.rope_pos_host = rope_pos_host^
        self.rope_pos_dev = rope_pos_dev^
        self.rope_pos_capacity = rope_pos_capacity
        self.rope_pos_position = rope_pos_position
        self.scratch = scratch^
        self.dequant_scratch = dequant_scratch^
        self.dequant_scratch_capacity = dequant_scratch_capacity
        self.upstream_q_scratch = upstream_q_scratch^
        self.upstream_q_scratch_capacity = upstream_q_scratch_capacity
        self.upstream_o_scratch = upstream_o_scratch^
        self.upstream_o_scratch_capacity = upstream_o_scratch_capacity
        self.rope_span_pool_ring4 = rope_span_pool_ring4
        self.rope_span_ring_dev = rope_span_ring_dev^
        self.rope_span_ring_host = rope_span_ring_host^
        self.rope_span_ring_caps = rope_span_ring_caps^
        self.rope_span_ring_next = rope_span_ring_next
        self.rope_span_ring_calls = rope_span_ring_calls
        self.dequant_f16_cache_keys = dequant_f16_cache_keys^
        self.dequant_f16_cache_bufs = dequant_f16_cache_bufs^
        self.dequant_f16_cache_bytes = dequant_f16_cache_bytes
        self.gguf_read_bulk = gguf_read_bulk

    @staticmethod
    def _make_context() raises -> DeviceContext:
        try:
            return DeviceContext()
        except e:
            var _diag_msg_7 = (
"gpu_no_device: MAX DeviceContext creation failed: "
                + String(e)
            )
            _ = log_debug("gpu", _diag_msg_7)
            raise Error(_diag_msg_7)

    @staticmethod
    def create(budget_cap_bytes: Int) raises -> GpuRuntime:
        """Create a runtime on the default device under a cap.

        The cap itself is validated through the budget check
        with the scratch envelope alone, so a non-positive or
        sub-envelope cap refuses by name before any device
        buffer exists.
        """
        check_gpu_budget(0, 0, GPU_SCRATCH_ENVELOPE_BYTES, budget_cap_bytes)
        var ctx = Self._make_context()
        _ = emit_span_oneshot("runtime created")
        _ = log_debug(
            "gpu",
            "runtime created cap="
            + String(budget_cap_bytes)
            + " scratch_envelope="
            + String(GPU_SCRATCH_ENVELOPE_BYTES),
        )
        return GpuRuntime(
            ctx^,
            budget_cap_bytes,
            0,
            0,
            GPU_SCRATCH_ENVELOPE_BYTES,
            List[HostBuffer[DType.int32]](),
            List[DeviceBuffer[DType.int32]](),
            0,
            -1,
            ScratchPool(),
            List[DeviceBuffer[DType.float16]](),
            0,
            List[DeviceBuffer[DType.bfloat16]](),
            0,
            List[DeviceBuffer[DType.bfloat16]](),
            0,
            resolve_rope_span_pool() == "ring4",
            List[DeviceBuffer[DType.int32]](),
            List[HostBuffer[DType.int32]](),
            List[Int](),
            0,
            0,
            List[String](),
            List[DeviceBuffer[DType.float16]](),
            0,
            resolve_gguf_read(),
        )

    def total_reserved(self) raises -> Int:
        return gpu_budget_total(
            self.weights_bytes, self.kv_bytes, self.scratch_bytes
        )

    def reserve_weights(mut self, additional: Int) raises:
        """Check-then-apply a weights reservation."""
        # Cycle-2 fix G176: a negative amount is a release
        # wearing a reserve's clothes; the ledger has no
        # release path, so it refuses by name instead of
        # silently shrinking the reservation.
        if additional < 0:
            raise Error(
                "gpu_budget_bad_release: reserve got a negative amount "
                + String(additional)
            )
        check_gpu_budget(
            self.weights_bytes + additional,
            self.kv_bytes,
            self.scratch_bytes,
            self.budget_cap_bytes,
        )
        self.weights_bytes += additional
        _ = emit_span_oneshot("reserve weights")
        _ = log_debug(
            "gpu",
            "reserve weights +"
            + String(additional)
            + " total_weights="
            + String(self.weights_bytes),
        )

    def reserve_kv(mut self, additional: Int) raises:
        """Check-then-apply a KV reservation."""
        # Cycle-2 fix G176: a negative amount is a release
        # wearing a reserve's clothes; the ledger has no
        # release path, so it refuses by name instead of
        # silently shrinking the reservation.
        if additional < 0:
            raise Error(
                "gpu_budget_bad_release: reserve got a negative amount "
                + String(additional)
            )
        check_gpu_budget(
            self.weights_bytes,
            self.kv_bytes + additional,
            self.scratch_bytes,
            self.budget_cap_bytes,
        )
        self.kv_bytes += additional
        _ = emit_span_oneshot("reserve kv")
        _ = log_debug(
            "gpu",
            "reserve kv +"
            + String(additional)
            + " total_kv="
            + String(self.kv_bytes),
        )

    def unreserve_weights(mut self, amount: Int) raises:
        """Return a weights reservation (teardown path).

        The mirror of reserve_weights: callers release the
        exact figure they reserved when the structure it
        guarded is destroyed, so a later build in the same
        runtime reserves against the true free room.
        """
        self.weights_bytes = budget_release(
            self.weights_bytes, amount, "weights"
        )
        _ = emit_span_oneshot("unreserve weights")
        _ = log_debug(
            "gpu",
            "unreserve weights -"
            + String(amount)
            + " total_weights="
            + String(self.weights_bytes),
        )

    def unreserve_kv(mut self, amount: Int) raises:
        """Return a KV reservation (teardown path); see
        unreserve_weights."""
        self.kv_bytes = budget_release(self.kv_bytes, amount, "kv")
        _ = emit_span_oneshot("unreserve kv")
        _ = log_debug(
            "gpu",
            "unreserve kv -"
            + String(amount)
            + " total_kv="
            + String(self.kv_bytes),
        )

    def rope_positions(
        mut self, position: Int, vectors: Int
    ) raises -> DeviceBuffer[DType.int32]:
        """The shared single-position RoPE buffer: a device
        int32 buffer whose first `vectors` entries all equal
        `position`, ready for rope_kernel. Built on first use,
        grown (never shrunk) when a wider launch arrives, and
        refilled ONLY when the position changes: inside one
        decode step all 52 layers' K and Q ropes read the same
        buffer with no refill and no copy (Wave F, Lane F1-A
        item 4; the per-call construction this replaces -
        one host buffer, one device buffer, one fill, one
        copy per rope call - ran 2 x 52 times per token).
        The returned buffer is a view of the cached one;
        callers must not hold it across a call that refills
        it with a different position (none does: a step's
        ropes all share the step's one position)."""
        if vectors <= 0:
            var _diag_msg_8 = (
"gpu_copy_shape: rope positions vector count must be"
                " positive, got "
                + String(vectors)
            )
            _ = emit_span_oneshot("rope_positions")
            _ = log_debug("gpu", _diag_msg_8)
            raise Error(_diag_msg_8)
        if position < 0:
            var _diag_msg_9 = (
"gpu_copy_shape: rope position must not be negative, got "
                + String(position)
            )
            _ = log_debug("gpu", _diag_msg_9)
            raise Error(_diag_msg_9)
        var grew = rope_pos_needs_grow(self.rope_pos_capacity, vectors)
        if grew:
            var capacity = rope_pos_grown_capacity(
                self.rope_pos_capacity, vectors
            )
            self.rope_pos_host = List[HostBuffer[DType.int32]]()
            self.rope_pos_host.append(
                self.ctx.enqueue_create_host_buffer[DType.int32](capacity)
            )
            self.rope_pos_dev = List[DeviceBuffer[DType.int32]]()
            self.rope_pos_dev.append(
                self.ctx.enqueue_create_buffer[DType.int32](capacity)
            )
            self.rope_pos_capacity = capacity
        if rope_pos_needs_fill(self.rope_pos_position, position, grew):
            var host = self.rope_pos_host[0].copy()
            for i in range(self.rope_pos_capacity):
                host[i] = Int32(position)
            self.ctx.enqueue_copy(
                src_buf=host, dst_buf=self.rope_pos_dev[0]
            )
            self.rope_pos_position = position
            _ = log_debug(
                "gpu",
                "rope positions filled position="
                + String(position)
                + " capacity="
                + String(self.rope_pos_capacity),
            )
        return self.rope_pos_dev[0].copy()

    def rope_positions_span_private(
        mut self, start_position: Int, vectors: Int, vectors_per_batch: Int
    ) raises -> DeviceBuffer[DType.int32]:
        """A PRIVATE span RoPE buffer for ONE rope call
        (Wave P1): the removed shared span's contents entry
        for entry (rope_span_position), but the host and
        device buffers are created fresh for this call,
        written once, and never refilled; ownership passes
        to the caller. That guarantee holds only on the
        default per_call route: on the ring4 route
        (MOJO_ENGINE_ROPE_SPAN_POOL=ring4) the returned
        handle is a ring slot the runtime keeps and
        rewrites every fourth call, so callers must not
        hold it across later span calls.

        Why private: the shared span cache this replaces
        was refilled in place whenever its (start, vectors,
        vectors-per-batch) key changed, and in the batch
        step the key changes on EVERY rope call (the K
        rope's key carries kv_heads per row, the Q rope's
        q_heads), so the one buffer was rewritten back to
        back while earlier rope kernels could still be
        queued against it. The GPU-SPEC card windows
        proved the hazard on device: a rope kernel read
        the span stale when its refill copy had not landed
        (bench/mojo-engine-wave-gpu-spec-2026-11-29.md,
        defect 3a; the verify path hit it first and moved
        to private buffers in GPU-SPEC 9). A buffer written
        once and owned by one call carries no ordering
        assumption at all. The gpu_copy_shape refusals are
        the removed shared method's, kept verbatim.
        """
        if vectors <= 0 or vectors_per_batch <= 0:
            var _diag_msg_10 = (
"gpu_copy_shape: rope span vectors / vectors-per-batch"
                " must be positive, got "
                + String(vectors)
                + " / "
                + String(vectors_per_batch)
            )
            _ = emit_span_oneshot("rope_positions_span_private")
            _ = log_debug("gpu", _diag_msg_10)
            raise Error(_diag_msg_10)
        if start_position < 0:
            var _diag_msg_11 = (
"gpu_copy_shape: rope span start must not be negative, got "
                + String(start_position)
            )
            _ = log_debug("gpu", _diag_msg_11)
            raise Error(_diag_msg_11)
        if self.rope_span_pool_ring4:
            # Cycle-2 fix G156, the ring4 route: serve
            # the span from ring slot (calls mod 4). The
            # slot's pair is created on its first use and
            # grown (never shrunk) to the largest span it
            # has served; contents are rewritten per call
            # exactly as the per-call fill writes them
            # (rope_span_position), and the refill copy is
            # queue-ordered behind the slot's previous
            # kernel because four later calls intervened.
            # The returned handle is a copy of the ring's
            # handle: the runtime keeps the buffer alive
            # for its whole lifetime.
            var slot = self.rope_span_ring_next
            self.rope_span_ring_next = (slot + 1) % 4
            self.rope_span_ring_calls += 1
            if len(self.rope_span_ring_dev) <= slot:
                self.rope_span_ring_dev.append(
                    self.ctx.enqueue_create_buffer[DType.int32](vectors)
                )
                self.rope_span_ring_host.append(
                    self.ctx.enqueue_create_host_buffer[DType.int32](
                        vectors
                    )
                )
                self.rope_span_ring_caps.append(vectors)
            elif self.rope_span_ring_caps[slot] < vectors:
                self.rope_span_ring_dev[slot] = (
                    self.ctx.enqueue_create_buffer[DType.int32](vectors)
                )
                self.rope_span_ring_host[slot] = (
                    self.ctx.enqueue_create_host_buffer[DType.int32](
                        vectors
                    )
                )
                self.rope_span_ring_caps[slot] = vectors
            for v in range(vectors):
                self.rope_span_ring_host[slot][v] = Int32(
                    rope_span_position(start_position, v, vectors_per_batch)
                )
            self.ctx.enqueue_copy(
                src_buf=self.rope_span_ring_host[slot],
                dst_buf=self.rope_span_ring_dev[slot],
            )
            if log_debug_enabled("gpu"):
                _ = log_debug(
                    "gpu",
                    "rope span ring4 slot="
                    + String(slot)
                    + " start="
                    + String(start_position)
                    + " vectors="
                    + String(vectors)
                    + " per="
                    + String(vectors_per_batch)
                    + " calls="
                    + String(self.rope_span_ring_calls),
                )
            return self.rope_span_ring_dev[slot].copy()
        var pos_dev = self.ctx.enqueue_create_buffer[DType.int32](vectors)
        var pos_host = self.ctx.enqueue_create_host_buffer[DType.int32](
            vectors
        )
        for v in range(vectors):
            pos_host[v] = Int32(
                rope_span_position(start_position, v, vectors_per_batch)
            )
        self.ctx.enqueue_copy(src_buf=pos_host, dst_buf=pos_dev)
        if log_debug_enabled("gpu"):
            _ = log_debug(
                "gpu",
                "rope span private start="
                + String(start_position)
                + " vectors="
                + String(vectors)
                + " per="
                + String(vectors_per_batch),
            )
        return pos_dev^

    def dequant_f16_scratch(
        mut self, n: Int
    ) raises -> DeviceBuffer[DType.float16]:
        """The prefill dequant route's shared F16 scratch
        (Beat-It Wave 8): a handle to the runtime's one
        arena buffer, grown (never shrunk) to at least n
        elements on first need. Contents are UNDEFINED;
        the only consumer is the dequant pass, which
        writes every element the GEMM then reads, in
        queue order, before that GEMM launches.

        Why one buffer is safe: the batched GEMM chain
        enqueues strictly in order on this context's
        single queue, and each call's scratch is dead
        once its GEMM launch is enqueued (the next
        call's dequant writes land after that GEMM in
        the same queue). The arena therefore changes
        only WHEN the buffer is created, never what any
        launch reads. Its bytes are the per-call
        allocations' bytes, held for the runtime's
        lifetime instead of freed between calls: at the
        Glimmer shapes the peak is the largest slot's
        rows*cols, the same peak the per-call route
        reaches inside every large GEMM.

        Named refusal: gpu_scratch_bad_size (a
        non-positive length is a caller bug, the
        scratch pool's refusal beside it)."""
        if n <= 0:
            var _diag_msg_12 = (
"gpu_scratch_bad_size: dequant arena length must be"
                " positive, got "
                + String(n)
            )
            _ = emit_span_oneshot("dequant_f16_scratch")
            _ = log_debug("gpu", _diag_msg_12)
            raise Error(_diag_msg_12)
        if self.dequant_scratch_capacity < n:
            var fresh = self.ctx.enqueue_create_buffer[DType.float16](n)
            self.dequant_scratch.clear()
            self.dequant_scratch.append(fresh^)
            self.dequant_scratch_capacity = n
            _ = log_debug(
                "gpu",
                "dequant arena grow capacity=" + String(n),
            )
        return self.dequant_scratch[0].copy()

    def dequant_f16_cached(
        mut self, identity: String, rows: Int, cols: Int
    ) raises -> Tuple[DeviceBuffer[DType.float16], Bool]:
        """The G084 per-slot dequant cache: the slot's
        persistent F16 buffer and whether it is already
        filled. First sight of an identity allocates the
        buffer (rows*cols F16) and answers False (the
        caller runs the dequant launch into it); every
        later call answers the same buffer with True
        (the caller skips the launch). The cache's
        running byte total is charged against the
        scratch envelope: a new slot that would push it
        over GPU_SCRATCH_ENVELOPE_BYTES refuses
        prefill_dequant_f16_cache_over_budget by name,
        before allocating. Buffers live for the
        runtime's lifetime; the weights they mirror are
        the model's own, equally long-lived."""
        for i in range(len(self.dequant_f16_cache_keys)):
            if self.dequant_f16_cache_keys[i] == identity:
                return (self.dequant_f16_cache_bufs[i].copy(), True)
        var bytes = rows * cols * 2
        if self.dequant_f16_cache_bytes + bytes > GPU_SCRATCH_ENVELOPE_BYTES:
            raise Error(
                "prefill_dequant_f16_cache_over_budget: caching slot "
                + identity
                + " ("
                + String(bytes)
                + " bytes) would take the dequant cache to "
                + String(self.dequant_f16_cache_bytes + bytes)
                + " bytes, over the scratch envelope "
                + String(GPU_SCRATCH_ENVELOPE_BYTES)
            )
        var buf = self.ctx.enqueue_create_buffer[DType.float16](rows * cols)
        self.dequant_f16_cache_keys.append(identity)
        self.dequant_f16_cache_bufs.append(buf.copy())
        self.dequant_f16_cache_bytes += bytes
        _ = emit_span_oneshot("dequant f16")
        _ = log_debug(
            "gpu",
            "dequant f16 cache fill slot="
            + identity
            + " bytes="
            + String(bytes)
            + " total="
            + String(self.dequant_f16_cache_bytes),
        )
        return (buf^, False)

    def upstream_q_bf16_scratch(
        mut self, n: Int
    ) raises -> DeviceBuffer[DType.bfloat16]:
        """The upstream BF16 attention route's shared Q
        scratch (cycle-2 fix G121): the dequant arena's
        grow-only contract for the route's narrowed Q
        buffer. Contents are UNDEFINED; the narrow
        kernel writes every element the flash launch
        then reads, in queue order. One buffer is safe
        for the same reason as the dequant arena's: the
        buffer is dead once the flash launch reading it
        is enqueued, and the queue is in-order.

        Named refusal: gpu_scratch_bad_size (the arena
        family's refusal, a non-positive length is a
        caller bug)."""
        if n <= 0:
            raise Error(
                "gpu_scratch_bad_size: upstream Q arena length must be"
                " positive, got "
                + String(n)
            )
        if self.upstream_q_scratch_capacity < n:
            var fresh = self.ctx.enqueue_create_buffer[DType.bfloat16](n)
            self.upstream_q_scratch.clear()
            self.upstream_q_scratch.append(fresh^)
            self.upstream_q_scratch_capacity = n
            _ = emit_span_oneshot("upstream q")
            _ = log_debug(
                "gpu",
                "upstream q arena grow capacity=" + String(n),
            )
        return self.upstream_q_scratch[0].copy()

    def upstream_o_bf16_scratch(
        mut self, n: Int
    ) raises -> DeviceBuffer[DType.bfloat16]:
        """The upstream BF16 attention route's shared O
        scratch (cycle-2 fix G121): the Q arena's twin
        for the flash launch's output, read by the widen
        kernel. Separate from the Q arena because Q is
        still being read when O is written. Same
        grow-only contract and refusal."""
        if n <= 0:
            raise Error(
                "gpu_scratch_bad_size: upstream O arena length must be"
                " positive, got "
                + String(n)
            )
        if self.upstream_o_scratch_capacity < n:
            var fresh = self.ctx.enqueue_create_buffer[DType.bfloat16](n)
            self.upstream_o_scratch.clear()
            self.upstream_o_scratch.append(fresh^)
            self.upstream_o_scratch_capacity = n
            _ = emit_span_oneshot("upstream o")
            _ = log_debug(
                "gpu",
                "upstream o arena grow capacity=" + String(n),
            )
        return self.upstream_o_scratch[0].copy()

    def acquire_f32(
        mut self, n: Int
    ) raises -> DeviceBuffer[DType.float32]:
        """A scratch float32 buffer of n elements from the
        runtime's pool (Wave F, item 3): contents UNDEFINED,
        for full-write consumers only - the contract and the
        audit live in gpu/scratch.mojo and on _alloc_f32 in
        gpu_layer.mojo. Ownership passes to the caller until
        release_f32 (same n) or destruction."""
        return self.scratch.acquire(self.ctx, n)

    def release_f32(
        mut self, var buf: DeviceBuffer[DType.float32], n: Int
    ) raises:
        """Park a scratch buffer acquired with n elements for
        the next acquire of that size (or destroy it at the
        park cap). NEVER call this on a buffer the pool did
        not hand out unless it is a plain owned allocation of
        exactly n float32 elements with no other owner - and
        never on a view of weights or KV memory."""
        self.scratch.release(buf^, n)


# ---------------------------------------------------------------------------
# Copy helpers (the contract's surface; rt is mut because the
# MAX context enqueues work)
# ---------------------------------------------------------------------------


def upload_u8(
    mut rt: GpuRuntime, data: List[UInt8]
) raises -> DeviceBuffer[DType.uint8]:
    """Host bytes -> a new device uint8 buffer of the same length."""
    if len(data) == 0:
        var _diag_msg_13 = "gpu_copy_shape: upload_u8 of an empty list"
        _ = emit_span_oneshot("upload_u8")
        _ = log_debug("gpu", _diag_msg_13)
        raise Error(_diag_msg_13)
    var dev = rt.ctx.enqueue_create_buffer[DType.uint8](len(data))
    var host = rt.ctx.enqueue_create_host_buffer[DType.uint8](len(data))
    # Cycle-2 fix G200: under MOJO_ENGINE_GGUF_READ=bulk
    # the fill would be one bulk copy from the list's
    # backing span, but this MAX build's HostBuffer
    # exposes no bulk fill - the per-slot loop is the
    # named fallback, stated in the diag line.
    if rt.gguf_read_bulk and log_debug_enabled("gpu"):
        _ = log_debug(
            "gpu",
            "upload_u8 bulk host fill unavailable in this MAX"
            " build; per-slot fill fallback elems="
            + String(len(data)),
        )
    for i in range(len(data)):
        host[i] = data[i]
    rt.ctx.enqueue_copy(src_buf=host, dst_buf=dev)
    if log_debug_enabled("gpu"):
        _ = log_debug("gpu", "upload_u8 bytes=" + String(len(data)))
    return dev^


def upload_f32(
    mut rt: GpuRuntime, data: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    """Host values -> a new device float32 buffer of the same length."""
    if len(data) == 0:
        var _diag_msg_14 = "gpu_copy_shape: upload_f32 of an empty list"
        _ = emit_span_oneshot("upload_f32")
        _ = log_debug("gpu", _diag_msg_14)
        raise Error(_diag_msg_14)
    var dev = rt.ctx.enqueue_create_buffer[DType.float32](len(data))
    var host = rt.ctx.enqueue_create_host_buffer[DType.float32](len(data))
    # Cycle-2 fix G200: under MOJO_ENGINE_GGUF_READ=bulk
    # the fill would be one bulk copy from the list's
    # backing span, but this MAX build's HostBuffer
    # exposes no bulk fill - the per-slot loop is the
    # named fallback, stated in the diag line.
    if rt.gguf_read_bulk and log_debug_enabled("gpu"):
        _ = log_debug(
            "gpu",
            "upload_f32 bulk host fill unavailable in this MAX"
            " build; per-slot fill fallback elems="
            + String(len(data)),
        )
    for i in range(len(data)):
        host[i] = data[i]
    rt.ctx.enqueue_copy(src_buf=host, dst_buf=dev)
    if log_debug_enabled("gpu"):
        _ = log_debug("gpu", "upload_f32 elems=" + String(len(data)))
    return dev^


def download_f32(
    mut rt: GpuRuntime, buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    """The first n elements of a device float32 buffer, host-side."""
    if n < 0:
        var _diag_msg_15 = (
"gpu_copy_shape: download_f32 length must not be negative, got "
            + String(n)
        )
        _ = emit_span_oneshot("download_f32")
        _ = log_debug("gpu", _diag_msg_15)
        raise Error(_diag_msg_15)
    var out = List[Float32](capacity=n)
    if n == 0:
        return out^
    var host = rt.ctx.enqueue_create_host_buffer[DType.float32](n)
    rt.ctx.enqueue_copy(src_buf=buf, dst_buf=host)
    rt.ctx.synchronize()
    out.resize(n, Float32(0.0))
    for i in range(n):
        out[i] = host[i]
    return out^


def create_zero_i32(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.int32]:
    """A zero-filled device int32 buffer of n elements.

    Cycle-3 fix G013: the error-flag home for the device
    kernels whose CPU twins refuse by name (softmax,
    split merge); the host allocates the flag zeroed,
    the kernel sets it, the host downloads and refuses.
    """
    if n <= 0:
        raise Error(
            "gpu_copy_shape: zero int32 buffer length must be"
            " positive, got "
            + String(n)
        )
    var dev = rt.ctx.enqueue_create_buffer[DType.int32](n)
    var grid = (n + _ZERO_BLOCK - 1) // _ZERO_BLOCK
    rt.ctx.enqueue_function[zero_i32_kernel](
        dev, Int32(n), grid_dim=grid, block_dim=_ZERO_BLOCK
    )
    _ = log_debug("gpu", "zero_i32 elems=" + String(n))
    return dev^


def download_i32(
    mut rt: GpuRuntime, buf: DeviceBuffer[DType.int32], n: Int
) raises -> List[Int32]:
    """The first n elements of a device int32 buffer, host-side."""
    if n < 0:
        raise Error(
            "gpu_copy_shape: download_i32 length must not be"
            " negative, got "
            + String(n)
        )
    var out = List[Int32](capacity=n)
    if n == 0:
        return out^
    var host = rt.ctx.enqueue_create_host_buffer[DType.int32](n)
    rt.ctx.enqueue_copy(src_buf=buf, dst_buf=host)
    rt.ctx.synchronize()
    out.resize(n, Int32(0))
    for i in range(n):
        out[i] = host[i]
    return out^


def download_u8(
    mut rt: GpuRuntime, buf: DeviceBuffer[DType.uint8], n: Int
) raises -> List[UInt8]:
    """The first n bytes of a device uint8 buffer, host-side.

    Additive to the contract's list: the C1 weights proof
    hashes a device buffer's bytes against the loader's, which
    needs the byte route, not a float reinterpretation.
    """
    if n < 0:
        var _diag_msg_16 = (
"gpu_copy_shape: download_u8 length must not be negative, got "
            + String(n)
        )
        _ = emit_span_oneshot("download_u8")
        _ = log_debug("gpu", _diag_msg_16)
        raise Error(_diag_msg_16)
    var out = List[UInt8](capacity=n)
    if n == 0:
        return out^
    var host = rt.ctx.enqueue_create_host_buffer[DType.uint8](n)
    rt.ctx.enqueue_copy(src_buf=buf, dst_buf=host)
    rt.ctx.synchronize()
    out.resize(n, UInt8(0))
    for i in range(n):
        out[i] = host[i]
    return out^


def create_zero_f32(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """A zero-filled device float32 buffer of n elements."""
    if n <= 0:
        var _diag_msg_17 = (
"gpu_copy_shape: zero float32 buffer length must be positive,"
            " got "
            + String(n)
        )
        _ = emit_span_oneshot("create_zero_f32")
        _ = log_debug("gpu", _diag_msg_17)
        raise Error(_diag_msg_17)
    if n > 2147483647:
        var _diag_msg_17b = (
"gpu_copy_shape: zero float32 buffer length exceeds the"
            " Int32 kernel-argument width, got "
            + String(n)
        )
        _ = log_debug("gpu", _diag_msg_17b)
        raise Error(_diag_msg_17b)
    var dev = rt.ctx.enqueue_create_buffer[DType.float32](n)
    var grid = (n + _ZERO_BLOCK - 1) // _ZERO_BLOCK
    rt.ctx.enqueue_function[zero_f32_kernel](
        dev, Int32(n), grid_dim=grid, block_dim=_ZERO_BLOCK
    )
    _ = log_debug("gpu", "zero_f32 elems=" + String(n))
    return dev^


def create_zero_u8(
    mut rt: GpuRuntime, n: Int
) raises -> DeviceBuffer[DType.uint8]:
    """A zero-filled device uint8 buffer of n bytes."""
    if n <= 0:
        var _diag_msg_18 = (
"gpu_copy_shape: zero uint8 buffer length must be positive, got "
            + String(n)
        )
        _ = emit_span_oneshot("create_zero_u8")
        _ = log_debug("gpu", _diag_msg_18)
        raise Error(_diag_msg_18)
    if n > 2147483647:
        var _diag_msg_18b = (
"gpu_copy_shape: zero uint8 buffer length exceeds the"
            " Int32 kernel-argument width, got "
            + String(n)
        )
        _ = log_debug("gpu", _diag_msg_18b)
        raise Error(_diag_msg_18b)
    var dev = rt.ctx.enqueue_create_buffer[DType.uint8](n)
    var grid = (n + _ZERO_BLOCK - 1) // _ZERO_BLOCK
    rt.ctx.enqueue_function[zero_u8_kernel](
        dev, Int32(n), grid_dim=grid, block_dim=_ZERO_BLOCK
    )
    _ = log_debug("gpu", "zero_u8 bytes=" + String(n))
    return dev^
