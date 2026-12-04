# server_proof_prefill_arena.mojo - Beat-It Wave 8
# device proof for the dequant route's F16 scratch
# arena (GpuRuntime.dequant_f16_scratch, src/gpu/
# context.mojo). Run explicitly on a GPU host; not a
# TestSuite file.
#
# The arena's safety rests on two claims, and this
# proof holds both on device:
#   1. Reuse: an acquire at or below the standing
#      capacity returns THE SAME buffer (no realloc):
#      a pattern written through the first handle is
#      read back intact through the second, and the
#      runtime's capacity record does not move.
#   2. Grow-only: an acquire above capacity replaces
#      the buffer and raises the capacity record to
#      exactly the request; a later smaller acquire
#      keeps the grown capacity.
# The full-model correctness of the route running on
# the arena (bit-identical prefill) is the card
# window's fingerprint evidence, not this proof's;
# this proof isolates the provisioning semantics the
# route depends on.
#
# Verdict line: PREFILL_ARENA_PROOF PASS / FAIL.

from std.sys import exit

from config import DEFAULT_GPU_BUDGET_BYTES
from gpu.context import GpuRuntime


def main() raises:
    var rt = GpuRuntime.create(DEFAULT_GPU_BUDGET_BYTES)
    print("ARENA_PROOF runtime up")
    var ok = True

    # Leg A: first acquire builds the arena at the
    # requested size.
    var a = rt.dequant_f16_scratch(1000)
    if rt.dequant_scratch_capacity != 1000:
        print("ARENA_PROOF leg_a FAIL capacity", rt.dequant_scratch_capacity)
        ok = False
    else:
        print("ARENA_PROOF leg_a capacity=1000")

    # Write a pattern through handle a.
    var host = rt.ctx.enqueue_create_host_buffer[DType.float16](1000)
    var hp = host.unsafe_ptr()
    for i in range(1000):
        hp[unsafe_offset=i] = (Float32(i % 251) / Float32(7.0)).cast[
            DType.float16
        ]()
    rt.ctx.enqueue_copy(dst_buf=a, src_buf=host)
    rt.ctx.synchronize()

    # Leg B: a smaller acquire returns the same buffer:
    # capacity unmoved, pattern intact read back
    # through the new handle.
    var b = rt.dequant_f16_scratch(400)
    if rt.dequant_scratch_capacity != 1000:
        print("ARENA_PROOF leg_b FAIL capacity", rt.dequant_scratch_capacity)
        ok = False
    var back = rt.ctx.enqueue_create_host_buffer[DType.float16](1000)
    rt.ctx.enqueue_copy(dst_buf=back, src_buf=b)
    rt.ctx.synchronize()
    var bp = back.unsafe_ptr()
    var intact = True
    for i in range(1000):
        var want = (Float32(i % 251) / Float32(7.0)).cast[DType.float16]()
        if bp[unsafe_offset=i] != want:
            intact = False
    if intact:
        print("ARENA_PROOF leg_b same_buffer pattern intact")
    else:
        print("ARENA_PROOF leg_b FAIL pattern differs")
        ok = False

    # Leg C: a larger acquire grows the arena to
    # exactly the request, and a later smaller acquire
    # keeps the grown capacity.
    var c = rt.dequant_f16_scratch(5000)
    if rt.dequant_scratch_capacity != 5000:
        print("ARENA_PROOF leg_c FAIL capacity", rt.dequant_scratch_capacity)
        ok = False
    var d = rt.dequant_f16_scratch(2000)
    if rt.dequant_scratch_capacity != 5000:
        print(
            "ARENA_PROOF leg_c FAIL regrown capacity",
            rt.dequant_scratch_capacity,
        )
        ok = False
    else:
        print("ARENA_PROOF leg_c grow-only capacity=5000")

    # Leg D: the refusal: a non-positive acquire names
    # gpu_scratch_bad_size, at zero and below zero alike.
    var refused = False
    try:
        _ = rt.dequant_f16_scratch(0)
    except e:
        refused = String(e).find("gpu_scratch_bad_size") != -1
    if refused:
        print("ARENA_PROOF leg_d refusal gpu_scratch_bad_size")
    else:
        print("ARENA_PROOF leg_d FAIL no named refusal")
        ok = False
    var refused_neg = False
    try:
        _ = rt.dequant_f16_scratch(-1)
    except e:
        refused_neg = String(e).find("gpu_scratch_bad_size") != -1
    if refused_neg:
        print("ARENA_PROOF leg_d refusal_negative gpu_scratch_bad_size")
    else:
        print("ARENA_PROOF leg_d FAIL no named refusal at -1")
        ok = False

    if ok:
        print("PREFILL_ARENA_PROOF PASS")
    else:
        print("PREFILL_ARENA_PROOF FAIL")
        exit(1)
