# test_kv_append_batch_cpu.mojo - Beat-It Wave 7 proofs
# for the batched KV append plan and mirror in
# model/gpu_layer_batch.mojo.
#
# The batched append's claim is a pure launch-shape
# change: the batch is planned through the cache's own
# slot rule (gpu/device_kv kv_slot_of over kv/cache
# LayerKind), and when the planned slots form one
# consecutive run, one launch per K/V carries every row
# (kv_batch_scatter_rows_kernel) instead of two
# launches per row. The claim stands or falls on the
# copies being EXACT and the plan gate being honest,
# so the bar here is exact equality, not a tolerance:
#
# - kv_append_slots_consecutive accepts exactly the
#   one-run shapes and refuses everything else,
#   including the ring-wrap shape a windowed batch
#   crossing its window produces.
# - Plans built from kv_slot_of itself agree with the
#   gate: global batches are always one run; windowed
#   batches are one run iff they do not cross the
#   wrap.
# - kv_scatter_rows_cpu (the rows kernel's host
#   mirror) lands every element exactly where the
#   per-row scatter's semantics put it, and touches
#   nothing outside the run.

from std.testing import TestSuite, assert_true, assert_equal

from gpu.device_kv import kv_slot_of
from kv.cache import LayerKind
from model.gpu_layer_batch import (
    kv_append_slots_consecutive,
    kv_scatter_rows_cpu,
)


def _det(i: Int) -> Float32:
    return Float32(((i * 41 + 7) % 29) - 14) / Float32(4.0)


def _slots_of(kind: LayerKind, start: Int, batch: Int) -> List[Int]:
    var slots = List[Int](capacity=batch)
    for i in range(batch):
        slots.append(kv_slot_of(kind, start + i))
    return slots^


def test_kv_append_slots_consecutive() raises:
    assert_true(
        not kv_append_slots_consecutive(List[Int]()),
        "an empty plan is not a run",
    )
    assert_true(
        kv_append_slots_consecutive(List[Int]([7])),
        "a single slot is a run",
    )
    assert_true(
        kv_append_slots_consecutive(List[Int]([3, 4, 5, 6])),
        "an ascending run is a run",
    )
    assert_true(
        not kv_append_slots_consecutive(List[Int]([2046, 2047, 0, 1])),
        "the ring-wrap shape is not a run",
    )
    assert_true(
        not kv_append_slots_consecutive(List[Int]([3, 5])),
        "a gap is not a run",
    )
    assert_true(
        not kv_append_slots_consecutive(List[Int]([5, 4])),
        "a descending plan is not a run",
    )
    assert_true(
        not kv_append_slots_consecutive(List[Int]([2, 3, 3])),
        "a repeated slot is not a run",
    )


def test_kv_append_plan_matches_slot_rule() raises:
    var glob_kind = LayerKind.make_global()
    assert_true(
        kv_append_slots_consecutive(_slots_of(glob_kind, 0, 512)),
        "a global batch from 0 is one run",
    )
    assert_true(
        kv_append_slots_consecutive(_slots_of(glob_kind, 100, 1022)),
        "a global batch from 100 is one run",
    )
    var windowed = LayerKind.make_windowed(16)
    assert_true(
        kv_append_slots_consecutive(_slots_of(windowed, 12, 4)),
        "a windowed batch inside the ring is one run",
    )
    assert_true(
        kv_append_slots_consecutive(_slots_of(windowed, 0, 16)),
        "a windowed batch filling the ring exactly is one run",
    )
    assert_true(
        not kv_append_slots_consecutive(_slots_of(windowed, 14, 4)),
        "a windowed batch crossing the wrap is not one run",
    )
    assert_true(
        not kv_append_slots_consecutive(_slots_of(windowed, 15, 2)),
        "a two-row batch crossing the wrap is not one run",
    )


def _check_scatter_exact(
    rows: Int, row_len: Int, base_slot: Int, dst_slots: Int
) raises:
    var src = List[Float32](capacity=rows * row_len)
    src.resize(rows * row_len, Float32(0.0))
    for i in range(rows * row_len):
        src[i] = _det(i)
    var sentinel = Float32(-999.0)
    var dst = List[Float32](capacity=dst_slots * row_len)
    dst.resize(dst_slots * row_len, sentinel)
    var expected = List[Float32](capacity=dst_slots * row_len)
    expected.resize(dst_slots * row_len, sentinel)
    kv_scatter_rows_cpu(dst, src, row_len, base_slot, rows)
    # The per-row scatter's semantics, statement for
    # statement: row i lands at slot base_slot + i.
    for i in range(rows):
        for j in range(row_len):
            expected[(base_slot + i) * row_len + j] = src[i * row_len + j]
    assert_equal(len(dst), len(expected))
    var mismatches = 0
    var first = -1
    for i in range(dst_slots * row_len):
        if dst[i] != expected[i]:
            mismatches += 1
            if first < 0:
                first = i
    assert_equal(
        mismatches,
        0,
        "every element must match the per-row scatter exactly"
        " (first mismatch at "
        + String(first)
        + ")",
    )


def test_kv_scatter_rows_cpu_exact() raises:
    # Glimmer's row (2 KV heads x 128) at both bench
    # batch shapes, a nonzero base slot, a row wider
    # than the kernel's 256-thread block (the stride
    # loop's second pass), and a single row.
    _check_scatter_exact(512, 256, 0, 512)
    _check_scatter_exact(1022, 256, 3, 1030)
    _check_scatter_exact(8, 300, 5, 16)
    _check_scatter_exact(1, 256, 0, 1)
    _check_scatter_exact(4, 4, 2, 8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
