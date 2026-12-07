# test_gpu_dflash_model_vm.mojo - cycle-3 fix G199
# (S3-F6): the device DFlash model and speculator named
# directly.
#
# spec/gpu_dflash_model.mojo (DeviceDflashModel and its
# forward path) and spec/gpu_dflash_speculator.mojo were
# named by no test: the nearest file, test_gpu_dflash_vm,
# covers only the config, cache, and kernels. What host
# tests pin here is the device model's host-checkable
# surface: the norm ordinal map the flat norm-buffer list
# is built from, the slot-mismatch refusal the device
# residency checks every slot against, and the
# speculator's per-slot byte accounting the open path
# budgets with.
#
# The planted-shape device forward identity against the
# CPU DflashModel is NOT host work: it stays card work
# with the GPU-SPEC card windows, where a real device
# exists to run the forward.

from std.testing import TestSuite, assert_true, assert_equal

from model.model import TensorSlot
from spec.gpu_dflash_model import DeviceDflashModel, _check_slot, _norm_ordinal
from spec.gpu_dflash_speculator import (
    DeviceDflashSpeculator,
    _slot_bytes,
    dflash_device_total_bytes,
)


def _slot(
    name: String, type_id: Int, rows: Int, cols: Int, nbytes: Int, nvalues: Int
) -> TensorSlot:
    var b = List[UInt8]()
    for _ in range(nbytes):
        b.append(UInt8(0))
    var v = List[Float32]()
    for _ in range(nvalues):
        v.append(Float32(0.0))
    return TensorSlot(name, type_id, rows, cols, b^, v^)


def test_norm_ordinal_map() raises:
    # The draft's 11 suffixes in the CPU model's order:
    # only 0 (input norm), 4 (Q norm), 5 (K norm), and 7
    # (FFN norm) carry ordinals; every projection suffix
    # maps to -1.
    var expected = List[Int]()
    expected.append(0)
    expected.append(-1)
    expected.append(-1)
    expected.append(-1)
    expected.append(1)
    expected.append(2)
    expected.append(-1)
    expected.append(3)
    expected.append(-1)
    expected.append(-1)
    expected.append(-1)
    for i in range(len(expected)):
        assert_equal(_norm_ordinal(i), expected[i])


def test_slot_check_accepts_matching_slot() raises:
    var cpu = _slot(String("blk.0.attn_q.weight"), 0, 2, 3, 0, 6)
    _check_slot(String("blk.0.attn_q.weight"), 0, 2, 3, cpu)


def test_slot_mismatch_refuses_by_name() raises:
    var cpu = _slot(String("blk.0.attn_q.weight"), 0, 2, 3, 0, 6)
    var name = String("none")
    try:
        _check_slot(String("blk.0.attn_q.weight"), 0, 4, 3, cpu)
    except e:
        name = String(e)
    assert_true(name.find("spec_dflash_device_slot_mismatch") != -1)
    var name2 = String("none")
    try:
        _check_slot(String("blk.0.attn_q.weight"), 1, 2, 3, cpu)
    except e:
        name2 = String(e)
    assert_true(name2.find("spec_dflash_device_slot_mismatch") != -1)


def test_slot_byte_accounting() raises:
    # Raw bytes win when the loader kept them; otherwise
    # the slot's device footprint is its F32 values.
    var raw = _slot(String("fc.weight"), 0, 1, 1, 10, 3)
    assert_equal(_slot_bytes(raw), 10)
    var decoded = _slot(String("fc.weight"), 0, 1, 1, 0, 5)
    assert_equal(_slot_bytes(decoded), 20)
    var empty = _slot(String("fc.weight"), 0, 0, 0, 0, 0)
    assert_equal(_slot_bytes(empty), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
