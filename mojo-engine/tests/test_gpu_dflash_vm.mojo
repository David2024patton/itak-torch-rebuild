# test_gpu_dflash_vm.mojo - Wave GPU-SPEC: the draft's
# device residency host-checkable surface.
#
# The residency and forward are device work (card-proven
# in the wave's window); what host tests pin is the pure
# accounting and mapping the device path is built from:
# the cache byte ledger the session budgets against
# (dflash_device_cache_bytes), the attention layout ints
# the exception kernels read (dflash_cache_layout), and
# the inject conditioning assembly (dflash_inject_src_rows)
# including its named refusal when the verify capture set
# does not cover a conditioning layer.

from std.testing import TestSuite, assert_true, assert_equal

from spec.dflash_config import DflashConfig
from spec.gpu_dflash_cache import dflash_cache_layout, dflash_device_cache_bytes
from spec.gpu_dflash_kernels import (
    DFLASH_LAYOUT_K_A_OFF,
    DFLASH_LAYOUT_K_A_STRIDE,
    DFLASH_LAYOUT_K_B_STRIDE,
    DFLASH_LAYOUT_V_A_OFF,
    DFLASH_LAYOUT_V_A_STRIDE,
    DFLASH_LAYOUT_V_B_STRIDE,
    dflash_inject_src_rows,
)


def _cfg() -> DflashConfig:
    var pattern = List[Bool]()
    pattern.append(False)
    pattern.append(False)
    var targets = List[Int]()
    targets.append(2)
    targets.append(14)
    return DflashConfig(
        String("fixture-dflash"),
        2,
        1024,
        64,
        128,
        4,
        2,
        32,
        32,
        Float32(500000.0),
        Float32(1.0e-5),
        16,
        targets^,
        0,
        pattern^,
        False,
        201818,
        1024,
    )


def test_cache_bytes_math() raises:
    var cfg = _cfg()
    # 2 layers * 100 positions * (64 + 64) floats * 4 B.
    assert_equal(dflash_device_cache_bytes(cfg, 100), 102400)
    assert_equal(dflash_device_cache_bytes(cfg, 1), 1024)
    assert_equal(dflash_device_cache_bytes(cfg, 0), 0)


def test_cache_layout_values() raises:
    var cfg = _cfg()
    var layout = dflash_cache_layout(cfg, 1)
    assert_equal(layout[DFLASH_LAYOUT_K_A_STRIDE], 128)
    assert_equal(layout[DFLASH_LAYOUT_K_A_OFF], 64)
    assert_equal(layout[DFLASH_LAYOUT_K_B_STRIDE], 64)
    assert_equal(layout[DFLASH_LAYOUT_V_A_STRIDE], 128)
    assert_equal(layout[DFLASH_LAYOUT_V_A_OFF], 64)
    assert_equal(layout[DFLASH_LAYOUT_V_B_STRIDE], 64)
    var layout0 = dflash_cache_layout(cfg, 0)
    assert_equal(layout0[DFLASH_LAYOUT_K_A_OFF], 0)
    assert_equal(layout0[DFLASH_LAYOUT_V_A_OFF], 0)


def test_inject_src_rows_mapping() raises:
    var cond = List[Int]()
    cond.append(2)
    cond.append(14)
    var capture = List[Int]()
    capture.append(2)
    capture.append(14)
    capture.append(26)
    var rows = dflash_inject_src_rows(3, cond, capture, 8)
    assert_equal(len(rows), 6)
    assert_equal(rows[0], 0)
    assert_equal(rows[1], 8)
    assert_equal(rows[2], 1)
    assert_equal(rows[3], 9)
    assert_equal(rows[4], 2)
    assert_equal(rows[5], 10)


def test_inject_src_rows_respects_cond_order() raises:
    var cond = List[Int]()
    cond.append(14)
    cond.append(2)
    var capture = List[Int]()
    capture.append(2)
    capture.append(14)
    var rows = dflash_inject_src_rows(1, cond, capture, 4)
    assert_equal(rows[0], 4)
    assert_equal(rows[1], 0)


def test_inject_src_rows_missing_capture_refuses() raises:
    var cond = List[Int]()
    cond.append(7)
    var capture = List[Int]()
    capture.append(2)
    var name = String("")
    try:
        _ = dflash_inject_src_rows(2, cond, capture, 4)
        name = String("none")
    except e:
        name = String(e)
    assert_true(
        name.find("spec_dflash_capture_missing") != -1,
        "missing-capture refusal misnamed: " + name,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
