# test_loader.mojo - the GGUF loader seam's contract.
#
# Foundation contract (loader absent) was replaced by Lane A1
# (2026-11-07): the loader exists, reports its state by name,
# and refuses a missing file by name. The full round-trip and
# crafted-bad-file suites live in test_loader_full.mojo.

from std.testing import TestSuite, assert_true, assert_equal

from gguf.loader import (
    META_ARRAY,
    META_U64,
    GgufFile,
    MetadataEntry,
    MetadataValue,
    TensorInfo,
    load_model,
    loader_state,
)
from kernels.iq.tables import IqTables
from model.model import DT_F32, GlimmerModel


def test_loader_state_is_named() raises:
    assert_equal(loader_state(), "implemented")


def test_load_model_refuses_by_name() raises:
    var refused = False
    try:
        load_model("/nonexistent/model.gguf")
    except e:
        refused = String(e).find("gguf_io_error") != -1
    assert_true(refused, "load_model must refuse a missing file by name")


def test_metadata_array_i64_refuses_u64_overflow() raises:
    # Cycle-1 fix T28: a U64 array element above the i64
    # ceiling refuses with the mismatch error instead of
    # wrapping negative through the cast (get_i64's rule,
    # mirrored). In-range elements read back unchanged.
    var value = MetadataValue(META_ARRAY)
    value.array_elem_type = META_U64
    value.array_len = 2
    value.array_uints.append(UInt64(9223372036854775808))
    value.array_uints.append(UInt64(5))
    var metadata = List[MetadataEntry]()
    metadata.append(MetadataEntry("test.u64s", value^))
    var gf = GgufFile(
        "in-memory",
        3,
        32,
        0,
        0,
        0,
        False,
        0,
        metadata^,
        List[TensorInfo](),
    )
    assert_equal(gf.metadata_array_i64("test.u64s", 1), Int64(5))
    var refused = String("")
    try:
        _ = gf.metadata_array_i64("test.u64s", 0)
    except e:
        refused = String(e)
    assert_true(
        refused.find("gguf_metadata_type_mismatch") != -1,
        "overflow element must refuse with the mismatch error, got: "
        + refused,
    )


def test_load_slot_refuses_dims_elements_mismatch() raises:
    # Cycle-2 fix G234: _load_slot checks rows*cols against
    # the header's element count. A hand-built GgufFile
    # whose tensor declares dims [3, 3] (9 elements) but
    # an element count of 8 refuses with model_bad_shape;
    # the consistent twin (9 declared) loads.
    var path = "/tmp/test_loader_slot_shape.gguf"
    var data = List[UInt8]()
    for _ in range(36):
        data.append(UInt8(0))
    var f = open(path, "w")
    f.write_bytes(data)
    f.close()
    var tables = IqTables(
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
        List[UInt8](),
    )
    var dims_bad = List[Int]()
    dims_bad.append(3)
    dims_bad.append(3)
    var tensors_bad = List[TensorInfo]()
    tensors_bad.append(
        TensorInfo("token_embd.weight", dims_bad.copy(), DT_F32, 0, 8)
    )
    var gf_bad = GgufFile(
        path, 3, 32, 0, 36, 0, False, 0, List[MetadataEntry](), tensors_bad^
    )
    var refused = String("")
    try:
        _ = GlimmerModel._load_slot(
            gf_bad, "token_embd.weight", False, tables
        )
    except e:
        refused = String(e)
    assert_true(
        refused.find("model_bad_shape") != -1,
        "dims/elements mismatch refuses as model_bad_shape, got: "
        + refused,
    )
    var tensors_ok = List[TensorInfo]()
    tensors_ok.append(
        TensorInfo("token_embd.weight", dims_bad.copy(), DT_F32, 0, 9)
    )
    var gf_ok = GgufFile(
        path, 3, 32, 0, 36, 0, False, 0, List[MetadataEntry](), tensors_ok^
    )
    var slot = GlimmerModel._load_slot(
        gf_ok, "token_embd.weight", False, tables
    )
    assert_equal(slot.rows, 3)
    assert_equal(slot.cols, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
