# test_gpu_verify_vm.mojo - Wave GPU-SPEC: the device
# verify forward's host-checkable surface.
#
# The forward itself is device work (card-proven in the
# wave's window); what host tests pin is its pure placement
# rule - which capture slot a layer's input rows land in
# (spec_capture_layer_index, the [layers][T][hidden] layout
# in capture-list order) - including the absent-layer and
# empty-list cases. The T band the forward gates on is the
# verify class's own validator, proven in Lane B's suite;
# its refusals propagate through this path untouched.

from std.testing import TestSuite, assert_equal

from spec.gpu_verify import spec_capture_layer_index


def test_capture_index_finds_layers() raises:
    var layers = List[Int]()
    layers.append(2)
    layers.append(14)
    layers.append(26)
    layers.append(38)
    layers.append(50)
    assert_equal(spec_capture_layer_index(layers, 2), 0)
    assert_equal(spec_capture_layer_index(layers, 14), 1)
    assert_equal(spec_capture_layer_index(layers, 26), 2)
    assert_equal(spec_capture_layer_index(layers, 50), 4)


def test_capture_index_absent_is_minus_one() raises:
    var layers = List[Int]()
    layers.append(1)
    layers.append(3)
    assert_equal(spec_capture_layer_index(layers, 0), -1)
    assert_equal(spec_capture_layer_index(layers, 2), -1)
    assert_equal(spec_capture_layer_index(layers, 51), -1)


def test_capture_index_empty_list() raises:
    var layers = List[Int]()
    assert_equal(spec_capture_layer_index(layers, 0), -1)


def test_capture_index_first_match_wins() raises:
    var layers = List[Int]()
    layers.append(5)
    layers.append(5)
    assert_equal(spec_capture_layer_index(layers, 5), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
