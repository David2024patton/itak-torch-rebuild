# test_telemetry_seam.mojo - cycle-2 fix G078: the
# telemetry seam for sink-less modules
# (emit_span_oneshot), proven at its capture contract
# (the return value, the diag seam's own contract),
# plus one spec-surface entry point running with the
# seam on.

from std.os import setenv
from std.testing import TestSuite, assert_equal, assert_true

from spec.rope_neox import rope_neox_cpu
from telemetry import emit_span_oneshot


def test_seam_disabled_returns_empty() raises:
    # The runner's environment carries no endpoint:
    # the seam is off and answers "" (one getenv, no
    # sink, no socket).
    assert_equal(emit_span_oneshot("spec session round"), "")


def test_seam_enabled_returns_name_and_never_raises() raises:
    # Capture mode: a dead endpoint (the test_telemetry
    # capture shape). The sink drops the POST by name
    # and nothing raises; the seam returns the span
    # name, which is the capture a test asserts on.
    setenv("MOJO_ENGINE_OTEL_ENDPOINT", "http://127.0.0.1:1")
    var got = emit_span_oneshot("spec session round")
    setenv("MOJO_ENGINE_OTEL_ENDPOINT", "")
    assert_equal(got, "spec session round")


def test_spec_surface_entry_runs_with_seam_on() raises:
    # One spec-surface entry point (rope_neox_cpu, a
    # public entry of src/spec/rope_neox.mojo, which
    # now emits through the seam) runs with the seam
    # enabled; at position 0 every angle is 0, so the
    # rotation is the identity.
    setenv("MOJO_ENGINE_OTEL_ENDPOINT", "http://127.0.0.1:1")
    var x = List[Float32]()
    x.append(Float32(0.5))
    x.append(Float32(-1.25))
    x.append(Float32(2.0))
    x.append(Float32(0.75))
    var positions = List[Int]()
    positions.append(0)
    var out = rope_neox_cpu(x, positions, 4, Float32(10000.0))
    setenv("MOJO_ENGINE_OTEL_ENDPOINT", "")
    assert_equal(len(out), 4)
    for i in range(4):
        assert_true(
            out[i] == x[i], "position 0 rotation must be the identity"
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
