# microkernels/test_microkernels.mojo - the harness's
# own proofs, run by tools/microkernels/
# run_microkernel_tests.sh.
#
# These live outside tests/ on purpose, exactly like
# the tuner's: the engine suite's runner refuses any
# test file its module lists do not claim, and the
# harness must not disturb the engine suite. The
# harness proves itself here instead.
#
# What is proven:
#   - the registry names every suspect module's
#     kernel (the task's minimum set and the device
#     rows), each with its module and unit;
#   - every device row's executor file exists in the
#     tree (a registered CARD-OWED row must point at
#     a real proof, never a name);
#   - every host kernel has a shape in both sets and
#     a hammer that executes its CPU path on planted
#     inputs and produces a positive rate in the
#     registry's unit;
#   - the MOJO_ENGINE_MICRO_KERNELS switch: default
#     off, 1 on, 0 off, a bad spelling refused by
#     name through the engine's own parser, and the
#     run gate refusing by name while off;
#   - the F32 GEMV plant matches the hand-computed
#     dots; the Q4_K plant matches the expectation
#     computed from the documented GGUF layout;
#   - the Q8_0 and Q4_0 dequant plants match their
#     hand-computed values exactly; the remaining
#     families decode a zero plant to zeros, and the
#     Q5_K / Q6_K GEMV twins are deterministic on an
#     LCG plant;
#   - attention over a single stored position returns
#     that position's value row;
#   - KV appends round-trip through the cache, and
#     the hammer's checksum agrees with the plant;
#   - the sampler's greedy distribution is the
#     one-hot at the plant's argmax, and the planted
#     sampling distribution sums to 1 with its peak
#     at the same argmax;
#   - the comparison flags a planted regression and
#     names its module, passes a within-tolerance
#     rate, and reports a new kernel without failing;
#   - the baseline format round-trips, and a
#     malformed baseline refuses by name;
#   - unknown shape sets, shapeless kernels, and
#     hammerless registry rows refuse by name.

from std.testing import TestSuite, assert_equal, assert_true

from attention.attention import attention_cpu
from config.core import EnvView
from kernels.dequant.dequant import (
    dequant_f16_row,
    dequant_iq4_nl_row,
    dequant_q2_k_row,
    dequant_q3_k_row,
    dequant_q4_0_row,
    dequant_q8_0_row,
)
from kernels.f32_gemv.f32_gemv import f32_gemv_cpu
from kernels.k1_gemv.k1_gemv import k1_gemv_cpu
from kernels.q5k_gemv.q5k_gemv import q5k_gemv_cpu
from kernels.q6k_gemv.q6k_gemv import q6k_gemv_cpu
from sampler.sampler import SamplerConfig, sampler_distribution

from microkernels.compare import (
    KernelResult,
    compare_results,
    format_baseline,
    format_result_line,
    parse_baseline,
)
from microkernels.mkconfig import (
    load_mk_config,
    require_enabled,
    shape_dimensions,
    shape_for,
)
from microkernels.mkconfig import MkConfig
from microkernels.plant import (
    argmax_of,
    expected_f32_dot,
    expected_q4k_row_dot,
    plant_f32_weights,
    plant_kv_rows,
    plant_logits,
    plant_q4_0,
    plant_q5k_lcg,
    plant_q6k_lcg,
    plant_q4k_weights,
    plant_q8_0,
    plant_x,
    plant_zero_bytes,
    q4_0_expected,
    q8_0_expected,
)
from microkernels.registry import KernelSpec, find_kernel, kernel_registry
from microkernels.runner import run_kernel
from microkernels.textutil import read_file_opt


def _close(a: Float64, b: Float64, tol: Float64) -> Bool:
    var d = a - b
    if d < 0.0:
        d = -d
    return d <= tol


def _cheap_cfg() -> MkConfig:
    return MkConfig(enabled=True, warmup=0, reps=1)


def test_registry_covers_the_suspect_modules() raises:
    var required = List[String]()
    required.append("gemv_f32")
    required.append("gemv_q4k")
    required.append("gemv_q5k")
    required.append("gemv_q6k")
    required.append("gemm_f32")
    required.append("gemm_q4k")
    required.append("dequant_f16")
    required.append("dequant_q8_0")
    required.append("dequant_q4_0")
    required.append("dequant_q2_k")
    required.append("dequant_q3_k")
    required.append("dequant_iq4_nl")
    required.append("attention_step")
    required.append("kv_append")
    required.append("sampler_step")
    required.append("gemv_device")
    required.append("gemm_device")
    required.append("attention_device")
    required.append("kv_append_device")
    for i in range(len(required)):
        var spec = find_kernel(required[i])
        assert_true(
            Bool(spec),
            "registry must name kernel " + required[i],
        )
        assert_true(
            spec.value().module != "" and spec.value().unit != "",
            "kernel " + required[i] + " must carry its module and unit",
        )
    var host = 0
    var device = 0
    var specs = kernel_registry()
    for i in range(len(specs)):
        if specs[i].kind == "host":
            host += 1
        elif specs[i].kind == "device":
            device += 1
        else:
            assert_true(False, "kind must be host or device: " + specs[i].name)
    assert_equal(host, 15)
    assert_equal(device, 4)


def test_device_executors_exist() raises:
    var specs = kernel_registry()
    for i in range(len(specs)):
        if specs[i].kind == "device":
            var text = read_file_opt(specs[i].executor)
            assert_true(
                Bool(text),
                "device executor must exist in the tree: " + specs[i].executor,
            )


def test_every_host_kernel_runs_with_its_unit() raises:
    var cfg = _cheap_cfg()
    var specs = kernel_registry()
    for i in range(len(specs)):
        var spec = specs[i].copy()
        if spec.kind != "host":
            continue
        _ = shape_for("unit", spec.name)
        _ = shape_for("bench", spec.name)
        var result = run_kernel(spec, cfg, "unit")
        assert_true(
            result.rate > 0.0,
            "kernel " + spec.name + " must produce a positive host rate",
        )
        assert_equal(result.unit, spec.unit)
        assert_equal(result.module, spec.module)
        assert_equal(
            result.shape,
            shape_dimensions(spec.name, shape_for("unit", spec.name)),
        )


def _view_with(value: Optional[String]) -> EnvView:
    var values = Dict[String, String]()
    if value:
        values["MOJO_ENGINE_MICRO_KERNELS"] = value.value()
    return EnvView.with_file_layer(values^, "", True)


def test_switch_states_and_gate() raises:
    var off = load_mk_config(_view_with(None))
    assert_true(not off.enabled, "the switch defaults off")
    var on = load_mk_config(_view_with(Optional[String]("1")))
    assert_true(on.enabled, "1 turns the switch on")
    var zero = load_mk_config(_view_with(Optional[String]("0")))
    assert_true(not zero.enabled, "0 is the named opt-out")
    var refused = False
    try:
        _ = load_mk_config(_view_with(Optional[String]("2")))
    except e:
        refused = String(e).find("must be 0 or 1") >= 0
    assert_true(
        refused,
        "a bad switch spelling must refuse through the engine's own parser",
    )
    var gate_refused = False
    try:
        require_enabled(off)
    except e:
        gate_refused = String(e).find("microkernels_not_enabled") >= 0
    assert_true(gate_refused, "the run gate must refuse by name while off")
    require_enabled(on)


def test_gemv_f32_matches_hand_expectation() raises:
    var shape = shape_for("unit", "gemv_f32")
    var w = plant_f32_weights(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var y = f32_gemv_cpu(w, x, shape.rows, shape.cols)
    var expected_sum = Float64(0.0)
    for r in range(shape.rows):
        var expected = expected_f32_dot(w, x, r, shape.cols)
        expected_sum += expected
        assert_true(
            _close(Float64(y[r]), expected, 0.001),
            "f32 GEMV row " + String(r) + " must match the hand dot",
        )
    var spec = find_kernel("gemv_f32").value().copy()
    var result = run_kernel(spec, _cheap_cfg(), "unit")
    assert_true(
        _close(result.checksum, expected_sum, 0.01),
        "the hammer checksum must be the planted rows' sum",
    )


def test_gemv_q4k_matches_layout_expectation() raises:
    var shape = shape_for("unit", "gemv_q4k")
    var w = plant_q4k_weights(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var y = k1_gemv_cpu(w, x, shape.rows, shape.cols)
    for r in range(shape.rows):
        var expected = expected_q4k_row_dot(w, x, r, shape.cols)
        assert_true(
            _close(Float64(y[r]), expected, 0.001),
            "Q4_K GEMV row " + String(r) + " must match the layout expectation",
        )


def test_dequant_plants_match_hand_expectations() raises:
    var q8 = dequant_q8_0_row(plant_q8_0(256), 256)
    assert_equal(len(q8), 256)
    for i in range(256):
        assert_true(
            q8[i] == q8_0_expected(i),
            "Q8_0 element " + String(i) + " must equal its hand value",
        )
    var q4 = dequant_q4_0_row(plant_q4_0(256), 256)
    assert_equal(len(q4), 256)
    for i in range(256):
        assert_true(
            q4[i] == q4_0_expected(i),
            "Q4_0 element " + String(i) + " must equal its hand value",
        )


def test_dequant_zero_plants_and_k_gemv_determinism() raises:
    var f16 = dequant_f16_row(plant_zero_bytes(512), 256)
    var q2 = dequant_q2_k_row(plant_zero_bytes(84), 256)
    var q3 = dequant_q3_k_row(plant_zero_bytes(110), 256)
    var iq = dequant_iq4_nl_row(plant_zero_bytes(144), 256)
    var families = List[List[Float32]]()
    families.append(f16^)
    families.append(q2^)
    families.append(q3^)
    families.append(iq^)
    for f in range(len(families)):
        assert_equal(len(families[f]), 256)
        for i in range(256):
            assert_true(
                families[f][i] == Float32(0.0),
                "a zero plant must decode to zeros in every family",
            )
    var shape = shape_for("unit", "gemv_q6k")
    var w6 = plant_q6k_lcg(shape.rows, shape.cols)
    var x = plant_x(shape.cols)
    var a6 = q6k_gemv_cpu(w6, x, shape.rows, shape.cols)
    var b6 = q6k_gemv_cpu(w6, x, shape.rows, shape.cols)
    var shape5 = shape_for("unit", "gemv_q5k")
    var w5 = plant_q5k_lcg(shape5.rows, shape5.cols)
    var a5 = q5k_gemv_cpu(w5, x, shape5.rows, shape5.cols)
    var b5 = q5k_gemv_cpu(w5, x, shape5.rows, shape5.cols)
    for r in range(shape.rows):
        assert_true(a6[r] == b6[r], "Q6_K GEMV must be deterministic")
        assert_true(a5[r] == b5[r], "Q5_K GEMV must be deterministic")


def test_attention_single_position_returns_value_row() raises:
    var q_heads = 4
    var kv_heads = 2
    var head_dim = 16
    var row_len = kv_heads * head_dim
    var q = plant_kv_rows(1, q_heads * head_dim, 5)
    var keys = plant_kv_rows(1, row_len, 1)
    var values = plant_kv_rows(1, row_len, 2)
    var out = attention_cpu(
        q, keys, values, 0, 1, q_heads, kv_heads, head_dim, 0, Float32(0.0)
    )
    assert_equal(len(out), q_heads * head_dim)
    for h in range(q_heads):
        var kv_head = h // (q_heads // kv_heads)
        for d in range(head_dim):
            var expected = values[kv_head * head_dim + d]
            assert_true(
                _close(Float64(out[h * head_dim + d]), Float64(expected), 0.000001),
                "one stored position: the output is its value row",
            )


def test_kv_append_roundtrip_and_hammer_checksum() raises:
    var spec = find_kernel("kv_append").value().copy()
    var result = run_kernel(spec, _cheap_cfg(), "unit")
    var shape = shape_for("unit", "kv_append")
    var row_len = shape.kv_heads * shape.head_dim
    var k_row = plant_kv_rows(1, row_len, 3)
    var expected = Float64(shape.appends)
    for i in range(row_len):
        expected += Float64(k_row[i])
    assert_true(
        _close(result.checksum, expected, 0.000001),
        "the KV hammer checksum must be the stored count plus the"
        " last row's sum",
    )


def test_sampler_distributions() raises:
    var logits = plant_logits(1024)
    var peak = argmax_of(logits)
    var greedy = sampler_distribution(logits, SamplerConfig())
    assert_true(
        greedy[peak] == Float32(1.0),
        "the greedy distribution is the one-hot at the argmax",
    )
    var total = Float64(0.0)
    for i in range(len(greedy)):
        total += Float64(greedy[i])
    assert_true(_close(total, 1.0, 0.000001), "the one-hot sums to 1")
    var sampled = sampler_distribution(
        logits,
        SamplerConfig(
            Float32(0.7), 40, Float32(0.95), UInt64(12345), Float32(0.0)
        ),
    )
    var sampled_total = Float64(0.0)
    for i in range(len(sampled)):
        sampled_total += Float64(sampled[i])
    assert_true(
        _close(sampled_total, 1.0, 0.0001),
        "the sampling distribution sums to 1",
    )
    assert_equal(argmax_of(sampled), peak)


def test_compare_flags_planted_regression_by_module() raises:
    var current = List[KernelResult]()
    current.append(
        KernelResult("gemv_f32", "kernels", "bench", "GB/s", 50.0, 0.0)
    )
    current.append(
        KernelResult("sampler_step", "sampler", "bench", "ops/s", 95.0, 0.0)
    )
    current.append(
        KernelResult("kv_append", "kv", "bench", "ops/s", 10.0, 0.0)
    )
    var baseline_text = String(
        "# planted baseline\n"
        + "gemv_f32 kernels bench 100.0 GB/s\n"
        + "sampler_step sampler bench 100.0 ops/s\n"
    )
    var baseline = parse_baseline(baseline_text)
    var verdict = compare_results(current, baseline, 10.0)
    assert_equal(verdict[1], 1)
    var lines = verdict[0].copy()
    var saw_regression = False
    var saw_ok = False
    var saw_new = False
    for i in range(len(lines)):
        if lines[i].find("name=gemv_f32") >= 0:
            saw_regression = (
                lines[i].find("status=REGRESSION") >= 0
                and lines[i].find("module=kernels") >= 0
            )
        if lines[i].find("name=sampler_step") >= 0:
            saw_ok = lines[i].find("status=OK") >= 0
        if lines[i].find("name=kv_append") >= 0:
            saw_new = lines[i].find("status=NEW") >= 0
    assert_true(saw_regression, "the halved GEMV rate must flag module kernels")
    assert_true(saw_ok, "a 5 percent dip inside a 10 percent tolerance is OK")
    assert_true(saw_new, "a kernel with no baseline row reports NEW")


def test_compare_unit_change_and_duplicate_names() raises:
    # G225: a unit change after the shape check counts
    # as a regression naming the module and both units,
    # and the same kernel name in two modules compares
    # each row against its own baseline row.
    var current = List[KernelResult]()
    current.append(
        KernelResult("gemv_f32", "kernels", "bench", "MB/s", 100.0, 0.0)
    )
    current.append(
        KernelResult("shared_step", "sampler", "bench", "ops/s", 100.0, 0.0)
    )
    current.append(
        KernelResult("shared_step", "kv", "bench", "ops/s", 50.0, 0.0)
    )
    var baseline_text = String(
        "# planted baseline\n"
        + "gemv_f32 kernels bench 100.0 GB/s\n"
        + "shared_step sampler bench 100.0 ops/s\n"
        + "shared_step kv bench 100.0 ops/s\n"
    )
    var baseline = parse_baseline(baseline_text)
    var verdict = compare_results(current, baseline, 10.0)
    assert_equal(verdict[1], 2)
    var lines = verdict[0].copy()
    var saw_unit = False
    var saw_sampler_ok = False
    var saw_kv_regression = False
    for i in range(len(lines)):
        if lines[i].find("name=gemv_f32") >= 0:
            saw_unit = (
                lines[i].find("status=UNIT-CHANGED") >= 0
                and lines[i].find("module=kernels") >= 0
                and lines[i].find("baseline_unit=GB/s") >= 0
                and lines[i].find("current_unit=MB/s") >= 0
            )
        if lines[i].find("name=shared_step") >= 0 and lines[i].find("module=sampler") >= 0:
            saw_sampler_ok = lines[i].find("status=OK") >= 0
        if lines[i].find("name=shared_step") >= 0 and lines[i].find("module=kv") >= 0:
            saw_kv_regression = lines[i].find("status=REGRESSION") >= 0
    assert_true(saw_unit, "a unit change must flag UNIT-CHANGED naming the module")
    assert_true(saw_sampler_ok, "the sampler row compares against its own baseline")
    assert_true(saw_kv_regression, "the kv row compares against its own baseline")


def test_runner_files_dimension_string() raises:
    # G215: the filed shape is the dimension string,
    # not the set name (gemv bench = 256x6656x10).
    var spec = find_kernel("gemv_f32").value().copy()
    var bench = run_kernel(spec, _cheap_cfg(), "bench")
    assert_equal(bench.shape, String("256x6656x10"))
    var unit = run_kernel(spec, _cheap_cfg(), "unit")
    assert_equal(unit.shape, String("8x64x3"))


def test_compare_two_percent_tolerance_bites() raises:
    # G215: at the 2 percent default tolerance a
    # planted 5 percent dip is a regression and a
    # 1 percent dip is not.
    var baseline = parse_baseline(
        String("# planted baseline\n" + "gemv_f32 kernels 256x6656x10 100.0 GB/s\n")
    )
    var dipped = List[KernelResult]()
    dipped.append(
        KernelResult("gemv_f32", "kernels", "256x6656x10", "GB/s", 95.0, 0.0)
    )
    var verdict = compare_results(dipped, baseline, 2.0)
    assert_equal(verdict[1], 1)
    var inside = List[KernelResult]()
    inside.append(
        KernelResult("gemv_f32", "kernels", "256x6656x10", "GB/s", 99.0, 0.0)
    )
    var verdict2 = compare_results(inside, baseline, 2.0)
    assert_equal(verdict2[1], 0)


def test_compare_shape_changed_names_dimensions() raises:
    # G215: a dimension change produces SHAPE-CHANGED
    # with both dimension strings and counts.
    var baseline = parse_baseline(
        String("# planted baseline\n" + "gemv_f32 kernels 256x6656x10 100.0 GB/s\n")
    )
    var current = List[KernelResult]()
    current.append(
        KernelResult("gemv_f32", "kernels", "128x6656x10", "GB/s", 100.0, 0.0)
    )
    var verdict = compare_results(current, baseline, 2.0)
    assert_equal(verdict[1], 1)
    var lines = verdict[0].copy()
    var saw = False
    for i in range(len(lines)):
        if lines[i].find("status=SHAPE-CHANGED") >= 0:
            saw = (
                lines[i].find("baseline_shape=256x6656x10") >= 0
                and lines[i].find("current_shape=128x6656x10") >= 0
            )
    assert_true(saw, "a dimension change must print SHAPE-CHANGED with both shapes")


def test_baseline_roundtrip_and_malformed_refusals() raises:
    var results = List[KernelResult]()
    results.append(
        KernelResult("gemv_f32", "kernels", "bench", "GB/s", 12.5, 3.0)
    )
    results.append(
        KernelResult("kv_append", "kv", "bench", "ops/s", 400.0, 9.0)
    )
    var text = format_baseline(results, "planted test label")
    var rows = parse_baseline(text)
    assert_equal(len(rows), 2)
    assert_equal(rows[0].name, String("gemv_f32"))
    assert_true(_close(rows[0].rate, 12.5, 0.000001), "the rate round-trips")
    var refused = False
    try:
        _ = parse_baseline("gemv_f32 kernels bench\n")
    except e:
        refused = String(e).find("microkernels_baseline_malformed") >= 0
    assert_true(refused, "a short line must refuse as malformed")
    refused = False
    try:
        _ = parse_baseline("gemv_f32 kernels bench fast GB/s\n")
    except e:
        refused = String(e).find("microkernels_baseline_malformed") >= 0
    assert_true(refused, "a non-numeric rate must refuse as malformed")


def test_unknown_shape_and_kernel_refusals() raises:
    var refused = False
    try:
        _ = shape_for("nope", "gemv_f32")
    except e:
        refused = String(e).find("microkernels_unknown_shape") >= 0
    assert_true(refused, "an unknown shape set must refuse by name")
    refused = False
    try:
        _ = shape_for("unit", "nope")
    except e:
        refused = String(e).find("microkernels_no_shape") >= 0
    assert_true(refused, "a kernel with no shape must refuse by name")
    refused = False
    var bogus = KernelSpec("nope", "kernels", "GB/s", "host", "nowhere")
    try:
        _ = run_kernel(bogus, _cheap_cfg(), "unit")
    except e:
        refused = String(e).find("microkernels_no_shape") >= 0 or String(
            e
        ).find("microkernels_unknown_kernel") >= 0
    assert_true(refused, "a hammerless registry row must refuse by name")


def test_result_line_carries_name_module_unit() raises:
    var line = format_result_line(
        KernelResult("gemv_f32", "kernels", "bench", "GB/s", 12.5, 3.0)
    )
    assert_true(line.find("name=gemv_f32") >= 0, "the line names the kernel")
    assert_true(line.find("module=kernels") >= 0, "the line names the module")
    assert_true(line.find("unit=GB/s") >= 0, "the line carries the unit")
    assert_true(line.find("rate=12.500") >= 0, "the line carries the rate")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
