# test_gpu_spec_session_vm.mojo - Wave GPU-SPEC: the GPU
# spec session's host-checkable surface.
#
# The session itself is device work (card-proven in the
# wave's window); what host tests pin is its pure control
# surface: the creation validation factored out of
# GpuSpecSession.__init__ (every refusal name the CPU
# session raises, raised identically), the begin() prompt
# chunking against the verify band, and the runner's arm
# choice. The round logic itself is SpecSession's,
# statement for statement, and its control proof is the
# CPU session's host proof (test_spec_session) - the
# device twin's token-identity proof is the card window's
# golden gate, scripted in the wave note.

from std.testing import TestSuite, assert_true, assert_equal

from spec.gpu_session import (
    gpu_spec_check_creation,
    gpu_spec_route,
    spec_begin_chunks,
)


def _layers() -> List[Int]:
    var layers = List[Int]()
    layers.append(2)
    layers.append(14)
    return layers^


def test_creation_accepts_valid() raises:
    gpu_spec_check_creation(4, 2, 6, 15, String("dflash"), 2, 8, _layers(), 52)


def test_creation_refusals_are_named() raises:
    var names = List[String]()
    try:
        gpu_spec_check_creation(
            1, 2, 6, 15, String("dflash"), 2, 8, _layers(), 52
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_spec_check_creation(
            9, 2, 6, 15, String("dflash"), 2, 8, _layers(), 52
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_spec_check_creation(
            5, 2, 6, 4, String("dflash"), 2, 8, _layers(), 52
        )
        names.append("none")
    except e:
        names.append(String(e))
    try:
        gpu_spec_check_creation(
            6, 2, 6, 15, String("dflash"), 2, 6, _layers(), 52
        )
        names.append("none")
    except e:
        names.append(String(e))
    var bad = List[Int]()
    bad.append(52)
    try:
        gpu_spec_check_creation(
            4, 2, 6, 15, String("dflash"), 2, 8, bad, 52
        )
        names.append("none")
    except e:
        names.append(String(e))
    assert_true(
        names[0].find("spec_depth_out_of_range") != -1,
        "below burst_min misnamed: " + names[0],
    )
    assert_true(
        names[1].find("spec_depth_out_of_range") != -1,
        "above burst_max misnamed: " + names[1],
    )
    assert_true(
        names[2].find("spec_depth_out_of_range") != -1,
        "above source max misnamed: " + names[2],
    )
    assert_true(
        names[3].find("spec_verify_t_out_of_range") != -1,
        "verify band misnamed: " + names[3],
    )
    assert_true(
        names[4].find("spec_dflash_target_mismatch") != -1,
        "capture layer misnamed: " + names[4],
    )


def test_begin_chunks_cover_and_stay_in_band() raises:
    var cases = List[Int]()
    cases.append(2)
    cases.append(3)
    cases.append(8)
    cases.append(9)
    cases.append(10)
    cases.append(16)
    cases.append(17)
    cases.append(64)
    cases.append(100)
    for ci in range(len(cases)):
        var n = cases[ci]
        var chunks = spec_begin_chunks(n, 2, 8)
        var total = 0
        for i in range(len(chunks)):
            total += chunks[i]
            assert_true(
                chunks[i] >= 2 and chunks[i] <= 8,
                "chunk out of band for prompt " + String(n),
            )
        assert_equal(total, n)


def test_begin_chunks_exact_splits() raises:
    # Cycle-1 fix T7: the split is arithmetic - sizes
    # differ by at most one, larger first.
    var a = spec_begin_chunks(10, 2, 8)
    assert_equal(len(a), 2)
    assert_equal(a[0], 5)
    assert_equal(a[1], 5)
    var b = spec_begin_chunks(9, 2, 8)
    assert_equal(len(b), 2)
    assert_equal(b[0], 5)
    assert_equal(b[1], 4)
    var c = spec_begin_chunks(8, 2, 8)
    assert_equal(len(c), 1)
    assert_equal(c[0], 8)
    var d = spec_begin_chunks(17, 2, 8)
    assert_equal(len(d), 3)
    assert_equal(d[0], 6)
    assert_equal(d[1], 6)
    assert_equal(d[2], 5)


def test_begin_chunks_short_prompt_refuses_by_name() raises:
    # Cycle-1 fix T7: a prompt too short for the band
    # refuses by name instead of passing through as an
    # out-of-band chunk; an empty prompt splits empty
    # (begin refuses it itself).
    var refused = String("")
    try:
        _ = spec_begin_chunks(1, 2, 8)
    except e:
        refused = String(e)
    assert_true(refused.find("spec_begin_chunk_band") != -1)
    var b = spec_begin_chunks(0, 2, 8)
    assert_equal(len(b), 0)


def test_begin_chunks_no_in_band_split_refuses() raises:
    # 6 tokens in band [4, 5]: the only arithmetic split
    # is 3 + 3, below the band, so it refuses by name.
    var refused = String("")
    try:
        _ = spec_begin_chunks(6, 4, 5)
    except e:
        refused = String(e)
    assert_true(refused.find("spec_begin_chunk_band") != -1)
    # 10 tokens in band [3, 4] splits 4 + 3 + 3.
    var ok = spec_begin_chunks(10, 3, 4)
    assert_equal(len(ok), 3)
    assert_equal(ok[0], 4)
    assert_equal(ok[1], 3)
    assert_equal(ok[2], 3)


def test_begin_chunks_property_band_or_refusal() raises:
    # Property: for every prompt length and band, the
    # split either refuses by name or covers the length
    # with every chunk inside the band.
    var bands = List[Tuple[Int, Int]]()
    bands.append((2, 8))
    bands.append((3, 4))
    bands.append((4, 5))
    bands.append((1, 16))
    bands.append((5, 5))
    for bi in range(len(bands)):
        var min_t = bands[bi][0]
        var max_t = bands[bi][1]
        for n in range(1, 201):
            var chunks = List[Int]()
            var refused = False
            try:
                chunks = spec_begin_chunks(n, min_t, max_t)
            except:
                refused = True
            if refused:
                continue
            var total = 0
            for i in range(len(chunks)):
                total += chunks[i]
                assert_true(
                    chunks[i] >= min_t and chunks[i] <= max_t,
                    "chunk out of band for prompt "
                    + String(n)
                    + " band ["
                    + String(min_t)
                    + ", "
                    + String(max_t)
                    + "]",
                )
            assert_equal(total, n)


def test_route_arms() raises:
    assert_equal(gpu_spec_route(True, True), String("gpu_spec"))
    assert_equal(gpu_spec_route(True, False), String("cpu_spec"))
    assert_equal(gpu_spec_route(False, True), String("plain"))
    assert_equal(gpu_spec_route(False, False), String("plain"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
