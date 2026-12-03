# test_iq_sha256.mojo - cycle-1 fix T22: SHA-256
# known-answer tests for kernels/iq/sha256.mojo, the
# module the IQ tables loader verifies codebook digests
# with.
#
# Vectors: the FIPS 180-4 "abc" example, the empty
# input, the 56-byte FIPS example (the padding
# boundary), and the nine shipped IQ tables against the
# digests recorded in their manifest - the loader's own
# known answers.

from std.testing import TestSuite, assert_true, assert_equal

from kernels.iq.sha256 import sha256_hex

comptime TABLES_DIR = "src/kernels/iq/tables"


def _bytes_of(text: String) -> List[UInt8]:
    var span = text.as_bytes()
    var out = List[UInt8](capacity=len(span))
    for i in range(len(span)):
        out.append(span[i])
    return out^


def _read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def test_sha256_fips_vectors() raises:
    assert_equal(
        sha256_hex(_bytes_of("abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    assert_equal(
        sha256_hex(List[UInt8]()),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )
    assert_equal(
        sha256_hex(
            _bytes_of(
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )
        ),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    )


def test_sha256_manifest_digests() raises:
    # The nine shipped tables hash to the digests their
    # manifest records (the same values _load_one now
    # refuses against as iq_tables_bad_hash).
    var cases = List[Tuple[String, String]]()
    cases.append(
        (
            "kmask_iq2xs.bin",
            "5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5",
        )
    )
    cases.append(
        (
            "ksigns_iq2xs.bin",
            "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31",
        )
    )
    cases.append(
        (
            "iq2xxs_grid.bin",
            "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54",
        )
    )
    cases.append(
        (
            "iq2xs_grid.bin",
            "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de",
        )
    )
    cases.append(
        (
            "iq2s_grid.bin",
            "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88",
        )
    )
    cases.append(
        (
            "iq3xxs_grid.bin",
            "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d",
        )
    )
    cases.append(
        (
            "iq3s_grid.bin",
            "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f",
        )
    )
    cases.append(
        (
            "iq1s_grid.bin",
            "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a",
        )
    )
    cases.append(
        (
            "kvalues_iq4nl.bin",
            "61aa47540aa024b5d6ddaa839b84ffe59f3d5a349af5c6c7ffcb5e0474b46163",
        )
    )
    assert_equal(len(cases), 9)
    for i in range(len(cases)):
        var data = _read(TABLES_DIR + "/" + cases[i][0])
        assert_equal(
            sha256_hex(data),
            cases[i][1],
            "digest mismatch for " + cases[i][0],
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
