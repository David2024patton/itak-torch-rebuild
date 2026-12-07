#!/usr/bin/env bash
# test_list_check_test.sh - self-test for the test list
# mechanism (tests/test_list.sh). Pure shell, synthetic fixture
# trees, no toolchain: it proves the assembler assembles, and
# that every named refusal fires on its planted defect (the
# negative controls), before run_tests.sh trusts the mechanism
# with the real list. Also runs the assembler against the real
# tests/ tree as the discovery-completeness check.
# ShellCheck: clean at -S warning (run in the run_tests.sh gate)
set -u
cd "$(dirname "$0")/.." || exit 1

HELPER=tests/test_list.sh
MODULES="core config kernels gguf ops tokenizer kv attention generate model gpu serve spec sampler dispatch telemetry speedmon reasons"

fail() { echo "test_list_check_test: FAIL: $*" >&2; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# build_fixture DIR: a complete, valid tests tree: every module
# list present (empty except as noted), the server_proofs and
# assets manifests present (empty), test_alpha.mojo claimed
# by core, test_beta.mojo claimed by spec.
build_fixture() {
    local root=$1 m
    mkdir -p "$root/lists"
    for m in $MODULES; do : > "$root/lists/$m.txt"; done
    : > "$root/lists/server_proofs.txt"
    : > "$root/lists/assets.txt"
    : > "$root/lists/fixtures.txt"
    mkdir -p "$root/fixtures"
    printf 'test_alpha.mojo\n' > "$root/lists/core.txt"
    printf 'test_beta.mojo\n' > "$root/lists/spec.txt"
    : > "$root/test_alpha.mojo"
    : > "$root/test_beta.mojo"
}

# expect_refusal CASE_DIR NAME_PATTERN FILE_PATTERN: the helper
# must exit nonzero, and its stderr must name both the refusal
# and the offending file.
expect_refusal() {
    local dir=$1 name=$2 file=$3 out
    if out=$(bash "$HELPER" "$dir" 2>&1); then
        fail "planted defect in $dir exited 0 (wanted $name)"
    fi
    printf '%s' "$out" | grep -q "$name" \
        || fail "refusal for $dir does not name $name: $out"
    printf '%s' "$out" | grep -q "$file" \
        || fail "refusal for $dir does not name $file: $out"
}

# Case 1: a complete fixture assembles, in module order (core
# before spec), with the runner's tests/ path shape.
build_fixture "$TMP/ok"
out=$(bash "$HELPER" "$TMP/ok") || fail "complete fixture refused: $out"
expected='tests/test_alpha.mojo
tests/test_beta.mojo'
[ "$out" = "$expected" ] || fail "complete fixture order wrong: $out"

# Case 2: ordering is stable across runs.
out2=$(bash "$HELPER" "$TMP/ok") || fail "complete fixture second run refused"
[ "$out2" = "$out" ] || fail "assembly order is not stable across runs"

# Case 3 (negative control): an unclaimed test file on disk
# fires the unclaimed alarm and names the file.
build_fixture "$TMP/unclaimed"
: > "$TMP/unclaimed/test_rogue.mojo"
expect_refusal "$TMP/unclaimed" test_list_unclaimed_file test_rogue.mojo

# Case 4 (negative control): a listed file missing from disk
# refuses by name.
build_fixture "$TMP/missing"
printf 'test_ghost.mojo\n' >> "$TMP/missing/lists/core.txt"
expect_refusal "$TMP/missing" test_list_missing_file test_ghost.mojo

# Case 5 (negative control): a file claimed by two modules
# refuses by name.
build_fixture "$TMP/dup"
printf 'test_alpha.mojo\n' >> "$TMP/dup/lists/spec.txt"
expect_refusal "$TMP/dup" test_list_duplicate_claim test_alpha.mojo

# Case 6 (negative control): a module with no list file
# refuses by name.
build_fixture "$TMP/nolist"
rm "$TMP/nolist/lists/dispatch.txt"
expect_refusal "$TMP/nolist" test_list_missing_list dispatch

# Case 7 (negative control): a list file no module claims
# refuses by name.
build_fixture "$TMP/unwired"
: > "$TMP/unwired/lists/bogus.txt"
expect_refusal "$TMP/unwired" test_list_unwired_list bogus

# Case 8 (negative control): an entry that is not a test file
# name refuses by name.
build_fixture "$TMP/badentry"
printf 'README.md\n' >> "$TMP/badentry/lists/core.txt"
expect_refusal "$TMP/badentry" test_list_bad_entry README.md

# Case 9: discovery completeness on the real tree. The
# assembler must accept the real lists and claim every
# test_*.mojo on disk exactly once (the helper itself refuses
# duplicates and unclaimed files; here the counts must agree).
# Claims run through two channels: the module lists (the
# assembler's TestSuite lines) and lists/assets.txt, which
# claims the non-TestSuite test_*.mojo files by name (the
# tokenizer parity harness is the standing example: a
# TestSuite-shaped name with an explicit gate leg in
# run_tests.sh instead). Both channels count here.
real_out=$(bash "$HELPER" tests) || fail "real tree assembly refused"
listed=$(printf '%s\n' "$real_out" | grep -c '^tests/test_.*\.mojo$')
asset_claimed=$(grep -v '^[[:space:]]*#' tests/lists/assets.txt | grep -c '^test_.*\.mojo$')
ondisk=$(ls tests/test_*.mojo | wc -l)
[ "$((listed + asset_claimed))" -eq "$ondisk" ] \
    || fail "real tree: $listed listed + $asset_claimed asset-claimed vs $ondisk on disk"


# Case 10 (negative control): a planted unclaimed shell gate
# on disk fires the unclaimed alarm and names the file (the
# completeness gate covers shell harnesses, not only
# test_*.mojo).
build_fixture "$TMP/roguegate"
: > "$TMP/roguegate/rogue_gate.sh"
expect_refusal "$TMP/roguegate" test_list_unclaimed_file rogue_gate.sh

# Case 11 (negative control): a planted unclaimed server
# proof on disk fires the unclaimed alarm and names the file.
build_fixture "$TMP/rogueproof"
: > "$TMP/rogueproof/server_proof_rogue.mojo"
expect_refusal "$TMP/rogueproof" test_list_unclaimed_file server_proof_rogue.mojo

# Case 12: a shell gate claimed by a module list assembles,
# printed after the Mojo list with the shell: prefix, and a
# server proof claimed by the manifest assembles silently
# (claimed, not printed).
build_fixture "$TMP/shellclaim"
printf 'core_gate.sh\n' >> "$TMP/shellclaim/lists/core.txt"
: > "$TMP/shellclaim/core_gate.sh"
printf 'server_proof_one.mojo\n' > "$TMP/shellclaim/lists/server_proofs.txt"
: > "$TMP/shellclaim/server_proof_one.mojo"
out=$(bash "$HELPER" "$TMP/shellclaim") || fail "shell-claim fixture refused: $out"
expected='tests/test_alpha.mojo
tests/test_beta.mojo
shell:tests/core_gate.sh'
[ "$out" = "$expected" ] || fail "shell-claim fixture output wrong: $out"

# Case 13 (negative control): a missing server_proofs
# manifest refuses by name.
build_fixture "$TMP/noproofs"
rm "$TMP/noproofs/lists/server_proofs.txt"
expect_refusal "$TMP/noproofs" test_list_missing_list server_proofs

# Case 14 (negative controls): the completeness domain covers
# tests/fixtures/** and tests/*.py (cycle-3 fix G068): a
# planted unclaimed fixture file and a planted unclaimed
# generator script each fire the unclaimed alarm by name.
build_fixture "$TMP/roguefixture"
: > "$TMP/roguefixture/fixtures/rogue_fixture.bin"
expect_refusal "$TMP/roguefixture" test_list_unclaimed_file rogue_fixture.bin
build_fixture "$TMP/roguepy"
: > "$TMP/roguepy/gen_rogue.py"
expect_refusal "$TMP/roguepy" test_list_unclaimed_file gen_rogue.py

echo "test_list_check_test: PASS"
