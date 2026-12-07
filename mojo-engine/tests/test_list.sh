#!/usr/bin/env bash
# test_list.sh - the mojo-engine test list assembler.
#
# One core pulls modules in (David's modularity law, 2026-11-30):
# each module owns its test list in tests/lists/<module>.txt, one
# test file name per line (# comments and blank lines ignored).
# This script is the only place the module order lives; it reads
# the lists in that order and prints the assembled run order, one
# tests/<name> path per line, for run_tests.sh to execute.
#
# Module order: order of first appearance in the pre-split
# run_tests.sh list line, so the seam and config tests still run
# first and the wave-era grouping inside each module is kept.
#
# Entry classes in a module list:
#   test_*.mojo                          a TestSuite file; printed
#                                        bare, run by the suite loop
#   test_*.sh, *_gate.sh, *_timing.sh,
#   *_test.sh                            a shell gate or harness;
#                                        printed after the Mojo
#                                        list prefixed "shell:" so
#                                        the consumer change is
#                                        explicit (run_tests.sh
#                                        skips them in the TestSuite
#                                        loop; each shell gate runs
#                                        by its own named leg)
#
# Two further manifests live beside the module lists:
#   lists/server_proofs.txt   every server_proof_*.mojo by name.
#                             Those files are not TestSuite files
#                             (each says so in its header: run
#                             explicitly on a GPU host); they are
#                             claimed here so none can silently
#                             stop running, and executed by
#                             tests/run_server_proofs.sh.
#   lists/assets.txt          every other non-TestSuite proof
#                             asset in tests/ (probe and gate
#                             helpers, the runners themselves,
#                             the probes/ scripts, and files a
#                             module list must NOT claim as tests,
#                             excluded here by name with the reason
#                             in a comment).
#   lists/fixtures.txt        every file under tests/fixtures/,
#                             by its path relative to
#                             tests/fixtures/ (the IQ table
#                             refusal fixtures carry their own
#                             subdirectories). Claimed here so a
#                             fixture can never be dropped or
#                             renamed without the gate naming it
#                             (cycle-3 fix G068).
#
# The assembly is also the completeness gate. A test that no
# list claims must never silently not run, and a claim that
# points nowhere must never silently pass, so every problem
# fails loudly by name on stderr with exit 1:
#   test_list_missing_list     a module (or a manifest) has no list file
#   test_list_unwired_list     a list file no module claims
#   test_list_bad_entry        an entry outside its list's entry classes
#   test_list_missing_file     a listed file is not on disk
#   test_list_duplicate_claim  a file claimed more than once
#   test_list_unclaimed_file   a file in the completeness domain
#                              (tests/test_*.mojo, tests/*.sh,
#                              tests/*.mojo, tests/*.py,
#                              tests/probes/*.sh,
#                              tests/probes/*.mojo, and every
#                              file under tests/fixtures/) no
#                              list claims
#
# Usage: bash tests/test_list.sh [TESTS_DIR]
#   TESTS_DIR defaults to the directory holding this script; it
#   must contain lists/ and the test_*.mojo files themselves.
# ShellCheck: clean at -S warning (run in the run_tests.sh gate)
set -u

TESTS_DIR=${1:-$(cd "$(dirname "$0")" && pwd)}
LISTS_DIR=$TESTS_DIR/lists

MODULES="core config kernels gguf ops tokenizer kv attention generate model gpu serve spec sampler dispatch telemetry speedmon reasons"

fail() { echo "test_list: FAIL: $*" >&2; exit 1; }

[ -d "$LISTS_DIR" ] || fail "test_list_missing_list: no lists directory at $LISTS_DIR"

# Every module in the order has a list; every list on disk is a
# module in the order or one of the two manifests. The checks
# together mean a new module list cannot be dropped in unwired,
# and a wired module cannot lose its list silently.
for m in $MODULES; do
    [ -f "$LISTS_DIR/$m.txt" ] \
        || fail "test_list_missing_list: module $m has no list file tests/lists/$m.txt"
done
[ -f "$LISTS_DIR/server_proofs.txt" ] \
    || fail "test_list_missing_list: no server proofs manifest tests/lists/server_proofs.txt"
[ -f "$LISTS_DIR/assets.txt" ] \
    || fail "test_list_missing_list: no assets manifest tests/lists/assets.txt"
[ -f "$LISTS_DIR/fixtures.txt" ] \
    || fail "test_list_missing_list: no fixtures manifest tests/lists/fixtures.txt"
for f in "$LISTS_DIR"/*.txt; do
    [ -e "$f" ] || continue
    base=$(basename "$f" .txt)
    case " $MODULES server_proofs assets fixtures " in
        *" $base "*) ;;
        *) fail "test_list_unwired_list: tests/lists/$base.txt is not a module in the test_list.sh order" ;;
    esac
done

declare -A CLAIMED=()
ORDERED=()
SHELL_ORDERED=()

# claim KEY OWNER: record a claim, refusing a second claim of
# the same file by name.
claim() {
    if [ -n "${CLAIMED[$1]:-}" ]; then
        fail "test_list_duplicate_claim: $1 is claimed by ${CLAIMED[$1]} and by $2"
    fi
    CLAIMED[$1]=$2
}

# read_entries FILE: print the file's entries, one per line,
# trimmed, with blank lines and # comments removed.
read_entries() {
    local line entry
    while IFS= read -r line || [ -n "$line" ]; do
        entry=$(printf '%s' "$line" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        [ -z "$entry" ] && continue
        case "$entry" in \#*) continue ;; esac
        printf '%s\n' "$entry"
    done < "$1"
}

for m in $MODULES; do
    while IFS= read -r entry; do
        [ -z "$entry" ] && continue
        case "$entry" in
            test_*.mojo)
                [ -f "$TESTS_DIR/$entry" ] \
                    || fail "test_list_missing_file: module $m lists $entry, which is not in $TESTS_DIR"
                claim "$entry" "module $m"
                ORDERED+=("tests/$entry")
                ;;
            test_*.sh|*_gate.sh|*_timing.sh|*_test.sh)
                [ -f "$TESTS_DIR/$entry" ] \
                    || fail "test_list_missing_file: module $m lists $entry, which is not in $TESTS_DIR"
                claim "$entry" "module $m"
                SHELL_ORDERED+=("shell:tests/$entry")
                ;;
            *)
                fail "test_list_bad_entry: module $m lists '$entry', which is not a test_*.mojo file name or a shell gate/harness name"
                ;;
        esac
    done <<EOF
$(read_entries "$LISTS_DIR/$m.txt")
EOF
done

# Server proofs: claimed by name in their own manifest, run by
# tests/run_server_proofs.sh, never printed in the suite order.
while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    case "$entry" in
        server_proof_*.mojo) ;;
        *) fail "test_list_bad_entry: server_proofs lists '$entry', which is not a server_proof_*.mojo file name" ;;
    esac
    [ -f "$TESTS_DIR/$entry" ] \
        || fail "test_list_missing_file: server_proofs lists $entry, which is not in $TESTS_DIR"
    claim "$entry" "server_proofs"
done <<EOF
$(read_entries "$LISTS_DIR/server_proofs.txt")
EOF

# Assets: every remaining proof asset, claimed by its path
# relative to tests/ (probes/ entries carry their directory).
while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    case "$entry" in
        /*|*..*|*" "*)
            fail "test_list_bad_entry: assets lists '$entry', which is not a tests-relative path"
            ;;
    esac
    [ -f "$TESTS_DIR/$entry" ] \
        || fail "test_list_missing_file: assets lists $entry, which is not in $TESTS_DIR"
    claim "$entry" "assets"
done <<EOF
$(read_entries "$LISTS_DIR/assets.txt")
EOF

# Fixtures: every file under tests/fixtures/, claimed by its
# path relative to tests/fixtures/ (subdirectory entries carry
# their directory, like the probes/ assets claims).
while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    case "$entry" in
        /*|*..*|*" "*)
            fail "test_list_bad_entry: fixtures lists '$entry', which is not a fixtures-relative path"
            ;;
    esac
    [ -f "$TESTS_DIR/fixtures/$entry" ] \
        || fail "test_list_missing_file: fixtures lists $entry, which is not in $TESTS_DIR/fixtures"
    claim "fixtures/$entry" "fixtures"
done <<EOF
$(read_entries "$LISTS_DIR/fixtures.txt")
EOF

# Completeness: every file in the completeness domain is
# claimed exactly once (duplicates already refused above).
# All unclaimed files are named before the failure, so one run
# shows the whole gap.
unclaimed=0
check_unclaimed() { # RELATIVE_PATH
    if [ -z "${CLAIMED[$1]:-}" ]; then
        echo "test_list: FAIL: test_list_unclaimed_file: $1 is claimed by no module list, manifest, or assets list" >&2
        unclaimed=1
    fi
}
for f in "$TESTS_DIR"/test_*.mojo "$TESTS_DIR"/*.sh "$TESTS_DIR"/*.mojo "$TESTS_DIR"/*.py; do
    [ -e "$f" ] || continue
    check_unclaimed "$(basename "$f")"
done
for f in "$TESTS_DIR"/probes/*.sh "$TESTS_DIR"/probes/*.mojo; do
    [ -e "$f" ] || continue
    check_unclaimed "probes/$(basename "$f")"
done
if [ -d "$TESTS_DIR/fixtures" ]; then
    while IFS= read -r rel; do
        [ -z "$rel" ] && continue
        check_unclaimed "fixtures/$rel"
    done <<EOF
$(cd "$TESTS_DIR/fixtures" && find . -type f | sed 's|^\./||' | sort)
EOF
fi
[ "$unclaimed" -eq 0 ] || exit 1

printf '%s\n' "${ORDERED[@]}"
if [ "${#SHELL_ORDERED[@]}" -gt 0 ]; then
    printf '%s\n' "${SHELL_ORDERED[@]}"
fi
