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
# The assembly is also the completeness gate. A test that no
# list claims must never silently not run, and a claim that
# points nowhere must never silently pass, so every problem
# fails loudly by name on stderr with exit 1:
#   test_list_missing_list     a module has no list file
#   test_list_unwired_list     a list file no module claims
#   test_list_bad_entry        an entry that is not test_*.mojo
#   test_list_missing_file     a listed file is not on disk
#   test_list_duplicate_claim  a file claimed more than once
#   test_list_unclaimed_file   a test_*.mojo no list claims
#
# Usage: bash tests/test_list.sh [TESTS_DIR]
#   TESTS_DIR defaults to the directory holding this script; it
#   must contain lists/ and the test_*.mojo files themselves.
# shellcheck: NOT RUN on the authoring VM (shellcheck absent
# there, same standing note as run_tests.sh); bash -n clean.
set -u

TESTS_DIR=${1:-$(cd "$(dirname "$0")" && pwd)}
LISTS_DIR=$TESTS_DIR/lists

MODULES="core config kernels gguf ops tokenizer kv attention generate model gpu serve spec sampler dispatch telemetry"

fail() { echo "test_list: FAIL: $*" >&2; exit 1; }

[ -d "$LISTS_DIR" ] || fail "test_list_missing_list: no lists directory at $LISTS_DIR"

# Every module in the order has a list; every list on disk is a
# module in the order. The two checks together mean a new module
# list cannot be dropped in unwired, and a wired module cannot
# lose its list silently.
for m in $MODULES; do
    [ -f "$LISTS_DIR/$m.txt" ] \
        || fail "test_list_missing_list: module $m has no list file tests/lists/$m.txt"
done
for f in "$LISTS_DIR"/*.txt; do
    [ -e "$f" ] || continue
    base=$(basename "$f" .txt)
    case " $MODULES " in
        *" $base "*) ;;
        *) fail "test_list_unwired_list: tests/lists/$base.txt is not a module in the test_list.sh order" ;;
    esac
done

declare -A CLAIMED=()
ORDERED=()
for m in $MODULES; do
    while IFS= read -r line || [ -n "$line" ]; do
        # Trim surrounding whitespace; skip blanks and comments.
        entry=$(printf '%s' "$line" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        [ -z "$entry" ] && continue
        case "$entry" in \#*) continue ;; esac
        case "$entry" in
            test_*.mojo) ;;
            *) fail "test_list_bad_entry: module $m lists '$entry', which is not a test_*.mojo file name" ;;
        esac
        [ -f "$TESTS_DIR/$entry" ] \
            || fail "test_list_missing_file: module $m lists $entry, which is not in $TESTS_DIR"
        if [ -n "${CLAIMED[$entry]:-}" ]; then
            fail "test_list_duplicate_claim: $entry is claimed by module ${CLAIMED[$entry]} and module $m"
        fi
        CLAIMED[$entry]=$m
        ORDERED+=("tests/$entry")
    done < "$LISTS_DIR/$m.txt"
done

# Completeness: every test file on disk is claimed exactly once
# (duplicates already refused above). All unclaimed files are
# named before the failure, so one run shows the whole gap.
unclaimed=0
for f in "$TESTS_DIR"/test_*.mojo; do
    [ -e "$f" ] || continue
    base=$(basename "$f")
    if [ -z "${CLAIMED[$base]:-}" ]; then
        echo "test_list: FAIL: test_list_unclaimed_file: $base is claimed by no module list" >&2
        unclaimed=1
    fi
done
[ "$unclaimed" -eq 0 ] || exit 1

printf '%s\n' "${ORDERED[@]}"
