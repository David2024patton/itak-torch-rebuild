#!/usr/bin/env bash
# run_server_proofs_classify_test.sh - self-test for
# run_server_proofs.sh's skip classification (cycle-3 fix
# G004). A stub `mojo` on PATH stands in for the toolchain;
# each case drives the real runner against a planted proof
# list (SERVER_PROOFS_LIST) and pins the counts, the verdict
# line, and the exit code. Pure shell; no toolchain, no GPU.
#
# Cases: (1) a proof that mentions gpu_no_device early and
# then fails its real check is a FAIL, never a skip;
# (2) a lone device refusal is a skip-only run: exit 0, the
# SKIP line last, and no PASS anywhere; (3) with
# REQUIRE_GPU_PROOFS=1 the same zero-ran run fails by name;
# (4) one pass plus one skip prints PASS with both counts.
set -u
cd "$(dirname "$0")/.." || exit 1

fail() { echo "run_server_proofs_classify_test: FAIL: $*" >&2; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin"
cat > "$TMP/bin/mojo" <<'STUB'
#!/usr/bin/env bash
# Stub mojo: behaviour keyed on the proof file name (last arg).
for a in "$@"; do last="$a"; done
case "$last" in
    *stub_fail_early.mojo)
        printf 'diag: gpu_no_device handling armed for this route\n'
        printf 'PROOF MISMATCH: counted sum differs from the record\n'
        exit 1 ;;
    *stub_refusal.mojo)
        printf 'PROOF REFUSAL gpu_no_device: no GPU device on this host\n'
        exit 2 ;;
    *stub_pass.mojo)
        echo "stub proof: all checks passed"
        exit 0 ;;
esac
echo "stub mojo: unknown proof $last" >&2
exit 1
STUB
chmod +x "$TMP/bin/mojo"

CASE_OUT=""
CASE_RC=0
run_case() {
    CASE_OUT=$(env PATH="$TMP/bin:$PATH" SERVER_PROOFS_LIST="$1" \
        REQUIRE_GPU_PROOFS="$2" \
        bash tests/run_server_proofs.sh 2>&1) && CASE_RC=0 || CASE_RC=$?
}

printf 'stub_fail_early.mojo\nstub_refusal.mojo\n' > "$TMP/list_fail.txt"
printf 'stub_refusal.mojo\n' > "$TMP/list_refusal.txt"
printf 'stub_pass.mojo\nstub_refusal.mojo\n' > "$TMP/list_pass.txt"

# Case 1: early-mention failure is FAIL; counts ran=0 skipped=1 failed=1.
run_case "$TMP/list_fail.txt" ""
[ "$CASE_RC" -eq 1 ] || fail "case 1: exit $CASE_RC, want 1; output: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "SERVER_PROOFS ran=0 skipped=1 failed=1" \
    || fail "case 1: counts line wrong: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "FAIL: stub_fail_early.mojo exited 1" \
    || fail "case 1: failing proof not named: $CASE_OUT"

# Case 2: lone refusal is SKIP-only, exit 0, no PASS anywhere.
run_case "$TMP/list_refusal.txt" ""
[ "$CASE_RC" -eq 0 ] || fail "case 2: exit $CASE_RC, want 0; output: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "SERVER_PROOFS ran=0 skipped=1 failed=0" \
    || fail "case 2: counts line wrong: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "run_server_proofs: SKIP no_gpu_device (0 ran, 1 skipped; no proof executed)" \
    || fail "case 2: SKIP line missing: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "PASS" \
    && fail "case 2: zero-ran run printed PASS: $CASE_OUT"

# Case 3: REQUIRE_GPU_PROOFS=1 fails the zero-ran run by name.
run_case "$TMP/list_refusal.txt" "1"
[ "$CASE_RC" -eq 1 ] || fail "case 3: exit $CASE_RC, want 1; output: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "REQUIRE_GPU_PROOFS" \
    || fail "case 3: failure does not name REQUIRE_GPU_PROOFS: $CASE_OUT"

# Case 4: pass + skip prints PASS (1 ran, 1 skipped).
run_case "$TMP/list_pass.txt" ""
[ "$CASE_RC" -eq 0 ] || fail "case 4: exit $CASE_RC, want 0; output: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "SERVER_PROOFS ran=1 skipped=1 failed=0" \
    || fail "case 4: counts line wrong: $CASE_OUT"
printf '%s' "$CASE_OUT" | grep -q "run_server_proofs: PASS (1 ran, 1 skipped)" \
    || fail "case 4: PASS line wrong: $CASE_OUT"

echo "run_server_proofs_classify_test: PASS (4/4)"
