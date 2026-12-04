#!/usr/bin/env bash
# wave_de_timing_extract_test.sh - synthetic-log proof for
# the Wave D and Wave E timing harnesses' verdict and summary
# extraction (modeled on wave_c_timing_extract_test.sh).
#
# The D/E harnesses have no --extract-only mode: they build
# proofs on a staged tree and extract verdicts from the logs.
# This test stages a synthetic tree and puts a stub `mojo`
# first on PATH: the stub's "build" writes a tiny executable
# that prints the canned log prepared for that proof, so the
# harness's own build/run/extract path executes end to end
# with no toolchain and no GPU.
#
# Cases, for each of wave_d_timing.sh and wave_e_timing.sh:
#   GOOD:    exact verdict lines and every summary line
#            present -> exit 0, summary printed.
#   NEAR:    a near-miss verdict (PASS_WITH_WARNINGS,
#            GOLDEN_FIRST8_MATCH 10, TEACHER_FORCED_GPU 8/80)
#            -> nonzero exit naming the EXTRACT failure.
#   MISSING: a summary timing line removed -> nonzero exit
#            naming that line's EXTRACT failure.
#
# Exits 0 only if every case behaves.
# shellcheck: NOT RUN (not installed on the authoring VM;
# standing note, same as wave_c_timing_extract_test.sh).
set -u

TESTS_DIR=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d) || exit 1
trap 'rm -rf "$TMP"' EXIT

fail() { echo "wave_de_extract_test: FAIL: $*" >&2; exit 1; }

# ---- staged tree + stub mojo ----
STAGED=$TMP/staged
mkdir -p "$STAGED/mojo-engine"
printf 'deextracttest0001\n' > "$STAGED/STAGED_COMMIT"
CANNED=$TMP/canned
mkdir -p "$CANNED"
STUBBIN=$TMP/stubbin
mkdir -p "$STUBBIN"
cat > "$STUBBIN/mojo" <<EOF
#!/bin/sh
# stub mojo: "build ... -o OUT SRC.mojo" writes an executable
# at OUT that prints the canned log for SRC.
out=""; src=""
while [ \$# -gt 0 ]; do
    case "\$1" in
        -o) out="\$2"; shift 2 ;;
        *.mojo) src="\$1"; shift ;;
        *) shift ;;
    esac
done
[ -n "\$out" ] && [ -n "\$src" ] || exit 1
base=\$(basename "\$src")
printf '#!/bin/sh\ncat "$CANNED/%s.log"\n' "\$base" > "\$out"
chmod +x "\$out"
exit 0
EOF
chmod +x "$STUBBIN/mojo"
export PATH="$STUBBIN:$PATH"

write_d_canned() {
    cat > "$CANNED/server_proof_gemm.mojo.log" <<'EOF'
GEMM_CORRECTNESS PASS
GEMM_PROOF PASS
GEMM_TIMING s2=1.0 s3=2.0
EOF
    cat > "$CANNED/server_proof_prefill.mojo.log" <<'EOF'
PREFILL1022_VERDICT PASS
PREFILL1022_SUMMARY tokens=1022 ms=100
EOF
    cat > "$CANNED/server_proof_gpu_generate.mojo.log" <<'EOF'
TEACHER_FORCED_GPU 8/8 total_ms=999
EOF
    cat > "$CANNED/generate_main.mojo.log" <<'EOF'
MODEL_PATH_KIND gpu
GOLDEN_FIRST8_MATCH 1
PREFILL_MS 684
EOF
}

write_e_canned() {
    cat > "$CANNED/server_proof_wave_e_batch_layer.mojo.log" <<'EOF'
WAVE_E_BATCH_LAYER_PROOF PASS
WAVE_E_BATCH_LAYER rows=6 ms=10
EOF
    cat > "$CANNED/server_proof_wave_e_prefill_route.mojo.log" <<'EOF'
WAVE_E_ROUTE_VERDICT PASS
WAVE_E_ROUTE_SUMMARY arms=2
WAVE_E_CROSSOVER at=64
WAVE_E_ARMS1022 done
EOF
    cat > "$CANNED/server_proof_gpu_generate.mojo.log" <<'EOF'
TEACHER_FORCED_GPU 8/8 total_ms=999
EOF
    cat > "$CANNED/generate_main.mojo.log" <<'EOF'
MODEL_PATH_KIND gpu
GOLDEN_FIRST8_MATCH 1
PREFILL_MS 684
EOF
}

run_harness() { # SCRIPT OUTDIR OUTFILE -> exit code
    bash "$TESTS_DIR/$1" --expected deextracttest0001 \
        --staged-root "$STAGED" --out-dir "$2" > "$3" 2>&1
    return $?
}

expect_named_failure() { # OUTFILE PATTERN CASE
    grep -q "$2" "$1" || fail "$3: failure does not name $2: $(cat "$1")"
    echo "wave_de_extract_test: case $3 ok"
}

# ---- Wave D ----
write_d_canned
run_harness wave_d_timing.sh "$TMP/d_good" "$TMP/d_good.out" \
    || fail "D GOOD: harness exited nonzero: $(cat "$TMP/d_good.out")"
grep -q "GEMM_TIMING" "$TMP/d_good.out" || fail "D GOOD: summary lacks GEMM_TIMING"
grep -q "WAVE_D_TIMING_DONE" "$TMP/d_good.out" || fail "D GOOD: no DONE line"
echo "wave_de_extract_test: case D GOOD ok"

sed -i 's/^GEMM_CORRECTNESS PASS$/GEMM_CORRECTNESS PASS_WITH_WARNINGS/' "$CANNED/server_proof_gemm.mojo.log"
if run_harness wave_d_timing.sh "$TMP/d_near" "$TMP/d_near.out"; then
    fail "D NEAR: harness exited 0 on PASS_WITH_WARNINGS"
fi
expect_named_failure "$TMP/d_near.out" "EXTRACT GEMM_CORRECTNESS PASS missing" "D NEAR"

write_d_canned
sed -i 's/^GOLDEN_FIRST8_MATCH 1$/GOLDEN_FIRST8_MATCH 10/' "$CANNED/generate_main.mojo.log"
if run_harness wave_d_timing.sh "$TMP/d_g10" "$TMP/d_g10.out"; then
    fail "D GOLDEN10: harness exited 0 on GOLDEN_FIRST8_MATCH 10"
fi
expect_named_failure "$TMP/d_g10.out" "EXTRACT GOLDEN_FIRST8_MATCH 1 missing" "D GOLDEN10"

write_d_canned
sed -i 's/^TEACHER_FORCED_GPU 8\/8/TEACHER_FORCED_GPU 8\/80/' "$CANNED/server_proof_gpu_generate.mojo.log"
if run_harness wave_d_timing.sh "$TMP/d_t80" "$TMP/d_t80.out"; then
    fail "D TF80: harness exited 0 on TEACHER_FORCED_GPU 8/80"
fi
expect_named_failure "$TMP/d_t80.out" "EXTRACT TEACHER_FORCED_GPU 8/8 missing" "D TF80"

write_d_canned
grep -v '^GEMM_TIMING' "$CANNED/server_proof_gemm.mojo.log" > "$CANNED/tmp.log" \
    && mv "$CANNED/tmp.log" "$CANNED/server_proof_gemm.mojo.log"
if run_harness wave_d_timing.sh "$TMP/d_miss" "$TMP/d_miss.out"; then
    fail "D MISSING: harness exited 0 with no GEMM_TIMING line"
fi
expect_named_failure "$TMP/d_miss.out" "EXTRACT GEMM_TIMING missing" "D MISSING"

# ---- Wave E ----
write_e_canned
run_harness wave_e_timing.sh "$TMP/e_good" "$TMP/e_good.out" \
    || fail "E GOOD: harness exited nonzero: $(cat "$TMP/e_good.out")"
grep -q "WAVE_E_TIMING_DONE" "$TMP/e_good.out" || fail "E GOOD: no DONE line"
echo "wave_de_extract_test: case E GOOD ok"

sed -i 's/^WAVE_E_ROUTE_VERDICT PASS$/WAVE_E_ROUTE_VERDICT PASS_WITH_WARNINGS/' "$CANNED/server_proof_wave_e_prefill_route.mojo.log"
if run_harness wave_e_timing.sh "$TMP/e_near" "$TMP/e_near.out"; then
    fail "E NEAR: harness exited 0 on PASS_WITH_WARNINGS"
fi
expect_named_failure "$TMP/e_near.out" "EXTRACT WAVE_E_ROUTE_VERDICT PASS missing" "E NEAR"

write_e_canned
grep -v '^WAVE_E_BATCH_LAYER ' "$CANNED/server_proof_wave_e_batch_layer.mojo.log" > "$CANNED/tmp.log" \
    && mv "$CANNED/tmp.log" "$CANNED/server_proof_wave_e_batch_layer.mojo.log"
if run_harness wave_e_timing.sh "$TMP/e_miss" "$TMP/e_miss.out"; then
    fail "E MISSING: harness exited 0 with no WAVE_E_BATCH_LAYER line"
fi
expect_named_failure "$TMP/e_miss.out" "EXTRACT WAVE_E_BATCH_LAYER missing" "E MISSING"

write_e_canned
grep -v '^PREFILL_MS' "$CANNED/generate_main.mojo.log" > "$CANNED/tmp.log" \
    && mv "$CANNED/tmp.log" "$CANNED/generate_main.mojo.log"
if run_harness wave_e_timing.sh "$TMP/e_misspf" "$TMP/e_misspf.out"; then
    fail "E MISSING-PREFILL: harness exited 0 with no PREFILL_MS line"
fi
expect_named_failure "$TMP/e_misspf.out" "EXTRACT PREFILL_MS missing" "E MISSING-PREFILL"

echo "wave_de_extract_test: PASS"
