#!/usr/bin/env bash
# probe_config_settings.sh - the settings file's process
# legs (config/settings.mojo, step 3 of the modularity
# restructure, 2026-11-30), in the config probe's idiom:
# the in-process behaviors (parser refusals, the seam,
# the registry) are covered by
# tests/test_config_settings.mojo; what only a process
# boundary can prove lives here:
#   A  a knob set in the file only reads the file value
#   A2 the effective record names the file source
#   B  a knob set in both file and env reads the env
#      value, with the env source named
#   C  a bad value in the file refuses with the
#      identical string the env path produces
#   D  an unknown key refuses by name
#      (settings_unknown_key, naming section and key)
#   E  an unknown section refuses by name
#   F  a malformed line refuses by name
#      (settings_bad_line, naming the line number)
#   G  with the settings path pointing at an absent
#      file, the probe output is byte-identical to a
#      clean run (the absent file is not an error and
#      changes nothing)
# Exits non-zero on the first failed leg.

set -u

# --- telemetry lockdown (David's rule, 2026-12-01): vendor
# telemetry is OFF, always. Modular tools never phone home to
# a vendor cloud. Telemetry we keep goes to OUR collector via
# OTEL_EXPORTER_OTLP_ENDPOINT, which the server-side launchers
# set; this script does not set it.
export MODULAR_TELEMETRY_ENABLED=0
export MAX_SERVE_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/../.." || exit 1

if [ -f pixi.toml ] && command -v pixi >/dev/null 2>&1; then
    MOJO=(pixi run mojo)
else
    MOJO=(mojo)
fi

fail() {
    echo "probe_config_settings: FAIL $1" >&2
    exit 1
}

run_probe() {
    env -i PATH="$PATH" HOME="$HOME" "$@" \
        "${MOJO[@]}" run -I src tests/config_probe.mojo
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/settings-a.txt" <<'EOF'
# probe settings: file-source legs
[sampler]
SAMPLE_TEMPERATURE = 0.7
SAMPLE_TOP_K = 40

[model]
CONTEXT_LEN = 4096
EOF

# A: file only.
out="$(run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/settings-a.txt" 2>/dev/null)" \
    || fail "leg A: probe refused a valid settings file"
echo "$out" | grep -qx "sample_temperature 0.7" \
    || fail "leg A: file SAMPLE_TEMPERATURE did not apply"
echo "$out" | grep -qx "sample_top_k 40" \
    || fail "leg A: file SAMPLE_TOP_K did not apply"
echo "$out" | grep -qx "context_len 4096" \
    || fail "leg A: file CONTEXT_LEN did not apply"

# A2: the effective record names the sources.
out="$(run_probe MOJO_ENGINE_DEBUG=1 \
    MOJO_ENGINE_SETTINGS_FILE="$TMP/settings-a.txt" 2>/dev/null)" \
    || fail "leg A2: probe refused a valid settings file"
echo "$out" | grep -qF "config.effective knob=SAMPLE_TEMPERATURE value=0.7 source=file" \
    || fail "leg A2: SAMPLE_TEMPERATURE not recorded as file-sourced"
echo "$out" | grep -qF "config.effective knob=CONTEXT_LEN value=4096 source=file" \
    || fail "leg A2: CONTEXT_LEN not recorded as file-sourced"
echo "$out" | grep -qF "config.effective knob=SAMPLE_TOP_P value=1.0 source=default" \
    || fail "leg A2: untouched SAMPLE_TOP_P not recorded as default-sourced"
echo "$out" | grep -qF "from_file=3" \
    || fail "leg A2: summary does not count 3 file-sourced knobs"

# B: env wins over file, and the record says so.
out="$(run_probe MOJO_ENGINE_DEBUG=1 MOJO_ENGINE_SAMPLE_TEMPERATURE=0.9 \
    MOJO_ENGINE_SETTINGS_FILE="$TMP/settings-a.txt" 2>/dev/null)" \
    || fail "leg B: probe refused with env and file set"
echo "$out" | grep -qx "sample_temperature 0.9" \
    || fail "leg B: env value did not win over the file"
echo "$out" | grep -qF "config.effective knob=SAMPLE_TEMPERATURE value=0.9 source=env" \
    || fail "leg B: SAMPLE_TEMPERATURE not recorded as env-sourced"

# C: a bad value in the file refuses with the env
# path's identical string (and the probe's refusal
# exit code).
printf '[sampler]\nSAMPLE_TOP_P = 1.5\n' > "$TMP/bad-value.txt"
out="$(run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/bad-value.txt" 2>/dev/null)"
rc=$?
[ "$rc" -eq 2 ] || fail "leg C: expected probe exit 2, got $rc"
echo "$out" | grep -qx "REFUSAL mojo_engine_config: MOJO_ENGINE_SAMPLE_TOP_P must be in (0, 1], got 1.5" \
    || fail "leg C: file bad-value refusal differs from the env path's"

# D: unknown key.
printf '[sampler]\nSAMPLE_TEMPRATURE = 0.7\n' > "$TMP/unknown-key.txt"
out="$(run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/unknown-key.txt" 2>/dev/null)"
rc=$?
[ "$rc" -eq 2 ] || fail "leg D: expected probe exit 2, got $rc"
echo "$out" | grep -q "REFUSAL settings_unknown_key" \
    || fail "leg D: unknown key did not refuse as settings_unknown_key"
echo "$out" | grep -q "SAMPLE_TEMPRATURE" \
    || fail "leg D: refusal does not name the key"

# E: unknown section.
printf '[bogus]\nX = 1\n' > "$TMP/unknown-section.txt"
out="$(run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/unknown-section.txt" 2>/dev/null)"
rc=$?
[ "$rc" -eq 2 ] || fail "leg E: expected probe exit 2, got $rc"
echo "$out" | grep -q "REFUSAL settings_unknown_key" \
    || fail "leg E: unknown section did not refuse as settings_unknown_key"
echo "$out" | grep -q "bogus" \
    || fail "leg E: refusal does not name the section"

# F: malformed line.
printf '[sampler]\nthis is not a setting\n' > "$TMP/bad-line.txt"
out="$(run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/bad-line.txt" 2>/dev/null)"
rc=$?
[ "$rc" -eq 2 ] || fail "leg F: expected probe exit 2, got $rc"
echo "$out" | grep -q "REFUSAL settings_bad_line" \
    || fail "leg F: bad line did not refuse as settings_bad_line"
echo "$out" | grep -q "line 2" \
    || fail "leg F: refusal does not name the line number"

# G: absent file, byte-identical output.
run_probe > "$TMP/clean.txt" 2>/dev/null \
    || fail "leg G: clean probe run failed"
run_probe MOJO_ENGINE_SETTINGS_FILE="$TMP/no-such-file.txt" \
    > "$TMP/absent.txt" 2>/dev/null \
    || fail "leg G: absent settings file refused the probe"
cmp -s "$TMP/clean.txt" "$TMP/absent.txt" \
    || fail "leg G: absent-file output differs from the clean run"

# H (cycle-3 fix G312): the probe prints every registered
# knob and the registry count; the count must match the
# registry's proven size (123, held by
# test_config_settings), so a knob added to a module but
# never registered cannot slip past the process probes.
grep -qx "knob_count 123" "$TMP/clean.txt" \
    || fail "leg H: probe knob_count is not the registry's 123"

echo "probe_config_settings: PASS (file layer, sources, precedence, refusals, absent-file identity)"
