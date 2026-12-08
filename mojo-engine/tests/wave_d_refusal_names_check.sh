#!/usr/bin/env bash
# wave_d_refusal_names_check.sh - cycle-4 fix C4-04's
# receipt for WAVE_D_INTERFACES.md: for the gguf, serve,
# sampler, and tokenizer sections, every refusal name in
# the section's "Refusals, by name:" paragraph must be a
# name the module's code raises, and every refusal name
# the code raises must be listed in the paragraph. The
# code census is the quoted-string census of
# src/<family>/, the extraction
# upstream_refusal_names_check.sh uses. One named
# exclusion: serve_error is the serve error envelope's
# "type" value, not a refusal name. The config section's
# module-file list is also checked for kv.mojo and
# tokenizer.mojo by name. Exits nonzero on any mismatch.
set -u
cd "$(dirname "$0")/.." || exit 1
doc=WAVE_D_INTERFACES.md
fail=0

check_family() {
    # $1 = section heading, $2 = source dir, $3 = name pattern
    local doc_names code_names n
    doc_names=$(awk -v h="## $1" '
        $0 == h {insec=1; next}
        /^## / {insec=0}
        insec' "$doc" \
        | sed -n '/^Refusals, by name:/,/^$/p' \
        | grep -oE "$3" | sort -u)
    code_names=$(grep -rhoE "\"$3" "src/$2/" | tr -d '"' | sort -u)
    if [ "$1" = "serve" ]; then
        code_names=$(echo "$code_names" | grep -vx "serve_error" || true)
    fi
    for n in $doc_names; do
        if ! echo "$code_names" | grep -qx "$n"; then
            echo "wave_d_refusal_names_check: $1 section names $n but the code raises no such refusal" >&2
            fail=1
        fi
    done
    for n in $code_names; do
        if ! echo "$doc_names" | grep -qx "$n"; then
            echo "wave_d_refusal_names_check: $n is raised in src/$2 but not named in the $1 section" >&2
            fail=1
        fi
    done
}

check_family gguf gguf 'gguf_[a-z_0-9]+'
check_family tokenizer tokenizer 'tokenizer_[a-z_0-9]+'
check_family sampler sampler '[a-z_0-9]*sampler_[a-z_0-9]+'
check_family serve serve 'serve_[a-z_0-9]+'

config_section=$(awk '/^## config$/ {insec=1; next} /^## / {insec=0} insec' "$doc")
# The module-file list spells entries bare (kv for
# kv.mojo); both entries must be present in it.
if ! echo "$config_section" | grep -q "kernels, kv,"; then
    echo "wave_d_refusal_names_check: config section's module-file list omits kv (kv.mojo)" >&2
    fail=1
fi
if ! echo "$config_section" | grep -q "reasons, tokenizer)"; then
    echo "wave_d_refusal_names_check: config section's module-file list omits tokenizer (tokenizer.mojo)" >&2
    fail=1
fi

if [ "$fail" -eq 0 ]; then
    echo "wave_d_refusal_names_check: WAVE_D refusal lists and the code agree"
fi
exit "$fail"
