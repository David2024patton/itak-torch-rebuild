#!/usr/bin/env bash
# upstream_refusal_names_check.sh - cycle-2 fix G243's
# lint-style receipt for src/sampler/upstream_gpu.mojo:
# every refusal name in the file header's "Named refusals"
# paragraph must have a matching raise site in the file,
# and every sampler_* name raised in the file must be
# named in that paragraph. Exits nonzero on any mismatch.
set -u
cd "$(dirname "$0")/.." || exit 1
f=src/sampler/upstream_gpu.mojo
fail=0
# Names named in the header paragraph (the comment block
# from "Named refusals:" to the first blank comment line).
header_names=$(sed -n '/^# Named refusals:/,/^#$/p' "$f" \
    | grep -o 'sampler_[a-z_]*' | sort -u)
raise_names=$(grep -o '"sampler_[a-z_]*' "$f" | tr -d '"' | sort -u)
for n in $header_names; do
    if ! echo "$raise_names" | grep -qx "$n"; then
        echo "upstream_refusal_names_check: header names $n but no raise site raises it" >&2
        fail=1
    fi
done
for n in $raise_names; do
    if ! echo "$header_names" | grep -qx "$n"; then
        echo "upstream_refusal_names_check: $n is raised but not named in the header" >&2
        fail=1
    fi
done
if [ "$fail" -eq 0 ]; then
    echo "upstream_refusal_names_check: header and raise sites agree"
fi
exit "$fail"
