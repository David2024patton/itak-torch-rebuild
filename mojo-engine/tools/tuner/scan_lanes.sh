#!/bin/bash
# tuner/scan_lanes.sh - read the routes held in lane
# worktrees, as a tab-separated overlay for the tuner
# inventory.
#
# Usage: scan_lanes.sh [lanes_root] [base_lane_dir]
#   lanes_root    directory holding the lane worktrees
#                 (default: ~/workspace/lanes)
#   base_lane_dir the worktree this tuner runs from;
#                 its finds are tagged BASE (landed
#                 here, never held). Default: the
#                 worktree containing this script.
#
# Output lines: lane <TAB> kind <TAB> name <TAB> detail
#   kind variant       a comptime VARIANT_* name read
#                      from the lane's dispatch table
#   kind cache_value / layout_value / act_value /
#        matmul_value / sample_value
#                      a legal value read from the
#                      lane's paths switchboard parsers
#   kind preset        a preset name from the lane's
#                      paths preset table
# The tuner's registry module converts values to route
# names by the paths module's own naming and drops
# anything the base tree already rows. This script only
# extracts; it never judges.
set -euo pipefail

LANES_ROOT="${1:-$HOME/workspace/lanes}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="${2:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"

for lane_path in "$LANES_ROOT"/*/; do
    lane="$(basename "$lane_path")"
    tag="$lane"
    if [ "$(cd "$lane_path" && pwd)" = "$(cd "$BASE_DIR" && pwd)" ]; then
        tag="BASE"
    fi
    # The VARIANT_* constants live in dispatch/keys.mojo since
    # the dispatch split; a lane predating the split keeps them
    # in table.mojo, so both files are grepped.
    for table in "$lane_path/mojo-engine/src/dispatch/keys.mojo" \
                 "$lane_path/mojo-engine/src/dispatch/table.mojo"; do
        if [ -f "$table" ]; then
            { grep -oE 'comptime VARIANT_[A-Z0-9_]+ = "[^"]+"' "$table" || true; } \
                | sed -E 's/.*= "([^"]+)"/\1/' \
                | sort -u \
                | while IFS= read -r v; do
                    printf '%s\tvariant\t%s\t%s\n' "$tag" "$v" "dispatch variant in lane $lane"
                  done
        fi
    done
    paths="$lane_path/mojo-engine/src/config/paths.mojo"
    if [ -f "$paths" ]; then
        awk '
            /def parse_cache_dtype/   { slot="cache_value" }
            /def parse_cache_layout/  { slot="layout_value" }
            /def parse_matmul_operand/{ slot="matmul_value" }
            /def parse_activation_dtype/ { slot="act_value" }
            /def parse_sample_path/  { slot="sample_value" }
            /def parse_/ && !/def parse_cache_dtype|def parse_cache_layout|def parse_matmul_operand|def parse_activation_dtype|def parse_sample_path/ { slot="" }
            slot != "" {
                line=$0
                while (match(line, /raw == "[a-z0-9_]+"/)) {
                    v=substr(line, RSTART+8, RLENGTH-9)
                    print slot "\t" v
                    line=substr(line, RSTART+RLENGTH)
                }
            }
        ' "$paths" | sort -u | while IFS="$(printf '\t')" read -r kind v; do
            printf '%s\t%s\t%s\t%s\n' "$tag" "$kind" "$v" "paths slot value in lane $lane"
        done
        awk '
            /PathPreset\(/ {
                getline
                if (match($0, /"[a-z0-9_]+"/)) {
                    print substr($0, RSTART+1, RLENGTH-2)
                }
            }
        ' "$paths" | sort -u | while IFS= read -r p; do
            printf '%s\tpreset\t%s\t%s\n' "$tag" "$p" "paths preset in lane $lane"
        done
    fi
done
