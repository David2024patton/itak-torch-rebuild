# tuner/main.mojo - the sweep harness entry point.
#
# Thin on purpose: parse, run, and on any refusal print
# the refusal's name and exit nonzero. All behavior
# lives in the modules (runner, registry, combine,
# resolve, battery, ledger, report).
#
# Usage (from the mojo-engine directory):
#   mojo run -I src -I tools tools/tuner/main.mojo host \
#       [--sweep ID] [--out DIR] [--max-tier N] \
#       [--overlay FILE] [--filings FILE] [--bench-dir DIR]
#   ... prepare-card | record | report | inventory
# run_host.sh wraps the host mode with the clean
# environment the referee requires.

from std.sys import argv, exit

from tuner.runner import parse_args, run


def main():
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    try:
        var opts = parse_args(args)
        run(opts)
    except e:
        print("tuner: " + String(e))
        exit(1)
