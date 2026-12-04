# microkernels/main.mojo - the microkernel harness
# entry point.
#
# Thin on purpose: parse, run, and on any refusal
# print the refusal's name and exit nonzero. All
# behavior lives in the modules (runner, registry,
# mkconfig, plant, hammers, steps, compare).
#
# Usage (from the mojo-engine directory):
#   mojo run -I src -I tools tools/microkernels/main.mojo list
#   ... run [--shape unit|bench] [--out FILE]
#   ... baseline [--shape bench] [--out FILE] [--label TEXT]
#   ... compare [--shape bench] [--baseline FILE]
# run_host.sh wraps the run mode with the switch set.

from std.sys import argv, exit

from microkernels.runner import parse_args, run


def main():
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    try:
        var opts = parse_args(args)
        run(opts)
    except e:
        print("microkernels: " + String(e))
        exit(1)
