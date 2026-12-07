# standalone_cli.mojo - the shared standalone CLI harness
# for the GEMV kernel family (cycle-2 critic fix G282,
# S3-R01-F5).
#
# Every standalone kernel binary (f32_gemv, gate_up_gemv,
# k1_gemv, q5k_gemv, q6k_gemv, qkv_gemv, verify_gemv)
# used to carry its own copy of this harness: the fixture
# reader, the flag readers, and the refusal exit. The
# copies were line-identical except for the module tag in
# the REFUSAL line, so a fix to argument parsing had to be
# made seven times and one missed copy diverged silently.
# The harness lives here exactly once; each standalone
# file passes its own module tag ("f32_gemv", ...) and
# keeps its own defaults and fixture names in its main().
#
# The refusal is diag-first (cycle-2 critic fix G091,
# S3-R01-F2): refuse_with emits through src/diag.mojo
# under the phase "<module_tag>.refusal" before it
# prints the REFUSAL line and exits 2, so a standalone
# refusal is never a silent gap in the diagnostic pull.
#
# Diag seam: phase `<module_tag>.refusal`, via
# src/diag.mojo.

from std.sys import exit

from diag import log_debug


def refuse_with(module_tag: String, what: String, detail: String) -> None:
    """The standalone refusal, parameterized by the
    calling module's tag: diag first, then the REFUSAL
    line on stdout, then exit 2. Never returns."""
    _ = log_debug(module_tag + ".refusal", what + ": " + detail)
    print("REFUSAL " + module_tag + "_mojo: ", what, ": ", detail, sep="")
    exit(2)


def read_file_exact(
    module_tag: String, path: String, expected: Int
) raises -> List[UInt8]:
    """Read exactly `expected` bytes from a fixture file;
    any other readable size is the caller's named fixture
    refusal (REFUSAL line + exit 2), never a short read."""
    with open(path, "r") as f:
        var data = f.read_bytes(expected + 1)
        if len(data) != expected:
            refuse_with(
                module_tag,
                "fixture size mismatch",
                path
                + " has "
                + String(len(data))
                + " readable bytes, expected "
                + String(expected),
            )
            return data^
        return data^


def arg_value(
    module_tag: String, args: List[String], flag: String, default: String
) -> String:
    """The flag's value, or the default when the flag is
    absent. A flag in last position has no value: that
    refuses through refuse_with (cycle-3 fix G147,
    S1-29) instead of silently falling back to the
    default and running the fixture at a shape nobody
    asked for."""
    if len(args) > 0 and args[len(args) - 1] == flag:
        refuse_with(
            module_tag, "missing value", flag + " needs a value, got end of arguments"
        )
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default


def arg_int(
    module_tag: String, args: List[String], flag: String, default: String
) -> Int:
    """arg_value with the numeric validation routed through
    refuse_with(): a non-integer value is a named refusal
    with exit 2, never an unhandled Int() crash."""
    var raw = arg_value(module_tag, args, flag, default)
    try:
        return Int(raw)
    except:
        refuse_with(
            module_tag, "bad value", flag + " must be an integer, got " + raw
        )
        return 0


def arg_present(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False
