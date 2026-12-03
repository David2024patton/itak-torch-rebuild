# runner/serve/helpers.mojo - the serve runner's small
# shared pieces: the GPU switch read and the recursive
# mkdir for the history directory.

from std.ffi import external_call
from std.memory import alloc
from std.os import getenv
from diag import debug_value_enabled, log_debug

def _use_gpu() -> Bool:
    return debug_value_enabled(getenv("MOJO_ENGINE_GPU"))


def _mkdirs(path: String):
    """Create each prefix of path with mkdir(2), ignoring
    EEXIST (17) and naming nothing: startup verifies the
    history file by appending a probe record only when the
    operator asks; the append path refuses by name."""
    var bytes = path.as_bytes()
    var i = 1
    while i <= len(bytes):
        if i == len(bytes) or bytes[i] == 47:
            var part = String(path[byte=0:i])
            var buf = alloc[UInt8](part.byte_length() + 1)
            var pb = part.as_bytes()
            for j in range(len(pb)):
                buf[j] = pb[j]
            buf[len(pb)] = UInt8(0)
            _ = external_call["mkdir", Int32](buf, Int(0o755))
            buf.free()
        i += 1
