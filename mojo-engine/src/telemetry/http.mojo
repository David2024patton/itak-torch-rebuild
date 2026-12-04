# telemetry/http.mojo - the exporter's transport: one
# HTTP/1.1 POST over a libc socket, in the serve layer's
# FFI idiom (src/serve/socket.mojo is the in-tree
# precedent for every call shape here).
#
# FAILURE DISCIPLINE (the module's whole contract):
# nothing in this file raises, ever. Every failure comes
# back as a PostResult with a named reason, and the
# exporter drops the batch and moves on: telemetry must
# never break, hang, or slow the engine it watches. The
# connect runs non-blocking against a poll deadline, and
# the socket carries send/receive timeouts; the receive
# stage is bounded by a single deadline (cycle-2 fix
# G291): the whole stage costs at most the configured
# timeout, not one timeout per recv call. Sends use
# MSG_NOSIGNAL so a collector that hangs up cannot kill
# the engine with SIGPIPE.
#
# Scope, stated plainly: plain http only (our collector
# is a loopback/private address on our own servers; an
# https endpoint parses but posts fail by name,
# telemetry_http_tls_unsupported, until a TLS transport
# exists). Hosts are dotted quads or localhost; other
# names fail by name (telemetry_http_bad_host) rather
# than pulling in a resolver.

from std.ffi import external_call
from std.memory import alloc
from std.time import perf_counter_ns

comptime _AF_INET = 2
comptime _SOCK_STREAM = 1
comptime _SOL_SOCKET = 1
comptime _SO_RCVTIMEO = 20
comptime _SO_SNDTIMEO = 21
comptime _MSG_NOSIGNAL = 0x4000
comptime _RECV_CAP = 8192
comptime _F_GETFL = 3
comptime _F_SETFL = 4
comptime _O_NONBLOCK = 0x800
comptime _POLLOUT = 0x4
comptime _SO_ERROR = 4


struct Endpoint(Copyable, Movable):
    """A parsed base URL: where to connect, and the path
    prefix the OTLP traces path hangs under."""

    var octets: List[Int]
    var port: Int
    var host_text: String
    var base_path: String
    var tls: Bool

    def __init__(
        out self,
        var octets: List[Int],
        port: Int,
        host_text: String,
        base_path: String,
        tls: Bool,
    ):
        self.octets = octets^
        self.port = port
        self.host_text = host_text
        self.base_path = base_path
        self.tls = tls


struct PostResult(Copyable, Movable):
    """The outcome of one POST: ok only on a 2xx status.
    reason is "" when ok, else the named failure."""

    var ok: Bool
    var status: Int
    var reason: String

    def __init__(out self, ok: Bool, status: Int, reason: String):
        self.ok = ok
        self.status = status
        self.reason = reason


def _parse_octets(host: String) -> Optional[List[Int]]:
    """A dotted quad as four octet values, or None for
    anything else (localhost is mapped by the caller)."""
    var parts = host.split(".")
    if len(parts) != 4:
        return Optional[List[Int]](None)
    var octets = List[Int]()
    for i in range(4):
        var p = String(parts[i])
        if p == "" or p.byte_length() > 3:
            return Optional[List[Int]](None)
        var v: Int
        try:
            v = Int(p)
        except:
            return Optional[List[Int]](None)
        if v < 0 or v > 255:
            return Optional[List[Int]](None)
        octets.append(v)
    return Optional[List[Int]](octets^)


def parse_endpoint(url: String) -> Optional[Endpoint]:
    """Parse an http(s) base URL into an Endpoint, or
    None when the shape cannot be posted to (the caller
    names the drop telemetry_http_bad_endpoint). A
    trailing slash on the path is trimmed so the traces
    path joins cleanly."""
    var tls = False
    var rest: String
    if url.startswith("http://"):
        rest = String(url[byte=7 : url.byte_length()])
    elif url.startswith("https://"):
        tls = True
        rest = String(url[byte=8 : url.byte_length()])
    else:
        return Optional[Endpoint](None)
    var slash = rest.find("/")
    var authority: String
    var base_path = String("")
    if slash < 0:
        authority = rest
    else:
        authority = String(rest[byte=0:slash])
        base_path = String(rest[byte=slash : rest.byte_length()])
        while base_path.endswith("/") and base_path.byte_length() > 0:
            var trimmed = String(
                base_path[byte=0 : base_path.byte_length() - 1]
            )
            base_path = trimmed
    if authority == "":
        return Optional[Endpoint](None)
    var host = authority
    var port = 80
    var colon = authority.find(":")
    if colon >= 0:
        host = String(authority[byte=0:colon])
        var port_text = String(
            authority[byte=colon + 1 : authority.byte_length()]
        )
        try:
            port = Int(port_text)
        except:
            return Optional[Endpoint](None)
        if port <= 0 or port > 65535:
            return Optional[Endpoint](None)
    var octets: List[Int]
    if host == "localhost":
        octets = List[Int]()
        octets.append(127)
        octets.append(0)
        octets.append(0)
        octets.append(1)
    else:
        var parsed = _parse_octets(host)
        if not parsed:
            return Optional[Endpoint](None)
        octets = parsed.value().copy()
    return Optional[Endpoint](
        Endpoint(octets^, port, host, base_path, tls)
    )


def _status_of(response: String) -> Int:
    """The status code from an HTTP response's first
    line ("HTTP/1.1 200 OK"), or 0 when the response is
    not shaped like one."""
    var sp = response.find(" ")
    if sp < 0:
        return 0
    var rest = String(response[byte=sp + 1 : response.byte_length()])
    var sp2 = rest.find(" ")
    var code_text: String
    if sp2 < 0:
        code_text = String(rest[byte=0:3])
    else:
        code_text = String(rest[byte=0:sp2])
    try:
        return Int(code_text)
    except:
        return 0


def post_json(base_url: String, body: String, timeout_ms: Int) -> PostResult:
    """POST body to the base URL's traces path
    (<base>/v1/traces) and report the outcome. Never
    raises; see the header for the failure discipline.
    The response is read only far enough to know its
    status (the collector's answer carries nothing the
    engine acts on)."""
    var parsed = parse_endpoint(base_url)
    if not parsed:
        return PostResult(False, 0, "telemetry_http_bad_endpoint")
    var ep = parsed.value().copy()
    if ep.tls:
        return PostResult(False, 0, "telemetry_http_tls_unsupported")
    var path = ep.base_path + "/v1/traces"

    var fd = external_call["socket", Int32](
        Int32(_AF_INET), Int32(_SOCK_STREAM), Int32(0)
    )
    if fd < 0:
        return PostResult(False, 0, "telemetry_http_socket")
    # sockaddr_in: family u16, port u16 (network order),
    # addr u32 (network order), 8 zero bytes (serve's
    # construction, mirrored).
    var addr = alloc[UInt8](16)
    for i in range(16):
        addr[i] = UInt8(0)
    addr[0] = UInt8(_AF_INET)
    addr[1] = UInt8(0)
    addr[2] = UInt8((ep.port >> 8) & 0xFF)
    addr[3] = UInt8(ep.port & 0xFF)
    for i in range(4):
        addr[4 + i] = UInt8(ep.octets[i])
    # Connect with a deadline (cycle-1 fix T2): a plain
    # blocking connect() is NOT bounded by SO_RCVTIMEO /
    # SO_SNDTIMEO, so a blackhole endpoint (SYN silently
    # dropped) could hang the exporter for the kernel's
    # full connect timeout, breaking the header's
    # at-most-the-configured-timeout contract. Run the
    # connect non-blocking: on the in-progress outcome,
    # poll for writability up to timeout_ms, then read
    # the outcome from SO_ERROR. Deadline expiry is its
    # own named result, telemetry_http_connect_timeout.
    var flags = external_call["fcntl", Int32](fd, Int32(_F_GETFL), Int32(0))
    _ = external_call["fcntl", Int32](
        fd, Int32(_F_SETFL), Int32(Int(flags) | _O_NONBLOCK)
    )
    var cr = external_call["connect", Int32](fd, addr, Int32(16))
    addr.free()
    if cr != 0:
        # pollfd: fd i32, events i16, revents i16.
        var pfd = alloc[UInt8](8)
        for i in range(8):
            pfd[i] = UInt8(0)
        pfd[0] = UInt8(Int(fd) & 0xFF)
        pfd[1] = UInt8((Int(fd) >> 8) & 0xFF)
        pfd[2] = UInt8((Int(fd) >> 16) & 0xFF)
        pfd[3] = UInt8((Int(fd) >> 24) & 0xFF)
        pfd[4] = UInt8(_POLLOUT & 0xFF)
        pfd[5] = UInt8((_POLLOUT >> 8) & 0xFF)
        var pr = external_call["poll", Int32](pfd, Int(1), Int32(timeout_ms))
        var revents = Int(pfd[6]) | (Int(pfd[7]) << 8)
        pfd.free()
        if pr == 0:
            _ = external_call["close", Int32](fd)
            return PostResult(False, 0, "telemetry_http_connect_timeout")
        if pr < 0 or revents == 0:
            _ = external_call["close", Int32](fd)
            return PostResult(False, 0, "telemetry_http_connect")
        var so_error = alloc[Int32](1)
        var optlen = alloc[Int32](1)
        so_error[0] = Int32(0)
        optlen[0] = Int32(4)
        var grc = external_call["getsockopt", Int32](
            fd,
            Int32(_SOL_SOCKET),
            Int32(_SO_ERROR),
            so_error,
            optlen,
        )
        # Cycle-2 fix G448: a failed getsockopt leaves the
        # SO_ERROR buffer at its zero initialization, which
        # reads as "no error" - check the call's return and
        # treat failure as a failed connect (the exporter
        # records the drop from the returned reason), never
        # as a live connection.
        if grc != 0:
            so_error.free()
            optlen.free()
            _ = external_call["close", Int32](fd)
            return PostResult(False, 0, "telemetry_http_connect")
        var connect_failed = so_error[0] != 0
        so_error.free()
        optlen.free()
        if connect_failed:
            _ = external_call["close", Int32](fd)
            return PostResult(False, 0, "telemetry_http_connect")
    # Back to blocking for the send/recv stages, whose
    # timeouts are the SO_RCVTIMEO / SO_SNDTIMEO pair set
    # below.
    _ = external_call["fcntl", Int32](fd, Int32(_F_SETFL), flags)
    # Timeouts: struct timeval is two i64 lanes.
    var tv = alloc[Int64](2)
    tv[0] = Int64(timeout_ms // 1000)
    tv[1] = Int64((timeout_ms % 1000) * 1000)
    _ = external_call["setsockopt", Int32](
        fd, Int32(_SOL_SOCKET), Int32(_SO_RCVTIMEO), tv, Int32(16)
    )
    _ = external_call["setsockopt", Int32](
        fd, Int32(_SOL_SOCKET), Int32(_SO_SNDTIMEO), tv, Int32(16)
    )
    tv.free()

    var request = String("POST ") + path + " HTTP/1.1\r\n"
    request += "Host: " + ep.host_text + ":" + String(ep.port) + "\r\n"
    request += "Content-Type: application/json\r\n"
    request += "Content-Length: " + String(body.byte_length()) + "\r\n"
    request += "Connection: close\r\n\r\n"
    request += body
    var bytes = request.as_bytes()
    var wire = alloc[UInt8](len(bytes))
    for i in range(len(bytes)):
        wire[i] = bytes[i]
    var sent_total = 0
    var send_failed = False
    while sent_total < len(bytes):
        var n = external_call["send", Int](
            fd,
            wire + sent_total,
            Int(len(bytes) - sent_total),
            Int32(_MSG_NOSIGNAL),
        )
        if n <= 0:
            send_failed = True
            break
        sent_total += Int(n)
    wire.free()
    if send_failed:
        _ = external_call["close", Int32](fd)
        return PostResult(False, 0, "telemetry_http_send")

    # The status line is ASCII; collect bytes and widen
    # them one codepoint at a time (the byte_level
    # module's widening idiom, mirrored for ASCII).
    var response = String("")
    var buf = alloc[UInt8](_RECV_CAP)
    var received = 0
    # Cycle-2 fix G291: SO_RCVTIMEO bounds each recv call,
    # not the loop - a collector dripping one byte just
    # under the timeout per call could hold this stage for
    # ~_RECV_CAP timeouts. Bound the whole stage by one
    # deadline and ask only for the bytes still wanted.
    var deadline = perf_counter_ns() + timeout_ms * 1_000_000
    while received < _RECV_CAP:
        if perf_counter_ns() > deadline:
            buf.free()
            _ = external_call["close", Int32](fd)
            return PostResult(False, 0, "telemetry_http_recv_timeout")
        var n = external_call["recv", Int](
            fd, buf, Int(_RECV_CAP - received), Int32(0)
        )
        if n <= 0:
            break
        received += Int(n)
        for i in range(Int(n)):
            var b = Int(buf[i])
            if b < 128:
                response += String(Codepoint.from_u32(UInt32(b)).value())
    buf.free()
    _ = external_call["close", Int32](fd)
    var status = _status_of(response)
    if status == 0:
        return PostResult(False, 0, "telemetry_http_no_response")
    if status < 200 or status >= 300:
        return PostResult(False, status, "telemetry_http_status")
    return PostResult(True, status, "")
