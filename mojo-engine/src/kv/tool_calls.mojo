# tool_calls.mojo - the verbatim tool_call_id cache
# (Wave H5, 2026-11-29).
#
# RAD's mechanism, adopted whole because it is small and it
# is the difference between prefix caching working and
# silently never hitting for tool-using clients: when the
# engine generates a tool call, the client sends the
# conversation back next turn, and clients commonly
# re-serialize the tool call's arguments JSON with different
# key order or spacing. A prompt rebuilt from the
# re-serialized form differs in bytes, tokenizes differently,
# and misses every prefix mechanism in the engine.
#
# So: at generation time the serve layer records the exact
# raw bytes it emitted for a tool call (any text before the
# call plus the call payload itself) under the call's id.
# At prompt rebuild, each returned tool call is looked up by
# id and the stored verbatim bytes are substituted, so the
# rebuilt prompt is byte-identical to the one the KV was
# computed from. On a miss (an id this process never
# generated, or one already evicted) the caller falls back
# to its own serialization of the returned call, exactly the
# pre-H5 behavior; the cache never invents bytes for a call
# it does not hold.
#
# Eviction is a plain FIFO at the configured cap
# (MOJO_ENGINE_PREFIX_TOOL_CACHE_MAX, default 512, RAD's
# shape): recording a new id past the cap evicts the oldest
# id. Re-recording an id the cache already holds replaces
# its bytes in place and keeps its FIFO position.
#
# Hits, misses, records, and evictions emit on the diag seam
# (phase kv.toolcache) and are counted on the struct, the
# pull-out record the tests assert on.
#
# Named refusal: prefix_zero_dimension (a non-positive cap
# at construction).

from diag import log_debug


struct ToolCallLookup(Copyable, Movable):
    """A lookup's answer: found says whether the id was
    held; payload carries the verbatim bytes when it was,
    and is empty when it was not."""

    var found: Bool
    var payload: String

    def __init__(out self, found: Bool, payload: String):
        self.found = found
        self.payload = payload


struct ToolCallCache(Copyable, Movable):
    """An id-keyed FIFO of verbatim tool-call bytes."""

    var max_entries: Int
    var ids: List[String]
    var payloads: List[String]
    var hits: Int
    var misses: Int
    var records: Int
    var evictions: Int

    def __init__(
        out self,
        max_entries: Int,
        var ids: List[String],
        var payloads: List[String],
    ):
        self.max_entries = max_entries
        self.ids = ids^
        self.payloads = payloads^
        self.hits = 0
        self.misses = 0
        self.records = 0
        self.evictions = 0

    @staticmethod
    def new(max_entries: Int) raises -> ToolCallCache:
        """Build an empty cache capped at max_entries ids.
        A non-positive cap refuses as prefix_zero_dimension."""
        if max_entries <= 0:
            var _refusal_msg_1 = (
                "prefix_zero_dimension: tool cache max_entries"
                " must be positive, got "
                + String(max_entries)
            )
            _ = log_debug("kv.toolcache", "refusing: " + _refusal_msg_1)
            raise Error(_refusal_msg_1)
        var cache = ToolCallCache(
            max_entries, List[String](), List[String]()
        )
        _ = log_debug(
            "kv.toolcache",
            "tool call cache built max_entries=" + String(max_entries),
        )
        return cache^

    def size(self) -> Int:
        return len(self.ids)

    def record(mut self, call_id: String, payload: String):
        """Store the verbatim bytes emitted for `call_id`.

        An id already held is updated in place (its FIFO
        position is kept). A new id past the cap evicts the
        oldest ids until the cache fits.
        """
        self.records += 1
        for i in range(len(self.ids)):
            if self.ids[i] == call_id:
                self.payloads[i] = payload
                _ = log_debug(
                    "kv.toolcache",
                    "tool record update id_len="
                    + String(call_id.byte_length())
                    + " bytes="
                    + String(payload.byte_length()),
                )
                return
        self.ids.append(call_id)
        self.payloads.append(payload)
        _ = log_debug(
            "kv.toolcache",
            "tool record id_len="
            + String(call_id.byte_length())
            + " bytes="
            + String(payload.byte_length())
            + " size="
            + String(len(self.ids)),
        )
        while len(self.ids) > self.max_entries:
            _ = self.ids.pop(0)
            _ = self.payloads.pop(0)
            self.evictions += 1
            _ = log_debug(
                "kv.toolcache",
                "tool evict size=" + String(len(self.ids)),
            )

    def lookup(mut self, call_id: String) -> ToolCallLookup:
        """The verbatim bytes for `call_id`, or found=False.

        A hit is the prompt builder's signal to substitute
        the stored bytes for the client's re-serialized
        form; a miss leaves the caller's own serialization
        in place.
        """
        for i in range(len(self.ids)):
            if self.ids[i] == call_id:
                self.hits += 1
                _ = log_debug(
                    "kv.toolcache",
                    "tool hit id_len="
                    + String(call_id.byte_length())
                    + " bytes="
                    + String(self.payloads[i].byte_length()),
                )
                return ToolCallLookup(True, self.payloads[i])
        self.misses += 1
        _ = log_debug(
            "kv.toolcache",
            "tool miss id_len=" + String(call_id.byte_length()),
        )
        return ToolCallLookup(False, String(""))
