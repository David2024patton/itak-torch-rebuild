# reasons/ledger.mojo - the ReasonLedger: the bounded,
# queryable store every recorded reason lands in.
#
# WHAT IT IS. The diag seam (src/diag.mojo) has always
# been the engine's single throat for named events, and
# every refusal, overage, and verdict already emits
# through it. But the seam is a stream: when a run ends,
# the answer to "why did it slow down, why did it
# refuse" is scattered across the whole log. The ledger
# is the record the stream never kept: one bounded store
# per process, in run order, queryable by module, by
# kind, and by the governing limit or switch, and
# dumpable as plain lines at the end of a run.
#
# SHAPE. The telemetry sink's shape, deliberately (the
# tree's one precedent for a process-lifetime record
# keeper): a struct the runners construct once from the
# loaded config and thread to the choke points, because
# Mojo 1.2 has no mutable module globals (the exporter
# header records that finding). The ledger imports
# nothing from config: it is built from two plain values
# (enabled, max_entries), so the seam glue in
# reasons/seam.mojo owns the config read.
#
# FAILURE DISCIPLINE. The ledger never breaks the run
# it describes: no method raises, and when the switch
# is off (the default) every record call returns at
# once, nothing is held, and engine behavior and
# outputs are identical to a build without the module.
#
# MIRRORING. Every recorded entry is also written to
# the diag seam as a reasons line, so nothing exists
# only in the ledger: with the seam on, the stream
# shows each entry as it lands; with the seam off, the
# ledger still holds them for the run-end dump.
#
# THE BOUND. The store holds at most max_entries
# entries (from config, never a compiled constant).
# Past the bound the oldest entries are evicted, and
# the eviction is itself on the record: dropped_count()
# reports how many, and the dump's header line states
# the recorded and dropped totals, so a truncated
# ledger never reads as a complete one.

from diag import log_debug
from telemetry.span import now_unix_ns

from reasons.entry import (
    KIND_GATE,
    KIND_REFUSAL,
    DiagFields,
    ReasonEntry,
    classify_diag,
    diag_fields,
)


struct ReasonLedger(Copyable, Movable, Sized):
    """The store. Construct from the configured switch
    and bound; disabled (enabled=False) is the standing
    default and a pure no-op."""

    var enabled: Bool
    var max_entries: Int
    var entries: List[ReasonEntry]
    var recorded_count: Int
    var dropped_count: Int
    var _next_seq: Int

    def __init__(out self, enabled: Bool, max_entries: Int):
        self.enabled = enabled
        self.max_entries = max_entries
        self.entries = List[ReasonEntry]()
        self.recorded_count = 0
        self.dropped_count = 0
        self._next_seq = 1
        if self.enabled:
            _ = log_debug(
                "reasons",
                "ledger_started max_entries=" + String(max_entries),
            )
        else:
            _ = log_debug(
                "reasons", "ledger_disabled reason=switch_off"
            )

    def __len__(self) -> Int:
        return len(self.entries)

    def record(
        mut self,
        module: String,
        kind: String,
        reason: String,
        limit_name: String = "",
        configured: String = "",
        observed: String = "",
    ):
        """Record one reason with the fields the caller
        knows. A field passed empty is recorded ABSENT,
        never filled in. Never raises; a disabled ledger
        records nothing."""
        if not self.enabled:
            return
        var entry = ReasonEntry(
            self._next_seq,
            now_unix_ns(),
            module,
            kind,
            limit_name,
            limit_name != "",
            configured,
            configured != "",
            observed,
            observed != "",
            reason,
        )
        self._next_seq += 1
        self.recorded_count += 1
        self.entries.append(entry.copy())
        while len(self.entries) > self.max_entries:
            _ = self.entries.pop(0)
            self.dropped_count += 1
        _ = log_debug("reasons", entry.plain_line())

    def record_refusal(mut self, module: String, error_text: String):
        """Record one named refusal (the choke-point
        shape: a module name and the refusal's own
        text)."""
        self.record(module, KIND_REFUSAL, error_text)

    def record_diag(mut self, phase: String, msg: String) -> Bool:
        """The seam tap: record one diag emission (the
        exact pair log_debug takes) when it carries a
        verdict. Returns True when an entry landed.
        The module is the emission's phase; the fields
        are the ones the line itself states (see
        reasons/entry.mojo); the reason text is the
        line verbatim."""
        if not self.enabled:
            return False
        var kind = classify_diag(phase, msg)
        if kind == "":
            return False
        var fields = diag_fields(msg)
        self.record(
            phase,
            kind,
            msg,
            fields.limit_name,
            fields.configured,
            fields.observed,
        )
        return True

    def entries_by_module(self, module: String) -> List[ReasonEntry]:
        """Every held entry recorded by one module, in
        run order."""
        var out = List[ReasonEntry]()
        for i in range(len(self.entries)):
            if self.entries[i].module == module:
                out.append(self.entries[i].copy())
        return out^

    def entries_by_kind(self, kind: String) -> List[ReasonEntry]:
        """Every held entry of one kind (refusal, cap,
        gate, slowdown), in run order."""
        var out = List[ReasonEntry]()
        for i in range(len(self.entries)):
            if self.entries[i].kind == kind:
                out.append(self.entries[i].copy())
        return out^

    def entries_by_switch(self, limit_name: String) -> List[ReasonEntry]:
        """Every held entry governed by one limit or
        switch, named exactly as the entry records it
        (a MOJO_ENGINE_* env name, or a stated cap)."""
        var out = List[ReasonEntry]()
        for i in range(len(self.entries)):
            if self.entries[i].has_limit and (
                self.entries[i].limit_name == limit_name
            ):
                out.append(self.entries[i].copy())
        return out^

    def dump_lines(self) -> List[String]:
        """The whole held ledger as plain lines: a
        header stating the recorded and dropped totals
        (so an evicted ledger never reads as complete),
        then one plain line per entry in run order."""
        var lines = List[String]()
        lines.append(
            "reason_ledger entries="
            + String(len(self.entries))
            + " recorded="
            + String(self.recorded_count)
            + " dropped="
            + String(self.dropped_count)
            + " max_entries="
            + String(self.max_entries)
        )
        for i in range(len(self.entries)):
            lines.append(self.entries[i].plain_line())
        return lines^
