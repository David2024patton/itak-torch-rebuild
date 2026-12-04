# dispatch/resolution.mojo - DispatchTable and its
# resolution: first match wins, a miss is loud, a loser
# resolves as a named alarm with the reference fallback.
# Split from dispatch/table.mojo (cycle-1 fix L166);
# table.mojo re-exports the whole dispatch surface.

from diag import log_debug

from dispatch.keys import (
    DISPATCH_FALLBACK,
    DispatchDecision,
    DispatchEntry,
    DispatchKey,
)

struct DispatchTable(Copyable, Movable):
    """An ordered list of entries; first match wins, so an
    operator table can shadow a seeded row by placing its
    row first (the parser preserves text order).

    Cycle-2 critic fix G367: resolution no longer scans
    the whole table copying every row. Construction
    indexes the entries by (site, tensor_type) buckets
    (entry indices, in table order); because matches()
    is exact equality on all five key fields, a matching
    row can only live in the key's own bucket, so the
    bucket walk is the same first-match scan, bounded to
    the rows that can match, and it reads entries by
    reference instead of copying each one. The index is
    part of the tuned-dispatch route itself: resolution
    only runs behind MOJO_ENGINE_TUNED_DISPATCH, whose
    named opt-out (0) skips it entirely."""

    var entries: List[DispatchEntry]
    var buckets: Dict[String, List[Int]]

    def __init__(out self, var entries: List[DispatchEntry]):
        self.entries = entries^
        self.buckets = Dict[String, List[Int]]()
        for i in range(len(self.entries)):
            var bucket_key = (
                self.entries[i].key.site
                + "|"
                + self.entries[i].key.tensor_type
            )
            var existing = self.buckets.get(bucket_key)
            if existing:
                var idxs = existing.value().copy()
                idxs.append(i)
                self.buckets[bucket_key] = idxs^
            else:
                var idxs = List[Int]()
                idxs.append(i)
                self.buckets[bucket_key] = idxs^

    def _bucket(self, key: DispatchKey) -> List[Int]:
        """The indices that can match key, in table order
        (empty when no row shares its site and type)."""
        var found = self.buckets.get(
            key.site + "|" + key.tensor_type
        )
        if found:
            return found.value().copy()
        return List[Int]()

    def resolve(self, key: DispatchKey) -> DispatchDecision:
        """Resolve one key. Pure: the alarm is returned, not
        printed; resolve_and_log is the emitting form.

        Cycle-1 fix L33: single-pass first-match, exactly
        what the struct docstring promises ("first match
        wins"). The old two-pass form let a selectable row
        anywhere in the table override an earlier loser
        row for the same key, so an operator row placed
        first did NOT shadow as documented. The seeded
        table's outcomes are unchanged: its loser rows
        (wave32) sit after the VDR selectable rows for
        every shared key.
        """
        var idxs = self._bucket(key)
        for n in range(len(idxs)):
            var i = idxs[n]
            if self.entries[i].key.matches(key):
                if self.entries[i].selectable:
                    return DispatchDecision(
                        True,
                        False,
                        self.entries[i].variant,
                        "",
                        self.entries[i].citation,
                    )
                return DispatchDecision(
                    False,
                    True,
                    DISPATCH_FALLBACK,
                    "dispatch_loser: "
                    + key.describe()
                    + " variant="
                    + self.entries[i].variant
                    + " is a measured loser ("
                    + self.entries[i].measured
                    + ", "
                    + self.entries[i].citation
                    + "); fallback="
                    + DISPATCH_FALLBACK,
                    self.entries[i].citation,
                )
        return DispatchDecision(
            False,
            False,
            DISPATCH_FALLBACK,
            "dispatch_miss: no tuned entry for "
            + key.describe()
            + "; fallback="
            + DISPATCH_FALLBACK,
            "",
        )

    def variant_decision(
        self, key: DispatchKey, variant: String
    ) -> DispatchDecision:
        """Resolve one key for ONE named variant: the
        answer to "what does the table say about running
        variant X here?" A selectable row for exactly that
        variant is a hit; a loser row for it is the loser
        alarm; no row for it is a miss. The flag seam uses
        this for wave32, whose question is variant-shaped,
        not key-shaped."""
        var idxs = self._bucket(key)
        for n in range(len(idxs)):
            var i = idxs[n]
            if (
                self.entries[i].key.matches(key)
                and self.entries[i].variant == variant
            ):
                if self.entries[i].selectable:
                    return DispatchDecision(
                        True,
                        False,
                        self.entries[i].variant,
                        "",
                        self.entries[i].citation,
                    )
                return DispatchDecision(
                    False,
                    True,
                    DISPATCH_FALLBACK,
                    "dispatch_loser: "
                    + key.describe()
                    + " variant="
                    + self.entries[i].variant
                    + " is a measured loser ("
                    + self.entries[i].measured
                    + ", "
                    + self.entries[i].citation
                    + "); fallback="
                    + DISPATCH_FALLBACK,
                    self.entries[i].citation,
                )
        return DispatchDecision(
            False,
            False,
            DISPATCH_FALLBACK,
            "dispatch_miss: no tuned entry for "
            + key.describe()
            + " variant="
            + variant
            + "; fallback="
            + DISPATCH_FALLBACK,
            "",
        )

    def resolve_and_log(self, key: DispatchKey) -> DispatchDecision:
        """Resolve and emit through the diag seam: a hit
        logs its selection and citation, a miss or loser
        logs its alarm line. Either way the run record can
        say which path a run actually took (the record RAD
        never keeps, per its source study)."""
        var d = self.resolve(key)
        if d.hit:
            _ = log_debug(
                "dispatch",
                "dispatch_hit: "
                + key.describe()
                + " variant="
                + d.variant
                + " ("
                + d.citation
                + ")",
            )
        else:
            _ = log_debug("dispatch", d.alarm)
        return d^

