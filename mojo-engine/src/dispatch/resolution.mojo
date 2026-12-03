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
    row first (the parser preserves text order)."""

    var entries: List[DispatchEntry]

    def __init__(out self, var entries: List[DispatchEntry]):
        self.entries = entries^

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
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            if e.key.matches(key):
                if e.selectable:
                    return DispatchDecision(
                        True, False, e.variant, "", e.citation
                    )
                return DispatchDecision(
                    False,
                    True,
                    DISPATCH_FALLBACK,
                    "dispatch_loser: "
                    + key.describe()
                    + " variant="
                    + e.variant
                    + " is a measured loser ("
                    + e.measured
                    + ", "
                    + e.citation
                    + "); fallback="
                    + DISPATCH_FALLBACK,
                    e.citation,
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
        for i in range(len(self.entries)):
            var e = self.entries[i].copy()
            if e.key.matches(key) and e.variant == variant:
                if e.selectable:
                    return DispatchDecision(
                        True, False, e.variant, "", e.citation
                    )
                return DispatchDecision(
                    False,
                    True,
                    DISPATCH_FALLBACK,
                    "dispatch_loser: "
                    + key.describe()
                    + " variant="
                    + e.variant
                    + " is a measured loser ("
                    + e.measured
                    + ", "
                    + e.citation
                    + "); fallback="
                    + DISPATCH_FALLBACK,
                    e.citation,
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

