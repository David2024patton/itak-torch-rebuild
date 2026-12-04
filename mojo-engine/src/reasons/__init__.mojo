# reasons package - the reason ledger: the engine's
# queryable record of why it refused, capped, gated, or
# slowed down (Order 2 module 2, 2026-12-04).
#
# entry.mojo owns what one entry is and the classifier
# that reads verdicts off diag seam lines; ledger.mojo
# owns the bounded store and its queries; seam.mojo owns
# the wiring (construction from config, the dispatch
# choke point, the readback dump, the one-shot path for
# early refusals). The knobs live in config/reasons.mojo
# (MOJO_ENGINE_REASON_LEDGER and
# MOJO_ENGINE_REASON_LEDGER_MAX_ENTRIES, restart-only,
# off by default).

from reasons.entry import (
    ABSENT,
    KIND_CAP,
    KIND_GATE,
    KIND_REFUSAL,
    KIND_SLOWDOWN,
    DiagFields,
    ReasonEntry,
    classify_diag,
    diag_fields,
)
from reasons.ledger import ReasonLedger
from reasons.seam import (
    ledger_from_knobs,
    print_reason_dump,
    record_dispatch_decisions,
    report_reason_oneshot,
)
