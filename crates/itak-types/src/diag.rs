//! The diagnostic seam shared by the engine crates: one sink
//! trait for structured diagnostic events, so every crate's
//! refusals, verdicts, and lifecycle events emit through the
//! same shape and a host can route them wherever its own
//! diagnostics go.
//!
//! The trait and the dropping sink live here. Each consuming
//! crate keeps only its own stderr sink, whose line format is
//! that crate's historical operator log format and therefore
//! not shared.

/// One sink for structured diagnostic events.
pub trait Diag: Send + Sync {
    /// Record one event: a dotted name plus `key=value` detail fields.
    fn event(&self, name: &str, detail: &str);
}

/// A sink that drops every event (tests and quiet embeddings).
#[derive(Debug, Default)]
pub struct NullDiag;

impl Diag for NullDiag {
    fn event(&self, _name: &str, _detail: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A capturing sink: records every event so the test can
    /// prove the seam delivers what it is given, instead of
    /// trusting that sink wiring is present in the source.
    #[derive(Default)]
    struct Capture {
        events: Mutex<Vec<(String, String)>>,
    }

    impl Diag for Capture {
        fn event(&self, event: &str, detail: &str) {
            self.events
                .lock()
                .expect("capture lock")
                .push((event.to_string(), detail.to_string()));
        }
    }

    #[test]
    fn seam_delivers_events_to_a_sink() {
        let capture = Capture::default();
        capture.event("seam_probe", "detail=fired");
        let events = capture.events.lock().expect("capture lock");
        assert!(
            events
                .iter()
                .any(|(e, d)| e == "seam_probe" && d == "detail=fired"),
            "a sink must receive the events emitted through the seam"
        );
        drop(events);
        // The shipped dropping sink behaves: NullDiag drops silently.
        NullDiag.event("seam_probe", "detail=dropped");
    }
}
