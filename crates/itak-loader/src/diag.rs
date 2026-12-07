//! Structured diagnostics for the loader bridge.
//!
//! David's rule: debugging is built into every module from birth, not
//! bolted on after a failure. This module is the crate's diagnostic
//! channel, mirroring the `gguf` crate's channel so engine logs read
//! the same across crates:
//!
//! - Enable with [`set_debug_enabled`] or the `ITAK_LOADER_DEBUG`
//!   environment variable (checked on every [`debug_enabled`] call, so
//!   a test or a long-running process can flip it at runtime).
//! - Output is structured `key=value` lines on stderr, tagged
//!   `[itak-loader][debug]`, so logs can be grepped and parsed
//!   mechanically.
//! - The events worth investigating pass through here: config loads,
//!   coverage verdicts, tensors served, and every coercion the metadata
//!   adapter had to refuse (a key that is present but holds the wrong
//!   kind of value is exactly the fact a debugging session needs, and
//!   the `Metadata` trait's `Option` return has no room to carry it).

// The error level below stays local on purpose: `FlagChannel`
// has no ungated emit, and refusals must emit with debug off, so
// the ungated error path (and its test capture) is not part of
// the migrated flag channel.

use engine_diag::FlagChannel;

/// This crate's flag channel, on the shared `engine_diag`
/// machinery: the `ITAK_LOADER_DEBUG` env twin. The configured
/// prefix is `itak-loader][debug` because `FlagChannel` wraps its
/// prefix in one pair of brackets and this crate's historical
/// debug lines carry two tags, `[itak-loader][debug]`; the
/// emitted line is unchanged.
static CHANNEL: FlagChannel = FlagChannel::new("ITAK_LOADER_DEBUG", "itak-loader][debug");

/// Turn structured debug logging on or off for the whole process.
pub fn set_debug_enabled(enabled: bool) {
    CHANNEL.set_debug_enabled(enabled);
}

/// Whether debug logging is active: the explicit flag, or
/// `ITAK_LOADER_DEBUG` present in the environment (any value other
/// than `0`).
pub fn debug_enabled() -> bool {
    CHANNEL.debug_enabled()
}

/// Emit one structured debug line if diagnostics are enabled.
///
/// `event` is a short snake_case name; `fields` are `key=value`
/// fragments the caller has already formatted. Keeping formatting at
/// the call site keeps this channel allocation-light and
/// dependency-free.
pub fn debug(event: &str, fields: &str) {
    if debug_enabled() {
        CHANNEL.emit_debug(&format!("event={event} {fields}"));
    }
}

/// Emit a structured line for a hard error, unconditionally.
/// Errors are the refusals the audit law says must be observable,
/// so unlike [`debug`] this is never gated by the debug flag: a
/// refusal that only shows when debug is on is a silent refusal.
/// Mirrors the `gguf` crate's `diag::error` contract exactly.
pub fn error(event: &str, fields: &str) {
    #[cfg(test)]
    capture(&format!("[itak-loader][error] event={event} {fields}"));
    eprintln!("[itak-loader][error] event={event} {fields}");
}

/// Test-only capture of emitted error lines, so unit tests can
/// prove a refusal actually fired its diag event instead of
/// trusting that the call is present in the source. Lines are the
/// exact formatted output; tests assert on their own event names
/// and field values, which are unique per test, so parallel tests
/// sharing this buffer cannot satisfy each other's assertions.
#[cfg(test)]
static CAPTURED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn capture(line: &str) {
    CAPTURED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(line.to_string());
}

/// The error lines captured since the process started (test builds
/// only). Callers compare a snapshot taken before the action under
/// test, or search for field values only their own test produces.
#[cfg(test)]
pub(crate) fn captured_errors() -> Vec<String> {
    CAPTURED.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_round_trips() {
        set_debug_enabled(true);
        assert!(debug_enabled());
        set_debug_enabled(false);
        // Env may still enable it in a developer shell; only assert the
        // flag store did not panic and the API is callable in both
        // states.
        let _ = debug_enabled();
    }
}
