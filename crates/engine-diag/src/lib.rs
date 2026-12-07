//! The shared diagnostic channel for the engine's modules.
//!
//! Project law: every module ships with diagnostics from birth, and
//! every refusal emits through the diagnostic channel with its
//! reason. Before this crate existed, that channel was copy-pasted
//! per crate in two incompatible shapes: a trait sink (dflash,
//! arch-llama) and a flag-gated macro channel (attention, itak-kv).
//! Both shapes live here now, once, so the modules are
//! interchangeable at the seam and a fix to the channel lands
//! everywhere at once.
//!
//! - The trait shape: [`Diag`], with [`NullDiag`] as the silent
//!   default and [`StderrDiag`] as the local-work sink. A module
//!   holds an `Arc<dyn Diag>` and emits structured events through
//!   it; the engine process can substitute its own sink later
//!   without the module changing.
//! - The flag shape: [`FlagChannel`], a debug channel behind a
//!   runtime flag plus an environment-variable twin, for modules
//!   whose call sites emit formatted lines through a macro. Each
//!   module owns one static channel configured with its own env
//!   var name and line prefix, so the per-module surface (flag,
//!   env var, prefix) is unchanged.
//!
//! One documented exception: `torch-math` keeps its own private
//! flag channel. That crate is dependency-free by design (its
//! Cargo.toml states the intent), so it cannot take this crate as
//! a dependency; it is the single named exception to the
//! consolidation, not silent drift.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// A sink for structured diagnostic events: an event name plus a
/// short detail string. Implementations must be cheap to call on
/// hot paths or document that they are not.
pub trait Diag: Send + Sync {
    /// Record one event.
    fn event(&self, event: &str, detail: &str);
}

/// The default sink: drops every event. Use it when the engine
/// process has not wired a real sink yet; errors still propagate
/// as values, so nothing fails silently even with this sink
/// installed.
#[derive(Debug, Default)]
pub struct NullDiag;

impl Diag for NullDiag {
    fn event(&self, _event: &str, _detail: &str) {}
}

/// A sink that writes one line per event to stderr, for local runs
/// and test debugging. The line is `[{prefix}] {event}: {detail}`;
/// each module constructs it with its own prefix so lines from
/// several modules stay distinguishable in one log.
#[derive(Debug, Default)]
pub struct StderrDiag {
    /// The module name written in brackets at the start of every
    /// line (for example `"dflash"`).
    pub prefix: &'static str,
}

impl Diag for StderrDiag {
    fn event(&self, event: &str, detail: &str) {
        eprintln!("[{}] {event}: {detail}", self.prefix);
    }
}

/// The maximum number of lines a [`FlagChannel`] keeps in its
/// capture buffer. Once the buffer is full, the oldest lines are
/// dropped first, so a long-running process cannot grow it
/// without bound.
pub const CAPTURE_CAP: usize = 1024;

/// A flag-gated debug channel: the second diag shape, for modules
/// that emit formatted lines through a macro at many call sites.
///
/// One static instance per module, configured with that module's
/// environment variable name and line prefix. Debug output is off
/// by default; it turns on through [`set_debug_enabled`] or by the
/// env var being present with any value other than `0`, empty,
/// `false`, or `no` (the last two case-insensitive; checked on
/// every [`debug_enabled`] call, so a shipped binary can turn
/// the seam on with no code change).
///
/// [`set_debug_enabled`]: FlagChannel::set_debug_enabled
/// [`debug_enabled`]: FlagChannel::debug_enabled
pub struct FlagChannel {
    enabled: AtomicBool,
    env_var: &'static str,
    prefix: &'static str,
    captured: Mutex<Vec<String>>,
}

impl FlagChannel {
    /// Create a channel for one module: `env_var` is the
    /// environment variable that enables it (for example
    /// `"ATTENTION_DEBUG"`) and `prefix` is written as
    /// `[{prefix}]` at the start of every line (for example
    /// `"attention::diag"`).
    pub const fn new(env_var: &'static str, prefix: &'static str) -> Self {
        FlagChannel {
            enabled: AtomicBool::new(false),
            env_var,
            prefix,
            captured: Mutex::new(Vec::new()),
        }
    }

    /// Turn debug logging on or off at runtime.
    pub fn set_debug_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Whether debug logging is currently on: the explicit flag,
    /// or the channel's env var present in the environment (any
    /// value other than `0`, empty, `false`, or `no`, the last
    /// two case-insensitive).
    pub fn debug_enabled(&self) -> bool {
        if self.enabled.load(Ordering::Relaxed) {
            return true;
        }
        match std::env::var(self.env_var) {
            Ok(v) => {
                let v = v.to_ascii_lowercase();
                v != "0" && !v.is_empty() && v != "false" && v != "no"
            }
            Err(_) => false,
        }
    }

    /// Emit one already-formatted diagnostic line to stderr with
    /// the channel's prefix. The line is also recorded in the
    /// channel's capture buffer (see [`captured_lines`]) so tests
    /// can prove the seam fired instead of trusting that a call is
    /// present in the source. The buffer only grows while lines
    /// are emitted, which only happens when debug is on. The
    /// buffer is bounded at [`CAPTURE_CAP`] lines, oldest dropped
    /// first.
    ///
    /// [`captured_lines`]: FlagChannel::captured_lines
    pub fn emit_debug(&self, formatted: &str) {
        if !self.debug_enabled() {
            return;
        }
        let line = format!("[{}] {formatted}", self.prefix);
        let mut captured = self.captured.lock().unwrap_or_else(|p| p.into_inner());
        captured.push(line.clone());
        if captured.len() > CAPTURE_CAP {
            let excess = captured.len() - CAPTURE_CAP;
            captured.drain(..excess);
        }
        drop(captured);
        eprintln!("{line}");
    }

    /// The debug lines captured since the process started, in
    /// emission order, exactly as written to stderr.
    pub fn captured_lines(&self) -> Vec<String> {
        self.captured
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

/// The shared emission macro for flag channels: the gated,
/// formatted emit that the flag-shaped crates used to copy per
/// crate. A crate binds it to its own channel in its `diag`
/// module (for example `flag_diag!(CHANNEL; "x={x}")`), so the
/// gating and formatting body lives here, once.
#[macro_export]
macro_rules! flag_diag {
    ($channel:expr; $($arg:tt)*) => {
        if $channel.debug_enabled() {
            $channel.emit_debug(&::std::format!($($arg)*));
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    /// A capturing sink in the shape the consuming crates' seam
    /// tests use: records every event so the test can prove the
    /// seam delivers what it is given.
    #[derive(Default)]
    struct Capture {
        events: StdMutex<Vec<(String, String)>>,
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
        // The shipped sinks behave: NullDiag drops silently and
        // StderrDiag writes without panicking.
        NullDiag.event("seam_probe", "detail=dropped");
        StderrDiag { prefix: "engine-diag" }.event("seam_probe", "detail=stderr");
    }

    /// Serializes the flag-channel test: the env var is
    /// process-global, so it must not race another test using it.
    static FLAG_TEST_LOCK: StdMutex<()> = StdMutex::new(());

    #[test]
    fn flag_channel_env_twin_and_capture() {
        let _guard = FLAG_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let channel = FlagChannel::new("ENGINE_DIAG_TEST_DEBUG", "engine-diag::test");
        std::env::remove_var("ENGINE_DIAG_TEST_DEBUG");
        assert!(!channel.debug_enabled());
        std::env::set_var("ENGINE_DIAG_TEST_DEBUG", "1");
        assert!(
            channel.debug_enabled(),
            "the env twin must enable the channel"
        );
        std::env::set_var("ENGINE_DIAG_TEST_DEBUG", "0");
        assert!(!channel.debug_enabled(), "a 0 env value must not enable");
        std::env::set_var("ENGINE_DIAG_TEST_DEBUG", "false");
        assert!(!channel.debug_enabled(), "a false env value must not enable");
        std::env::set_var("ENGINE_DIAG_TEST_DEBUG", "No");
        assert!(!channel.debug_enabled(), "a no env value must not enable");
        std::env::remove_var("ENGINE_DIAG_TEST_DEBUG");
        channel.set_debug_enabled(true);
        assert!(channel.debug_enabled());
        channel.emit_debug("firing probe engine_diag_on_probe");
        channel.set_debug_enabled(false);
        let before = channel.captured_lines().len();
        channel.emit_debug("must not fire engine_diag_off_probe");
        assert_eq!(channel.captured_lines().len(), before);
        assert!(
            !channel
                .captured_lines()
                .iter()
                .any(|l| l.contains("engine_diag_off_probe")),
            "emit_debug must stay silent while debug is off"
        );
        assert!(
            channel
                .captured_lines()
                .iter()
                .any(|l| l.contains("[engine-diag::test]") && l.contains("engine_diag_on_probe")),
            "the seam must emit its prefixed line while debug is on"
        );
    }
    #[test]
    fn capture_buffer_is_bounded_oldest_dropped_first() {
        let channel = FlagChannel::new("ENGINE_DIAG_CAP_TEST_DEBUG", "engine-diag::cap");
        std::env::remove_var("ENGINE_DIAG_CAP_TEST_DEBUG");
        channel.set_debug_enabled(true);
        for i in 0..(CAPTURE_CAP + 5) {
            channel.emit_debug(&format!("cap probe line {i}"));
        }
        channel.set_debug_enabled(false);
        let lines = channel.captured_lines();
        assert_eq!(lines.len(), CAPTURE_CAP);
        assert!(
            lines.first().unwrap().contains("cap probe line 5"),
            "the oldest lines must be dropped first: first kept line is {:?}",
            lines.first()
        );
        assert!(lines.last().unwrap().contains(&format!("cap probe line {}", CAPTURE_CAP + 4)));
    }
}
