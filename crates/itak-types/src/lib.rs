//! itak-types: the shared Rust types of the iTaK Torch engine, the
//! contracts home `docs/RULES.md` names for the Rust side of the
//! seam. A definition that two engine crates must agree on bit for
//! bit lives here exactly once and is re-exported by the crates
//! that used to define it privately:
//!
//! - [`rng`]: the seeded xorshift64* generator the speculative
//!   loop (`itak-spec`) and the engine sampler (`itak-engine`)
//!   both draw from, so a seed means the same stream of draws in
//!   both places.
//!
//! Pure data and pure functions only: no model, no cache, no
//! device state lives here.

#![forbid(unsafe_code)]

pub mod rng;
