/// Session construction knobs. Every operational limit of
/// the draft session lives here as config with a default,
/// never as a compiled constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashSessionConfig {
    /// Positions the resident KV space holds. The draft's
    /// KV is position-addressed, so capacity bounds the
    /// highest position an injection may write (and the
    /// resident bytes: `capacity x (k_width + v_width) x 4`
    /// per layer; at the real file's geometry the default
    /// costs about 320 MB across the five layers). An
    /// injection reaching past it refuses by name; it is
    /// a deployment choice (context length vs. memory),
    /// not a property of the model.
    pub kv_capacity: usize,
}

impl Default for DflashSessionConfig {
    fn default() -> Self {
        DflashSessionConfig { kv_capacity: 8192 }
    }
}

/// Counters for one draft session, in the resident
/// session's accounting spirit: passes, submissions, and
/// readbacks are separate numbers so the steady state is
/// never dressed up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflashSessionStats {
    /// Injection calls served.
    pub injects: u64,
    /// Drafting (block) calls served.
    pub blocks: u64,
    /// Queue submissions carrying a pass chain.
    pub submissions: u64,
    /// Logits/fused readbacks mapped.
    pub readbacks: u64,
    /// Logit values the block forwards' readbacks carried
    /// to the host. A full block forward carries
    /// `block_size * vocab` values; the capped forward
    /// carries only its prefix, and this counter is where
    /// the difference shows.
    pub logits_values_read: u64,
    /// Positions the resident KV currently holds.
    pub committed_positions: usize,
}
