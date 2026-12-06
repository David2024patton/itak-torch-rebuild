//! FNV-1a fingerprinting of values and model files.

use super::*;

/// Word-wise FNV-1a 64: the fingerprint primitive for the
/// whole capture level. The byte stream is folded eight
/// bytes at a time: each little-endian `u64` word is XORed
/// into the state, which is then multiplied by the FNV
/// prime; a final partial word (the stream length mod 8)
/// folds byte by byte the classic way. Word folding is what
/// makes the hash affordable on a forward's logits: it costs
/// one multiply per eight bytes (measured in the bench
/// note), where the naive per-byte loop measured about 6 times slower on this VM (9.56 ms vs 1.60 ms per forward at Glimmer's vocab, bench/diag-capture-2026-11-06.md) and would have taxed every decode step. The
/// result is a function of the exact byte sequence only,
/// never of how the feeds were chunked: a staging buffer
/// holds any partial word until it completes or the stream
/// ends.
///
/// Chosen because it is stable across runs, processes, and
/// platforms (a fixed offset basis and prime over
/// little-endian words), needs no dependency, and runs over
/// a forward's logits on the CPU after the readback that
/// already happened. It is a change detector, not a
/// cryptographic hash: a collision needs the same 64-bit
/// state after the same length prefix, and any one-element change alters the state at that word and, because the multiply step is a bijection, keeps the final fingerprint different unless a later word happens to collide it back.
#[derive(Clone, Debug)]
pub struct Fnv1a64 {
    state: u64,
    pending: [u8; 8],
    pending_len: usize,
}

impl Fnv1a64 {
    /// The FNV-1a 64 offset basis.
    pub const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    /// The FNV-1a 64 prime.
    pub const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// A fresh hasher at the offset basis.
    #[must_use]
    pub fn new() -> Fnv1a64 {
        Fnv1a64 {
            state: Self::OFFSET,
            pending: [0; 8],
            pending_len: 0,
        }
    }

    fn fold_word(&mut self, word: u64) {
        self.state ^= word;
        self.state = self.state.wrapping_mul(Self::PRIME);
    }

    /// Fold raw bytes into the stream, in order. Bytes are
    /// staged until a full 8-byte word exists; the staging
    /// is what makes the fingerprint independent of feed
    /// chunk sizes.
    pub fn update_bytes(&mut self, mut bytes: &[u8]) {
        if self.pending_len > 0 {
            let take = (8 - self.pending_len).min(bytes.len());
            self.pending[self.pending_len..self.pending_len + take].copy_from_slice(&bytes[..take]);
            self.pending_len += take;
            bytes = &bytes[take..];
            if self.pending_len == 8 {
                let word = u64::from_le_bytes(self.pending);
                self.fold_word(word);
                self.pending_len = 0;
            }
        }
        if self.pending_len != 0 {
            // The feed topped a staged word up without
            // completing it: the staged bytes stay pending
            // and must not be overwritten or have their
            // length reset by the empty remainder below.
            return;
        }
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.fold_word(u64::from_le_bytes(w.try_into().expect("8-byte chunk")));
        }
        let rest = words.remainder();
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_len = rest.len();
    }

    /// Fold one `u64` as little-endian bytes.
    pub fn update_u64(&mut self, value: u64) {
        self.update_bytes(&value.to_le_bytes());
    }

    /// Fold `f32` values by their bit patterns (the
    /// little-endian `to_bits` byte stream): two runs agree
    /// bitwise or the fingerprint differs, which is exactly
    /// the comparison a wrong-data hunt needs.
    pub fn update_f32_slice(&mut self, values: &[f32]) {
        if self.pending_len == 0 {
            // Fast path: pairs of f32 are exactly one word
            // of the byte stream; fold them directly.
            let mut pairs = values.chunks_exact(2);
            for p in &mut pairs {
                self.fold_word(u64::from(p[0].to_bits()) | u64::from(p[1].to_bits()) << 32);
            }
            if let [last] = pairs.remainder() {
                self.update_bytes(&last.to_bits().to_le_bytes());
            }
        } else {
            for v in values {
                self.update_bytes(&v.to_bits().to_le_bytes());
            }
        }
    }

    /// Fold `u32` values as little-endian bytes.
    pub fn update_u32_slice(&mut self, values: &[u32]) {
        if self.pending_len == 0 {
            let mut pairs = values.chunks_exact(2);
            for p in &mut pairs {
                self.fold_word(u64::from(p[0]) | u64::from(p[1]) << 32);
            }
            if let [last] = pairs.remainder() {
                self.update_bytes(&last.to_le_bytes());
            }
        } else {
            for v in values {
                self.update_bytes(&v.to_le_bytes());
            }
        }
    }

    /// The hash of the stream as it stands: the folded words
    /// plus any staged partial word folded byte by byte.
    #[must_use]
    pub fn finish(&self) -> u64 {
        let mut state = self.state;
        for &b in &self.pending[..self.pending_len] {
            state ^= u64::from(b);
            state = state.wrapping_mul(Self::PRIME);
        }
        state
    }
}

impl Default for Fnv1a64 {
    fn default() -> Fnv1a64 {
        Fnv1a64::new()
    }
}

/// Fingerprint a slice of `f32` values: FNV-1a over the
/// element count (as `u64` LE) followed by each value's bit
/// pattern. The length prefix means a prefix of a longer
/// vector can never collide with the shorter vector itself.
#[must_use]
pub fn fingerprint_f32(values: &[f32]) -> u64 {
    let mut h = Fnv1a64::new();
    h.update_u64(values.len() as u64);
    h.update_f32_slice(values);
    h.finish()
}

/// Fingerprint a slice of `u32` values (token ids): FNV-1a
/// over the element count followed by each id's LE bytes.
#[must_use]
pub fn fingerprint_u32(values: &[u32]) -> u64 {
    let mut h = Fnv1a64::new();
    h.update_u64(values.len() as u64);
    h.update_u32_slice(values);
    h.finish()
}

/// Render a fingerprint as 16 lowercase hex digits, the form
/// every capture record and manifest carries.
#[must_use]
pub fn fingerprint_hex(hash: u64) -> String {
    format!("{hash:016x}")
}

/// The index of the largest value in `values`, lowest index
/// on an exact tie: the host twin of the device argmax rule
/// `forward_argmax` documents, so a forward's recorded argmax
/// is the token the greedy path would have picked. `None` on
/// an empty slice. NaN elements are skipped outright (the
/// device rule is that a NaN can never win), so a slice of
/// nothing but NaN also yields `None`, never index 0 by
/// default.
#[must_use]
pub fn argmax_of(values: &[f32]) -> Option<u32> {
    let mut best: Option<usize> = None;
    for (i, &v) in values.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if v > values[b] => best = Some(i),
            _ => {}
        }
    }
    best.map(|b| b as u32)
}

/// The model-file fingerprint method, stated wherever the
/// fingerprint is recorded: word-wise FNV-1a 64
/// ([`Fnv1a64`], hence the `w` in the method string) over
/// the file size as `u64` LE, then the whole file when it
/// is at most 2 MiB, else the first 1 MiB followed by the
/// last 1 MiB. Two samples at the file's two ends plus its
/// exact size catch a swapped, truncated, or re-quantized
/// file at open cost, not load cost. The file must not
/// change while it is being fingerprinted or while a run
/// uses it (the same immutability the mmap loader already
/// assumes).
pub const MODEL_FINGERPRINT_METHOD: &str =
    "fnv1a64w(size_u64le || whole_file_if_size<=2MiB_else_first_1MiB || last_1MiB)";

/// One model file as the manifest records it: where it is,
/// how big it is, and its content fingerprint under
/// [`MODEL_FINGERPRINT_METHOD`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFileInfo {
    /// The path as given (what the run was pointed at).
    pub path: String,
    /// File size in bytes, from its metadata.
    pub size_bytes: u64,
    /// The content fingerprint, 16 lowercase hex digits.
    pub fingerprint: String,
    /// The fingerprint method (always
    /// [`MODEL_FINGERPRINT_METHOD`] today; carried in the
    /// record so a future method change is visible in old
    /// manifests instead of silently incomparable).
    pub method: String,
}

/// Fingerprint the model file at `path` under
/// [`MODEL_FINGERPRINT_METHOD`], reading at most 2 MiB of it
/// however large it is.
///
/// # Errors
///
/// The underlying `io` error when the file cannot be opened,
/// stated, or read.
pub fn fingerprint_model_file(path: &Path) -> std::io::Result<ModelFileInfo> {
    use std::io::{Read, Seek, SeekFrom};
    const MIB: u64 = 1024 * 1024;
    let mut file = std::fs::File::open(path)?;
    let size = file.metadata()?.len();
    let mut h = Fnv1a64::new();
    h.update_u64(size);
    let mut chunk = vec![0u8; 64 * 1024];
    // Returns the bytes actually fed: a read that ends early (the
    // file shrank after its size was stated) must not silently
    // certify the stated size with a hash over fewer bytes.
    let mut feed = |file: &mut std::fs::File, want: u64, h: &mut Fnv1a64| -> std::io::Result<u64> {
        let mut fed = 0_u64;
        while fed < want {
            let take = (want - fed).min(chunk.len() as u64) as usize;
            let n = file.read(&mut chunk[..take])?;
            if n == 0 {
                break;
            }
            h.update_bytes(&chunk[..n]);
            fed += n as u64;
        }
        Ok(fed)
    };
    let (want, fed) = if size <= 2 * MIB {
        (size, feed(&mut file, size, &mut h)?)
    } else {
        let head = feed(&mut file, MIB, &mut h)?;
        file.seek(SeekFrom::Start(size - MIB))?;
        let tail = feed(&mut file, MIB, &mut h)?;
        (2 * MIB, head + tail)
    };
    if fed != want {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "fingerprint_short_read: {}: read {fed} of the {want} bytes the fingerprint covers (file size {size})",
                path.display()
            ),
        ));
    }
    Ok(ModelFileInfo {
        path: path.display().to_string(),
        size_bytes: size,
        fingerprint: fingerprint_hex(h.finish()),
        method: MODEL_FINGERPRINT_METHOD.to_string(),
    })
}

/// The process-wide model-file registration: the one line a
/// driving binary calls after it opens its model file, so
/// sessions built later in the same process stamp their
/// manifests with the file without the session API having to
/// grow a path parameter (a session is built from weights,
/// and weights deliberately carry no path).
static MODEL_FILE_REGISTRY: std::sync::OnceLock<Mutex<Option<ModelFileInfo>>> =
    std::sync::OnceLock::new();

fn model_file_registry() -> &'static Mutex<Option<ModelFileInfo>> {
    MODEL_FILE_REGISTRY.get_or_init(|| Mutex::new(None))
}

/// Fingerprint the file at `path` and register it as this
/// process's model file, replacing any earlier registration.
/// Returns the recorded info.
///
/// Single-model assumption: the registry is one
/// process-global slot, not a per-path map. It assumes a
/// process serves one model file. Registration is
/// last-wins by name: registering a different path replaces
/// the earlier registration, and a diag line names the
/// replacement, so a later session manifest stamps the
/// last registered file, never an earlier one.
///
/// # Errors
///
/// The `io` error from [`fingerprint_model_file`]; a failed
/// fingerprint registers nothing.
pub fn register_model_file(path: &Path) -> std::io::Result<ModelFileInfo> {
    let info = fingerprint_model_file(path)?;
    let previous = {
        let mut slot = model_file_registry()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        std::mem::replace(&mut *slot, Some(info.clone()))
    };
    if let Some(previous) = previous {
        if previous.path != info.path {
            eprintln!(
                "[wgpu-compute-diag] model file registration replaced: {} -> {} (single-model registry, last registration wins)",
                previous.path, info.path
            );
        }
    }
    Ok(info)
}

/// The registered model file, when a binary registered one.
#[must_use]
pub fn registered_model_file() -> Option<ModelFileInfo> {
    model_file_registry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_f32_is_stable_and_matches_its_golden_values() {
        // The format is pinned byte for byte: FNV-1a 64 over
        // the element count (u64 LE) then each f32's bits
        // (LE). These goldens were computed independently of
        // the implementation; if a future edit changes the
        // hash input shape, this test is where it shows, and
        // every stored capture record's comparability is the
        // reason it must not change silently.
        assert_eq!(fingerprint_hex(fingerprint_f32(&[])), "af63bd4c8601b7df");
        assert_eq!(fingerprint_hex(fingerprint_f32(&[1.0])), "d9c063aea94e0421");
        assert_eq!(
            fingerprint_hex(fingerprint_u32(&[201_818])),
            "c3bd5d17f5820309"
        );
        // Stability: the same values hash the same, every time.
        let values: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5 - 17.25).collect();
        assert_eq!(fingerprint_f32(&values), fingerprint_f32(&values.clone()));
        assert_eq!(fingerprint_u32(&[1, 2, 3]), fingerprint_u32(&[1, 2, 3]));
    }
    #[test]
    fn fingerprint_changes_with_any_one_element() {
        let base: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let want = fingerprint_f32(&base);
        // One element changed in value.
        let mut changed = base.clone();
        changed[200] += 1.0;
        assert_ne!(fingerprint_f32(&changed), want);
        // One element changed by a single bit (a denormal
        // step): bitwise comparison is the contract.
        let mut bit = base.clone();
        bit[7] = f32::from_bits(bit[7].to_bits() + 1);
        assert_ne!(fingerprint_f32(&bit), want);
        // A strict prefix never collides with the whole: the
        // length is part of the hash input.
        assert_ne!(fingerprint_f32(&base[..255]), want);
        // Same for token ids.
        let ids: Vec<u32> = (0..64).collect();
        let mut ids_changed = ids.clone();
        ids_changed[63] = 999;
        assert_ne!(fingerprint_u32(&ids_changed), fingerprint_u32(&ids));
    }
    #[test]
    fn fingerprint_does_not_depend_on_feed_chunking() {
        // The hash is a function of the byte sequence, not of
        // how the feeds were split: odd-sized byte feeds,
        // split slice feeds (including across the pair fast
        // path's boundary), and one whole feed all agree.
        let values: Vec<f32> = (0..1025).map(|i| i as f32 * 0.25 - 3.0).collect();
        let whole = fingerprint_f32(&values);
        let mut split = Fnv1a64::new();
        split.update_u64(values.len() as u64);
        split.update_f32_slice(&values[..333]);
        split.update_f32_slice(&values[333..]);
        assert_eq!(split.finish(), whole);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in &values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let mut bytewise = Fnv1a64::new();
        for chunk in bytes.chunks(7) {
            bytewise.update_bytes(chunk);
        }
        assert_eq!(bytewise.finish(), whole);
        // The same property for token ids.
        let ids: Vec<u32> = (0..777).map(|i| i * 31 + 5).collect();
        let mut split_ids = Fnv1a64::new();
        split_ids.update_u64(ids.len() as u64);
        split_ids.update_u32_slice(&ids[..100]);
        split_ids.update_u32_slice(&ids[100..]);
        assert_eq!(split_ids.finish(), fingerprint_u32(&ids));
    }
    #[test]
    fn fingerprint_chunking_property_all_small_splits() {
        let bytes: Vec<u8> = (0..257u32).map(|i| (i * 37 + 11) as u8).collect();
        let mut whole = Fnv1a64::new();
        whole.update_bytes(&bytes);
        let want = whole.finish();
        for split in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 13] {
            let mut h = Fnv1a64::new();
            for chunk in bytes.chunks(split) {
                h.update_bytes(chunk);
            }
            assert_eq!(h.finish(), want, "split {split}");
        }
        // Mixed small feeds, including feeds smaller than
        // the gap to the next word boundary.
        let mut h = Fnv1a64::new();
        let mut rest = &bytes[..];
        for size in [1usize, 2, 3, 5, 6, 1, 3, 2, 6, 5, 4, 7].iter().cycle() {
            if rest.is_empty() { break; }
            let take = (*size).min(rest.len());
            h.update_bytes(&rest[..take]);
            rest = &rest[take..];
        }
        assert_eq!(h.finish(), want, "mixed small feeds");
    }
    #[test]
    fn argmax_picks_the_max_at_the_lowest_index() {
        assert_eq!(argmax_of(&[]), None);
        assert_eq!(argmax_of(&[3.0]), Some(0));
        assert_eq!(argmax_of(&[1.0, 9.0, 9.0, 2.0]), Some(1));
        assert_eq!(argmax_of(&[-5.0, -1.0, -9.0]), Some(1));
        // NaN can never win: skipped wherever it sits, and an
        // all-NaN slice has no winner at all.
        assert_eq!(argmax_of(&[f32::NAN, 1.0, 0.5]), Some(1));
        assert_eq!(argmax_of(&[2.0, f32::NAN, 1.0]), Some(0));
        assert_eq!(argmax_of(&[f32::NAN, f32::NAN]), None);
        assert_eq!(argmax_of(&[f32::NAN]), None);
    }
    #[test]
    fn model_file_fingerprint_samples_head_and_tail() {
        let dir =
            std::env::temp_dir().join(format!("wgpu-compute-diag-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        // Small file: hashed whole.
        let small = dir.join("small.gguf");
        std::fs::write(&small, b"GGUF fake but deterministic contents").expect("write small");
        let a = fingerprint_model_file(&small).expect("fingerprint small");
        let b = fingerprint_model_file(&small).expect("fingerprint small again");
        assert_eq!(a, b, "the same file fingerprints the same");
        assert_eq!(a.size_bytes, 36);
        assert_eq!(a.method, MODEL_FINGERPRINT_METHOD);
        std::fs::write(&small, b"GGUF fake but deterministic contentX").expect("rewrite small");
        let c = fingerprint_model_file(&small).expect("fingerprint changed small");
        assert_ne!(a.fingerprint, c.fingerprint);
        // Large file (> 2 MiB): only the size and the first
        // and last 1 MiB are read. A byte in the unsampled
        // middle cannot move the fingerprint (that is the
        // stated method, pinned here so nobody mistakes it
        // for a whole-file hash); bytes in either sample can.
        let mib = 1024 * 1024usize;
        let big = dir.join("big.gguf");
        let mut bytes = vec![7u8; 2 * mib + 12_345];
        bytes[0] = 1;
        std::fs::write(&big, &bytes).expect("write big");
        let base = fingerprint_model_file(&big).expect("fingerprint big");
        assert_eq!(base.size_bytes, (2 * mib + 12_345) as u64);
        bytes[mib + 100] = 9; // the gap between head and tail samples
        std::fs::write(&big, &bytes).expect("rewrite big middle");
        let middle = fingerprint_model_file(&big).expect("fingerprint big middle");
        assert_eq!(base.fingerprint, middle.fingerprint);
        let tail_idx = bytes.len() - 10;
        bytes[tail_idx] = 9; // inside the tail sample
        std::fs::write(&big, &bytes).expect("rewrite big tail");
        let tail = fingerprint_model_file(&big).expect("fingerprint big tail");
        assert_ne!(base.fingerprint, tail.fingerprint);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn model_file_registry_is_last_wins_single_model() {
        let dir =
            std::env::temp_dir().join(format!("wgpu-compute-diag-registry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let first = dir.join("first.gguf");
        let second = dir.join("second.gguf");
        std::fs::write(&first, b"first model file contents").expect("write first");
        std::fs::write(&second, b"second model file contents, different").expect("write second");
        let first_info = register_model_file(&first).expect("register first");
        assert_eq!(registered_model_file(), Some(first_info));
        let second_info = register_model_file(&second).expect("register second");
        assert_eq!(
            registered_model_file(),
            Some(second_info),
            "the single-model registry is last-wins: the second registration replaces the first"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
