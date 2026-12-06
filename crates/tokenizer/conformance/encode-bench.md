# Byte-level BPE encode bench (critic cycle 2, G110)

Bench: `cargo run --release -p tokenizer --example encode_bench`
(best of 5 runs per corpus, this VM, shared CPU — treat the
figures as ranges, not points). Corpus: a synthetic vocabulary of
every byte-mapped single char plus an a–j merge ladder.

| Corpus | Before (string-keyed) | After (integer symbol ids) |
| --- | --- | --- |
| single 10,000-char piece | 87.8–89.7 ms | 7.6–26.4 ms |
| mixed prose, 103,500 bytes | 383.5 ms | 8.1–13.3 ms |

The old `encode_piece` cloned both strings of every adjacent pair
into a hash key on every merge pass: O(n²) lookups and O(n²)
string allocations per piece. The rewrite interns every symbol to
an integer id at construction, keys `merge_ranks` by `(u32, u32)`,
seeds a piece's symbols with one table lookup per byte, and merges
the id vector in place, no per-pair allocation. Merge semantics are unchanged (lowest-rank pair first, every occurrence merged per pass). At the landing of this rewrite the full crate suite passed and the TinyLlama SPM golden test passed with bit-identical outputs; the Glimmer byte-level conformance run was not re-run for this change, because it is not reproducible from this repo alone (see CONFORMANCE.md).
