# kv package: the KV cache for the Mojo/MAX engine.
# cache (LayerKind, the Glimmer pattern, per-layer flat f32
# key/value stores, append and visible-range reads, checkpoint
# and rewind). Wave B lane B1, 2026-11-07.
# cache_bf16 / cache_f16 / cache_fp8: the host-side
# half-precision and FP8 cache routes (narrowing codecs,
# scale side data, the same LayerKind pattern).
# prefix (Wave H5, 2026-11-29): content-hashed prefix blocks
# over the cache with per-request salt isolation, copy-on-write
# sharing, and config-capped LRU eviction. prefix_bf16 /
# prefix_f16 / prefix_fp8: the precision routes' pools, split
# out of the cache files (cycle-2 G115); the cache files
# re-export them. affinity (Wave H5):
# slot affinity scoring over token histories. tool_calls
# (Wave H5): the verbatim tool_call_id cache that keeps prefix
# hits alive across client JSON re-serialization.
