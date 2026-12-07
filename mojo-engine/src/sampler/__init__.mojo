# sampler package: the full sampler family for the Mojo/MAX
# engine (Wave S1, node PL-SAMPLER). One module per piece
# (grid-and-tiles): sampler (SamplerConfig, the temperature /
# top-k / top-p / min-p distribution, and the seeded Sampler
# that picks one token per logits row) and upstream_gpu
# (the adoption lane's delegation to the upstream MAX
# sampler in the compiled nn package, 2026-12-01). The
# greedy pick itself stays in generate.sampler, the Wave B
# home the golden stream pins; this package grows the
# sampled family beside it and reuses the spec wave's
# SpecRng and draw (spec_sample_from) instead of
# duplicating them; the distribution construction is
# sampler.mojo's own upstream-semantics build (the spec
# walk keeps spec_distribution for its own contract).
