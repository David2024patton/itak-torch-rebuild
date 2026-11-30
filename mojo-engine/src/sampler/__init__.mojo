# sampler package: the full sampler family for the Mojo/MAX
# engine (Wave S1, node PL-SAMPLER). One module per piece
# (grid-and-tiles): sampler (SamplerConfig, the temperature /
# top-k / top-p distribution, and the seeded Sampler that
# picks one token per logits row). The greedy pick itself
# stays in generate.sampler, the Wave B home the golden
# stream pins; this package grows the sampled family beside
# it and reuses the spec wave's SpecRng and distribution
# construction instead of duplicating them.
