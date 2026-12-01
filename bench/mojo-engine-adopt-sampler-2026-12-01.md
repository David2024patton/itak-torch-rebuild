# Adoption lane 1: the sampler (upstream MAX nn.sampling)

Date: 2026-12-01. Lane: lane/adopt-sampler, base 0e1f40e.
Order: David Patton, 2026-12-01 08:36 EST ("there's no
sense in rebuilding the wheel"): adopt the upstream MAX
kernel packages instead of hand-maintaining duplicates.
This lane is the sampler (ingest report row 15).

Commits (not pushed; the coordinator lands):
- c1d130e adopt: upstream MAX nn.sampling delegation + min_p knob
- 5869a15 adopt: align host sampler distribution to upstream cutoff semantics
- 5bef42c adopt: free-run leg opens a fresh model (window fix 1)
- 76863b8 adopt: delegated golden proof walks in separate model scopes (window fix 2)
- (this filing)

## What was adopted, and how

Upstream: modular/modular at 0308bd254f, package
nn.sampling in the pinned MAX 26.7.0 install (compiled
.mojoc, Apache 2.0 with LLVM exceptions). Imported, never
copied: no upstream source text is in this repo; the only
new code touching it is the calling-convention glue in
mojo-engine/src/sampler/upstream_gpu.mojo.

Entry points used (submodule-verified against the
installed package; the top-level nn.sampling re-export
dispatches to nn.sampling.topk_fi):
- topk_topp_masked_probs: device masked distribution
  (temperature / top-k / top-p fused). It has NO min-p
  parameter upstream; the glue refuses min-p rows and
  greedy configs there by name
  (sampler_upstream_minp_unsupported,
  sampler_upstream_greedy_distribution) instead of
  silently dropping a filter.
- topk_topp_sampling_from_prob[from_logits=True]:
  device pick with temperature, top-k, top-p, and min-p
  all fused, upstream's own seeded RNG (seed tensor +
  caller-advanced offset). Greedy delegates as top_k 1,
  which upstream defines as the row's first argmax
  whatever the temperature.

The engine's sampler interface is unchanged for its
callers: generate / generate_device sampled twins and
the spec sessions still consume sampler.sampler's
Sampler / SamplerConfig / sampler_distribution, and the
spec walk keeps its own spec_distribution (the
speculative contract, a Rust twin) untouched. The host
sampler stays the CPU path (the overflow fallback the
build rules require); the upstream entries are GPU host
launchers and have no CPU form, so delegation lives
beside the host path in its own module, one row at a
time, allocating its buffers per call. Buffer pooling
for a future device-resident decode loop is named
future work, not claimed here.

## min_p: the new knob

End to end, defaulting to off so today's behavior is
unchanged unless set:
- config: MOJO_ENGINE_SAMPLE_MIN_P (config/sampler
  .mojo: DEFAULT_SAMPLE_MIN_P 0.0, parse_sample_min_p
  refusing outside [0, 1] by env-var name), SamplerKnobs
  .min_p, load_sampler wiring, config probe line
  sample_min_p, probe legs in probe_config_sampler.sh.
- sampler: SamplerConfig.min_p appended AFTER seed (all
  existing positional constructions unchanged), validated
  as sampler_bad_min_p; runner wiring passes it through.
- semantics (upstream's): keep tokens whose probability
  is at least min_p times the row's maximum probability,
  applied as a mask before the cutoff predicates, with
  the top-p budget still computed from the unmasked
  total (the interaction the upstream fuzz corpus
  caught).

## The semantics alignment the window forced (5869a15)

Window run 1 (staged c1d130e) failed its agreement leg
by name: host vs upstream masked distributions differed
by 0.015057617 at d=8192 and 0.015360501 at d=200064 on
a combined top_k 64 + top_p 0.95 row. Root cause: the
pre-adoption host composition compacted top-k first and
renormalized, then ran the nucleus over the compacted
row; upstream's predicates are conjunctive over the
full row with a single renormalization by the kept
mass. sampler_distribution now implements upstream's
reference semantics directly (Float64 weights, min-p
mask in weight space, per-tie-group cutoff: a token
survives iff strictly-greater count < top_k AND
strictly-greater mass <= top_p * unmasked total). Two
host tests pin the conjunctive combined case and the
tie-group rule. After the alignment the same legs agree
to float precision (below).

## Proof

CPU first (this VM), then GPU (card window), per the
standing test pattern.

CPU (host suite, final tree):
- tests/test_sampler.mojo: 20/20, including greedy
  identity against greedy_argmax (the pre-swap rule) on
  plain / tied / negative rows, greedy draws nothing,
  and distribution agreement at the upstream fuzz
  corpus shapes (topk_topp_sampling_dist family:
  d=3 temp 0.5 min_p 0.149 top_p 0.951 collapses to the
  argmax one-hot; the min-p/top-p interaction shape
  renormalizes by the masked kept mass to
  [0.731059, 0.268941]; d=4 min_p 0.1 shape
  [0.665241, 0.244728, 0.090031, 0]).
- Full host suite: run_tests: PASS, 534/534 tests
  (base 528 + 6 new), log
  ~/workspace/lanes/adopt-sampler-suite3.log on the
  authoring VM. Note: the suite must be invoked with
  pixi on PATH (env PATH=$HOME/mojo-probe/bin:$PATH
  pixi run ./tests/run_tests.sh); without it, the
  settings probe's clean-env legs cannot find the
  toolchain and leg A fails spuriously (reproduced and
  root-caused in this lane; the probe passes under the
  correct invocation on this tree).

GPU (card window, RX 7900 XTX gfx1100, staged 76863b8
by git archive, sha256 verified; driver
~/workspace/lanes/card-window-adopt-sampler/
run_window_sampler.sh; window dir on the server
~/gpu-adopt-sampler-window-2026-12-01):
- Base golden gate (pre-swap path, same window):
  TEACHER_FORCED_GPU 8/8, total_ms=408.
- Upstream kernel proof (server_proof_sampler_upstream):
  UPSTREAM_MASKED_AGREE 1: max abs diff vs the host
  distribution 0.0 at d=4, 1.8626451e-09 at d=8192,
  9.313226e-10 at d=200064 (temp 0.8, top_k 64,
  top_p 0.95 on the two large rows).
  UPSTREAM_GREEDY_IDENTICAL 1: delegated greedy picks
  equal greedy_argmax on all rows including an LCG row
  at the Glimmer vocab width 202048 (want=got=11452).
  UPSTREAM_SAMPLE_SUPPORT 1: top_k 2 picks stay in
  {0, 1} over 16 offsets; the min_p corpus row picks
  only the argmax over 16 offsets.
- Delegated golden gate (server_proof_sampler_upstream
  _generate, delegated picks in the real model path):
  TEACHER_FORCED_UPSTREAM 8/8, GOLDEN_FIRST8_MATCH 1,
  DELEGATED_TOKENS [13796, 26, 1573, 373, 290, 2167,
  26899, 1212]: token-identical to the pre-swap engine.
- Runner golden gate on the lane tree:
  GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1, TOKENS
  [13796, 26, 1573, 373, 290, 2167, 26899, 1212, 6996,
  310, 11698, 341, 290, 2167, 26899, 1212].

Timing pair (CPU then GPU, side by side):
- Masked distribution at d=8192, 20 reps averaged:
  host sampler_distribution 1,964,763 ns/call; upstream
  device masked_probs 112,677 ns/call (about 17x). The
  host number includes the O(n log n) sort; the device
  number includes per-call buffer allocation and
  upload/download of one row, so it is a proof-surface
  number, not a decode-loop claim.
- Decode spot timing, teacher-forced walk (8 picks +
  7 steps, real model): pre-swap host-argmax walk
  total_ms=408 (base tree, same window); delegated
  walk total_ms=424. The delegated free run took
  DELEGATED_DECODE_MS total=210 for its 8 tokens.
  Honest read: at one row per pick, delegation costs
  roughly nothing measurable against a 30B decode step
  (408 vs 424 is within window noise); no speed claim
  is made for the sampler swap. The win is maintenance:
  the device sampler is upstream's, fuzz-tested
  upstream, and the host semantics now match it by
  construction.

Window incidents, filed by name:
- Run 1 (c1d130e): agreement leg failed (above); the
  alignment fix followed. Restore completed.
- Run 2 (5869a15): teacher walk 8/8, then the free
  run's second prefill on the walked instance refused
  gpu_kv_out_of_order_position (expected position 13,
  got 0); fixed by a fresh instance (5bef42c), whose
  open then failed hipErrorOutOfMemory with two 17 GB
  instances resident; fixed by separate function scopes
  (76863b8). Run 3 (76863b8): ALL LEGS PASS.
- Other lanes' windows (beat-it-prefill4 confirm runs)
  held the phase lock between these runs and re-drained
  the tenants after this lane's restores; the lock was
  never broken, only queued on.

Restore verification (final window, 2026-12-01
16:05 UTC): tenants restarted; 8091 /health 200,
18098 /health 200 (root path answers 415, as found),
8095 container /health 503 at the restore instant
(model loading) and 200 on the settled recheck, port
8080 down as found, phase lock FREE, VRAM 25,154,592,768
bytes against 25,154,908,160 at window start, and the
niced CPU translator probe (PID 1451579) untouched.

## Limits, stated plainly

- The upstream draw stream is upstream's RNG, not the
  engine's SpecRng: seeded determinism holds within the
  device path (same seed + offset, same stream), but a
  device-sampled run does not reproduce a host-sampled
  run token for token. Greedy is bit-identical on both.
- The serve path and the generate_device loop still
  pick on the host; wiring the delegated pick into the
  resident decode loop (with pooled buffers) is a
  follow-up lane, not part of this adoption.
- min_p on the host distribution follows upstream's
  weight-space mask exactly; sampler_minp_filter (the
  probability-space helper) is the same rule stated on
  a finished row and is covered by its own test.
