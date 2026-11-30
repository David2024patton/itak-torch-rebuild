# Mojo engine Wave S1: the sampler family (PL-SAMPLER) - 2026-11-29

Lane: lane/s1-sampler, based on mojo-max-engine 88602db.
Node: PL-SAMPLER, PLANNED -> LIVE (host side; see "What remains").
Commits: 83979bb (module), 06b8917 (config), eb1d377 (generate
wiring), 487696d (runner wiring), plus this filing commit (map +
note). No pushes; integration is a separate job.

## What landed

1. src/sampler/ (new module folder, per the module law):
   SamplerConfig (temperature, top_k, top_p, seed as one validated
   value), sampler_distribution, sampler_topk_indices, and the
   seeded Sampler with per-pick filter stats on the diag seam
   (phase "sampler.sample": mode, kept counts after the top-k and
   final stages, chosen token, its probability; the same record
   stays readable on Sampler.last).
   - RNG: the spec wave's SpecRng (xorshift64*, zero seed remapped
     to the golden-ratio constant), reused, not duplicated. A seed
     means the same draw stream as the speculative session and the
     Rust loop.
   - Distribution: the spec wave's spec_distribution (Float64
     softmax over (z - max) / T, nucleus truncation, ties by lower
     id), reused. Top-k is the one new stage: keep the k
     highest-logit indices (ties by lower id), build the
     distribution over the kept set only, scatter back to full
     width. Equivalent to masking before the softmax (softmax is
     monotone; dropped mass is zero either way) and needs no magic
     mask constant.
   - Greedy identity: temperature 0 calls generate.sampler's
     greedy_argmax itself and draws nothing from the RNG (the spec
     session's accounting rule), so a default-configured run is
     bit-identical to the pre-S1 engine.
2. Engine config knobs (src/config.mojo, appended last per the
   positional-safety rule): MOJO_ENGINE_SAMPLE_TEMPERATURE (0.0),
   MOJO_ENGINE_SAMPLE_TOP_K (0), MOJO_ENGINE_SAMPLE_TOP_P (1.0),
   MOJO_ENGINE_SAMPLE_SEED (0). Bad values refuse by name at load
   as mojo_engine_config naming the env var; SamplerConfig refuses
   the same values again at construction (sampler_bad_temperature,
   sampler_bad_top_k, sampler_bad_top_p, sampler_empty_logits).
3. Generation wiring (src/generate/generate.mojo):
   generate_sampled and generate_device_sampled, exact mirrors of
   generate / generate_device (same refusals, position accounting,
   EOS excluded) with the pick taken by one per-run Sampler.
   generate() and generate_device() are untouched.
4. Runner wiring (src/runner/generate_main.mojo): SAMPLER_MODE
   prints greedy or sampled (sampled prints the four knobs). The
   plain CPU and GPU paths call the sampled twins only at positive
   temperature, so the default run executes the original loops as
   well as reproducing their output.

## Spec composition verdict

WIRED for temperature / top_p / seed; top_k REFUSED BY NAME on
the spec path. SpecSession.from_engine_config and
GpuSpecSession.from_engine_config already take temperature,
top_p, and seed as per-run parameters (the sessions' own design:
"per-run choices, not engine config"), and their walks already
run correct_sampled (rejection sampling) at positive temperature.
The runner now passes the engine sampler knobs through that seam
for both spec paths. The spec distribution has no top-k stage,
so spec + sampled + top_k > 0 raises spec_sampler_top_k_unsupported
instead of silently dropping the filter. (top_k at temperature 0
is inert everywhere and does not refuse: the run is greedy.)

## Serve

Unchanged, deliberately: the serve API's greedy lock
(serve_sampler_not_available and friends, David's 2026-11-08
clarification) is a per-request contract, separate from engine
config; no serve file imports the sampler package (grep-verified
at filing). Wiring request-level sampling into serve is a
serve-lane decision, not this lane's.

## Proof (host, this VM; no card, no server)

Baseline at 88602db, before any S1 edit: 288 tests, all passing
(285 across the 46 clean-env TestSuite files + 3 diag seam-on),
WMMA_GATE PASS (3 v_wmma), GPU_SPEC_GATE PASS, config probe and
engine hello verified. The suite was run in per-file slices
driven exactly as tests/run_tests.sh drives them: a single
run_tests.sh invocation exceeds this VM's session limits (two
attempts were killed mid-run with no test failures recorded;
the gates at the head of the script passed in both).

Per-commit suite state (counts only grow):
- S1-1 (module): 300. tests/test_sampler.mojo 12/12 (greedy
  identity vs greedy_argmax incl. ties and negatives; greedy
  draws nothing; one-hot greedy distribution; top-k index
  exactness incl. tie order; top-k support and masses; top-p
  smallest reaching set at p = 0.7 / 0.5 / 1.0 with
  hand-computed masses; temperature extremes near one-hot at
  T = 0.001 and near uniform at T = 10000; seeded determinism,
  same seed same 64-pick stream and different seed differs;
  picks stay in the kept set with correct stats; named
  refusals; empty-row refusal).
- S1-2 (config): 302. test_sampler 14/14 (adds EngineConfig
  default fields and the parser accept/refuse matrix),
  test_config 17/17, config probe defaults / override /
  three bad-value blocks verified at process level and wired
  into tests/run_tests.sh.
- S1-3 (generate wiring): 305. test_generate 12/12 (adds the
  greedy-identity proof: generate_sampled with the default
  config reproduces generate()'s ids and step calls exactly;
  the sampled stream equals a hand-driven Sampler under the
  loop's stop rule, twice; sampled refusals match greedy).
- S1-4 (runner wiring): 305. GPU_SPEC_GATE PASS (the full
  runner chain builds with the wiring), WMMA_GATE PASS.
- S1-5 (this filing): close-out slice on the final tree:
  test_sampler, test_config, test_generate, test_spec_sampler,
  test_poison_gates, and the diag seam-on run, all green
  (counts in the lane report).

## What remains, by name

- Device-side sampling: the device twin's pick happens on the
  host (logits_device already returns the row to the host,
  where Sampler.pick runs). A device-resident sampler kernel
  is a future kernel lane; nothing here claims it.
- Card proof: generate_device_sampled is compile-verified via
  the runner chain in tests/gpu_spec_compile_gate.sh; its
  first card execution is owed (a greedy-config golden run
  must reproduce the golden stream, and a sampled run's
  determinism re-checks against device logits).
- Serve request-level sampling (see Serve above).
- Spec top-k (see the verdict above): needs a top-k stage in
  the spec distribution or the walk; refused by name until then.
