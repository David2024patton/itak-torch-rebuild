# Wave CONFIG-SPLIT: config becomes a package of modules (2026-11-30)

Step 2 of the modularity restructure sequence in
bench/mojo-engine-modularity-audit-2026-11-30.md (giant 1),
under David's modularity order of 2026-11-30 14:37 EST: one
core pulling modules in, every section its own module with
its own small files, so an edit touches the little file
instead of the whole program. David approved processing the
engine tree for this lane on 2026-11-30 18:13 EST.

Base: mojo-max-engine d636d49. Branch lane/config-split.
Commits: 5cb4cb2 (src split), 637671b (test split),
d776700 (probe split), this filing.

## The problem, as found

src/config.mojo at the base head is 1,851 lines (the audit
measured 1,820; the dispatch-default lane appended its
knobs in between, which is itself the disease on record).
One EngineConfig struct with a ~70-parameter __init__ that
lanes extend under an "appended LAST" positional-safety
rule, ~50 parse_* defs in per-wave blocks, a ~470-line
load() holding every module's cross-knob validation, and
every named integration repair in the ten-lane landing
touched it or its twin (tests/test_config.mojo, 815 lines).
It was the only feature surface with no folder.

## The chosen shape

- src/config/ is now a package: core.mojo plus one file
  per module (model, attention, kernels, prefill, spec,
  lookup, load_plan, prefix, sampler, dispatch, serve),
  and an __init__.mojo that re-exports the whole pre-split
  public surface, so every `from config import ...` line
  in src/ is unchanged (verified in the diff). The four
  test files that construct EngineConfig directly gained
  the module-struct names in their imports, as part of
  the construction re-expression recorded below.
- Each module file owns: its knobs' DEFAULT_* constants
  (moved verbatim, comments included), its parse_* defs
  (moved verbatim), a per-module struct holding the
  values, load_<module> (defaults overridden by the view),
  and validate_<module> where the module owns a cross-knob
  rule (spec ranges, lookup min/max, prefill wide-needs-
  wmma, the load-plan floor against the model context,
  serve default-vs-max tokens).
- core.mojo holds the seam and the orchestrator:
  EnvView, the shared scalar parsers (_parse_positive,
  _parse_nonnegative, _parse_float, parse_flag,
  parse_serve_dir), EngineConfig as a composition of the
  eleven module structs plus build_sha, and load() shrunk
  to a fixed-order call sequence over the module loaders
  and validators. The one cross-module rule that is no
  single module's (the two draft sources, lookup vs
  DFlash, refuse together) stays in the orchestrator.
- Field access nests with the shape: config.spec_depth
  is now config.spec.depth. The ripple across the
  importing files was mechanical (bare-receiver rewrite;
  ModelConfig receivers such as model.cfg were never
  touched), and the 10 direct EngineConfig constructions
  in tests were re-expressed with the module structs.

### The EnvView seam (the settings lane's contract)

The single interface between core and the modules is a
lookup seam, written down here for the settings-file lane
that plugs into it later:

    struct EnvView:  get(name: String) -> Optional[String]

- Returns Some(value) when the named setting is present
  AND non-empty; None when it is absent OR empty. This is
  exactly the pre-split load()'s `raw != ""` test, applied
  uniformly: an env var set to the empty string behaves
  as unset for every knob, including the ones that read
  presence itself (prefill_wmma_wide_set) and build_sha.
- In this lane the view is backed by std.os.getenv and
  holds no state. The settings lane replaces the backing
  (file values, with start-up overrides) behind the same
  get(); no module file changes when it does, because
  every module reads only through load_<module>(view).
- Module loaders take the view as their only input and
  return their struct or raise the named refusal. Inside
  the package, getenv appears exactly once: in core's
  EnvView. (diag.mojo and the two runners keep their own
  pre-existing getenv reads for MOJO_ENGINE_DEBUG and
  MOJO_ENGINE_GPU; those are seam switches, not config
  knobs, and are untouched.)

## Identity proofs (the bar for this lane)

Behavior had to be provably unchanged. All captures were
mechanical, on both trees, before any edit on the old one.

- Config probe, full output: the probe binary was built
  on the untouched tree and on the split tree and driven
  over the same env matrix (the run_tests.sh probe cases
  plus one bad value per knob, every cross-knob refusal,
  and an all-valid override case). Output BYTE-IDENTICAL.
  Disclosure: the original 87-case capture (sha256
  3ba9649eee6f39117cab493602c7dcb7635ac97c192c81040437af9e477d449d,
  74 refusals, recorded in commit 5cb4cb2's message) was
  lost when the authoring VM restarted mid-filing and
  wiped /tmp. The matrix was therefore reconstructed as
  a 99-case superset (every run_tests.sh case, one bad
  value per knob that has one, an override case per
  string knob, every cross-knob refusal, the range
  edges, one all-valid case) and re-run against a probe
  built from the pristine base commit and one built
  from the split tree: BYTE-IDENTICAL again, sha256
  d3b264a6ae360f4e46c97d136bbfe270ffa2a9622cc03df7e3e851d499dc81b6
  on both sides, 80 refusal lines. The proof stands on
  the reproduced capture, not only on the lost one.
- Defaults table: all 67 comptime DEFAULT_*/GPU_*/ENGINE_*
  constants extracted from both trees and compared: zero
  differences. Env-name inventory: 63 reads on both sides,
  zero differences. parse_* def inventory: 64 defs on both
  sides, none missing, none added. Refusal-string literal
  inventory: 45 fragments on both sides.
- Tests: the 27 test bodies of test_config.mojo moved
  verbatim into the per-module files (extraction by line
  range, not retyping). The probe sections of
  run_tests.sh moved byte-identically (line-multiset check
  against the pre-split runner: 202 lines, the only line
  not carried over is the shared defaults echo header,
  replaced by per-module tagged headers; all 78 grep -q
  checks survive, including the pre-existing unchecked
  final greps at the end of several sections).
- Full suite on the split tree: run_tests: PASS, 490
  tests run, 490 passed, 0 failed, 0 skipped, across the
  76 TestSuite files (log: suite-after run of
  2026-11-30). The base head's 486 is the testlist
  landing's verified count at this exact head; the +4
  is the new coverage accounted below, named before the
  run.

## Test count accounting: 486 -> 490 (+4, all new)

The split reorganizes the existing 27 config tests; it
adds exactly four, each named here before the run:

- test_config_core.test_env_view_unset_name_is_none: the
  seam's unset contract (provided/empty values stay
  covered at process level by the probe).
- test_config_sampler.test_sampler_knob_defaults_are_the_recorded_ones:
  the sampler knobs had parse tests in test_sampler.mojo
  but no load-level defaults proof in test_config.mojo.
- test_config_serve.test_serve_knob_defaults_are_the_recorded_ones:
  same gap for the serve knobs.
- test_config_serve.test_serve_validate_refuses_default_over_max:
  validate_serve's rule had no direct unit test.

Sampler and serve are also the two modules with no
run_tests.sh probe sections to move (the probe prints
their values; the runner never greps them), so they get
no tests/probes/ script.

## Deviations from the audit design, with reasons

1. Per-module structs are named *Knobs (SpecKnobs,
   LookupKnobs, SamplerKnobs, ...), not the audit's
   *Config sketch. The *Config names are taken:
   ModelConfig (src/model/model.mojo), SamplerConfig
   (src/sampler/sampler.mojo), and LookupConfig
   (src/spec/lookup_source.mojo) already exist as
   different types; reusing the names inside config
   would shadow and confuse every importer.
2. The commit grain is per coherent group, not per
   module file. The field-shape change is atomic: the
   package and every importer's field access must move
   in the same commit or the tree does not compile, and
   the gate is a green suite at every commit. Commit 1
   is therefore the whole src split plus the mechanical
   importer ripple; commits 2 and 3 split the tests and
   the probe sections, which do move independently.
3. Refusal precedence with two or more simultaneously
   invalid knobs can differ from the old interleaved
   load() in three pair classes: (a) a model op-constant
   parse error vs an attention parse error, (b) a prefill
   wmma/wide parse error vs a serve/kernels/spec/load_
   plan/prefix/lookup parse error, (c) the prefill wide
   parse vs the load-plan floor check. The old order
   interleaved the modules' parses and checks in wave
   order; the orchestrator runs module loaders in a
   fixed documented order, then the validations in the
   old relative order. Every single-fault case (all the
   probe matrix and the tests exercise) refuses with the
   identical string; only the choice of WHICH refusal
   fires first under multiple simultaneous faults moved.
4. test_defaults_in_clean_env stays whole in
   test_config_core.mojo instead of being sliced per
   module: it is the orchestrator's clean-env proof, and
   each module's own defaults are asserted by its own
   file's defaults test.

## Inventory

Before: src/config.mojo, 1,851 lines; tests/test_config.mojo,
815 lines.

After (lines): src/config/__init__.mojo 204, core 296,
model 262, serve 310, prefill 198, spec 166, lookup 138,
load_plan 135, sampler 130, kernels 115, prefix 98,
dispatch 92, attention 83 (folder total 2,227; the growth
is per-file headers, struct definitions, and loader
bodies the flat file shared). tests/test_config_<module>.mojo:
core 57, model 199, attention 64, kernels 114, prefill 117,
spec 114, load_plan 100, prefix 87, lookup 106, sampler 32,
dispatch 67, serve 65. tests/probes/probe_config_<module>.sh:
nine scripts, 22 to 50 lines each. run_tests.sh loses its
211 inline probe lines and gains the nine calls.

Known pre-existing condition, unchanged by this lane: the
five tests/server_proof_gpu_*.mojo and prefill proof files
do not compile on this host (`target 'unknown' is not
supported by this build` at 1:1, a GPU-target flag matter);
the identical failure reproduces on the pristine base
tree, and their config accesses were rewritten by the
same mechanical rule as the files that do compile here.

Relational map: MJ-CONFIG's source now reads
mojo-engine/src/config/, the section header names
core.mojo, and the PL-SAMPLER / PL-PREFIX / PL-H3 rows
point at their module files (sampler.mojo, prefix.mojo,
dispatch.mojo). No wire changed: W48, W68, and W104
connect the same nodes with the same meaning, because
every importer still depends on the one config module;
the split is inside the node.
