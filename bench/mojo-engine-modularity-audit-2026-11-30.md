# Modularity audit: one core pulling modules in (2026-11-30)

David's order, 2026-11-30 14:37 EST: "Everything we do must be
modular. Even the engine should be totally modular so each section
should be its own module so that way if we need to edit something
we just edit the little file instead of the whole program so it
should be one core pulling modules in. So make sure you set all
that stuff up."

This audit walks the code at mojo-max-engine e513273 and answers
three questions: where is the engine already shaped that way,
where is it not (the shared giants), and what is the buildable
split for each one. It also designs the editable settings file
David asked for in the same hour, against the real config
surface. Documentation and plan only: no source file changes in
this lane. The one code-adjacent deliverable is the rules
addition in docs/RULES.md, committed beside this note.

## The honest headline

The skeleton David described already exists. src/main.mojo is
29 lines: it loads config, prints the hello, and refuses by
name. Every feature already owns a folder under src/ (attention,
dispatch, generate, gguf, gpu, kernels, kv, model, ops, runner,
sampler, serve, spec, tokenizer), each with a tiny __init__.mojo,
and the kernels folder is one file per kernel with a CPU twin.
src/diag.mojo, the diagnostic seam every module reports through,
is 47 lines.

The disease is concentrated, not general: a short list of SHARED
files that many features append to or live inside. Every
integration conflict in the program's history sits in one of
them. They are ranked below by pain (sharing x size x conflict
record), each with the concrete split.

## Inventory method

Every file under mojo-engine/src and mojo-engine/tests was
listed with line and byte counts; each file over ~800 lines was
opened and its internal sections, structs, and defs enumerated;
ownership is per docs/relational-map (MJ-* and PL-* nodes) cross
checked against the code. Sizes below are lines / bytes at
e513273.

## The shared giants, ranked

### 1. src/config.mojo: 1,820 lines / 73,835 B, plus its test twin

PROVEN, and it is the worst file in the engine. It is the only
feature surface with no folder: config sits at the src root
while everything else owns a directory. Inside one file:

- A defaults block (lines 1 to ~327) made of per-wave sections,
  each fenced by its own BEGIN/END comments: Wave E op constants,
  F1-B flags, tuning flags, F2 WMMA, PL-SPEC, H2 load plan, H5
  prefix cache, L1 lookup, W1 wide tile, S1 sampler, H3 dispatch,
  serve caps.
- ~50 parse_* defs (lines ~328 to ~1090), one per knob family,
  in the same per-wave blocks.
- One struct, EngineConfig (line 1091), holding every module's
  fields, with an __init__ of ~70 parameters. The lanes' own
  comment states the coping rule: new params are "appended LAST,
  the same positional-safety rule", because inserting a field
  anywhere else breaks positional construction.
- load() (line 1346 to EOF, ~470 lines) reading all 64
  MOJO_ENGINE_* env names and running every module's cross-knob
  validation (lookup vs dflash exclusivity, wide-requires-wmma,
  spec band ordering, load-plan floor vs context, and the rest).

36 files import it. The conflict record matches: all four named
repairs in the ten-lane integration (2026-11-30) touched
config.mojo or its test twin, the line-dedup resolver was proven
unsafe on exactly these files, and the S1/L1 helper-name
collision (_parse_nonnegative, two bodies, one name) happened
here. Its test twin has the same disease: tests/test_config.mojo
is 806 lines / 31,272 B holding 27 tests, with per-wave sections
folded inside shared test functions (test_defaults alone carries
E3, F1-B, F2, PL-SPEC, H3, L1, H2, H5, and W1 sections), and
tests/run_tests.sh carries one appended probe grep per lane for
each flag.

THE SPLIT. A src/config/ folder, one file per module, mirroring
the module folders the engine already has:

- config/core.mojo: the shared scalar parsers (_parse_positive,
  _parse_nonnegative, _parse_float, parse_flag), the EnvView
  lookup seam (below), and load() reduced to an orchestrator
  that calls each module loader in a fixed order and assembles
  EngineConfig.
- config/model.mojo: model path, context len, GPU budget, and
  the Wave E op constants (rms eps, rope base, logit scale and
  softcap, head dim, hidden, vocab).
- config/attention.mojo: tile positions, max splits, split span.
- config/kernels.mojo: the tuning flags (wave32, fuse qkv,
  fuse gate/up, fuse qkv mixed-V, gemv vdr).
- config/prefill.mojo: prefill wmma, prefill wmma wide, the
  three batch thresholds.
- config/spec.mojo: dflash flag and draft path, depth, burst
  pair, verify band pair, plus the band's own validation.
- config/lookup.mojo: the six lookup knobs plus the min-inside-
  max validation, which is lookup's own.
- config/load_plan.mojo: load plan flag, prefix pool bytes, the
  two floors, plus the floor-vs-context validation.
- config/prefix.mojo: prefix cache flag, block tokens, max
  blocks, tool cache max.
- config/sampler.mojo: temperature, top k, top p, seed.
- config/dispatch.mojo: tuned dispatch flag, table spec, arch.
- config/serve.mojo: the thirteen serve knobs and parse_ipv4.

Each module file owns a small struct (SpecConfig, LookupConfig,
and so on; LookupConfig already exists as a separate struct in
spec/lookup_source.mojo, proof the shape works) and exposes two
defs: load_<module>(read: EnvView) and, where the module has
cross-knob rules, validate_<module>(). EngineConfig becomes a
composition of the module structs, one field per module. The
interface between core and modules is EnvView: a single lookup
def, get(name) -> Optional[String], which today is backed by
the process environment. That one seam is what the settings
file lane (below) plugs into, so no parser is ever touched
twice. The named cost, stated plainly: call sites that read
config.spec_depth today read config.spec.depth after the split;
the 36 importing files are updated by the split lane, which is
why the split lands alone (sequence plan, step 2). Tests split
with it: tests/test_config.mojo becomes one
tests/test_config_<module>.mojo per module file plus a core
test, and each probe section in run_tests.sh moves with its
module.

### 2. src/model/gpu_layer.mojo: 2,536 lines / 82,202 B

The largest file in the tree. One folder owner (MJ-MODEL) but at
least four features live inside: pure shape helpers and CPU
twins (lines ~237 to 506), the sigmoid gate assembly (~507), the
Wave C host-chained launch helpers (~547), the Wave D resident
launch helpers (~955), the F1-B / tuning fusions as private
structs _GateUpPair (~1214) and _QkvTriple (~1311, the mixed-V
variant included), and the public surface (~1915) with four step
entry points. F1-B, tuning C1/C2, P1, and VERIFY-WRAP all edited
this file or its batch sibling.

THE SPLIT. A model/gpu_layer/ family: helpers.mojo (pure shape
helpers), hostchain.mojo (the Wave C wrappers, kept as the A/B
baseline), resident.mojo (Wave D resident helpers and
attention_device_resident), fusions.mojo (_GateUpPair,
_QkvTriple, their launches), step.mojo (the four public entry
points, names and signatures frozen, delegating).

### 3. The runner pair: generate_main.mojo 920 / serve_main.mojo 997

generate_main.mojo is one arm per feature in a single file:
_run_spec (DFlash, CPU), _run_lookup (L1), _run_gpu_lookup
(L1-GPU), _run_gpu_spec (GPU-SPEC / P2), _run_gpu (plain), plus
route helpers and main. Every spec, sampler, and load-plan lane
appends an arm or a wiring block here; the ten-lane integration
hit it three times (P2 vs H2 argument wiring, the L1 arm, S1's
sampler construction placement). serve_main.mojo (997 lines /
34,781 B) is the same shape on the serve side: generation
wiring, chat, the MCP / JSON-RPC dispatch family, registry JSON,
ingest, and the accept loop in one file.

THE SPLIT. runner/arms_spec.mojo, runner/arms_lookup.mojo,
runner/arms_gpu.mojo, each exposing its run defs under today's
names; generate_main keeps route selection and main only
(~200 lines). serve_main sheds serve/mcp.mojo (the JSON-RPC and
MCP dispatch family) and serve/registry.mojo (models JSON);
the accept loop and generation wiring stay.

### 4. src/gguf/loader.mojo: 1,461 lines / 50,058 B, 68 defs

Five concerns in one file: numeric helpers, the ggml type table
(H4's surface), the metadata types (MetadataValue, MetadataEntry,
TensorInfo, ~380), the buffered Reader (~488), GgufFile with
byte access and the decode dispatch (~744), the parse routine
(~1149), and the foundation seam (~1435). H1 rewrote its bounds
discipline and H4 rewrote its type coverage in the same week;
every future model-support lane lands here too.

THE SPLIT. gguf/types.mojo (type ids and the sizing table),
gguf/metadata.mojo (the three types), gguf/reader.mojo (Reader),
gguf/file.mojo (GgufFile plus parse), and loader.mojo reduced to
the thin public seam (loader_state plus re-exports), so the 36
importers of the gguf surface keep one import path.

### 5. tests/run_tests.sh: 260 lines / 15,329 B

Small, and a proven conflict magnet out of proportion to its
size: line 38 is a single 1,927-character line listing 64 test
files, and below it each lane appended its own probe section.
The ten-lane integration mangled the probe sections by dedup
repeatedly and repaired them by verbatim splice; the L1-GPU
integration's only conflict was this file's list line.

THE SPLIT. tests/test_list.txt, one test file per line, read by
the loop; tests/probes/, one script per module (probe_config.sh
and successors); run_tests.sh becomes a thin driver of ~60
lines that runs the list, then the probes, then the gates.

### 6. src/gpu/device_kv.mojo: 1,188 lines / 43,898 B

Three owners in one file: KV layout and size arithmetic (~86,
MJ-GPU), the GPU-SPEC checkpoint / rewind plan (~253, the spec
module's machinery, host-pure), and the scatter / gather kernels
plus the DeviceKvCache struct (~417 on). GPU-SPEC and
VERIFY-WRAP both worked here.

THE SPLIT. gpu/device_kv_layout.mojo (pure arithmetic),
gpu/kv_checkpoint.mojo (the checkpoint / rewind plan),
gpu/device_kv.mojo keeps kernels and the struct, consuming both.

### 7. src/model/gpu_layer_batch.mojo: 1,626 lines / 52,683 B

The batch sibling of giant 2, same internal shape: pure helpers
(~153), Wave E batched attention kernels (~390), resident launch
helpers (~602), public surface (~1398). Fewer owners (the
prefill family: Wave E, F2, W1 dispatch-in, VERIFY-WRAP at its
edge), so it ranks below its sibling, and it takes the same
split shape when its turn comes.

### 8. src/attention/attention.mojo: 1,296 lines / 46,781 B

One module (MJ-ATTN), two backends: the single-position CPU
twin and the GPU kernel, with the Wave D tiled and split-KV
path appended at line ~566. Single owner, so the pain is
delicacy, not sharing: the split-KV merge in this file is the
named rounding source in the batch-invariance proof. Split into
attention/cpu.mojo and attention/gpu.mojo behind the existing
seam when convenient; not urgent.

### 9. src/serve/history.mojo: 1,225 lines / 46,554 B

One serve sub-family, four concerns: the run-record schema, the
on-disk store, the leaderboard view, and bundle export / import.
Split into history_schema.mojo, history_store.mojo,
history_bundles.mojo. Serve lanes are rare; lowest urgency of
the nine.

## Explicitly NOT giants (do not manufacture work)

- src/tokenizer/pretokenize.mojo (1,279 lines) is one scanner
  implementing one split pattern. Big, single feature, cohesive.
- src/kernels/verify_gemv.mojo (976) is one kernel class;
  src/spec/gpu_dflash_model.mojo (1,088) is one module's device
  model; src/kv/cache.mojo (829) is one cache; src/dispatch/
  table.mojo (838) is one module (table, parser, seeded rows,
  dispatched_flags). All single-owner.
- The kernels folder is already one file per kernel with CPU
  twins, and src/ops/ is one small file per op. These are
  exactly David's shape today.

## The settings file design

Built against the real surface: 64 MOJO_ENGINE_* env names in
config.mojo today (63 editable knobs; MOJO_ENGINE_BUILD_SHA is
a build stamp, not a knob). There is no settings file anywhere
in the tree today, and config is read exactly once per process
at three call sites (src/main.mojo, runner/generate_main.mojo,
runner/serve_main.mojo). Everything below is design for the
settings lane to build after the config split (step 3 of the
sequence); it invents no new value spellings.

FORMAT AND LOCATION. A plain text file of sections and
key = value lines, with # comments:

- Sections are module names, mirroring the config split one to
  one: [core] [model] [attention] [kernels] [prefill] [spec]
  [lookup] [load_plan] [prefix] [sampler] [dispatch] [serve].
- Keys are the env names with the MOJO_ENGINE_ prefix dropped
  (SAMPLE_TEMPERATURE, SPEC_DEPTH, CONTEXT_LEN, and so on). One
  spelling everywhere: the file value for a key is parsed by
  the exact parse_* def that parses the env value today, so the
  file loader is a splitter, not a new value language, and every
  existing named refusal (mojo_engine_config: ...) fires
  identically from either source. No TOML or JSON parser is
  built; the engine's bounded-parser discipline (H1) is not
  expanded for a file a human edits.
- Default location: engine-settings.txt in the process working
  directory, beside serve_history's precedent. One new env knob
  names a different path: MOJO_ENGINE_SETTINGS_FILE. An absent
  file is not an error: behavior is exactly today's (defaults
  plus env), so every existing launch works untouched.
- Unknown keys and unknown sections refuse by name at load
  (settings_unknown_key), never silently ignored: a typo in the
  file must not read as a setting that took effect.

PRECEDENCE. Compiled default < settings file < environment.
Justification from how the engine is actually launched today:
every card window, proof, and serve launch in the RUNBOOK
drives the engine through env vars, and David's own testing
ask is to tweak without editing. Env winning keeps all of that
working unchanged and makes the env the quick test override;
the file beating the compiled default makes editing the file
the normal way to change the engine.

EFFECTIVE PRINTOUT. At load, one line per knob through the
existing diag seam (src/diag.mojo), phase config, in the
emit_plan precedent's shape:

  config.effective knob=SAMPLE_TEMPERATURE value=0.8 source=env
  config.effective knob=CONTEXT_LEN value=131072 source=file
  config.effective summary file=engine-settings.txt knobs=63
    from_default=41 from_file=17 from_env=5

tests/config_probe.mojo prints the same lines, so the suite's
probe gate asserts sources, not just values.

LIVE RELOAD. Serve only: the CLI runner is one-shot and a
reload there is meaningless, stated plainly. The serve loop
already builds the model FRESH for every request (serve_main's
own docstring), so construction-scoped knobs genuinely take
effect on the next request. Mechanism: at each request
boundary the serve loop stats the settings file; on an mtime
change it re-reads file plus env into a candidate config and
runs the same validation load() runs. Then, knob by knob:

- A changed BEHAVIOR knob (39 of 63, listed below) swaps into
  the serve state's config view and applies from the next
  request. One diag line per applied knob, phase
  settings.reload.
- A changed MEMORY knob (24 of 63, listed below) refuses by
  name: settings_reload_restart_required, one diag line per
  knob naming the knob, the running value, and the file value.
  The running value stays; the file value takes effect at
  restart. The rest of the reload still applies: no knob is
  ever silently held, because every changed knob gets exactly
  one line, applied or refused.

BEHAVIOR knobs (39), safe to re-read while serving. They steer
future work and size nothing; where one is consulted at session
or model construction, serve's per-request rebuild is what
makes it live:

- sampler (4): SAMPLE_TEMPERATURE, SAMPLE_TOP_K, SAMPLE_TOP_P,
  SAMPLE_SEED.
- spec session (5): SPEC_DEPTH, SPEC_BURST_MIN, SPEC_BURST_MAX,
  SPEC_VERIFY_MIN_T, SPEC_VERIFY_MAX_T.
- lookup (6): SPEC_LOOKUP (the source owns no device bytes;
  the L1-GPU lane priced it at zero), SPEC_LOOKUP_MAX_MATCH,
  SPEC_LOOKUP_MIN_MATCH, SPEC_LOOKUP_MAX_PROPOSALS,
  SPEC_LOOKUP_WINDOW, SPEC_LOOKUP_HISTORY.
- dispatch (2): TUNED_DISPATCH, DISPATCH_TABLE. Rows are data;
  dispatched_flags is consulted at construction in both
  runners today.
- kernel selection (7): GEMV_WAVE32, FUSE_QKV, FUSE_GATE_UP,
  FUSE_QKV_MIXED_V, GEMV_VDR, PREFILL_WMMA, PREFILL_WMMA_WIDE.
  Selection among compiled kernels; the scratch envelope is
  fixed at its max, so nothing reallocates.
- routing thresholds (3): PREFILL_GEMM_MIN_BATCH,
  GEMM_TILED_MIN_BATCH, PREFILL_BATCH_MIN_TOKENS.
- attention geometry (3): ATTN_TILE_POSITIONS, ATTN_MAX_SPLITS,
  ATTN_SPLIT_SPAN_POSITIONS. Per-call launch parameters passed
  into the layer step; bounded by the fixed scratch envelope.
- prefix policy (3): PREFIX_CACHE, PREFIX_MAX_BLOCKS (an
  eviction cap enforced at store time), PREFIX_TOOL_CACHE_MAX
  (a count cap on a lazily filled FIFO).
- serve per-request caps (5): SERVE_DEFAULT_MAX_TOKENS,
  SERVE_MAX_TOKENS, SERVE_MAX_BODY_BYTES,
  SERVE_MAX_CONTEXT_BYTES, SERVE_ATTACH_WARN_TOKENS.
- reporting (1): GPU_PEAK_BANDWIDTH_GBPS (a roofline constant
  in proofs; sizes nothing).

MEMORY knobs (24), restart-only, each refused by name on a
live reload:

- load identity (3): MODEL_PATH, CONTEXT_LEN (KV is sized from
  it), GPU_BUDGET_BYTES (the load ledger's budget).
- model and op constants (7): HEAD_DIM, HIDDEN, VOCAB (they
  interpret the loaded tensors), RMS_EPS, ROPE_BASE,
  LOGIT_SCALE, LOGIT_SOFTCAP (they are the loaded model's own
  constants; changing them live desyncs math from weights).
- load plan (4): LOAD_PLAN (it governs the load itself),
  LOAD_PLAN_MIN_CONTEXT_LEN, LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS
  (the yield floors), PREFIX_POOL_BYTES (priced bytes in the
  plan).
- prefix geometry (1): PREFIX_BLOCK_TOKENS (it defines block
  identity; changing it mid-flight would orphan stored blocks).
- draft loading (2): SPEC_DFLASH, SPEC_DRAFT_PATH (the draft's
  device residency is allocated and priced at load, unlike the
  lookup source's zero bytes).
- dispatch identity (1): DISPATCH_ARCH (it keys the table to
  the card; the running card does not change).
- serve binding and startup state (6): SERVE_HOST, SERVE_PORT
  (the socket is already bound), SERVE_HISTORY_DIR,
  SERVE_MODELS_DIR, SERVE_BACKEND_TARGET (stamped into the
  config-model record at serve start), SERVE_DEBUG_RING_LINES
  (the ring is sized at state construction).

## Sequence plan

Each step is suite-green and independently landable; no step
starts until the previous one is on mojo-max-engine.

- Step 0: the dispatch-default lane lands first. It is editing
  config defaults and dispatch sources right now; nothing in
  this plan touches those files until it is in.
- Step 1: the run_tests.sh split (giant 5). First among the
  splits because every later lane must edit this file; the
  split removes the conflict surface before the big moves.
  Same files, same order, same probes: green by construction.
  No card implications.
- Step 2: the config split (giant 1) with its test split.
  Alone in its landing. No numerics change; host proof is the
  suite plus the config probe asserting identical effective
  values from identical env. No dedicated card window: the
  next scheduled window's baseline gate (teacher-forced 8/8,
  GOLDEN_FIRST8_MATCH) covers it, and this note names that as
  the cover rather than claiming a run.
- Step 3: the settings file lane, built on the split surface
  and the EnvView seam from step 2 (file loader, precedence,
  effective printout, serve live reload with
  settings_reload_restart_required). Host-proven. Card
  implication, named: the next card window after it lands runs
  one leg launched from a settings file instead of env, proving
  the file path on device; until that leg runs, the file path
  is host-proven only.
- Step 4: the gpu_layer and gpu_layer_batch splits (giants 2
  and 7). Pure code motion, public signatures frozen. These
  ARE device-path files: the next card window must re-run its
  baseline and timing legs (the standing window-1
  construction) before any speed claim stands on the split
  tree. Sequenced after step 3 so only one device-path change
  is unproven at a time.
- Step 5: the runner pair split (giant 3). The runner is the
  card harness itself, so the next window's baseline gate is
  its cover; no dedicated window.
- Step 6: loader, device_kv, attention, history splits
  (giants 4, 6, 8, 9), each alone. The loader split is covered
  by its own corpus and mutation gates already in the suite;
  the rest by the suite plus the standing baseline gate at the
  next window. No dedicated card windows.

## Relational map

Left unchanged by this audit. No node description was proven
factually wrong: MJ-CONFIG's "every limit in one place" is an
accurate description of the tree at e513273, and the splits
above are planned work. Each split lane refreshes the map in
its own landing, per the standing rule, when the code actually
moves.
