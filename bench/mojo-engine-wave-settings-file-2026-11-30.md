# Mojo engine wave: the editable settings file (step 3 of the modularity restructure)

Date: 2026-11-30. Branch: lane/settings-file, based on
mojo-max-engine d6b4d5e (the config split's landing).
Authority: David's settings ask and modularity order
(2026-11-30), the design filed in
bench/mojo-engine-modularity-audit-2026-11-30.md, and
David's standing approval for the engine program
(2026-11-30 18:15 EST). No default changed value; no
push (the parent lands this lane); no server or card
contact.

## What landed

One new file, src/config/settings.mojo, behind the
EnvView seam the config split left for exactly this:
EngineConfig.load() now builds its view through
config.settings.load_env_view(), which layers the
settings file UNDER the process environment. The
orchestrator body moved, unchanged, into
EngineConfig.load_from(view); the serve reload drives
the same body for its candidates, so a reloaded config
is validated by literally the same code as a starting
one. EnvView grew the file layer and source(name);
EngineConfig grew one defaulted field, settings_file
(the resolved path the load consulted).

Commits (one feature each, suite green after each):

1. SETTINGS 1 (file layer): settings.mojo's parser,
   registry, and loader; the EnvView file layer; the
   load/load_from split; 8 tests in
   tests/test_config_settings.mojo (config list).
   Suite: 498 run, 498 passed.
2. SETTINGS 2 (printout + probe): the effective record
   (knob_value, effective_lines, emit_effective) emitted
   at load through the diag seam; the settings probe
   tests/probes/probe_config_settings.sh wired into
   run_tests.sh after the dispatch probe; +1 test.
   Suite: 499 run, 499 passed.
3. SETTINGS 3 (live reload): SettingsWatch and
   plan_reload in settings.mojo; the serve accept loop
   polls the watch at a request boundary and adopts
   planned reloads; 5 tests in
   tests/test_serve_settings_reload.mojo (serve list)
   plus the watch test in the config file.
   Suite: 505 run, 505 passed.
4. SETTINGS 4 (filing): this note and the relational
   map refresh.

## The format, as built

- Lookup rule: the path is the MOJO_ENGINE_SETTINGS_FILE
  env value when set non-empty, else the literal name
  engine-settings.txt, resolved by the operating system
  against the process working directory at load time.
  An absent file is not an error: the view is the env
  layer alone, exactly the pre-lane behavior.
- Sections are [module] headers named for the
  src/config/ modules: core, model, attention, kernels,
  prefill, spec, lookup, load_plan, prefix, sampler,
  dispatch, serve. Keys are the env names minus the
  MOJO_ENGINE_ prefix. Values are the rest of the line,
  trimmed, parsed by the owning module's existing
  parse_* def, so a bad value refuses with the identical
  string from file or env (proven byte-equal in the
  tests and in probe leg C).
- Full-line # comments and blank lines only. There are
  no inline comments on purpose: string values (the
  dispatch table) may contain '#', and a value carrying
  trailing text fails its parser by name instead of
  being silently trimmed.
- Refusals, all named: settings_unknown_key (unknown
  section, or a key that is not a knob of its section;
  the message names section, key, and line),
  settings_bad_line (no '=', a key before any section,
  a malformed key or header, an empty value, a
  duplicate set; the message names the line number),
  settings_unreadable (the path stats as a file but the
  read fails). An empty value is a bad line, not an
  unset: remove the line to leave the knob unset.
- [core] is a legal section with no valid keys: core
  owns no knobs (BUILD_SHA is a launch stamp, never a
  knob, and MOJO_ENGINE_SETTINGS_FILE is env-only,
  since the file cannot name itself). Writing either
  in the file refuses as settings_unknown_key.
- Precedence: compiled default < settings file <
  environment. The RUNBOOK launches drive env, so env
  keeps winning for automation and quick overrides;
  the file is the normal edit path.
- Derived-fact note: prefill's wmma_wide_set ("the wide
  knob was set at all") now also trips when the knob
  is set in the file. That is the fact's meaning (an
  explicit operator choice exists), and the file is
  now a place an operator sets things; the
  dispatch-default wave's env behavior is unchanged.

## The effective record

At every load, one diag line per knob through the diag
seam (phase config), in the emit_plan precedent's
shape:

    config.effective knob=<KEY> value=<v> source=<default|file|env>

in registry order, plus

    config.effective summary file=<path|none> knobs=63 from_default=A from_file=B from_env=C

The value spelling is knob_value(): String() of the
same typed field the config probe prints, so the record
and the probe never disagree. The lines ride the diag
seam, so they print only when MOJO_ENGINE_DEBUG is on;
with no file and debug off, the config probe's output
is byte-identical to before the lane (cmp-verified
against the pristine d6b4d5e tree, and probe leg G
re-proves it every suite run).

## Live reload (serve only)

The CLI runner is one-shot; serve builds the model
fresh per request, which is what makes
construction-scoped knobs genuinely live there. The
accept loop polls a SettingsWatch (the file's
present/mtime stamp) when a connection arrives, before
the request is read. On a change: a candidate is
loaded through the full orchestrator; plan_reload
diffs it against the running config knob by knob (by
knob_value spelling; Mojo's float String() is
shortest-roundtrip, verified on the sampler family's
awkward values, so the spelling is a faithful identity
for these values).

- Each changed behavior knob applies; the serve note
  (diag seam and the /debug/log ring) records
  settings_reload_applied knob=<KEY> old=<v> new=<v>.
- Each changed memory knob keeps its running value in
  the adopted config; the note records
  settings_reload_restart_required knob=<KEY>
  running=<v> requested=<v>. Nothing is silently held:
  every changed knob gets exactly one line, and a
  summary line (settings_reload_summary) follows when
  anything changed.
- An invalid candidate (unknown key, bad value, bad
  line) refuses the whole reload by that error's name
  (settings_reload_refused error=<...> in the note);
  the running config is untouched. The watch adopts
  the new stamp when an attempt is made, so a refused
  file does not re-refuse on every request; the next
  edit is the next attempt.
- The one cross-class rule: lookup (behavior) against
  dflash (memory) exclusivity is re-checked on the
  merged config; a merge that would violate it refuses
  the whole reload with load()'s own exclusivity
  string. (Serve refuses speculative flags at startup,
  so a running serve config has both off; the check
  keeps that invariant proof-shaped rather than
  assumed.)

## The classification, as implemented

The audit's table, knob for knob: 39 behavior knobs,
24 memory knobs, 63 total. The registry test asserts
the counts and that every knob's section is a real
settings section.

- [model] behavior (0): none
- [model] memory (10): MODEL_PATH, CONTEXT_LEN, GPU_BUDGET_BYTES, RMS_EPS, ROPE_BASE, LOGIT_SCALE, LOGIT_SOFTCAP, HEAD_DIM, HIDDEN, VOCAB
- [attention] behavior (3): ATTN_TILE_POSITIONS, ATTN_MAX_SPLITS, ATTN_SPLIT_SPAN_POSITIONS
- [attention] memory (0): none
- [kernels] behavior (5): GEMV_WAVE32, FUSE_QKV, FUSE_GATE_UP, FUSE_QKV_MIXED_V, GEMV_VDR
- [kernels] memory (0): none
- [prefill] behavior (5): PREFILL_GEMM_MIN_BATCH, GEMM_TILED_MIN_BATCH, PREFILL_BATCH_MIN_TOKENS, PREFILL_WMMA, PREFILL_WMMA_WIDE
- [prefill] memory (0): none
- [spec] behavior (5): SPEC_DEPTH, SPEC_BURST_MIN, SPEC_BURST_MAX, SPEC_VERIFY_MIN_T, SPEC_VERIFY_MAX_T
- [spec] memory (2): SPEC_DFLASH, SPEC_DRAFT_PATH
- [lookup] behavior (6): SPEC_LOOKUP, SPEC_LOOKUP_MAX_MATCH, SPEC_LOOKUP_MIN_MATCH, SPEC_LOOKUP_MAX_PROPOSALS, SPEC_LOOKUP_WINDOW, SPEC_LOOKUP_HISTORY
- [lookup] memory (0): none
- [load_plan] behavior (0): none
- [load_plan] memory (4): LOAD_PLAN, PREFIX_POOL_BYTES, LOAD_PLAN_MIN_CONTEXT_LEN, LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS
- [prefix] behavior (3): PREFIX_CACHE, PREFIX_MAX_BLOCKS, PREFIX_TOOL_CACHE_MAX
- [prefix] memory (1): PREFIX_BLOCK_TOKENS
- [sampler] behavior (4): SAMPLE_TEMPERATURE, SAMPLE_TOP_K, SAMPLE_TOP_P, SAMPLE_SEED
- [sampler] memory (0): none
- [dispatch] behavior (2): TUNED_DISPATCH, DISPATCH_TABLE
- [dispatch] memory (1): DISPATCH_ARCH
- [serve] behavior (6): SERVE_MAX_BODY_BYTES, SERVE_DEFAULT_MAX_TOKENS, SERVE_MAX_TOKENS, SERVE_MAX_CONTEXT_BYTES, SERVE_ATTACH_WARN_TOKENS, GPU_PEAK_BANDWIDTH_GBPS
- [serve] memory (6): SERVE_HOST, SERVE_PORT, SERVE_DEBUG_RING_LINES, SERVE_HISTORY_DIR, SERVE_MODELS_DIR, SERVE_BACKEND_TARGET

Where the code confirmed the audit's judgment calls:
PREFIX_POOL_BYTES is memory (the load plan prices the
pool as device bytes at load; the prefix store never
re-reads it). SERVE_DEBUG_RING_LINES is memory (the
ring is sized at ServeState construction).
DISPATCH_ARCH is memory (the tuned table is parsed and
resolved at model construction; the arch keys that
resolution). GPU_PEAK_BANDWIDTH_GBPS is behavior (a
reporting constant read per response).

## Proofs (host)

- Suite per commit, above; final tree 505 run, 505 passed
  (490 base + 15 lane tests).
- File-absent identity: config probe output
  byte-identical to the pristine base tree (cmp), and
  probe leg G re-proves absent-file identity on every
  suite run.
- Precedence per source: probe legs A (file only),
  A2 (sources named in the record), B (env wins,
  source=env).
- Refusals from the file with the env path's identical
  string: the unit test compares the strings directly;
  probe legs C (bad value), D (unknown key), E
  (unknown section), F (bad line) at process level.
- Live reload: plan-level tests (behavior applies with
  old/new named, memory refuses by name with the
  running value kept, mixed candidate does both,
  identical candidate is quiet, merged exclusivity
  refuses whole) plus the watch test (a rewrite fires
  once and the stamp is adopted). The serve runner
  compiles to the same target stage as the pristine
  base on this host (both stop at the pre-existing
  'target unknown' GPU limit of the authoring VM; the
  wiring itself type-checks).
- The reload's serve-surface behavior (the note lines
  in a live server's /debug/log ring) is proven at the
  plan level only in this lane; see the owed leg.

## The one owed card leg

A window leg launched from a settings file instead of
env: the runner started with MOJO_ENGINE_SETTINGS_FILE
pointing at a file that sets the model's knobs, the
golden gate run (teacher-forced 8/8,
GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1), and one
behavior knob changed through the file alone (for
example SAMPLE_TEMPERATURE in [sampler]) with the
change proven from the diag record: the
config.effective lines with source=file in the
runner's debug output, and the run's behavior matching
the knob. Until that leg runs, the settings file is
host-proven only.

## Disagreements and notes

- The audit's step order put the printout with the
  file layer; the lane split it into its own commit
  (SETTINGS 2) to keep one feature per commit. No
  design change.
- The audit named the reload refusal
  settings_reload_restart_required; the applied line's
  name (settings_reload_applied) and the summary and
  refusal note names (settings_reload_summary,
  settings_reload_refused) follow the same family.
- The first SETTINGS 2 suite run reached 499 counted
  tests with no failures, but the authoring VM
  restarted before its final line; the recorded
  verdict is from the complete re-run.
- No audit classification had to change: the table
  above is the audit's table, verified knob by knob
  against the module files.
