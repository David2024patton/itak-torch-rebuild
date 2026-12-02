# Tuner: the autotune sweep harness (2026-12-02)

Result: built and host-proven on lane/tuner (base 28e0606); the first card sweep is prepared, not run, and queues behind the pathways BF16 card stage.

## Why this exists

David's question, 2026-12-02: if we know the hardware numbers, shouldn't we be able to plug scripts in everywhere and let combinations run through a series of tests to find the maximum performance setting in every situation, instead of manual one-at-a-time tests?

That is what the beat-it waves were doing by hand: one route, one A/B, one filing, eleven times. The pathways program made the routes switchable (a settings registry, a data-driven dispatch table, a paths switchboard that refuses illegal combinations by name). The tuner is the machine that drives those switches: it enumerates the legal combination space from the registries themselves, runs every combination through a correctness referee first and a fixed timing battery second, and files a ranked results table.

The harness measures and ranks. It never promotes, never changes a default, and never grants a gate exception. Combinations that move the fingerprint are flagged NUMERICS-REVIEW, for David's call, in those words.

## What was built

`mojo-engine/tools/tuner/`, one job per file:

| File | Job |
| :--- | :--- |
| `textutil.mojo` | byte-level text helpers, the refusal-name reader, number parsing (incl. scientific notation), file IO |
| `log.mojo` | named log lines through the engine's diag seam, phase `tuner` |
| `registry.mojo` | the switch inventory, read from the registries at runtime; the lane overlay reader |
| `combine.mojo` | combinations and their enumeration (tiers 0/1/2); the operator-table serializer |
| `resolve.mojo` | the correctness referee: engine loaders + dispatch decisions; the route signature |
| `battery.mojo` | the fixed battery as data: stages, shapes, executors, golden records and verdicts |
| `ledger.mojo` | the resumable run ledger (ledger.jsonl + ledger.md, one row per combination per stage) |
| `report.mojo` | the ranked report; the bench/RUNS.md index generator; the bench/CURRENT.md section generator |
| `runner.mojo` | the driver: host, prepare-card, record, report, inventory modes; prepared card scripts |
| `main.mojo` | the entry point |
| `scan_lanes.sh` | reads held routes out of lane worktrees into an overlay file |
| `run_host.sh` | host mode under the clean environment the referee requires |
| `run_tuner_tests.sh` + `test_tuner.mojo` | the harness's own suite: 14 tests, all passing |
| `golden_records.txt` | frozen golden records per route signature (a signature earns one only by David's grant) |
| `standing_facts.txt` | the cited figures bench/CURRENT.md renders |
| `run_headlines.txt` | one-line results for bench/RUNS.md, for filings without their own `Result:` line |

The tuner lives outside `tests/` on purpose: the engine suite's runner refuses any test file its module lists do not claim, and the harness must not disturb the engine suite. It proves itself with its own runner instead.

## How enumeration works (nothing hand-copied)

The inventory is built at runtime from:

- `config.settings.knob_specs()`: every editable knob's name, section, and reload class, as data. On this base: **74 knobs**.
- The config modules' own parsers: a knob is a boolean switch iff its module parses it with `parse_flag`. The inventory scans `src/config/<section>.mojo` (the registry's sections name the files, one to one) for those call sites. On this base: **22 boolean switches**.
- `dispatch.table.seeded_table()`: every site, key, and variant row as data. On this base: **9 sites, 19 (site, variant) pairs, 64 rows**.
- The paths switchboard: `src/config/paths.mojo` is **absent on this base** (it lives in the unlanded lane/paths-bf16), and the inventory records that absence by name instead of pretending the routes exist here.
- A lane overlay (`scan_lanes.sh`): routes named in unlanded lanes' registry sources but not in this tree. On this base: **16 held routes**, including `attn_gqa_splitdot` (lane beat-it-attn12) and the paths routes `cache_f32`, `cache_bf16`, `cache_f16`, `cache_fp8`, `cache_i8`, `cache_fp4`, `layout_contiguous`, `layout_paged`, `act_f32`, `act_bf16`, `act_f16`, `dequant_bf16`, `matmul_f16`, `matmul_f32`, and the `reference` preset. Held routes are reported with the flag UNBUILT; they are never combinations this tree can run. The dispatch fallback (`reference`) is a standing route by the table's own constant and is never held.

A combination is one switch assignment: knob values, and optionally one dispatch site forced to one variant through an operator table (the engine's own mechanism; the harness serializes the seeded table with the site's rows rewritten, so a force is judged by the same parser and resolver the engine uses).

- **Tier 0**: the standing default. 1 combination.
- **Tier 1**: singles. Per boolean knob, the two explicit sets (on, off) — the unset state is the default combination itself, and explicitness is itself an operator state in this engine (the `*_set` records steer dispatch by name): 44. Plus one site force per (site, variant) pair, losers included: 19. Tier 1 total: 63.
- **Tier 2**: pairs. Per unordered pair of distinct boolean knobs, the four explicit state pairs: 4 × C(22, 2) = 924.

**Combination space on the base tree, from the tool: 64 at tiers 0–1; 988 at tiers 0–2.**

## The referee (correctness first)

A combination earns a timing run only by resolving through the engine's own code, in the engine's own order: its knob sets parse as a settings file (`parse_settings_text`), the values load (`EngineConfig.load_from`), the loaded config resolves through the dispatch table (`dispatched_flags`), and a site-forced combination is asked by name at every key of its site (`variant_decision`). A refusal at any step is the verdict: REFUSED, with the refusal's name extracted from the error itself. Nothing re-implements a check the engine has.

The referee also names the resolved route: a signature over the EffectiveFlags the runners would thread into the model. Combinations sharing a signature run the same routes; the sweep times the first and records the rest as SKIPPED-DUPLICATE of it.

Referee verdicts on this base (host runs, 2026-12-02):

- Tiers 0–1 (64): **22 canonical, 2 refused, 40 duplicates.**
  - `site-decode.gemv-wave32` → REFUSED `dispatch_loser` (forcing a measured loser).
  - `knob-prefill_wmma_wide-on` → REFUSED `mojo_engine_config: MOJO_ENGINE_PREFILL_WMMA_WIDE requires MOJO_ENGINE_PREFILL_WMMA` (a cross-knob dependency in the engine's own loader, invisible until the combination is actually resolved).
- Tiers 0–2 (988): **98 canonical, 44 refused, 846 duplicates.** The pair tier earns its keep with a refusal no single can see: `MOJO_ENGINE_SPEC_LOOKUP` and `MOJO_ENGINE_SPEC_DFLASH` together → REFUSED (each selects a draft source; set only one). The other 42 pair refusals are the WMMA_WIDE dependency in pair form.
- The referee refuses to run under a contaminated environment by name (`tuner_env_not_clean`): the EnvView seam reads the process environment over the file layer, so a stray `MOJO_ENGINE_*` variable would silently rewrite every combination. `run_host.sh` clears them.
- Resume is proven: re-running a sweep id appends nothing (the host-dry ledger held at exactly 64 rows across a re-run); a malformed ledger line refuses by name (`tuner_ledger_malformed`, naming the line) rather than being read approximately.

## The battery (fixed order, fixed shapes)

Every canonical combination runs the same battery; the shapes are constants of the battery and are recorded in every result row.

1. **resolve** (host): the referee above.
2. **golden** (card, `tests/server_proof_gpu_generate.mojo`): teacher-forced first-8 against the combination's applicable golden record. A combination whose storage or numerics legitimately move tokens runs under its own frozen record when one exists (records live in `tools/tuner/golden_records.txt`, keyed by route signature; a signature earns one only by David's grant). With no record, a divergence is flagged NUMERICS-REVIEW with the first differing index and both token lists recorded — never auto-passed, never auto-promoted. Diverging from its OWN record is GOLDEN_FAIL.
3. **fingerprint** (card, `tests/server_proof_prefill.mojo`): the fingerprint pair at 512 and 1,022 with distances from the reference pair (369.1010090652853 / 99.85849310085177) and the worst per-element drift measured.
4. **prefill** (card, same executor): prefill tok/s at 512 and 1,022.
5. **decode** (card, `tests/server_proof_decode_price9.mojo`): plain decode tok/s.
6. **decode_attn** (card, stored-depth legs at 18 / 512 / 2,048 stored): only for combinations that touch attention or the cache.
7. **draft** (card, `tests/server_proof_verify_resident.mojo`): draft effective tok/s at histories 20 and 2,100, only for combinations that touch the spec path.

The default combination runs every leg: it is the referee baseline every other row is read against.

## The report

Per shape, the measured combinations ranked by speed, fastest first. Every row carries its golden verdict, its fingerprint pair and distances, and its flags: NUMERICS-REVIEW (golden divergence, or per-element drift beyond the gate bound 1e-6, or a moved fingerprint pair with no drift on record), REFUSED with the refusal name, UNBUILT for held routes. Refused combinations and duplicates get their own sections, with names, never silence.

## The bench pages (David's runs-index ask, 2026-12-02)

- `bench/RUNS.md`: the index of every recorded run — one row per bench filing (date and title read from the filing itself; headline from the filing's own `Result:` line when it carries one, else `tools/tuner/run_headlines.txt`, seeded from the filings' own numbers for waves 1–12, the head-to-head baseline, the settings and verify-wrap proofs, the pathways filings, the batch-invariance and bisect filings, and the OTEL exporter) plus one row per sweep ledger. Seeded index: 145 filing rows. Note: the brief named `mojo-engine/bench/`; this tree's filings live in the repo-root `bench/` (there is no `mojo-engine/bench/` in the tree), so the index and stats page live with the filings they index.
- `bench/CURRENT.md`: the standing stats page — promoted defaults with their speeds per shape, the standing fingerprint pair, the gate's named exceptions, best-known per shape across all measured combinations (flagging any that are not the default, and why), and the cache price lines per path. Every figure carries its filing, from `tools/tuner/standing_facts.txt` (a fact without a filing is not rendered). Generated sections sit between tuner markers; hand-written notes outside the markers are preserved byte for byte across regenerations (proven by self-test and by the seeded page).

## Host proof

- Tuner self-tests: **14/14 pass** (`bash tools/tuner/run_tuner_tests.sh`): standing variants found at their sites; boolean derivation from the parsers; held routes by name (splitdot, cache_f32, cache_bf16) with a base-rowed variant never held; the paths absence named; enumeration shape from the inventory (counts, unique ids, pair formula); operator-table serializer round-trip through the engine's own parser with identical decisions; planted illegal combinations refuse by name (loser force, garbage knob value); default resolves with a stable signature and an explicit arena opt-out moves it; ledger resume and malformed-line refusal; report ranking and flag rules on a synthetic set (drift 2e-6 flags, 5.96e-07 does not); golden verdicts (own record, reference, NUMERICS-REVIEW with the divergence index, GOLDEN_FAIL); battery conditional legs; a planted filing appears in RUNS.md; CURRENT.md regeneration preserves a hand note.
- Host dry run: `bash tools/tuner/run_host.sh host-dry 1` — inventory, enumeration, referee, ledger, ranked report, and the bench refresh, end to end (numbers above).
- Record mode proven: a filed-back prefill row for the default combination lands in the ledger and the regenerated report ranks it (468.86 in the Prefill @512 table).
- prepare-card proven: 22 step scripts (one per canonical combination) written under the sweep's `steps/`, each carrying the RUNBOOK discipline as named steps (phase lock, tree staging, tenant drain, golden gate, stage runs, record-back, tenant restore) and each refusing to run without `TUNER_CARD_CONFIRM=1` — verified by executing one: it exits 2 with `tuner_card_not_confirmed`. Preparation only; no card work was run.
- Engine suite with the harness present: the full suite ran green in the lane (`tests/run_tests.sh` completed with `run_tests: PASS`, exit 0). The tree's standing count at this base is 615 (bench/mojo-engine-otel-exporter-2026-12-02.md); the harness adds no files under `tests/` (its tests live in `tools/tuner/` under their own runner), so the suite it ran is the standing suite, undisturbed.

## First card sweep: cost and command

Measured components (from existing filings): one CPU model load is 8,473 ms on the rebased exporter tree and 10,251 ms on the original run (bench/mojo-engine-otel-exporter-2026-12-02.md); the teacher-forced golden gate harness totals 336 ms (base) / 363 ms (lane) once running (bench/mojo-engine-beat-it-verify10-2026-12-01.md). The battery's card stages run as separate executor processes, each paying its own load (the same weight file read plus device upload on the card; same order of magnitude). Estimate, labeled as such: 4–5 process starts per combination ≈ 45 s of loads, plus leg compute at the filed speeds (the history-2,100 draft session is the longest leg, tens of seconds), for **roughly 2–4 minutes per canonical combination**. The first sweep covers the 22 canonical tier 0–1 combinations: **an estimated 45–90 minutes of card time**, plus one tenant drain/restore cycle. Tier 2's 76 additional canonical pairs would add an estimated 2.5–5 hours, which is why the first sweep is tiers 0–1.

Exact commands (from the mojo-engine directory, pixi on PATH):

```bash
# host stage: enumerate, referee, prepare (resumes if re-run)
bash tools/tuner/run_host.sh first-card 1
~/mojo-probe/bin/pixi run mojo run -I src -I tools tools/tuner/main.mojo prepare-card \
    --sweep first-card --out tools/tuner/runs/first-card \
    --overlay tools/tuner/runs/first-card/overlay.tsv

# in the card window, under the RUNBOOK discipline, per combination:
TUNER_CARD_CONFIRM=1 bash tools/tuner/runs/first-card/steps/<combination>.sh
# each stage's result files back through record mode, e.g.:
~/mojo-probe/bin/pixi run mojo run -I src -I tools tools/tuner/main.mojo record \
    --sweep first-card --out tools/tuner/runs/first-card \
    --combo <combination> --stage prefill --verdict MEASURED \
    --detail "prefill512=<tok/s>;prefill1022=<tok/s>"
```

The first card sweep queues behind the pathways BF16 card stage already running; nothing in this lane touches the card.

## Stopped and named

- The paths switchboard and the wave-12 splitdot route are not in this base tree (both are unlanded lanes), so their routes enter the sweep as held UNBUILT rows, not combinations. When those lanes land, the same inventory reads them as first-class routes with no harness change: the enumeration base is whatever tree the harness runs on.
- Value knobs (sampler temperatures, context sizes, draft depths) are inventoried but not swept as combinations in this build: the combination space as specified is the boolean switch surface plus dispatch forces. A value-axis sweep is a named extension, not a silent omission.
- David's 2026-12-02 compliance convention (a licenses folder plus an imports ledger in every repo that takes in third-party code or data, starting with the engine repo) is noted for the parent: the tuner itself imports no third-party code or data (its facts are David's own filings, its inventory is the engine's own registries), but the repo-level licenses folder for the engine's existing upstreams (Modular Apache-2.0, llama.cpp MIT) is repo work outside this lane's brief and was not started here.
