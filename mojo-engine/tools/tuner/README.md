# Tuner: the autotune sweep harness

The beat-it waves each hand-built one route and hand-ran one A/B. The tuner is the machine that replaces that: it enumerates the engine's legal switch combinations from the registries themselves, runs each through the correctness referee first and then a fixed timing battery, and files a ranked results table.

The harness measures and ranks. It never promotes, never changes a default, and never grants a gate exception. Combinations that move the fingerprint are flagged NUMERICS-REVIEW, for David's call, in those words.

## Modules (one job per file)

| File | Job |
| :--- | :--- |
| `textutil.mojo` | byte-level text helpers, the refusal-name reader, file IO |
| `log.mojo` | named log lines through the engine's diag seam (phase `tuner`) |
| `registry.mojo` | the switch inventory, read from the registries at runtime; the lane overlay reader |
| `combine.mojo` | combinations and their enumeration (tiers 0/1/2) |
| `resolve.mojo` | the correctness referee: engine loaders + dispatch decisions, refusals by name |
| `battery.mojo` | the fixed battery as data: stages, shapes, golden records and verdicts |
| `ledger.mojo` | the resumable run ledger (ledger.jsonl + ledger.md) |
| `report.mojo` | the ranked report, the bench/RUNS.md index, the bench/CURRENT.md sections |
| `runner.mojo` | the driver: host, prepare-card, record, report, inventory modes |
| `main.mojo` | the entry point |
| `scan_lanes.sh` | reads held routes out of lane worktrees into an overlay file |
| `run_host.sh` | host mode with the clean environment the referee requires |
| `run_tuner_tests.sh` | the harness's own test suite |
| `test_tuner.mojo` | the harness's proofs |
| `golden_records.txt` | currently holds no active route records (the standing reference record lives in battery.mojo `reference_first8()`); a route earns an uncommented line here only when David grants it |
| `standing_facts.txt` | the cited figures bench/CURRENT.md renders |
| `run_headlines.txt` | one-line results for bench/RUNS.md, for filings without their own `Result:` line |

## The battery (fixed order, fixed shapes)

1. **resolve** (host): the combination resolves through the engine's own loaders, or refuses by name.
2. **golden** (card): teacher-forced first-8 on the battery's three fixed prompts against the combination's applicable golden records. No record + divergence = NUMERICS-REVIEW with the divergence recorded; never auto-passed.
3. **fingerprint** (card): the fingerprint pair at 512 and 1,022, distances from the reference pair (368.83943708986044 / 99.86595419794321, the standing pair since Wave 12's landing; the split-dot OFF route reads the old pair, 369.1010090652853 / 99.85849310085177), worst per-element drift.
4. **prefill** (card): tok/s at 512 and 1,022.
5. **decode** (card): plain decode tok/s.
6. **decode_attn** (card): decode tok/s at 18 / 512 / 2,048 stored, only for combinations touching attention or the cache.
7. **draft** (card): draft effective tok/s at histories 20 and 2,100, only for combinations touching the spec path.
8. **long_context** (card): prefill tok/s at 4,096, the long-context shape.

The default combination runs every leg: it is the referee baseline.

## Runs

Host proof (enumeration, referee, ledger, report, bench refresh):

```bash
bash tools/tuner/run_host.sh            # sweep id host-dry, tier 1
bash tools/tuner/run_tuner_tests.sh     # the harness's own suite
```

Re-running a sweep id resumes from its ledger: recorded stages are not re-run. Card stages are prepared, never executed, by `prepare-card` mode: one script per canonical combination under the sweep's `steps/`, carrying the RUNBOOK discipline as named steps and refusing to run without `TUNER_CARD_CONFIRM=1`. Steps and stages the harness cannot perform itself are not echoed as if done: each refuses loudly by name (`tuner_card_step_unwired` / `tuner_card_stage_unwired`, exit 3), so a prepared script never exits 0 having only echoed. A card window files results back with the `record` mode; the report regenerates from the ledger.

Filing a card result (the RUNBOOK record example): every card-stage record carries its provenance in the detail, and `record` refuses without it (`tuner_record_unprovenanced`):

```bash
pixi run mojo run -I src -I tools tools/tuner/main.mojo record \
  --sweep first-card --out tools/tuner/runs/first-card \
  --combo default --stage decode --verdict MEASURED \
  --detail 'decode=40.5;commit=<40-hex commit the numbers were measured at>;executor=tests/server_proof_decode_price9.mojo (plain decode legs);log_sha256=<64-hex sha256 of the executor output log>'
```

The `executor=` value must equal `battery.mojo`'s `stage_executor` for the stage exactly. Golden records carry one `observed_<prompt-id>=` first-8 per battery prompt (factual_capital, factual_science, factual_history) beside the same three provenance keys; fingerprint records carry fp512/fp1022/dist512/dist1022/drift_max, and the distances are recomputed from the fp values before filing.

## The bench pages

`bench/RUNS.md` is the index of every recorded run (filings plus sweep ledgers); `bench/CURRENT.md` is the standing stats page. The report stage regenerates both: RUNS.md wholesale from the filings and ledgers, CURRENT.md only between its `tuner` markers, so hand-written notes survive regeneration byte for byte.
