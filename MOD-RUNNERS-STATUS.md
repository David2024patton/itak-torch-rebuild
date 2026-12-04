# MOD-RUNNERS-STATUS

Task: modularity step 5 — split src/runner/generate_main.mojo
and src/runner/serve_main.mojo into per-feature packages.
Zero behavior change. Host-only lane.

## State: LANDED on mojo-max-engine (2026-12-03)

- Landed head: see the landing addendum in
  mojo-engine/bench/mojo-engine-mod-runners-2026-12-02.md.
- Landing base: fa48ed0c (gpu_layer split landing) — the
  lane's three commits were rebased onto it with the
  re-derivation described in the addendum.
- Original lane base: mojo-max-engine
  6440d0a08a5eb39cfbd5eabbbd5063c36db98955 (IQ real-file
  filing on top of the tuner landing c9049a11).
- Branch: lane/mod-runners (worktree ~/workspace/lanes/mod-runners).

## What landed in the lane

- The split was built by an earlier builder whose run ended
  without a report; it sat uncommitted in the worktree. The
  second finisher assessed it (complete and coherent, no
  repair needed), proved it, and committed it.
- src/runner/generate/ package: helpers (46), report (79),
  gpu_phases (226), spec_cpu (113), lookup_cpu (99),
  gpu_lookup (185), gpu_spec (220), gpu_run (156),
  __init__ (15). Facade generate_main.mojo: 1,318 -> 373.
- src/runner/serve/ package: helpers (31), state (138),
  generate_timed (214), chat (201), registry (99),
  mcp (148), dispatch (224), __init__ (15). Facade
  serve_main.mojo: 1,125 -> 338.
- Relational map refreshed in-lane (INVENTORY MJ-RUNNER
  split note, MJ-SERVE citation gains runner/serve/).
  No node or wire added or removed on the lane base
  (97 nodes / 154 wires there). On the merged tree the
  citations were re-applied to the current INVENTORY rows
  and the visuals regenerated (the citation text is
  rendered data): the repo validator recounts 99 nodes /
  166 wires (149 live), VALIDATION clean.
- Filing: mojo-engine/bench/mojo-engine-mod-runners-2026-12-02.md.

## Proof

- Byte fidelity: all 37 top-level spans (18 generate,
  19 serve) byte-identical before/after; every original
  comment line survives.
- Suite: 673 run / 673 passed / 0 failed on the split tree,
  identical to the base record. The monolithic run was
  killed at file 35 of 90 by an agent runtime restart
  (zero failures to that point) and completed piecewise
  with the suite's own commands and tail phases verbatim;
  an earlier attempt's gate compile died on a full /tmp
  tmpfs from this lane's own proof worktree (environment
  fault, disclosed in the filing). Logs kept uncommitted
  in the lane root.
- Process proof: seven base-vs-split cases per runner pair
  byte-identical on stdout, stderr, and exit code,
  including the MOJO_ENGINE_DEBUG=1 effective record (the
  settings printout) and both runners' named refusals.
- Telemetry one-shot: a local listener captured the refusal
  POST from both trees' binaries (888-byte OTLP body,
  engine.refusal span; identical except per-process ids
  and timestamps). The one-shot path still fires.
- Card implication: none run. The next card window on the
  merged tree re-runs its golden gate first, as always.

## Seams

- No seam proved unsplittable. Every section split clean.
- The serve accept loop stays whole in the facade by
  design (it is the entry point, not a feature section);
  no package module exceeds 226 lines (230 after the
  landing re-derivation threaded the upstream-attention
  flag through gpu_phases).

## Landing proof (merged tree, 2026-12-03)

- Re-derivation: since the lane base, Half B threaded 11
  prefill_attn_upstream_bf16 lines through the monoliths
  (10 in generate_main, 1 in serve_main), all additive.
  Each was re-derived into its split home (gpu_phases x4,
  gpu_lookup x1, gpu_spec x1, gpu_run x3, generate facade
  run() x1, serve generate_timed x1); the deeper-indented
  eff.cache_dtype call sites that did not gain the
  argument were left untouched. No new top-level body
  appeared on the merged tree, so no placement call was
  needed.
- Span proof against fa48ed0c's monoliths: all 34
  def/struct spans (15 generate + 19 serve; 37 counting
  the 3 comptime constants the lane counted as spans)
  byte-identical, in-file order preserved; all 258
  original comment lines (122 generate + 136 serve)
  survive.
- Process proof repeated on the merged tree: binaries
  built from fa48ed0c and from the landed tree; the seven
  cases per runner pair byte-identical on stdout, stderr,
  and exit code (ALL CASES BYTE-IDENTICAL), including the
  MOJO_ENGINE_DEBUG=1 effective record: 84 effective
  lines on both trees, PREFILL_ATTN_UPSTREAM_BF16=False
  present, registry unchanged at 83 knobs.
- Telemetry one-shot: listener captured the refusal POST
  from both trees' binaries, 888-byte OTLP body carrying
  the engine.refusal span; bodies identical after
  scrubbing per-process trace/span ids and timestamps.
- Suite on the landed tree: pre-gates passed (wave_c
  extraction, test-list self-test, WMMA disassembly gate,
  GPU spec compile gate); TestSuite files 734 run / 734
  passed / 0 failed (95 files, run piecewise with the
  suite's own per-file commands after a runtime restart
  killed the monolithic run at file 15; per-file logs in
  the landing work record); diag phase 3/3; config
  probes 11/11 rc=0; engine hello OK. Exit status: every
  phase rc=0, the suite's own fail lines never fired.
- Card implication: these are device-path-adjacent files
  only by construction calls; the split is a pure code
  move and the next card window re-runs its golden gate
  first, as always.

Correction (2026-12-04): the landing record's 'config probes 11/11' understates the suite at dcb07789, which wires 12 probe_config sections in tests/run_tests.sh; the correct figure is 12/12 rc=0, as later records in this tree read.
