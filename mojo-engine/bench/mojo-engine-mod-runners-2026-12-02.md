# Modularity step 5: the runner pair split (2026-12-02)

David's order (2026-11-30): one core pulling modules in; every
section its own module, so an edit touches the little file.
Step 5 of the sequence in bench/mojo-engine-modularity-audit-
2026-11-30.md (giant 3): the two runners, src/runner/
generate_main.mojo and src/runner/serve_main.mojo, become a
thin facade each over a per-feature package. Pure code motion:
no numerics change, no route change, no knob change, no
default change, no printed-line change.

## Base and head

- Base: mojo-max-engine 6440d0a0 (the IQ real-file filing on
  top of the tuner landing c9049a11).
- Lane: lane/mod-runners.
- Sizes at base, re-measured: generate_main.mojo 1,318 lines,
  serve_main.mojo 1,125 lines (the audit read 920 / 997 at
  its base; waves 10-12, the pathways threading, and the
  telemetry exporter landed in them since).

## Inherited state (named, not hidden)

The split itself was built by an earlier builder on this lane
whose run ended without a report, leaving the finished split
uncommitted in the worktree (both mains modified, both
package directories new, no commits). The second finisher
assessed that state before touching it: inventory, facade
shape, and the span-by-span byte check below. Verdict: the
inherited split was complete and coherent; no repair and no
redo was needed. What this filing's author added is the
proof, the map refresh, and the commits.

## The split

Each runner file is now the thin entry facade: `mojo run`
addresses the file, so run() and main() stay in it, and the
feature sections live in a package beside it, re-exported
through the package __init__ so runner.generate and
runner.serve mirror the old modules' surface. No caller was
edited (nothing in the tree imports the runners' internals;
the compile gate builds generate_main by path, unchanged).

- src/runner/generate_main.mojo: 1,318 -> 373 lines (header,
  run(), main()).
- src/runner/generate/: helpers 46, report 79, gpu_phases
  226, spec_cpu 113, lookup_cpu 99, gpu_lookup 185,
  gpu_spec 220, gpu_run 156, __init__ 15.
- src/runner/serve_main.mojo: 1,125 -> 338 lines (header,
  run(), main()).
- src/runner/serve/: helpers 31, state 138, generate_timed
  214, chat 201, registry 99, mcp 148, dispatch 224,
  __init__ 15.

The invariants ride in the moved spans, in the same call
order: the telemetry one-shot refusal catch in each facade's
main() (report_refusal_oneshot on the raw-env endpoint), the
paths threading (eff.cache_dtype passed as the final _run_gpu
argument in the generate facade; the serve side's two
eff.cache_dtype uses inside the moved _run_generation /
_generate_timed_device spans), and the wave-10/11/12 flag
plumbing (verify_resident, gemv_q5k_hoist,
prefill_attn_gqa_splitdot through the _gpu_generate_phase /
_gpu_prefill_phase spans, now in generate/gpu_phases.mojo).

## Proof (host)

- Byte fidelity: a span-by-span script check (top-level
  comptime / def / struct spans, each with its attached
  comment block) against the base files: generate 18/18
  spans byte-identical, serve 19/19 spans byte-identical,
  and every original comment line survives (comment lines
  122 -> 155 and 136 -> 168; the growth is the split notes
  and package headers). Both __init__ files hold only
  comments and imports.
- Suite: 673 run / 673 passed / 0 failed on the split tree,
  identical to the base record at 6440d0a0 (670 over the 90
  assembled TestSuite files plus test_diag's 3 counted again
  in the seam-on diag phase, the suite's own accounting).
  Method, stated plainly: the first launch's GPU_SPEC gate
  compile failed on a full /tmp tmpfs caused by this lane's
  own base-proof worktree checkout (a 512 MB tmpfs; an
  environment fault, not a tree defect); the worktree moved
  to the home filesystem and the suite relaunched. The
  relaunched monolithic run passed both shell self-tests and
  both gates, then was killed at file 35 of 90 by an agent
  runtime restart with zero failures in everything that had
  run (220 tests). The suite was completed piecewise with
  run_tests.sh's own per-file commands in list order (files
  36-90, 450 tests) and its tail phases verbatim: diag
  seam-on 3/3, all 12 config probes PASS, engine hello PASS.
  Totals summed from the logged per-file summaries; logs kept
  uncommitted at ~/workspace/lanes/mod-runners/suite-split.log
  and suite-split-completion.log.
- Process proof (binaries built from both trees with the
  compile gate's flags, run under env -i): seven cases per
  runner pair, stdout + stderr + exit code byte-identical
  base vs split: generate clean-env (RUNNER / MODEL_PATH /
  the named gguf_io_error refusal, exit 2), generate with
  MOJO_ENGINE_DEBUG=1 (the 89-line seam-on effective record
  is the settings printout leg: identical), generate with a
  bad knob value (named config refusal), generate with an
  unknown settings-file key (settings refusal), serve
  clean-env (tokenizer-load refusal), serve with
  MOJO_ENGINE_SPEC_DFLASH=1 (the named spec_serve_unsupported
  refusal from the facade's own run()), and generate with an
  OTEL endpoint set plus a config refusal.
- Telemetry one-shot: for that last case a local HTTP
  listener captured the one-shot POST from BOTH trees'
  binaries: an 888-byte OTLP body carrying the engine.refusal
  span and the refusal text, identical except the per-process
  trace/span ids and timestamps. The one-shot path in each
  facade's main() catch still fires.
- Map refreshed in-lane: INVENTORY MJ-RUNNER carries the
  split note; MJ-SERVE's citation gains the runner/serve/
  package. A pure move: no node or wire added or removed,
  97 nodes / 154 wires stand (recounted at the tuner
  landing; this lane re-verified the wire rows count 154).

## Card implication

None run. The runners are every card window's entry points,
so the next card window on the merged tree re-runs its
golden gate first, as always, before any speed claim stands
on the split tree. The GPU_SPEC compile gate already builds
the split generate runner for gfx1100 inside this lane's
suite proof.

## Seams

- No seam proved unsplittable. Every section split clean.
- Honest size note: the facades stay at 373 / 338 lines,
  most of it the standing header commentary plus run()
  itself (the serve accept loop is one coherent body and
  stays whole in the facade by design: it is the entry
  point, not a feature section). The largest package
  modules are generate/gpu_phases.mojo (226) and
  generate/gpu_spec.mojo (220); no module exceeds 226 lines.

## Landing addendum (2026-12-03): landed on fa48ed0c

The lane's three commits were rebased onto fa48ed0c (the
gpu_layer split landing: Stage 3 on IQ4_XS on Half B on
Stage 2 on the relational-map package). The package files
applied cleanly; only the two facades conflicted and were
resolved with the lane's facade versions.

Reconciliation: the merged tree's runner monoliths differ
from the lane base by exactly 11 inserted lines, all of
them Half B's prefill_attn_upstream_bf16 threading (10 in
generate_main.mojo, 1 in serve_main.mojo; pure additions,
no line edited or removed). Each was re-derived into its
split home with a function-scoped anchored insertion:
gpu_phases x4 (the _gpu_generate_phase and
_gpu_prefill_phase signatures and their inner calls),
gpu_lookup x1, gpu_spec x1, gpu_run x3 (the _run_gpu
signature and both phased-construction calls), the
generate facade's run() x1, and serve generate_timed's
_run_generation x1. Two deeper-indented eff.cache_dtype
call sites (in _run_gpu_lookup, _run_gpu_spec, and
_run_generation) did NOT gain the argument on the merged
tree and were left untouched. No merged-tree edit created
a new top-level body, so no placement call was needed.
The invariants survive in the same call order: the
telemetry one-shot catch in each facade's main(),
eff.cache_dtype as the final _run_gpu argument in
generate and at serve's two _run_generation /
_generate_timed_device sites, and verify_resident,
gemv_q5k_hoist, prefill_attn_gqa_splitdot flowing through
gpu_phases.

Merged-tree proof, all repeated at the landing:

- Span identity: every top-level def/struct span of
  fa48ed0c's two monoliths (15 generate + 19 serve; 37
  counting the 3 comptime constants the lane counted as
  spans) is byte-identical in the split union, in-file
  order preserved; all 258 original comment lines
  (122 + 136) survive; the comptime constants survive
  verbatim.
- Process proof: runner binaries built from fa48ed0c and
  from the landed tree; seven cases per runner pair
  (clean env, DEBUG=1 effective record, bad-knob refusal,
  unknown settings key refusal, serve clean, serve
  spec refusal, OTEL refusal) byte-identical on stdout,
  stderr, and exit code. The DEBUG=1 record carries 84
  effective lines on both trees and shows
  PREFILL_ATTN_UPSTREAM_BF16=False; the registry is
  unchanged at 83 knobs.
- Telemetry one-shot: a local listener captured the
  refusal POST from both trees' generate binaries:
  888-byte OTLP bodies carrying the engine.refusal span,
  identical after scrubbing trace/span ids and
  timestamps.
- Map: citations only. The validator recounts the merged
  rows at 99 nodes / 166 wires (149 live), VALIDATION
  clean; tree-data.json and the visual index were
  regenerated because the MJ-RUNNER citation text is
  rendered data.
- Suite: 734 TestSuite + 3 diag, all passing, exit 0 on
  every phase (pre-gates, 95 TestSuite files piecewise
  with the suite's own per-file commands after a runtime
  restart killed the monolithic run at file 15, diag
  seam-on 3/3, config probes 11/11, engine hello OK).
  The split adds no tests; the totals equal the
  fa48ed0c close-out record exactly.

Correction (2026-12-04): the landing record's 'config probes 11/11' understates the suite at dcb07789, which wires 12 probe_config sections in tests/run_tests.sh; the correct figure is 12/12 rc=0, as later records in this tree read.
