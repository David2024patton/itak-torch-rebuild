# Wave TESTLIST-SPLIT: the test list goes per-module (2026-11-30)

Step 1 of the modularity restructure sequence in
bench/mojo-engine-modularity-audit-2026-11-30.md (giant 5),
under David's modularity order of 2026-11-30 14:37 EST: one
core pulling modules in, every section its own module with its
own small files. This lane is first among the splits because
every later lane must edit run_tests.sh; the split removes the
conflict surface before the big moves.

Base: mojo-max-engine 42bf4f9. Branch lane/testlist-split.
Commits: e630f50 (mechanism), 83946d1 (wiring), this filing.

## The problem, as found

tests/run_tests.sh line 38 was a single 1,927-character line
listing all 64 TestSuite files in one `for t in ...` header.
The conflict record matches the shape: the L1-GPU integration's
only conflict was this line, and the ten-lane integration's
probe-section damage in this file was repaired by verbatim
splice more than once. One shared line that every lane appends
to is the modularity disease in miniature.

## The chosen shape

- tests/lists/<module>.txt: one small list file per module,
  one test file name per line (# comments and blank lines
  ignored). Fifteen modules: core, config, kernels, gguf, ops,
  tokenizer, kv, attention, generate, model, gpu, serve, spec,
  sampler, dispatch. The names mirror the src/ module folders;
  core holds the suite's own trust machinery (test_diag, the
  diag seam's tests, and test_poison_gates, the negative
  controls for the correctness judges).
- tests/test_list.sh: the assembler, and the only place the
  module order lives. It reads the lists in that order and
  prints the run order (tests/<name> paths, one per line) for
  the driver. Module order is the order of first appearance in
  the pre-split line, so the diag and config tests still run
  first; inside each module, file order is the pre-split
  relative order, unchanged.
- run_tests.sh is the core: it runs the mechanism self-test
  beside the Wave E one, assembles the list with the helper,
  and loops. The loop body, both compile gates (WMMA
  disassembly, GPU_SPEC), the diag seam-on run, every config
  probe section, and the engine hello are byte-identical to
  the pre-split script. The git diff for run_tests.sh is
  +15 / -1 lines; the -1 is the giant line. Longest line in
  the script is now 108 characters.

Why this shape, against the two alternatives:

- The audit sketched one tests/test_list.txt. One shared list
  file is still one shared file: every future lane appends to
  the same place and the conflict surface survives, smaller.
  Per-module lists put the claim in the module's own little
  file, which is the shape David ordered; a lane that adds a
  test now edits its own module's list and nothing else.
- Declarations inside src/<module>/ were rejected: the test
  files live in tests/, and the claim belongs beside the
  files it claims. Moving 64 test files into module folders
  was out of this lane's scope and would have churned every
  gate script's paths for no behavioral gain.

Ownership calls, each from the test file's own header (code
beats the wave names): test_gate_up_gpu_helpers and
test_qkv_gpu_helpers belong to kernels (their headers name
src/kernels/gate_up_gemv.mojo and src/kernels/qkv_gemv.mojo);
test_gpu_embedding_vm belongs to ops (src/ops/gpu_embedding);
test_load_plan and test_device_kv_checkpoint belong to gpu
(src/gpu/load_plan.mojo, the device KV checkpoint plan);
test_poison_gates belongs to core (it imports
generate.sampler and serve.factsheet precisely because it
tests the judges, not a feature).

## The alarm design

Assembly is the completeness gate. A test that no list claims
must never silently not run, and a claim that points nowhere
must never silently pass, so the assembler refuses loudly by
name (stderr, exit 1) on:

- test_list_missing_list: a module in the order has no list
  file.
- test_list_unwired_list: a tests/lists/*.txt exists that no
  module in the order claims (the pair of checks means a new
  module list cannot be dropped in unwired, and a wired
  module cannot lose its list silently).
- test_list_bad_entry: an entry that is not a test_*.mojo
  file name.
- test_list_missing_file: a listed file is not on disk.
- test_list_duplicate_claim: a file claimed more than once;
  the message names both claiming modules.
- test_list_unclaimed_file: a test_*.mojo on disk claimed by
  no list; every unclaimed file is named before the failure,
  so one run shows the whole gap.

## Mechanism tests

tests/test_list_check_test.sh (pure shell, synthetic fixture
trees, no toolchain) runs at the top of run_tests.sh beside
the Wave E self-test, and standalone. Nine cases: a complete
fixture assembles in module order with the runner's path
shape; ordering is stable across runs; six planted-defect
negative controls (unclaimed file, missing listed file,
duplicate claim, missing list, unwired list, bad entry), each
required to exit nonzero and name both the refusal and the
offending file; and real-tree discovery completeness (the
assembler accepts the real lists; listed count equals the
on-disk test_*.mojo count). Result: PASS, standalone and
in-suite (the after-suite proceeded past it to the TestSuite
phase; a failure there fails the suite by name).

## Behavior identity, the proof

Executed list, captured mechanically both sides: before, the
tokens of the pre-split line 38 extracted from the script;
after, the assembler output on the real tree. Sorted diff:
EMPTY, 64 = 64. The same set of files, the same gates, the
same probe sections, the same diag seam-on run.

Full suites, read from the logs: before (base tree, unmodified
runner) 486 run / 486 passed / 0 failed, WMMA_GATE PASS
(v_wmma count 6), GPU_SPEC_GATE PASS (kernels 9),
run_tests: PASS. After (split runner) 486 run / 486 passed /
0 failed, WMMA_GATE PASS (count 6), GPU_SPEC_GATE PASS
(kernels 9), run_tests: PASS. The mechanism adds shell
self-tests only, so the Mojo total is unchanged by design.

The one deliberate change is execution ORDER: files now run
grouped by module instead of interleaved by wave (the ordered
diff is 58 lines). This is a disagreement with the audit's
"same files, same order" phrasing, filed with its evidence:
no per-module grouping can reproduce the old global order,
because the old line interleaves modules (kernels files sat
at positions 3, 8-10, 16-21, 32-33, 51, and 61). Order
carries no semantics here: every file runs in its own
`mojo run` process, in a scrubbed environment, and the suite
totals and gates are identical. Within-module order and the
phase order (gates, seam-off loop, seam-on diag, probes,
hello) are preserved exactly.

## Scope kept, and what is left

The audit's giant-5 sketch also split the config probe
sections into tests/probes/. This lane did not: the brief
scoped the lane to the list, and leaving the probe sections
byte-identical in the driver is what makes the identity proof
above exact. The probe split stays available as a follow-on;
the natural home for it is step 2 (the config split), which
already moves each module's probe assertions with its config
tests.

No device path is touched and no card window is owed: this is
test-harness shell and list data only (audit step 1 says the
same). The CPU/GPU pair rule does not apply to a change with
no GPU side; the host suite pair (before/after, above) is its
record.

Relational map: MJ-TESTS inventory row refreshed in this
filing (the per-module lists and the assembler named); no
node or wire status moved, totals unchanged.
