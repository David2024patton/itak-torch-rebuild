# Mojo engine wave H2: priced load planning, single memory ledger (2026-11-29)

Lane H2 of the five-lane program queued in
`~/workspace/lanes/QUEUE-2026-11-29.md` (David approved all
five lanes 2026-11-29 22:50 EST). Branch
`lane/h2-load-ledger` off `mojo-max-engine` at 88602db.
Host-side only: no card window, no server contact, no
push. Three code commits plus this filing:

- `ba859b4` H2-1: the plan module and its tests.
- `37ecb22` H2-2: the config knobs.
- `a2c3da8` H2-3: the runner wiring.

## What landed

`src/gpu/load_plan.mojo`:

- `plan_load(...)`: a pure function that prices one load
  BEFORE any allocation and returns a `LoadPlan` (every
  pool's bytes, the total, the budget, the headroom, the
  effective context and draft capacity, and the yield list
  as one readable string).
- `LoadLedger`: the single session ledger. Plans are
  charged on build and released on teardown; the committed
  total across ALL live builds in a process is one checked
  number, and a charge that would exceed the budget
  refuses by name (`load_plan_ledger_over_budget`) with the
  committed, incoming, and budget figures.
- `emit_plan(plan)`: the settled plan on the diagnostic
  channel (phase `load_plan`), one line:
  `plan weights=.. kv=.. prefix_pool=.. draft=.. scratch=.. total=.. budget=.. headroom=.. context=.. draft_cache=.. yields=..`.
- `plan_for_gpu_model(...)`: the runner form; prices the
  target side from a loaded CPU model.

Config (all appended last in `EngineConfig`, the
positional-safety rule): `MOJO_ENGINE_LOAD_PLAN` (0/1,
default off), `MOJO_ENGINE_PREFIX_POOL_BYTES` (default
0), `MOJO_ENGINE_LOAD_PLAN_MIN_CONTEXT_LEN` (default
4096), `MOJO_ENGINE_LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS`
(default 1024). `load()` refuses by name when the context
floor exceeds the configured context length.

Wiring (only active with the flag on): generate runner's
generate phase, prefill phase, and GPU+spec arm, plus the
serve runner's per-request GPU rebuild, price before
building and build at the plan's effective figures. The
spec arm prices the draft from the speculator's own byte
figures; `open_device`'s existing budget check stays as
the backstop. With the flag off, every path builds exactly
what it built before; the plan code is not called.

## The pricing model

Priced, exactly, from the builders' own accounting (the
plan calls the same functions the builders reserve with,
so the two cannot drift):

- Weights: `weights_total_bytes` (loader figures, dtype
  conversions included). This engine's upload path creates
  each device buffer directly from host bytes, so there is
  NO device-side conversion or repack double buffer to
  price; host staging buffers are host RAM, not device
  bytes. (The RAD study's warning names conversion buffers
  and graph/workspace memory as the classic unpriced pools;
  the first does not exist here, the second is the scratch
  envelope below.)
- KV cache: `kv_total_bytes` (the device KV builder's own
  accounting). One pricing fact the tests pinned down: a
  windowed layer prices at its full window at EVERY
  context (the ring buffer is allocated at window size),
  so KV is non-decreasing in context and the context yield
  binary-searches the pricing function itself.
- Draft state: the speculator's own figures
  (`dflash_device_total_bytes` at capacity 0 for the fixed
  part, which already carries its runtime's scratch
  envelope, plus `dflash_device_cache_bytes` priced per
  position).
- Prefix pool: the operator's reservation figure
  (`MOJO_ENGINE_PREFIX_POOL_BYTES`, default 0). Lane H5's
  cache does not exist yet, so 0 is the honest figure
  today; the plan field and the yield order already carry
  it, so H5's pool drops into the ledger the day it lands.
- Scratch and workspace: the runtime's flat envelope
  figure (512 MiB), exactly as `GpuRuntime` has always
  accounted it; every pooled allocation in the engine
  lives inside that envelope by construction.

Not priced, by name:

- MAX `DeviceContext` internals (driver context, command
  queues, signal pools): no engine surface reads their
  size, so no honest figure exists. The budget's 1 GiB
  card reserve (already in `DEFAULT_GPU_BUDGET_BYTES`) is
  where they live.
- Allocator fragmentation headroom: a placement property,
  not a byte count. What IS accounted is the part that can
  be stated: the session ledger's committed total across
  builds. The 2026-11-29 second-model event (a 21.55 GiB
  request refused by the MAX caching allocator with
  15.96 GB free across 348 fragments) would, under this
  accounting, refuse EARLIER and by name at the ledger:
  the second plan cannot charge while the first build's
  plan is live. The ledger test
  `test_ledger_two_live_plans_refuse_then_fit` is shaped
  exactly like that event.
- Per-call transient activations beyond the envelope
  figure: activations allocate from the scratch pool,
  whose envelope is charged; anything that ever allocates
  outside the pool would be a new unpriced pool and must
  be named here when it lands.

## The yield order

When the requested load does not fit, the plan shrinks
pools in this fixed order, each step only as far as
needed, and every settled plan names what it yielded:

1. **prefix_pool to zero.** The reservation is a luxury
   hold, not a serving requirement; it goes first and
   whole.
2. **context toward its floor** (`LOAD_PLAN_MIN_CONTEXT_
   LEN`): binary search over the KV pricing function for
   the LARGEST context that fits; the yield is maximal,
   never a linear estimate. The floor itself is config.
3. **draft cache capacity toward its floor**
   (`LOAD_PLAN_MIN_DRAFT_CACHE_POSITIONS`), priced
   linearly per position against the room the other pools
   leave.
4. **Refuse**: `load_plan_over_budget` carrying the fully
   yielded figures (total at the floors, budget, both
   floor values) plus the yields already applied, all
   through the diagnostic naming law (`mojo_engine_`
   refusals name themselves).

Weights and scratch never yield: weights are the model,
scratch is the workspace envelope; neither has a smaller
honest size.

## Tests and gates

New host tests: 16 in `tests/test_load_plan.mojo` (KV
pricing vs hand arithmetic, exact fit, fit identity, the
filed Glimmer production figures against the default
budget, each yield step in isolation and in order,
refusal arithmetic with the priced numbers in the
message, bad inputs, ledger cycles / two-live refusal /
peak / bad release, the emit seam contract) and 2 in
`tests/test_config.mojo` (knob defaults inert, parser
accept/refuse), plus process-level probe checks in
`run_tests.sh` (defaults, overrides, both bad-value
refusals by name).

Suite counts: 288 at the lane base, 306 after this wave
(16 load-plan + 2 config). Full suite over the finished
tree: PASS, in two parts (machine note below). Part one
ran the compile gates (WMMA PASS, GPU_SPEC PASS) and the
first 35 test files: 238 tests, 0 failures. Part two ran
the remaining 12 files (65 tests), the seam-on diag rerun
(3), every config probe section including the new
load-plan section, and the engine hello: `run_tests:
PASS`. Combined: 306 tests, 0 failures.

Per-commit gates actually run: H2-1: `test_load_plan`
16/16 plus the suite's compile gates and first files
green before that run was stopped. H2-2: `test_config`
19/19 and the four probe invocations (defaults, override,
both refusals) read back directly. H2-3:
`gpu_spec_compile_gate.sh` PASS (full runner chain for
gfx1100), `serve_main` builds for gfx1100 (binary
produced, no errors), `test_load_plan` 16/16 again after
the final module edit.

Machine note, stated plainly: the authoring VM was
saturated all night (five lanes plus follow-on lanes
compiling Mojo on 1.5 shared CPUs, load average 13-28)
and rebooted twice, once wiping /tmp and killing a
validation chain mid-run, once killing the full-suite run
at file 35 of 47. A full suite per commit was not
achievable in that environment; each commit was gated on
exactly the surface it touched, and the full suite then
ran over the finished tree in the two parts recorded
above (part two used a trimmed copy of run_tests.sh
limited to the un-run files, with the gates skipped
because part one had just passed them in the same tree
state). That is a deviation from the letter of the
per-commit gate, recorded here rather than hidden.

Behavior when everything fits (the no-change proof): the
comfortable-fit and exact-fit tests assert the plan is the
identity (effective figures equal the requested figures,
yields `none`); with the flag off the runners never call
the plan at all, and the flag defaults off.

## Remaining gaps, by name

- `plan_for_gpu_model` has no fixture-level test: pricing
  through a real loaded model is compile-gated (both
  runners build) and its two inputs (`plan_load`,
  `weights_total_bytes`) are unit-tested, but no host test
  opens a model and plans it; the tiny-GGUF builder lives
  inside `test_model_layer.mojo` and was not duplicated
  for one call. First live exercise is the first
  `MOJO_ENGINE_LOAD_PLAN=1` card window.
- The session `LoadLedger` is a tested module awaiting an
  owner: no long-lived process holds one yet. The serve
  runner rebuilds per request inside one process, so
  wiring the ledger into serve state (charge on build,
  release on teardown) is the natural next step; it was
  left out of this wave because serve's model lifetime is
  per-request scope in `_run_generation`, and giving the
  ledger a home is a serve-state change, not a load-plan
  change.
- The serve+spec combination still refuses
  (`spec_serve_unsupported`, pre-existing); when it lands,
  its load path prices through the same plan form.
- No card window has run with the flag on: yields on real
  memory pressure (as opposed to priced arithmetic) are
  unproven on device. That is a follow-up window's job,
  sequenced by the parent like the other lanes' windows.
