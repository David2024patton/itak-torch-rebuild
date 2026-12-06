<!--
INSTRUCTIONS FOR THIS FILE (user and AI: read before editing. Keep this header.)

WHAT THIS FILE IS: the build law for this repo in one page, at docs/RULES.md.
It states how every module in this project gets built, gated, and proven.
Project-specific numbers and additions go in a "Project specifics" section
at the end; the law sections above it come from the github-repo-standard
skill template and change only when the skill changes.

RULES:
- If a project practice conflicts with this page, this page wins until
  David changes it.
- No secrets, passwords, or tokens in this file, ever.
-->
# RULES: how this project gets built

The build law for this repo, in one page. These rules come from David
Patton and apply to every module, every language, every time.

## Modularity: the grid and the tiles
- The main program or page is a GRID. Every section is a MODULE plugged
  into a grid slot: header, footer, each content block, each tile.
  Modular to the full max, never partial.
- Every feature is its own isolated module with a defined interface.
  One feature, one module, one commit, one push.
- Modules are independently replaceable and updatable on the fly. A
  broken module gets fixed or swapped alone; the system never rebuilds
  around it.

## Modularity in the engine: one core, modules pulled in (David, 2026-11-30)
- The engine is ONE CORE pulling modules in. Every section of the
  engine is its own module with its own small files: to edit a
  section, you edit its little file, never the whole program.
- A file that several features append to or live inside is a
  defect to split, not a convenience. Each feature's code, tests,
  and settings live in that feature's module and nowhere else.
- Settings live OUTSIDE the core, in one editable settings file,
  one section per module, mirroring the module split. Nothing a
  user may tune is baked into the program.
- Behavior settings (sampler, guessing depth, speed table rows,
  cache policy) are re-read while the engine serves, so a tweak
  takes effect without a restart. Settings that size memory
  (context length, device budget, load floors) refuse a live
  change BY NAME and take effect at restart; a setting is never
  silently ignored and never silently half-applied.

## Build 20 years ahead
- Design for the bottleneck that is COMING, not just today's.
- Interface seams at every change-prone boundary: model providers,
  executors, verifiers, storage, transports.
- Operational limits (timeouts, caps, retry counts, quotas) are config
  with sane defaults, never constants compiled into logic.
- Data formats carry version fields so future versions read today's data.

## Debugging and linting, in every module, from birth
- They are not the same thing. Linting reads the code for mistakes
  without running it. Debugging is finding out why the program
  misbehaved when it ran, backed by diagnostics built into the module.
- Every module ships with BOTH: structured diagnostics, a way to pull
  the bug information out, and lint gates that run clean. A module that
  cannot say what it did and why it refused is not done.

## Check the shelf before building
- Before building anything, check the take-shelf
  (~/workspace/google-org-harvest/USE-IT.md) and the wider harvest: if
  Google or another trusted source already built it under a usable
  license, take it or retrofit it. Rebuilding what exists is waste.
- For any new market or feature area, research the top 10 competitors
  (the customer's list and the platform's list) before designing.

## Security
- No secrets in the repo, ever: keys, tokens, and passwords live in
  secure storage only. Secret scanning (gitleaks or betterleaks) in
  the commit gates is the target state, not yet landed: the gate
  script is TODO T-1.5, still open, and no gate script or CI exists
  in the tree today. Until it lands, the rule is the first sentence,
  enforced by review.
- Every refusal, overage, and verdict emits through the project's
  diagnostic channel. Nothing fails silently.
- Untrusted input gets a bounded parser, not trust; the bounded
  parsers exist and are tested. A fuzz target for each one is the
  target state, not yet landed: no fuzz target exists in the tree
  today, and the gate work that would run them is TODO T-1.7,
  still open.

## Verification
- Done means proven: a test with asserted values, a log line, a bench
  note, or a live check. "It compiles" is not proof.
- Never blindly trust delegated work; re-run the gates before merging.
- Emulation-proven is not bench-proven; label which one a claim is.
- CPU first, then GPU (David's standing test pattern, 2026-11-30):
  every feature is proven on the CPU path first, then on the GPU
  path, and the pair of numbers is recorded side by side in the
  feature's bench note. A feature with only one side of the pair
  is not fully proven; the missing side is named as owed in the
  note until its run lands. The pair is also the overflow record:
  the CPU side is what a model too big for the card falls back
  to, so both sides stay measured, not just the fast one.

## Writing
- Plain, direct, technical. No em dashes in prose, docs, or code.
- Brand casing is exact: AlphaVision, AlphaFlux, iTaK, Mimir,
  Patriot Pest Control (full name wherever there are words).
- Project docs: TODO.md tracks the work, PLAN.md holds the plan,
  IDEA.md holds David's ideas in his words.

## Project specifics

- **No garbage-collected language inside the token loop.** The engine
  crates allocate once and pool. A change that allocates per token is a
  design defect, not a style issue, and the allocation counter test in
  TODO T-2.4 is its gate.
- **Contracts are published and versioned.** Shared types will live in
  itak-core (Go) and itak-types (Rust), both versioned artifacts with
  version fields in the data; itak-types has landed (node RS-TYPES
  in docs/relational-map/); itak-core does not exist yet (PLANNED
  node PL-CORE), so until it lands, shared Go types live with the
  module that owns them, and shared Rust types live in itak-types. Relative-path module references are
  forbidden; that is the failure that killed the original engine.
- **Benchmarks are claimed only from real hardware.** Emulation, other
  people's cards, and vendor numbers are labelled as such wherever they
  appear. This project's numbers come from the RX 7900 XTX record in
  docs/research/ or they do not appear.
- **Experiments behind flags, off by default.** Mamba-3 mode,
  cache-aware MoE routing, and linear-attention swaps enter as config
  flags and earn defaults only with proof filed in this repo
  (DECISIONS.md records the promotion).
- **Weights never on the root disk.** Model files live on the large
  array on the home server; see DECISIONS.md 2026-10-27.
- **The server never reboots for this project.** Any step that appears
  to need one stops and is reported instead (see docs/RUNBOOK.md).

### Relational diagram

- This project always has a relational diagram: the whole system as
  nodes and wires, every module and how it connects, each node
  marked LIVE, PLANNED, or ABSENT with its source file, built from
  the code. It lives in this repo under docs/relational-map/, and
  docs/MAP.md points at it.
- The diagram is updated after every build unit and after any
  change to any part of the project, in the same push cycle as the
  change itself. A unit is not fully landed until the diagram
  matches it.

### Third-party licenses

- Every third-party code or data import lands with its license
  text in mojo-engine/licenses/ and a row in
  mojo-engine/licenses/IMPORTS.md, in the same commit. No import
  lands without both.
- References (read, measured against, or followed as a format,
  with nothing taken in) are ledger rows too, marked as
  references; a planned import is marked PLANNED until it lands.
