<!--
INSTRUCTIONS FOR THIS FILE (user and AI: read before editing. Keep this header.)

WHAT THIS FILE IS: the whole project laid out, at docs/MAP.md: every
module, page, screen, engine, and service, and every link between them
traced BOTH ways (what it points to, and what points back at it). It
exists so anyone can see the entire system at once and think about it
whole. A rendered visual version is generated from the NODES.md and
WIRES.md tables by tools/relmap/, never from this file.

EXACT STRUCTURE:
- "## The grid (summary by area)": one row per area, summarising the
  full node table in docs/relational-map/NODES.md.
- "## Links (summary)": the load-bearing wires only; the full wire
  table is docs/relational-map/WIRES.md.
- "## Diagram": an overview Mermaid flowchart; per-area diagrams are
  in docs/relational-map/DIAGRAM.md.
- "## Flows": the main journeys through the system, in words, step
  by step.
A rendered visual version is generated from the NODES.md and WIRES.md
tables by tools/relmap/, never from this file.

RULES:
- Every node in NODES.md appears in at least one DIAGRAM.md diagram
  and vice versa; this summary names areas, not nodes.
- When a module or link is added or removed, this file changes in the
  same commit.
- Facts only: the map shows what exists, with planned nodes marked
  (planned) so vision and reality never blur.
- No secrets, passwords, or tokens in this file, ever.
-->
# MAP: iTaK Torch Rebuild

The full relational diagram for this repo lives in
docs/relational-map/: INVENTORY.md (every node, its state, what it
owns, its source file), NODES.md and WIRES.md (the node and wire
tables), and DIAGRAM.md (the Mermaid diagrams). This page is the
short summary and the pointer. The detail lives there, not here.

State key: LIVE means code exists and does the job. LIVE, paused
means the line is paused by David's 2026-11-07 order and kept as
the parity scorekeeper. (planned) means a doc names it and no code
exists yet. The full map counts 104 nodes and 211 wires after the
2026-12-08 map refresh against head 901166ce (David's order):
no node or wire was added or removed; the refresh verified
the cycle-3 fix-round batches B through C in the rows they
touch and corrected stale figures in place (tuner self-tests
30, microkernel self-tests 19, speedmon tests 16,
reason-ledger tests 14, dated bench notes 153, the IQ proof
values at the enlarged G189 fixture, and the config [kv]
ownership in src/config/kv.mojo). The prior state was the
cycle-3 critic fix round, Batch A (G313), 2026-12-06:
wires W188 to W211 wire MJ-TESTS into the wire table (the
suite verifies the Mojo engine's module nodes); three nodes
are deliberately wire-less and named as such in WIRES.md
(RS-ROOT, PL-SSM, PL-MOE). The prior fix was Batch A (G009),
2026-12-06:
nodes RS-TYPES and RS-DIAG LIVE, paused (the shipped
itak-types and engine-diag crates; the PL-TYPES row retired
into RS-TYPES), wires W182 to W187 carry the crate
dependencies the Cargo manifests show; the counts stood at
104 nodes and 187 wires (89 LIVE nodes counting the paused
lines, 170 live wires) after that fix. The prior landing was the
2026-12-05 microkernels landing (cycle-2 landing 10,
lane/diag-microkernels, built on the critic cycle-2 freeze
head): node MJ-MICROKERNELS LIVE (the per-module micro test
kernel harness in mojo-engine/tools/microkernels: fifteen host
hammers timing the modules' own CPU twins over planted inputs,
four device rows registered CARD-OWED against the existing
server proofs), wires W176 to W181 carry it to MJ-DIAG,
MJ-KERNELS, MJ-ATTN, MJ-KV, MJ-GEN and MJ-CONFIG (renumbered
from the lane's W168 to W173, which the speedmon and reason
ledger landings had already taken); the counts stand at 103
nodes and 181 wires (87 LIVE nodes, 164 live wires). The prior
landing was the 2026-12-05 reason ledger landing (cycle-2
landing 9): node MJ-REASONS LIVE (the reason ledger, wired at
the runner and dispatch choke points), wires W173 to W175
carry it from MJ-RUNNER and MJ-CONFIG and out to MJ-DIAG; the
counts stand at 102 nodes and 175 wires (86 LIVE nodes, 158
live wires). The prior landing was the 2026-12-04 speedmon
lane (cycle-2 landing 8, lane/diag-speedmon, on the cycle-2
freeze head): node MJ-SPEEDMON LIVE (the effective speed
monitor, host-proven in its lane; its card proof is owed and
named in its inventory row), wires W168 to W172 carry it from
MJ-CONFIG and MJ-RUNNER and out to MJ-GEN, MJ-TELEM, and
MJ-DIAG; the counts stand at 101 nodes
and 172 wires (85 LIVE nodes, 155 live wires). The prior
landing was the 2026-12-03 critic cycle-1 L172 landing (lane/fix1-q6k, rebased onto the
cycle-1 fix-round landings A through F): node PL-Q6K-R2 LIVE (the Q6_K
GEMV r2 variant, card-proven in its landing window), wire
W167 carries it from MJ-MODEL; the counts stand at 100 nodes
and 167 wires (84 LIVE nodes, 150 live wires). The prior
landing was the 2026-12-02 Pathways Stage 3 landing
(lane/paths-fp8, rebased onto the IQ4_XS follow-on landing):
node PL-CACHE-FP8 LIVE (host-built; its card proof is owed
and named in its filing), fp8 wires W162 to W166
(renumbered at the landing rebase; they were W155 to W159
on the build tree); the counts stand at 99 nodes and 166
wires (83 LIVE nodes, 149 live wires). The prior landing
was the 2026-12-02 IQ4_XS
follow-on landing (lane/iq4xs, rebased onto
the Pathways Stage 1 Half B landing): wire W161 carries
IQ4_XS into PL-IQ (renumbered at the landing rebase; it was
W155 on the build tree); no node was added, so the counts
stand at 98 nodes and 161 wires (82 LIVE nodes, 144 live
wires). The prior landing was the 2026-12-03 Pathways Stage 1
Half B landing (lane/paths-halfb,
rebased onto the Pathways Stage 2 landing): node
PL-ATTN-UPSTREAM flipped PLANNED to LIVE in place and wires
W146 and W160 with it - the upstream RDNA attention route
(attn_upstream_bf16) built at prefill.attention over the
BF16 cache, host-proven, its card stage owed and named in
bench/mojo-engine-paths-halfb-2026-12-02.md; no node or
wire was added, so the counts stand at 98 and 160 (82 LIVE
nodes, 143 live wires). The prior landing was the
2026-12-03 Pathways Stage 2 landing (lane/paths-f16, built on
the autotune sweep harness landing): node PL-CACHE-F16 LIVE,
Stage 2 wires W155 to W160; the landing before that was the
2026-12-02 autotune sweep harness landing (lane/tuner,
rebased onto the grid IQ decoders landing): node MJ-TUNER
LIVE, tuner wires W151 to W154 (renumbered at the landing
rebase; they were W135 to W138 on the build tree, and the
recount found the IQ landing's stated 95 nodes one short of
its own 96 rows). The landing before that was the grid IQ decoders
(lane/iq-decoders, rebased onto the Pathways Stage 1
landing): node PL-IQ LIVE,
IQ wires W148 to W150 (renumbered at the landing rebase;
they were W137 to W139 on the build tree). The landing before
was Pathways Stage 1 (lane/paths-bf16, rebased onto the
Beat-It Wave 12 landing): nodes PL-PATHS and PL-CACHE-BF16
LIVE, PL-ATTN-UPSTREAM PLANNED for Half B, pathways wires
W139 to W147 (renumbered at that landing: W137/W138 are
Wave 12's PL-BEAT12 wires on the merged tree).

## Visual version

The tree is also drawn as a picture, generated from the map tables by
the tool in tools/relmap/: an interactive explorer
(docs/relational-map/visual/index.html) and a static full-tree sheet
(docs/relational-map/visual/tree.svg). The picture is never edited by
hand; after any landing that changes the map, regenerate it with
`bash tools/relmap/render.sh` so the picture can never go stale the
way the hand-kept diagrams in DIAGRAM.md did before the 2026-12-03
verification pass (they were missing 13 nodes by then).

## The grid (summary by area)

| Area | Kind | Owns |
| :--- | :--- | :--- |
| Mojo engine (LIVE) | engine | The current engine, in mojo-engine/: GGUF loader, tokenizer, KV cache, attention, ops, GPU kernels, GPU runtime, the Glimmer forward (CPU and GPU), the generation loop with the greedy sampler, and the runner entry points. Version 1.7.0. |
| Mojo serve and test bench (LIVE) | service, page | The Mojo only in-process HTTP API (mojo-engine/src/serve/): chat completions, model fact sheets, run history with hash chained records, the leaderboard, the debug log feed, the MCP style bridge, the OpenAPI contract, and the dashboard page that builds itself from those feeds. |
| Rust workspace (LIVE, paused) | engine | The 15 crates in crates/: itak-engine (the serving binary, which also hosts the seam protocol), gguf, tokenizer, torch-math, attention, muse-glimmer, arch-llama, itak-loader, cpu-compute, wgpu-compute, dflash, itak-kv, itak-spec, itak-types, engine-diag. |
| Go platform (LIVE, paused) | service | The front door, in platform/: cmd/torchd plus internal packages auth, cache, chattemplate, diag, engine (socket client), scheduler, server (HTTP routes and SSE), supervisor (engine lifecycle). |
| Support records (LIVE) | records | bench/ (153 dated notes; every speed claim ties to one), golden/ (the golden token records both lines are checked against), the planning docs (PLAN.md, TODO.md, mojo-engine/DESIGN.md), and mojo-engine/licenses/ (the license texts and imports ledger for every third-party source the tree draws from). |
| Planned-origin work (state per node) | modules | the Qwen3.5 port, the vision generation path, streaming chat, itak-core, itak-types, itak-ssm, itak-moe, itak-train, itak-dissect, advanced KV tiers, more backends, and the Go platform Phase 6 expansion. Each one is a named node in docs/relational-map/. Wave F1-B striping and fusions landed 2026-11-29 (node PL-F1B, LIVE, flags off by default; card proof ran 2026-11-29: the Gate/Up fusion is the sole default-on candidate, wave32 measured slower and stays off, and the QKV fusion is inapplicable to the production checkpoint by named refusal). Wave F2 WMMA prefill landed 2026-11-29 (node PL-F2, LIVE, flag MOJO_ENGINE_PREFILL_WMMA off by default; the Trap 2 disassembly gate counts 3 v_wmma instructions in the suite; card execution pending). Wave W1 wide-tile WMMA prefill landed 2026-11-29 (node PL-W1, LIVE, flag MOJO_ENGINE_PREFILL_WMMA_WIDE off by default and requiring MOJO_ENGINE_PREFILL_WMMA; one 4-wavefront workgroup owns a 32x32 output tile over tiles staged once per K-step; the Trap 2 gate now counts 6 v_wmma instructions across both kernel families; card execution pending). The tuning wave landed the same day on lane/tuning-wave (QKV mixed-V variant and GEMV VDR variants extending MJ-KERNELS, both flag-gated and off by default, card execution pending; record in bench/mojo-engine-wave-tuning-2026-11-29.md). The Mojo speculative wave landed the same day (node PL-SPEC, LIVE, flag MOJO_ENGINE_SPEC_DFLASH and knobs off by default; CPU speculative path with host token-identity proof; GPU port built host-side the same day and card-proven token-identical on 2026-11-30 (acceptance 0.4286; correct but ~17x slower than plain decode, speed follow-ups named in the wave note); records in bench/mojo-engine-wave-spec-2026-11-29.md and the GPU-SPEC wave note). The sampler family landed 2026-11-29 (node PL-SAMPLER, LIVE, Wave S1: src/sampler/ with temperature / top-k / top-p sampling and seeded draws on the spec wave's RNG and distribution construction; greedy remains the default everywhere and default runs are bit-identical; record in bench/mojo-engine-wave-s1-sampler-2026-11-29.md).
| External | external | The client, the RX 7900 XTX server, the model files, the model registries, llama.cpp (the reference both engines are benchmarked against), the original Torch repos, and the GOAgent repo. |

Two absences the full map names plainly: there is no CI in this
tree yet, and the Go platform has no database (all of its state is
in memory).

## Links (summary)

The full wire table (211 wires, each with its backlink) is
docs/relational-map/WIRES.md. The load bearing wires:

- Client calls both front doors: the Go platform (paused line) and
  the Mojo serve API (live line).
- Go platform reaches the Rust engine only through the seam: NDJSON
  over a unix socket, with the supervisor owning the engine process.
- The Rust engine binary runs on cpu-compute only. wgpu-compute,
  itak-spec, and itak-kv hang off the bench and session paths, not
  the serving binary. The Cargo manifests say so.
- The Mojo runner drives the model through the ForwardModel trait;
  the serve loop and the CLI runner share the same generation loop,
  tokenizer, and loader.
- Both engine lines read the same model files and are verified
  against the same golden records, and both are benchmarked against
  llama.cpp on the same card.

## Diagram

The per-area diagrams are in docs/relational-map/DIAGRAM.md. This
overview matches them.

```mermaid
flowchart TD
  C[Client] --> P[Go platform - paused]
  C --> S[Mojo serve API - LIVE]
  P --> SEAM[The seam]
  SEAM --> ENG[itak-engine - paused]
  ENG --> CPU[cpu-compute]
  S --> RUN[Mojo runner]
  RUN --> MODEL[Mojo model forward]
  MODEL --> GPU[Mojo gpu runtime]
  GPU --> CARD[RX 7900 XTX server]
  ENG -. bench path .-> WGPU[wgpu-compute]
  WGPU --> CARD
  GOLD[golden records] -. verifies .-> ENG
  GOLD -. verifies .-> MODEL
```

## Flows

1. **A chat request on the live (Mojo) line.** The client calls the
   serve API inside the Mojo engine process. The request is checked
   against the serve limits in config (greedy only today; anything
   else is refused by name), the prompt is tokenized with the
   model's own tokenizer, and the generation loop runs the Glimmer
   forward on the GPU runtime. The reply carries the run's speed
   and token counts, and the run is written to the hash chained
   history that the dashboard and leaderboard read.
2. **A chat request on the paused (Rust and Go) line.** The client
   calls the Go platform. The platform authenticates, checks the
   response cache, renders the chat template from the model's own
   GGUF template, and schedules the request. The request crosses
   the seam as a generate op; the Rust engine tokenizes, loads
   weights through itak-loader behind the coverage gate, and runs
   the muse-glimmer forward on cpu-compute. Token frames stream
   back over the socket and out to the client as SSE.
3. **A model arrives.** At engine start, each line's loader parses
   the GGUF file and refuses the model by name if any expected
   tensor is missing, so a model that does not load completely
   never serves. The Mojo fact sheets describe a file (family,
   layer split, vision proof) even for a family whose generation
   has not landed yet; the Qwen3.5 vision file is the standing
   example, and its images are refused by name until the vision
   path is built.
