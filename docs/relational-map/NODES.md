# Relational map: nodes

Compact node table for the relational diagram. The full inventory
(what each node owns, and its source file) is INVENTORY.md in this
folder. The connections are WIRES.md. The pictures are DIAGRAM.md.

First built from the code at branch head b5522f2 (mojo-max-engine),
2026-11-18. Base verification pass against the code at branch head 6440d0a0
on 2026-12-03 (relmap visual verification pass). Rows added by
later landings (MJ-SPEEDMON 2026-12-04; MJ-REASONS and
MJ-MICROKERNELS 2026-12-05; PL-Q6K-R2 2026-12-03) were verified
by their own landing gates, not by that pass. Map refresh against
head 901166ce on 2026-12-08 (David's order): no node added or
removed by the cycle-3 fix round; the counts stand at 104.

State key: LIVE means code exists and does the job. LIVE, paused
means code exists on a line paused by David's 2026-11-07 order
(the Rust and Go trees are the parity scorekeeper). PLANNED means
a doc names it and no code exists. ABSENT means the repo speaks
of it as if present and it is not in the tree.

## External

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| EXT-CLIENT | Client | external | LIVE |
| EXT-SERVER | RX 7900 XTX server | external | LIVE |
| EXT-MODELS | Model files | external | LIVE |
| EXT-REG | Model registries | external | LIVE |
| EXT-LLAMA | llama.cpp | external | LIVE |
| EXT-ORIG | Original Torch repos | external | LIVE |
| EXT-GOAGENT | GOAgent repo | external | LIVE |
| UPSTREAM-NN-SAMPLING | Upstream MAX nn.sampling package (compiled, MAX 26.7 install) | external | LIVE |

## Rust workspace (paused)

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| RS-ROOT | Cargo workspace root | workspace | LIVE, paused |
| RS-ENGINE | itak-engine | binary crate | LIVE, paused |
| RS-SEAM | The seam | module | LIVE, paused |
| RS-GGUF | gguf | library crate | LIVE, paused |
| RS-TOK | tokenizer | library crate | LIVE, paused |
| RS-MATH | torch-math | library crate | LIVE, paused |
| RS-ATTN | attention | library crate | LIVE, paused |
| RS-GLIMMER | muse-glimmer | library crate | LIVE, paused |
| RS-ARCH | arch-llama | library crate | LIVE, paused |
| RS-LOADER | itak-loader | library crate | LIVE, paused |
| RS-CPU | cpu-compute | library crate | LIVE, paused |
| RS-WGPU | wgpu-compute | library crate | LIVE, paused |
| RS-DFLASH | dflash | library crate | LIVE, paused |
| RS-KV | itak-kv | library crate | LIVE, paused |
| RS-SPEC | itak-spec | library crate | LIVE, paused |
| RS-TYPES | itak-types | library crate | LIVE, paused |
| RS-DIAG | engine-diag | library crate | LIVE, paused |

## Go platform (paused)

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| GO-TORCHD | torchd | binary | LIVE, paused |
| GO-SERVER | server | package | LIVE, paused |
| GO-AUTH | auth | package | LIVE, paused |
| GO-ENGINE | engine (client) | package | LIVE, paused |
| GO-SCHED | scheduler | package | LIVE, paused |
| GO-CACHE | cache | package | LIVE, paused |
| GO-TEMPLATE | chattemplate | package | LIVE, paused |
| GO-SUPER | supervisor | package | LIVE, paused |
| GO-DIAG | diag | package | LIVE, paused |

## Mojo engine (live line)

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| MJ-MAIN | main.mojo entry | module | LIVE |
| MJ-CONFIG | config | module | LIVE |
| MJ-DIAG | diag seam | module | LIVE |
| MJ-TELEM | telemetry exporter (OTLP) | module | LIVE |
| MJ-SPEEDMON | effective speed monitor | module | LIVE |
| MJ-REASONS | reason ledger | module | LIVE |
| PL-PATHS | precision path switchboard (paths config and resolution) | module | LIVE |
| PL-CACHE-BF16 | BF16 cache storage route (host and device) | module | LIVE |
| PL-CACHE-F16 | FP16 cache storage route (host and device) | module | LIVE |
| PL-CACHE-FP8 | FP8 cache storage route (host and device, Tier 2; host-built, card proof owed) | module | LIVE |
| MJ-TUNER | autotune sweep harness (tools/tuner) | tool | LIVE |
| MJ-MICROKERNELS | per-module micro test kernels (tools/microkernels) | tool | LIVE |
| MJ-GGUF | gguf loader (Mojo) | module | LIVE |
| MJ-TOK | tokenizer (Mojo) | module | LIVE |
| MJ-KV | kv cache (Mojo) | module | LIVE |
| MJ-ATTN | attention (Mojo) | module | LIVE |
| MJ-OPS | ops | module | LIVE |
| MJ-KERNELS | kernels | module | LIVE |
| MJ-GPU | gpu runtime | module | LIVE |
| MJ-MODEL | model forward | module | LIVE |
| PL-F1B | Wave F1-B striping and fusions | module | LIVE |
| MJ-GEN | generate and sampler | module | LIVE |
| MJ-RUNNER | runner entry points | module | LIVE |
| MJ-SERVE | serve API | module | LIVE |
| MJ-DASH | dashboard page | page | LIVE |
| MJ-FACT | fact sheets | module | LIVE |
| MJ-HIST | history and stats | module | LIVE |
| MJ-TESTS | Mojo tests and proofs | tests | LIVE |

## Support

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| SUP-BENCH | bench notes and gate | records | LIVE |
| SUP-GOLDEN | golden fixtures | records | LIVE |
| SUP-DOCS | planning docs | docs | LIVE |
| SUP-LICENSES | third-party licenses | records | LIVE |

## Planned and landed waves (state per row)

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| PL-F2 | Wave F2 WMMA prefill | module | LIVE |
| PL-W1 | Wave W1 wide-tile WMMA prefill | module | LIVE |
| PL-BEAT1 | Beat-It Wave 1 dequantize-once F16 prefill | module | LIVE |
| PL-BEAT2 | Beat-It Wave 2 big-tile F16 prefill variant | module | LIVE |
| PL-BEAT3 | Beat-It Wave 3 vectorized dequant pass variant | module | LIVE |
| PL-BEAT4 | Beat-It Wave 4 double-buffered big-tile GEMM variant | module | LIVE |
| PL-BEAT5 | Beat-It Wave 5 GQA-grouped attention variant | module | LIVE |
| PL-BEAT6 | Beat-It Wave 6 device-resident prefill variant | module | LIVE |
| PL-BEAT7 | Beat-It Wave 7 batched KV append variant | module | LIVE |
| PL-BEAT8 | Beat-It Wave 8 dequant scratch arena variant | module | LIVE |
| PL-BEAT9 | Beat-It Wave 9 separate-VDR gate/up pair variant | module | LIVE |
| PL-BEAT10 | Beat-It Wave 10 resident verify forward variant | module | LIVE |
| PL-BEAT11 | Beat-It Wave 11 Q5_K head GEMV variant | module | LIVE |
| PL-BEAT12 | Beat-It Wave 12 split-dot attention variant | module | LIVE |
| PL-Q6K-R2 | Critic cycle-1 Q6_K GEMV r2 variant (L172) | module | LIVE |
| PL-SAMPLER | Full sampler family (Mojo) | module | LIVE |
| PL-ATTN-UPSTREAM | Upstream RDNA attention routes over BF16 cache | module | LIVE |
| PL-QWEN | Qwen3.5 architecture port | module | PLANNED |
| PL-VISION | Vision generation path | module | PLANNED |
| PL-STREAM | Streaming chat (Mojo serve) | module | PLANNED |
| PL-SPEC | Mojo speculative decoding wave | module | LIVE |
| PL-H4 | Wave H4 GGUF coverage completion | module | LIVE |
| PL-IQ | Grid IQ decoders (H4 completion) | module | LIVE |
| PL-H2 | Wave H2 priced load planning | module | LIVE |
| PL-PREFIX | Mojo prefix caching wave (H5) | module | LIVE |
| PL-H3 | Tuned dispatch with named-miss alarm (Mojo) | module | LIVE |
| PL-CORE | itak-core (Go contracts) | module | PLANNED |
| PL-SSM | itak-ssm | module | PLANNED |
| PL-MOE | itak-moe | module | PLANNED |
| PL-TRAIN | itak-train | module | PLANNED |
| PL-DISSECT | itak-dissect and .itf | tool | PLANNED |
| PL-KVT | Advanced KV tiers (Rust) | module | PLANNED |
| PL-BACKENDS | More backends and multi-GPU | module | PLANNED |
| PL-GOPHASE6 | Go platform Phase 6 expansion | service | PLANNED |

## Absent

| ID | Node | Kind | State |
| :--- | :--- | :--- | :--- |
| AB-CI | CI and commit gate script | service | ABSENT |
| AB-FUZZ | Fuzz targets | tests | ABSENT |
| AB-DB | Platform database | service | ABSENT |
| AB-SHMEM | Shared memory data plane | module | ABSENT |

## Totals

104 nodes: 89 LIVE (63 on the live Mojo, support, and external lines, 26 on
the paused Rust and Go lines), 11 PLANNED, 4 ABSENT. (Recounted from the
rows at the cycle-3 critic fix round, Batch A (G009), 2026-12-06:
RS-TYPES and RS-DIAG joined LIVE, paused (the shipped itak-types and
engine-diag crates; the PL-TYPES row retired into RS-TYPES), one node
added net; the microkernels landing before it (cycle-2 landing 10),
2026-12-05: MJ-MICROKERNELS joined LIVE, one node
added; the reason ledger landing before it (cycle-2 landing 9), 2026-12-05: MJ-REASONS joined LIVE, one node
added; the speedmon lane before it, 2026-12-04: MJ-SPEEDMON joined LIVE, one node
added; the critic cycle-1 L172 landing before it had PL-Q6K-R2 join
LIVE, one node added; the Pathways Stage 3 landing before it had
PL-CACHE-FP8 join
LIVE, one node added; the Pathways Stage 1 Half B landing before it had
flipped PL-ATTN-UPSTREAM PLANNED to LIVE in place - no node added
or removed, so the total stood; the Pathways Stage 2 landing before
it had PL-CACHE-F16 join LIVE; the base tree's stated 95 was one
short of its own 96 rows, found at the tuner landing.)
