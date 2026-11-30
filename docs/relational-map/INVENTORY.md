# Relational map: inventory

This is the full inventory for the relational diagram of this repo.
Built from the code at branch head b5522f2 (mojo-max-engine) on
2026-11-18; the Wave F1-B rows were refreshed against head 71722cc
on 2026-11-29. Code beats paper: every LIVE node below was read in
the tree at that head, and every PLANNED or ABSENT node names the
doc or comment that promises it.

Companion files in this folder:

- NODES.md: the compact node table (id, name, kind, state).
- WIRES.md: the connection table (from, to, kind, backlink).
- DIAGRAM.md: Mermaid diagrams of the same nodes and wires (one
  overview plus one diagram per area).

## State legend

- LIVE: code exists in the tree and does the job named.
- LIVE, paused: code exists and works, but the line is paused by
  David's 2026-11-07 order. The Rust workspace and the Go platform
  are the parity scorekeeper now, not the product line. They are
  kept, not deleted.
- PLANNED: a doc in this repo names it and no code exists yet.
- ABSENT: something in the repo speaks of it as if it were there
  (a target state, a comment, a rule), and it is not in the tree.

## External nodes

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| EXT-CLIENT | Client | external | LIVE | Sends requests to whichever front door is up; owns nothing here. | n/a |
| EXT-SERVER | RX 7900 XTX server | external | LIVE | The home server and its 24 GB card; all performance claims are measured here. | docs/research/, bench/ |
| EXT-MODELS | Model files | external | LIVE | The GGUF model files on the server array (Glimmer Q4_K_M, its DFlash draft, the staged Qwen3.5 vision file, others). | /mnt/models on the server (not in repo) |
| EXT-REG | Model registries | external | LIVE | HuggingFace and OCI: where model pulls would come from. | PLAN.md S9 |
| EXT-LLAMA | llama.cpp | external | LIVE | The reference implementation both engines are benchmarked against. Never the product. | bench/ |
| EXT-ORIG | Original Torch repos | external | LIVE | iTaKTorchQ4 and itak-torch on GitHub: reference implementation and feature specification for the rebuild. | README.md, SALVAGE.md |
| EXT-GOAGENT | GOAgent repo | external | LIVE | Hosts the surviving pkg/debug and pkg/event ancestors that itak-core ports from. | PLAN.md S4 |

## Rust workspace (paused line)

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RS-ROOT | Cargo workspace root | workspace | LIVE, paused | The 13 crate members, shared package settings, workspace lint gates (warnings and clippy denied). | Cargo.toml |
| RS-ENGINE | itak-engine | binary crate | LIVE, paused | The Rust engine binary: one loaded model on worker threads, generation slots, a bounded queue, and the socket server. Submodules: engine (load and workers), protocol, json, sampler, streamer, diag. | crates/itak-engine/src/ |
| RS-SEAM | The seam | module | LIVE, paused | The NDJSON over unix socket protocol, defined once: six ops (hello, ping, debug, generate, embed, chat_template), streamed token frames, named errors. Socket is owner only (0600) with a peer uid check. | crates/itak-engine/src/protocol.rs, platform/internal/engine/ |
| RS-GGUF | gguf | library crate | LIVE, paused | Strict GGUF v3 loader: header, metadata, tensor directory, mmap file image, f32 dequantization, fail loud named errors. | crates/gguf/src/ |
| RS-TOK | tokenizer | library crate | LIVE, paused | Byte level BPE and SentencePiece BPE over the model's own GGUF vocabulary, merges, and scores: encode, decode, round trip. | crates/tokenizer/src/ |
| RS-MATH | torch-math | library crate | LIVE, paused | Reference f32 math: RMSNorm, RoPE, gated FFN activations, logit softcap and scale, matmul and matvec. Every constant is a parameter. Dependency free by design. | crates/torch-math/src/ |
| RS-ATTN | attention | library crate | LIVE, paused | The KvCache (global layers plus sliding window ring layers, checkpoint and restore) and grouped query attention reference math. | crates/attention/src/ |
| RS-GLIMMER | muse-glimmer | library crate | LIVE, paused | The Muse Glimmer architecture: config from GGUF metadata, the measured weight layout (14 tensors per layer), the structured forward for the 52 layer hybrid (39 sliding window plus 13 global). Compute and KV storage sit behind traits it owns. | crates/muse-glimmer/src/ |
| RS-ARCH | arch-llama | library crate | LIVE, paused | Generic dense architecture for the llama and qwen2 families: pre-norm, RoPE, GQA with KV cache, SwiGLU; config and weights from GGUF metadata. | crates/arch-llama/src/ |
| RS-LOADER | itak-loader | library crate | LIVE, paused | The loader bridge: implements the muse-glimmer and dflash Metadata and TensorSource traits over the gguf crate, and verifies a file's tensor inventory against expected names (the coverage gate). | crates/itak-loader/src/ |
| RS-CPU | cpu-compute | library crate | LIVE, paused | The CPU reference Compute backend: real f32 arithmetic via torch-math, dequantization via gguf, KV storage via attention. This is the backend the Rust serving engine runs. | crates/cpu-compute/src/ |
| RS-WGPU | wgpu-compute | library crate | LIVE, paused | The wgpu (Vulkan) Compute backend: kernels K1 through K24 plus the split-K reducer and cooperative matrix variants, the device resident forward session, and the DFlash session. Proven against the golden as a bench; not wired into the itak-engine binary. | crates/wgpu-compute/src/ |
| RS-DFLASH | dflash | library crate | LIVE, paused | The DFlash draft architecture: config from the draft file's own metadata, conditioning fused from named target layer inputs, non-causal block forward producing per position draft logits. | crates/dflash/src/ |
| RS-KV | itak-kv | library crate | LIVE, paused | The persistent tiered prefix KV store: versioned KV snapshots keyed by token prefix, verified token for token on load, written atomically, LRU bounded by bytes. | crates/itak-kv/src/ |
| RS-SPEC | itak-spec | library crate | LIVE, paused | The speculative decoding loop: DFlash block drafting against the target, exact output verification, KV checkpoint and rewind, rejection sampling, plus an n-gram proposer. Proven token identical on CPU; not in the serving path. | crates/itak-spec/src/ |

## Go platform (paused line)

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GO-TORCHD | torchd | binary | LIVE, paused | The platform daemon entry point: flags, env config, signals and graceful shutdown, wiring of engine, supervisor, and server. Default bind 127.0.0.1:8091. | platform/cmd/torchd/main.go |
| GO-SERVER | server | package | LIVE, paused | HTTP routes and validation, SSE streaming, error mapping, generation caps. Routes: GET /healthz, GET /v1/models, POST /v1/chat/completions, POST /v1/embeddings, GET /debug. | platform/internal/server/server.go |
| GO-AUTH | auth | package | LIVE, paused | Single API key middleware: constant time compare, fail closed on empty key, per source failure throttling. | platform/internal/auth/auth.go |
| GO-ENGINE | engine (client) | package | LIVE, paused | The Client interface, named errors, and the unix socket client for the seam (NDJSON frames, 4 MiB frame cap). Also the Unavailable stand-in used when no engine is configured. | platform/internal/engine/ |
| GO-SCHED | scheduler | package | LIVE, paused | Priority lane concurrency gate (Normal and High lanes), per lane queue caps, single grant loop. Note: the server assigns Normal to every request today; the High lane has no caller. | platform/internal/scheduler/scheduler.go |
| GO-CACHE | cache | package | LIVE, paused | Exact match TTL response cache: entry cap, expiry first eviction, janitor purge, injectable clock. In memory only. | platform/internal/cache/cache.go |
| GO-TEMPLATE | chattemplate | package | LIVE, paused | Bounded renderer for a model's own GGUF chat template (a Jinja subset), with render budgets and named refusals for unsupported constructs. | platform/internal/chattemplate/ |
| GO-SUPER | supervisor | package | LIVE, paused | Rust engine process lifecycle: start, health wait, restart budget and backoff, state for /debug. Implements the engine Client interface by delegation to the socket client. | platform/internal/supervisor/supervisor.go |
| GO-DIAG | diag | package | LIVE, paused | Diagnostics registry: request, route, error, auth failure, and engine counters, with a Snapshot read for /debug. | platform/internal/diag/diag.go |

## Mojo engine (the live line)

Engine version 1.07 (mojo-engine/src/config.mojo). One Mojo source,
compiled per target chip. Toolchain pinned: Mojo 1.2.0, MAX 26.7
(mojo-engine/pixi.toml).

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MJ-MAIN | main.mojo entry | module | LIVE | The bare entry point: prints the engine name and version, loads config, reports loader state, refuses cleanly by name on error. Generation and serving live in the runner. | mojo-engine/src/main.mojo |
| MJ-CONFIG | config | module | LIVE | EngineConfig: every limit in one place as env overridable defaults (model path, context length 131072, GPU budget, attention tile and split sizes, prefill thresholds, serve host and port 127.0.0.1:18767, attachment caps). Bad values refused by name. | mojo-engine/src/config.mojo |
| MJ-DIAG | diag seam | module | LIVE | The debug seam: MOJO_ENGINE_DEBUG consulted per call, named phase lines out. Imported by nearly every module in the engine. | mojo-engine/src/diag.mojo |
| MJ-GGUF | gguf loader (Mojo) | module | LIVE | GGUF loader: header, metadata, tensor directory, staged tensor reads. H1 hardened (2026-11-29): overflow-safe bounds, trailing-byte audit, chat template surfaced as untrusted, malformed corpus + mutation sweep in the gate. Wave H4 (2026-11-29) extended sizing to the full named type table (ggml_sized: legacy quants, Q8_K, the whole IQ family, plain integers, F64, MXFP4); TQ1_0 and TQ2_0 stay unsized on purpose and refuse by name at byte access. | mojo-engine/src/gguf/loader.mojo |
| MJ-TOK | tokenizer (Mojo) | module | LIVE | Byte level BPE and SentencePiece BPE selected by GGUF metadata: byte map, pre-tokenizer, SPM encoder, encode and decode. | mojo-engine/src/tokenizer/ |
| MJ-KV | kv cache (Mojo) | module | LIVE | CPU KV cache: per layer flat f32 K and V stores, the Glimmer layer pattern (sliding ring versus global), append and visible range reads. | mojo-engine/src/kv/cache.mojo |
| MJ-ATTN | attention (Mojo) | module | LIVE | Grouped query attention: single position CPU twin and GPU kernel, prefill loop, tiled and split-KV GPU path with exact merge. | mojo-engine/src/attention/attention.mojo |
| MJ-OPS | ops | module | LIVE | Row and elementwise ops, CPU and GPU: embedding gather, RMSNorm, RoPE, softmax, SwiGLU, residual add, final logit transform, device embedding. | mojo-engine/src/ops/ |
| MJ-KERNELS | kernels | module | LIVE | GPU kernels, one module per kernel: shared dequant, F32 and F16 GEMV, batched prefill GEMM, K1 Q4_K GEMV, Q5_K GEMV, Q6_K GEMV, each with a CPU twin. Wave F1-B added the wave32-striped variants of the K1, Q6_K, and Q5_K GEMVs and the fused gate+up and QKV GEMV modules, all flag-gated and off by default. The tuning wave (2026-11-29) added the fused QKV mixed-V variant (Q4_K V segment, MOJO_ENGINE_FUSE_QKV_MIXED_V) and the VDR wider-load variants of the K1, Q5_K, and Q6_K GEMVs (MOJO_ENGINE_GEMV_VDR), also flag-gated and off by default; record in bench/mojo-engine-wave-tuning-2026-11-29.md. Wave H4 (2026-11-29) added the decode arm to kernels/dequant.mojo: whole-tensor row dequantizers (dequantize_tensor) for fifteen more GGUF types, decoded at load to F32 values; grid IQ types, Q8_K, IQ4_XS, and MXFP4 refuse there by name. | mojo-engine/src/kernels/ |
| MJ-GPU | gpu runtime | module | LIVE | MAX device plumbing: GpuRuntime and the memory budget ledger, device resident weights (one buffer per tensor slot), device KV cache, and the Wave F scratch pool that recycles step buffers. Wave P1 (2026-11-29, lane/p1-rope-race) removed the Wave F shared RoPE span buffer: its in-place refill raced the batch step's alternating K/Q span keys (device-proven as GPU-SPEC defect 3a), so batch spans are now private per call (rope_positions_span_private, contents unchanged via the one rope_span_position definition); the decode step's single-position shared buffer stays, with its safety reasoning recorded in the context header. Host-proven; the batch fix's card window is still owed (named in the wave note). | mojo-engine/src/gpu/, bench/mojo-engine-wave-p1-rope-2026-11-29.md |
| MJ-MODEL | model forward | module | LIVE | The Glimmer transformer forward: CPU forward with ModelConfig from GGUF, and the GPU twin (GpuGlimmerModel, single position layer assembly, batched prefill layer assembly, step level activation residency from Wave F1-A). Wave F1-B plumbed the three kernel-variant flags (GEMV wave32 striping, gate+up fusion, QKV fusion) from EngineConfig through the model into the layer assembly. | mojo-engine/src/model/ |
| PL-F1B | Wave F1-B striping and fusions | module | LIVE | GEMV wave32 striping across Q4_K, Q6_K, Q5_K, plus QKV and Gate/Up fusions in the Mojo kernels and layer assembly, landed 2026-11-29 behind MOJO_ENGINE_GEMV_WAVE32 / MOJO_ENGINE_FUSE_QKV / MOJO_ENGINE_FUSE_GATE_UP, all off by default. Card execution ran 2026-11-29, last in the card line: baseline golden PASS at the F1-A strict standard; wave32 striping golden-clean but 18.5 percent slower decode on gfx1100 (not promoted); the Gate/Up fusion golden-clean and 3.8 percent faster decode (sole default-on candidate; the flip is David's call); the QKV fusion refused by name on the production checkpoint (blk.6.attn_v is Q4_K, the fused launch requires Q6_K V) in every configuration containing it. All defaults remain off; full record in the bench note's card-window section. | mojo-engine/src/kernels/, mojo-engine/src/model/gpu_layer.mojo, bench/mojo-engine-wave-f1b-2026-11-29.md |
| MJ-GEN | generate and sampler | module | LIVE | The generation loop behind the ForwardModel trait (prefill, step, logits), the resident device loop from Wave F1-A, and the greedy sampler. Wave S1 added the sampled twins (generate_sampled, generate_device_sampled) beside the untouched greedy loops; see PL-SAMPLER. | mojo-engine/src/generate/ |
| MJ-RUNNER | runner entry points | module | LIVE | The two end to end entry points: the CLI generation runner over a real model file, and the serve accept loop (dispatch, generation wiring, MCP bridge dispatch, run ingest). | mojo-engine/src/runner/ |
| MJ-SERVE | serve API | module | LIVE | The Mojo only in-process HTTP API: POSIX socket transport through libc, HTTP parse and route, a minimal JSON dialect, pure dispatch, and the static OpenAPI contract at /openapi.json. Routes include /health, /v1/models, /v1/chat/completions, /stats, /debug/log, /history, /leaderboard, and the /mcp bridge. Non-streaming in v1. | mojo-engine/src/serve/ (http, server, socket, json, openapi) |
| MJ-DASH | dashboard page | page | LIVE | The test bench dashboard: one inline HTML and JS page built inside dashboard.mojo (no static files exist), served at GET /. Chat, debug log, model fact sheets, leaderboard, run history, and stats as tiles. It builds itself from the JSON feeds. | mojo-engine/src/serve/dashboard.mojo |
| MJ-FACT | fact sheets | module | LIVE | Per model GGUF fact sheets: family, layer split (sliding versus global, from metadata and tensor signatures), vision proof three ways, served at /v1/models and /v1/models/{id}. | mojo-engine/src/serve/factsheet.mojo |
| MJ-HIST | history and stats | module | LIVE | Run records (hash chained, record_sha256 per record), run history on disk, the leaderboard view, export and ingest of run bundles, and the in-memory stats plus debug ring behind /stats and /debug/log. | mojo-engine/src/serve/history.mojo, mojo-engine/src/serve/stats.mojo |
| MJ-TESTS | Mojo tests and proofs | tests | LIVE | The test bench gate: unit suites under tests/test_*.mojo run by tests/run_tests.sh (200 tests passing at this head), GPU proofs, and server card proof programs. Poison (negative control) gates live here too. | mojo-engine/tests/ |

## Support nodes

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SUP-BENCH | bench notes and gate | records | LIVE | 101 dated bench notes (every speed and correctness claim ties to one), the Rust gate script bench/gate.sh, and timing harnesses. | bench/ |
| SUP-GOLDEN | golden fixtures | records | LIVE | The golden token records and layer diff results both engine lines are checked against, plus the compare tooling. | golden/ |
| SUP-DOCS | planning docs | docs | LIVE | PLAN.md (the phase plan), TODO.md (the task ledger), mojo-engine/DESIGN.md (the engine and test bench design), DECISIONS.md, STATUS.md, and the dated research notes under docs/research/. | PLAN.md, TODO.md, mojo-engine/DESIGN.md, docs/ |

## Planned nodes (named in docs, no code yet)

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| PL-F2 | Wave F2 WMMA prefill | module | LIVE | Tiled LDS plus WMMA prefill path for the Mojo engine (kernels/gemm_wmma.mojo, flag MOJO_ENGINE_PREFILL_WMMA, default off). The disassembly gate counts the instructions: tests/wmma_disasm_gate.sh in the suite, 3 v_wmma_f32_16x16x16_f16 (1 per kernel). Card execution PENDING (bench/mojo-engine-wave-f2-2026-11-29.md). | docs/research/2026-11-08-max-nightly-and-reading-digest.md |
| PL-W1 | Wave W1 wide-tile WMMA prefill | module | LIVE | Wide-tile variant of the F2 WMMA prefill path (kernels/gemm_wmma_wide.mojo, flag MOJO_ENGINE_PREFILL_WMMA_WIDE, default off, requires MOJO_ENGINE_PREFILL_WMMA): one 4-wavefront workgroup owns a 32x32 output tile over tiles staged once per K-step (2,048 B LDS), halving staging and dequant per output element against PL-F2. Batches below one full wide tile refuse by name (gpu_layer_prefill_wmma_unsupported). The disassembly gate counts 6 v_wmma_f32_16x16x16_f16 across both kernel families. Card execution PENDING (bench/mojo-engine-wave-w1-tiles-2026-11-29.md). | bench/mojo-engine-wave-f2-2026-11-29.md harvested design note (a) |
| PL-SAMPLER | Full sampler family (Mojo) | module | LIVE | Temperature, top-k, and top-p sampling, landed 2026-11-29 on lane/s1-sampler (Wave S1). Its own module folder src/sampler/: SamplerConfig (temperature, top_k, top_p, seed; defaults are the greedy point), the distribution built on the spec wave's spec_distribution plus a new top-k stage, and the seeded Sampler (the spec wave's SpecRng) whose temperature-0 pick is generate.sampler's greedy_argmax itself, so default runs are bit-identical to the pre-S1 engine. Engine knobs MOJO_ENGINE_SAMPLE_TEMPERATURE / _TOP_K / _TOP_P / _SEED refuse bad values by name at load and again at construction. Runner wiring: plain CPU and GPU paths sample at positive temperature; the spec sessions receive temperature / top_p / seed through their existing from_engine_config seam, and spec + sampled + top_k refuses by name (spec_sampler_top_k_unsupported) because the spec distribution has no top-k stage. Host-proven (tests/test_sampler.mojo, tests/test_generate.mojo); the device twin's pick stays on the host and its card execution is still owed; the serve API's per-request greedy lock is unchanged (a separate contract). | mojo-engine/src/sampler/, mojo-engine/src/generate/generate.mojo, mojo-engine/src/config.mojo, mojo-engine/src/runner/generate_main.mojo, bench/mojo-engine-wave-s1-sampler-2026-11-29.md |
| PL-QWEN | Qwen3.5 architecture port | module | PLANNED | The qwen35 family (hybrid DeltaNet plus full attention layers, MTP tensors skipped by name at load) running in the Mojo engine, for the staged vision file and Chris's build. Fact sheets already read the file; generation does not. | mojo-engine/src/serve/factsheet.mojo header, mojo-engine/DESIGN.md step 7 |
| PL-VISION | Vision generation path | module | PLANNED | Image input generation. Today the serve API answers images with the named refusal vision_not_ready; nothing is silently dropped. | mojo-engine/DESIGN.md step 7 |
| PL-STREAM | Streaming chat (Mojo serve) | module | PLANNED | Token streaming for the serve API. The v1 OpenAPI contract states non-streaming. | mojo-engine/src/serve/openapi.mojo header |
| PL-SPEC | Mojo speculative decoding wave | module | LIVE | Draft based decoding in the Mojo engine, landed 2026-11-29 on lane/spec-dflash behind MOJO_ENGINE_SPEC_DFLASH and its knobs, all off by default. DFlash first (the drafting-method decision was taken when David ordered the lanes in parallel with DFlash first, superseding the earlier after-F1-B-and-F2 sequencing): DraftSource trait seam, DFlash draft module (CPU), small-T verify GEMV kernel class, KV checkpoint/rewind, the speculative session in the generate path; host proof token-identical to plain greedy on fixtures. GPU port BUILT host-side 2026-11-29 (wave GPU-SPEC, lane/gpu-spec-port): device KV checkpoint/rewind, verify GEMV class completed to all slot dtypes, device verify forward, draft device residency/cache/inject/forward (named exception kernels for NEOX RoPE, two-source block attention, inject mapping), DeviceDflashSpeculator behind the same DraftSource trait, GpuSpecSession, runner GPU+spec arm, gfx1100 compile gate (8 kernels). CARD-PROVEN 2026-11-30 (this wave's own windows, final staging dfc67a7): speculative stream token-identical to the plain GPU stream, GOLDEN_FIRST8_MATCH on every spec leg, draft acceptance 0.4286 (9 of 21 proposed, mean accepted length 1.5). Three defects the windows caught are fixed in GPU-SPEC 8/9/10 (draft suffix map, private rope positions against the shared-span refill race, draft row element offsets). LIVE on device for correctness; NOT a speed win yet (~12.2 s vs plain ~0.72 s per 16 tokens; per-row launch chains named as the follow-up). Medusa heads plug into the same seam later. Wave P2 (2026-11-29, lane/p2-draft-speed, host-side): the draft forward projects in BLOCKS instead of per-row GEMV chains (route + host twin in spec/dflash_block_proj.mojo: batch GEMM route, verify-class chunks where shapes refuse the GEMM; WMMA arm threaded from the existing prefill flag), and the greedy finishes reduce logits ON DEVICE (spec/gpu_argmax.mojo: draft propose and target verify download one Int32 per row instead of [rows][vocab]); sampled paths unchanged, DraftSource seam untouched, every prior named refusal kept. Card re-measure pending (script in the P2 wave note).Wave L1 (2026-11-29/30, lane/l1-lookup-source) added the SECOND DraftSource: LookupDraftSource (src/spec/lookup_source.mojo), a history lookup over the committed tokens (longest-suffix match, most recent occurrence, the itak-spec NgramProposer design) behind MOJO_ENGINE_SPEC_LOOKUP and its five knobs, all off by default and mutually exclusive with SPEC_DFLASH at config load; CPU runner arm only, GPU+lookup refuses by name (spec_lookup_device_unsupported), serve+lookup refuses by name (spec_serve_unsupported); host proof token-identical on the fixture including a cycle-engagement case and a guaranteed-silent case; card execution pending (hit rate and acceptance on real workloads still owed).| mojo-engine/src/spec/, mojo-engine/src/kernels/verify_gemv.mojo, mojo-engine/src/kv/cache.mojo, mojo-engine/src/gpu/device_kv.mojo, bench/mojo-engine-wave-spec-2026-11-29.md, bench/mojo-engine-wave-gpu-spec-2026-11-29.md, bench/mojo-engine-wave-p2-draftspeed-2026-11-29.md, bench/mojo-engine-wave-l1-lookup-2026-11-29.md |
| PL-H4 | Wave H4 GGUF coverage completion | module | LIVE | Full GGUF type table disposition in the Mojo engine, landed 2026-11-29 on lane/h4-coverage. EXECUTED unchanged (F32, F16, Q4_K, Q5_K, Q6_K native kernels). DECODED at load through kernels/dequant.mojo dequantize_tensor into F32 values (BF16, Q8_0, Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, IQ4_NL, I8, I16, I32, I64, F64), executed by the F32 GEMV and embedding paths in model/model.mojo. REFUSED BY NAME: the grid IQ types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M), Q8_K, IQ4_XS, MXFP4 are sized by the loader (ggml_sized) and refuse at decode/compute naming the type, because their codebook tables and field layouts are held in no project source; TQ1_0 and TQ2_0 stay unsized and refuse at the loader. Suite 288 to 314 with tests/test_dequant_rows.mojo. Record in bench/mojo-engine-wave-h4-coverage-2026-11-29.md. | mojo-engine/src/kernels/dequant.mojo, mojo-engine/src/gguf/loader.mojo, mojo-engine/src/model/model.mojo, bench/mojo-engine-wave-h4-coverage-2026-11-29.md |
| PL-H2 | Wave H2 priced load planning | module | LIVE | plan_load prices weights, KV, prefix pool reservation, and draft state in bytes against one device budget BEFORE allocation (src/gpu/load_plan.mojo), with a named yield order (prefix pool, context to its floor, draft cache to its floor, then load_plan_over_budget with the priced figures) and a LoadLedger that charges/releases plans across a session so the committed total over all live builds is one checked number. Emitted on the diag seam (phase load_plan) at every priced load. Flag MOJO_ENGINE_LOAD_PLAN, default off; the runners price only when it is on. Host-tested (16 plan tests + config knobs); no card window yet. | mojo-engine/src/gpu/load_plan.mojo, mojo-engine/src/runner/generate_main.mojo, mojo-engine/src/runner/serve_main.mojo, bench/mojo-engine-wave-h2-ledger-2026-11-29.md |
| PL-PREFIX | Mojo prefix caching wave (H5) | module | LIVE | Prefix caching with per-request isolation in the Mojo engine, landed 2026-11-29 on lane/h5-prefix-cache behind MOJO_ENGINE_PREFIX_CACHE and its knobs, all off by default. Content-hashed blocks (chained FNV-1a over parent hash, salt key, token ids) over the host KvCache row seam: store copies rows out at prefix end, materialize copies the longest pooled prefix into a fresh cache, byte-identical to direct appends (proven). The salt is inside every block identity (the cache_salt pattern): cross-salt reuse is impossible by construction, and a cross-salt content match is counted and emitted as prefix_isolation_refused, served as a miss (the isolation proof test). Pool blocks immutable, sessions private, so divergence is copy-on-write by construction; eviction is LRU over unpinned blocks at the config cap, a fully pinned store refusing prefix_pool_full. Slot affinity scoring (RAD's pick_best_slot) as pure host logic over token histories, and the verbatim tool_call_id cache (RAD's replay cache: raw emitted bytes by call id, FIFO at the config cap) that keeps prefix hits alive across client JSON re-serialization. Host side only: device-resident shared blocks are a named follow-up (the device cache has no block table), as are the serve-layer adoption, capture-at-append store for windowed layers, and a content-hash index. | mojo-engine/src/kv/prefix.mojo, mojo-engine/src/kv/affinity.mojo, mojo-engine/src/kv/tool_calls.mojo, mojo-engine/src/config.mojo, bench/mojo-engine-wave-h5-prefix-2026-11-29.md |
| PL-H3 | Tuned dispatch with named-miss alarm (Mojo) | module | LIVE | Kernel-variant dispatch as data, landed 2026-11-29 on lane/h3-tuned-dispatch behind MOJO_ENGINE_TUNED_DISPATCH (off by default; no flag defaults flipped). A table keyed by (call site, tensor type, shape class, arch, batch class) seeded only from filed card measurements: decode GEMV VDR (+3.0 percent), Gate/Up fusion (+3.8/+2.8 percent, two sessions), fused QKV and its mixed-V pair (+1.4 percent, +4.5 with VDR), WMMA prefill (+1.9 percent at 512 tokens, +8.3 at 1,022), the small-T verify GEMV band; wave32 recorded as a measured loser (18.5 percent slower) and never selectable. A miss or loser resolution is LOUD: a named alarm line (dispatch_miss / dispatch_loser) through the diag seam naming the key and the fallback, never a silent slow path (the AITER 8 percent lesson). The table is data behind config (MOJO_ENGINE_DISPATCH_TABLE text spec with named refusals; MOJO_ENGINE_DISPATCH_ARCH as an operator fact); both runners resolve their flags through dispatched_flags before model construction, and the off path returns the config flags untouched with zero resolutions. Correctness pairing is a test mode (tests/test_dispatch_pairing.mojo): WMMA mirrors vs the f32 GEMM twins at the fp16 bar plus per-row KL, the verify entry's byte identity proven against per-row reference GEMV, VDR/fusion entries asserted as honestly card-only. Batch class is a first-class key dimension (decode 1; verify band 2..11 under the batch-12 kernel-family switch the RAD study documented; batched 12 and up). | mojo-engine/src/dispatch/table.mojo, mojo-engine/src/config.mojo, mojo-engine/src/runner/generate_main.mojo, mojo-engine/src/runner/serve_main.mojo, mojo-engine/tests/test_dispatch.mojo, mojo-engine/tests/test_dispatch_pairing.mojo, bench/mojo-engine-wave-h3-dispatch-2026-11-29.md |
| PL-CORE | itak-core (Go contracts) | module | PLANNED | The shared Go contracts: types, health, event, debug, registry. Published and versioned. | PLAN.md S4, TODO T-1.1 to T-1.3 |
| PL-TYPES | itak-types (Rust contracts) | module | PLANNED | The shared Rust contract types, versioned, named as the contracts home in docs/RULES.md. No crate exists yet. | TODO T-1.4, docs/RULES.md |
| PL-SSM | itak-ssm | module | PLANNED | The state space scan: Mamba-2 scan, Mamba-3 three-term recurrence behind a flag (default off), MIMO rank. | PLAN.md S8, TODO T-5.1 to T-5.3 |
| PL-MOE | itak-moe | module | PLANNED | MoE routing, expert cache, expert streaming from disk. | PLAN.md S8, TODO T-5.4 |
| PL-TRAIN | itak-train | module | PLANNED | Training compute: autograd, optimizers, trainers, LoRA, plus SFT and later DPO/GRPO and Medusa head training. | PLAN.md S10, TODO Phase 7 |
| PL-DISSECT | itak-dissect and .itf | tool | PLANNED | Weight statistics, measured heat maps, .itf (ITF1) conversion, re-quantization planning. | PLAN.md S11, TODO T-8.1, T-8.2 |
| PL-KVT | Advanced KV tiers (Rust) | module | PLANNED | KV tiers beyond the built cache: paged, INT8, compressed, offloaded, radix prefix sharing, attention sink eviction. The built attention crate holds the plain and ring forms only. | PLAN.md S2, TODO Phase 5 notes |
| PL-BACKENDS | More backends and multi-GPU | module | PLANNED | Metal and CUDA backends behind the Compute seam when earned, multi-GPU, tensor parallelism, disaggregated prefill and decode. | PLAN.md S7 |
| PL-GOPHASE6 | Go platform Phase 6 expansion | service | PLANNED | The platform growth the plan names: Ollama compatibility, continuous batching and chunked prefill in the scheduler, model operations (pulls, integrity, versioning), clustering and tenancy. None of it is in the Go tree today. | PLAN.md S9, TODO Phase 6 |

## Absent nodes (spoken of as if present, not in the tree)

| ID | Node | Kind | State | Owns | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| AB-CI | CI and commit gate script | service | ABSENT | Named as the target state in docs/RULES.md (secret scanning in the commit gates, TODO T-1.5; language gates and CI, T-1.7). The tree has no .github/workflows and no CI; bench/gate.sh is a local script and says so in its header. | docs/RULES.md, TODO T-1.5, T-1.7 |
| AB-FUZZ | Fuzz targets | tests | ABSENT | Named as the target state in docs/RULES.md: a fuzz target for each bounded parser. No fuzz target exists in the tree today. | docs/RULES.md |
| AB-DB | Platform database | service | ABSENT | No database exists on the Go platform side: no SurrealDB, SQL, or Redis import or call anywhere in platform/. All platform state is in memory (cache, scheduler, diag). | platform/ (searched in full) |
| AB-SHMEM | Shared memory data plane | module | ABSENT | Tensors moving between the Go platform and the Rust engine over shared memory exists only as a comment ("tensors move over shared memory later"). The real data plane is NDJSON over the socket. | platform/internal/engine/unix.go |

## Drift found while building this map (old MAP.md against the code)

1. The old docs/MAP.md had no node for the Mojo engine at all. Its
   only Mojo entry was an external "Mojo lab" node that prototypes
   supposedly graduate from. The Mojo work is in this repo, in
   mojo-engine/, and it is the live line. Fixed by this map and by
   the MAP.md rewrite in the same landing.
2. mojo-engine/README.md carries a "Deliberately not built yet" list
   (GGUF loader, kernels past K1, attention, generation loop,
   sampler, serving front end). Every item on that list is built and
   in the tree. The README is stale; the code and DESIGN.md agree
   with each other, not with the README. Not fixed here (docs-only
   map landing); named so the next README pass can close it.
3. The old MAP.md grid said the Go platform pulls models from the
   registries. The Go tree has no outbound HTTP and no pull code;
   model operations are Phase 6 plan items. This map marks that
   wire PLANNED (see WIRES.md).
4. docs/RULES.md speaks of itak-types (Rust) as the contracts home
   in the present tense. No such crate exists; TODO T-1.4 still
   lists it. This map marks it PLANNED.
5. The old MAP.md said itak-kv is consumed by the wgpu resident
   session, which is right, but the engine binary itself has no
   itak-kv, itak-spec, wgpu-compute, or arch-llama dependency at
   all: the Rust serving path is CPU only. The wires in WIRES.md
   follow the Cargo manifests, not the old prose.
