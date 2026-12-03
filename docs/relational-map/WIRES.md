# Relational map: wires

Every connection between the nodes in NODES.md, traced both ways:
the wire itself, and the backlink (the reverse relationship, named,
or "none"). First built from the code at branch head b5522f2
(mojo-max-engine), 2026-11-18; verified against head 6440d0a0 on
2026-12-03 (relmap visual verification pass): Cargo manifests for the Rust wires,
imports for the Go and Mojo wires.

Wires to or from PLANNED and ABSENT nodes are marked in the Kind
column. They describe the shape the plan promises, not code that
runs today.

## Rust workspace wires

| ID | From | To | Kind | Backlink |
| :--- | :--- | :--- | :--- | :--- |
| W01 | RS-ENGINE | RS-SEAM | hosts (serves the protocol on the socket) | RS-SEAM is served by RS-ENGINE |
| W02 | RS-ENGINE | RS-GGUF | calls (parse and dequantize) | RS-GGUF hands parsed files to RS-ENGINE |
| W03 | RS-ENGINE | RS-TOK | calls (encode and decode) | RS-TOK tokenizes for RS-ENGINE |
| W04 | RS-ENGINE | RS-LOADER | calls (load model behind the coverage gate) | RS-LOADER loads models for RS-ENGINE |
| W05 | RS-ENGINE | RS-GLIMMER | calls (architecture forward) | RS-GLIMMER returns logits to RS-ENGINE |
| W06 | RS-ENGINE | RS-CPU | calls (Compute backend; the only backend the binary depends on) | RS-CPU executes the forward for RS-ENGINE |
| W07 | RS-LOADER | RS-GGUF | reads (implements traits over the parsed file) | RS-GGUF is the file layer RS-LOADER bridges from |
| W08 | RS-LOADER | RS-GLIMMER | writes (implements its Metadata and TensorSource traits) | RS-GLIMMER receives metadata and tensors through RS-LOADER |
| W09 | RS-LOADER | RS-DFLASH | reads (draft file census and conditioning inputs) | RS-DFLASH files are inventoried through RS-LOADER |
| W10 | RS-CPU | RS-GLIMMER | reads (implements its Compute trait) | RS-GLIMMER runs on RS-CPU |
| W11 | RS-CPU | RS-MATH | calls (reference f32 arithmetic) | RS-MATH returns activations to RS-CPU |
| W12 | RS-CPU | RS-GGUF | calls (dequantization) | RS-GGUF dequantizes for RS-CPU |
| W13 | RS-CPU | RS-ATTN | reads and writes (KV storage) | RS-ATTN holds cache state for RS-CPU |
| W14 | RS-WGPU | RS-GLIMMER | reads (implements its Compute trait) | RS-GLIMMER can run on RS-WGPU (bench path) |
| W15 | RS-WGPU | RS-GGUF | calls (dequantization and upload) | RS-GGUF supplies weights to RS-WGPU |
| W16 | RS-WGPU | RS-ATTN | reads (KV shapes and masks) | RS-ATTN defines the cache layout RS-WGPU mirrors on device |
| W17 | RS-WGPU | RS-KV | reads and writes (prefix snapshots through the store seam) | RS-KV serves snapshot capture and restore to the RS-WGPU resident session |
| W18 | RS-WGPU | RS-DFLASH | calls (device DFlash session) | RS-DFLASH drafts on device for RS-WGPU |
| W19 | RS-KV | RS-ATTN | reads and writes (snapshots captured from and restored into KvCache) | RS-ATTN holds the cache state RS-KV persists |
| W20 | RS-ARCH | RS-GGUF | reads (metadata and tensors) | RS-GGUF supplies RS-ARCH |
| W21 | RS-ARCH | RS-ATTN | reads and writes (KV cache) | RS-ATTN holds cache state for RS-ARCH |
| W22 | RS-ARCH | RS-MATH | calls (reference f32 arithmetic) | RS-MATH returns activations to RS-ARCH |
| W23 | RS-DFLASH | RS-MATH | calls (reference f32 arithmetic) | RS-MATH returns activations to RS-DFLASH |
| W24 | RS-SPEC | RS-DFLASH | calls (block drafting) | RS-DFLASH drafts blocks for RS-SPEC |
| W25 | RS-SPEC | RS-GLIMMER | calls (target forward for verification) | RS-GLIMMER verifies drafts for RS-SPEC |
| W26 | RS-SPEC | RS-CPU | calls (Compute backend) | RS-CPU executes for RS-SPEC |
| W27 | RS-SPEC | RS-WGPU | calls (resident GPU target driver) | RS-WGPU runs the resident target for RS-SPEC |
| W28 | RS-TOK | RS-GGUF | reads (vocabulary and merges data; no crate dependency by design) | RS-GGUF supplies the vocabulary RS-TOK builds from |
| W29 | RS-GGUF | EXT-MODELS | reads (mmap of the model file) | EXT-MODELS are opened by RS-GGUF |
| W30 | RS-WGPU | EXT-SERVER | runs on (Vulkan via wgpu) | EXT-SERVER hosts RS-WGPU |
| W31 | RS-ENGINE | EXT-LLAMA | compared against (benchmarks and goldens) | none |

## Go platform wires

| ID | From | To | Kind | Backlink |
| :--- | :--- | :--- | :--- | :--- |
| W32 | EXT-CLIENT | GO-SERVER | calls (HTTPS API) | GO-SERVER returns responses and streams tokens (SSE) to EXT-CLIENT |
| W33 | GO-TORCHD | GO-SERVER | hosts (builds and runs the HTTP server) | GO-SERVER is wired up by GO-TORCHD |
| W34 | GO-TORCHD | GO-SUPER | hosts (starts supervision when an engine binary is configured) | GO-SUPER reports lifecycle state to GO-TORCHD |
| W35 | GO-TORCHD | GO-ENGINE | calls (DialUnix when a socket is configured) | GO-ENGINE connects GO-TORCHD to the seam |
| W36 | GO-SERVER | GO-AUTH | calls (middleware wraps every route but /healthz) | GO-AUTH guards GO-SERVER |
| W37 | GO-SERVER | GO-CACHE | reads and writes (exact match response cache) | GO-CACHE serves cached responses to GO-SERVER |
| W38 | GO-SERVER | GO-TEMPLATE | calls (renders the model's chat template) | GO-TEMPLATE renders prompts for GO-SERVER |
| W39 | GO-SERVER | GO-DIAG | writes (request, route, and error counters) | GO-DIAG is read back through the GO-SERVER /debug route |
| W40 | GO-SERVER | GO-SCHED | calls (Acquire before generation) | GO-SCHED grants generation slots to GO-SERVER |
| W41 | GO-SERVER | GO-ENGINE | calls (Client interface: Generate, Embed, Health) | GO-ENGINE returns tokens, vectors, and health to GO-SERVER |
| W42 | GO-SUPER | GO-ENGINE | reads (implements Client by delegating to the socket client) | GO-ENGINE is the surface GO-SUPER presents as |
| W43 | GO-SUPER | RS-ENGINE | hosts (subprocess: start, health wait, restart within budget) | RS-ENGINE reports lifecycle state to GO-SUPER |
| W44 | GO-ENGINE | RS-SEAM | writes (NDJSON requests over the unix socket) | RS-SEAM returns token frames and engine health to GO-ENGINE |
| W45 | GO-AUTH | GO-DIAG | calls (FailureRecorder interface, no import) | GO-DIAG records auth failures for GO-AUTH |
| W46 | EXT-ORIG | GO-SERVER | informs (successor scope and audit record) | GO-SERVER is part of the successor of EXT-ORIG |
| W47 | GO-SERVER | EXT-SERVER | hosts on (the daemon runs on the home server) | EXT-SERVER hosts GO-SERVER |

## Mojo engine wires

| ID | From | To | Kind | Backlink |
| :--- | :--- | :--- | :--- | :--- |
| W48 | MJ-MAIN | MJ-CONFIG | calls (EngineConfig.load) | MJ-CONFIG configures MJ-MAIN |
| W49 | MJ-MAIN | MJ-GGUF | calls (loader state report) | MJ-GGUF reports through MJ-MAIN |
| W50 | MJ-RUNNER | MJ-GEN | calls (generate and generate_device) | MJ-GEN generates for MJ-RUNNER |
| W51 | MJ-RUNNER | MJ-MODEL | calls (builds GpuGlimmerModel and the CPU model) | MJ-MODEL runs forwards for MJ-RUNNER |
| W52 | MJ-RUNNER | MJ-TOK | calls (vocab load, encode, decode) | MJ-TOK tokenizes for MJ-RUNNER |
| W53 | MJ-RUNNER | MJ-SERVE | hosts (the serve accept loop dispatches into the serve modules) | MJ-SERVE is served by MJ-RUNNER |
| W54 | MJ-MODEL | MJ-GGUF | reads (tensor reads through the loader) | MJ-GGUF supplies MJ-MODEL |
| W55 | MJ-MODEL | MJ-KV | reads and writes (CPU KV cache) | MJ-KV holds cache state for the CPU forward in MJ-MODEL |
| W56 | MJ-MODEL | MJ-ATTN | calls (attention, CPU twin and GPU path) | MJ-ATTN attends for MJ-MODEL |
| W57 | MJ-MODEL | MJ-KERNELS | calls (GEMV and GEMM kernels) | MJ-KERNELS multiply for MJ-MODEL |
| W58 | MJ-MODEL | MJ-OPS | calls (norm, RoPE, SwiGLU, embedding, final logit) | MJ-OPS returns rows to MJ-MODEL |
| W59 | MJ-MODEL | MJ-GPU | calls (device runtime, device KV, resident weights) | MJ-GPU hosts the device side of MJ-MODEL |
| W60 | MJ-MODEL | MJ-GEN | reads (implements the ForwardModel trait the loop drives) | MJ-GEN drives MJ-MODEL through the trait |
| W61 | MJ-GPU | MJ-KV | reads (device KV mirrors the cache layout) | MJ-KV defines the layout MJ-GPU mirrors |
| W62 | MJ-ATTN | MJ-OPS | calls (rope_cpu and softmax_cpu) | MJ-OPS serves MJ-ATTN |
| W63 | MJ-TOK | MJ-GGUF | reads (vocab from the loader) | MJ-GGUF supplies MJ-TOK |
| W64 | MJ-SERVE | MJ-MODEL | calls (chat completions run the model) | MJ-MODEL generates for MJ-SERVE |
| W65 | MJ-SERVE | MJ-GEN | calls (generation loop and greedy sampler) | MJ-GEN generates for MJ-SERVE |
| W66 | MJ-SERVE | MJ-FACT | calls (model fact sheets for /v1/models) | MJ-FACT describes models for MJ-SERVE |
| W67 | MJ-SERVE | MJ-HIST | reads and writes (run records, history, leaderboard, stats) | MJ-HIST is served through MJ-SERVE |
| W68 | MJ-SERVE | MJ-CONFIG | reads (serve limits and caps) | MJ-CONFIG bounds MJ-SERVE |
| W69 | MJ-DASH | MJ-SERVE | reads (fetches /openapi.json and the JSON feeds over HTTP) | MJ-SERVE feeds MJ-DASH |
| W70 | EXT-CLIENT | MJ-SERVE | calls (HTTP API and the MCP style bridge) | MJ-SERVE returns responses to EXT-CLIENT |
| W71 | MJ-GPU | EXT-SERVER | runs on (MAX device on the RX 7900 XTX) | EXT-SERVER hosts MJ-GPU |
| W72 | MJ-GGUF | EXT-MODELS | reads (staged tensor reads from the model file) | EXT-MODELS are opened by MJ-GGUF |
| W73 | MJ-MODEL | MJ-DIAG | emits (phase lines through the diag seam; most modules do the same) | MJ-DIAG carries MJ-MODEL diagnostics out |
| W74 | MJ-RUNNER | EXT-LLAMA | compared against (dated bench notes, same card, same file) | none |

## Support wires

| ID | From | To | Kind | Backlink |
| :--- | :--- | :--- | :--- | :--- |
| W75 | SUP-GOLDEN | RS-GLIMMER | verifies (golden token records and layer diffs) | RS-GLIMMER is checked against SUP-GOLDEN |
| W76 | SUP-GOLDEN | MJ-GEN | verifies (the golden first 8 tokens the runner must match) | MJ-GEN is checked against SUP-GOLDEN |
| W77 | SUP-BENCH | RS-WGPU | measures (gate.sh runs the workspace tests; notes record kernel benches) | RS-WGPU results land in SUP-BENCH |
| W78 | SUP-BENCH | MJ-GPU | measures (wave notes record card windows, witness logs, speeds) | MJ-GPU results land in SUP-BENCH |
| W79 | SUP-DOCS | MJ-MODEL | informs (DESIGN.md is the design record the engine is built from) | MJ-MODEL work updates SUP-DOCS |

## Planned and absent wires

| ID | From | To | Kind | Backlink |
| :--- | :--- | :--- | :--- | :--- |
| W80 | GO-SERVER | PL-CORE | reads (PLANNED: contracts, health, events) | PL-CORE is imported by GO-SERVER |
| W81 | EXT-GOAGENT | PL-CORE | informs (PLANNED: debug and event ports descend from it) | PL-CORE descends from EXT-GOAGENT |
| W82 | PL-TRAIN | RS-ENGINE | writes (PLANNED: trained heads and adapters) | RS-ENGINE loads artifacts written by PL-TRAIN |
| W83 | GO-SERVER | PL-TRAIN | calls (PLANNED: training API) | PL-TRAIN reports progress to GO-SERVER |
| W84 | PL-DISSECT | RS-GGUF | writes (PLANNED: .itf files the loader reads) | RS-GGUF reads what PL-DISSECT writes |
| W85 | GO-SERVER | EXT-REG | reads (PLANNED: model pulls; no pull code exists today) | EXT-REG serves pulls to GO-SERVER |
| W86 | MJ-SERVE | PL-VISION | refuses (PLANNED path: images answered vision_not_ready until it lands) | PL-VISION lands behind the MJ-SERVE refusal |
| W87 | MJ-GEN | PL-SAMPLER | extends (landed 2026-11-29: the sampler family grew out of the greedy sampler as src/sampler/; the sampled generate twins sit beside the untouched greedy loops, greedy stays the default everywhere, and the spec sessions take temperature / top_p / seed through their existing seam while spec top_k refuses by name) | PL-SAMPLER completes MJ-GEN |
| W88 | MJ-MODEL | PL-QWEN | extends (PLANNED: the qwen35 architecture lands in the model module) | PL-QWEN runs inside MJ-MODEL |
| W89 | MJ-KERNELS | PL-F1B | extends (landed 2026-11-29: wave32-striped variants in the GEMV kernels, flag off by default) | PL-F1B speeds up MJ-KERNELS |
| W90 | MJ-MODEL | PL-F1B | extends (landed 2026-11-29: QKV and Gate/Up fusions in the layer assembly, flags off by default) | PL-F1B speeds up MJ-MODEL |
| W91 | MJ-KERNELS | PL-F2 | extends | PL-F2 speeds up MJ-KERNELS |
| W92 | MJ-SERVE | PL-STREAM | extends (PLANNED: streaming grows out of the v1 non-streaming API) | PL-STREAM completes MJ-SERVE |
| W93 | MJ-GEN | PL-SPEC | extends (landed 2026-11-29: the speculative session grows out of the generation loop behind MOJO_ENGINE_SPEC_DFLASH, off by default; GPU port built host-side the same day behind the same flag plus MOJO_ENGINE_GPU, compile-gated for gfx1100; card-proven 2026-11-30: token-identical lossless stream, golden pass, acceptance 0.4286; currently ~17x slower than plain decode, speed follow-ups named in the wave note; Wave P2 landed the follow-ups host-side 2026-11-29: block draft projections + device argmax finishes, card re-measure pending; Wave L1 added the lookup DraftSource behind MOJO_ENGINE_SPEC_LOOKUP on the CPU arm of the same session, host-proven token-identical, card execution pending; Wave L1-GPU wired the lookup onto the device session on 2026-11-30 (runner GPU+lookup arm; spec_lookup_device_unsupported removed; sampled composition wired; card window ran the same day: the lookup's device side is proven for correctness on the real file (token-identical, 12/12 acceptance on the repeating passage, sampled determinism), with the 2,100-token leg refused by name at the verify forward's window wrap and a labeled 2,000-token substitute measured in its place; Wave VERIFY-WRAP removed that wrap refusal from the verify forward on 2026-11-30 (rows route at the append/attention pair, host-proven in tests/test_verify_wrap.mojo; the 2,100-token leg and a 4,300-token two-wrap leg are owed as card runs, scripted in bench/mojo-engine-wave-verify-wrap-2026-11-30.md) | PL-SPEC speeds up MJ-GEN |
| W94 | RS-ATTN | PL-KVT | extends (PLANNED: the advanced KV tiers grow out of the built cache) | PL-KVT extends RS-ATTN |
| W95 | RS-WGPU | PL-BACKENDS | extends (PLANNED: new backends land beside the wgpu backend, behind the same Compute trait) | PL-BACKENDS sit beside RS-WGPU |
| W96 | GO-SERVER | PL-GOPHASE6 | extends (PLANNED: the Phase 6 growth lands in the platform) | PL-GOPHASE6 grows GO-SERVER |
| W97 | GO-ENGINE | AB-SHMEM | writes (ABSENT: only a comment promises it; the real plane is W44) | none |
| W98 | SUP-DOCS | AB-CI | informs (ABSENT: RULES.md names the gates as target state) | none |
| W99 | SUP-DOCS | AB-FUZZ | informs (ABSENT: RULES.md names fuzz targets as target state) | none |
| W100 | GO-SERVER | AB-DB | reads and writes (ABSENT: no database calls exist; state is in memory) | none |
| W101 | MJ-GPU | PL-H2 | extends (landed 2026-11-29: the load plan lives in the gpu module, pricing through the same accounting the builders reserve with: weights_total_bytes, kv_total_bytes, the scratch envelope) | PL-H2 prices MJ-GPU loads |
| W102 | MJ-RUNNER | PL-H2 | calls (generate phases and the GPU+spec arm price before building when MOJO_ENGINE_LOAD_PLAN is on, off by default; the spec arm also prices the draft and builds at the yielded figures) | PL-H2 gates MJ-RUNNER device builds |
| W103 | MJ-SERVE | PL-H2 | calls (the per-request GPU rebuild prices through the same plan form when the flag is on; an over-budget request refuses by name at the plan) | PL-H2 gates MJ-SERVE rebuilds |
| W104 | MJ-CONFIG | PL-H2 | configures (MOJO_ENGINE_LOAD_PLAN, MOJO_ENGINE_PREFIX_POOL_BYTES, and the two yield-floor knobs, all with inert defaults) | PL-H2 reads its limits from MJ-CONFIG |
| W105 | MJ-KV | PL-PREFIX | extends (landed 2026-11-29, wave H5: the prefix pool, slot affinity scoring, and the verbatim tool_call_id cache grow out of the KV cache's row seam, behind MOJO_ENGINE_PREFIX_CACHE, off by default; host side only, device residency a named follow-up) | PL-PREFIX reuses MJ-KV prefixes across requests |
| W106 | MJ-SERVE | PL-PREFIX | extends (PLANNED wiring: the serve layer builds the pool, places requests by slot affinity, and records / substitutes tool-call bytes; the H5 modules are landed and proven, the serve adoption is the follow-up) | PL-PREFIX speeds up MJ-SERVE multi-turn traffic |
| W107 | MJ-KERNELS | PL-W1 | extends | PL-W1 widens the WMMA prefill tiles of PL-F2 inside MJ-KERNELS |
| W108 | MJ-RUNNER | PL-H3 | resolves through (landed 2026-11-29 on lane/h3-tuned-dispatch behind MOJO_ENGINE_TUNED_DISPATCH, default ON since the 2026-11-30 promotion: both runners pass their kernel-variant flags, the wide-tile flag included, through dispatched_flags before model construction; explicitly off returns the config flags untouched with zero resolutions) | PL-H3 tunes MJ-RUNNER |
| W109 | MJ-KERNELS | PL-BEAT1 | extends | PL-BEAT1 adds the dequantize-once F16 prefill route inside MJ-KERNELS: kernels/dequant_f16.mojo stages F16 operands through the F2 element helpers, kernels/gemm_f16_wmma.mojo multiplies them with the wide-tile WMMA shape |
| W110 | PL-H3 | PL-BEAT1 | promotes | The seeded dispatch table resolves the dequant_f16 variant ahead of the wide/F2 rows at both prefill shapes (landed 2026-12-01, Beat-It Wave 1); MOJO_ENGINE_PREFILL_DEQUANT_F16=0 is the named opt-out |
| W111 | MJ-KERNELS | PL-BEAT2 | extends | PL-BEAT2 adds the big-tile F16 WMMA kernel inside MJ-KERNELS: kernels/gemm_f16_wmma.mojo gains f16_gemm_wmma_big_kernel, a 128x64 output tile with vec4 staging loads over the same dequantized F16 operands PL-BEAT1 stages |
| W112 | PL-H3 | PL-BEAT2 | promotes | The seeded dispatch table resolves the dequant_f16_big variant ahead of the dequant_f16 rows at both prefill shapes (landed 2026-12-01, Beat-It Wave 2); MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 is the named opt-out back to the wave-1 kernel, and MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the variant with its route |
| W113 | MJ-KERNELS | PL-BEAT3 | extends | PL-BEAT3 adds the vectorized fast dequant kernels inside MJ-KERNELS: kernels/dequant_f16.mojo gains the fast kernel family (32 threads per super-block, 8 elements per thread inside one scale group, vec4 loads and F16 stores) filling the same F16 scratch PL-BEAT1 stages, bit-identical operands |
| W114 | PL-H3 | PL-BEAT3 | promotes | The seeded dispatch table resolves the dequant_f16_fast variant ahead of the dequant_f16_big rows at both prefill shapes (landed 2026-12-01, Beat-It Wave 3); MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0 is the named opt-out back to the wave-2 resolution, and MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the variant with its route |
| W115 | PL-SAMPLER | UPSTREAM-NN-SAMPLING | delegates (landed 2026-12-01, adoption lane 1: src/sampler/upstream_gpu.mojo calls the compiled nn.sampling package from the pinned MAX 26.7 install, Apache 2.0 with LLVM exceptions, imported not copied: topk_topp_masked_probs for the device distribution and topk_topp_sampling_from_prob[from_logits] for device picks with temperature / top-k / top-p / min-p fused; greedy delegates as top_k 1, upstream's first-argmax rule) | PL-SAMPLER gains the maintained upstream device sampler beside its host path |
| W116 | MJ-KERNELS | PL-BEAT4 | extends | PL-BEAT4 adds the double-buffered big-tile GEMM kernel inside MJ-KERNELS: kernels/gemm_f16_wmma.mojo gains f16_gemm_wmma_big_dbuf_kernel, the PL-BEAT2 big kernel's staging schedule rebuilt as a two-set LDS ping-pong over the same operands and the same K-order accumulation |
| W117 | PL-H3 | PL-BEAT4 | promotes | The seeded dispatch table resolves the dequant_f16_dbuf variant ahead of the dequant_f16_fast rows at both prefill shapes (landed 2026-12-01, Beat-It Wave 4); MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF=0 is the named opt-out back to the wave-3 resolution, and MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 and MOJO_ENGINE_PREFILL_DEQUANT_F16=0 block the variant with its kernel and its route |
| W118 | MJ-ATTN | PL-BEAT5 | extends | PL-BEAT5 adds the GQA-grouped tiled attention kernel inside the batched layer (model/gpu_layer_batch.mojo gains attention_batch_tiled_gqa_kernel): one block per (batch element, KV head, split) stages each K/V tile once into shared memory and runs every Q head of the group against it, where the Wave E kernel's block per (element, Q head, split) re-reads the span once per head; the per-head float path is preserved operation for operation, so the partials are bit-identical and the merge kernel is untouched |
| W119 | PL-H3 | PL-BEAT5 | promotes | The seeded dispatch table resolves the attn_gqa variant at the prefill.attention site (tensor type any) at both prefill shapes (landed 2026-12-01, Beat-It Wave 5); MOJO_ENGINE_PREFILL_ATTN_GQA=0 is the named opt-out back to the Wave E per-head kernel |
| W120 | MJ-MODEL | PL-BEAT6 | extends | PL-BEAT6 adds the device-resident prefill route inside the GPU model (model/gpu_model.mojo gains prefill_batch_resident and _plain_rms_norm_batch_device; ops/gpu_embedding.mojo gains the batched embedding gather; model/gpu_layer_batch.mojo gains the resident layer-step boundary gpu_layer_step_batch_buf_cfg): the batch lives on device from the embedding gather to the single final download, where the host-chained route crosses to the host at every stage boundary |
| W121 | PL-H3 | PL-BEAT6 | promotes | The seeded dispatch table resolves the prefill_resident variant at the prefill.residency site (tensor type any) at both prefill shapes (landed 2026-12-01, Beat-It Wave 6); MOJO_ENGINE_PREFILL_RESIDENT=0 is the named opt-out back to the host-chained route |
| W122 | MJ-MODEL | PL-BEAT7 | extends | PL-BEAT7 adds the batched KV append inside the batched layer step (model/gpu_layer_batch.mojo gains kv_batch_scatter_rows_kernel, the kv_append_slots_consecutive plan gate, and the kv_scatter_rows_cpu mirror): the append is planned through the cache's own slot validation and commit, then scattered in one launch per K/V when the planned slots are consecutive, where the per-row route launches twice per row |
| W123 | PL-H3 | PL-BEAT7 | promotes | The seeded dispatch table resolves the prefill_kv_append_batch variant at the prefill.kv_append site (tensor type any) at both prefill shapes (landed 2026-12-01, Beat-It Wave 7); MOJO_ENGINE_PREFILL_KV_APPEND_BATCH=0 is the named opt-out back to the per-row append |
| W124 | MJ-MODEL | PL-BEAT8 | extends | PL-BEAT8 adds the arena provisioning inside the dequant route (gpu/context.mojo gains GpuRuntime.dequant_f16_scratch, one grow-only F16 arena on the runtime; model/gpu_layer_batch.mojo's _gemm_u8_buf_batch takes the route's scratch from the arena and creates the route's output uninitialized under the kernels' full-write audit, where the per-call route allocates the scratch fresh and zero-fills the output) |
| W125 | PL-H3 | PL-BEAT8 | promotes | The seeded dispatch table resolves the dequant_f16_arena variant at the prefill.gemm site (per tensor type Q4_K/Q5_K/Q6_K) at both prefill shapes (landed 2026-12-01, Beat-It Wave 8); MOJO_ENGINE_PREFILL_DEQUANT_F16_ARENA=0 is the named opt-out back to the per-call provisioning, and MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the variant with its route |
| W126 | MJ-MODEL | PL-BEAT9 | extends | PL-BEAT9 changes the decode layer's FFN pair route (model/gpu_layer.mojo's gpu_layer_step_buf): with the variant resolved, gate and up run as two separate VDR GEMV launches (_proj_layer_buf at suffixes 10 and 11) where the F1-B fused launch (_proj_gate_up_buf, kernels/gate_up_gemv.mojo) ran before; no kernel changed, and the fused launch remains in the tree behind the opt-out |
| W127 | PL-H3 | PL-BEAT9 | promotes | The seeded dispatch table asks for the gate_up_separate_vdr variant BY NAME at the decode.ffn_pair site ahead of the plain pair ask (landed 2026-12-01, Beat-It Wave 9); an operator who explicitly set MOJO_ENGINE_FUSE_GATE_UP=1 is the named opt-out back to the fused launch (config/kernels.mojo's new fuse_gate_up_set record carries the explicitness through dispatched_flags), and an operator table without the row resolves the pair through the F1-B fused row exactly as before |
| W128 | PL-H3 | PL-BEAT10 | promotes | The seeded dispatch table asks for the verify_resident variant BY NAME at the spec.verify_residency site (landed 2026-12-01, Beat-It Wave 10); an operator who explicitly set MOJO_ENGINE_SPEC_VERIFY_RESIDENT=0 is the named opt-out back to the host-chained verify forward (config/spec.mojo's new verify_resident_set record carries the explicitness through dispatched_flags), and an operator table without the row resolves the verify forward exactly as before |
| W129 | PL-BEAT10 | PL-SPEC | runs | The speculative session's target forwards execute through the resident capturing core when the variant resolves: device gather for the verify embeddings, buffer layer steps with the batched append on the no-wrap route, captures staged on device with one download; the resident proof's leg C holds the session's streams identical to the plain reference across the 2,048 window wrap and the double wrap |
| W130 | PL-H3 | PL-BEAT11 | promotes | The seeded dispatch table asks for the q5k_vdr_hoist variant BY NAME at the decode.gemv site (tensor type Q5_K, shape row, batch class b1, identity claimed) ahead of the plain VDR resolution, and only when the VDR route stands (landed 2026-12-01, Beat-It Wave 11); an operator who explicitly set MOJO_ENGINE_GEMV_Q5K_HOIST=0 is the named opt-out back to the plain VDR kernel (config/kernels.mojo's gemv_q5k_hoist_set record carries the explicitness through dispatched_flags), and an operator table without the row resolves the head exactly as before |
| W131 | MJ-MODEL | PL-BEAT11 | extends | PL-BEAT11 changes the decode head route (model/gpu_layer.mojo's _gemv_u8_buf, reached from the output projection through _proj_output_buf and gpu_logits_buf): with the variant resolved, the Q5_K output projection launches q5k_gemv_kernel_vdr_hoist_r2 at even row counts and q5k_gemv_kernel_vdr_hoist at odd counts (the r2 kernels read and write row pairs unconditionally; both kernels are bit-identical to the VDR kernel) where the plain VDR kernel ran before; the same landing makes the host-row logits surface (gpu_logits) pass the GEMV route flags through, as the resident surface already did, where it previously dropped them |
| W132 | MJ-RUNNER | MJ-TELEM | feeds | The runners own the telemetry sink and call its builders at the diag choke points (start after config load, dispatch resolution, model load, generate completion in the shared _report_results, spec verdicts, refusals including the one-shot path in main's catch, serve accept-loop requests); MJ-TELEM turns those events into OTLP spans posted to the configured collector and changes no runner output when disabled |
| W133 | MJ-TELEM | MJ-DIAG | emits | The exporter's own diagnostics ride the diag seam like every module's (phase telemetry: exporter_started, exporter_disabled, batch_flushed, batch_dropped with the named reason and drop total) |
| W134 | MJ-CONFIG | MJ-TELEM | configures | MOJO_ENGINE_OTEL_ENDPOINT (config/telemetry.mojo, registered in the settings registry under the [telemetry] section, MEMORY class) decides whether the sink exists at all and where it posts; empty is the disabled default |
| W135 | SUP-LICENSES | UPSTREAM-NN-SAMPLING | records terms for | The imports ledger (mojo-engine/licenses/IMPORTS.md, landed 2026-12-02) records the Modular MAX kernel library as this tree's one import: the compiled packages the engine binds (max.gpu family across the kernels and runtime, nn.sampling and layout in src/sampler/upstream_gpu.mojo) under the Apache License 2.0 with LLVM Exceptions, license text held at mojo-engine/licenses/modular-apache-2.0.txt; the convention is that no import lands without its license text and its ledger row in the same commit |
| W136 | SUP-LICENSES | EXT-LLAMA | records terms for | The same ledger records llama.cpp as a reference, not an import: the GGUF format and K-quant block layouts the loader and dequantizers are written against, under the MIT License, text held at mojo-engine/licenses/llama.cpp-mit.txt; its IQ codebook tables are a PLANNED import in the ledger and become an import row the day the tables land |
| W137 | MJ-ATTN | PL-BEAT12 | extends | PL-BEAT12 restructures the wave-5 grouped attention partials inside the batched layer (model/gpu_layer_batch.mojo gains attention_batch_tiled_gqa_splitdot_kernel beside attention_batch_tiled_gqa_kernel): the score dot over head_dim is summed by a team of threads over strided slices and combined in a fixed order through shared memory, and the tile max / partial sum folds run as strided lane partials, where the grouped kernel's one thread walks the dot and the folds serially; the merge kernel and the split-KV layout are untouched, and the regrouped summation is the batch-invariance gate's second named exception (worst 5.96e-07 against the 1e-6 bound) |
| W138 | PL-H3 | PL-BEAT12 | promotes | The seeded dispatch table asks for the attn_gqa_splitdot variant BY NAME at the prefill.attention site (tensor type any, both prefill shapes, batch class b12p, identity NOT claimed) whenever the table rows it (landed 2026-12-02, Beat-It Wave 12, under David's grant of the gate's second named exception); an operator who explicitly set MOJO_ENGINE_PREFILL_ATTN_GQA_SPLITDOT=0 is the named opt-out back to the wave-5 grouped kernel, the grouped route's own opt-out blocks the variant too, and an operator table without the rows resolves attention exactly as before |
| W139 | MJ-CONFIG | PL-PATHS | hosts | The paths module lives in the config package (src/config/paths.mojo): EngineConfig carries PathsKnobs, load_paths runs in the load orchestrator, and the five knobs (PATH_PRESET, CACHE_DTYPE, CACHE_LAYOUT, MATMUL_OPERAND, ACTIVATION_DTYPE) are registered in the settings registry under the [paths] section (four MEMORY class, the matmul operand BEHAVIOR) |
| W140 | PL-PATHS | PL-H3 | records into | resolve_paths runs inside dispatched_flags after the standing variant resolutions, on both dispatch branches: preset as base layer, explicit slot knobs overriding, illegal combinations refused by name (path_route_unbuilt, path_combo_paged_needs_trigger); the resolved routes land on EffectiveFlags as text fields, and the selection lines (paths.select, one paths.slot per slot) ride the diag seam under phase paths |
| W141 | PL-PATHS | MJ-GPU | prices | The one bytes-per-element definition (config.paths.cache_bytes_per_element) is consumed by the four byte-math sites (kv_size_accounting and KvCheckpoint.snapshot_bytes in kv/cache.mojo; kv_buffer_bytes and DeviceKvCheckpoint.snapshot_bytes in gpu/device_kv.mojo) and threaded through kv_total_bytes and the load plan, so a cache route reprices every KV figure from one definition (Glimmer at context 131,072: 3,653,238,784 B at f32, 1,826,619,392 B at bf16 and identically at f16 - Stage 2) |
| W142 | PL-CACHE-BF16 | MJ-KV | mirrors | KvCacheBf16 and PrefixPoolBf16 (src/kv/cache_bf16.mojo) mirror KvCache and PrefixPool over BF16 bit-pattern storage: same layer pattern, ring, checkpoint, salted-identity, and refusal semantics; the prefix pools record their dtype and share the dtype door (kv.prefix.check_prefix_cache_dtype, path_combo_prefix_dtype_mismatch) |
| W143 | PL-CACHE-BF16 | MJ-ATTN | feeds (cast-on-read) | Every read on both BF16 stores widens to f32 (host reads return f32 rows through the same key/value/key_row/value_row seam the CPU attention twin consumes; the device gather_visible always materializes f32 in visible order), so the f32 attention kernels run unchanged over BF16 storage in Half A |
| W144 | PL-CACHE-BF16 | MJ-GPU | extends | DeviceKvCacheBf16 (src/gpu/device_kv_bf16.mojo) is DeviceKvCache's twin with BF16 device buffers: narrowing scatter kernels for host, device-resident, and batched appends (wave 7's plan shape, wave 10's no-sync residency rule), widening gather kernels, BF16 checkpoint snapshots over device_kv's shared plan functions, and its reservation priced by W141's definition |
| W145 | PL-PATHS | MJ-TELEM | emits | The dispatch.resolve span carries a path.combination event with the resolved route per path slot (path.preset, path.cache_dtype, path.cache_layout, path.matmul_operand, path.activation_dtype, path.rope_recipe, path.weight_format, path.device, path.sampler_route), read from the same EffectiveFlags W140 records |
| W146 | PL-ATTN-UPSTREAM | MJ-ATTN | LIVE | The upstream RDNA attention route (attn_upstream_bf16) serves at prefill.attention over the BF16 cache's stored rows (Pathways Stage 1 Half B, built 2026-12-02 on lane/paths-halfb): src/attention/upstream_bf16.mojo calls Modular's compiled flash_attention (CausalMask for global layers, SlidingWindowCausalMask[2048] for window layers) over gather_visible_bf16 operands, selected by MOJO_ENGINE_PREFILL_ATTN_UPSTREAM_BF16 over cache_bf16 only (the combination refuses by name on any other cache route); the table seeds no rows for the variant until its card filing measures it. The decode.attention site exists in dispatch but carries no rows and no wiring in this stage - decode keeps resolving to the standing route (the design's open question upstream_attn_decode_shape; the card stage prices the decode shape). attn_f32 stays the named fallback and MOJO_ENGINE_CACHE_DTYPE=f32 the full opt-out. Card execution is the owed stage named in bench/mojo-engine-paths-halfb-2026-12-02.md |
| W147 | MJ-GPU | PL-CACHE-BF16 | builds behind the route | The construction switch (Pathways Stage 1 card stage, 2026-12-02): src/gpu/kv_store.mojo declares the DeviceKvStore seam both device stores conform to, src/gpu/kv_checkpoint_route.mojo is the route-blind session checkpoint handle, the layer machinery (model/gpu_layer, gpu_layer_batch, spec/gpu_verify) is generic over the seam, and GpuGlimmerModel validates the resolved route before any device work and builds exactly the named store at its repriced reservation (the other route parks an empty placeholder); runners thread eff.cache_dtype, and the bf16_cache preset the card windows earned is seeded in PL-PATHS' table as data (not the default) |
| W148 | MJ-KERNELS | PL-IQ | extends | The decode arm grows a tabled entry (kernels/dequant.mojo's dequantize_tensor_tabled, landed 2026-12-02): the seven grid IQ types route to the kernels/iq decoders (decode_iq2/decode_iq3/decode_iq1 over the codebook tables in src/kernels/iq/tables/, ggml's ggml-common.h tables held as data files with a sha256 manifest) where dequantize_tensor refused them for lack of codebooks; the plain dispatcher now refuses grid types as dequant_iq_tables_required, naming the tabled entry |
| W149 | MJ-CONFIG | PL-IQ | configures | MOJO_ENGINE_DEQUANT_IQ_GRID (config/kernels.mojo, behavior class, default ON) gates the grid decode; the explicit 0 is the named opt-out and reads back the pre-decoder behavior exactly (the tabled dispatcher refuses with the byte-for-byte old dequant_unsupported_dtype message and model slots load bytes-only, refusing at compute as model_unsupported_dtype); MOJO_ENGINE_IQ_TABLES_DIR (memory class) names the tables directory the model loads once when a grid tensor is present |
| W150 | PL-IQ | PL-H4 | completes | PL-H4's refused-by-name set shrinks to Q8_K, IQ4_XS, and MXFP4: the grid IQ types it left sized-but-refused are decoded at load into the F32 arm like its other fifteen decoded types, proven against an independent Python transcription of ggml's reference dequantizers (worst abs diff 0.0 over 3,584 values, tests/test_iq_grid.mojo); the same landing corrects PL-H4's IQ3_XXS sizing error (50 to 98 bytes per block) in the loader |
| W151 | MJ-TUNER | MJ-CONFIG | reads | The tuner's inventory and referee read the settings registry as data (config.settings.knob_specs and settings_sections), derive the boolean switch set from the config modules' own parse_flag call sites, and resolve every combination through EngineConfig.load_from over the EnvView file layer, exactly as the runners load; a contaminated process environment refuses by name (tuner_env_not_clean) because the seam reads the environment over the file layer |
| W152 | MJ-TUNER | PL-H3 | reads | The referee resolves combinations through the seeded dispatch table (dispatched_flags) and asks site-forced variants by name at every key of their site (DispatchTable.variant_decision over an operator table the harness serializes from the seeded table); measured losers refuse as dispatch_loser and unrowed variants as dispatch_miss into the sweep ledger, never skipped silently |
| W153 | MJ-TUNER | MJ-DIAG | emits | Every harness verdict rides the diag seam under phase "tuner" (tuner_enumerate, tuner_resolve, tuner_refused, tuner_duplicate, tuner_ledger, tuner_report, tuner_prepare), the same record the engine's own verdicts travel |
| W154 | MJ-TUNER | SUP-DOCS | writes | The report stage regenerates bench/RUNS.md from the bench filings and the sweep ledgers and refreshes the generated sections of bench/CURRENT.md between its tuner markers (hand-written notes outside the markers preserved byte for byte); the harness measures and ranks only: it never promotes a combination, never changes a default, and never grants a gate exception (flagged combinations are flagged for David's call) |
| W155 | PL-CACHE-F16 | MJ-KV | mirrors | KvCacheF16 and PrefixPoolF16 (src/kv/cache_f16.mojo) mirror KvCache and PrefixPool over FP16 bit-pattern storage: same layer pattern, ring, checkpoint, salted-identity, and refusal semantics; the codec is the stage's own work (round-to-nearest-even in range, SATURATING at 65504 - no infinity is ever stored - quiet NaN with sign kept), proved bit for bit against an independent exact-arithmetic reference (tests/gen_f16_vectors.py, 7,364 vectors, worst diff 0.0); the prefix pools record their dtype and share the dtype door (kv.prefix.check_prefix_cache_dtype, path_combo_prefix_dtype_mismatch) |
| W156 | PL-CACHE-F16 | MJ-ATTN | feeds (cast-on-read) | Every read on both FP16 stores widens to f32 (host reads return f32 rows through the same key/value/key_row/value_row seam the CPU attention twin consumes; the device gather_visible always materializes f32 in visible order), so the f32 attention kernels run unchanged over FP16 storage; an FP16 cache unlocks NO upstream attention (the upstream gate takes BF16 or FP8 - see W160) |
| W157 | PL-CACHE-F16 | MJ-GPU | extends | DeviceKvCacheF16 (src/gpu/device_kv_f16.mojo) is DeviceKvCache's twin with FP16 device buffers: scatter kernels that clamp to the FP16 finite range (f16_saturate, the host codec's saturation rule) before the hardware cast for host, device-resident, and batched appends (wave 7's plan shape, wave 10's no-sync residency rule), widening gather kernels, FP16 checkpoint snapshots over device_kv's shared plan functions, its own grow-only widening pair (the BF16 store's card-stage fix, inherited from birth), and its reservation priced by W141's definition at the same 1,826,619,392 B line as BF16 |
| W158 | MJ-GPU | PL-CACHE-F16 | builds behind the route | The construction switch extended by Pathways Stage 2 (2026-12-02): cache_store_route_refusal passes f16 as a built route, GpuGlimmerModel builds DeviceKvCacheF16 when the resolved route names it (the other stores park empty placeholders), the session checkpoint handle (src/gpu/kv_checkpoint_route.mojo) carries the FP16 slot beside the f32 and BF16 slots, and every layer-step branch in the model gains the f16 arm; the card stage that runs the store on the device is owed (named in the stage filing) |
| W159 | PL-PATHS | PL-H3 | constrains | The matmul operand slot formalized (Pathways Stage 2, design Part 2.2): an EXPLICITLY set MOJO_ENGINE_MATMUL_OPERAND binds the prefill.gemm selection inside dispatched_flags on both branches, in the fuse_gate_up_set pattern - f32 vetoes the dequant_f16 family and the WMMA family (both stage 16-bit operands) back to the reference F32 GEMM resolution, f16 stands the base dequant_f16 flag on, and an unset knob constrains nothing, so the default combination does not move; every application emits its paths.operand diag line; operand bf16 still refuses path_route_unbuilt (route dequant_bf16, the kernel pair priced as the owed follow-on in the stage filing) |
| W160 | PL-PATHS | PL-ATTN-UPSTREAM | constrains (combination law) | check_upstream_attn_combination (src/config/paths.mojo, landed Stage 2 ahead of the Half B selector; the Half B landing wired the call): attn_upstream_bf16 over any cache route but cache_bf16 / cache_fp8 refuses path_combo_upstream_attn_needs_bf16_or_fp8_cache by name - in particular cache_f16 can never pair with upstream attention; resolve_attn_route delegates to the check from dispatched_flags on both branches, and the refusal text is upstream_attn_combo_error, the one definition the route's construction and pre-append gates also raise; unit-proved in test_config_paths and test_attention_upstream |
| W161 | MJ-KERNELS | PL-IQ | extends | The IQ4_XS follow-on (2026-12-02): type 23 routes through dequantize_tensor_tabled via the new is_tabled_iq predicate (the seven grid types plus IQ4_XS) to kernels/iq/decode_iq4.mojo, over the kvalues_iq4nl codebook extracted as the ninth table (16 bytes, sha256 in the manifest; tables total 33,944); MOJO_ENGINE_DEQUANT_IQ_GRID's coverage is now every tabled type, its opt-out reading back IQ4_XS's exact pre-decoder refusal, and PL-H4's refused-by-name set shrinks to Q8_K and MXFP4; proven worst abs diff 0.0 over IQ4_XS's 512 reference values (tests/test_iq_grid.mojo). Renumbered W155 to W161 at the landing rebase (W155 to W160 are the Pathways Stage 2 wires on the merged tree) |

## Totals

161 wires: 144 live wires between LIVE nodes, 13 planned wires,
4 absent wires. (Recounted from the rows at the IQ4_XS follow-on
landing, 2026-12-02, under the standing convention that a
wire with a PLANNED endpoint or a PLANNED-marked relation counts
as planned: the landing added wire W161 (MJ-KERNELS to PL-IQ,
both LIVE, extends) to the Pathways Stage 1 Half B landing's
count of 160 wires, 143 of them live - the Half B flip had taken
W146 LIVE in place and W160's PL-ATTN-UPSTREAM endpoint LIVE
with it, so both count live; at the Pathways Stage 2 landing
before it, W160's PLANNED endpoint had kept it planned.)
