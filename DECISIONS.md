<!--
INSTRUCTIONS FOR THIS FILE (user and AI: read before editing. Keep this header.)

WHAT THIS FILE IS: the settled-decision log for this project. IDEA.md is
the raw capture of what David said; this file is only the calls that are
FINAL, so no one re-asks a settled question or quietly reverses a call.

EXACT STRUCTURE: one entry per decision, newest first:
## <YYYY-MM-DD>: <decision in one line>
- **Decided:** <what was picked>
- **Why:** <the reason, in plain words>
- **Supersedes:** <the earlier call it replaces, or "none">
- **By:** David | <who, with David's approval noted>

RULES:
- A decision enters here the day it is made, in the same pass as any
  PLAN or TODO change it causes.
- Reversing a decision means a NEW entry that names what it supersedes;
  never edit an old entry into a different decision.
- No secrets, passwords, or tokens in this file, ever.
-->
# DECISIONS: iTaK Torch Rebuild
## 2026-12-01: The GQA-grouped variant of the batched prefill attention joins the seeded dispatch table (Beat-It Wave 5)
- **Decided:** The seeded dispatch table carries attn_gqa rows at both prefill shape classes (512 and 1,022 tokens, batch class b12p, tensor type "any": the grouped kernel consumes the same Q rows and cache layout whatever the projection types are). With tuned dispatch on (the default), prefill resolution asks for the variant by name at (prefill.attention, shape, arch, b12p) and a hit sets prefill_attn_gqa, so the batched prefill attention runs the GQA-grouped tiled kernel (model/gpu_layer_batch.mojo: one block per (batch element, KV head, split) stages each K/V tile once into shared memory and runs every Q head of the group against it, where the Wave E kernel's block per (element, Q head, split) re-reads the span once per head, 16 times over for Glimmer's group). One named opt-out: MOJO_ENGINE_PREFILL_ATTN_GQA=0 restores the Wave E per-head kernel exactly. The config default stays off; the table is what turns it on. Coverage beyond the compiled family (group over 16, head_dim over the kernel cap, Q heads not dividing into KV heads) refuses by name (gpu_layer_attention_gqa_unsupported).
- **Why:** David's beat-it order (2026-11-30). The wave-5 diagnosis (bench/mojo-engine-beat-it-prefill5-2026-12-01.md) re-priced the whole prefill layer at the wave-4 default and convicted attention, not the GEMM: 9.14 ms of the 33.44 ms layer at 512 tokens (27 percent) and 39.23 of 85.78 ms at 1,022 (46 percent), because the per-head kernel re-reads each element's causal K/V span once per Q head (about 4.3 GB of K/V traffic per layer at 512 for a 16x GQA redundancy). The grouped kernel removes the redundancy without touching the arithmetic: the per-head float path is preserved operation for operation, so the partials are bit-identical (grouped CPU mirror exactly equal to the per-head partials on host; device launches bit-identical on card across three fixtures including Glimmer's geometry), the merge kernel is untouched, and the whole-prefill hidden fingerprint is identical across arms at both shapes on card. Same-window A/B on the RX 7900 XTX: prefill 337.06 tok/s at 512 tokens against the wave-4 default arm's 297.50 (1.13x), and 303.44 against 228.43 at 1,022 (1.33x), golden gate passing on every timed tree, decode unchanged (36.68 vs 37.27 tok/s spot checks, identical golden verdicts). This is the promotion the off-by-default law (2026-10-27, below) provides for.
- **Supersedes:** nothing. The Wave E per-head kernel stays in the tree as the variant's named fallback (the opt-out above); the dequant rows and their fallbacks are untouched.
- **By:** David's standing approval for the finish-the-engine work (2026-11-30) and the beat-it order above; the wave's card proof is the evidence.

## 2026-12-01: The double-buffered big-tile variant of the dequantize-once F16 prefill route joins the seeded dispatch table (Beat-It Wave 4)
- **Decided:** The seeded dispatch table carries dequant_f16_dbuf rows at both prefill shape classes (512 and 1,022 tokens, batch class b12p, all three K-quant types). With tuned dispatch on (the default), prefill resolution asks for the variant by name ahead of dequant_f16_fast and dequant_f16_big and a hit sets prefill_dequant_f16_dbuf AND prefill_dequant_f16_big AND prefill_dequant_f16, so the batched prefill projections run the wave-3 fast dequant pass into the double-buffered big-tile F16 WMMA kernel (kernels/gemm_f16_wmma.mojo: two LDS buffer sets in a ping-pong; the next K step's global loads are issued into registers before the current step's WMMA block and stored into the alternate set after it, one barrier per K step instead of the big kernel's two). Three named opt-outs: MOJO_ENGINE_PREFILL_DEQUANT_F16_DBUF=0 falls back to the wave-3 resolution (the fast pass feeding the wave-2 big kernel); MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 blocks the variant too (it never engages without its kernel); MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks it as well and restores the pre-Beat-It resolution. The config defaults of all four flags stay off; the table is what turns them on.
- **Why:** David's beat-it order (2026-11-30). The wave-4 diagnosis (bench/mojo-engine-beat-it-prefill4-2026-12-01.md) priced the wave-2 big kernel at 6.58 ms at the FFN gate shape against a 1.67 ms staging-stub ceiling in the same window, so about three quarters of its time was still the staging rounds the wave-2 tile growth could not remove. The double-buffered schedule hides about half of what remains: 4.17 ms at the gate shape (43.5 TFLOP/s, 1.58x the big kernel) and 0.72 ms at the Q shape (1.87x), with a bit-identical checksum against the big kernel. The schedule changes no arithmetic: the whole-prefill hidden fingerprint is identical to the wave-3 default arm at both shapes on card, Gate M holds the device kernel to its CPU mirror at the big arm's bars, and Gate D holds both dequant passes bit-exact. Same-window A/B on the RX 7900 XTX: prefill 293.41 tok/s at 512 tokens against the wave-3 default arm's 237.26 (1.24x), and 226.81 against 198.29 at 1,022 (1.14x), golden gate passing, batch-vs-step route proof PASS, decode unchanged (36.77 vs 36.75 tok/s on the spot checks, identical tokens). This is the promotion the off-by-default law (2026-10-27, below) provides for.
- **Supersedes:** nothing. The wave-3 fast rows, the wave-2 big rows, and the wave-1 dequant rows stay in the table as the variant's fallbacks; the wide and F2 rows stay below them.
- **By:** David's standing approval for the finish-the-engine work (2026-11-30) and the beat-it order above; the wave's card proof is the evidence.

## 2026-12-01: The vectorized fast pass of the dequantize-once F16 prefill route joins the seeded dispatch table (Beat-It Wave 3)
- **Decided:** The seeded dispatch table carries dequant_f16_fast rows at both prefill shape classes (512 and 1,022 tokens, batch class b12p, all three K-quant types). With tuned dispatch on (the default), prefill resolution asks for the variant by name ahead of dequant_f16_big and a hit sets prefill_dequant_f16_fast AND prefill_dequant_f16, so the batched prefill projections fill the route's F16 scratch with the vectorized fast dequant kernels (kernels/dequant_f16.mojo: 32 threads per super-block, 8 elements per thread inside one scale group, vec4 loads and stores) and the big-tile kernel consumes the buffer as before. Two named opt-outs: MOJO_ENGINE_PREFILL_DEQUANT_F16_FAST=0 falls back to the wave-2 resolution (the wave-1 per-element pass feeding the big kernel); MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the variant too and restores the pre-Beat-It resolution, exactly as before wave 1. The config defaults of all three flags stay off; the table is what turns them on.
- **Why:** David's beat-it order (2026-11-30). The wave-3 diagnosis (bench/mojo-engine-beat-it-prefill3-2026-12-01.md) priced the wave-1 pass at 143-197 GB/s against an 820 GB/s streaming copy and convicted its access pattern (one element per thread per load/store caps the pass at ~271 GB/s even with trivial math; header hoisting alone buys only 1.13x), while the fused alternative (dequant inside the big kernel's B staging) measured slower than the standalone pass it would replace (8.99 ms vs 7.12 ms at the gate shape) and does not ship. The vectorized pass measures 307-525 GB/s with bit-identical output (full-slot FNV hash match per type in the microbench; Gate D fast arms bit-exact on card; the whole-prefill hidden fingerprint identical to the wave-2 default arm at both shapes). Same-window A/B on the RX 7900 XTX: prefill 235.08 tok/s at 512 tokens against the wave-2 default arm's 208.81 (1.13x), and 198.79 against 187.08 at 1,022 (1.06x), golden gate passing, decode unchanged within the harness's noise. This is the promotion the off-by-default law (2026-10-27, below) provides for.
- **Supersedes:** nothing. The wave-2 big rows and the wave-1 dequant rows stay in the table as the variant's fallbacks; the wide and F2 rows stay below them.
- **By:** David's standing approval for the finish-the-engine work (2026-11-30) and the beat-it order above; the wave's card proof is the evidence.

## 2026-12-01: The big-tile variant of the dequantize-once F16 prefill route joins the seeded dispatch table (Beat-It Wave 2)
- **Decided:** The seeded dispatch table carries dequant_f16_big rows at both prefill shape classes (512 and 1,022 tokens, batch class b12p, all three K-quant types). With tuned dispatch on (the default), prefill resolution asks for the variant by name ahead of dequant_f16 and a hit sets prefill_dequant_f16_big AND prefill_dequant_f16, so the batched prefill projections run the dequantize-once pass into the 128x64-tile vec4-staged F16 WMMA kernel (kernels/gemm_f16_wmma.mojo). Two named opt-outs: MOJO_ENGINE_PREFILL_DEQUANT_F16_BIG=0 falls back to the wave-1 dequant resolution (the wide F16 kernel over the same buffer); MOJO_ENGINE_PREFILL_DEQUANT_F16=0 blocks the variant too and restores the pre-Beat-It resolution, exactly as before wave 1. The config defaults of both flags stay off; the table is what turns them on.
- **Why:** David's beat-it order (2026-11-30). The wave-2 diagnosis (bench/mojo-engine-beat-it-prefill2-2026-12-01.md) convicted the wave-1 kernel's staging path, not its tensor math: with staging hoisted out of the K loop the WMMA work runs at about 118 TFLOP/s, while the full kernel reads 8.8 TFLOP/s at the FFN gate shape, so about 92 percent of its time is global-to-LDS staging rounds. The big kernel stages each operand element once per 128-row batch tile (half the re-reads), feeds each staged element to 8 WMMA per K step per wavefront, and loads global memory 4 elements at a time: 30.8 TFLOP/s at the gate shape in the microbench (3.50x the production kernel), proven bit-faithful on card (device dequant buffer bit-exact; big GEMM rel about 1e-8 against its mirror; batch-vs-step route proof PASS). Same-window A/B on the RX 7900 XTX: prefill 209.58 tok/s at 512 tokens against the wave-1 dequant arm's 135.24 (1.55x), and 188.01 against 116.72 at 1,022 (1.61x), golden gate passing. This is the promotion the off-by-default law (2026-10-27, below) provides for.
- **Supersedes:** nothing. The wave-1 dequant rows stay in the table as the variant's fallback; the wide and F2 rows stay below them.
- **By:** David's standing approval for the finish-the-engine work (2026-11-30) and the beat-it order above; the wave's card proof is the evidence.

## 2026-12-01: The dequantize-once F16 prefill route joins the seeded dispatch table (Beat-It Wave 1)
- **Decided:** The seeded dispatch table carries dequant_f16 rows at both prefill shape classes (512 and 1,022 tokens, batch class b12p, all three K-quant types). With tuned dispatch on (the default since 2026-11-30), prefill resolution asks for the variant by name ahead of the wide/F2 story and a hit sets prefill_dequant_f16, so the batched prefill projections run the dequantize-once F16 WMMA path (kernels/dequant_f16.mojo + kernels/gemm_f16_wmma.mojo) with no operator action. MOJO_ENGINE_PREFILL_DEQUANT_F16=0 is the named opt-out: the variant is never asked and prefill resolves to the wide rows exactly as before (or the F2 fallback under a wide opt-out). The config default of the flag itself stays off; the table is what turns it on, the same shape as the wide promotion.
- **Why:** David's order (2026-11-30): run the fair head-to-head against llama.cpp and "tweak it until we beat it." The diagnosis (bench/mojo-engine-beat-it-prefill-2026-12-01.md) convicted the F2/W1 kernels' in-kernel per-batch-tile dequant: prefill GEMMs at about 5.2 TFLOP/s effective, FFN projections 62 percent of layer time. The fix dequantizes each slot once per GEMM into an F16 buffer the wide-tile WMMA kernel stages plain loads from; the operands are bit-identical to the wide path's, proven on card (device dequant buffer bit-exact against the CPU mirrors; GEMM rel about 5e-8 against its mirror). Same-window A/B on the RX 7900 XTX: prefill 134.91 tok/s at 512 tokens against the wide arm's 65.28 (2.07x), and 116.76 against 61.73 at 1,022 (1.89x), golden gate passing in both windows. This is the promotion the off-by-default law (2026-10-27, below) provides for.
- **Supersedes:** nothing. The wide and F2 rows stay in the table as the recorded fallback chain.
- **By:** David's standing approval for the finish-the-engine work (2026-11-30) and the beat-it order above; the wave's card proof is the evidence.

## 2026-11-30: Tuned dispatch is on by default in the Mojo engine
- **Decided:** MOJO_ENGINE_TUNED_DISPATCH defaults to ON, so the seeded dispatch table (the card-proven kernel-variant winners: GEMV VDR, Gate/Up fusion, the fused QKV mixed-V pair, WMMA prefill, and the wide-tile WMMA prefill rows added the same day) resolves at model construction with no operator action. MOJO_ENGINE_TUNED_DISPATCH=0 restores the previous behavior exactly.
- **Why:** David's words: "Turn on the proven speed set through the dispatch table" (2026-11-30). The proof is filed: every seeded row was measured on the RX 7900 XTX, and card window 5(e) (bench/mojo-engine-card-windows-2026-11-30.md) showed dispatch resolution equal to the manual flags within 0.24 percent noise with zero misses and zero losers. This is the promotion the off-by-default law (2026-10-27, below) provides for: an experiment earning its default with hardware proof recorded in this repo.
- **Supersedes:** the off-by-default state of this one flag from Wave H3 (2026-11-29). The off-by-default law itself stands for every other experiment flag.
- **By:** David

## 2026-10-27: Models live on a dedicated NVMe drive in the server
- **Decided:** Model weights get their own NVMe drive in the server (the Kingston NV3 1 TB David bought for this purpose), mounted as the models volume. Downloads, re-downloads, and the streaming experiments all target that drive.
- **Why:** Serving loads a model once and runs it from VRAM, but the MoE streaming work reads experts constantly, and NVMe reads run roughly ten times SATA speed. The array is bulk storage and the wrong tier for hot model data. David's words: models on the NVMe is exactly why he got it.
- **Supersedes:** the array placement in the "Model weights live on the large array" decision below. The never-on-the-root-disk rule in that decision stands unchanged.
- **By:** David

## 2026-10-27: This project lives in a public repo with the full standard file set
- **Decided:** The rebuild's plan, evidence, and record are published in this repo (David2024patton/itak-torch-rebuild), public, with TODO, IDEA, PLAN, ENDGOAL, and the jump-back-in files maintained per the repo standard.
- **Why:** The benchmark record and the design work existed only in a local folder. The original engine died of exactly that failure mode: valuable work in one unpublished place. David's words: "Yes make it public. Use the GitHub skill to make the to-do etc files."
- **Supersedes:** none
- **By:** David

## 2026-10-27: The rebuild splits Go and Rust by feature, two processes, one seam
- **Decided:** Rust owns the token loop (kernels, KV caches, SSM scan, MoE streaming, speculative decoding, training compute, GPU backends). Go owns the platform (API surface, scheduling, caches, cluster, tenancy, model operations, observability, Core). Engine and platform are separate processes: control over a local socket, tokens and tensors through shared memory. Mojo remains the research lab; proven ideas graduate into the Rust crates.
- **Why:** David's standing rule is each language for the features it is best at. Go's platform code in the original is architecturally sound and gets reattached, not rewritten. The GC dividing line is the language dividing line: platform code does not care about GC pauses, the token loop does. Two processes also fix the original's FFI failure shape: the engine can restart or be replaced without the API going down.
- **Supersedes:** the original single-binary Go design with llama.cpp FFI coupling
- **By:** David (the split was proposed by Lulu on 2026-10-27 and adopted through his follow-up questions and the repo order)

## 2026-10-27: Experimental modes ship behind config flags, off by default
- **Decided:** Mamba-3 mode, cache-aware MoE routing, linear-attention swaps, and anything else unproven ship behind config flags with the default off, and earn a default only with hardware proof recorded in this repo.
- **Why:** The original Mojo engine carried a fully implemented early-exit drafting system that was dead by one boolean, and a Mamba-3 mode that never ran as shipped. Experiments that are invisible or always-on both waste the work.
- **Supersedes:** none
- **By:** David (standing build law, applied to this project 2026-10-27)

## 2026-10-27: Model weights live on the large array, never the root disk
- **Decided:** All model weights on the home server live under /mnt/alphaflux-data. Nothing model-sized goes on the root NVMe.
- **Why:** On 2026-10-27 the root disk filled, Dokploy went down, and the Glimmer test weights were deleted on David's order to recover. The storage plan (NVMe for OS, the array for bulk) only works if the weights follow it.
- **Supersedes:** the original /home/server/models placement
- **By:** David

## 2026-10-26: Vulkan is the production GPU backend on the RX 7900 XTX; ROCm is parked
- **Decided:** llama.cpp serving and all benchmark claims run on the Vulkan build. ROCm/HIP remediation (clean reinstall, likely a reset window) is David's call and is not scheduled.
- **Why:** Proven on the machine: HIP bench and CLI both wedge after model load with the GPU idle, and a 20-line HIP program fails to link against the mixed ROCm install, while Vulkan runs flawlessly on the same driver. The GPU is healthy; the ROCm userland is not.
- **Supersedes:** none
- **By:** David

## 2026-10-26: Muse Glimmer 30B serving pick is the Meta Q4_K_M build on Vulkan
- **Decided:** llama-server Vulkan, Meta Q4_K_M, context 131072, 4 slots, --jinja, f16 KV, DFlash off for shared use and on (n-max 4) solo, with reasoning_strength low injected by default at the proxy layer.
- **Why:** Measured: Q4_K_M decodes at 44.07 tok/s solo and 37.14 tok/s per user at two users; Q3 is faster but weaker, Q5 slower for marginal quality, Q6 leaves no KV room. Default reasoning strength burns the whole token budget and returns empty content; low fixes it and the answers verify correct.
- **Supersedes:** none
- **By:** Lulu, from the benchmark evidence, reported to David 2026-10-26

## 2026-10-30: The recorded Glimmer speed anchors (44.31 plain, 88.6 DFlash) are harness-relative
- **Decided:** The 2026-10-28 anchors stay in the record with their harness named, and the Section 9 sweep harness (llama-server /completion, short raw prompts, fixed 256-token generations, temperature 0) is the comparison shape for depth/operating-point claims until T-9.7 re-runs it against our own stack. On that harness: plain 41.64 tok/s, DFlash depth 4 = 103.01, depth 6 = 107.39 (the operating point by SPEC 9.4's rule), depths 8+ collapse below or near plain. Full table: bench/gpu-proof-2026-10-30.md.
- **Why:** The sweep did not reproduce the anchors within a few percent (plain -6.0%, depth 4 +16.3%, ratio 2.47x vs the recorded 2.00x), which the RUNBOOK defines as a finding, not rounding. The recorded numbers came from different shapes (llama-bench tg128 after pp512; the model-suite run), so cross-harness comparisons silently move both the rates and the ratio.
- **Supersedes:** nothing; the 2026-10-26 serving pick and its measured basis stand, with the harness caveat attached
- **By:** Lulu, from the 2026-10-30 sweep evidence, during David's approved pause window

## 2026-10-27 (historical, recorded from the failure): Shared code is published and versioned, never a relative folder
- **Decided:** Any module another module depends on is a published, versioned artifact. Relative-path replaces in module files are forbidden in this project.
- **Why:** The original iTaKCore lived only as ../Core beside the Torch tree on one machine. It was never pushed, the folder is gone, and the engine cannot be built. The measured usage surface is small (six importing files); the loss was never about size, only about the module never existing anywhere durable.
- **Supersedes:** the original go.mod replace directive pattern
- **By:** David (build law, recorded here as this project's founding lesson)
