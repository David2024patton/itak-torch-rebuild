# Adoption Lane 3: RDNA Attention (upstream MAX kernels) — Bench Note

Date: 2026-12-01. Lane: `lane/adopt-attention`, base `0e1f40e` (engine branch
`mojo-max-engine`, host suite 528/528 at base). Toolchain: MAX 26.7.0 /
Mojo 1.2.0, pinned. Upstream source commit:
`0308bd254f4598eadadd99201e450360b870f0bd` (github.com/modular/modular).
Ingest source: `research_notes/max-mojo-repo-ingest-2026-12-01/REPORT.md`
row 10. License: upstream files carry Apache 2.0 with LLVM exceptions;
this note names files and symbols only and copies no upstream source text.

## Verdict

**BLOCKED — but not on the window question.** The sliding window IS
supported upstream (Phase A answer: yes, as a parameter). Adoption is
blocked on the engine side by a dtype wall: the upstream RDNA family
accepts BF16/FP8 only, and this engine's attention interface, KV storage,
and CPU proof twins are Float32 end to end. Every wiring shape available
to this lane puts a dtype conversion of the full visible KV span in the
hot path, per layer, per token. Details and pricing below.

No engine code was changed. No card window was used: nothing was adopted,
so there is no model build to golden-gate. The host suite was not rerun
(no code change; base stands at 528/528).

## Phase A: the window question, settled from evidence

**Answer: the family accepts a sliding-window mask as a parameter. The
window is a compile-time parameter of the mask type, not compiled into
the RDNA kernel, and not absent.**

Evidence, by file and symbol (upstream paths at the pinned commit):

- `max/kernels/src/nn/attention/mha_mask.mojo`: struct
  `SlidingWindowCausalMask[window_size: Int]` implements the `MHAMask`
  trait. Its `mask()` keeps keys in `[q - window_size + 1, q]` (causal
  plus window), which is exactly Glimmer's window semantics (the engine's
  own CPU twin states `kp <= p and kp > p - window`). Its `status()`
  returns `TileMaskStatus.FULL_MASK` for tiles entirely left of the
  window, so out-of-window tiles are skipped, not just masked. Its
  comptime flags include `check_mask_during_decoding = True` (the window
  is enforced in decode, not only prefill) and
  `supports_decode_token_fold = True`. `MaskName.SLIDING_WINDOW_CAUSAL`
  also exists in the same file.
- `max/kernels/src/nn/attention/gpu/amd_rdna/attention.mojo`: struct
  `AttentionRDNA` is generic over `mask_t: MHAMask`. Its mask path
  (`_mask_apply_rdna`, `AttentionRDNA.mask_status`,
  `mask_skip_and_advance`, `mask_apply`) calls the mask's `status()` and
  `mask()` generically; nothing in the RDNA family hard-codes a mask
  kind. Both kernel bodies consume it: `mha_prefill` in
  `gpu/amd_rdna/mha_prefill.mojo` and `mha_decode` in
  `gpu/amd_rdna/mha_decode.mojo` (split-K decode with partition outputs
  reduced by the dispatcher's split-K reduce).
- `max/kernels/src/nn/attention/gpu/mha.mojo` (the dispatcher): the AMD
  prefill branch constructs `AttentionRDNA[config, group, sink]` with
  whatever `mask_t` the caller supplied, next to the comment that the
  prefill kernel supports all masks; the AMD decode branch does the same
  with `token_gen=True`. The mask is a pass-through parameter end to end.

### Shape inventory vs Glimmer

| Assumption | Upstream RDNA family | Glimmer / this engine | Fit |
|---|---|---|---|
| Head dim | BF16 depths {64, 128, 256, 512} on AMD (dispatcher comment in `gpu/mha.mojo`); RDNA excludes 72/80 | 128 | Yes |
| GQA | `group` is a kernel parameter (`AttentionRDNA`, `MHAAttentionConfigRDNA` in `gpu/amd_rdna/config.mojo`) | 32 Q / 2 KV heads, group 16 | Yes |
| MMA | Wave32, fixed WMMA 16x16x16 (`RDNA_MMA_M/N/K` in `gpu/amd_rdna/config.mojo`) | gfx1100 (RX 7900 XTX) is exactly this class | Yes |
| Q/K/V dtype | BF16 or FP8 only on AMD: `flash_attention_hw_supported` in `gpu/mha.mojo`; `MHAConfig[dtype]` documents one shared type for Q, K, V, output; accumulation is F32 | Engine attention is Float32 everywhere (see below) | **No** |
| KV layout | Operand types implementing `MHAOperand` (`nn/attention/mha_operand.mojo`: `TileTensorMHAOperand`, `KVCacheMHAOperand`, `RaggedMHAOperand`); per-batch rows laid out `[pos][kv_head][depth]` (KV tile stride `kv_num_heads * depth` in `AttentionRDNA`) | Engine flat store is `[stored][num_kv_heads][head_dim]` per layer | Shape yes, type no (F32 vs BF16) |
| RoPE | Caller's job upstream too (kernels take prepared Q/K) | Engine kernels take pre-rotated Q/K | Yes |
| Decode shape | RDNA decode asserts query length 1 (dispatcher, `gpu/mha.mojo`) | Engine decode is per-position | Yes |
| Prefill shape | True batched prefill kernel over the whole prompt | Engine prefill IS the per-position step loop (Wave C contract) | Shape differs; adopting upstream prefill changes the prefill contract, not just the kernel |

### Importable entry points (compiled package, verified by probe)

The installed `lib/mojo/nn.mojoc` (MAX 26.7.0) exposes the family to
plain user code. Probes run 2026-12-01 against the translator-floor
lane's pixi env (same pinned versions), probe sources kept in
`/tmp/probe/` during the lane:

1. CPU-side probe (run first, per the CPU-then-GPU pattern): a host
   program importing `SlidingWindowCausalMask` from
   `nn.attention.mha_mask` ran clean and reported the mask's name as
   `SlidingWindowCausalMask[2048]`, `sliding_window_size() == 2048`,
   and `check_mask_during_decoding == True`.
2. Import probe: `AttentionRDNA` (`nn.attention.gpu.amd_rdna.attention`),
   `flash_attention` (`nn.attention.gpu.mha`), and `TileTensorMHAOperand`
   (`nn.attention.mha_operand`) all import from the compiled package.
3. GPU-target compile probe (run second): a program calling
   `flash_attention` with dense BF16 TileTensors at Glimmer geometry
   (batch 1, 32 Q heads, 2 KV heads, depth 128) instantiated with both
   `SlidingWindowCausalMask[2048]` and `CausalMask` compiled clean for
   `--target-accelerator gfx1100` (binary produced, no diagnostics).
   Compile-only: this host has no GPU, and no card window was taken
   because nothing is being adopted.

So the upstream family is real, window-capable, Glimmer-shaped, and
compilable for his exact card. The block is entirely on this engine's
side of the seam.

## The blocking wall: Float32 engine vs BF16-only kernel

- The engine's attention seam (`mojo-engine/src/attention/attention.mojo`)
  is Float32 at every entry: `attention_kernel`, the tiled and direct
  kernels, and all CPU twins take `Pointer[Float32]` / `List[Float32]`.
- The GPU KV store (`mojo-engine/src/gpu/device_kv.mojo`) is Float32
  buffers throughout. A tree-wide search finds zero `BFloat16` anywhere
  under `mojo-engine/src/`.
- Upstream's own gate, `flash_attention_hw_supported` in
  `nn/attention/gpu/mha.mojo`, returns true on AMD only for bfloat16 or
  float8 query/key/value types. There is no F32 path in the RDNA family
  (its WMMA fragments are built on the 16x16x16 half-precision shapes).

## Pricing the three wiring shapes (why none was built)

### (i) Full adoption behind the existing interface

Requires, on every attention call: convert Q (32x128) F32 to BF16,
convert the full visible K and V span F32 to BF16, run the kernel,
convert the output BF16 to F32. Decode pays this per layer per token:
a window layer converts 2048 x 2 heads x 128 x 2 (K and V) = 1,048,576
elements per token; a global layer converts its whole context, which
grows without bound as generation proceeds. Across 52 layers the
conversion traffic alone (read F32, write BF16, kernel reads BF16)
exceeds the byte traffic of the engine's current single F32 pass before
any WMMA benefit is counted. It also changes the math: BF16-rounded
K/V scores are not the F32 math the golden gate compares token for
token, and not the math the F32 CPU twins prove. This is a hot-path
conversion, not a seam adapter. Not built.

### (ii) Split: 13 global layers upstream, 39 window layers his

The window being supported makes the split unnecessary on mask grounds,
and the split does not dodge the wall: the 13 global layers are the
worst place to pay per-token conversion, because their KV span is the
full context. Same conversion cost class as (i) on those layers, plus
two attention implementations to maintain and test, plus glue at every
layer boundary (his layers are F32 in and out). The lane rule for a
split was "clean at the existing interface with no KV layout conversion
in the hot path"; the conversion here is dtype rather than layout, but
it sits in the same hot path at the same cost. Not clean. Not built.

### (iii) The clean route, for the record: BF16 KV storage

The only conversion-free adoption is to store the KV cache in BF16 and
feed the upstream kernels operands over the engine's own buffers
(the operand layout already matches: `[pos][kv_head][depth]`). That is
an engine-wide numerics re-platform, not an adoption lane: it touches
`kv/cache.mojo`, `gpu/device_kv.mojo`, the prefix cache, `model/
gpu_layer.mojo`, every CPU twin in the attention module, and the golden
fixtures, and it re-opens the question of whether BF16 KV keeps the
golden gate token-identical. It is David's call as a product decision,
priced here at roughly "one integration wave plus a full re-proof of
the attention surface", with a real chance the golden gate forces F32
accumulation checks layer by layer. If he ever takes it, this family's
window support (Phase A) means all 52 layers can go upstream at once,
no split needed.

## What would unblock this lane

- A decision to re-platform KV storage to BF16 (route iii), or
- An upstream F32 RDNA attention path (none exists at the pinned
  commit), or
- Evidence that BF16 attention numerics keep the full-model golden gate
  token-identical on Glimmer, gathered as its own proof lane before any
  wiring.

## Files

- This note is the only deliverable. No engine code, tests, or
  relational map changes (no code changed, so no map refresh owed).
- Probes (investigation only, not committed): `/tmp/probe/
  probe_imports.mojo`, `probe_imports2.mojo`, `probe_rdna_compile.mojo`
  (run against the translator-floor pixi env, MAX 26.7.0 / Mojo 1.2.0).
