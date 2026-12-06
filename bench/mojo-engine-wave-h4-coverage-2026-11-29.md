# Mojo engine Wave H4: RDNA3 GGUF coverage completion
# (loader sizing for the full type table, decode-at-load for
# 15 more types, named refusals for the rest; VM landing,
# no card execution in this wave)

Date: 2026-11-29. Branch `lane/h4-coverage` (worktree off
`mojo-max-engine` at 88602db), engine version 1.07
(unchanged; the wave widens which GGUF tensor types the
engine can size, decode, and run, no contract change).
Landed one feature per commit. Baseline on the untouched
tree: 288 run / 288 passed. Final: 314 run / 314 passed;
no count dropped at any landing. No flag defaults changed
(this wave adds no flags). No server or GPU contact; the
only device-side claim is that decoded types execute
through the already-gated F32 paths.

## Why this wave exists

The every-engine teardown (research_notes/
every-inference-engine-teardown-2026-11-29) ranked owning
the RDNA3 GGUF niche as move 4, and the MAX nightly
teardown showed Modular's own GGUF reader computing with
exactly four quant types (Q4_0, Q4_K, Q5_K, Q6_K). This
engine executed five (F32, F16, Q4_K, Q5_K, Q6_K) but the
rest of the GGUF type table was a cliff: the loader sized
only the nine types of the paused Rust loader's set, and
everything else refused at byte access, including IQ2_S,
the majority type by bytes (54.61 percent) in David's own
Qwen3.8-27B UD3 file. An engine that cannot even parse the
owner's published model file does not own the niche. This
wave completes the table honestly: every named type is
executed, decoded by a named path, or refused by name with
the reason recorded.

## The audit (before this wave, from the engine's own source)

Ground truth was read from the tree at 88602db, not from
memory: src/gguf/loader.mojo (ggml_supported, the sizing
set), src/kernels/dequant.mojo (Q6_K/Q5_K/F16 element
helpers only), src/model/model.mojo (proj and embed_token
dispatch), src/model/gpu_layer.mojo and
gpu_layer_batch.mojo (gpu_layer_unsupported_dtype outside
{F32, F16, Q4_K, Q5_K, Q6_K}), src/kernels/verify_gemv.mojo
(the same five, spec_verify_dtype_unsupported),
src/ops/gpu_embedding.mojo (the same five,
gpu_embedding_unsupported_dtype), and the paused Rust
reference crates/gguf/src/dequant.rs (decodes F32, F16,
BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K).

Before: EXECUTED 5 (F32, F16, Q4_K, Q5_K, Q6_K). DECODED 0
in the Mojo engine (Q8_0, Q2_K, Q3_K, BF16 were sized by
the loader but refused at compute as
model_unsupported_dtype; the Rust reference decodes them,
the Mojo port never landed that half). REFUSED BY NAME at
the loader 23 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q8_K, IQ2_XXS,
IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, I8,
I16, I32, I64, F64, IQ1_M, TQ1_0, TQ2_0, MXFP4), plus
unassigned ids as gguf_unknown_dtype.

## The coverage table (all 32 named ggml types)

Status classes: EXECUTED = a native kernel computes on the
packed bytes. DECODED = a named whole-tensor dequantizer
(kernels/dequant.mojo dequantize_tensor) converts the
tensor to F32 values once at load (model._load_slot), and
the F32 GEMV / embedding row path executes it. REFUSED =
sized or not, the type stops at a named refusal naming the
type; nothing is silently mishandled anywhere in the table.

| Type | id | Block | Before | After | Path or refusal |
|---|---|---|---|---|---|
| F32 | 0 | 1 x 4 B | EXECUTED | EXECUTED | f32_gemv (CPU + GPU) |
| F16 | 1 | 1 x 2 B | EXECUTED | EXECUTED | f16_gemv (CPU + GPU) |
| Q4_0 | 2 | 32 x 18 B | refused (loader) | DECODED | dequant_q4_0_row |
| Q4_1 | 3 | 32 x 20 B | refused (loader) | DECODED | dequant_q4_1_row |
| Q5_0 | 6 | 32 x 22 B | refused (loader) | DECODED | dequant_q5_0_row |
| Q5_1 | 7 | 32 x 24 B | refused (loader) | DECODED | dequant_q5_1_row |
| Q8_0 | 8 | 32 x 34 B | sized, refused at compute | DECODED | dequant_q8_0_row |
| Q8_1 | 9 | 32 x 36 B | refused (loader) | DECODED | dequant_q8_1_row |
| Q2_K | 10 | 256 x 84 B | sized, refused at compute | DECODED | dequant_q2_k_row |
| Q3_K | 11 | 256 x 110 B | sized, refused at compute | DECODED | dequant_q3_k_row |
| Q4_K | 12 | 256 x 144 B | EXECUTED | EXECUTED | k1_gemv (CPU + GPU) |
| Q5_K | 13 | 256 x 176 B | EXECUTED | EXECUTED | q5k_gemv (CPU + GPU) |
| Q6_K | 14 | 256 x 210 B | EXECUTED | EXECUTED | q6k_gemv (CPU + GPU) |
| Q8_K | 15 | 256 x 292 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype (names Q8_K) |
| IQ2_XXS | 16 | 256 x 66 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| IQ2_XS | 17 | 256 x 74 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| IQ3_XXS | 18 | 256 x 50 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| IQ1_S | 19 | 256 x 50 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| IQ4_NL | 20 | 32 x 18 B | refused (loader) | DECODED | dequant_iq4_nl_row |
| IQ3_S | 21 | 256 x 110 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| IQ2_S | 22 | 256 x 82 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype (names IQ2_S) |
| IQ4_XS | 23 | 256 x 136 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype (names IQ4_XS) |
| I8 | 24 | 1 x 1 B | refused (loader) | DECODED | dequant_i8_row |
| I16 | 25 | 1 x 2 B | refused (loader) | DECODED | dequant_i16_row |
| I32 | 26 | 1 x 4 B | refused (loader) | DECODED | dequant_i32_row (narrows >= 2^24, stated in code) |
| I64 | 27 | 1 x 8 B | refused (loader) | DECODED | dequant_i64_row (narrows, stated in code) |
| F64 | 28 | 1 x 8 B | refused (loader) | DECODED | dequant_f64_row (narrows, stated in code) |
| IQ1_M | 29 | 256 x 56 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype / model_unsupported_dtype |
| BF16 | 30 | 1 x 2 B | sized, refused at compute | DECODED | dequant_bf16_row |
| TQ1_0 | 34 | not sized | refused (loader) | REFUSED at loader | gguf_unsupported_tensor_type (names TQ1_0) |
| TQ2_0 | 35 | not sized | refused (loader) | REFUSED at loader | gguf_unsupported_tensor_type (names TQ2_0) |
| MXFP4 | 39 | 32 x 17 B | refused (loader) | REFUSED at decode | dequant_unsupported_dtype (names MXFP4) |

After: EXECUTED 5, DECODED 15, REFUSED BY NAME 12 (10 at
the decode stage after successful sizing, 2 at the loader).
Every named type has a disposition; unassigned ids still
refuse as gguf_unknown_dtype.

### The IQ verdict

IQ splits in two. IQ4_NL is DECODED: its codebook is 16
scalar levels, a format fact small enough to state and pin
with a full-codebook test. The other seven IQ types
(IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M) are
grid types: each quant selects a vector from a codebook
grid of hundreds to thousands of 8-element entries. Those
grid tables are the substance of the format and are held
in NO project source (the Rust reference states outright
that it does not dequantize the IQ family). Reproducing
them from memory would risk silently wrong weights, which
is worse than a refusal, so the grid types are sized
(files parse, bytes serve, censuses can run) and refuse BY
NAME at decode and at compute. IQ4_XS is refused for a
different recorded reason: its per-group scale packing
(scales_h / scales_l bit fields) is likewise held in no
project source. The day the project takes the ggml grid
tables onto its own shelf as data (the RULES.md
check-the-shelf step), the grid decoders are a mechanical
follow-on: one row function per type behind the same
dequantize_tensor dispatcher, and David's Qwen UD3 file
becomes loadable end to end. Until then, a Qwen UD3 load
now gets one tensor further than before in a specific
sense: the file parses completely and the refusal names
the exact type (IQ2_S) and stage instead of dying at the
first byte access.

Q8_K and MXFP4 refusals carry the same class of reason:
sized on their (certain) block geometry, decode refused
because the field order / nibble pairing is held in no
project source. TQ1_0 / TQ2_0 are not even sized: their
ternary packing is a Prism-lineage format (the Bonsai
files on the server carry a private type id, not 34/35),
and sizing on a guessed geometry would corrupt the
loader's bounds validation for every other tensor in the
same file.

## What landed, per commit

### H4 C1. The decode arm: whole-tensor row dequantizers
kernels/dequant.mojo gains a whole-tensor section (it
previously held only Q6_K/Q5_K/F16 element helpers). The
Rust-parity set mirrors crates/gguf/src/dequant.rs term
for term: dequant_bf16_row, dequant_q8_0_row,
dequant_q2_k_row, dequant_q3_k_row (including the uint32
scale-unpack shuffle). The legacy and plain set:
dequant_q4_0_row, dequant_q4_1_row, dequant_q5_0_row,
dequant_q5_1_row (fifth bits from the shared qh word:
elements 0..15 take bits 0..15, elements 16..31 take bits
16..31), dequant_q8_1_row (the s field is a dot-product
shortcut and does not enter the values),
dequant_iq4_nl_row (full 16-level codebook), and the plain
conversions dequant_i8_row, dequant_i16_row,
dequant_i32_row, dequant_i64_row, dequant_f64_row (the
three narrowing conversions state their narrowing in
code). The dequantize_tensor dispatcher routes F32/F16
plus all fifteen decode types and refuses everything else
as dequant_unsupported_dtype NAMING the type; a shape
guard refuses as dequant_bad_shape. One residual risk is
recorded plainly: the Q5_0/Q5_1 qh pairing follows
mainline ggml format knowledge; no project source
corroborates it, and the pairing test (commit C4) pins the
implemented reading so a future cross-check has exactly
one place to land. This commit is purely additive: no
existing function changes, so the untouched suite carries
over by construction.

### H4 C2. Loader sizing for the full table
gguf/loader.mojo gains ggml_sized (the Rust set plus
legacy quants, Q8_K, the whole IQ family, plain integers,
F64, MXFP4) with mainline block geometry in
ggml_block_size / ggml_block_bytes; ggml_byte_len and the
parse-time element-count and bounds checks now run on the
sized set. dtype_refusal is unchanged and now fires only
for TQ1_0, TQ2_0, and unassigned ids. One existing test
moved with the table: test_loader_full's
test_refusal_unsupported_dtype used Q8_1 as its
assigned-but-unsupported example; Q8_1 is sized now, so
the example is TQ1_0 (id 34), with the reason in the
test's comment.

### H4 C3. Model wiring: decode at load
model/model.mojo: _load_slot decodes any type in
_decodes_at_load through dequantize_tensor into the slot's
values (bytes kept for residency accounting); proj gains
the decoded-values arm (F32 GEMV over slot.values);
embed_token gains the decoded-values arm;
model_unsupported_dtype now NAMES the type (ggml_type_name)
alongside its id in both proj and embed refusals. A side
benefit with teeth: a norm slot stored in a decoded type
previously loaded with EMPTY values and would have fed a
zero-length norm weight into rms_norm; it now carries its
real decoded values.

### H4 C4. The coverage tests join the suite
tests/test_dequant_rows.mojo (new, 26 tests) enters
tests/run_tests.sh. Decode vectors: the Rust reference's
own hand-computed vectors mirrored value for value (Q2_K
mins/planes/max, Q3_K scale unpack, mask semantics,
extremes), BF16 known values, Q8_0 signed quants, and one
exact vector family per remaining decode type (Q4_0,
Q4_1, Q5_0, Q5_1, Q8_1, IQ4_NL full codebook, I8, I16,
I32, I64, F64). All values are exact dyadic rationals,
asserted with equality, not tolerance: a decode that is
merely close is a wrong decode. Sizing and loader tests:
the full 30-row sized table asserted against
ggml_byte_len, an IQ2_S file parsed and byte-served at
exactly 82 bytes per 256 elements, and refusal tests for
TQ1_0 and TQ2_0 proving the loader refusal names them.
Refusal tests prove every sized-but-undecoded type (Q8_K,
the seven grid IQ types, IQ4_XS, MXFP4) refuses by name in
the dispatcher, and a short-bytes case refuses as
dequant_bad_shape. Wiring tests: a tiny muse-glimmer file
built twice from one value set (F32 twin vs Q8_0-stored
twin, d = 0.25 making the stored form decode exactly)
produces an exact embedding row and hidden/logits matching
to 1e-6 through the whole stack; a third build with
attn_q stored IQ2_S loads and refuses at compute with
model_unsupported_dtype naming IQ2_S.

### H4 C5. This note and the relational map refresh
docs/relational-map/INVENTORY.md gains the PL-H4 row and
the MJ-GGUF / MJ-KERNELS rows record the sizing and decode
arms.

## gfx1100-first tuning notes per type (from the census recipe books)

Mechanisms only, reimplemented or planned, no code lifted.
These are notes for the card windows that follow; nothing
here is a measured claim.

- K-quant family (executed): the MMQ lineage's lesson is
  that decode speed on RDNA3 comes from loading packed
  quants once and widening per-thread element counts (the
  fork's VDR recipe, already in this engine as the
  flag-gated GEMV VDR variants); per-type, Q4_K's 144-byte
  super-block is the friendliest RDNA3 citizen (power-of-
  two-ish stride, one f16 pair per 256), Q6_K pays for its
  210-byte stride in address math, Q5_K sits between.
- Decoded family: decode-at-load trades VRAM for kernel
  simplicity (F32 values are 4 bytes per element against
  Q8_0's 1.06 and Q2_K's 0.33). On a 24 GB card that trade
  is right for correctness-first serving of odd files and
  wrong for the 17 GB production checkpoint; the priced
  load plan (lane H2) is where that trade gets accounted,
  not in the kernel layer. A native Q8_0 GEMV (the MMQ
  int8 dot path, SDOT-class on RDNA3) is the first native
  promotion candidate if a decoded type ever gets hot:
  Q8_0 blocks are uniform 34-byte strides and the int8
  dot-product instruction exists on gfx1100.
- IQ family: ggml's own MMQ treats IQ types by expanding
  the grid lookup into registers per block; on RDNA3 the
  grid tables fit LDS comfortably (the IQ2 grids are
  kilobyte-class), so a native IQ2_S GEMV is feasible the
  moment the grid data is on the shelf. Until then the
  decode refusal is the honest state, and it is loud.
- MXFP4: RDNA3 has no FP4 matrix instruction (Pile One of
  the ROCm gap map), so MXFP4 on gfx1100 would be a
  dequantize-to-F16 path at best; its decode refusal costs
  nothing real on this silicon.

## Remaining gaps, by name

1. Grid IQ decoders (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
   IQ3_S, IQ1_S, IQ1_M): blocked on the codebook grid
   tables as project-held data. This is the gap that keeps
   David's Qwen UD3 file from loading end to end.
2. IQ4_XS scale packing, Q8_K field order, MXFP4 nibble
   pairing: decode refused; each unblocks from a
   project-held layout source, not from memory.
3. TQ1_0 / TQ2_0: unsized and refused; mainline geometry
   plus the Prism fork's private type id (143) need a
   deliberate format decision before any sizing.
4. No native GPU kernels for any decoded type: decoded
   tensors run the CPU F32 path and refuse by name on the
   GPU layer (gpu_layer_unsupported_dtype), unchanged.
   The speculative verify class (verify_gemv) likewise
   keeps its five-type set; a decoded-type slot in a spec
   session refuses spec_verify_dtype_unsupported.
5. The DFlash draft loader (spec/dflash_model.mojo) keeps
   its own five-type dispatch and named refusal
   (spec_dflash_unsupported_dtype); aligning it with the
   decode arm is a follow-on, not this wave.
6. Q5_0 / Q5_1 qh pairing corroboration: one independent
   source (a real Q5_0 file's known values, or the ggml
   test suite's vectors) closes the recorded residual
   risk.

## Verification

Host suite (tests/run_tests.sh under the pinned pixi env):
baseline 288 run / 288 passed on the untouched tree
(sibling lanes' runs and the pre-wave count agree). Final:
314 run / 314 passed / 0 failed, the +26 being exactly the
new test file. The run's evidence, stated plainly: the VM
rebooted twice during this lane's suite attempts. The
surviving complete record is one run's log through 46 of
47 suite files (285 tests, all passed, both compile gates
green: WMMA_GATE PASS with 3 v_wmma instructions,
GPU_SPEC_GATE PASS with 8 kernels plus the runner build),
then the two pieces the second reboot interrupted, run
afterward with the suite's own commands verbatim:
tests/test_dequant_rows.mojo (26 run / 26 passed) and the
MOJO_ENGINE_DEBUG=1 pass of tests/test_diag.mojo (3 run /
3 passed). 285 + 26 + 3 = 314. Per-file accounting, so the sum is checkable line by line: the 285-test log covered the 46 pre-wave TestSuite files (that subtotal is independently the baseline split the sibling P1 filing states: 285 across the 46 TestSuite files plus the diag file's 3 in the 288 baseline) and did not cover tests/test_dequant_rows.mojo (26) or the diag debug pass (3), both run afterward with the suite's own commands; 285 + 26 + 3 = 314 against the baseline 288, and no file is counted twice. One failure was found and
fixed along the way: the first attempt failed
test_loader_full's test_refusal_unsupported_dtype because
its Q8_1 example is sized by this wave; the fix is in C2
and the file passes 14/14 in the surviving record. The C1
decode subset (12 tests) also passed standalone before the
rest of the file landed. No card window was run or needed:
this wave changes no device code, and every decoded type
executes through F32 paths whose device halves were gated
by their own waves.
