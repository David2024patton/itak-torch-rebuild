# Mojo engine Tuning wave: QKV mixed-V variant, GEMV VDR
# variants, extra-fusion seam findings (VM landing; card
# execution pending)

Date: 2026-11-29. Branch `lane/tuning-wave` (worktree off
`mojo-max-engine` at ddd2255), engine version 1.07
(unchanged; the wave adds flag-gated kernel variants, no
contract change). Landed one feature per commit. The
pre-wave baseline on the untouched tree was 217 run /
217 passed; no count dropped at any landing. This note
mirrors the F1-B note's structure.

## Why this wave exists (the F1-B card window's findings)

The F1-B card window (bench/mojo-engine-wave-f1b-
2026-11-29.md, Card window section) measured: wave32
striping golden-clean but 18.5 percent SLOWER decode
(29.46 vs 36.16 tok/s) and rejected; Gate/Up fusion
+3.8 percent and golden-clean (not this lane); and every
fuse_qkv configuration REFUSED on the real Glimmer file
with the identical line:

    REFUSAL gpu_layer_fuse_qkv_unsupported: blk.6.attn_v.weight (type 12) must be Q6_K for the fused launch

Type 12 is Q4_K. Baseline decode loop median 27,651 us
(36.16 tok/s), step 25,931 us. This wave answers the
QKV refusal (C1), ports block 0007's VDR recipe from the
rdna-boosts teardown as new GEMV variants (C2), and
checks the harvested Astral fusion groupings against
the engine's actual dataflow (C3).

## C1. QKV fusion V-type variant (commit 6d27e39)

### The V census, and a disagreement named plainly

The brief asked for the real file's attn_v census
enumerated on the host with the engine's own loader.
The real file (DEFAULT_MODEL_PATH,
/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-
17GB-Q4_K_M.gguf) exists only on ubuntu-server, and
this lane's rules forbid server contact, so the
per-layer enumeration could NOT be run from this VM.
That is a brief-versus-rules disagreement, named here
rather than guessed past. What the record on this VM
does prove about the file's V types:

- blk.6.attn_v.weight is Q4_K (ggml type 12): the F1-B
  card window's refusal line, identical in all four
  QKV-containing configurations.
- attn_v also occurs as Q6_K: the Wave A census (bench/
  mojo-engine-wave-a-2026-11-07.md, Lane A3, "verified
  live on the server file") lists blk.*.attn_v
  [6656x1024] among the file's Q6_K tensors.

So the file's V set contains at least {Q4_K, Q6_K} and
the two are mixed across the 52 layers. The variant
below covers exactly the types with an implemented
path and refuses the rest by name, so it is correct for
ANY per-layer mix of those two types, whatever the
exact census is. The full per-layer enumeration is
still owed: this landing ships the tool for it,
tests/qkv_v_census.mojo (a standalone program over
gguf.loader.parse_gguf printing every attn_v tensor's
type id and name plus per-type counts; proven running
on the host against tests/fixtures/tiny.gguf, which
carries no attn_v tensors and reports zeros), and card
window 2 runs it against the real file and files the
52-line census as an addendum to this note.

### What landed

- Flag MOJO_ENGINE_FUSE_QKV_MIXED_V (config field
  fuse_qkv_mixed_v appended after the F1-B flags; the
  shared strict parse_flag parser; config_probe print;
  run_tests.sh off-default assertion). Default OFF.
- kernels/qkv_gemv.mojo: qkv_gemv_kernel_vq4k, whose V
  segment is the Q4_K block-dot route the Q/K segments
  already use (gate_up_block_dot, four rows per
  workgroup), plus the pure dispatch helper qkv_v_wgs
  (Q6_K: one workgroup per row; Q4_K: one per 4 rows;
  anything else: -1, refused upstream by name), the CPU
  twin qkv_gemv_cpu_vq4k, and standalone --v-q4k.
- model/gpu_layer.mojo: gpu_layer_check_fuse_qkv takes
  a trailing mixed_v parameter. With it off, behavior
  is the F1-B behavior exactly (Q4_K V refuses by
  name). With it on, Q4_K V is accepted (rows must be
  a multiple of the 4-row tile) and any other V type
  still refuses by name, with the message naming the
  missing path. _proj_qkv_buf dispatches per tensor
  type: Q6_K V keeps qkv_gemv_kernel and its grid;
  Q4_K V takes qkv_gemv_kernel_vq4k at qkv_v_wgs
  workgroups. Plumbing: gpu_layer_step_buf /
  gpu_layer_step_cfg trailing knob, GpuGlimmerModel
  field, both runner mains.

### Host proof

- test_qkv_gpu_helpers 6/6 (was 3): the vq4k CPU twin
  is bit-identical to the three separate K1 CPU GEMVs
  element for element (the F1-B fusion standard); the
  Q4_K V segment's block-dot assembly mirrored over
  host bytes lands on the CPU twin inside rel 1e-4;
  qkv_v_wgs pinned at every type; the mixed grid's
  segment boundaries pinned at every workgroup.
- test_gpu_layer_vm 8/8 (was 7): a 52-layer validator
  pass alternating Q6_K / Q4_K V (the census mix the
  record proves) under the mixed flag; Q4_K V without
  the flag, a Q5_K V under the flag, and off-tile Q4_K
  V rows all refuse by name.
- test_config 13/13 (new flag assertions inside the
  F1-B flag tests: default off, 0/1 accepted, other
  spellings refused naming MOJO_ENGINE_FUSE_QKV_MIXED_V).
- gfx1100 compile clean: kernels/qkv_gemv standalone,
  runner/generate_main, runner/serve_main.
- Full suite at this landing: 221 run / 221 passed.

## C2. GEMV wider-load (VDR) variants (commit c68206e)

### The recipe, and what was NOT repeated

The rdna-boosts teardown (inference-lab, 2026-11-29)
identifies block 0007's VDR recipe as the bundle's
prime decode suspect: widen the quantized matvec to
more elements per thread (Q4_K / Q5_K / Q8_0: 2 to 4;
Q6_K: 1 to 2) plus a grid-stall pad. For Glimmer's
Q4_K_M file, 0007's paths cover essentially every
matrix tensor. The engine has no Q8_0 GEMV (the head is
Q5_K), so the port covers Q4_K, Q5_K, Q6_K.

The wave32 striping assignment (one qs word per thread
across a 32-thread group) is NOT reused: it was
measured 18.5 percent slower on this card and
rejected. The VDR shape here keeps the tuned kernels'
narrow 16-thread-group structure replaced by 8-thread
groups in which each thread serves BOTH block halves
at its column: 4 qs words and 32 elements per block,
double the tuned kernels' 2 words / 16 elements (the
recipe's doubling, for all three families). Reduction
is a butterfly inside the aligned 8, then the same
shared-memory finish. The grid carries the recipe's
stall pad: vdr_grid rounds the row workgroups up to a
multiple of VDR_GRID_PAD (8); padded workgroups guard
out on their row index before any load.

### What landed

- Flag MOJO_ENGINE_GEMV_VDR (config field gemv_vdr
  appended after the C1 flag; same parser, probe, and
  off-default assertion law). Default OFF. When both
  wave32 and VDR are on, VDR wins in the dispatch and
  the diag line says variant=vdr.
- kernels/k1_gemv.mojo: k1_gemv_kernel_vdr +
  k1_vdr_assignment + k1_vdr_block_dot (the factored
  block-dot expression restated over this module's own
  helpers; gate_up_gemv imports k1_gemv, not the
  reverse) + vdr_grid, the shared pad helper.
- kernels/q5k_gemv.mojo: q5k_gemv_kernel_vdr +
  q5k_vdr_assignment, built on the proven q5k_block_dot
  called once per half.
- kernels/q6k_gemv.mojo: q6k_gemv_kernel_vdr +
  q6k_vdr_assignment, built on the proven
  q6k_stream_quads route.
- Standalone --vdr in all three kernel mains.
- Dispatch in model/gpu_layer._gemv_u8_buf behind the
  flag, threaded through _proj_layer_buf,
  _proj_output_buf, gpu_logits_buf, both step
  functions, GpuGlimmerModel (field + logits), and
  both runner mains. With the flag off, the launch
  sequence is launch-for-launch the pre-wave tree.

### Host proof

- test_k1_gpu_helpers 9/9 (was 6): VDR assignment
  tiles the block's 256 elements exactly once and
  reads each of the 32 qs words exactly once; the
  8 threads' partials mirrored over host bytes land
  on the K1 CPU twin inside rel 1e-4; vdr_grid pinned
  (exact multiples stay, partial waves round up, zero
  stays zero).
- test_q5k_gpu_helpers 8/8 (was 6): tiling + qs-word
  coverage; thread partials mirrored through
  q5k_block_dot's own helpers land on the Q5_K CPU
  twin inside rel 1e-4.
- test_q6k_gpu_helpers 7/7 (was 5): tiling; all 8
  centered quants per VDR thread equal
  dequant.q6k_element_list's per-element route on the
  tamed block (exact, not inside a bar).
- test_config 13/13 (VDR flag assertions added).
- gfx1100 compile clean: all three kernel standalones,
  runner/generate_main, runner/serve_main.
- Full suite at this landing: 228 run / 228 passed.

## C3. Extra fusions: seam findings (no code landed)

The harvested list names norm+quantize and
activation+quantize (the Astral fusion groupings).
Inspected against the engine's actual dataflow, BOTH
have no seam in the current tree. Evidence, file and
line level (line numbers at base ddd2255):

- Every decode GEMV consumes a Float32 activation row
  and nothing else: k1_gemv_kernel's x is
  Pointer[Float32] (src/kernels/k1_gemv.mojo:160), the
  same for q5k_gemv_kernel (src/kernels/
  q5k_gemv.mojo:195) and q6k_gemv_kernel (src/kernels/
  q6k_gemv.mojo:166). There is no quantized-activation
  input format anywhere in the GEMV family.
- The norm's output is Float32 and feeds those GEMVs
  directly: rms_norm_kernel writes a Float32 row
  (src/ops/rms_norm.mojo:93-99), and the layer step
  hands the normed buffer straight to the projections
  (gpu_layer_step_buf, src/model/gpu_layer.mojo).
- The activation's output is likewise Float32:
  swiglu_kernel reads two Float32 rows and writes a
  Float32 row (src/ops/swiglu.mojo:49-54), and its
  output feeds the down projection's Float32 GEMV
  input unchanged.
- A tree-wide search for activation quantization finds
  none: "quantize" appears in src/ only for weight
  super-block geometry (gguf/loader.mojo:182), F16
  storage dequantization (kernels/f32_gemv.mojo), and
  the prefill GEMM's internal lhs repack
  (kernels/gemm.mojo) - never a norm or activation
  output being quantized for a GEMV to consume.

So a norm+quantize or activation+quantize fusion
would have no consumer: fusing a quantize step onto
the norm or the activation would produce a tensor no
kernel reads, and the GEMVs would still need the
Float32 row. Building either fusion means first
building a quantized-activation GEMV input path (a
Q8_0-style activation format plus dequant-on-read in
every GEMV), which is a different feature from the
harvested fusion and was not in this lane's scope.
Per the brief's own rule (do not invent a seam), C3
lands as this finding: a spec-versus-code
disagreement, recorded, with no module, no flag, and
no silent substitute built. If David wants the
quantized-activation path itself, it is a named
follow-up feature, not a fusion.

## Card execution: PENDING

No card window was taken for this wave (the lane is
host-proof only; the coordinator owns card work). No
speed numbers exist for any tuning variant and nothing
in this wave is claimed faster than anything. Awaiting
card window 2, in order:

1. The attn_v census: run tests/qkv_v_census.mojo
   against the real Glimmer file and file the 52-line
   per-layer type list as an addendum to this note.
2. fuse_qkv + fuse_qkv_mixed_v on the real file: the
   runner's strict golden (GOLDEN_FIRST8_MATCH /
   TEXT_STRICT_OK) must PASS end to end (the F1-B
   refusal should be gone), plus the timing proof's
   golden and poison checks; decode timings against
   the F1-B baseline (loop median 27,651 us, 36.16
   tok/s) for fuse_qkv alone (Q6_K layers only is not
   a configuration; the mixed flag is what makes the
   fusion runnable on this file at all).
3. gemv_vdr alone and combined with fuse_gate_up (the
   F1-B winner): golden gate first, then decode
   timings per variant; prefill is expected unchanged
   (the batched route does not consume the decode GEMV
   paths, as in F1-B).
4. Any default promotion is David's call, recorded in
   DECISIONS.md if taken. All tuning flags stay OFF by
   default until then.

## Closeout

Defaults unchanged everywhere; with all tuning flags
off the tree is launch-for-launch the F1-B tree.
Relational map refreshed in the final landing
(MJ-KERNELS Owns line; MAP.md names the wave). The
DESIGN.md header staleness (engine 1.6 / Waves A-E) is
named in the F1-B note and left as found, per the
brief.

## Card window 2: census, QKV mixed-V, GEMV VDR
## (2026-11-29, integrated tree at 208685a)

Ran 19:06-19:32 UTC under the standard window discipline
(phase lock, restart policy pinned during drain, tenants
restored and verified after; port 8080 left down as
found). Witness max busy 100 percent:
VERIFIED_GPU_EXECUTION. Raw record:
~/gpu-windows-2026-11-29/ on ubuntu-server
(window2_status.txt, out2/, witness2.log,
restore-verify2.txt).

### The real-file attn_v census

tests/qkv_v_census.mojo against the production checkpoint
(/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-
17GB-Q4_K_M.gguf), exit 0:

    CENSUS attn_v tensors 52 Q6_K 26 Q4_K 26 other 0

Exactly half the layers carry Q6_K V and half Q4_K V, no
other type. blk.6.attn_v is Q4_K (type 12), the tensor the
F1-B window's named refusal cited; the last seven layers
(blk.45-51) are all Q6_K. The full per-layer table is in
out2/census.log. The mixed-V variant's covered set
{Q4_K, Q6_K} spans the whole file: the census limitation
named at C1's landing is closed.

### Baseline gate

Teacher-forced 8/8, runner golden PASS, timing verdict
OK. Same-session baseline (flags off): decode loop
median 27,668 us (36.14 tok/s), step median 25,988 us.
Prefill 30.11 tok/s at 512 and 27.15 tok/s at 1,022 (the
1,022 baseline reading is this session's low outlier;
windows 1 and 3 read 29.36 and 29.41 for the same leg,
and every variant leg here read 29.37-29.42).

### Legs (each golden-gated before timings)

- qkvmixed (MOJO_ENGINE_FUSE_QKV=1 +
  MOJO_ENGINE_FUSE_QKV_MIXED_V=1): PASS. The F1-B named
  refusal is gone on the production file; the fused QKV
  launch now runs end to end on the real checkpoint.
  Decode loop median 27,294 us (36.64 tok/s, +1.4
  percent vs same-session baseline), step median 25,591
  us (-1.5 percent).
- vdr (MOJO_ENGINE_GEMV_VDR=1): PASS. Loop median
  26,845 us (37.25 tok/s, +3.0 percent), step median
  25,124 us (-3.3 percent).
- qkvmixed_vdr (both): PASS. Loop median 26,469 us
  (37.78 tok/s, +4.5 percent), step median 24,746 us
  (-4.8 percent): the best decode measured in this
  windows program.
- vdr_gateup (VDR + FUSE_GATE_UP): PASS. Loop median
  26,989 us (37.05 tok/s, +2.5 percent): inside noise of
  vdr alone, so Gate/Up's gain does not stack additively
  on VDR in this session (Gate/Up alone confirmed at
  +2.8 percent in window 1).

Prefill: no leg moves it materially (29.37-30.54 tok/s
across legs and shapes), as expected: the batched route
does not consume the decode GEMV paths.

### Recommendations

- MOJO_ENGINE_GEMV_VDR earns default-on candidacy:
  golden-clean, +3.0 percent alone, and half of the best
  combination.
- MOJO_ENGINE_FUSE_QKV_MIXED_V earns candidacy as the
  enabler that makes the QKV fusion runnable at all on
  the production file (+1.4 percent alone, +4.5 percent
  combined with VDR). It only takes effect with
  MOJO_ENGINE_FUSE_QKV also on; the pair is the unit of
  any flip decision.
- No default was flipped by this window; flipping
  remains David's call.

Restore verification: cortex-embed 8091 = 200,
cortex-chat 18098 = 200, container Glimmer 8095 = 200,
restart policy unless-stopped, phase lock free, final
VRAM 25,706,848,256 B, port 8080 left down as found.
