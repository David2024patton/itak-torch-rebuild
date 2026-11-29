# Mojo engine Wave F2: WMMA prefill GEMM (VM landing; card execution pending)

Date: 2026-11-29. Branch `lane/f2-wmma` (worktree off
`mojo-max-engine` at ddd2255), engine version 1.07
(unchanged; the wave adds one flag-gated kernel path, no
contract change). Landed one feature per commit; NO push
from this lane (the coordinator pushes). Baseline on the
untouched tree, run before any edit: 217 run, 217 passed,
run_tests: PASS.

## Scope, and where the spec lives

The scope is the one line at node PL-F2 in
docs/relational-map/INVENTORY.md ("Tiled LDS plus WMMA
prefill path for the Mojo engine. No WMMA claim stands
until the disassembly gate counts the instructions."),
sourced to docs/research/2026-11-08-max-nightly-and
-reading-digest.md, which also carries the toolchain
facts this wave builds on: MAX 26.7 / Mojo 1.2.0 pinned,
no nightly, and the 2026-11-08 compiler-probe record that
`mma_amd_rdna` 16x16x16 loaders with (pointer, tile_row,
tile_col, ldm) signatures and the generic `mma` op exist
in this toolchain. That record was re-verified by direct
compiler probe in this wave (see item 1): the loaders
live at max.gpu.compute.arch.mma_amd_rdna
(load_matrix_a_amd_rdna16x16x16 /
load_matrix_b_amd_rdna16x16x16) and the op at
max.gpu.compute.mma.mma. The stale surface named in the
F1-B note is unchanged and not silently rewritten here:
mojo-engine/DESIGN.md's status header still reads engine
1.6 / Waves A-E.

The evidence base for why prefill is the target:
bench/teardown reading in the inference lab
(rdna-boosts-teardown-2026-11-29) shows llama.cpp's
WMMA-class GEMM carrying its ~1,090 tok/s prefill on this
card, while this engine's batched prefill sits at 29.3
tok/s at 1,022 tokens (Wave E / F1-B card windows). The
same teardown honestly notes the fork's own BF16 WMMA
prefill block (0006) showed little at 512-token prompts;
no speed claim is made for this wave (see Card
execution).

## The four landings (local SHAs; coordinator pushes)

| item | commit | what landed | proof at landing |
| --- | --- | --- | --- |
| 0 | f9e0030 | Config foundation: EngineConfig flag prefill_wmma appended AFTER the F1-B flags, env MOJO_ENGINE_PREFILL_WMMA, the shared strict parser (only "0"/"1" legal; refusals named mojo_engine_config + MOJO_ENGINE_PREFILL_WMMA), config_probe print, run_tests.sh off-default assertion | test_config 15/15 (was 13); probe default print "prefill_wmma False"; bad value "yes" refused by name at process level, exit 2 |
| 1 | 304c043 | WMMA GEMM module (kernels/gemm_wmma): one wavefront per 16x16 output tile; per K-step, LDS tiles staged f16 (activations rounded f32->f16; weights dequantized in-kernel per element - Q4_K via the new q4k_element_ptr/list mirroring k1_gemv_cpu's terms, Q6_K / Q5_K via dequant.mojo's proven element helpers - and stored transposed as the WMMA B operand); fragments via the RDNA loaders (LDS handed over through unsafe_address_space_cast, the non-deprecated spelling), accumulate via the generic mma op into 8 f32 per thread; store-back through the RDNA3 wave32 fragment map (wmma_c_row / wmma_c_col). CPU mirrors (f16-rounded operands, f32 accumulation) for all three shapes; pure helpers + named refusal gemm_wmma_bad_shape | host tests 6/6: tile/grid arithmetic, fragment map proven a bijection over the 256 tile cells, mirrors vs the Wave D GEMM CPU twins inside the fp16 bar at batch 1/17/32, named refusals; every kernel compiles clean for gfx1100 (item 2's gate compile) |
| 2 | 94983b5 | THE TRAP 2 GATE: tests/wmma_gate_probe.mojo (enqueues all three WMMA kernels exactly as the dispatch does) + tests/wmma_disasm_gate.sh (compiles the probe for gfx1100 with --emit asm, counts v_wmma_* opcodes per kernel .amdgcn sidecar, fails on a missing kernel or any zero count, prints the WMMA_GATE lines on the diag seam), wired into tests/run_tests.sh ahead of the TestSuite loop | gate PASS: q4k 1, q6k 1, q5k 1, total 3 v_wmma_f32_16x16x16_f16 (one per K-loop body, as written); negative control: the scalar rms_norm/softmax proof sidecars count 0, so a scalar path under a WMMA name fails this gate |
| 3 | 502231a | Wiring: gpu_layer_check_prefill_wmma validator (refuses gpu_layer_prefill_wmma_unsupported by name for non-quantized types, off-step cols, non-positive shapes; never a silent fallback), _gemm_u8_buf_batch / _proj_layer_buf_batch / gpu_layer_step_batch_cfg trailing wmma params (default False), GpuGlimmerModel.prefill_wmma appended after the F1-B knobs, both runners thread config.prefill_wmma through every construction; tests/server_proof_wmma.mojo (card proof: gate M vs the WMMA mirrors at rel <= 1e-4 / cosine >= 0.999999, gate F vs the f32 GEMM twins printed at the fp16 class) | gpu_prefill_vm 4/4 (was 3, +1 validator test), wave_e_batch_vm 5/5, gpu_layer_vm 7/7; generate_main, serve_main and server_proof_wmma all build clean for gfx1100 |

Final full suite on the landed tree (tests/run_tests.sh
on the VM, pixi, seam off + seam on + config probes + the
WMMA disassembly gate): 226 run, 226 passed, 0 failed, 0 skipped, hello "mojo-engine 1.07", WMMA_GATE PASS (total v_wmma count 3), run_tests: PASS. The pre-wave
baseline was 217/217; the +9 is exactly the wave's new
tests (config +2, WMMA mirrors/helpers +6, prefill
validator +1). No count dropped at any landing.

Correctness bar, stated once for the whole wave: the
WMMA path consumes f16-rounded operands, so it is NOT
bit-identical to the f32 GEMM path and does not claim
the GEMV family's rel <= 1e-4 class against the f32
twins. Its bar is two-level, like the GEMM family's own
two-gate discipline: (a) host mirrors vs the Wave D GEMM
CPU twins at the fp16 class, rel <= 5e-3 on the tamed
fixtures (f16 carries ~3 decimal digits; measured
inside the bar at batch 1/17/32 for all three shapes);
(b) on the card, device kernels vs the mirrors at
rel <= 1e-4 / cosine >= 0.999999 (same operands, only
accumulation order differs), with the device-vs-f32-twin
figure printed for the record (server_proof_wmma,
PENDING). With the flag off, prefill is
launch-for-launch the pre-F2 tree (trailing defaulted
parameters everywhere; no existing call site changed
behavior).

One toolchain fact worth recording for the next lane:
the RDNA loaders take generic-address-space pointers, so
an LDS (shared) tile cannot be passed directly; the
address-space cast is required, and the compiler's
deprecation guidance names unsafe_address_space_cast as
the surviving spelling (used here). The compiler also
fixed the fragment widths by refusal: an f32 accumulator
of 4 per thread is rejected by name ("no valid
implementation of mma for a=16xfloat16, b=16xfloat16,
c=4xfloat32"); the RDNA wave32 width is 8, which is what
the kernels use.

## Card execution: PENDING (stated plainly)

No card window was taken for this wave; card proof is
the coordinator's window. Consequences, all explicit:

- No speed numbers exist for the WMMA path. Nothing in
  this wave is claimed faster than anything. The
  coordinator's window 3 owns the prefill timings at 512
  and 1,022+ tokens vs the 29.3 tok/s baseline.
- tests/server_proof_wmma.mojo has NOT run on the card:
  device-vs-mirror agreement (gate M) and the printed
  f32-twin figures (gate F) are unverified on device.
  The fragment store map and the transposed B-tile
  convention are proven on host only as a bijection and
  a stated convention; their numeric verdict is the
  card proof's.
- The end-to-end prefill check (production prefill()
  seam, flag on vs flag off token stream on the fixture
  model) has NOT run; it belongs to the same window.
- The golden check did NOT run (it only runs on the
  card).
- The flag stays OFF by default. Promotion waits on the
  card window under the phase-lock discipline, recorded
  as a follow-up note.

## Harvested design notes (recorded, not implemented)

(a) The WMMA kernels stage one 16-row batch tile per
    wavefront with no cross-tile weight reuse beyond
    LDS; if the card window shows the path winning, the
    next step is a wider tile (multiple output tiles per
    workgroup sharing the staged A tile), not a rewrite.
(b) F32 prefill slots refuse by name under the flag
    (gpu_layer_prefill_wmma_unsupported): an f16-operand
    WMMA variant for F32-stored weights is possible
    (weights are already f32 values; rounding them to
    f16 is the same operand step) but was left out of
    this wave's scope; Glimmer's layer projections are
    Q4_K/Q6_K/Q5_K per the Wave A census, so the refusal
    should not fire on the production checkpoint.

## Closeout

Default unchanged everywhere; the tree with the flag off
is launch-for-launch the pre-F2 tree. Relational map
refreshed in this same landing (PL-F2 PLANNED -> LIVE,
confined to the PL-F2 lines in INVENTORY / NODES /
WIRES / DIAGRAM / MAP). Remaining for this wave, in
order: the card window (server_proof_wmma, the
flag-on/flag-off prefill token-stream check, prefill
timings at 512 and 1,022+ tokens, the golden gate), then
any default promotion decision, recorded in DECISIONS.md
if taken.

## Card execution (2026-11-29, integrated tree at
## 208685a): WMMA device proof, prefill identity, timings

Ran 19:32-19:43 UTC under the standard window discipline
(phase lock, restart policy pinned during drain, tenants
restored and verified after; port 8080 left down as
found). Witness max busy 100 percent:
VERIFIED_GPU_EXECUTION. Raw record:
~/gpu-windows-2026-11-29/ on ubuntu-server
(window3_status.txt, out3/, witness3.log,
restore-verify3.txt). This section closes the "Card
execution: PENDING" state recorded above.

### Baseline gate

Teacher-forced 8/8, runner golden PASS, timing verdict
OK - the third consecutive window in this program whose
baseline gate passed on the integrated tree. Same-session
baseline (flags off): decode loop median 27,705 us
(36.09 tok/s); prefill 30.18 tok/s at 512, 29.41 tok/s at
1,022.

### Device proof (tests/server_proof_wmma): PASS

Device kernels against the host mirrors at batches 16,
17, and 32 for all three shapes: rel 3.0e-8 to 6.7e-8
(the gate bar is 1e-4), cosine 1.0 to printed precision.
Device against the f32 GEMM twins, printed for the
record: Q4_K rel 3.8e-8 to 4.5e-8 (its mirror consumes
the same rounded operands), Q6_K 1.6e-4 to 1.8e-4, Q5_K
1.9e-4 to 2.6e-4 - all well inside the fp16-class bar
this wave declared (rel <= 5e-3). The fragment store map
and transposed B-tile convention, proven on host only as
a bijection and a stated convention at landing, are now
proven numerically on device. WMMA_PROOF PASS, exit 0.

### Prefill identity and timings (MOJO_ENGINE_PREFILL_WMMA=1)

Golden first: runner golden PASS, timing golden PASS
(verdict OK). Decode unchanged, as designed (the batched
route is prefill-only): loop median 27,714 us (36.08
tok/s) vs the baseline's 27,705 us.

Token-stream identity at the declared fp16 class: the
final hidden row's argmax is identical to the flags-off
run at both shapes, every rep (101305 at 512, 108158 at
1,022 - the same values the flags-off runs produce in
all three windows). The hidden-row Float64 sum differs
by the f16-operand rounding the wave declared,
deterministic across reps: -391.694 vs -390.306 at 512;
150.464 vs 150.065 at 1,022.

Prefill timings vs the same-session baseline: 512
tokens, median 16,658 ms, 30.74 tok/s vs 30.18 (+1.9
percent); 1,022 tokens, median 32,083 ms, 31.85 tok/s
vs 29.41 (+8.3 percent). The gain grows with batch, as
the tile math predicts, and is real but modest: this
path is correct on device and somewhat faster, and it
does not close the structural prefill gap to
llama.cpp-class engines. Per harvested note (a) at
landing, the named next step if the path is pursued is
the wider tile (multiple output tiles per workgroup
sharing the staged A tile), not a rewrite.

Recommendation: MOJO_ENGINE_PREFILL_WMMA earns
default-on candidacy for prefill-heavy serving on
correctness plus a modest, batch-growing gain. No
default was flipped by this window; flipping remains
David's call.

Restore verification: cortex-embed 8091 = 200,
cortex-chat 18098 = 200, container Glimmer 8095 = 200,
restart policy unless-stopped, phase lock free, final
VRAM 25,706,999,808 B, port 8080 left down as found.
