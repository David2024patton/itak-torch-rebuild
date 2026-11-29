# Mojo engine Wave F1-B: GEMV wave32 striping, QKV fusion,
# Gate/Up fusion (VM landing; card execution pending)

Date: 2026-11-29. Branch `mojo-max-engine`, engine version
1.07 (unchanged; the wave adds flag-gated kernel variants,
no contract change). Landed one feature per push from
base badd8303619d64f7a8f1b1dbefa7a4c4fe4b103d. Remote main
verified at b416987a736b0a63c9f7815ec4b4fbc84e4dd2dd
before and after, never moved.

## Scope, and where the spec lives (a disagreement, named)

There is no dedicated F1-B wave spec document in the
repo. The scope is the one line at node PL-F1B in
docs/relational-map/INVENTORY.md ("GEMV Wave32 striping
across Q4_K, Q6_K, Q5_K, plus QKV and Gate/Up fusions in
the Mojo kernels and layer assembly"), sourced to
docs/research/2026-11-08-max-nightly-and-reading-digest.md,
which also carries the wave's code guidance (stay on MAX
26.7 / Mojo 1.2.0, no nightly; prefer spellings that
survive the Mojo 1.3 migration - followed: shuffle_xor
from max.gpu.primitives.warp, no new ballot() or removed
Pointer spellings). The wave was executed against that
scope. A second stale surface, named not fixed:
mojo-engine/DESIGN.md's status header still reads engine
1.6 / Waves A-E; F1-A never updated it either, and this
note does not silently rewrite it.

## The eight landings (pushed SHA = local SHA, replay-verified)

| item | commit | what landed | proof at landing |
| --- | --- | --- | --- |
| 0 | b7647b1 | Config foundation: EngineConfig flags gemv_wave32 / fuse_qkv / fuse_gate_up (appended last), env MOJO_ENGINE_GEMV_WAVE32 / MOJO_ENGINE_FUSE_QKV / MOJO_ENGINE_FUSE_GATE_UP, one shared strict parser (only "0"/"1" legal; refusals named mojo_engine_config + the env var), config_probe prints, run_tests.sh off-default assertions | test_config 13/13 (was 11); probe override and bad-value refusal (exit 2) verified at process level |
| 1 | 6b645e8 | K1 (Q4_K) wave32 striping: k1_gemv_kernel_w32, 4 groups of 32 threads, one qs word (8 elements) per thread, butterfly inside the aligned 32; helpers k1_w32_assignment / k1_w32_scales; standalone --w32 | helpers 6/6 (was 3): exact tiling of the block's 256 elements and 32 qs words; scales equal the byte route over randomized headers; thread-partial mirror on the CPU twin inside rel 1e-4; gfx1100 build clean |
| 2 | 0cc7b87 | Q6_K wave32 striping: q6k_gemv_kernel_w32, 8 groups of 32, 8 elements per thread over the proven load_word route; helpers q6k_w32_assignment / q6k_w32_quants; standalone --w32 | helpers 5/5 (was 3): exact tiling; all 8 centered quants equal dequant.q6k_element_list's route on the tamed block; gfx1100 build clean |
| 3 | 55b2b17 | Q5_K wave32 striping: q5k_gemv_kernel_w32, 4 groups of 32, one qs word per thread; block dot factored over q5k_w32_scale_pair / q5k_w32_bit_pair selections out of the proven packed helpers; standalone --w32 | helpers 6/6 (was 3): exact tiling (256 elements, qs words 12..43); pair selections equal the full helpers and the byte route; thread-partial mirror inside rel 1e-4; gfx1100 build clean |
| 4 | 1f1ddfd | Striping wiring: config -> both runners -> GpuGlimmerModel.gemv_wave32 -> step/logits -> _gemv_u8_buf dispatch (trailing defaulted params everywhere) | gpu_layer_vm 5/5, gpu_prefill_vm 3/3, wave_e_batch_vm 5/5, model_layer 4/4, generate 9/9, serve 27/27; both runner mains compile for gfx1100 |
| 5 | d8c845f | Fused gate+up module (kernels/gate_up_gemv): one launch, (gate row, up row) pair tiles, K1's block dot factored as gate_up_block_dot over the proven helpers; CPU twin; standalone | helpers 2/2: twin bit-identical to the two separate K1 CPU GEMVs; block-dot mirror inside the bar for both tensors; gfx1100 build clean |
| 6 | 192b90c | Fused QKV module (kernels/qkv_gemv): one segmented launch (Q/K segments Q4_K via gate_up_block_dot, 4 rows per workgroup; V segment the tuned Q6_K pattern verbatim); segment arithmetic in the pure helper qkv_segment; CPU twin; standalone | helpers 3/3: twin bit-identical to the three separate CPU GEMVs; segment mapping asserted at every boundary; Q/K mirror inside the bar; gfx1100 build clean |
| 7 | 71722cc | Fusions wiring: _proj_gate_up_buf / _proj_qkv_buf behind the flags, validators gpu_layer_check_fuse_gate_up / gpu_layer_check_fuse_qkv with named refusals (gpu_layer_fuse_gate_up_unsupported / gpu_layer_fuse_qkv_unsupported, never a silent fallback), model fields, both runners | gpu_layer_vm 7/7, gpu_prefill_vm 3/3, wave_e_batch_vm 5/5, model_layer 4/4, generate 9/9, serve 27/27; both runner mains compile for gfx1100 |
| 8 | this note | Bench note + relational map refresh (PL-F1B PLANNED -> LIVE in INVENTORY / NODES / WIRES / DIAGRAM / MAP) | full suite below |

Final full suite on the landed tree (tests/run_tests.sh
on the VM, pixi, seam off + seam on + config probes):
217 run, 217 passed, 0 failed, 0 skipped, hello
"mojo-engine 1.07", run_tests: PASS. The pre-wave
baseline on the untouched tree was 200/200; the +17 is
exactly the wave's new tests (config +2, K1 helpers +3,
Q6_K helpers +2, Q5_K helpers +3, gate/up helpers +2,
QKV helpers +3, gpu_layer_vm fuse validators +2). No
count dropped at any landing.

Correctness bar, stated once for the whole wave: the
striped and fused kernels change accumulation ORDER, so
their gate is the kernel family's existing bar (the
compare.py metric, rel <= 1e-4 class against the Float64
/ CPU-twin references), not bit identity. The host
mirrors prove the new thread assignments assemble the
same per-element math; the CPU twins of the fusions are
bit-identical to the separate projections by
construction. With all three flags off, the layer
launches exactly the pre-F1-B sequence (trailing
defaulted parameters; the hostchain A/B baseline is
untouched).

## Card execution: PENDING (stated plainly)

No card window was taken for this wave. The RX 7900 XTX
had a bench queue ahead of F1-B tonight (the rdna-boosts
per-block teardown, the fork production-shape and depth
gates, the mainline bench, the Bonsai bench, in that
order) and production Glimmer lives on the card; the
wave brief forbade colliding with either. Consequences,
all explicit:

- No speed numbers exist for any F1-B variant. Nothing
  in this wave is claimed faster than anything.
- The golden check did NOT run (it only runs on the
  card). Last card golden: Wave F1-A, strict PASS,
  2026-11-09.
- All three flags stay OFF by default. Promotion of any
  variant to a default waits on a card window run under
  the phase-lock discipline with the golden gate and
  per-variant timings, filed as a follow-up note.

## Harvested design notes (recorded, not implemented)

Folded in per the wave brief, as requirements for the
waves they belong to:

(a) Small-T verify GEMV as its own kernel class
    (Astral study, research_notes/astral-portability-
    2026-11-29): speculative verification runs T = 2..8
    tokens per weight read, a different shape from both
    decode GEMV (T = 1) and prefill GEMM; Astral's verify
    round went 37 ms -> 11.6 ms once it stopped reusing
    prefill kernels at T = 4. Requirement for the
    speculative wave (PL-SPEC): budget a dedicated
    small-T verify kernel class beside the decode GEMV
    striping, do not reuse prefill kernels for verify.
(b) Burst rule for adaptive draft length (same study):
    +1 draft token after a fully accepted round, -1
    after an early reject, clamped [2, 6]; measured
    beating the best fixed length (242.0 vs 234.6 tok/s)
    and beating a model-based "smart" policy. Design
    note for PL-SPEC's drafting policy; for Glimmer's
    DFlash (acceptance 0.969, stable) the expected gain
    is marginal, stated in the study and repeated here.
(c) Expert placement counts prompt routing separately
    from decode routing (RustingStrata study,
    research_notes/rustingstrata-study-2026-11-29):
    placement chosen from prompt routing measurably hurt
    decode hit rate (83% -> 76%). Note for any
    hybrid-MoE placement work (PL-MOE and the engine's
    future MoE path): keep the two counters separate
    from the first design, do not merge them for
    simplicity.
(d) Parity discipline as test-bench requirements
    (Astral batch-invariance contract + RustingStrata
    parity gate): (i) a teacher-forced solo-vs-batched
    comparison with max logit diff exactly 0 for
    n = 1..64 belongs in the bench's proof set before
    any batched-serving claim; (ii) model-level
    correctness thresholds are set from a
    llama.cpp-vs-llama.cpp noise floor, never from zero.
    Both are requirements on the test bench (MJ-TESTS)
    for the waves that introduce batching or drafting.

## Closeout

Defaults unchanged everywhere; the tree with the flags
off is launch-for-launch the pre-F1-B tree. Relational
map refreshed in this same landing (PL-F1B LIVE).
Remaining for this wave, in order: the card window
(golden + per-variant timings for striping, both
fusions, and their combination), then any default
promotion decision, recorded in DECISIONS.md if taken.
