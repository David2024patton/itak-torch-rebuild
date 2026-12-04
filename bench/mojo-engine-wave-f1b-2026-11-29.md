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

## Card window (2026-11-29, RX 7900 XTX): golden gate and per-variant timings

This section is the card window named above, now run. It was executed
LAST in the card line, after all four inference-lab reports ahead of it
were filed (per-block teardown 5db6e3e, fork production gates de9471e,
mainline features bench d6f4cd8, Bonsai ternary bench 9d06afb). Window:
2026-11-29 14:57:49 to 15:14:03 UTC on ubuntu-server, phase lock held
throughout, one card job at a time.

Staging and harness: the server ran a `git archive` of this branch's head
d04f4ae211621c5767dbe6a86761ceffb88f2381, verified before the drain by
the staged-commit stamp and by sha256 of
mojo-engine/src/model/gpu_layer.mojo
(076ba41acd5b07eb370b0653296f69dc129666279c1f39d7ef0b7cff13befbc6),
identical to the committed blob. All three binaries (teacher-forced
proof, runner, timing proof) built clean in the staged tree before any
tenant was touched. Timings come from a staging-only proof,
server_proof_f1b_timing.mojo (never committed), built exactly like the
runner: it constructs GpuGlimmerModel DIRECTLY with the config values
EngineConfig loaded from the environment (GpuGlimmerModel.open takes no
F1-B flags, so the serve/teacher path cannot express a variant; the
proof prints the loaded flag values so each log proves its own
configuration). Decode timing is the F1-A v3 method verbatim (warm
throwaway generate, fresh model, prefill timed in-process, 2 warm steps,
10 measured loop iterations with step, logits, and host argmax timed
apart, medians quoted), plus the golden and poison checks (the true
stream must match; the stream with token 8 flipped 1212 to 1213 must
not). Prefill timing is the server_proof_prefill construction (1,022
LCG tokens, seed 987654321) through the production prefill() seam, 3
reps, each on a fresh model, median quoted. Phases are separate
functions so each model is destroyed before the next is built (two
resident models would exceed the card).

Drain and restore followed the inference-lab runbook discipline:
deploy-glimmer-llama-1 restart policy pinned to no before the drain and
restored to unless-stopped after; cortex-cortex-1 and
cortex-cortex-surrealdb-1 were never stopped; drained VRAM read
33,247,232 B before the baseline ran. Host production Glimmer on port
8080 was DOWN before this window (found down ahead of the teardown's
first window and left down under the standing correction to the
runbook); it was not started, and it was left down. The critics
container was not running at entry and was left as found.

### Baseline gate (all flags off): PASS

- Teacher-forced proof: TEACHER_FORCED_GPU 8/8.
- Runner: GOLDEN_FIRST8_MATCH 1 and TEXT_STRICT_OK 1, with the three
  flag variables unset (the pre-F1-B tree exactly).
- Timing proof: verdict OK; golden match 1; the flipped stream read 0
  in both directions (the poison discipline holds on this tree).
- The baseline reproduces F1-A: decode loop median 27,651 us
  (36.16 tok/s) against F1-A's 27,569 us (36.27 tok/s), and the timed
  token stream is the recorded stream [13796, 26, 1573, 373, 290, 2167,
  26899, 1212, 6996, 310, 11698, 341]. Flags off is launch-for-launch
  the F1-A tree, now proven on the card for this branch, not just in
  code.

### Per-variant golden gate

PASS means the runner's strict golden (GOLDEN_FIRST8_MATCH 1 and
TEXT_STRICT_OK 1) plus the timing proof's own golden and poison checks
(verdict OK). REJECTED means no timings were taken for that
configuration, per the gate rule.

| Configuration | Golden | Notes |
| --- | --- | --- |
| wave32 only | PASS | runner strict PASS, timing verdict OK |
| fuse QKV only | REJECTED | named refusal, below |
| fuse Gate/Up only | PASS | runner strict PASS, timing verdict OK |
| wave32 + QKV | REJECTED | same refusal |
| wave32 + Gate/Up | PASS | runner strict PASS, timing verdict OK |
| QKV + Gate/Up | REJECTED | same refusal |
| all three | REJECTED | same refusal |

Every QKV-containing configuration was refused by name before any
compute, with the identical line in all four runner logs:

    REFUSAL gpu_layer_fuse_qkv_unsupported: blk.6.attn_v.weight (type 12) must be Q6_K for the fused launch

Type 12 is Q4_K. The production checkpoint's V tensors are not
uniformly Q6_K (layer 6 is the first offender), so the fused QKV
launch's precondition cannot hold on this file. This is the wave's own
designed behavior (the item 7 validator: refuse by name, never fall
back silently), and it is an applicability refusal, not a numerical
mismatch: no tokens were produced and there is nothing to time. The
fusion can only be measured on a checkpoint whose V is uniformly Q6_K,
or after a kernel variant covers Q4_K V.

### Decode timings (same card session, host seam, medians)

| Configuration | step us | logits us | argmax us | loop us | tok/s | loop vs base |
| --- | --- | --- | --- | --- | --- | --- |
| base (all off) | 25,931 | 1,482 | 206 | 27,651 | 36.16 | n/a |
| wave32 | 32,136 | 1,539 | 249 | 33,940 | 29.46 | 22.7% slower |
| fuse Gate/Up | 24,975 | 1,475 | 210 | 26,634 | 37.55 | 3.7% faster |
| wave32 + Gate/Up | 28,428 | 1,530 | 246 | 30,249 | 33.06 | 9.4% slower |

The wave32 striping is golden-clean and measurably SLOWER on gfx1100 at
these GEMV shapes: the step median rises 23.9 percent alone, and it
drags the combination below baseline even with the Gate/Up fusion
helping. The striping hypothesis from the wave plan is measured, and on
this card it loses to the tuned one-wavefront-per-row default. The
Gate/Up fusion is golden-clean and faster: step median down 3.7
percent, loop median down 3.8 percent, and it composes with wave32
without breaking golden (the combination's loss is wave32's, not the
fusion's).

### Prefill timings (1,022-token production shape, median of 3 fresh-model reps)

| Configuration | median ms | tok/s |
| --- | --- | --- |
| base (all off) | 34,847 | 29.33 |
| wave32 | 34,867 | 29.31 |
| fuse Gate/Up | 34,871 | 29.31 |
| wave32 + Gate/Up | 35,044 | 29.16 |

The base reproduces Wave E's 29.3 tok/s at 1,022 tokens. No flag moves
prefill (all within 0.6 percent): the batched prefill route does not
consume the decode GEMV paths or the layer-path fusion, exactly as the
wave design states. The in-process 7-token prefill samples (base 171
ms, wave32 209 ms, Gate/Up 166 ms, wave32 + Gate/Up 187 ms) are single
samples and are recorded as noise-class, not as results.

### Witness and card state

The sampler witness logged 1,839 samples at 0.5 s across the window:
gpu_busy_percent took 76 distinct values with a maximum of 100 (not
flat), and the sustained engine plateau was 23,412,7xx,xxx B
(21.80 GiB), the same footprint F1-A recorded. Two momentary transients
rose above the plateau as an old and a new model allocation overlapped
inside a proof process during a phase swap (22.80 GiB at the baseline
timing start; one sample at 23.93 GiB during the wave32 + Gate/Up leg).
No fault and no out-of-memory occurred; every leg completed. The hwmon
power sensor read empty throughout, as it always does on this host, and
is recorded as unreadable, not estimated.

### Verdicts and the promotion recommendation

- MOJO_ENGINE_GEMV_WAVE32: golden-clean, 22.7 percent slower decode (loop time; throughput fell 18.5 percent, 36.16 to 29.46 tok/s) on
  this card. Does NOT earn promotion. Keep it off; it stays in the tree
  as a measured experiment seam behind its flag.
- MOJO_ENGINE_FUSE_GATE_UP: golden-clean, 3.8 percent faster decode, no
  prefill change, composes cleanly. The only flag that earns default-on
  CANDIDACY. The margin rests on one session's medians, so a second
  confirming session before any flip is the careful path. No default
  was flipped by this window; flipping is David's call.
- MOJO_ENGINE_FUSE_QKV: not measurable on the production checkpoint
  (named refusal above). No promotion. Revisit only with a
  uniformly-Q6_K-V checkpoint or a Q4_K-V kernel variant.

Restore verification, read back after the window: cortex-embed on 8091
returned 200, cortex-chat on 18098 returned 200, the container Glimmer
on 8095 returned 200, final VRAM 25,706,950,656 B with all tenants
resident, the phase lock free, and port 8080 left down as found.

Not measured in this window: serve-path (serve_main) timings (the
runner and timing-proof seam is the decode path of record, as in F1-A);
QKV fusion numerics (refused before compute); any default flip (none
made).

## Window 1 rerun: Gate/Up confirming session, the stopped
## first attempt, and the diagnosis (2026-11-29, integrated
## tree at 208685a)

### The stopped first attempt (18:37-18:39 UTC)

Staged from the integrated tree (hash-verified against
208685a), all binaries built clean. Baseline teacher-forced
proof PASS 8/8; baseline runner golden PASS
(GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1). The baseline
TIMING proof then failed by exception (exit 2) at the start
of its timed phase, building the second model inside the
same process: hipErrorOutOfMemory from the MAX runtime's
device memory manager (single chunk 21.55 GiB, 5.59 GB in
use, 15.96 GB free across 348 fragments, largest free block
1.68 GB; a 14.62 MB driver allocation failed; the same log
carries an HSA MemoryRegion BlockAllocator failure line and
"Resource leak detected by SharedSignalPool, 2033 Signals
leaked"). Every golden check that ran passed; no wrong
token was produced. Under the gate definition the baseline
gate failed, variant legs were skipped, restore was fully
verified, and nothing was filed from that attempt.

### Diagnosis (host audit, no card): the engine is clean

The integrated tree (208685a) was diffed against the F1-B
tree (d04f4ae21) over every device-path file:

- gpu/context.mojo (DeviceContext ownership), gpu/scratch,
  the weights upload path, and generate/generate.mojo are
  byte-unchanged between the two trees.
- gpu_layer.mojo / gpu_layer_batch.mojo changes are purely
  additive branches behind default-off flags (VDR dispatch
  order vdr -> wave32 -> tuned; the WMMA branch behind
  `if wmma:`); with all flags off the enqueue sequence is
  launch-for-launch the F1-B tree's.
- gpu_model.mojo only threads three new Bool knobs.
- Lane B's KV checkpoint/rewind (kv/cache.mojo) is host
  Float32 list code for the CPU model's cache; it is never
  called on the GPU generate path, and GpuGlimmerModel
  carries no spec fields.
- No config default that sizes an allocation changed.
- The signal leak is pre-existing on the PASSING tree:
  the F1-B window's runner logs carry the same
  SharedSignalPool warning at 1516-1785 signals per
  process on normal exits. The 2033 count was read at an
  exception exit, where unwinding leaves pool signals
  checked out; it is a symptom of the abort, not a cause
  and not an integrated-tree regression.
- The harness shape is exonerated as a difference: the
  F1-B timing proof built the same sequence of models in
  one process (warm, timed, one fresh build per prefill
  rep; five builds) and completed on the old tree.

Verdict: the failure was a MAX caching-allocator
placement failure under fragmentation across sequential
model lifecycles in one process (the chunk already held
15.96 GB free in 348 fragments when a driver growth
allocation was attempted and refused) - a runtime-level,
order-sensitive event, not an engine defect. No engine
code was changed. The remedy on record if it ever
repeats deterministically is a harness split (per-phase
processes), which changes comparability against the
F1-B session and is therefore David's call, not taken.

### The rerun (18:55-19:06 UTC): baseline passes

Same staging (208685a, hash-verified), same driver, same
proof. Baseline teacher-forced 8/8; runner golden PASS;
timing proof verdict OK across all eight in-process
builds. DETERMINISM: the stopped attempt does not
reproduce; the baseline gate has since passed in all
three windows of this program.

Same-session baseline (flags off): decode loop median
27,549 us (36.30 tok/s), step median 25,819 us. Prefill:
512 tokens 30.44 tok/s (median 16,821 ms), 1,022 tokens
29.36 tok/s.

### Gate/Up confirming leg

MOJO_ENGINE_FUSE_GATE_UP=1: runner golden PASS, timing
golden PASS (verdict OK). Decode loop median 26,789 us
(37.33 tok/s), step median 25,057 us: +2.8 percent on the
loop median (+3.0 percent on step) against the
same-session baseline. The F1-B session measured +3.8
percent (37.55 vs 36.16 tok/s). Two independent sessions
agree in direction and rough size.

Recommendation, updated: MOJO_ENGINE_FUSE_GATE_UP is a
CONFIRMED default-on candidate (two sessions, both
golden-clean, +2.8 to +3.8 percent decode, no prefill
change). No default was flipped by this window; flipping
remains David's call.

Restore verification after the rerun window: cortex-embed
8091 = 200, cortex-chat 18098 = 200, container Glimmer
8095 = 200, restart policy unless-stopped, phase lock
free, final VRAM 25,706,979,328 B, port 8080 left down as
found. Witness max busy 100 percent: VERIFIED_GPU_EXECUTION.
Raw record: ~/gpu-windows-2026-11-29/ on ubuntu-server
(window1_status.txt, out1/, witness1.log,
restore-verify1.txt; the stopped attempt's logs were
overwritten by the rerun in out1/ - its timing log is
quoted in the diagnosis above from the first read).
