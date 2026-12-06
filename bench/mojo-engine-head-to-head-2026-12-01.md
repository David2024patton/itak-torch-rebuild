# Mojo engine head-to-head baseline, 2026-12-01

The baseline the beat-it campaign is measured against. Full
report with shapes, method, and window discipline:
inference-lab, `gpu/rx-7900-xtx-gfx1100/models/glimmer-30b/head-to-head-baseline-2026-12-01.md`
(commit 42c3f42). Raw artifacts: `~/gpu-h2h-window-2026-12-01/`
on ubuntu-server. Engine tree staged at 60a722d (code identical
to 3f05575); golden gate passed before the engine arms
(TEACHER_FORCED_GPU 8/8, GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1).

## The table (medians of 3)

Llama arms: one fixed prompt (433 tokens as tokenized), 256 free-running tokens, temperature 0, server timings; llama prefill figures are therefore at 433 prompt tokens. Engine arms: the engine's filed proof harnesses at 512 and 1,022 tokens for prefill and the timing harness's decode loop for decode; the prefill shapes do NOT match the llama prompt shape, and the table's prefill columns must be read with that difference.

| Arm | Prefill tok/s (shape) | Decode tok/s |
| :--- | ---: | ---: |
| E1 engine plain (timing harness) | 60.32 @512 [56.8..66.0] | 37.51 |
| L1 llama plain (production Vulkan) | 839.67 @433 | 43.62 |
| L2 llama production + DFlash | 735.33 @433 | 68.70 [61.89..70.65] |
| L4 llama b12857 + DFlash | 847.77 @433 | 62.78 |
| L4b b12857, fold disabled | 849.33 @433 | 62.73 |
| L3 fork container + DFlash | 931.92 @433 | 62.80 |

Llama prefill figures are server timings at the 433-token prompt, NOT pp512; the record's pp512 figure is llama-bench 995.99 ± 2.39 (bench/baseline-session-2026-11-06.md leg 1(a)).

E2, engine draft on the runner proof shape (golden prompt,
context 4096, 16 tokens, SPEC_VERIFY_MIN_T=1): GENERATE_MS
5,542 / 5,577 / 5,543 (median 5,543) = 2.89 tok/s effective,
11 rounds, 22 proposed, 4 accepted (0.182), about 504 ms per
round. The same runner plain on the same shape: 834 ms per
16 tokens. The spec path is not in the race yet; the resident
verify forward is the named work.

## What the campaign is chasing, in order

1. Plain decode: 37.51 vs llama plain 43.62 (14% gap) at the
   same model and card. The bandwidth ceiling for this file on
   this card is about 57 tok/s; both engines are under it.
2. Draft decode on real text: llama's three builds cluster at
   62.7 to 68.7 because acceptance on neutral text is 0.32 to
   0.41. The filed 114.94 / 127.31 are bench-shape numbers at
   0.969 acceptance and do not reproduce on free text; they
   stand in the record at their shape, and the stretch bar for
   this campaign is the in-window L2/L3 class, about 63 to 69,
   until a bench-shape rematch is run.
3. Prefill: 60.32 vs 735 to 932. The widest gap in the table.

## b12857 verdict (from the full report)

The PR #30190 verify-token/GQA fold does not engage for
Glimmer: the source gate needs block_rows >= 2 * gqa_ratio
(32 for Glimmer's group 16) and this card's coopmat1 path
gives 16; the fold on/off A/B (L4 vs L4b) is identical within
noise. b12857 still buys +15.3% prefill over the production-plus-DFlash arm (L4 847.77 vs L2 735.33) at identical flags; against plain production (L1 839.67) the gain is +1.0%. The pinned v17 fork (894b3f5)
contains no such fold; its own GQA-6 fold arrived at r376,
outside the pin.

## Shapes and method (copied from the full report, so this filing stands alone)

Reproduced verbatim from inference-lab, `gpu/rx-7900-xtx-gfx1100/models/glimmer-30b/head-to-head-baseline-2026-12-01.md` (commit 42c3f42).

## Shapes, stated exactly

- **Model, every arm:** `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`,
  16,756,683,904 B, sha256
  `4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e`,
  plus `dflash-Muse-Glimmer-30B-Q4_K_M.gguf` where an arm drafts
  and `mmproj-Muse-Glimmer-30B-Q4_K_M.gguf` where the production
  shape loads it. Glimmer geometry from the GGUF header: 52 layers,
  hidden 6656, 32 query heads, 2 KV heads (GQA group 16), head
  size 128, sliding window 2048, native context 131,072.
- **Llama arms (L1, L2, L3, L4, L4b):** `llama-server` on bench
  port 18231, `/completion` with one fixed prompt text (below),
  temperature 0, seed 42, `ignore_eos: true`, `cache_prompt:
  false`, `n_predict: 256`. One warmup completion, then 3 measured
  runs; the table reports medians of the server `timings` fields,
  with the run spread. The prompt tokenized to **433 tokens** on
  every arm (measured by each server's own `/tokenize` path through
  the timings' `prompt_n`, identical on all 15 measured runs). The
  fixed prompt text is the bench-procedure paragraph written by
  the window driver; it is preserved verbatim in the raw artifacts
  (`~/gpu-h2h-window-2026-12-01/prompt.txt` on the server).
- **Engine arms (E1, E2):** the engine has no free-prompt bench
  surface, so its arms use the engine's own filed proof harnesses
  at the matching token counts, on the staged tree at
  mojo-max-engine `60a722d` (code identical to `3f05575`; the two
  commits between are docs). E1 is the windows timing harness
  (timing5 variant, the dispatch-default window's construction):
  decode loop median over its standard step set, prefill at 512
  tokens, 3 reps, median filed. E2 is the runner's DFlash device
  spec proof shape (the window-5 method): fixed golden prompt
  "The capital of France is", context 4096, 16 generated tokens,
  `SPEC_DFLASH=1`, `SPEC_VERIFY_MIN_T=1`, 3 runs. This asymmetry
  is a fact of the current surfaces, and it is the same limitation
  the queued DFlash spot-check lane exists to remove.
- **Golden gate before the engine arms:** teacher-forced
  `TEACHER_FORCED_GPU 8/8`; E1 and E2 both print
  `GOLDEN_FIRST8_MATCH 1` and `TEXT_STRICT_OK 1` against
  [13796, 26, 1573, 373, 290, 2167, 26899, 1212].


## Window discipline

One window, phase lock held for every GPU step, runbook drain
(drained VRAM 33,247,232 B), witness at 0.5 s throughout (1,115
samples, max busy 100%, VERIFIED_GPU_EXECUTION; the power sensor
read empty as always and is recorded as unreadable). The niced
CPU translator probe running on the host was never touched.
Restore verified at the end: cortex-embed 8091 = 200, cortex
chat 18098 = 200, deploy-glimmer-llama-1 = 200 on its container
address (8095), restart policy back to `unless-stopped`, final
VRAM 25,706,729,472 B (as-found 25,706,786,816 B), phase lock
free. Port 8080 was down as found under David's standing
keep-down order, was never started, and stays down.

Raw artifacts (driver, status log, witness log, per-arm server
logs and timing JSONs, engine logs): `~/gpu-h2h-window-2026-12-01/`
on ubuntu-server.
