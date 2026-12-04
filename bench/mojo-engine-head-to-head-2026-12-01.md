# Mojo engine head-to-head baseline, 2026-12-01

The baseline the beat-it campaign is measured against. Full
report with shapes, method, and window discipline:
inference-lab, `gpu/rx-7900-xtx-gfx1100/models/glimmer-30b/head-to-head-baseline-2026-12-01.md`
(commit 42c3f42). Raw artifacts: `~/gpu-h2h-window-2026-12-01/`
on ubuntu-server. Engine tree staged at 60a722d (code identical
to 3f05575); golden gate passed before the engine arms
(TEACHER_FORCED_GPU 8/8, GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1).

## The table (medians of 3)

Llama arms: one fixed prompt (433 tokens as tokenized), 256
free-running tokens, temperature 0, server timings. Engine arms:
the engine's filed proof harnesses at matching token counts
(no free-prompt bench surface exists yet; that is the queued
spot-check lane's limitation, stated in the full report).

| Arm | Prefill tok/s | Decode tok/s |
| :--- | ---: | ---: |
| E1 engine plain (timing harness) | 60.32 @512 [56.8..66.0] | 37.51 |
| L1 llama plain (production Vulkan) | 839.67 | 43.62 |
| L2 llama production + DFlash | 735.33 | 68.70 [61.89..70.65] |
| L4 llama b12857 + DFlash | 847.77 | 62.78 |
| L4b b12857, fold disabled | 849.33 | 62.73 |
| L3 fork container + DFlash | 931.92 | 62.80 |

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
