# Q6_K down-projection GEMV r2: the two-row, shared-scale VDR variant (2026-12-03)

Critic panel cycle 1, group L172. Filed by the fix1-q6k
lane (branch lane/fix1-q6k, built on the frozen tree
dcb07789; landing serialized by the parent chat).

## The order for this lane

Critic 5 (SPEED-AND-REFERENCE), finding F1: the
production Q6_K VDR GEMV (`q6k_gemv_kernel_vdr`, one
row per workgroup) re-fetches sub-block scales as
per-thread global byte loads in the inner loop
(`signed_scale` in `mojo-engine/src/kernels/q6k_gemv.mojo`)
and runs at 699 to 722 GB/s, 73 to 75 percent of the
card's roughly 960 GB/s wire, while being the largest
single decode stage (151 to 156 us per layer, wave 9
and wave 11 filings). The prescription: a 2-row
variant in the wave-11 pattern (the Q5_K sibling's
2-row tile gained +18 percent and stayed bit-identical),
with per-super-block cooperative shared-memory staging
of the block's 16 int8 scales and the f16 super-scale
once per row, activation quads loaded once serving
both rows, and per-row accumulation order unchanged,
so the variant is a bit-identical candidate. Reference:
ggml's Vulkan Q6_K shader (txt-archive,
`ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp.txt`,
shared scale staging with multi-row accumulation);
in-tree reference: the wgpu-compute K2 shipped shape
at 831.9 GB/s.

David's switches rule governs the landing shape: the
variant ships behind a new settings knob, default off,
and promotion is a separate gate call. The ledger's
proof bar: golden tokens exact and the fingerprint
pair unchanged with the knob off; with the knob on,
the Q6_K GEMV's share of the wire rises toward the
wire bound with golden still exact; both readings
filed. This filing is that record.

## What was built

Five commits, one feature each:

1. `kernels/q6k_gemv_r2.mojo` (new module beside the
   standing kernel, per the modularity law):
   `q6k_gemv_kernel_vdr_r2`. One workgroup serves a
   row pair; before each super-block's math, the
   workgroup cooperatively stages both rows' 16 signed
   scales (as the exact f32 values the standing kernel
   computes per use) and both super-scales into shared
   memory, one global read per value instead of one
   per owning thread per use; activation quads are
   loaded once and feed both rows' four stream
   segments. Per-row arithmetic is the VDR kernel's
   own expression, term for term, so the output is
   bit-identical to the standing kernel by
   construction. Odd row counts never reach it (the
   launch site falls back; see 4). Host tests
   (`tests/test_q6k_r2_helpers.mojo`) prove the staging
   arithmetic: stage lanes cover the 16 scale slots
   exactly once, the staged slot index equals the
   element route for every owned element, and a
   two-block staging simulation reproduces every
   element's signed scale.
2. The knob: `MOJO_ENGINE_GEMV_Q6K_R2` in the kernels
   section of the settings registry (84 knobs: 54
   behavior, 30 memory; the registry's assertion
   surfaces updated to match), default off, classified
   BEHAVIOR. The knob at 0 is the named opt-out.
3. The dispatch row: variant `q6k_vdr_r2` seeded at
   decode.gemv / Q6_K / row / gfx1100 / b1 in the
   seeded table, identity claimed, cited to this
   filing. Unlike the wave-11 row it is NOT a
   promotion: `apply_dispatch` asks for the variant
   only when the VDR route stands AND the knob is on,
   so the default resolution is launch-for-launch the
   standing route and the knob-off fingerprint pair is
   the standing pair by construction. A measured-loser
   row vetoes the knob; a table with no r2 row leaves
   the operator's knob standing (the floor rule every
   variant obeys). Host tests cover the gate from
   every side (default off with no ask recorded, knob
   on with the hit recorded, explicit 0, no-VDR
   inertness, loser veto, feature-off pass-through).
4. The threading: `GpuGlimmerModel` carries
   `gemv_q6k_r2` as a defaulted trailing constructor
   flag; it flows through `gpu_layer_step_buf` /
   `gpu_layer_step_cfg` into `_proj_layer_buf` and
   `_gemv_u8_buf`, whose Q6_K branch launches the r2
   kernel at even row counts when the VDR route
   stands and the knob is on, falls back to the
   per-row VDR kernel at odd counts, and is otherwise
   the standing launch exactly. The diag line names
   `variant=vdr_r2` when the branch engages. Every
   runner construction that passes `eff.gemv_q5k_hoist`
   passes `eff.gemv_q6k_r2` in the same tail position
   (generate facade, gpu_run, gpu_phases, gpu_spec,
   gpu_lookup, serve generate_timed). The prefill
   batch path and the Q5_K output projection are
   untouched. Compile-proven for gfx1100 by
   `tests/gpu_spec_compile_gate.sh` on the lane tree.
5. The price instrument:
   `tests/server_proof_q6k_price.mojo` (wave-11
   instrument idiom; not a TestSuite file).

Telemetry and diagnostics ride the existing seams:
the knob resolves through dispatched_flags (whose
decisions the OTEL exporter already reports), the
launch decision prints through the layer diag line,
and nothing new phones anywhere.

## The proof pair (David's CPU-then-GPU rule)

Host side (CPU), on the lane tree:

- `test_q6k_r2_helpers`: 4/4 (staging arithmetic and
  the CPU twin's acceptance of the fixture shape).
- `test_q6k_cpu`: 2/2 (the CPU twin the parity
  argument stands on).
- `test_config_settings`: 10/10 (registry at 84).
- `test_dispatch`: 66/66 (including the six-position
  knob-gate test).
- `tests/gpu_spec_compile_gate.sh`: PASS (probe
  sidecars 4/3/1/1 intact; full runner build for
  gfx1100), so the r2 kernel and the whole threaded
  chain compile for the card target.
- Full piecewise host suite: see the totals at the
  end of this filing.

Card side (GPU), card window 2026-12-03 on
ubuntu-server (RX 7900 XTX), lane head 47f1fc40
staged by git archive, sha256-verified (kernel,
dispatch table, config, instrument, timing overlay);
golden gate before any timing leg; tenants drained
and restored per the runbook (see Restore, below).

### The instrument, at the down-projection shape

Shape: rows 6,656, cols 19,968; 78 Q6_K super-blocks
per row; 109,025,280 bytes of synthetic Q6_K (index-hash
payload and scale bytes, f16 super-scale 0.0625 per
block). Median of 13 reps at 200 launches per rep.

| arm    | us/launch | GB/s  | share of stream |
|--------|-----------|-------|-----------------|
| stream | 122.67    | 888.81| 100% (ceiling)  |
| vdr (standing) | 154.88 | 703.96 | 79.2%     |
| base (tuned)   | 139.15 | 783.54 | 88.2%     |
| w32            | 204.01 | 534.41 | 60.1%     |
| **r2**         | **130.13** | **837.85** | **94.3%** |

Output comparison against the VDR kernel, one shot,
element for element (Q6K_CMP): **r2: 0 mismatches,
max abs diff 0.0** (bit-identical, as constructed).
The tuned base and w32 arms differ from VDR (5,132
and 5,488 mismatches, max abs diff under 0.007):
expected, they accumulate in different orders, and
neither is the production route.

The standing kernel's 703.96 GB/s re-prices the
critic's 699 to 722 GB/s band from this lane's own
measurement, as ordered. The r2 variant runs
**+19.0 percent over the standing kernel** at the
stage the prescription named, at 94.3 percent of
what a pure streaming read of the same buffer
achieves on the same card in the same window, in
line with the in-tree K2 reference shape (831.9
GB/s).

### The whole model, knob off and knob on

Timing harness: the wave-8 timing13 lineage with the
current constructor tail appended (timing16 overlay,
staging-only, disclosed here as in the wave-11
filing). Each arm is a fresh process; the knob-off
arm reads back `gemv_q6k_r2 0`, the knob-on arm
(`MOJO_ENGINE_GEMV_Q6K_R2=1`) reads back 1.

Golden: TEACHER_FORCED_GPU 8/8 on the lane tree
before the legs; warm and decode phases print
golden_first8_match 1 on both arms; poison checks
pass (verdict OK on every phase).

Plain decode (tok/s, harness loop medians):

| stored depth | knob off | knob on | delta |
|--------------|----------|---------|-------|
| ~18 (golden prompt) | 38.04 | 38.47 | +1.1% |
| 512          | 26.52    | 26.92   | +1.5% |
| 2,048        | 21.13    | 21.35   | +1.0% |

Token streams are identical on every arm: the decode
phase prints [13796, 26, 1573, 373, 290, 2167,
26899, 1212, 6996, 310, 11698, 341] on both, and the
two depth phases print identical streams off and on.

Prefill (no-regression spots; prefill does not run
the decode GEMV route): 505.93 tok/s at 512 and
456.45 at 1,022 knob-off; 504.93 and 455.23 knob-on
(median rep times 1,014 ms and 2,245 ms). The hidden
fingerprints read the standing pair on BOTH arms,
every rep: **368.83943708986044 at 512 and
99.86595419794321 at 1,022**. The whole-model
fingerprint (Float64 hidden-row sum + argmax) is
identical on both arms; per-element bit-identity
is proven at the instrument (Q6K_CMP above: 0
mismatches, max abs diff 0.0), and whole-model
per-element identity was not measured. (Wording
narrowed at cycle 3, G022.)

### What the whole-model number does and does not say

The stage gained 19.0 percent; the whole model
gained 1.0 to 1.5 percent. Both numbers are the
lane's honest readings, and they are different
claims (the wave-11 lesson). The Q6_K GEMV runs at
the down projection (6,656 rows) and the V
projection (1,024 rows) of every layer, but a decode
step also pays the Q4_K and Q5_K GEMVs, attention at
depth, the head GEMV, and host crossings the r2
kernel does not touch. At the instrument's own
arithmetic, one down-projection launch falls from
154.9 to 130.1 us, and a whole step at depth 18
takes about 26.3 ms; the isolated stage saving does
not transfer one-for-one into the step
(the instrument prices back-to-back launches of one
kernel; the step interleaves the stage with the rest
of the layer), and the honest whole-model figure is
the measured 1.0 to 1.5 percent. The variant earns
its seeding on the stage price and the exactness
proof; it is not a whole-model speed claim.

## Restore

The window drained the four deploy-* llama
containers (glimmer 8095, critics 8092, judge 8093,
gpt-oss 8094; restart policies pinned to `no` first
where they were `unless-stopped`), the cortex chat
and embed containers (quiesce), and the host
embed llama-server on 8091 (killed by pid; its
cmdline was recorded at entry and it was relaunched
from /home/server exactly). The cortex core
containers were never stopped; port 8080 stayed down
as found, per David's standing order. Post-drain
VRAM read 33 MB. Restore verification (written by
the window driver): every tenant's /health at 200
(the judge read 503 at the 30-second check while its
27B model loaded and 200 on recheck), restart
policies back to `unless-stopped` (the judge's was
`no` as found and left `no`), final tenant set
identical to entry, phase lock FREE. A sibling lane's
window took the card next under the same lock, after
this window closed.

## Follow-ons named, not built

- Promotion of `q6k_vdr_r2` to default resolution
  (dropping the knob gate so the table resolves it
  the way the wave-11 row resolves) is David's gate
  call, priced and proven here and not taken.
- The tuner's `signature_of` carries no bit for
  `gemv_q6k_r2` (the same omission class critic 1
  filed as F4 for the upstream-attention flags):
  sweep combinations remain distinguishable through
  the registry-derived boolean forces, but duplicate
  detection cannot tell r2 combinations apart. The
  tuner lane's follow-on.
- The V projection (1,024 x 6,656) rides the same
  branch and the same kernel; the instrument priced
  the down shape the prescription named. A V-shape
  price is a cheap future leg if wanted.

## Host suite totals

Piecewise per-file run over the assembled test list
(96 files) on the final lane tree: **739 passed, 0
failed** by the piecewise counter (it reads each
file's final TestSuite summary line, so multi-suite
files report their last suite; the zero is the
load-bearing figure, and no file failed). The lane's
own additions inside that run: test_q6k_r2_helpers
4/4, test_dispatch 66/66 (re-run against the final
tree after the row's measured text was filled in),
test_config_settings 10/10, test_dispatch_pairing
2/2 with the new walker branch. Shell gates:
gpu_spec_compile_gate PASS, wmma_disasm_gate PASS,
test_list mechanism self-test PASS, wave_c verdict
extraction self-test PASS.
