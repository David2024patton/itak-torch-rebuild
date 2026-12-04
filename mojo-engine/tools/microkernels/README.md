# Microkernels: per-module micro test kernels

Whole-engine benchmarks answer "is it slower?" and nothing else. When a number moves, the old way was to guess which module did it. This harness is the measuring tool instead: one tiny hammer per suspect module, each timing only that module's own operation over planted inputs, so a slowdown is proven to a single module before anyone touches code. (David's order, 2026-12-04, from the SkatterBencher story: build measuring tools instead of guessing.)

The hammers time the engine's CPU twins on host. That is deliberate: the twin is the module's own host implementation, the same code the engine's fixture tests pin, so a twin regression is a module regression. Device execution is registered per module against the server proof that already isolates it, and reported CARD-OWED on host runs; the harness never invents a device number (the repo's hardware-claims rule).

## Modules (one job per file)

| File | Job |
| :--- | :--- |
| `textutil.mojo` | byte-level text helpers, number parsing, file IO |
| `log.mojo` | named log lines through the engine's diag seam (phase `microkernels`) |
| `mkconfig.mojo` | the harness's config: the switch, warmup/reps, tolerance, the named shape sets, as data |
| `plant.mojo` | planted input builders and the hand-computed expectations |
| `registry.mojo` | the kernel registry as data: name, module, unit, host/device kind, executor |
| `timing.mojo` | median-of-reps timing math, shared by every hammer |
| `hammers.mojo` | the GEMV, GEMM and dequant hammers |
| `steps.mojo` | the attention, KV append and sampler hammers |
| `compare.mojo` | the baseline file format and the regression comparison |
| `runner.mojo` | the driver: list, run, baseline, compare modes |
| `main.mojo` | the entry point |
| `run_host.sh` | run mode with the switch set and a clean environment |
| `run_microkernel_tests.sh` | the harness's own test suite |
| `test_microkernels.mojo` | the harness's proofs (15 tests) |
| `baseline.txt` | the filed host baseline (authoring VM, CPU only; re-file per machine class) |

## The switch

`MOJO_ENGINE_MICRO_KERNELS` (default off) gates run, baseline and compare. A launch without it refuses by name (`microkernels_not_enabled`); list mode is never gated. The switch is read through the engine's own EnvView seam (settings file under environment) and parsed by the engine's own strict 0/1 parser.

It lives in the tool's own config, not the engine registry, on purpose: the registry is the inventory of values the engine reads while it runs, and nothing in the engine reads this one. The tuner, a much larger tool, carries no engine knob either. An engine knob no engine code consumes would be a registry entry that lies, so the engine registry delta of this module is exactly zero.

## The registry

Host hammers (CPU twins, planted inputs, fixed shapes from `mkconfig`):

- GEMV: `gemv_f32` (f32_gemv_cpu), `gemv_q4k` (k1_gemv_cpu), `gemv_q5k`, `gemv_q6k` — GB/s of weight bytes.
- GEMM: `gemm_f32`, `gemm_q4k` — Gop/s.
- Dequant: `dequant_f16`, `dequant_q8_0`, `dequant_q4_0`, `dequant_q2_k`, `dequant_q3_k`, `dequant_iq4_nl` — GB/s of stored bytes. The K families' decode lives inside their GEMV twins, so the GEMV hammers cover it.
- `attention_step` (attention_cpu, one decode step) — steps/s. `kv_append` (KvCache.append) — ops/s. `sampler_step` (sampler_distribution over the planted vocab; bench shape uses Glimmer's real 202,048) — ops/s.

Device rows (registered, CARD-OWED on host): `gemv_device` (tests/server_proof_head_price11.mojo), `gemm_device` (tests/server_proof_gemm.mojo), `attention_device` (tests/server_proof_attention_gqa.mojo), `kv_append_device` (tests/server_proof_kv_append_batch.mojo).

## Runs

```bash
bash tools/microkernels/run_microkernel_tests.sh   # the harness's own suite
bash tools/microkernels/run_host.sh                # bench shapes, one line per kernel
bash tools/microkernels/run_host.sh --shape unit   # the tiny test shapes
```

Direct modes (from the mojo-engine directory, switch set):

```bash
MOJO_ENGINE_MICRO_KERNELS=1 pixi run mojo run -I src -I tools \
    tools/microkernels/main.mojo list
MOJO_ENGINE_MICRO_KERNELS=1 pixi run mojo run -I src -I tools \
    tools/microkernels/main.mojo baseline --shape bench
MOJO_ENGINE_MICRO_KERNELS=1 pixi run mojo run -I src -I tools \
    tools/microkernels/main.mojo compare --shape bench
```

Every measured line carries the kernel's checksum (the planted output's sum), so a filed run shows the math actually ran. Compare exits nonzero when any kernel regresses past the tolerance (default 10 percent), is missing, or changed shape, and the verdict line names the module. The harness measures and names; it never promotes, never changes a default, and never grants a gate exception.

## Shelf check

Per docs/RULES.md ("check the shelf before building"): the take-shelf (~/workspace/google-org-harvest/USE-IT.md) was read first. It holds no Mojo in-tree micro-benchmark harness (its nearest entry, XNNPACK, is a C operator library to benchmark against, not a harness for timing this engine's own modules). The design therefore follows the in-tree shelf: the tuner's layout, the diag seam, and the engine's own CPU twins.
