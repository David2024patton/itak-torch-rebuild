# mojo-engine

The from-scratch Mojo/MAX inference engine, started 2026-11-07
on the `mojo-max-engine` branch. It pauses the Rust engine and
the Go platform (both stay on `main`, proven, as the reference
this engine must match) and rebuilds the engine piece by piece
in Mojo, on the MAX runtime. Design, build order, and the
parity and speed laws: [DESIGN.md](DESIGN.md).

## Setup

The toolchain is pinned by `pixi.toml` (Mojo 1.2.0, MAX 26.7,
the exact versions proved on the RX 7900 XTX by
`bench/mojo-kernel-test-2026-11-07.md`):

```sh
cd mojo-engine
pixi install
```

## Run

Two runners, both under `src/runner/`:

```sh
# one-shot generation (the bench and proof entry point)
MOJO_ENGINE_GPU=1 mojo run -I src src/runner/generate_main.mojo

# the Mojo-only HTTP API (chat completions, models, stats,
# history, MCP bridge; see the header of serve_main.mojo)
MOJO_ENGINE_GPU=1 mojo run -I src src/runner/serve_main.mojo
```

`MOJO_ENGINE_GPU` selects the device model: set to any value
other than "" and "0", the runners build the GPU model; unset
or "0", they build the CPU model. Both runners load the same
configuration: the settings package in `src/config/` layers an
editable `engine-settings.txt` under the environment (default
< file < env), and every knob is named in the registry there
(123 knobs at the current tree). The foundation entry point
still exists for smoke checks: `pixi run engine` runs
`src/main.mojo` (hello + config load).

## Test

```sh
pixi run test          # tests/run_tests.sh: mojo test, both seam modes
```

The suite covers config (defaults, env override, named
refusals), the diag seam (on fires, off silent, "0" does not
enable), and a CPU fixture test of the K1 kernel module on
synthetic Q4_K data with its own in-test reference. The real
Glimmer fixture runs on the server through the GPU path; see
`bench/mojo-engine-foundation-2026-11-07.md` for the foundation
proof and which fixture each half used.

## Layout

- `src/main.mojo` - foundation entry point (hello, config,
  clean refusals)
- `src/runner/` - the two runners: `generate_main.mojo`
  (one-shot generation) and `serve_main.mojo` (the HTTP API
  accept loop), each split into per-phase modules under
  `generate/` and `serve/`
- `src/config/` - the settings package: one file per knob
  family, the editable settings file layer, the paths
  switchboard, and the effective-config record
- `src/gguf/` - the landed GGUF loader: header, metadata,
  tensor directory, and the dequantizing readers
- `src/kernels/` - the GEMV/GEMM kernel families and the IQ
  decoders, each with its CPU twin
- `src/attention/` - the attention routes: f32, split-dot,
  upstream BF16, and the shared scoring core
- `src/kv/` - the KV cache: f32, bf16, f16, and fp8 storage
  routes behind the cache-dtype switch
- `src/model/` - the model assembly: CPU model, GPU model,
  layer steps, and the load plan
- `src/gpu/` - the device layer: buffers, residency, and the
  device KV caches
- `src/sampler/` - sampling: greedy, temperature, top-k,
  top-p, and the seeded draws
- `src/serve/` - the serve layer the API runner dispatches
  through
- `src/telemetry/` - the OpenTelemetry exporter (our own
  collector only) and the diag seam in `src/diag.mojo`
- `tests/` - the test suite and its runner
