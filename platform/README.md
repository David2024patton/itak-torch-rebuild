# Torch Platform (Go)

The Go half of the iTaK Torch rebuild, kept as the proven reference
platform (paused parity line). When it served, Go owned the
platform: API, scheduling, caches, and engine supervision, and the
Rust engine owned the hot token loop; the two met at one seam,
`internal/engine.Client`, over a Unix socket with an NDJSON control
protocol (six ops: hello, ping, debug, generate, embed,
chat_template). Since 2026-11-08
the serving path is the Mojo engine and its own HTTP API (see
ARCHITECTURE.md); this tree is not the live serving system.

This platform is built clean from the old platform's audit lessons:
interfaces and wiring are real, the engine sits behind the client
interface, and nothing fakes success. An unconfigured engine answers
with a named `engine_unavailable` error. Generation and embeddings
over the socket were proven live on the real model file on
2026-10-30/31 (repo bench/t917-proof-2026-10-30.md; platform build
af21f92, engine build 819b1ae). Client changes landed after that
run (the G339 probe connection, the socket-trust dial,
poison-on-desync) are covered by unit tests against fake engines,
not by a new live proof. Serving the pair end to end at that time
is documented in the repo's SERVING.md.

## Module map (the grid)

| Module | Job |
| --- | --- |
| `cmd/torchd` | Daemon entrypoint: flags, env, signals, wiring |
| `internal/server` | HTTP routes, validation, SSE streaming, error mapping, generation caps |
| `internal/auth` | The one API-key middleware (constant-time, fails closed, repeated failures throttled per source) |
| `internal/engine` | Client interface, named errors, Unix-socket client (handshake, ping, debug self-report, streamed generate, embed, chat template) with bounded frame reads; the frame cap and the aggregate generation cap are compiled-in safety limits, named in the package, not operator-tunable |
| `internal/scheduler` | Priority-lane concurrency gate; lanes are server-side only, queue-capped, and provably drain |
| `internal/cache` | Exact-match response cache with TTL, an entry cap with expiry-first eviction, a purge janitor, and an injectable clock |
| `internal/chattemplate` | Renderer for the model's own GGUF chat template (a bounded Jinja subset), with render budgets so a hostile template refuses by name instead of hanging or blowing the stack; the render budgets are compiled-in safety limits, named in the package, not operator-tunable |
| `internal/supervisor` | Engine process lifecycle: start, health wait, restart within a budget, an allowlisted child environment (PATH plus ITAK_ENGINE_* only) |
| `internal/diag` | Diagnostics registry behind `/debug` (debugging from birth) |

## Run

```sh
export TORCH_API_KEY='your-key-here'
go run ./cmd/torchd                      # 127.0.0.1:8091, no engine
go run ./cmd/torchd -engine-socket /run/torch/engine.sock -models glimmer
```

For a reference run, with `-engine-socket`, start the Rust engine
first (see the repo's SERVING.md), or let torchd supervise it with
`-engine-bin` and `-engine-model`. The daemon logs whether the
engine connected, and
`/healthz` reports a coarse state either way.

The daemon refuses to start without `TORCH_API_KEY` (minimum 16
characters) unless `TORCH_ALLOW_NO_AUTH=1` is set deliberately. The
bind is loopback by default; widening it is an explicit `-addr`
decision. The operator serving limits (generation cap, deadline,
body size, timeouts, queue and cache caps) are flags with the
defaults recorded in `torchd -h`. Three safety limits are not
flags: the engine frame cap and aggregate generation cap
(`internal/engine`) and the chattemplate render budgets
(`internal/chattemplate`) are compiled-in, named in their
packages, and not operator-tunable.

## Configuration

Every knob the platform has lives here: the flags `cmd/torchd`
defines, the environment variables the platform itself reads,
the variables it forwards to the engine child, and the
compiled-in caps that are deliberately not knobs.

Flags (defaults as recorded in `torchd -h`):

| Flag | Default | What it sets |
| --- | --- | --- |
| `-addr` | `127.0.0.1:8091` | Listen address (default loopback only) |
| `-engine-socket` | none | Path to the Rust engine unix socket; empty = no engine configured |
| `-engine-bin` | none | Path to the itak-engine binary to supervise; set with `-engine-model` |
| `-engine-model` | none | GGUF file the supervised engine loads |
| `-engine-name` | none | Model name the supervised engine serves; empty = the file's own name |
| `-engine-max-restarts` | 5 | Supervised engine: restarts allowed inside the restart window before the engine stays down |
| `-engine-restart-window` | 5m | Supervised engine: restart budget window |
| `-engine-slots` | 1 | Supervised engine: concurrent generations |
| `-engine-max-queued` | 8 | Supervised engine: generations that may wait for a slot before refusing as `engine_busy` |
| `-models` | `glimmer` | Comma-separated model ids advertised on `/v1/models` |
| `-max-concurrent` | 4 | Maximum simultaneous engine jobs |
| `-cache-ttl` | 5m | Response cache TTL; 0 disables caching |
| `-max-tokens` | 8192 | Maximum `max_tokens` one chat request may ask for; requests past the cap are refused by name |
| `-generation-timeout` | 1h | Per-generation wall-clock deadline |
| `-max-body-bytes` | 1 MiB | Maximum request body size in bytes |
| `-read-header-timeout` | 10s | How long a client may take to send request headers |
| `-idle-timeout` | 90s | How long an idle keep-alive connection is held open |
| `-max-waiters-per-lane` | 128 | Maximum requests queued in each scheduler lane; past the cap a request is refused as `engine_busy` |
| `-cache-max-entries` | 1024 | Maximum response cache entries; past the cap the soonest to expire are evicted |
| `-cache-purge-interval` | 1m | How often the response cache janitor purges expired entries |

Environment variables the platform reads:

| Variable | Read by | Effect |
| --- | --- | --- |
| `TORCH_API_KEY` | `cmd/torchd` | The API key clients must present (minimum 16 characters) |
| `TORCH_ALLOW_NO_AUTH` | `cmd/torchd` | Set to `1` to start deliberately without an API key |
| `TORCH_LOG_LEVEL` | `cmd/torchd` | Log level for the platform's structured logs |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `internal/diag` | Where the telemetry mirror exports; unset = telemetry off |

Forwarded, not read: the supervisor builds the engine child's
environment from an allowlist of `PATH` plus every
`ITAK_ENGINE_*` variable, so engine-side settings (for example
`ITAK_ENGINE_MAX_FRAME_BYTES`) reach the engine without the
platform reading their values, and platform secrets such as
`TORCH_API_KEY` never enter the child's environment.

Compiled-in caps (named exceptions, not operator-tunable):

| Cap | Value | Where |
| --- | --- | --- |
| Frame body cap | 4 MiB | `internal/engine` (`maxFrameBytes`) |
| Aggregate generation cap | 16 MiB | `internal/engine` (`maxGenerationBytes`) |
| Macro call depth | 64 | `internal/chattemplate` (`maxMacroDepth`) |
| Expression depth | 512 | `internal/chattemplate` (`maxExprDepth`) |
| Render steps | 1,048,576 | `internal/chattemplate` (`maxRenderSteps`) |
| Render output | 16 MiB | `internal/chattemplate` (`maxRenderOutput`) |
| tojson nesting depth | 512 | `internal/chattemplate` (`maxJSONDepth`) |
| tojson indent | 8 | `internal/chattemplate` (`maxToJSONIndent`) |
| Auth throttle | 3 failures, then 200 ms per failure up to 2 s; sources expire after 10 idle minutes; at most 1024 sources tracked | `internal/auth` |
| Supervisor stderr line cap | 1 MiB per line | `internal/supervisor` (`stderrLineCap`) |

## Routes

| Route | Auth | Notes |
| --- | --- | --- |
| `GET /healthz` | no | Coarse state only: `ok`, `unavailable`, or `down`. Engine error detail stays behind the authenticated `/debug` |
| `GET /v1/models` | yes | Configured model list |
| `POST /v1/chat/completions` | yes | Validated; scheduler-gated; cached when not streaming; SSE with `stream: true`. A silent mid-stream engine death ends with a named error frame, never a clean `[DONE]` |
| `POST /v1/embeddings` | yes | String or string-array input; mean-pooled token embeddings from the engine, L2-normalized by the engine and served verbatim by the platform (the platform validates vector count, dimension, and finiteness only) |
| `GET /debug` | yes | Diag counters, scheduler depths, cache stats, engine self-report when the client offers one |

## Gates

```sh
go build ./...
go vet ./...
go test ./...
govulncheck ./...
golangci-lint run ./...   # config: .golangci.yml, must run clean
```

Every module ships with unit tests and structured `slog` diagnostics;
the scheduler drain tests and cache TTL tests encode the old platform's
two nastiest lessons as regressions that cannot come back silently.
