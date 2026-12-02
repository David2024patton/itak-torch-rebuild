# OTEL exporter: the engine's events reach our collector (2026-12-02)

Waves 7 through 12 each filed the same named gap: the
engine has no OpenTelemetry exporter. Every verdict,
refusal, and timing routes through the diag seam
(src/diag.mojo) as text lines and stops there, visible
only to whoever is watching that process's stdout. This
lane closes the gap: a new module, src/telemetry/,
turns the engine's own events into OTLP spans and posts
them to our collector, so breaks (refusals, errors, slow
stages) are visible on our platform as they happen.

Standing env for engine runs on the server (the same
block every engine run on ubuntu-server carries):

    MODULAR_TELEMETRY_ENABLED=0
    MAX_SERVE_DISABLE_TELEMETRY=1
    OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318

Vendor telemetry stays off; the engine's own telemetry
goes to our collector only, per the 2026-12-01 rule.

## The module

src/telemetry/, one job per file:

- span.mojo: the span model and the OTLP/JSON encoding
  (span ids, trace ids, attribute values, the export
  request envelope), plus the wall clock and the model
  path hash. The JSON shape comes from the public
  OpenTelemetry specification (the OTLP/HTTP protocol
  document at opentelemetry.io); no upstream code text
  was used or copied.
- http.mojo: the transport. A minimal HTTP/1.1 POST
  over a libc socket, in the serve/socket.mojo idiom,
  with send and receive timeouts and a capped response
  read. It never raises: every failure returns a named
  reason.
- exporter.mojo: the sink and the event builders. The
  sink batches spans (cap 32, a settings-free constant
  of the transport, named TELEMETRY_BATCH_MAX_SPANS)
  and flushes on demand; the builders turn the runner
  events into spans.
- __init__.mojo: the thin public seam, the house shape.

Design constraint that shaped the module: Mojo 1.2.0
has no mutable module globals (compiler-verified in
this lane: "global variables are not supported"). A
registry-style tap hidden inside diag.mojo is therefore
impossible without forking the seam's signature across
every caller. The sink is instead a struct the runners
own and thread explicitly, the same pattern as
GpuRuntime and ServeState, and the builders are called
at the same choke points where the diag events
originate: config load, dispatch resolution, model
load, generate completion, spec verdicts, refusals.
The diag seam stays the single throat for text; the
telemetry sink is the second throat for spans, fed
from the same points, never a forked event source.

## The knob

MOJO_ENGINE_OTEL_ENDPOINT, registered in
src/config/settings.mojo like every other knob, with
its own config module (src/config/telemetry.mojo) and
its own settings-file section, [telemetry]. Empty (the
default) means disabled: the sink holds nothing and
every call is a no-op. Non-empty is the collector base
URL; the exporter appends /v1/traces.

Class: MEMORY (restart-only). The sink is constructed
once at process start and holds its endpoint, trace id,
and batch for the process's life; no live rebind
exists, so a live change could not take effect. That
is the same reasoning that puts SERVE_HOST and
SERVE_PORT in the memory class. The effective-config
record shows the knob with its source like every other
(verified in the start span below: source env).

The parser refuses by name at load: a value that is
not an http:// or https:// URL with a non-empty host
and no whitespace fails as mojo_engine_config naming
MOJO_ENGINE_OTEL_ENDPOINT. A set-but-empty value is
the disabled state spelled out, not a malformed URL.

## The event set as built

- engine.start: at runner start, after config load.
  Attributes: engine version (resource), model path
  hash, model context length, knob totals and per-source
  counts (default / file / env), the endpoint's own
  source, the settings file path.
- dispatch.resolve: after dispatched_flags resolves.
  Attributes: decision, hit, miss, and loser counts,
  the tuned flag; one span event per decision carrying
  variant, hit, loser, citation, and alarm.
- model.load: where each arm prints LOAD_MS.
  Attributes: route, load milliseconds, model layers,
  hidden size, vocab; the GPU spec arms add the load
  plan figures (weights, KV, draft, total, and budget
  bytes, plan context length, draft cache capacity,
  yields) taken from the same LoadPlan emit_plan prints.
  The plain GPU arm's span carries route and time only;
  its plan is built inside the phased constructions and
  is not in scope at the print point (named limit).
- generate.complete: in _report_results, shared by all
  arms. Attributes: route, prompt tokens, tokens out,
  generate milliseconds, computed tok/s, the golden
  first-8 match flag, sampler mode.
- spec.verdict: in each spec arm, from session.stats:
  rounds, proposed, accepted, acceptance rate.
- engine.refusal: status code 2, the full error text.
  Two paths: refusals raised after the sink exists in
  the serve loop (connection and settings-reload
  refusals, flushed immediately), and a one-shot path
  for refusals that escape a runner's run() (config
  load, model open, named arm refusals): main()'s catch
  builds a throwaway sink from the RAW ENV endpoint and
  posts the refusal before printing REFUSAL and exiting
  2, so the break reaches the collector even when the
  config that would name the endpoint is what refused.
- serve.request: per accepted connection in the serve
  loop: method, path, response bytes. (Token counts
  live inside serve's dispatch and its own run history,
  not at the accept loop; tapping them is a named
  follow-on, not built here.)

Identity on every span: the resource carries
service.name, service.version (the engine version),
the telemetry SDK name, and the build SHA when the
config carries one. The model is identified by
fnv1a64_hex of its path, never the raw path: the path
is David's own and harmless today, but spans land on a
shared platform and the hash is the durable habit.
One trace id per process; spans are instantaneous
(start equals end) with durations as attributes.

Correlation id: there is no request correlation id at
the runner layer today. The per-request salt exists
only inside src/kv/prefix.mojo and never escapes it
(and the salt itself must never be emitted). Spans
therefore carry the per-process trace id, and serve
request spans carry method and path. A salt-derived
correlation id needs a seam decision in the kv module;
named here as a gap, not silently skipped.

## Failure discipline

Telemetry never breaks inference. post_json never
raises; a failed post drops the batch, counts it in
dropped_spans, and emits a diag line
(telemetry.batch_dropped with the named reason and the
running drop total). No retries. Timeouts are 2000 ms
on connect, send, and receive, so a hung collector
costs a flush at most that, once, off the request path
(generate and serve flush at event boundaries, never
inside a token step). https endpoints parse at config
load but every POST drops by name
telemetry_http_tls_unsupported: the transport is plain
HTTP to our own collector on our own hosts in this
lane; TLS is a named follow-on. Hosts must be dotted
quads or localhost; the transport has no resolver, and
other names drop by name telemetry_http_bad_endpoint.

The module ships its own diag lines from birth, phase
"telemetry": exporter_started, exporter_disabled,
batch_flushed (span count, HTTP status), batch_dropped
(span count, reason, status, drop total).

## Proofs

Host suite: 607 tests pass, 0 fail (592 at the wave 9
head plus 15 new: 11 in tests/test_telemetry.mojo, 4 in
tests/test_config_telemetry.mojo), the test-list
self-test passes with the new telemetry module wired,
the GPU spec compile gate passes (generate_main builds
through the host chain), and every config probe passes,
including the new probe_config_telemetry.sh (defaults
empty, env override, scheme-less and ftp refusals
naming the env var). serve_main and generate_main both
build clean on the server (26 s and comparable). One
suite run failed the settings probe leg A on this VM;
reproduced standalone it passes, and the failure mode
was the VM's 512 MB /tmp tmpfs exhausting mid-run (the
probe's env -i strips the TMPDIR redirect), not a code
path: recorded here rather than hidden.

Unit proofs include the refusal-to-fail property: a
sink pointed at 127.0.0.1:1 (instant refusal) drops
every batch, counts the drops, and never raises; the
disabled sink records nothing and its flush is a no-op;
batching auto-flushes at the 32-span cap; span JSON
matches the OTLP shape (integer attribute values as
JSON strings, status code 2 with message on errors);
FNV-1a values match the published test vectors.

Delivery proof (the only proof that counts): the lane
tree staged on ubuntu-server, runners built there, run
against the production collector (container otel-traces,
OTLP/HTTP on 127.0.0.1:4318, file exporter to
/home/server/otel-traces/data/telemetry.jsonl), CPU path
only, tenants untouched and verified healthy after
(health 200 on 8091 and 18098):

- Run A, MOJO_ENGINE_SAMPLE_TOP_P=1.5: config refusal.
  Read back: engine.refusal, status code 2, message
  "mojo_engine_config: MOJO_ENGINE_SAMPLE_TOP_P must be
  in (0, 1], got 1.5", origin generate_main.
- Run B, MOJO_ENGINE_MODEL_PATH pointing at a missing
  file: engine.start (endpoint source env, 72 knobs,
  path hash c4fc1296ba60b669 for the missing path's
  string), then engine.refusal with the gguf_io_error
  text, origin generate_main.
- Run C, the real Glimmer file, MOJO_ENGINE_DEBUG=1:
  the run's own diag lines show exporter_started and
  three batch_flushed spans=1 status=200 lines (start,
  dispatch, load; LOAD_MS 10251). Read back from the
  collector's file: engine.start (path hash
  5a4630e22c0a7d20, context 131072, 72 knobs, 71 from
  default, 1 from env), dispatch.resolve (24 decisions,
  24 hits, tuned true, 24 span events), model.load
  (route cpu, 10251 ms, 52 layers, hidden 6656, vocab
  202048: Glimmer's real geometry). The run was stopped
  after the load span landed; generate.complete is
  unit-proven and wired at the shared _report_results
  point but was not collector-proven in this lane (a
  full CPU generate is minutes per token on this host;
  named here, not glossed).

## Caveats and named gaps

- https endpoints drop by name at post time (no TLS in
  the transport yet).
- The one-shot refusal path reads the endpoint from the
  raw environment only: an endpoint set solely in the
  settings file cannot be honored for config-load
  refusals, because the file layer may be what refused.
- No runner-layer correlation id exists to carry (see
  above); serve spans carry method and path only, and
  serve's per-request token figures are not yet tapped.
- The plain GPU arm's model.load span lacks the plan
  figures (plan not in scope at its print point).
- Spans are instantaneous; durations ride as
  attributes. True parent-child span trees are a
  follow-on if the platform view ever needs them.

## Standing result

The OTEL gap named in waves 7 through 12 is closed:
the engine emits its starts, dispatch resolutions,
loads, completions, spec verdicts, and refusals as
OTLP spans to our own collector, disabled by default,
and a dead or absent collector costs the engine
nothing.

## Landing: rebase onto Beat-It waves 10 and 11 (2026-12-02)

The lane was built on the wave 9 head (192cafa) and
landed after waves 10 and 11, rebased onto wave 11's
head 9d9dabbdd5ae82243fc9cdeeed7973c501e062db. The
rebase conflicts were the predicted count surface,
reconciled to the true combined tree, no behavior
changed:

- Settings registry: 74 knobs total (49 behavior, 25
  memory). Wave 10's resident verify knob and wave
  11's GEMV_Q5K_HOIST joined behavior; this lane's
  OTEL_ENDPOINT is the 25th memory knob. The settings
  tests now assert the combined counts (74 specs, 75
  effective lines, knobs=74 in the summary).
- Relational map: waves 10 and 11 had taken wire ids
  W128 to W131, so this lane's three telemetry wires
  were renumbered W132, W133, W134. Combined totals:
  90 nodes (74 LIVE), 134 wires (117 live).

Host suite on the rebased tree: 615 tests run, 615
passed, 0 failed (84 test files), run_tests: PASS,
all config probes pass including
probe_config_telemetry.sh (600 on the wave 11 tree
plus this lane's 15).

Delivery re-proof (the rebase re-applied the runner
wiring over waves 10 and 11, so the proof was re-run):
the rebased tree staged at ~/otel-lane-stage2 on
ubuntu-server by git archive, both runners rebuilt
clean, runs A, B, and C repeated against the
production collector, read back from
/home/server/otel-traces/data/telemetry.jsonl:

- Run A (SAMPLE_TOP_P=1.5): engine.refusal, status 2,
  the identical named config message.
- Run B (missing model file): engine.start, then
  engine.refusal with the gguf_io_error text.
- Run C (real Glimmer, debug on): exporter_started
  plus three batch_flushed spans=1 status=200 diag
  lines; read back engine.start (path hash
  5a4630e22c0a7d20, context 131072, knobs_total 74),
  dispatch.resolve (26 decisions: the wave 9 tree's
  24 plus wave 10's residency site and wave 11's head
  row), model.load (route cpu, 8473 ms, 52 layers,
  hidden 6656, vocab 202048). Stopped after the load
  span landed, as in the original proof.

Tenants verified healthy after (health 200 on 8091
and 18098; port 8080 down, as it must stay).
