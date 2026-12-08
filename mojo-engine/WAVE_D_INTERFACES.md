# Wave D interfaces: the remaining module contracts

Status: contract record, written at cycle 3 (fix G314,
2026-12-06) from the modules' own sources, in the style of
WAVE_B_INTERFACES.md and WAVE_C_INTERFACES.md. Those two
files carry the kv, attention, model, and generate contracts
(Wave B) and the gpu and runner device seam (Wave C); the
spec module's contract is docs/specs/SPEC-itak-spec.md, and
the speedmon and reasons contracts are sections of
DESIGN.md. This file carries the nine src/ modules none of
those documents covered: dispatch, tokenizer, gguf, ops,
telemetry, sampler, config, serve, and kernels. With it,
every directory under mojo-engine/src/ has a contract
section. Where a contract here and the code disagree, the
code wins and this file is the defect.

## dispatch

Owns: the tuned-dispatch kernel variant table (Wave H3):
which kernel variant serves a call, keyed by (call site,
tensor type, shape class, arch, batch class), and the
application of the table's decisions to the effective
flags. Files, one job each (cycle-1 fix L166 split):
keys.mojo (names and the key, entry, and decision types),
resolution.mojo (DispatchTable), seeded.mojo (the seeded
and empty tables), flags.mojo (EffectiveFlags and the
flag-application seam), parser.mojo (the operator table
text format), prefill_asks.mojo (the prefill side's asks),
table.mojo (the facade re-exporting the whole surface).

Interface: a caller resolves its (site, type, shape, arch,
batch) key against the table and receives a decision: the
variant to run, or the standing route. apply_dispatch
folds the decisions into EffectiveFlags at load; the
seeded table is the default, and an operator table
(MOJO_ENGINE_DISPATCH_TABLE) replaces it wholesale.

Refusals: a miss is never silent. The decision carries a
named alarm (the miss or measured-loser alarm), emitted
through the diag seam on the dispatch phase; a
measured-loser row vetoes its variant by name in the
decisions. There is no default variant a miss can fall
into unnoticed.

Knobs: MOJO_ENGINE_DISPATCH_TABLE (the operator table),
and the variant gates the seeded rows consult, among them
MOJO_ENGINE_GEMV_Q6K_R2, MOJO_ENGINE_FUSE_QKV,
MOJO_ENGINE_FUSE_GATE_UP, and the
MOJO_ENGINE_PREFILL_DEQUANT_F16 family. The gates
themselves live in config/.

## tokenizer

Owns: tokenization for the engine: byte-level BPE and
SentencePiece BPE, selected by the model's own GGUF
metadata, mirroring the Rust reference in
crates/tokenizer/. Files: byte_level.mojo (the GPT-2 byte
alphabet and the UTF-8 codec), pretokenize.mojo (the
GPT-4o / llama4 scanner), spm.mojo (SentencePiece),
tokenizer.mojo (construction, encode, decode; the
semantics contract and the CONFORMANCE parity notes live
in its header), gguf_vocab.mojo (the permanent GGUF
loader route), unicode_tables.mojo (the generated Unicode
tables the scanner reads).

Interface: a Tokenizer is constructed from the GGUF
vocabulary (gguf_vocab route); encode(text) returns token
ids, decode(ids) returns text. The tokenizer family is
chosen from the file's own metadata, never from a flag.

Refusals, by name: tokenizer_duplicate_token,
tokenizer_empty_vocab, tokenizer_gguf_type_mismatch,
tokenizer_invalid_merge, tokenizer_invalid_token_id,
tokenizer_invalid_utf8, tokenizer_malformed_byte_token,
tokenizer_missing_byte_token,
tokenizer_missing_vocab_metadata,
tokenizer_scores_length_mismatch,
tokenizer_special_token_out_of_range,
tokenizer_token_type_length_mismatch,
tokenizer_undefined_token_type,
tokenizer_unencodable_symbol,
tokenizer_unsupported_model, tokenizer_unsupported_pre.

Knobs: the tokenizer knobs live in config/tokenizer.mojo
(MOJO_ENGINE_TOKENIZER_MERGE among them); the module
itself owns no switch.

## gguf

Owns: the model file loader: header, metadata, tensor
directory, and staged tensor reads. One file:
loader.mojo, whose header records the staged-read (not
mmap) rationale. The file layer only; the bridge that
serves tensors to the architecture lives in the model
modules.

Interface: load a GGUF file into its metadata and tensor
directory, then read tensors by name in stages. Coverage
is total or the load refuses: a tensor the directory
promises and the file does not deliver is a refusal, not
a zero fill.

Refusals, by name: gguf_bad_element_count,
gguf_bad_magic, gguf_chat_template_untrusted,
gguf_invalid_format, gguf_invalid_utf8, gguf_io_error,
gguf_length_overflow, gguf_metadata_type_mismatch,
gguf_missing_metadata, gguf_tensor_not_found,
gguf_tensor_out_of_bounds, gguf_tensor_zero_dimension,
gguf_trailing_audit_blind, gguf_trailing_bytes,
gguf_truncated, gguf_unknown_dtype,
gguf_unknown_metadata_type, gguf_unsupported_tensor_type,
gguf_unsupported_version.

Knobs: MOJO_ENGINE_GGUF_READ (the read route, in the
settings registry under [model]).

## ops

Owns: the elementwise and row ops, one module per op:
rms_norm, rope, swiglu, residual, softmax, final_logit,
embedding, and gpu_embedding (the device-resident
embedding gather). Lane A4, 2026-11-07.

Interface: pure row functions over Float32 rows (the CPU
twins every GPU route is parity-checked against), plus
the device gather for the resident embedding. Ops take
their shape from the caller and refuse a row that does
not match it; they keep no state between calls.

Refusals, by name: rms_norm_cpu_bad_shape,
rms_norm_plain_cpu_bad_shape, gpu_embedding_bad_shape.

Knobs: ops own no switches. The constants they read
(hidden width, head dim, RMS eps, RoPE base, logit scale
and softcap, vocab) are config values (the
MOJO_ENGINE_HIDDEN / MOJO_ENGINE_HEAD_DIM /
MOJO_ENGINE_RMS_EPS / MOJO_ENGINE_ROPE_BASE /
MOJO_ENGINE_LOGIT_SCALE / MOJO_ENGINE_LOGIT_SOFTCAP /
MOJO_ENGINE_VOCAB family), resolved by the config
package, never compiled in here.

## telemetry

Owns: the engine's OpenTelemetry exporter: spans for the
engine's own named events, posted as OTLP/HTTP JSON to
our own collector, never to a vendor cloud. Files:
span.mojo (what a span is: types, ids, the OTLP JSON
shape from the public specification), http.mojo (the one
POST the exporter ever makes, under a never-raises
failure discipline), exporter.mojo (the Telemetry sink
the runners thread to the event choke points).

Interface: the Telemetry sink receives spans at the
choke points; emit_span_oneshot and
report_refusal_oneshot serve callers that hold no sink
(early refusals among them). Batches are bounded by the
batch-cap knob and the POST is deadline bound by the
POST-timeout knob (cycle-4 fix C4-03: both were comptime
constants in exporter.mojo until this fix).

Refusals: none, by design. The exporter never raises: a
dead or absent endpoint drops spans and says so on the
diag seam (the one disabled-sink line), because telemetry
must never take the engine down with it.

Knobs: MOJO_ENGINE_OTEL_ENDPOINT (config/telemetry.mojo)
names the collector; unset means no export.
MOJO_ENGINE_TELEMETRY_BATCH_MAX_SPANS (default 32) caps
the batch, and MOJO_ENGINE_TELEMETRY_POST_TIMEOUT_MS
(default 2000) bounds the POST; both are threaded into
the sink at construction like the endpoint.

## sampler

Owns: the sampled family beside the greedy pick:
SamplerConfig and the seeded Sampler (the temperature /
top-k / top-p / min-p distribution, picking one token per
logits row) in sampler.mojo, and upstream_gpu.mojo, the
adoption lane's delegation to the upstream MAX sampler
in the compiled nn package (2026-12-01). The greedy pick
itself stays in generate.sampler, the Wave B home the
golden stream pins; this package grows the sampled
family beside it and reuses the spec wave's SpecRng and
distribution construction instead of duplicating them.

Interface: Sampler.pick(logits row, config, rng) returns
one token id. Given the same seed and the same row, the
pick is reproducible; the distribution is built once per
row from the config's temperature, top-k, top-p, and
min-p, in that order.

Refusals, by name: sampler_bad_distribution,
sampler_bad_min_p, sampler_bad_probs,
sampler_bad_temperature, sampler_bad_top_k,
sampler_bad_top_p, sampler_empty_logits,
sampler_min_p_not_finite,
sampler_upstream_greedy_distribution,
sampler_upstream_minp_unsupported,
sampler_upstream_pool_width,
sampler_upstream_token_out_of_range, and
spec_sampler_contract (the distribution contract
refusal, raised here for the spec wave's shared
construction).

Knobs: MOJO_ENGINE_SAMPLE_UPSTREAM_POOL (the upstream
pool route) and the sampler knobs in
config/sampler.mojo; MOJO_ENGINE_SAMPLE_PATH
(config/paths.mojo) selects where the resident loop's
per-token pick happens.

## config

Owns: engine configuration: one core pulling modules in
(modularity restructure step 2, 2026-11-30). core.mojo
holds the lookup seam (EnvView), the shared scalar
parsers, and EngineConfig with its orchestrating load().
Each module file (model, attention, kernels, kv,
prefill, spec, lookup, load_plan, prefix, sampler,
dispatch, serve, settings, telemetry, speedmon, paths,
reasons, tokenizer) owns its knobs' defaults, parsers,
per-module struct, and cross-knob validation. settings.mojo owns the knob
registry and the live-reload watch; paths.mojo owns the
switchable-paths axes and their combination rules.

Interface: load() resolves an EngineConfig from the
layers (default < settings file < environment);
knob_specs() is the registry of record (125 knobs: 84
behavior, 41 memory, counted from its appends and
asserted by tests/test_config_settings.mojo). Behavior
knobs re-read live; memory-sizing knobs refuse a live
reload by name and take effect on restart.

Refusals: every refusal is named and emits its diag line
before the raise. The families: the per-knob parse
refusals in each module file, the paths combination
refusals (path_combo_* and path_route_unbuilt, decided by
paths.mojo's closed tables), and the registry's own
shape refusals. An unnamed configuration failure does
not exist in this package.

Knobs: this package is the knobs. Every other module's
section names the config file its knobs live in.

## serve

Owns: the Mojo-only HTTP API endpoint (DESIGN.md step 7,
decided 2026-11-08: no MAX Serve, no Go socket parity;
the HTTP server lives inside the engine process, written
in Mojo). Files, one job each: socket.mojo (POSIX
transport over libc FFI), http.mojo (request parse,
response build, routing), json.mojo (the small JSON
reader/writer the endpoints need), stats.mojo (in-memory
counters), openapi.mojo (the static /openapi.json
contract), dashboard.mojo (the static page at /),
server.mojo (pure dispatch and response bodies),
factsheet.mojo (per-model fact sheets from a GGUF file's
own metadata and tensor directory), history.mojo (the
run-record schema, the on-disk JSON-lines history, the
leaderboard view, and the export/import run bundles).
The accept loop and the generation wiring live in
src/runner/serve_main.mojo.

Interface: HTTP in, JSON out, over the routes the
OpenAPI contract names. server.mojo's dispatch is pure
(request in, response out) so the whole surface is
testable without a socket; the socket layer only moves
bytes.

Refusals, by name: serve_attachment_type,
serve_attachment_unpack, serve_bad_debug_level,
serve_bad_json, serve_body_too_large,
serve_context_too_large, serve_empty_prompt,
serve_fingerprint, serve_history_io,
serve_http_bad_request, serve_ingest_bad_bundle,
serve_ingest_bad_record, serve_max_tokens_exceeded,
serve_missing_field, serve_model_not_found,
serve_models_dir, serve_number_out_of_range,
serve_sampler_not_available, and the socket family
(serve_socket_create, serve_socket_bind,
serve_socket_listen, serve_socket_accept,
serve_socket_recv, serve_socket_send,
serve_socket_set_timeout).

Knobs: the serve knobs live in config/serve.mojo.

## kernels

Owns: the GPU kernels, one folder per kernel family
(cycle-2 critic fix G227; the shape kernels/iq
established): dequant/ (the dequantizers, the DT_* ids,
the f16 leaf), f32_gemv/, gate_up_gemv/ (the fused
gate+up GEMV), gemm/ (the batched prefill GEMMs), iq/
(the grid IQ decoders and their extracted tables),
k1_gemv/, q5k_gemv/, q6k_gemv/, qkv_gemv/ (the fused
QKV GEMV), standalone_cli/ (the standalone kernels' CLI
harness), verify_gemv/ (the device-vs-CPU GEMV
verifier).

Interface: import the module files directly (from
kernels.q6k_gemv.q6k_gemv import ...), the pattern the
config package uses; this package's __init__ is the map,
not a facade. Kernels are launched by the model and gpu
layers against resident weights and KV; they are never
called from config or serve.

Refusals: the dequant family refuses by name:
dequant_unsupported_dtype for a GGUF type with no
decoder, dequant_bad_shape for a row that does not match
its block layout, and dequant_iq_tables_required when a
tabled IQ type is asked without its tables loaded.

Knobs: kernel routes are chosen by the dispatch table
(dispatch section above) over the config/kernels.mojo
switches, among them MOJO_ENGINE_DEQUANT_IQ_GRID,
MOJO_ENGINE_GEMV_WAVE32, MOJO_ENGINE_GEMM_TILED_MIN_BATCH,
MOJO_ENGINE_GEMM_BLOCKDECODE, and the MOJO_ENGINE_FUSE_QKV
family. No kernel reads the environment directly.
