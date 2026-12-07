# Grid IQ decoders (H4 completion) — 2026-12-02

Lane: `lane/iq-decoders` on base f5cc68cb (mojo-max-engine).
Built on David's order of 2026-12-02 ("Start the IQ decoder
build"). Host-side build; NOT pushed (the parent serializes
landings; wave 12 and pathways landings were in flight).

## Scope, enumerated from the code

The H4 coverage work (bench/mojo-engine-wave-h4-coverage-
2026-11-29.md) left the loader's type table with a set of
GGUF types SIZED by `ggml_block_bytes` / `ggml_sized` but
refused by `dequantize_tensor` for lack of codebooks. Read
from `src/gguf/loader.mojo` and `src/kernels/dequant.mojo`
on the base, that set is exactly seven grid IQ types, all
256 elements per block:

| ggml id | type    | block bytes |
|---------|---------|-------------|
| 16      | IQ2_XXS | 66          |
| 17      | IQ2_XS  | 74          |
| 18      | IQ3_XXS | 98 (see the correction below) |
| 19      | IQ1_S   | 50          |
| 21      | IQ3_S   | 110         |
| 22      | IQ2_S   | 82          |
| 29      | IQ1_M   | 56          |

Out of scope, unchanged: IQ4_NL (id 20) was already
decoded (it is a 16-level scalar table, not a grid type);
Q8_K (15), IQ4_XS (23), and MXFP4 (39) stay sized and
refused by name, for their own recorded reasons. IQ4_XS's
block layout is present in the same ggml source the
tables came from, so its decode is a mechanical follow-on
of this build's shape; it is named here, not built.

## The IQ3_XXS sizing correction (stopped and named)

The loader's `ggml_block_bytes` priced IQ3_XXS at 50
bytes per block, grouped with IQ1_S; the H4 filing's own
table recorded the same 50. The ggml type traits say
otherwise: `block_iq3_xxs` is an f16 scale plus
`qs[3*QK_K/8]` = 96 payload bytes = **98 bytes** per
block, and its `static_assert` and the type table's
`type_size` agree. The loader therefore undercounted
every IQ3_XXS tensor by 48 bytes per block in its bounds
validation. Commit 304dd0b4 corrects type 18 to 98 with
the reason in a code comment, and the sizing test case
moves with it. No shipped model in the fleet carries
IQ3_XXS tensors, so nothing in production was misread;
the defect was latent in validation arithmetic only.

## Tables as data

The codebooks live in a new module, `src/kernels/iq/`,
one folder with one job per file:

- `tables/*.bin` — the eight tables the seven types
  need, extracted byte-for-byte from the ggml source by
  `src/kernels/iq/extract_tables.py`, which parses the
  `GGML_TABLE` blocks in the archive text and is the
  rerunnable provenance record. Provenance: ggml
  (ggerganov/llama.cpp), `src/ggml-common.h`, read from
  the local plain-text archive at
  `~/workspace/txt-archive/ggml-txt/src/ggml-common.h.txt`.
- `tables/manifest.tsv` — per table: name, byte size,
  sha256, and the source symbol it was extracted from.

| table         | bytes  | sha256 (first 8) |
|---------------|--------|------------------|
| kmask_iq2xs   | 8      | 5ac9831b         |
| ksigns_iq2xs  | 128    | a76742a6         |
| iq2xxs_grid   | 2,048  | 05826b5d         |
| iq2xs_grid    | 4,096  | 06e47aac         |
| iq2s_grid     | 8,192  | e1aa1473         |
| iq3xxs_grid   | 1,024  | 46e35f5a         |
| iq3s_grid     | 2,048  | bd1af494         |
| iq1s_grid     | 16,384 | 07540ffc         |
| **total**     | **33,928** |              |

Spot-checked against the source text after extraction
(kmask is the powers of two; iq2xxs_grid[0] is all 8s,
[1] ends in 0x2b). Note for the landing: the repo's
`*.bin` gitignore initially left these files untracked;
they are force-added (commit 4c22475b), the same way the
repo's other binary fixtures are held.

`load_iq_tables(dir)` in `src/kernels/iq/tables.mojo`
validates the manifest and every table's size against
both the manifest and the format's fixed size before any
byte is handed out, and refuses by name:
`iq_tables_manifest_missing`, `iq_tables_manifest_malformed`,
`iq_tables_file_missing`, `iq_tables_bad_size`. Loads
emit through the diag seam (phase `iq`).

## Decoders

`src/kernels/iq/decode_iq2.mojo` (IQ2_XXS, IQ2_XS,
IQ2_S), `decode_iq3.mojo` (IQ3_XXS, IQ3_S), and
`decode_iq1.mojo` (IQ1_S, IQ1_M) translate ggml's
reference dequantizers (`dequantize_row_*` in
`src/ggml-quants.c`, same archive) operation for
operation: scale reconstruction, grid indexing (including
IQ2_S's sign bytes living in the second half of qs and
its 10-bit index through qh, IQ3_S's paired-half loop
with (1 + 2n) scales, and IQ1_M's f16 block scale
scattered across its four scale words). Shared byte
readers and the module's own f16 conversion live in
`common.mojo`, restated locally so `kernels/dequant`
imports `kernels/iq` and never the reverse.

## Wiring and the switch

Per David's switches rule (2026-12-02), the decode lands
behind a settings switch:

- `MOJO_ENGINE_DEQUANT_IQ_GRID` (registry section
  kernels, behavior class), **default ON**. The default
  is justified on the record: the decode is
  exact on two synthetic blocks per type (finite scales) plus a 2,304-value real-file spot check, Glimmer (the engine's standing
  model) holds no grid IQ tensors, so the default
  combination and both standing fingerprints cannot move;
  what the switch changes is only whether a previously
  refused tensor type decodes or refuses.
- The named opt-out is the explicit
  `MOJO_ENGINE_DEQUANT_IQ_GRID=0`, and it reads back the
  previous behavior EXACTLY, proven at both levels: the
  tabled dispatcher refuses with the byte-for-byte old
  `dequant_unsupported_dtype` message, and a model loaded
  with the switch off keeps grid slots bytes-only so the
  projection refuses at compute as
  `model_unsupported_dtype` naming the type, as before.
- `MOJO_ENGINE_IQ_TABLES_DIR` (kernels section, MEMORY
  class like MODEL_PATH), default
  `src/kernels/iq/tables`.

Registry: 74 → 76 knobs (50 behavior / 26 memory).

`dequantize_tensor_tabled` in `src/kernels/dequant.mojo`
is the single tabled entry: grid types route to the new
decoders when the switch is on and refuse as above when
off; every other type delegates to `dequantize_tensor`
unchanged. The plain `dequantize_tensor` now refuses
grid types as `dequant_iq_tables_required`, naming the
tabled entry, instead of the old unsupported message.

`GlimmerModel` scans the file's tensor directory once at
construction: if a grid tensor exists and the switch is
on, the tables load once and grid slots decode at load
into the F32 arm like the other fifteen decoded types; a
tables failure refuses the load by name rather than
decoding on partial data. `GlimmerModel.open_configured`
carries the switch from `EngineConfig`; `serve_main` and
every `generate_main` load site use it.

## Correctness proof (host)

Independent checker: `tests/gen_iq_vectors.py`, a Python
transcription of the same ggml reference dequantizers,
written separately from the Mojo decoder code path and
reading the same `.bin` tables. It builds two synthetic
blocks per type from a fixed seed (seeded random payload;
the f16 scale fields pinned to finite values, since
random scale bytes sometimes encode Inf/NaN and make
useless vectors; IQ1_M's scales bytes pinned to patterns
whose reassembled f16 scale is finite) and writes the
expected F32 outputs to `tests/fixtures/iq_vectors.bin`.
`tests/test_iq_grid.mojo` decodes the same blocks with
the engine's decoders and compares all 3,584 values.

Enlargement (cycle 3, S2K-F6): the generator now builds
128 seeded blocks per type whose f16 scale fields cycle
through ten bit patterns (ordinary finite values, both
zeros, subnormals, maximum-finite, and +Inf / -Inf / NaN;
IQ1_M's scales bytes are constructed to reassemble to
the same pattern bits, asserted in the generator), and
the fixture is regenerated at that size. Expected
behavior for the non-finite patterns, stated per the
prescription: all eight types are integer-exact (table
lookup plus scale multiplication), and neither
implementation treats a non-finite scale specially, so
an Inf scale yields signed Inf outputs wherever the
scaled grid value is nonzero (and NaN where a product is
0 x Inf), and a NaN scale yields NaN outputs; the Python
reference and the Mojo decoder perform the same
products, so the exact-equality assertion is unchanged
in form. The measured table below was filed from the
original two-block run; the Mojo run over the enlarged
fixture has since run on the cycle-3 redo lane
(2026-12-06): tests/test_iq_grid.mojo passes 9/9 with
worst abs diff 0.0 for every type over the 128 blocks
per type, so the table's 0.0 figures now stand on the
enlarged fixture as well. The ggml compiled-harness
spot check remains owed: no compiled ggml harness
exists in this tree.

Measured worst absolute difference, per type:

| type    | worst abs diff |
|---------|----------------|
| IQ2_XXS | 0.0            |
| IQ2_XS  | 0.0            |
| IQ2_S   | 0.0            |
| IQ3_XXS | 0.0            |
| IQ3_S   | 0.0            |
| IQ1_S   | 0.0            |
| IQ1_M   | 0.0            |

The 0.0 is a measured result, not a rounding: IQ dequant
is table lookup plus scale math whose operands are small
integers and dyadic scale factors, so every intermediate
is exact in f32 and both implementations land on the
same bits. The test asserts exact equality and prints
the measured worst per type on every run
(`IQ_VECTOR <type> worst_abs_diff=...`).

Also proven: the three loader refusals by name against
fixture directories (missing manifest, manifest missing
a row, truncated table); the dispatcher contract and the
opt-out's byte-exact old message; and end to end in
`tests/test_dequant_rows.mojo`, a tiny model whose attn_q
is stored IQ2_S decodes at load and runs the F32 arm with
the switch on, and refuses at compute by name with it
off.

Real-file leg: no IQ-bearing GGUF is reachable from this
VM (checked: the workspace holds only the synthetic test
fixtures; David's UD3 build is server-side). Named
follow-up, not faked: **in the next card window, load
David's UD3 GGUF (`/mnt/models/Qwen3.8-27B-UD3/
Qwen3.8-27B-Uncensored-UD-Q2_K_XL.gguf`, 54.61% IQ2_S by
bytes) through the engine loader and run the golden-style
check on it** (parse, decode the IQ2_S tensors at load,
spot-verify a decoded tensor against the reference
implementation, and record the load plan's read-back).

## Suite

Final tree (lane tip through f3e30bf8 plus this filing
commit): 621 run / 621 passed / 0 failed, run_tests: PASS,
exit 0 (summed from the lane's final suite log,
suite-final.log, retained in the lane root). The 6 tests
over the 615 baseline are the new IQ decoder tests.

Baseline on the base head f5cc68cb: 615 run / 615 passed
(the licenses landing's own verification on this exact
head; this lane's pre-change baseline run was lost with
its /tmp log when the environment reaped it, and the
count is independently recorded by both the OTEL and
tuner filings on the same base).

## Commits (lane, unpushed)

- bcd6666c — tables as data + extractor + manifest
- 304dd0b4 — IQ3_XXS block size 50 → 98 (loader fix)
- effcc9cb — src/kernels/iq module (loader + decoders)
- 4c22475b — track the .bin table files (force-add)
- e39d846d — switch, tabled dispatcher, model + runner wiring
- f3e30bf8 — tests: vectors, refusals, wiring updates
- C6 (this commit) — this filing, DECISIONS entry, map
  refresh, IQ-STATUS.md; suite section filled by the
  parent from the lane's final suite log after the
  builder ended without its report

Relational map: node PL-IQ added (LIVE), wires W148–W150
(W137–W139 on the build tree, renumbered at the landing
rebase onto the Pathways Stage 1 tree), totals 95 nodes /
150 wires; PL-H4's and MJ-KERNELS'
inventory rows updated (the grid IQ types moved from
refused-by-name to decoded; Q8_K, IQ4_XS, MXFP4 remain
refused by name).

## Landing note (2026-12-02, rebase onto the Pathways Stage 1 head)

Landed on mojo-max-engine by rebasing lane/iq-decoders onto
d3a187d6 (the Pathways Stage 1 landing, itself on the Wave 12
head 75b41694). Three conflicts, each resolved against the
merged tree and recorded here:

- src/runner/generate_main.mojo (wiring commit): additive
  parameter-list collisions only; Wave 12's
  prefill_attn_gqa_splitdot and this lane's dequant_iq_grid /
  iq_tables_dir now sit side by side in all three GPU runner
  signatures and every call site, order verified pairwise.
- tests/test_config_settings.mojo (tests commit): registry
  counts recounted entry by entry from the merged
  knob_specs(): 82 knobs total (80 on the base plus this
  lane's two), 52 behavior / 30 memory (DEQUANT_IQ_GRID to
  behavior, IQ_TABLES_DIR to memory), 14 sections;
  assertions set to the counted truth (82 specs, 83
  effective lines, from_default=80 with from_file=2).
- DECISIONS.md and the relational map (filing commit): all
  five 2026-12-02 DECISIONS entries kept (Wave 12, Pathways
  card stage, Pathways Half A, this lane, OTEL); the IQ
  wires renumbered W137–W139 to W148–W150 (W137–W147 are
  Wave 12's and Pathways' on the merged tree), totals
  recomputed from the merged files: 95 nodes (78 LIVE,
  13 PLANNED, 4 ABSENT), 150 wires (132 live, 14 planned,
  4 absent). The IQ3_XXS 50-to-98-byte loader correction
  and this lane's DECISIONS entry survived the rebase
  intact (verified in the merged loader source).

No fingerprint fixture moved on this lane's account: the IQ
work touches no default combination (Glimmer holds no grid
IQ tensors), and the merged tree's standing pair is Wave
12's (368.83943708986044 at 512 / 99.86595419794321 at
1,022), untouched here.

Host suite on the rebased tree (pixi run, run_tests.sh):
PASS, exit 0, 673 tests, 0 failed (667 on the base plus
this lane's 6: the five test_iq_grid.mojo tests, including
the reference vectors over all seven types and the opt-out
dispatcher contract, and the kernels-config additions).
Landed head: see the push record in IQ-STATUS.md.

## Real-file leg (2026-12-02 card window, on head c9049a11)

The named follow-up above is now run. Window: ubuntu-server,
tree staged by git archive of c9049a11 (sha256
0bfbbab70b9061c08f2fc88627e4c9c27194e8d44f778156436eef641177f885,
verified on both sides; staged file hashes re-verified
against the worktree). This is a LOADER proof, not a
generate proof: the engine serves the muse-glimmer
architecture only, and the file's architecture is qwen35,
so model construction refuses by name (below) and no
generation was attempted or claimed. The leg ran CPU-only;
no tenant was drained for it, and tenant health was
verified after it (8091 and 18098 health 200, both Cortex
containers untouched, VRAM byte-identical to the pre-leg
reading). Driver: a staging-only proof program
(iq_realfile_proof.mojo, window-local, never committed)
driving the engine's own loader path: parse_gguf,
load_iq_tables, dequantize_tensor_tabled, and
GlimmerModel.open_configured for the construction arms.

File: /mnt/models/Qwen3.8-27B-UD3/
Qwen3.8-27B-Uncensored-UD-Q2_K_XL.gguf, 12,055,750,048
bytes, GGUF v3, alignment 32, data_start 10,995,104,
42 metadata entries, 866 tensors. Architecture qwen35,
block_count 65, embedding_length 5,120, head_count 24,
head_count_kv 4, context_length 262,144 (all read through
the loader). Tensor directory read-back (the loader's
inventory; tensor bytes total 12,044,754,944, which with
data_start reproduces the file length exactly):

| type  | tensors | elements       | bytes       |
|-------|---------|----------------|-------------|
| Q8_0  | 26      | 3,470,786,560  | 3,687,710,720 |
| F32   | 360     | 2,671,616      | 10,686,464  |
| IQ2_S | 408     | 20,533,739,520 | 6,577,213,440 |
| Q4_K  | 64      | 2,600,468,480  | 1,462,763,520 |
| IQ3_S | 8       | 713,031,680    | 306,380,800 |

IQ2_S is 54.61% of tensor bytes, as recorded for this
build. Grid IQ total: 416 tensors (408 IQ2_S + 8 IQ3_S),
6,883,594,240 bytes.

Decode-all: every one of the 416 grid-IQ tensors decoded
through dequantize_tensor_tabled with the switch on (the
default), tables loaded once from the tree: 416 tensors,
21,246,771,200 values, 6,883,594,240 raw bytes, zero
refusals. Per-tensor FNV-1a 64 over the decoded F32 bit
patterns and Float64 sums are in the window log
(iq-decode-all.log); first tensor blk.0.attn_gate.weight
(IQ2_S, 31,457,280 elements) fnv 0x7c34b79685f8427f,
sum 1972.5362437292933.

Spot verification (the golden-style check): an independent
Python GGUF parser (no engine code) read the same file,
found the same data_start (10,995,104), tensor count
(866) and IQ2_S count (408), and decoded blocks 0,
blocks//2 and blocks-1 of the first, middle and last
IQ2_S tensors in file order (blk.0.attn_gate.weight,
blk.32.ssm_alpha.weight, blk.63.ffn_up.weight) with a
Python transcription of ggml's dequantize_row_iq2_s
(the tests/gen_iq_vectors.py reference, same tables).
Compared value for value against the engine dispatcher's
decoded blocks: 2,304 values, 0 mismatches, worst abs
diff 0.0. (The verifier's first pass reported all-mismatch
on a byte-order bug in the VERIFIER's own hex comparison;
the values were byte-reversed representations of identical
bits. Fixed and re-run to the 0.0 above; recorded here so
the first pass is not mistaken for an engine result.)

Opt-out leg: with the switch off, the tabled dispatcher
on blk.0.attn_gate.weight refused with the exact
pre-decoder message: "dequant_unsupported_dtype: tensor
type IQ2_S (ggml type id 22) has no decode path in this
engine; refusing to substitute placeholder values". The
plain dequantize_tensor on the same tensor refused
"dequant_iq_tables_required", naming the tabled entry,
as designed.

Construction arms: GlimmerModel.open_configured (the
runners' loader path) with the switch on and with it off
both refused identically at the architecture gate:
"model_bad_metadata: general.architecture is 'qwen35',
this engine serves muse-glimmer". That refusal is the
expected scope boundary for this file, recorded as such,
not as a decoder failure: the parse, inventory, decode
and spot-verification above all ran below that gate,
through the loader itself.
