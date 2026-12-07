# IQ4_XS decoder (grid IQ follow-on): 2026-12-02

Lane: `lane/iq4xs` on base 6440d0a0 (mojo-max-engine: the
IQ real-file leg commit, on the tuner landing c9049a11).
The grid IQ filing (bench/mojo-engine-iq-decoders-
2026-12-02.md) named this build: "IQ4_XS's block layout
is present in the same ggml source the tables came from,
so its decode is a mechanical follow-on of this build's
shape; it is named here, not built." This lane builds it.
Host-side build; NOT pushed (the parent serializes
landings).

## The type, verified from source before decoding

IQ4_XS is ggml type id 23. Everything below was read out
of the local ggml text (~/workspace/txt-archive/ggml-txt/
src/ggml-common.h and ggml-quants.c), not from memory:

- Block: 256 elements. `block_iq4_xs` is
  `ggml_half d; uint16_t scales_h; uint8_t scales_l[QK_K/64];
  uint8_t qs[QK_K/2]`, and its static_assert fixes the
  size at 2 + 2 + 4 + 128 = **136 bytes**.
- **The loader's standing entry is CORRECT**: 
  `ggml_block_bytes(23)` already returns 136 and
  `ggml_block_size(23)` returns 256 on the base, so
  unlike IQ3_XXS (50 priced, 98 true, corrected by the
  grid IQ landing) this lane makes NO loader sizing
  correction. The sizing test case (23, 256, 136) stood
  unchanged and passes.
- Decode (dequantize_row_iq4_xs): for each of the eight
  32-element groups, the 6-bit scale is
  `((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`,
  applied as `dl = d * (scale - 32)`; within a group,
  byte j's low nibble is element j and its high nibble
  is element j+16, each selecting a level from
  `kvalues_iq4nl`.
- Codebook: `kvalues_iq4nl` (GGML_TABLE int8_t, 16
  entries): -127, -104, -83, -65, -49, -35, -22, -10, 1,
  13, 25, 38, 53, 69, 89, 113. These are the same 16
  levels the engine's IQ4_NL decoder restates as code
  (kernels/dequant.mojo's iq4nl_value, cross-checked
  value for value against the source table during this
  build: identical).

## What IQ4_XS is, in the family's terms

IQ4_XS holds no grid. Its nibbles select from a
16-level scalar codebook; what kept it refused after
the grid types landed was its scale packing (the
dispatcher comment on the base said exactly that: "its
scale packing is a separate gap"). The codebook,
however, belongs with the kernels/iq tables: it is
format data, it loads through the same validated
loader, and the type's decode is a tabled decode in
every way that matters to the wiring.

## The switch question, answered on the record

The build brief required type 23 to decode under the
existing switch, MOJO_ENGINE_DEQUANT_IQ_GRID, only if
that contract can honestly cover it. It can, and this
is the reasoning, recorded here and in DECISIONS.md:

- The switch's operative contract, as landed, is: the
  kernels/iq tabled decoders are enabled, and the
  explicit 0 reads back the exact pre-decoder behavior.
  IQ4_XS is now a kernels/iq tabled decoder (its
  codebook is the ninth extracted table, loaded and
  size-validated by load_iq_tables like the rest).
- Its opt-out is exact: with the switch off, the tabled
  dispatcher refuses IQ4_XS with the byte-for-byte
  pre-decoder message (dequant_unsupported_dtype naming
  type 23), and a model slot of type 23 loads bytes-only
  and refuses at compute, both identical to the base.
  Proven in test_iq_grid.mojo's dispatcher contract test.
- The alternative, a second knob for one type, would
  split one tabled family across two switches sharing
  one tables directory, for naming purity only.
- The name is kept (renaming a knob breaks settings
  files), and every name-bearing text now states the
  coverage plainly: the config comment and parser
  docstring in config/kernels.mojo, the is_tabled_iq
  docstring in kernels/dequant.mojo, and the DECISIONS
  entry. No new knob; the registry counted 82 on this
  lane's base and counts 83 on the merged tree (Half B's
  upstream-attention knob landed above the base).

Wiring shape: kernels/dequant.mojo gains
`is_tabled_iq(type_id)` (is_grid_iq, or type 23). The
plain dispatcher refuses tabled types as
dequant_iq_tables_required; the tabled dispatcher routes
type 23 to the new decoder under the same gate.
model/model.mojo: _decodes_at_load gains type 23
(tabled, switch-gated); the constructor's tables scan
and _load_slot's gate use is_tabled_iq. The runners
needed no change (they pass the switch through).

## Tables

extract_tables.py gains the int8_t element type and a
sign-aware token pattern (the kvalues body carries
negative levels; the unsigned tables' bodies never
contain a minus, and their re-extraction is
byte-identical: all eight sha256s in the regenerated
manifest match the committed ones). New table:

| table         | bytes | sha256 (first 8) |
|---------------|-------|------------------|
| kvalues_iq4nl | 16    | 61aa4754         |

Tables total: 33,928 -> **33,944** bytes, nine tables.
tables.mojo validates the new table against the
manifest and the format's fixed 16 bytes like the rest,
and gains the signed accessor kvalues_at. (The
*.bin gitignore note from the grid filing applies: the
new file is force-added.)

## Decoder

src/kernels/iq/decode_iq4.mojo: dequant_iq4_xs_row,
following dequantize_row_iq4_xs operation for
operation (scale reconstruction, nibble order, multiply
order), with the module's shared shape guard
(dequant_bad_shape naming IQ4_XS) and diag line
(phase `iq`, "decode type=IQ4_XS elements=...").

## Correctness proof (host)

Independent checker: tests/gen_iq_vectors.py gains a
Python transcription of dequantize_row_iq4_xs reading
the same .bin tables. The regenerated
tests/fixtures/iq_vectors.bin is a pure append: the
seven original type sections are byte-identical, the
header count moves 7 -> 8, and the IQ4_XS section
(2 blocks, 136 bytes each) is appended. tests/
test_iq_grid.mojo decodes all eight types' blocks
through the tabled dispatcher and compares value for
value.

Fixture note (cycle 3): the append description above is
the 2026-12-02 state of the fixture. The generator has
since been extended to 128 seeded blocks per type with
cycling f16 scale patterns (see the enlargement note in
bench/mojo-engine-iq-decoders-2026-12-02.md), and
tests/fixtures/iq_vectors.bin has been regenerated at
that size; the sections are no longer byte-identical to
the append state described here.

Measured worst absolute difference:

| type    | worst abs diff |
|---------|----------------|
| IQ4_XS  | 0.0            |

(the seven grid types re-measured 0.0 in the same run;
4,096 values across the eight types). The 0.0 is the
family standard and is exactness, not rounding: the
operands are an f16 scale, a small integer scale
factor, and a small integer level, so every
intermediate is exact in f32 in both implementations.

Also proven: the dispatcher contract for type 23 on
both arms (above); the loader happy path asserts the
kvalues table (16 bytes; spot levels -127, -10, 1,
113); test_dequant_rows.mojo's no-decode-path example
moves from IQ4_XS to Q8_K, IQ4_XS joins its
tables-required arm and leaves the sized-but-undecoded
refusal list (Q8_K and MXFP4 remain), 27/27 in that
file.

## Suite

Full host suite on the final tree: **673 run / 673 passed /
0 failed**, run_tests: PASS, the base head's count exactly
(this lane extends existing tests and adds none: the vector
test grows from seven types to eight inside the same test,
and the dequant-rows contract cases move inside theirs).
All 90 assembled TestSuite files plus the diag seam-on run
(91 summaries summed from the log), both compile gates
(WMMA disassembly, GPU spec), all 12 config probe sections,
and the engine hello, green. Log: suite-final.log in the
lane root (uncommitted run artifact).

Execution note, for the record: two monolithic
tests/run_tests.sh runs were killed mid-pass by service
restarts (no verdict either time; the second reached the
last files). The counted run therefore used a lane-local
chunked driver (suite-driver.sh, retained in the lane
root) executing exactly run_tests.sh's steps, order, and
env sanitation, checkpointed per file so each restart
cost at most one file; it completed in eleven chunks.
The one FAIL line in the log is the driver's own first
invocation, launched without pixi (mojo not on PATH, the
WMMA gate probe could not compile); the gates re-ran
under pixi and passed in the same log before any test
file ran, and the log carries a note saying so.

## Commits (lane, unpushed)

- ff3c8aee: C1: kvalues_iq4nl table extracted as data
- 3ca3c263: C2+C3: kvalues in the loader; IQ4_XS decoder
- 365c3653: C4: dispatcher + model wiring under the
  existing switch
- 689b7582: C5: reference vectors and contract tests
- C6 (this commit): this filing, DECISIONS entry, map
  refresh (wire W161), IQ4XS-STATUS.md

Relational map: no new node (PL-IQ already carries the
family); wire W161 (MJ-KERNELS -> PL-IQ, extends;
numbered W155 on the build tree, renumbered at the landing
rebase because W155 to W160 are the Pathways Stage 2 wires
on the merged tree); totals on the merged tree 98 nodes /
161 wires (144 live / 13 planned / 4 absent); PL-IQ's and
PL-H4's inventory rows updated
(H4's refused-by-name set is now Q8_K and MXFP4 only).

Named follow-ons, unchanged from the grid filing: Q8_K
and MXFP4 stay refused by name for their own recorded
reasons. A real-file IQ4_XS leg (a GGUF holding type 23
tensors, decoded at load and spot-verified) is the
natural card-window follow-up, in the shape of the UD3
leg the grid types already have.
