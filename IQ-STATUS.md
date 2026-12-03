# IQ-STATUS — grid IQ decoders lane (H4 completion)

Lane: ~/workspace/lanes/iq-decoders, branch lane/iq-decoders,
base f5cc68cb (mojo-max-engine). Built 2026-12-02 on David's
order. **LANDED** — the IQ decoders are on mojo-max-engine at
6a40c507 (the IQ4_XS follow-on at 58328583).

## State: COMPLETE (host side)

- Scope from the code: exactly seven grid IQ types sized
  but decode-refused — IQ2_XXS (16), IQ2_XS (17),
  IQ3_XXS (18), IQ1_S (19), IQ3_S (21), IQ2_S (22),
  IQ1_M (29). All now decode to F32.
- Tables: src/kernels/iq/tables/*.bin, 8 tables, 33,928
  bytes, extracted from ggml's ggml-common.h via
  src/kernels/iq/extract_tables.py; manifest.tsv carries
  sizes + sha256 + source symbols. Loader refuses by name
  (iq_tables_manifest_missing / _malformed /
  iq_tables_file_missing / iq_tables_bad_size).
- Switch: MOJO_ENGINE_DEQUANT_IQ_GRID, default ON,
  opt-out =0 reads back the exact pre-decoder refusals
  (dispatcher message byte-for-byte; model slots
  bytes-only → model_unsupported_dtype at compute).
  MOJO_ENGINE_IQ_TABLES_DIR names the tables directory.
  Registry 74 → 76 knobs.
- Proof: independent Python reference
  (tests/gen_iq_vectors.py) vs the Mojo decoders over
  3,584 values: worst abs diff 0.0 for all seven types.
- Suite: 621 run / 621 passed / 0 failed on the final
  tree (615 baseline + 6 new IQ tests), run_tests: PASS
  (suite-final.log in this lane root; filled by the
  parent after the builder ended without its report).

## Stopped and named

- **IQ3_XXS sizing defect (pre-existing):** the loader
  priced IQ3_XXS at 50 B/block; ggml's block is 98 B.
  Fixed in 304dd0b4; the H4 filing's table carried the
  same error. Latent only (no fleet model uses IQ3_XXS).
- **Tables nearly untracked:** the repo's *.bin ignore
  silently excluded the table binaries from C1; they are
  force-added in 4c22475b.
- **Real-file leg: DONE 2026-12-02** (card window, head
  c9049a11): the UD3 GGUF parsed through the engine
  loader (866 tensors; IQ2_S 408 tensors / 54.61% of
  tensor bytes); all 416 grid-IQ tensors decoded through
  the tabled dispatcher (21,246,771,200 values, zero
  refusals); spot-verified against an independent Python
  reference over 2,304 values in 9 blocks across the
  first/middle/last IQ2_S tensors: worst abs diff 0.0.
  Opt-out read back the exact pre-decoder refusal.
  Construction refused at the architecture gate
  (model_bad_metadata: qwen35 vs muse-glimmer) on both
  switch arms: expected scope, the leg is a loader proof,
  not a generate proof. Full record: the filing's
  real-file addendum.
- **IQ4_XS (23) named as a follow-on, not built:** its
  layout is in the same ggml source; Q8_K and MXFP4 stay
  refused by name for their own recorded reasons.

## Commits

- bcd6666c tables as data + extractor + manifest
- 304dd0b4 IQ3_XXS block size 50 → 98
- effcc9cb kernels/iq module (table loader + decoders)
- 4c22475b track the .bin table files (force-add)
- e39d846d switch + tabled dispatcher + model/runner wiring
- f3e30bf8 tests (vectors, refusals, wiring updates)
- <C6> filing + DECISIONS + map refresh + this file

Filing: bench/mojo-engine-iq-decoders-2026-12-02.md
Map: PL-IQ node, wires W148–W150 (95 nodes / 150 wires;
renumbered at the landing rebase, W137–W139 on the build
tree).

## Landing (2026-12-02)

Rebased onto d3a187d6 (Pathways Stage 1 head) and pushed to
mojo-max-engine. Reconciliations: registry recounted from
the merged knob_specs() at 82 knobs (52 behavior / 30
memory, 14 sections); IQ wires renumbered W137–W139 to
W148–W150, map totals 95 nodes / 150 wires recomputed from
the merged files; the IQ3_XXS size correction and the
DECISIONS entry survived intact; no fingerprint fixture
moved (the lane touches no default combination). Suite on
the rebased tree: run_tests PASS, 673 tests, 0 failed.
Full record: the filing's landing note.
