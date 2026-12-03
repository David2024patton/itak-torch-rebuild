# IQ4XS-STATUS — IQ4_XS decoder lane

State: LANDED 2026-12-03 on mojo-max-engine (rebased
onto dbfa1758, the Pathways Stage 1 Half B landing, and
pushed serialized; the parent verifies the remote head
by its own ls-remote read-back). Base was 6440d0a0
(mojo-max-engine: IQ real-file leg on the tuner landing).

- Type verified from ggml source before building:
  IQ4_XS = type 23, 256 elements per block, 136 bytes
  (block_iq4_xs static_assert in ggml-common.h). The
  loader's standing 136 entry is CORRECT; no sizing
  correction (contrast IQ3_XXS in the grid landing).
- Table: kvalues_iq4nl extracted as data (ninth table,
  16 bytes, sha256 61aa4754...), extractor extended
  (int8_t + sign-aware tokens; the eight existing
  tables re-extract byte-identical). Tables total
  33,944 bytes. At the landing, all eight pre-existing
  tables were hash-compared against the merged base
  tree: byte-identical, blob for blob; kvalues_iq4nl
  is the only new table.
- Decoder: src/kernels/iq/decode_iq4.mojo
  (dequant_iq4_xs_row), ggml's dequantize_row_iq4_xs
  operation for operation.
- Wiring: is_tabled_iq (grid seven + IQ4_XS) gates the
  plain and tabled dispatchers and the model load path;
  type 23 decodes under the EXISTING switch
  MOJO_ENGINE_DEQUANT_IQ_GRID (default on, unchanged);
  no new knob. The registry counted 82 on the lane
  base and counts 83 on the merged tree (Half B's
  upstream-attention knob landed above the base); the
  lane's "stays 82" lines in this file's earlier state,
  the filing, and the DECISIONS entry were reconciled
  to the merged count at the landing. The coverage
  call and its reasoning are in DECISIONS.md
  (2026-12-02 entry) for David's review at landing.
  Opt-out reads back the byte-for-byte pre-decoder
  refusal, proven in tests.
- Proof: independent Python reference vs the Mojo
  decoder, IQ4_XS worst abs diff 0.0 over 512 values
  (4,096 across the eight tabled types, all 0.0);
  test_iq_grid 4/4, test_dequant_rows 27/27.
- Suite on the merged tree: 707 summed (704 TestSuite
  + 3 diag), 0 failed, run_tests: PASS, exit 0, under
  `pixi run` with the pixi bin on PATH. The lane
  extended existing tests and added none, so the
  merged total is the Half B landing's 704 + 3 diag
  unchanged.
- Map: the lane's wire was W155 on the build tree;
  W155 to W160 are the Pathways Stage 2 wires on the
  merged tree, so the wire was renumbered W161
  (MJ-KERNELS -> PL-IQ, extends) in WIRES.md, MAP.md,
  the filing, and this file. Repo validator recount
  from the merged rows: 98 nodes / 161 wires (144
  live / 13 planned / 4 absent), VALIDATION clean;
  visuals and tree-data regenerated from the merged
  data. DIAGRAM.md, INVENTORY.md, and NODES.md carried
  no W155 citation for this wire; nothing to renumber
  there.
- Commits (rebased): cb9ddfda (tables), 04317390
  (loader + decoder), 6019b2ed (wiring), 923f7647
  (tests), C6 (filing + DECISIONS + map + this file;
  its hash is the pushed head).
- Filing: bench/mojo-engine-iq4xs-2026-12-02.md.
- Follow-on named: a real-file IQ4_XS leg in a card
  window (a GGUF holding type 23 tensors), in the shape
  of the UD3 leg the grid types have. Q8_K and MXFP4
  stay refused by name.
