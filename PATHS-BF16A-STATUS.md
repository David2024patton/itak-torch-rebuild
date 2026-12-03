# Pathways Stage 1 (BF16 cache): FINAL STATUS, 2026-12-02/03

Stage 1 is COMPLETE: Half A (the BF16 cache storage path
behind its switches) and the card stage (the item-11
construction switch plus the full owed measurement list)
are landed and pushed.

- Lane: lane/paths-bf16, rebased onto f5cc68cb (the
  licenses landing) over base 28e060618 (wave 10 A/B
  filing head). Remote main unchanged at b416987.
- Commits: Half A e413ad3 (rebased), card stage C1-C10
  (store seam, both stores conforming, generic layer
  machinery, the construction switch, runner threading,
  host proof + harness, the C7 gather fix, the C8 leg
  splits, the C9 DFlash driver pin, the C10 preset
  seeding), plus the filing/map/DECISIONS commit.
- Host suites: 652 summed / 0 failed on the wiring tree;
  653 summed / 0 failed on the final tree (run_tests
  PASS both). Default combination bit-identical: both
  card windows' f32 arms reproduced the standing
  fingerprint pair 369.1010090652853 at 512 /
  99.85849310085177 at 1,022 exactly, golden 8/8.
- Card windows: window 1 (tree 0548c63, 2026-12-02
  16:57-17:17Z), window 2 (tree 8c0be23, 17:33-23:50Z),
  supplementary DFlash window (2026-12-03 00:00-00:02Z).
  Full RUNBOOK discipline; tenants restored and verified
  after every window (8091/18098 health 200, glimmer
  serving on 8095, 8080 down). One restore incident in
  window 2 (another workstream removed the glimmer
  container and its image mid-window) was repaired from
  the stack's own compose definition and is filed in
  the bench note.
- TIER VERDICT: Tier 1 HOLDS for cache_bf16.
  golden_bf16_token_identity 8/8 in both windows; wrap
  streams token-identical at 2,100/4,300; needles PASS
  at 56K and 123K; codec agreement exact; DFlash
  acceptance identical across target routes (22/4);
  drift bound frozen at worst logit diff <= 0.02
  (measured 0.016389608), route fingerprint pair
  370.1548028867692 / 100.05427617952228.
- Preset: bf16_cache is SEEDED in the preset table as
  earned data (cache_dtype bf16, other slots standing).
  It is NOT the default; promotion is David's call.
- Named leftovers: the DFlash draft cache's own dtype
  route (unbuilt; the draft cache stays f32 in Stage 1);
  Half B (attn_upstream_bf16) is the next stage;
  SPEC_VERIFY_MIN_T's compiled default of 2 remains
  wave 10's open contract question for David (the
  supplementary window pinned 1 in the driver only).
- Filing: bench/mojo-engine-paths-bf16a-2026-12-02.md
  (Half A note + card-stage section). Map: 94 nodes /
  145 wires (W145 is the construction switch).

## Landing on the Wave 12 head (2026-12-03)

- The lane was rebased onto 75b41694 (Beat-It Wave 12
  landing) and pushed to mojo-max-engine; main
  unchanged at b416987. The "landed and pushed" line
  at the top of this file refers to this landing.
- Reconciliations on the merged tree: settings
  registry verified at 80 knobs (51 behavior /
  29 memory) in 14 sections; relational map totals
  94 nodes / 147 wires, with this stage's wires
  renumbered to W139-W147 (the construction switch
  is W147 on the merged tree, not W145 as stated
  above; W137/W138 are Wave 12's PL-BEAT12 wires).
- Host suite on the rebased tree: run_tests PASS,
  667 summed tests, 0 failed. No card window ran
  for the landing; the BF16 card numbers in the
  filing stay as measured on the pre-Wave-12 tree.
- bf16_cache remains seeded data in the preset
  table, NOT the default; promotion is David's call.
