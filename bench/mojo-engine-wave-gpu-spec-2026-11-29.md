# Mojo engine wave GPU-SPEC: the speculative path on device (2026-11-29)

Base: mojo-max-engine at 7bfb353 (integrated tree + three filed card
windows). Lane: lane/gpu-spec-port, host-built first (no card contact
during the build), then integrated and measured in its own card
window (section at the end).

## What was built

1. Device KV checkpoint/rewind (src/gpu/device_kv.mojo). The target's
   device KV cache gains the checkpoint machinery the spec session
   needs: a pure plan over host-side layer state (which ring slots a
   verify block will overwrite, with the CPU path's bound discipline:
   bad bound, layer drift, and bound-exceeds-window refusals), a
   row-copy kernel, snapshot rows held in checkpoint-owned device
   buffers, and rewind that restores guarded slots at positions >= the
   keep point and sets every layer's appended count to it. One live
   checkpoint at a time (gpu_kv_checkpoint_busy).

2. Verify GEMV class completed (src/kernels/verify_gemv.mojo). Lane
   B's small-T verify class covered Q4_K only; it now covers every
   slot dtype the target's projections use (Q5_K, Q6_K, F32, F16),
   each kernel with the class's shape (weights loaded once per block
   for all T, per-T register accumulators, shared finish) built from
   that dtype's proven GEMV helpers, a typed CPU twin delegating per
   row (bit-identical by construction), and device launchers refusing
   unlisted dtypes as spec_verify_dtype_unsupported.

3. Device verify forward (src/spec/gpu_verify.mojo +
   GpuGlimmerModel.forward_block_capturing_device). The batch layer
   machinery launch-for-launch (norms, RoPE, KV append, tiled
   attention, gate, SwiGLU) with every projection routed through the
   verify GEMV class; the finish is gpu_logits' chain with the head
   swapped to the class. Layouts and refusal names mirror the CPU
   forward_block_capturing. Inherited limit, named: the batch
   attention's sliding-window wrap refusal (gpu_kv_window_wrapped)
   applies to verify blocks on sliding layers.

4. Draft device residency + forward (src/spec/gpu_dflash_model.mojo,
   gpu_dflash_cache.mojo, gpu_dflash_kernels.mojo). Weights upload
   through the engine's own upload path; the cache holds conditioning
   K/V position-major on device at a session-chosen capacity with a
   pure byte ledger (dflash_device_cache_bytes); inject and
   forward_block mirror the CPU model statement for statement on the
   target's proven kernels (tuned GEMV family per row, rms_norm,
   gate, SwiGLU, residual). The draft model is self-contained in its
   own runtime context: the resolved embedding and output slots (the
   CPU loader already settled borrowed-vs-own) upload as its own, so
   the session passes only host data between contexts.

   NAMED EXCEPTION (the wave's stop rule, taken openly): three draft
   operations have no expression in the target's layer machinery and
   live in spec/gpu_dflash_kernels.mojo instead of a forked layer
   path: (a) NEOX RoPE (the device rope_kernel is NORM pairing; the
   draft file pins NEOX), (b) two-source block attention (draft cache
   rows plus the block's own rows, under the file's non-causal mask
   and sliding window, read through a 6-int layout buffer with no
   concatenation copies), (c) the inject conditioning mapping as a
   pure host helper (dflash_inject_src_rows). The exception kernels
   are correctness-first forms.

5. Device speculator + GPU session (src/spec/gpu_dflash_speculator
   .mojo, gpu_session.mojo). DeviceDflashSpeculator implements the
   same DraftSource trait over the device draft (same staging
   discipline: captures staged on host, commit injects exactly the
   newly committed positions); its open runs the CPU open's pairing
   validation plus a byte-ledger budget check
   (spec_dflash_device_budget). GpuSpecSession mirrors SpecSession
   statement for statement over the device target (device
   checkpoint/rewind, one capturing verify block per round, shared
   sampler walk, burst rule). begin() chunks the prompt to the
   verify band via the pure spec_begin_chunks (a prompt shorter than
   the band minimum reaches the forward whole and the class's
   validator refuses by name). Creation validation is factored pure
   (gpu_spec_check_creation); the runner's arm choice is the pure
   gpu_spec_route.

6. Runner arm + compile gate. generate_main routes spec+GPU to
   _run_gpu_spec (SPEC_DEVICE 1 print; the old
   spec_device_unavailable refusal is retired); the draft runtime's
   budget cap is what remains of the configured GPU budget after the
   target's reservations. Prefill timing on this path is the
   session's own begin() (two resident device target models do not
   fit the card, so the second-fresh-model construction the other
   paths use is impossible; the number is the real priming cost).
   tests/gpu_spec_compile_gate.sh extends the F2 Trap 2 pattern:
   the launch probe enqueues all 8 new kernels for gfx1100 (sidecars
   counted per module group, 4/3/1, because mangled kernel names
   truncate in sidecar filenames) and the full runner builds, which
   forces the host chain through reachable compilation.

## Host proof (before the window)

- Suite: 262 (integrated base) -> 288 tests, all passing, including
  the new files: test_device_kv_checkpoint (6), test_verify_gemv_typed
  (5), test_gpu_verify_vm (4), test_gpu_dflash_vm (5),
  test_gpu_spec_session_vm (6). Every new refusal path has a test.
- Compile gate: GPU_SPEC_GATE PASS, 8 kernels for gfx1100.
- Flag-off identity is structural: GpuGlimmerModel gained no fields
  and no flag changed default; the GPU+spec combination is the only
  new arm, selected only when MOJO_ENGINE_SPEC_DFLASH is on.
- Lesson recorded: Mojo resolves some imports lazily, so an
  unused-import probe can pass over a bad import; the gate's
  reachable runner build is the check that counts. (The draft
  model's first upload helpers named two functions that do not
  exist in gpu/weights; the reachable build caught it, the helpers
  now wrap gpu/context's upload_u8/upload_f32 exactly as
  DeviceWeights._add_slot does.)

## Named refusals that remain

- spec_verify_dtype_unsupported (verify class, unlisted dtype)
- spec_dflash_device_budget (draft ledger over the remaining cap)
- spec_dflash_device_norm_dtype (a norm slot without F32 values)
- spec_dflash_device_slot_mismatch (device view vs CPU slot)
- spec_dflash_capture_missing (capture set missing a conditioning
  layer)
- gpu_kv_checkpoint_* / gpu_kv_rewind_out_of_range (device KV span
  discipline)
- gpu_kv_window_wrapped (verify block wrapping a sliding window,
  inherited batch-attention limit)
- spec_serve_unsupported (serve mode + spec, unchanged from Lane B)
- Medusa on any path: no source exists; the DraftSource seam is
  where it plugs in, and no GPU arm names it because there is
  nothing to route to yet.

## Card windows (executed 2026-11-29/30, this wave's own windows)

Five windows under the inference-lab RUNBOOK discipline (phase
lock held throughout, deploy-glimmer-llama-1 restart policy
pinned to `no` before every drain and restored to
unless-stopped after, cortex core containers never stopped,
port 8080 down as found and never started). Every window
restored cleanly: health 8091=200, 18098=200, 8095=200,
8080=000, VRAM back to ~25.16 GB, lock released. All runs at
MOJO_ENGINE_CONTEXT_LEN=4096 (the draft cache ledger at the
file's native 131072 context is ~5.24 GB by design).

The windows caught three real defects in this wave's own new
code, each fixed in a named commit and re-proven:

1. Window 1 (staged c4a444c, archive sha256 93f6355a...):
   plain legs golden PASS; spec legs refused by name
   (spec_dflash_device_norm_dtype) because the device draft
   weights assumed the target's tensor suffix layout. The
   draft's own layout has no attention gate; FFN reads
   suffixes 7/8/9/10. Fixed in GPU-SPEC 8 (e68df04).
2. Window 2 (staged 79129e5): spec legs refused
   spec_verify_t_out_of_range on the final round: with
   exactly one token left to emit, the round is a T=1
   verify and the band's default minimum is 2. A latent
   tail gap in BOTH sessions (Lane B's code verbatim); the
   engine's own knob MOJO_ENGINE_SPEC_VERIFY_MIN_T=1
   covers it and the later windows run with it. Whether
   the default minimum should become 1 is a design
   question left open, not changed here.
3. Windows 3-4 plus a diagnostic series (staged 79129e5,
   then d21042e): the session ran but produced garbage,
   then (window 4) the exact plain stream with 0/30
   proposals accepted. Two separate root causes, both
   proven by device probes (per-dtype GEMV parity, stage
   chain comparison, cache readback, rotation fingerprint,
   CPU-vs-device draft parity):
   a. The runtime's SHARED rope span can be read stale by
      a rope kernel whose refill copy has not landed yet.
      gpu_layer_step_verify now ropes through a private
      positions buffer per call (_rope_verify, GPU-SPEC 9,
      ec49d1f): verify run-vs-run maxdiff 0.0,
      verify-vs-batch layer 0 maxdiff 7.6e-06. The batch
      step carries the same latent race (its second
      back-to-back call in the probes read the stale span);
      it has never fired at production cadence. Filed as a
      follow-up below, not fixed in this wave.
   b. The draft model's _row_slice/_row_place passed raw
      row indices where kv_row_copy_kernel takes ELEMENT
      offsets, so every draft row after row 0 was sliced
      shifted. Fixed in GPU-SPEC 10 (65e64d8): device-vs-CPU
      draft parity on identical conditioning, cache K
      2.1e-05 / V 3.0e-05, block logits maxdiff 1.9e-04,
      argmax identical per row.

Final measurement window (window 5, staged from the
integrated commit dfc67a7, archive sha256 95e837c4...,
window dir ~/gpu-spec-window5-2026-11-29 on the server;
witness 451 samples, peak VRAM 25,570,738,176 B, max GPU
busy 89%, power unreadable as always on this rig):

- Plain baseline (same session): legs 1 and 3 exit 0,
  GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1, the exact plain
  16-token stream, GENERATE_MS 720 / 762, PREFILL_MS 176.
  Leg 2's generate half was golden, then its prefill phase
  hit the known second-model hipErrorOutOfMemory (MAX
  allocator fragmentation, the same harness issue recorded
  in windows 1-3 of the earlier card session; the spec
  path builds no second model and is not exposed).
- Speculative legs (MOJO_ENGINE_SPEC_DFLASH=1,
  MOJO_ENGINE_SPEC_VERIFY_MIN_T=1): all three exit 0,
  GOLDEN_FIRST8_MATCH 1, TEXT_STRICT_OK 1, TOKENS IDENTICAL
  to the plain stream on every leg (the lossless property
  holds on device). SPEC_ROUNDS 6, SPEC_PROPOSED 21,
  SPEC_ACCEPTED 9, SPEC_ACCEPTANCE_RATE 0.4286, mean
  accepted draft length 1.5 per round. GENERATE_MS 12209 /
  12452 / 14548, PREFILL_MS (session begin) 116 / 116 / 118.

Honest verdict: the GPU speculative path is CORRECT and
lossless on the card, with real draft acceptance. It is
NOT yet a speed win: at ~12.2 s per 16 tokens against the
plain path's ~0.72 s it is roughly 17x slower, because the
round cost is dominated by the draft's per-row GEMV launch
chains and host round trips, not by math. The speed
follow-ups, in expected-value order: (1) batch the draft's
per-row projection chains into block GEMM calls; (2) cut
the per-round host downloads (draft logits walk data) to
the rows the walk consumes; (3) revisit the shared rope
span race in the batch path (item 3a) as an engine-level
fix. PL-SPEC on device is LIVE (correctness) with the
speed work named and open.
