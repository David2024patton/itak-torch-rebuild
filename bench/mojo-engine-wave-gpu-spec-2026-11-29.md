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

## Card window (executed 2026-11-29, this wave's own window)

[TO BE FILLED FROM THE WINDOW RUN: staging hash, baseline golden,
spec golden + token identity vs plain stream, acceptance rate and
mean accepted length, decode timings spec-on vs spec-off, restore
verification.]
