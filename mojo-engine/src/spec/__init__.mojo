# spec package - Wave PL-SPEC speculative decoding (DFlash
# telemetry: the modules in this package emit spans
# through the telemetry seam (cycle-2 fix G078).
# first). Modules: draft_source (the DraftSource seam),
# dflash_config / dflash_cache / dflash_model /
# dflash_speculator (the CPU DFlash source),
# dflash_block_proj (the block projection route), rope_neox
# (the NEOX RoPE twin), sampler_walk (the correction walk),
# session (the CPU draft/verify loop), lookup_source (the
# second source behind the seam), gpu_argmax /
# gpu_dflash_cache / gpu_dflash_kernels / gpu_dflash_model /
# gpu_dflash_speculator / gpu_verify / gpu_session (the
# device twins and the device verify/session path).
