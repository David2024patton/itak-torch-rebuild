# Imports ledger

Every third-party source this tree draws from, in two tables:
imports (code or data actually taken in) and references (read,
measured against, or followed as a format, with nothing taken in).
The convention lives in README.md in this folder: no import lands
without its license text file here and its row in this ledger, in
the same commit.

License texts were fetched on 2026-12-02 from the upstream
repositories at the commits recorded in each row.

## Imports

| Source | License | Upstream location | Version or commit | What we use | Where it lives in this tree |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Modular MAX and Mojo libraries | Apache License 2.0 with LLVM Exceptions. Text: modular-apache-2.0.txt in this folder, fetched 2026-12-02 from https://github.com/modular/modular/blob/main/Licenses/APACHE_LICENSE (upstream root LICENSE at https://github.com/modular/modular/blob/main/LICENSE points to it). Note: upstream splits its repo; Mojo and the MAX kernel library are under this license, while MAX platform internals sit under Modular's separate MAX License. This tree imports only the kernel library side; no MAX platform internals are imported. | https://github.com/modular/modular | Toolchain pin: MAX 26.7 / Mojo 1.2.0 (mojo-engine/pixi.toml). License text fetched from upstream main at commit c09af0acabad71fc19b3876fcf939641451b5810 (2026-12-02). | Compiled library packages from the pinned install, imported and bound at build time; no upstream source text lives in this tree. The packages: max.gpu (thread and block indices, barriers), max.gpu.host (DeviceContext, DeviceBuffer, HostBuffer), max.gpu.memory (AddressSpace), max.gpu.primitives.warp (shuffle_xor), max.gpu.compute.mma and max.gpu.compute.arch.mma_amd_rdna (matrix multiply intrinsics); nn.sampling (topk_topp_masked_probs, topk_topp_sampling_from_prob); layout (TileTensor, row_major). | mojo-engine/src: the max.gpu family across src/kernels/, src/gpu/, src/attention/, src/generate/, and src/sampler/; nn.sampling and layout in src/sampler/upstream_gpu.mojo only. |

## References (not imports)

| Source | License | Upstream location | Version or commit | What we use | Where it lives in this tree |
| :--- | :--- | :--- | :--- | :--- | :--- |
| llama.cpp | MIT License. Text: llama.cpp-mit.txt in this folder, fetched 2026-12-02 from https://github.com/ggerganov/llama.cpp/blob/master/LICENSE. The text is kept on file now because the format reference is in daily use and one import from this source is already planned (next row). | https://github.com/ggerganov/llama.cpp | License text fetched from upstream master at commit 18264f8ee545896fbca793f5ddeb48b4e53d5d4b (2026-12-02). Format reference as used by the loader work from 2026-11 on. | Reference only; no llama.cpp code or data is in this tree. The GGUF file format and the K-quant block layouts (Q4_K, Q5_K, Q6_K byte layouts and scale packing) that the loader and the dequantizers are written against, plus behavioral references named in code comments (greedy tie behavior, file-bounds refusal, the DFlash reference graph). llama.cpp is also the benchmark reference both engine lines are measured against. | mojo-engine/src/gguf/loader.mojo, the dequantizers in mojo-engine/src/kernels/, comment references across mojo-engine/src/, bench notes in bench/. |
| llama.cpp IQ codebook tables | MIT License (same text as the row above). | https://github.com/ggerganov/llama.cpp | PLANNED, not imported. | The grid IQ quant types' codebook tables, as data. The H4 coverage work sized seven grid IQ types but decode-refuses them for lack of these tables. The day the tables land, this row moves to the Imports table in the same commit. | Would live with the dequantizers in mojo-engine/src/kernels/. |
